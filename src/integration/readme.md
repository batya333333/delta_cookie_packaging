## Контракт данных интеграции (спринт 2)

Цель этого файла — зафиксировать **форматы сообщений** между модулями:

- CV → интеграция,
- интеграция → Arduino,
- Arduino → интеграция,
- а также описать модуль валидации координат.

---

### 1. CV → интеграция

Одна детекция/трек печенья от CV (логический формат):

```json
{
  "id": 7,
  "x_px": 320.5,
  "y_px": 210.0,
  "timestamp_ms": 1712345678901,
  "confidence": 0.93
}
```

- `id` — ID трека печенья.
- `x_px`, `y_px` — координаты центра объекта в пикселях.
- `timestamp_ms` — время кадра в миллисекундах.
- `confidence` — уверенность модели (0..1).

Калибровка камеры и перевод пикселей в миллиметры выполняются на стороне CV/калибровочного модуля.

---

### 2. Интеграция: координата цели (`CookieCoord`) и валидация

После калибровки и прогноза по конвейеру интеграция оперирует координатами в системе робота.
Структуры описаны в `integration/coord_validator.py`:

```python
CookieCoord(
    id: int,
    x_mm: float,
    y_mm: float,
    z_mm: float,
    timestamp_ms: int,
)
```

- координаты в миллиметрах в системе робота;
- `timestamp_ms` — когда эта координата была рассчитана.

Валидатор (`CoordValidator`) проверяет:

- рабочую область (границы по `x_mm`, `y_mm`, `z_mm`);
- возраст координаты (слишком старые точки отбрасываются);
- аномальную скорость/скачки между двумя точками с одинаковым `id`.

Результат проверки:

```python
ValidatedCoord(
    coord: CookieCoord,
    valid: bool,
    reason_invalid: str | None,
)
```

- Только координаты с `valid == True` попадают в очередь команд на робота.
- Для забракованных координат причина указывается в `reason_invalid`
  (например, `stale:120ms`, `out_of_workspace`, `too_fast:500.0mm_s`).

---

### 3. Интеграция → Arduino (Serial)

Актуальная прошивка `Arduino_test_yprav.ino` принимает **JSON‑команды по строкам**.
Для отправки с Python используется метод `SerialInterface.send_json(payload)`.

Базовые команды:

- перемещение:

```json
{"type":"move","x":150,"y":150,"z":50}
```

- управление захватом:

```json
{"type":"grip","close":true}
```

- статус/домой/стоп:

```json
{"type":"status"}
{"type":"home"}
{"type":"stop"}
```

Каждая команда отправляется одной строкой с переводом строки `\n` в конце.

Исторически использовался упрощённый формат с тремя углами:

```text
<a1_deg>,<a2_deg>,<a3_deg>\n
```

Он остаётся доступным через `SerialInterface.send_angles(...)` и может
использоваться для простых стендовых тестов, но основным протоколом
считается JSON, совместимый с `Arduino_test_yprav.ino`.

---

### 4. Arduino → интеграция (планируемый формат)

Планируемый базовый формат ответа от Arduino на команду:

```text
<command_id>,<status>,<error_code>\n
``>

- `command_id` — ID команды/печенья (целое число);
- `status` — `ack` / `nack` / `timeout` / `error`;
- `error_code` — строковый код/описание ошибки или `0`, если ошибок нет.

Точный набор статусов и кодов ошибок будет уточнён совместно с разработчиком прошивки
и может быть расширен в следующих спринтах.

---

## Интеграционный сервис и режимы источников

Интеграционный сервис собирает воедино:

- источник координат печенек (CV / демо / реплей),
- валидацию координат (`CoordValidator`),
- очередь команд на робота (`CommandQueue`),
- отправку команд на Arduino через `SerialInterface` (JSON‑протокол).

Основной код — в `integration/service.py`.

### Источники координат (`integration/sources.py`)

Все источники реализуют интерфейс:

```python
class BaseSource(ABC):
    def next_coord(self) -> CookieCoord | None:
        ...
```

Доступные реализации:

- `CircleDemoSource` — генерирует одну виртуальную "печеньку", которая
  движется по окружности в рабочей области робота. Используется для
  быстрого теста пайплайна без камеры и конвейера.
- `ReplaySource(path)` — читает координаты из CSV‑файла
  `id,x_mm,y_mm,z_mm,timestamp_ms` и выдаёт их по одной за вызов `next_coord()`.
- `RealCvSource` — заглушка под реальное CV. Здесь должен появиться код,
  который берёт кадры с камеры, использует детектор/трекер, калибровку и
  формирует `CookieCoord`.

Конкретный источник выбирается по строке режима в `run_integration_loop`:

- `"demo"` → `CircleDemoSource`,
- `"replay"` → `ReplaySource` (путь берётся из переменной окружения `REPLAY_FILE`
  или по умолчанию `data/replay_coords.csv`),
- `"real"` → `RealCvSource`.

### Очередь команд (`integration/command_queue.py`)

Очередь управляет отправкой команд на робота и следит за таймаутами.

```python
RobotCommand(
    id: int,
    kind: str,                # "move" | "pick" | "place" | "home" | "stop"
    x_mm: float | None = None,
    y_mm: float | None = None,
    z_mm: float | None = None,
    timeout_ms: int = 1000,
    status: str = "pending",  # "pending" | "sent" | "ack" | "failed" | "timeout"
    error: str | None = None,
)
```

```python
queue = CommandQueue(sender=..., max_size=50)
queue.enqueue(RobotCommand(...))
queue.tick()
queue.on_ack(command_id, ok=True/False, error="...")
```

- `sender(cmd)` — функция, которая превращает `RobotCommand` в JSON‑команду
  и вызывает `SerialInterface.send_json(...)`.
- `tick()`:
  - отправляет первую `pending`‑команду в очереди;
  - проверяет таймаут для текущей `sent`‑команды.
- `on_ack(...)` вызывается при получении ответа от Arduino и завершает команду.

### Интеграционный цикл (`integration/service.py`)

Входная точка:

```python
from integration.service import run_integration_loop

run_integration_loop(mode="demo")   # "demo" | "replay" | "real"
```

Внутри `run_integration_loop` происходит следующее:

1. Создаётся источник координат в зависимости от `mode`.
2. Создаётся `CoordValidator` с границами рабочей области и лимитами скорости/времени.
3. Поднимается `SerialInterface` (реальный порт или симулятор).
4. Создаётся `CommandQueue` с отправщиком, который:
   - для `kind="move"` шлёт JSON `{"type":"move","x":..., "y":..., "z":...}`,
   - для `kind="pick"` — `{"type":"grip","close":true}`,
   - для `kind="place"` — `{"type":"grip","close":false}`,
   - для прочих — `{"type": "<kind>"}`.
5. В бесконечном цикле:
   - берётся `CookieCoord` из источника;
   - прогоняется через `CoordValidator`;
   - по валидной координате формируется `RobotCommand(kind="move", x_mm, y_mm, z_mm)`
     и ставится в очередь;
   - вызывается `queue.tick()` для отправки/таймаутов;
   - делается небольшая пауза (`sleep`), чтобы не грузить CPU.

Таким образом, **одним сервисом** можно:

- гонять реальное CV → координаты → робот;
- тестировать пайплайн на демо‑траектории кружком;
- воспроизводить записанные трассы координат с конвейера.

### Быстрые команды для запуска из терминала

В корне проекта можно запускать интеграционный сервис через `SOURCE_MODE`,
чтобы не писать Python‑код вручную:

```bash
# реальное CV (когда будет готово RealCvSource)
SOURCE_MODE=real python src/main.py

# демо-режим (кружок в рабочей области)
SOURCE_MODE=demo python src/main.py

# реплей координат из файла
SOURCE_MODE=replay python src/main.py
```

Внутри `main.py` при этом должен использоваться `SOURCE_MODE` для выбора
нужного режима и вызова `run_integration_loop(...)`.

---

## Логирование жизненного цикла и метрики

Для оценки работы пайплайна используется отдельный лог **`lifecycle.log`**
и вспомогательный скрипт анализа.

### Формат событий жизненного цикла

Каждая строка в `lifecycle.log` — это JSON:

```json
{
  "ts_ms": 1712345678901,
  "event": "queued",
  "cookie_id": 7,
  "cmd_kind": "move",
  "queue_len": 3
}
```

Основные типы событий:

- `detected` — получена координата печенья от источника (CV / demo / replay).
- `invalid` — координата отбракована валидатором (`reason_invalid`).
- `queued` — команда по этой координате поставлена в очередь (`queue_len`).
- `queue_drop` — команда выкинута из-за переполнения очереди.
- `sent` — команда отправлена на Arduino.
- `ack` / `failed` / `timeout` — результат выполнения команды.

Где это происходит:

- `integration/service.py`:
  - `detected`, `invalid` — при получении и валидации `CookieCoord`.
- `integration/command_queue.py`:
  - `queued`, `queue_drop`, `sent`, `failed`, `timeout`, `ack` — по событиям в очереди.

### Анализ метрик (FPS, latency, ошибки)

Скрипт `integration/analyze_lifecycle.py` читает `lifecycle.log` и считает:

- длительность сессии;
- FPS (сколько `detected` в секунду);
- среднюю и p95 задержку `detected → queued` по `cookie_id`;
- количество поставленных команд, ACK, ошибок и таймаутов;
- долю брака координат (`invalid`) относительно всех `detected`.

Запуск анализа (из корня проекта):

```bash
python src/integration/analyze_lifecycle.py            # анализ lifecycle.log по умолчанию
python src/integration/analyze_lifecycle.py path/to/other.log
```

Так можно быстро оценить:

- держится ли нужный FPS;
- не слишком ли большая задержка от CV до постановки команды;
- насколько много координат отбраковывается валидатором;
- как часто команды доезжают до успешного `ack` и сколько фейлов/таймаутов.

