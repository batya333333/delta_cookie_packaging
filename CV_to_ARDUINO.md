# CV → Arduino: интеграция компьютерного зрения и дельта-робота

## Статус

Интеграция выполнена и протестирована. YOLO-детекция работает, подключение к Arduino проверено.

---

## Что было сделано

### 1. Исправлен главный скрипт `src/computer_vision/camera_to_arduino.py`

**Было (не работало):**
- `MODEL_PATH = "runs/detect/train6/weights/best.pt"` — путь не существовал
- JSON отправлял произвольный пакет `{id, x, y, z, vx, conf, ts, ...}` — Arduino отвечал `{"error":"UNKNOWN_COMMAND"}`
- Не было `setpos` перед первым `move` — Arduino отвечал `{"error":"NEED_SETPOS"}`
- `z_mm = COOKIE_THICKNESS_MM = 8.0` — всегда выходило за рабочую зону Arduino `[500, 900]`
- Нет управления потоком — CV заваливал Arduino командами на каждый кадр, буфер переполнялся
- `_find_arduino()` цеплялся к любому первому порту (в т.ч. `/dev/cu.debug-console`)
- `np.hstack` падал если камера возвращала кадр не 480px высотой

**Стало (работает):**
- `MODEL_PATH` вычисляется через `Path(__file__).parent / "models" / "medium" / "best.pt"`
- Класс `ArduinoLink` — асинхронный reader в отдельном треде, `threading.Event` для flow control
- На старте отправляется `{"type":"setpos","x":0,"y":0,"z":700}`, скрипт ждёт подтверждения
- `move` отправляет `{"type":"move","x":...,"y":...,"z":620.0}` — Z в рабочей зоне [500–900]
- Flow control: следующая команда отправляется только после `{"event":"done"}` от Arduino
- `_find_arduino()` ищет только по VID/описанию (Arduino, CH340, CP210x, FTDI), не берёт системные порты
- Высота панели берётся из реального кадра `fh, fw = frame.shape[:2]`

### 2. Класс `ArduinoLink` — протокол совместим с прошивкой `Arduino_test_yprav_2_0_Worked.ino`

| Python-метод | JSON на Arduino | Ответ Arduino |
|---|---|---|
| `setpos(0, 0, 700)` | `{"type":"setpos","x":0.0,"y":0.0,"z":700.0}` | `{"status":"position_synced","z":700.0}` |
| `move(x, y, z)` | `{"type":"move","x":x,"y":y,"z":z}` | `{"status":"moving","z":z}` → `{"event":"done"}` |
| `grip(close=True)` | `{"type":"grip","close":true}` | `{"status":"grip_ok"}` |
| `grip(close=False)` | `{"type":"grip","close":false}` | `{"status":"grip_ok"}` |
| `stop()` | `{"type":"stop"}` | `{"status":"stopped"}` |

### 3. Класс `PickMachine` — автомат pick-and-place

Конечный автомат для полного цикла захвата:

```
start(x, y)
  → WAIT_APPROACH  move(x, y, Z_APPROACH=620)
  → WAIT_LOWER     move(x, y, Z_PICK=560)
  → WAIT_GRIP      grip(close=True)
  → WAIT_LIFT      move(x, y, Z_APPROACH)
  → WAIT_DROP      move(DROP_X, DROP_Y, Z_APPROACH)
  → WAIT_RELEASE   grip(close=False)
  → IDLE
```

Каждый переход — только после `{"event":"done"}` или `{"status":"grip_ok"}` от Arduino.

### 4. Исправлен integration pipeline (`src/integration/`)

| Файл | Что исправлено |
|---|---|
| `service.py` | Дефолтные границы X/Y `[-180, +180]`, Z `[500, 900]` — совпадают с Arduino. Z команды move = `620.0 мм` (а не `coord.z_mm = 8 мм`) |
| `sources.py` | `CircleDemoSource`: центр `(0, 0)` вместо `(150, 150)`, z = `620.0` мм, радиус `80 мм` |
| `test_on_media.py` | MODEL_PATH и CALIBRATION_FILE через `__file__` |

### 5. Реорганизация файлов

| Было (корень проекта) | Стало |
|---|---|
| `Python_Connect.py` | `src/tools/delta_gui.py` |
| `Serial_last(now)_version.py` | `src/tools/rpi_vacuum_simulator.py` |

Создана папка `src/tools/` для отладочных утилит.

---

## Структура проекта (актуальная)

```
delta_cookie_packaging/
├── src/
│   ├── computer_vision/
│   │   ├── camera_to_arduino.py   ← ГЛАВНЫЙ СКРИПТ (CV + Arduino)
│   │   ├── test_on_media.py       ← тест модели на видео/фото
│   │   ├── camera_manager.py
│   │   ├── cookie_detector.py
│   │   ├── calibration.py
│   │   └── models/
│   │       ├── nano/best.pt
│   │       ├── small/best.pt
│   │       └── medium/best.pt     ← используется по умолчанию
│   ├── robot_control/
│   │   ├── serial_interface.py
│   │   ├── delta_kinematics.py
│   │   └── motion_planner.py
│   ├── integration/
│   │   ├── service.py
│   │   ├── sources.py
│   │   ├── coord_validator.py
│   │   ├── command_queue.py
│   │   ├── contracts.py
│   │   ├── lifecycle.py
│   │   ├── analyze_lifecycle.py
│   │   └── RPI.py
│   ├── arduino/
│   │   └── Arduino_test_yprav_2_0_Worked.ino   ← рабочая прошивка
│   ├── tools/
│   │   ├── delta_gui.py           ← Tkinter GUI для ручного управления
│   │   └── rpi_vacuum_simulator.py
│   ├── system/
│   │   ├── main_controller.py
│   │   └── logger.py
│   └── main.py
├── CV_to_ARDUINO.md               ← этот файл
├── README.md
└── requirements.txt
```

---

## Как запускать

### Требования

```bash
cd delta_cookie_packaging
pip install -r requirements.txt
pip install ultralytics
```

### Тест CV без Arduino

```bash
python3 src/computer_vision/camera_to_arduino.py
```

Скрипт запустится без Arduino (`SERIAL OFFLINE` в HUD). Проверяет:
- загрузку модели YOLO
- работу камеры
- детекцию и трекинг объектов
- пересчёт пикселей в миллиметры

Если камера не открывается — поменяй `CAMERA_INDEX = 1` в начале файла.

### Тест CV + Arduino (MOVE-ONLY)

1. Загрузи `src/arduino/Arduino_test_yprav_2_0_Worked.ino` на плату
2. Закрой Arduino IDE (освободи порт)
3. Запусти:

```bash
python3 src/computer_vision/camera_to_arduino.py
```

В консоли должно появиться:
```
[OK] Arduino: /dev/tty.usbmodemXXXX @ 115200
[INFO] Синхронизация позиции Arduino...
[OK] Arduino готов к работе
[MOVE] → (+12.5, -8.3, 620.0) мм  ID=1  conf=0.87
```

Робот будет двигаться к каждому обнаруженному объекту.

### Полный цикл pick-and-place

В начале файла `camera_to_arduino.py` измени:

```python
PICK_MODE = True   # было False
Z_PICK    = 560.0  # откалибруй под реальную высоту конвейера
```

Порядок калибровки `Z_PICK`:
1. Запусти в `PICK_MODE = False`
2. Поставь объект на конвейер
3. Через `src/tools/delta_gui.py` вручную опусти робот до касания объекта
4. Прочитай Z из статуса — это и есть твой `Z_PICK`

### Тест модели на видео/фото (без камеры и Arduino)

```bash
python3 src/computer_vision/test_on_media.py
```

Поменяй `MODE = "video"` или `MODE = "photo"` и укажи путь к файлу в начале скрипта.

### Ручное управление роботом (GUI)

```bash
python3 src/tools/delta_gui.py
```

Tkinter-интерфейс для ручного setpos/move/nudge/grip/raw jog.

---

## Ключевые параметры (camera_to_arduino.py)

| Параметр | Значение | Описание |
|---|---|---|
| `MODEL_PATH` | `models/medium/best.pt` | Путь к весам YOLO |
| `CAMERA_INDEX` | `0` | Индекс камеры |
| `CAMERA_HEIGHT_MM` | `400.0` | Высота камеры над конвейером |
| `SERIAL_PORT` | `None` | None = автопоиск Arduino |
| `Z_HOME` | `700.0` | Стартовая позиция синхронизации |
| `Z_APPROACH` | `620.0` | Высота XY-перемещений |
| `Z_PICK` | `560.0` | Высота захвата (калибровать!) |
| `XY_LIMIT_MM` | `160.0` | Мягкий предел рабочей зоны XY |
| `PICK_MODE` | `False` | False = тест, True = pick-and-place |

---

## Рабочая зона Arduino

Из прошивки `Arduino_test_yprav_2_0_Worked.ino`:

```
X: [-180, +180] мм   (центр кадра = 0)
Y: [-180, +180] мм   (центр кадра = 0)
Z: [500,   900] мм   (больше Z = выше, Z_HOME = 700)
```
