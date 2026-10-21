# delta_cookie_packaging

Система автоматической укладки печенья дельта-роботом на конвейере.
Компьютерное зрение (YOLO) обнаруживает печенье, передаёт координаты роботу через Serial.

---

## Быстрый старт

```bash
cd delta_cookie_packaging
pip install -r requirements.txt
pip install ultralytics

# Тест CV без Arduino
python3 src/computer_vision/camera_to_arduino.py

# Ручное управление роботом (GUI)
python3 src/tools/delta_gui.py
```

Подробная инструкция по интеграции CV + Arduino: **[CV_to_ARDUINO.md](CV_to_ARDUINO.md)**

---

## Архитектура

```
Камера → YOLO → pixel_to_robot_mm → ArduinoLink → Delta Robot
                                         ↕
                                  {"type":"move","x":...}
                                  {"event":"done"}
```

---

## Структура проекта

```
delta_cookie_packaging/
├── src/
│   ├── computer_vision/         — CV: камера, YOLO, калибровка
│   │   ├── camera_to_arduino.py ← ГЛАВНЫЙ СКРИПТ интеграции
│   │   ├── test_on_media.py     ← тест модели на видео/фото
│   │   ├── camera_manager.py
│   │   ├── cookie_detector.py
│   │   ├── calibration.py
│   │   └── models/
│   │       ├── nano/best.pt
│   │       ├── small/best.pt
│   │       └── medium/best.pt
│   ├── robot_control/           — управление роботом
│   │   ├── serial_interface.py  — Serial + симулятор
│   │   ├── delta_kinematics.py  — заглушка (IK реализована в Arduino)
│   │   └── motion_planner.py
│   ├── integration/             — пайплайн CV → очередь → Serial
│   │   ├── service.py           — главный цикл интеграции
│   │   ├── sources.py           — источники координат (demo/replay/real)
│   │   ├── coord_validator.py   — валидация координат
│   │   ├── command_queue.py     — очередь команд с таймаутами
│   │   ├── contracts.py         — типы данных
│   │   ├── lifecycle.py         — JSON-лог событий
│   │   ├── analyze_lifecycle.py — анализ лога
│   │   └── RPI.py               — симулятор вакуумного захвата
│   ├── arduino/                 — прошивки Arduino
│   │   ├── Arduino_test_yprav_2_0_Worked.ino  ← рабочая прошивка
│   │   ├── Arduino_test_yprav_2.0.ino
│   │   ├── Arduino_test_yprav.ino
│   │   ├── delta_robot.ino
│   │   └── motor_control.cpp
│   ├── tools/                   — отладочные утилиты
│   │   ├── delta_gui.py         ← Tkinter GUI для ручного управления
│   │   └── rpi_vacuum_simulator.py
│   ├── system/
│   │   ├── main_controller.py
│   │   └── logger.py
│   └── main.py
├── CV_to_ARDUINO.md   — документация интеграции CV + Arduino
├── README.md
└── requirements.txt
```

---

## Модули

### `src/computer_vision/`
YOLO-детекция через веб-камеру. Модель обнаруживает печенье, вычисляет координаты в мм в системе робота. Три набора весов: `nano`, `small`, `medium` (по умолчанию — medium).

### `src/robot_control/`
Serial-интерфейс к Arduino. Поддерживает реальный порт и симулятор (fallback если Arduino не подключён). Обратная кинематика реализована на стороне Arduino (прошивка принимает XYZ в мм, сама считает углы).

### `src/arduino/`
Прошивка дельта-робота. Рабочая версия: `Arduino_test_yprav_2_0_Worked.ino`.
- Библиотеки: `AccelStepper`, `MultiStepper`, `ArduinoJson`, `Servo`
- Протокол: JSON over UART 115200
- Рабочая зона: X/Y `±180 мм`, Z `500–900 мм`
- Геометрия: `BASE_RADIUS=68.4`, `UPPER_ARM=355`, `LOWER_ARM=710` мм

### `src/integration/`
Пайплайн для связки CV → валидатор координат → очередь команд → Serial. Поддерживает режимы `demo` (круговое движение), `replay` (CSV-файл), `real` (реальное CV).

### `src/tools/`
Отладочные утилиты. `delta_gui.py` — Tkinter GUI для ручного управления роботом (setpos, move, nudge, grip, raw jog). Раньше лежал в корне как `Python_Connect.py`.

---

## История изменений структуры

| Действие | Было | Стало |
|---|---|---|
| Перемещён + переименован | `Python_Connect.py` (корень) | `src/tools/delta_gui.py` |
| Перемещён + переименован | `Serial_last(now)_version.py` (корень) | `src/tools/rpi_vacuum_simulator.py` |
| Создана папка | — | `src/tools/` |

---

## Зависимости

```
numpy
opencv-contrib-python
opencv-python
pyserial
ultralytics        # YOLO (не в requirements.txt, установить отдельно)
```

Arduino-библиотеки (установить через Library Manager):
- `AccelStepper`
- `MultiStepper`
- `ArduinoJson`
- `Servo` (встроенная)
