"""
delta_link.py — единый канал связи с дельта-роботом.

Один класс на весь проект: им пользуются и GUI (src/tools/delta_gui.py),
и компьютерное зрение (src/computer_vision/camera_to_arduino.py),
и интеграционный пайплайн (src/integration/service.py).

Раньше у каждого модуля был свой Serial-класс (DeltaSerial в GUI,
ArduinoLink в CV, SerialInterface в integration) — с разными протоколами
и разной трактовкой ответов. Теперь протокол один и живёт здесь.

Прошивка: src/arduino/Arduino_test_yprav_2_0_Worked (v3.0+)

Система координат (как в прошивке):
    X, Y — мм, 0,0 = центр рабочей зоны
    Z    — мм, МЕНЬШЕ = ВЫШЕ, БОЛЬШЕ = НИЖЕ (Z_HOME = 700)
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # pyserial не установлен — работаем в оффлайне/симуляции
    serial = None
    list_ports = None


BAUDRATE = 115200
READ_TIMEOUT = 0.05
BOOT_DELAY_S = 2.0          # Arduino перезагружается при открытии порта

# Ключевые слова и VID USB-Serial мостов, по которым ищем плату.
_PORT_KEYWORDS = ("arduino", "ch340", "ch910", "cp210", "usb serial", "ftdi", "wch")
_PORT_VIDS = ("2341", "2a03", "1a86", "10c4", "0403")


# Псевдо-порты macOS/Windows, которые платой не являются никогда.
_SYSTEM_PORT_MARKERS = ("debug-console", "bluetooth", "wlan-debug")


def is_system_port(device: str) -> bool:
    """/dev/cu.debug-console, Bluetooth и прочее — это не плата."""
    low = (device or "").lower()
    return any(marker in low for marker in _SYSTEM_PORT_MARKERS)


def list_serial_ports() -> list[tuple[str, str]]:
    """
    Список (device, description). Сначала похожие на плату, системные — в конце.
    Раньше порядок был как у ОС, и первым оказывался /dev/cu.debug-console:
    GUI подставлял его по умолчанию, команды уходили в никуда.
    """
    if list_ports is None:
        return []
    board = find_arduino()
    items = [(p.device, p.description or p.device) for p in list_ports.comports()]

    def rank(item):
        device = item[0]
        if device == board:
            return 0
        return 2 if is_system_port(device) else 1

    return sorted(items, key=rank)


def find_arduino() -> Optional[str]:
    """
    Автопоиск платы. Системные порты (/dev/cu.debug-console, Bluetooth)
    сознательно не возвращаем — раньше скрипт цеплялся именно к ним.
    """
    if list_ports is None:
        return None
    for p in list_ports.comports():
        desc = (p.description or "").lower()
        hwid = (p.hwid or "").lower()
        dev = (p.device or "").lower()
        if "bluetooth" in dev or "debug-console" in dev:
            continue
        if any(k in desc for k in _PORT_KEYWORDS):
            return p.device
        if any(v in hwid for v in _PORT_VIDS):
            return p.device
    return None


@dataclass
class RobotState:
    """Зеркало состояния робота на стороне Python."""
    x: float = 0.0
    y: float = 0.0
    z: float = 700.0
    synced: bool = False
    moving: bool = False
    queue: int = 0
    vacuum: bool = False
    firmware: str = ""
    # Лимиты рабочей зоны. Дефолты совпадают с прошивкой, но после
    # команды info() заменяются на реальные значения от Arduino.
    x_limit: float = 350.0
    y_limit: float = 350.0
    z_min: float = 450.0
    z_max: float = 1000.0
    z_home: float = 700.0
    angle_min: float = -50.0       # механический предел плеча, °
    angle_max: float = 75.0
    speed: float = 600.0           # потолок по валу, об/мин
    feed: float = 150.0            # скорость платформы, мм/с (прошивка 3.2+)
    ramp: int = 120                # время разгона, мс
    gear: float = 1.0              # редуктор мотор→плечо (ESP32-прошивка)
    base_r: float = 68.4           # геометрия (3.7+): от центра до оси мотора, мм
    eff_r: float = 28.8            # радиус платформы до шарниров тяг, мм
    upper_arm: float = 300.0       # плечо между центрами шарниров, мм
    lower_arm: float = 510.0       # тяга между центрами шарниров, мм
    motor_dir: tuple = (-1, -1, -1)  # знаки направления моторов
    current_ma: int = 0            # рабочий ток драйверов, мА (0 = не задавали)
    hold_percent: int = 0          # ток удержания, % (0 = не задавали)
    driver_mode: int = -1          # режим драйвера 0..5 (-1 = не задавали)
    current_ack: tuple = (0, 0, 0) # какие драйверы подтвердили настройку тока
    # Контроль позиционирования по энкодерам (после каждого движения)
    encoder: tuple = (0, 0, 0)         # тики энкодеров
    enc_err_pulses: tuple = (0.0, 0.0, 0.0)   # факт − задание, импульсы
    actual_angles: Optional[tuple] = None     # фактические углы плеч, °
    actual_xyz: Optional[tuple] = None        # X/Y/Z по энкодерам (прямая кинематика)
    pos_error_mm: Optional[float] = None      # расстояние факт↔задание
    verify_on: bool = True
    err_limit_pulses: float = 4.0
    last_position_warning: str = ""
    autofix: bool = True           # плата докручивает промах после движения (3.2+)
    guard_deg: float = 0.0         # сторож упора: порог ошибки вала, ° (3.5; 0 = выключен)
    retract_deg: float = 3.0       # отвод плеч вверх после упора, ° плеча
    desync_pulses: float = 20.0    # сдвиг валов в покое, при котором плата сбрасывает синхронизацию
    bump_pin: int = -1             # GPIO концевика-бампера, −1 = нет
    floor_mm: float = 100.0        # минимальный просвет под платформой по дальномеру, мм; 0 = защита выключена
    ceil_mm: float = 600.0         # максимальный просвет: выше платформа не поднимается; 0 = без потолка
    vac_active_low: bool = False   # реле присоски включается низким уровнем
    sag_on: bool = False           # карта просадки по X/Y включена в кинематике платы
    sag_span: float = 150.0        # полусторона квадрата карты, мм
    sag_grid: tuple = ()           # 49 поправок, мм (сетка 7×7)
    floor_ref: float = 0.0         # уровень пола в координатах платы (Z + просвет); 0 = не измерен
    floor_level: float = 0.0       # измеренный уровень пола, машинная постоянная; 0 = не задан
    tof_mm: int = -1               # зазор под платформой по дальномеру, мм; −1 = нет цели/нет датчика
    tof_raw_mm: int = -1           # сырой замер датчика до поправки монтажа, мм
    tof_off_mm: float = 0.0        # поправка монтажа: сколько вычитается из замера
    tof_ok: bool = False           # дальномер отвечает
    tilt_deg: float = -1.0         # наклон платформы от опоры, °; −1 = нет акселерометра
    imu_ok: bool = False           # акселерометр отвечает
    imu_roll: float = 0.0          # крен от опоры, °
    imu_pitch: float = 0.0         # тангаж от опоры, °
    imu_vib: float = 0.0           # тряска: отклонение модуля ускорения от 1 g
    last_floor: str = ""           # последнее срабатывание защиты по просвету (низ или потолок)
    stalls: int = 0                # сколько упоров поймала плата с включения
    shaft_max_deg: float = 0.0     # максимум ошибки вала за последнее движение (телеметрия сторожа)
    last_stall: str = ""           # описание последнего упора
    restored: str = ""             # как плата восстановила позу при загрузке (3.6)
    boot_ref: str = ""             # 3.8: при неудачном восстановлении опора энкодеров сохранена ("kept") или нет ("none")
    enc_t: float = 0.0             # когда пришли последние углы плеч по энкодерам (time.time)
    enc_ref: Optional[bool] = None # 3.8 info: опора энкодеров годна для adopt (None — плата не сообщает)
    fix_passes: int = 0            # сколько проходов подгона было в последнем done
    enc_live: bool = False         # последние энкодеры — из опроса в покое, не после движения
    motors_held: bool = True       # False после «отпустить моторы»: плечи можно двигать рукой
    steps_per_deg: float = 0.0     # импульсов на градус плеча
    config_saved: bool = False     # параметры лежат в памяти платы
    queue_size: int = 12
    limits_from_firmware: bool = False

    def pose_text(self) -> str:
        return (f"x={self.x:.1f}  y={self.y:.1f}  z={self.z:.1f}  |  "
                f"synced={str(self.synced).lower()}  moving={str(self.moving).lower()}  "
                f"queue={self.queue}  vac={str(self.vacuum).lower()}")


@dataclass
class _Pending:
    """Ожидание подтверждения конкретной команды по её id."""
    event: threading.Event = field(default_factory=threading.Event)
    error: Optional[str] = None


RESULTS_KEEP = 64        # сколько последних результатов команд помнить (id → "" или текст ошибки)


class DeltaLink:
    """
    Асинхронный JSON-канал к прошивке дельта-робота.

    on_line(direction, text) — колбэк для лога: direction = "TX" | "RX" | "INFO"
    on_message(dict)         — колбэк на каждый разобранный JSON-ответ
    on_state(RobotState)     — колбэк на изменение состояния

    Колбэки вызываются из фонового треда: в Tkinter их результат
    нужно прокидывать через queue.Queue, что GUI и делает.
    """

    def __init__(
        self,
        on_line: Optional[Callable[[str, str], None]] = None,
        on_message: Optional[Callable[[dict], None]] = None,
        on_state: Optional[Callable[[RobotState], None]] = None,
    ):
        self.ser = None
        self.state = RobotState()
        self.on_line = on_line
        self.on_message = on_message
        self.on_state = on_state

        self.port: Optional[str] = None
        self.simulated = False

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._reader: Optional[threading.Thread] = None
        self._pending: dict[int, _Pending] = {}
        self._results: dict = {}          # id → '' (успех) | текст ошибки; последние RESULTS_KEEP
        self._sim_gen = 0                 # поколение симулятора: stop/disconnect отменяют отложенные ответы
        self.connected_at = 0.0
        self._next_id = 1
        self._id_lock = threading.Lock()

        # ready = робот не занят и готов принять следующую команду.
        self.ready = threading.Event()
        self.ready.set()
        self.last_error: Optional[str] = None
        self.rx_count = 0        # сколько строк реально пришло от платы
        self.on_drivers: Optional[Callable[[dict], None]] = None   # колбэк на {"type":"drv"}
        self.last_drivers: dict = {}
        self._drv_buffer: dict = {}

    # ------------------------------------------------------------------
    # Подключение
    # ------------------------------------------------------------------
    @property
    def connected(self) -> bool:
        if self.simulated:
            return True
        return self.ser is not None and getattr(self.ser, "is_open", False)

    def ports(self) -> list[tuple[str, str]]:
        return list_serial_ports()

    def connect(self, port: Optional[str] = None, baud: int = BAUDRATE) -> bool:
        self.last_error = None
        self.connected_at = time.time()
        """
        Подключается к плате. port=None → автопоиск.
        Возвращает True при успехе. Исключения наружу не летят —
        GUI и CV одинаково умеют работать в оффлайне.
        """
        self.disconnect()

        if serial is None:
            self._log("INFO", "pyserial не установлен: pip install pyserial")
            return False

        port = port or find_arduino()
        if not port:
            self._log("INFO", "Arduino не найден среди COM-портов")
            return False

        try:
            self.ser = serial.Serial(port, baud, timeout=READ_TIMEOUT)
        except Exception as exc:
            self._log("INFO", f"Не удалось открыть {port}: {exc}")
            self.ser = None
            return False

        self.port = port
        self.rx_count = 0
        self._stop_evt.clear()
        time.sleep(BOOT_DELAY_S)
        try:
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()
        except Exception:
            pass

        self._reader = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader.start()
        self.ready.set()
        self._log("INFO", f"Подключено: {port} @ {baud}")

        # Плата сбрасывается по DTR при открытии порта, и первый запрос может
        # уйти, пока она ещё грузится. Поэтому спрашиваем info несколько раз,
        # пока не ответит: иначе GUI остался бы без лимитов и версии прошивки.
        for pause in (0.5, 0.7, 0.9):
            self.info()
            deadline = time.time() + pause
            while time.time() < deadline:
                if self.rx_count:
                    return True
                time.sleep(0.05)
        self._log("INFO", "Плата не ответила на info — проверь, тот ли это порт")
        return True

    def connect_simulated(self) -> bool:
        self.last_error = None
        self.connected_at = time.time()
        """
        Оффлайн-режим: команды не уходят в порт, но состояние обновляется,
        а на move приходит эмулированный done. Нужен, чтобы прогонять GUI
        и CV без железа.
        """
        self.disconnect()
        self.simulated = True
        self.port = "SIMULATOR"
        self.state.synced = False
        self.ready.set()
        self._log("INFO", "Симулятор робота (без Arduino)")
        self.info()           # как настоящая плата: сразу отдаёт свои параметры
        return True

    def disconnect(self) -> None:
        self._stop_evt.set()
        if self._reader and self._reader.is_alive():
            self._reader.join(timeout=0.6)
        self._reader = None

        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
        self.ser = None
        self.simulated = False
        self.port = None
        # Старая синхронизация и очередь к новой плате не относятся: после
        # подключения спросим status, и плата скажет, есть ли у неё SetPos.
        st = self.state
        st.synced = False
        st.moving = False
        st.queue = 0
        st.firmware = ""
        self.ready.set()
        self._sim_gen += 1                       # отложенные ответы симулятора больше не нужны
        self._fail_pending("DISCONNECTED")

    # Совместимость со старым кодом
    close = disconnect
    is_connected = property(lambda self: self.connected)

    # ------------------------------------------------------------------
    # Приём
    # ------------------------------------------------------------------
    def _reader_loop(self) -> None:
        buf = b""
        while not self._stop_evt.is_set() and self.ser is not None:
            try:
                chunk = self.ser.readline()
                if not chunk:
                    continue
                buf += chunk
                if not buf.endswith(b"\n"):
                    continue
                for raw in buf.splitlines():
                    line = raw.decode("utf-8", errors="replace").strip()
                    if line:
                        self._handle_line(line)
                buf = b""
            except Exception as exc:
                if not self._stop_evt.is_set():
                    self._log("INFO", f"Serial error: {exc}")
                time.sleep(0.2)

    def _handle_line(self, line: str) -> None:
        self.rx_count += 1
        self._log("RX", line)

        if not (line.startswith("{") and line.endswith("}")):
            return                      # прошивка печатает и обычный текст help
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            return

        self._apply_message(msg)

        if self.on_message:
            try:
                self.on_message(msg)
            except Exception:
                pass

    def _apply_geometry(self, msg: dict) -> None:
        """Геометрия от платы (3.7+): в состояние и в кинематику всего процесса."""
        st = self.state
        got = {}
        for key, attr in (("base_r", "base_r"), ("eff_r", "eff_r"),
                          ("upper", "upper_arm"), ("lower", "lower_arm")):
            if key in msg:
                try:
                    got[key] = float(msg[key])
                except (TypeError, ValueError):
                    continue
                setattr(st, attr, got[key])
        from .delta_kinematics import GEOMETRY_DEFAULTS, set_geometry
        if not got and msg.get("status") == "info":
            # прошивка до 3.7 геометрию не шлёт — у неё заводская, зашитая в код
            got = dict(GEOMETRY_DEFAULTS)
            st.base_r, st.eff_r = got["base_r"], got["eff_r"]
            st.upper_arm, st.lower_arm = got["upper"], got["lower"]
        if got:
            set_geometry(**got)

    def _apply_message(self, msg: dict) -> None:
        st = self.state
        changed = True

        # ответы диагностики драйверов собираем в словарь {1: {...}, 2: {...}, 3: {...}}
        if "drv" in msg and isinstance(msg["drv"], int):
            self._drv_buffer[msg["drv"]] = msg
            return
        if msg.get("status") == "drv_end":
            self.last_drivers = dict(self._drv_buffer)
            self._drv_buffer = {}
            if self.on_drivers:
                try:
                    self.on_drivers(self.last_drivers)
                except Exception as exc:          # ошибку обработчика не глотаем молча — в лог пульта
                    self._log("er", f"обработка ответа драйверов: {type(exc).__name__}: {exc}")
            return

        status = msg.get("status", "")
        event = msg.get("event", "")
        error = msg.get("error")

        for key in ("x", "y", "z"):
            if key in msg:
                try:
                    setattr(st, key, float(msg[key]))
                except (TypeError, ValueError):
                    pass
        if "q" in msg:
            try:
                st.queue = int(msg["q"])
            except (TypeError, ValueError):
                pass
        if "synced" in msg:
            st.synced = bool(msg["synced"])
        if "moving" in msg:
            st.moving = bool(msg["moving"])
        if "vac" in msg:
            st.vacuum = bool(msg["vac"])
        if "fw" in msg:
            st.firmware = str(msg["fw"])
        if status == "ready":
            st.restored = str(msg.get("restored", ""))
            st.boot_ref = str(msg.get("ref", ""))
            st.enc_ref = (msg.get("ref") == "kept") if "ref" in msg else None
        if "enc_ref" in msg:
            st.enc_ref = bool(msg["enc_ref"])

        if status == "current_ok":
            st.current_ma = int(msg.get("ma", st.current_ma))
            st.hold_percent = int(msg.get("hold", st.hold_percent))
            st.driver_mode = int(msg.get("drvmode", st.driver_mode))
            if isinstance(msg.get("ack"), list):
                st.current_ack = tuple(int(v) for v in msg["ack"])
            if "saved" in msg:
                st.config_saved = bool(msg["saved"])
            self.ready.set()

        if status in ("info", "limits_ok", "limits_reset", "config_saved", "config_ok"):
            if "ma" in msg:
                st.current_ma = int(msg["ma"])
            if "hold" in msg:
                st.hold_percent = int(msg["hold"])
            if "drvmode" in msg:
                st.driver_mode = int(msg["drvmode"])
            # Все эти ответы несут актуальные параметры рабочей области
            st.x_limit = float(msg.get("xlim", st.x_limit))
            st.y_limit = float(msg.get("ylim", st.y_limit))
            st.z_min = float(msg.get("zmin", st.z_min))
            st.z_max = float(msg.get("zmax", st.z_max))
            st.z_home = float(msg.get("zhome", st.z_home))
            st.angle_min = float(msg.get("amin", st.angle_min))
            st.angle_max = float(msg.get("amax", st.angle_max))
            st.speed = float(msg.get("speed", st.speed))
            st.feed = float(msg.get("feed", st.feed))
            st.ramp = int(msg.get("ramp", st.ramp))
            st.gear = float(msg.get("gear", st.gear))
            self._apply_geometry(msg)
            st.steps_per_deg = float(msg.get("steps_per_deg", st.steps_per_deg))
            if isinstance(msg.get("dir"), list) and len(msg["dir"]) == 3:
                st.motor_dir = tuple(int(v) for v in msg["dir"])
            if "saved" in msg:
                st.config_saved = bool(msg["saved"])
            if "queue" in msg:
                st.queue_size = int(msg["queue"])
            if status == "info" or "xlim" in msg:
                st.limits_from_firmware = True
            if status != "info":
                self.ready.set()

        elif status == "position_synced":
            self.last_error = None
            st.synced = True
            st.moving = False
            self.ready.set()

        elif status == "moving":
            st.moving = True
            self.ready.clear()

        elif status in ("grip_ok", "vacuum", "stopped",
                        "queue_cleared", "test_done", "ready"):
            if status == "stopped":
                st.moving = False
                st.synced = False
                st.queue = 0
                self._fail_pending("STOPPED")
            if status == "ready":
                # плата перезагрузилась (watchdog, питание, прошивка): позиция — только если сама восстановила
                st.moving = False
                st.synced = bool(msg.get("synced"))
                st.queue = 0
                self.last_error = "REBOOT"
                self._fail_pending("REBOOT")
            if status == "vacuum":
                st.vacuum = bool(msg.get("on", st.vacuum))
            self.ready.set()

        elif status == "raw_moving":
            st.synced = False
            st.moving = True

        elif status == "motors_enabled":
            st.motors_held = bool(msg.get("on", True))
            self.ready.set()

        if "held" in msg:
            st.motors_held = bool(msg["held"])
        if "autofix" in msg and status in ("info", "config_ok"):
            st.autofix = bool(msg["autofix"])
        if status == "sag":
            st.sag_on = bool(msg.get("on", st.sag_on))
            try: st.sag_span = float(msg.get("span", st.sag_span))
            except (TypeError, ValueError): pass
            if isinstance(msg.get("grid"), list):
                try: st.sag_grid = tuple(float(v) for v in msg["grid"])
                except (TypeError, ValueError): pass
        if status in ("info", "config_ok"):
            if "vac_low" in msg: st.vac_active_low = bool(msg["vac_low"])
        if status == "info":
            if "sag_on" in msg: st.sag_on = bool(msg["sag_on"])
            try: st.floor_ref = float(msg.get("floor_ref", st.floor_ref))
            except (TypeError, ValueError): pass
            try: st.floor_level = float(msg.get("floor_level", st.floor_level))
            except (TypeError, ValueError): pass
            try: st.sag_span = float(msg.get("sag_span", st.sag_span))
            except (TypeError, ValueError): pass
        if status in ("info", "config_ok"):
            for key, attr, cast in (("guard", "guard_deg", float), ("retract", "retract_deg", float),
                                    ("desync", "desync_pulses", float), ("bump", "bump_pin", int), ("stalls", "stalls", int),
                                    ("floor", "floor_mm", float), ("ceil", "ceil_mm", float),
                                    ("tof_off", "tof_off_mm", float)):
                if key in msg:
                    try: setattr(st, attr, cast(msg[key]))
                    except (TypeError, ValueError): pass
        if "tof" in msg:
            try: st.tof_mm = int(msg["tof"])
            except (TypeError, ValueError): pass
        if "tilt" in msg:
            try: st.tilt_deg = float(msg["tilt"])
            except (TypeError, ValueError): pass
        if status in ("info", "imu"):
            if "tof_ok" in msg: st.tof_ok = bool(msg["tof_ok"])
            if "imu_ok" in msg: st.imu_ok = bool(msg["imu_ok"])
        if status == "imu":
            st.imu_ok = bool(msg.get("ok", st.imu_ok))
            for key, attr in (("roll", "imu_roll"), ("pitch", "imu_pitch"), ("vib", "imu_vib")):
                try: setattr(st, attr, float(msg[key]))
                except (KeyError, TypeError, ValueError): pass
            if st.imu_ok:
                st.tilt_deg = max(abs(st.imu_roll), abs(st.imu_pitch))
        if status == "tof":
            # ответ дальномера несёт дистанцию в "mm" (в status/info она приходит как "tof")
            st.tof_ok = bool(msg.get("ok", st.tof_ok))
            for key, attr, cast in (("mm", "tof_mm", int), ("raw", "tof_raw_mm", int), ("off", "tof_off_mm", float)):
                try: setattr(st, attr, cast(msg[key]))
                except (KeyError, TypeError, ValueError): pass
        if "shaft_max_deg" in msg:
            try: st.shaft_max_deg = float(msg["shaft_max_deg"])
            except (TypeError, ValueError): pass

        if isinstance(msg.get("enc"), list) and len(msg["enc"]) == 3:
            # done / verify / enc с энкодерами — считаем факт
            st.enc_live = (event == "enc")
            try:
                st.encoder = tuple(int(v) for v in msg["enc"])
                st.enc_err_pulses = tuple(float(v) for v in msg.get("err", (0, 0, 0)))
                if isinstance(msg.get("ang"), list) and len(msg["ang"]) == 3:
                    self._set_angles(msg["ang"])
            except (TypeError, ValueError):
                pass
        elif status == "ready" and isinstance(msg.get("ang"), list) and len(msg["ang"]) == 3:
            try:                                     # 3.8: углы по сохранённой опоре — пульт проверит их камерой
                self._set_angles(msg["ang"])
            except (TypeError, ValueError):
                pass
        if "verify" in msg and status in ("info", "config_ok"):
            st.verify_on = bool(msg["verify"])
        if "errlimit" in msg:
            try: st.err_limit_pulses = float(msg["errlimit"])
            except (TypeError, ValueError): pass
        if msg.get("warn") == "POSITION_ERROR":
            st.last_position_warning = (f"мотор {msg.get('motor')}: отстал на "
                                        f"{float(msg.get('err_pulses', 0)):+.1f} имп "
                                        f"({float(msg.get('err_deg', 0)):+.2f}° плеча)")

        if event == "done":
            st.moving = False
            try:
                st.fix_passes = int(msg.get("fix", 0))
            except (TypeError, ValueError):
                st.fix_passes = 0
            self.ready.set()
        elif event == "step":
            st.moving = False
        elif event in ("stall", "desync"):
            # плата остановилась и забыла позу: всё, что ждало done, отпускаем с ошибкой
            st.moving = False
            st.synced = False
            st.queue = 0
            st.stalls = st.stalls + 1 if event == "stall" else st.stalls
            st.last_stall = (f"упор ({msg.get('why', '?')}), мотор {msg.get('motor', '?')}, ошибка вала "
                             f"{float(msg.get('shaft_err_deg', 0) or 0):.1f}°" if event == "stall"
                             else f"валы сдвинулись в покое: мотор {msg.get('motor', '?')}, {float(msg.get('err_pulses', 0) or 0):.0f} имп")
            self.last_error = "STALL" if event == "stall" else "DESYNC"
            self.ready.set()
            self._fail_pending(self.last_error)
        elif event == "floor":
            # защита по дальномеру: просвет под платформой меньше порога
            try: mm = int(msg.get("mm", -1))
            except (TypeError, ValueError): mm = -1
            try: lim = float(msg.get("limit", st.floor_mm))
            except (TypeError, ValueError): lim = st.floor_mm
            why = str(msg.get("why", ""))
            st.tof_mm = mm
            st.last_floor = (f"под платформой {mm} мм при пороге {lim:.0f} мм"
                             + (" — ход вниз отклонён" if why == "block" else " — остановка на ходу"))
        elif event == "ceil":
            try: mm = int(msg.get("mm", -1))
            except (TypeError, ValueError): mm = -1
            try: lim = float(msg.get("limit", st.ceil_mm))
            except (TypeError, ValueError): lim = st.ceil_mm
            st.tof_mm = mm
            st.last_floor = (f"просвет {mm} мм при потолке {lim:.0f} мм"
                             + (" — подъём отклонён" if msg.get("why") == "block" else " — остановка на подъёме"))
        elif event == "tof_desync":
            # плата сбросила синхронизацию сама: просвет разошёлся с позой
            st.moving = False
            st.synced = False
            st.queue = 0
            st.last_stall = (f"просвет {msg.get('mm', '?')} мм вместо ожидаемых {msg.get('expect', '?')} — "
                             "платформа уехала мимо ведома платы")
            self.last_error = "TOF_DESYNC"
            self.ready.set()
            self._fail_pending("TOF_DESYNC")
        elif event in ("tof_lost", "tof_back"):
            st.tof_ok = (event == "tof_back")
            if not st.tof_ok: st.tof_mm = -1
        elif event in ("imu_lost", "imu_back"):
            st.imu_ok = (event == "imu_back")
            if not st.imu_ok: st.tilt_deg = -1.0
        elif event == "stall_done":
            st.moving = False
            st.synced = False
            self.ready.set()

        if error:
            self.last_error = str(error)
            if error == "NEED_SETPOS":
                st.synced = False          # плата отказывает в координатах — синхронизации нет
            self.ready.set()
            if error == "MOVE_TIMEOUT":
                st.moving = False
                st.synced = False
                st.queue = 0
                self._fail_pending("MOVE_TIMEOUT")

        # разбудить того, кто ждёт конкретный id
        if event == "done" or error:
            msg_id = msg.get("id")
            pending = None
            if msg_id is not None:
                pending = self._pending.pop(int(msg_id), None)
            elif len(self._pending) == 1:
                # Прошивка v2.0 не возвращает id в ответах. Если в полёте
                # ровно одна команда — ответ гарантированно про неё.
                # Без этого ожидание по id висело бы вечно.
                pending = self._pending.pop(next(iter(self._pending)))
            if pending is not None:
                pending.error = str(error) if error else None
                pending.event.set()
            if msg_id is not None:
                self._remember(int(msg_id), str(error) if error else None)

        if changed and self.on_state:
            try:
                self.on_state(st)
            except Exception:
                pass

    def _log(self, direction: str, text: str) -> None:
        if self.on_line:
            try:
                self.on_line(direction, text)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Передача
    # ------------------------------------------------------------------
    def _new_id(self) -> int:
        with self._id_lock:
            cmd_id = self._next_id
            # id уходит в int16 на Arduino — держим его в безопасных рамках
            self._next_id = 1 if cmd_id >= 30000 else cmd_id + 1
            return cmd_id

    def send_raw(self, line: str) -> bool:
        """Отправить строку как есть (ручной ввод в GUI, простые команды u/d/l/r)."""
        if self.simulated:
            self._log("TX", line)
            self._simulate(line)
            return True
        if not self.connected:
            return False
        if not line.endswith("\n"):
            line += "\n"
        try:
            with self._lock:
                self.ser.write(line.encode("utf-8"))
                self.ser.flush()
        except Exception as exc:
            self._log("INFO", f"Ошибка отправки: {exc}")
            return False
        self._log("TX", line.strip())
        return True

    def send(self, payload: dict, with_id: bool = True) -> Optional[int]:
        """
        Отправляет JSON-команду. Возвращает id команды (или None, если не ушла).
        id позволяет дождаться именно её завершения через wait_done().
        """
        payload = dict(payload)
        cmd_id = None
        if with_id and "id" not in payload:
            cmd_id = self._new_id()
            payload["id"] = cmd_id
        elif "id" in payload:
            cmd_id = int(payload["id"])

        if cmd_id is not None:
            # Ответ может потеряться (обрыв кабеля, ресет платы) — не даём
            # словарю ожиданий расти бесконечно.
            while len(self._pending) >= 64:
                self._pending.pop(next(iter(self._pending)), None)
            self._pending[cmd_id] = _Pending()

        line = json.dumps(payload, separators=(",", ":"))
        if not self.send_raw(line):
            if cmd_id is not None:
                self._pending.pop(cmd_id, None)
            return None
        return cmd_id

    def is_pending(self, cmd_id: Optional[int]) -> bool:
        """True, пока команда с этим id не подтверждена и не завершилась ошибкой."""
        return cmd_id is not None and cmd_id in self._pending

    def result(self, cmd_id: Optional[int]) -> Optional[str]:
        """Итог команды: None — ещё в полёте или неизвестна; '' — успех; иначе текст ошибки."""
        if cmd_id is None:
            return None
        return self._results.get(int(cmd_id))

    def _sag_at(self, x: float, y: float) -> float:
        """Та же билинейная карта просадки, что в прошивке (сетка 7×7 на квадрате ±span)."""
        st = self.state
        grid = st.sag_grid
        if not st.sag_on or not grid or st.sag_span <= 0:
            return 0.0
        n = int(round(len(grid) ** 0.5))
        if n * n != len(grid) or n < 2:
            return 0.0
        step = 2.0 * st.sag_span / (n - 1)
        fx = (x + st.sag_span) / step
        fy = (y + st.sag_span) / step
        # за краем сетки продолжаем наклон крайней ячейки — как в прошивке
        i0 = min(max(int(fx // 1), 0), n - 2)
        j0 = min(max(int(fy // 1), 0), n - 2)
        i1, j1 = i0 + 1, j0 + 1
        tx = min(max(fx - i0, -2.0), 3.0)
        ty = min(max(fy - j0, -2.0), 3.0)
        a, b = grid[j0 * n + i0], grid[j0 * n + i1]
        c, d = grid[j1 * n + i0], grid[j1 * n + i1]
        v = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty
        return min(max(v, -200.0), 200.0)

    def _remember(self, cmd_id: int, error: Optional[str]) -> None:
        self._results[int(cmd_id)] = str(error) if error else ""
        while len(self._results) > RESULTS_KEEP:
            self._results.pop(next(iter(self._results)))

    def _fail_pending(self, why: str) -> None:
        """Все команды в полёте — с ошибкой (плата перезагрузилась, связь пропала, упор)."""
        for cmd_id, pending in list(self._pending.items()):
            pending.error = why
            self._remember(cmd_id, why)
            pending.event.set()
        self._pending.clear()

    def wait_ready(self, timeout: float = 10.0) -> bool:
        return self.ready.wait(timeout=timeout)

    def wait_done(self, cmd_id: Optional[int], timeout: float = 20.0) -> bool:
        """Дождаться {"event":"done","id":cmd_id}. False = таймаут, ошибка платы, упор, обрыв связи."""
        if cmd_id is None:
            return False
        pending = self._pending.get(cmd_id)
        if pending is None:
            res = self._results.get(int(cmd_id))
            return res == ""                      # неизвестный id — не успех
        ok = pending.event.wait(timeout=timeout)
        self._pending.pop(cmd_id, None)
        if not ok:
            self._remember(cmd_id, "TIMEOUT")
            self.last_error = "TIMEOUT"
            return False
        return pending.error is None

    # ------------------------------------------------------------------
    # Команды протокола
    # ------------------------------------------------------------------
    def info(self) -> Optional[int]:
        return self.send({"type": "info"}, with_id=False)

    def status(self) -> Optional[int]:
        return self.send({"type": "status"}, with_id=False)

    def setpos(self, x: float, y: float, z: float, wait: float = 5.0) -> bool:
        """Синхронизация физической позиции. Блокирует до подтверждения."""
        self.ready.clear()
        self.send({"type": "setpos", "x": round(x, 1), "y": round(y, 1), "z": round(z, 1)},
                  with_id=False)
        ok = self.ready.wait(timeout=wait) if wait else True
        if ok and not self.simulated:
            self.state.x, self.state.y, self.state.z = x, y, z
        return ok

    def supports_adopt(self) -> bool:
        """3.8+: «adopt» — принять позу, посчитанную пультом, не обнуляя энкодеры драйверов."""
        import re
        m = re.match(r"(\d+)\.(\d+)", self.state.firmware or "")
        return bool(m) and (int(m.group(1)), int(m.group(2))) >= (3, 8)

    def adopt(self, x: float, y: float, z: float, tol_deg: float = 0.6) -> None:
        """Поза по измерениям (энкодеры/камеры): плата сверит её со своими энкодерами
        (ADOPT_MISMATCH при расхождении больше tol°) и опору энкодеров не тронет."""
        self.ready.clear()
        self.send({"type": "adopt", "x": round(x, 2), "y": round(y, 2), "z": round(z, 2),
                   "tol": round(float(tol_deg), 2)}, with_id=False)

    def _set_angles(self, ang) -> None:
        """Углы плеч по энкодерам → факт X/Y/Z (прямая задача, не теряется вдали от подсказки)."""
        st = self.state
        st.actual_angles = tuple(float(v) for v in ang)
        st.enc_t = time.time()
        from .delta_kinematics import DeltaKinematics
        kin = getattr(self, "_kin", None) or DeltaKinematics()
        self._kin = kin
        xyz = kin.forward_robust(st.actual_angles, [(st.x, st.y, st.z), st.actual_xyz])
        if xyz is not None:
            # Плата вычитает поправку карты просадки внутри обратной задачи,
            # поэтому прямая задача здесь возвращает Z ниже номинального ровно
            # на эту поправку. Возвращаем её обратно, иначе «факт» расходится
            # с координатами платы на всю карту.
            xyz = (xyz[0], xyz[1], xyz[2] + self._sag_at(xyz[0], xyz[1]))
        st.actual_xyz = xyz
        if xyz is not None:
            st.pos_error_mm = round(((xyz[0] - st.x) ** 2 + (xyz[1] - st.y) ** 2
                                     + (xyz[2] - st.z) ** 2) ** 0.5, 2)

    def move(self, x: float, y: float, z: float, wait: bool = False,
             timeout: float = 20.0) -> Optional[int]:
        cmd_id = self.send({"type": "move",
                            "x": round(x, 1), "y": round(y, 1), "z": round(z, 1)})
        if cmd_id is not None:
            self.ready.clear()
        if wait:
            # None = не подтверждено (таймаут, ошибка платы, упор, обрыв связи) — вызывающий обязан остановиться
            return cmd_id if self.wait_done(cmd_id, timeout) else None
        return cmd_id

    def move_segmented(self, x: float, y: float, z: float, seg_mm: float = 50.0,
                       check=None, wait: bool = False, timeout: float = 60.0) -> Optional[int]:
        """
        Ход к точке; длиннее seg_mm по горизонтали — как path из отрезков: прошивка
        ведёт прямую в углах моторов, и посередине длинного хода платформа провисает
        (2.5 мм на 100 мм, 10 мм на 200). Число отрезков ограничено свободным местом
        в очереди платы (при нехватке отрезки длиннее). check(x, y, z) — проверка точек.
        """
        st = self.state
        dx, dy, dz = x - st.x, y - st.y, z - st.z
        length = (dx * dx + dy * dy + dz * dz) ** 0.5
        horiz = (dx * dx + dy * dy) ** 0.5
        if seg_mm <= 0 or length <= seg_mm * 1.05 or horiz < 5.0 or st.queue > 0 or st.moving:
            cmd_id = self.move(x, y, z)
        else:
            n = int(length // seg_mm) + 1
            n_max = max(1, min(12, int(st.queue_size or 12) - 1))
            if n > n_max:
                n = n_max
            pts = [(st.x + dx * k / n, st.y + dy * k / n, st.z + dz * k / n) for k in range(1, n + 1)]
            if check is not None:
                for px, py, pz in pts:
                    check(px, py, pz)
            cmd_id = self.path(pts)
        if wait:
            return cmd_id if self.wait_done(cmd_id, timeout) else None
        return cmd_id

    def path(self, points: Iterable[tuple[float, float, float]]) -> Optional[int]:
        pts = [[round(p[0], 1), round(p[1], 1), round(p[2], 1)] for p in points]
        if not pts:
            return None
        cmd_id = self.send({"type": "path", "points": pts})
        if cmd_id is not None:
            self.ready.clear()
        return cmd_id

    def pick(self, x: float, y: float, z_pick: float, z_safe: float,
             drop_x: float, drop_y: float, drop_z: Optional[float] = None,
             use_vacuum: bool = False) -> Optional[int]:
        """
        Полный цикл захвата одной командой — всю последовательность
        разворачивает сама прошивка (см. STEP_* очередь в .ino).
        """
        payload = {
            "type": "pick",
            "x": round(x, 1), "y": round(y, 1), "z": round(z_pick, 1),
            "zsafe": round(z_safe, 1),
            "dropx": round(drop_x, 1), "dropy": round(drop_y, 1),
            "vac": bool(use_vacuum),
        }
        if drop_z is not None:
            payload["dropz"] = round(drop_z, 1)
        cmd_id = self.send(payload)
        if cmd_id is not None:
            self.ready.clear()
        return cmd_id

    def nudge(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> Optional[int]:
        payload = {"type": "nudge"}
        if dx:
            payload["dx"] = round(dx, 1)
        if dy:
            payload["dy"] = round(dy, 1)
        if dz:
            payload["dz"] = round(dz, 1)
        cmd_id = self.send(payload)
        if cmd_id is not None:
            self.ready.clear()
        return cmd_id

    def home(self) -> Optional[int]:
        cmd_id = self.send({"type": "home"})
        if cmd_id is not None:
            self.ready.clear()
        return cmd_id

    def grip(self, close: Optional[bool] = None, angle: Optional[float] = None) -> Optional[int]:
        payload: dict = {"type": "grip"}
        if angle is not None:
            payload["angle"] = round(float(angle), 1)
        else:
            payload["close"] = bool(close)
        return self.send(payload, with_id=False)

    def vacuum(self, on: bool) -> Optional[int]:
        return self.send({"type": "vacuum", "on": bool(on)}, with_id=False)

    # ------------------------------------------------------------------
    # Рабочая область (прошивка ESP32 v3.0+)
    # ------------------------------------------------------------------
    def set_limits(self, *, x_limit=None, y_limit=None, z_min=None, z_max=None,
                   z_home=None, angle_min=None, angle_max=None, gear=None,
                   motor_dir=None, save: bool = False) -> Optional[int]:
        """
        Задать рабочую область. Неуказанные поля прошивка оставит как есть.
        save=True — записать в память платы (переживёт перезагрузку).
        Изменение лимитов сбрасывает синхронизацию: после — снова setpos.
        """
        payload: dict = {"type": "limits"}
        for key, val in (("xlim", x_limit), ("ylim", y_limit), ("zmin", z_min),
                         ("zmax", z_max), ("zhome", z_home), ("amin", angle_min),
                         ("amax", angle_max), ("gear", gear)):
            if val is not None:
                payload[key] = round(float(val), 2)
        if motor_dir is not None:
            payload["dir"] = [1 if int(v) >= 0 else -1 for v in motor_dir]
        if save:
            payload["save"] = True
        return self.send(payload, with_id=False)

    def set_current(self, ma: Optional[int] = None, hold_percent: Optional[int] = None,
                    mode: Optional[int] = None, save: bool = False) -> Optional[int]:
        """Рабочий ток (мА), ток удержания (%), режим драйверов MKS."""
        payload: dict = {"type": "current"}
        if ma is not None:
            payload["ma"] = int(ma)
        if hold_percent is not None:
            payload["hold"] = int(hold_percent)
        if mode is not None:
            payload["mode"] = int(mode)
        if save:
            payload["save"] = True
        return self.send(payload, with_id=False)

    def verify(self) -> Optional[int]:
        """Прочитать энкодеры и сравнить с заданием (ответ {"status":"verify",...})."""
        return self.send({"type": "verify"}, with_id=False)

    def set_verify(self, on: Optional[bool] = None, err_limit_pulses: Optional[float] = None,
                   autofix: Optional[bool] = None) -> Optional[int]:
        payload: dict = {"type": "config"}
        if on is not None:
            payload["verify"] = bool(on)
        if err_limit_pulses is not None:
            payload["errlimit"] = float(err_limit_pulses)
        if autofix is not None:
            payload["autofix"] = bool(autofix)
        return self.send(payload, with_id=False)

    def set_guard(self, guard_deg: Optional[float] = None, retract_deg: Optional[float] = None,
                  desync_pulses: Optional[float] = None, bump_pin: Optional[int] = None,
                  floor_mm: Optional[float] = None, ceil_mm: Optional[float] = None,
                  tof_off_mm: Optional[float] = None,
                  save: bool = False) -> Optional[int]:
        """Сторож упора (3.5) и просвет под платформой по дальномеру (3.6): 0 = соответствующая защита выключена."""
        payload: dict = {"type": "config"}
        if guard_deg is not None: payload["guard"] = float(guard_deg)
        if retract_deg is not None: payload["retract"] = float(retract_deg)
        if desync_pulses is not None: payload["desync"] = float(desync_pulses)
        if bump_pin is not None: payload["bump"] = int(bump_pin)
        if floor_mm is not None: payload["floor"] = float(floor_mm)
        if ceil_mm is not None: payload["ceil"] = float(ceil_mm)
        if tof_off_mm is not None: payload["tof_off"] = float(tof_off_mm)
        if save: payload["save"] = True
        return self.send(payload, with_id=False)

    def set_sag(self, grid=None, span: Optional[float] = None,
                on: Optional[bool] = None, save: bool = False) -> Optional[int]:
        """Карта просадки по X/Y в кинематике платы: сетка 7×7 поправок, мм."""
        payload: dict = {"type": "sag"}
        if grid is not None: payload["grid"] = [round(float(v), 1) for v in grid]
        if span is not None: payload["span"] = float(span)
        if on is not None: payload["on"] = bool(on)
        if save: payload["save"] = True
        return self.send(payload, with_id=False)

    def home_ref(self, set_point: bool = True, mode: int = 2, speed: int = 1, direction: int = 0):
        """Опорная точка драйверов (0x9A): запомнить текущие валы и включить автовозврат при включении."""
        return self.send({"type": "home_ref", "set": bool(set_point), "mode": int(mode),
                          "speed": int(speed), "dir": int(direction)}, with_id=False)

    def set_mplyer(self, on: bool = True):
        """Внутреннее дробление шага MPlyer (0x89): тише и плавнее на малых скоростях."""
        return self.send({"type": "mplyer", "on": bool(on)}, with_id=False)

    def set_floor_level(self, mm: float, save: bool = True):
        """Уровень пола (Z + просвет) как машинная постоянная: по нему считается абсолютная высота."""
        payload = {"type": "config", "floor_level": float(mm)}
        if save: payload["save"] = True
        return self.send(payload, with_id=False)

    def set_tof_check(self, tol_mm: float, save: bool = False):
        """Допуск сверки позы с дальномером, мм; 0 — сверка выключена (нужна на время калибровки)."""
        payload = {"type": "config", "tof_check": float(tol_mm)}
        if save: payload["save"] = True
        return self.send(payload, with_id=False)

    def set_vacuum_polarity(self, active_low: bool, save: bool = True) -> Optional[int]:
        """Полярность реле присоски: True — включается низким уровнем."""
        payload = {"type": "config", "vac_low": bool(active_low)}
        if save: payload["save"] = True
        return self.send(payload, with_id=False)

    def request_sag(self) -> Optional[int]:
        return self.send({"type": "sag"}, with_id=False)

    def fix_now(self) -> Optional[int]:
        """Разовый подгон промаха по энкодерам (когда автоподгон выключен)."""
        return self.send({"type": "fix"}, with_id=True)

    def request_imu(self) -> Optional[int]:
        """Опрос акселерометра: наклон, тряска, температура."""
        return self.send({"type": "imu"}, with_id=False)

    def imu_zero(self) -> Optional[int]:
        """Принять текущий наклон платформы за ноль (плата сама определит перевёрнутый монтаж)."""
        return self.send({"type": "imu_zero"}, with_id=False)

    def tof_zero(self, clearance_mm: float = 0.0) -> Optional[int]:
        """Привязка дальномера: сейчас под платформой ровно clearance_mm — плата запомнит поправку монтажа."""
        return self.send({"type": "tof_zero", "mm": float(clearance_mm)}, with_id=False)

    def request_tof(self) -> Optional[int]:
        """Опрос дальномера под платформой."""
        return self.send({"type": "tof"}, with_id=False)

    def enable_motors(self, on: bool) -> Optional[int]:
        """0xF3: включить (держат) / отпустить (можно двигать руками) все моторы."""
        return self.send({"type": "enable", "on": bool(on)}, with_id=False)

    def request_drivers(self) -> Optional[int]:
        """Запросить состояние драйверов; результат придёт в on_drivers / last_drivers."""
        self._drv_buffer = {}
        return self.send({"type": "drv"}, with_id=False)

    def save_config(self) -> Optional[int]:
        return self.send({"type": "save"}, with_id=False)

    def reset_limits(self) -> Optional[int]:
        return self.send({"type": "limits", "reset": True}, with_id=False)

    def set_gear(self, ratio: float, save: bool = False) -> Optional[int]:
        payload = {"type": "config", "gear": round(float(ratio), 3)}
        if save:
            payload["save"] = True
        return self.send(payload, with_id=False)

    def set_geometry(self, base_r: Optional[float] = None, eff_r: Optional[float] = None,
                     upper: Optional[float] = None, lower: Optional[float] = None,
                     save: bool = False) -> Optional[int]:
        """Геометрия плеч (3.7+), мм. Смена сбрасывает синхронизацию, как редуктор."""
        payload: dict = {"type": "config"}
        for key, val in (("base_r", base_r), ("eff_r", eff_r), ("upper", upper), ("lower", lower)):
            if val is not None:
                payload[key] = round(float(val), 2)
        if save:
            payload["save"] = True
        return self.send(payload, with_id=False)

    def speed(self, value: Optional[float] = None, feed: Optional[float] = None,
              save: bool = False, ramp: Optional[int] = None) -> Optional[int]:
        """value — потолок по валу (об/мин), feed — скорость платформы (мм/с), ramp — разгон (мс)."""
        payload: dict = {"type": "config"}
        if value is not None:
            payload["speed"] = round(float(value), 1)
        if feed is not None:
            payload["feed"] = round(float(feed), 1)
        if ramp is not None:
            payload["ramp"] = int(ramp)
        if save:
            payload["save"] = True
        return self.send(payload, with_id=False)

    def raw(self, motor: int, steps: int) -> Optional[int]:
        self.state.synced = False
        return self.send({"type": "raw", "motor": int(motor), "steps": int(steps)},
                         with_id=False)

    def motor_test(self) -> Optional[int]:
        self.state.synced = False
        return self.send({"type": "test"}, with_id=False)

    def clear_queue(self) -> Optional[int]:
        return self.send({"type": "clear"}, with_id=False)

    def stop(self) -> Optional[int]:
        self._sim_gen += 1
        self.state.moving = False
        self.state.synced = False
        self.ready.set()
        return self.send({"type": "stop"}, with_id=False)

    # ------------------------------------------------------------------
    # Симулятор (режим без железа)
    # ------------------------------------------------------------------
    def _sim_enc_fields(self, x: float, y: float, z: float) -> dict:
        """Энкодеры симулятора: факт = задание (+ заданная ошибка для тестов)."""
        from .delta_kinematics import DeltaKinematics
        kin = getattr(self, "_kin", None) or DeltaKinematics()
        self._kin = kin
        ang = kin.angles_raw(x, y, z) or (0.0, 0.0, 0.0)
        err = list(getattr(self, "sim_enc_error_pulses", (0.0, 0.0, 0.0)))
        spd = 8.8888 * self.state.gear
        ang_actual = [ang[i] + err[i] / spd for i in range(3)]
        enc = [int(round(a * spd * -1 * 5.12)) for a in ang_actual]
        return {"enc": enc, "err": [round(e, 1) for e in err],
                "ang": [round(a, 2) for a in ang_actual], "enc_ok": True}

    def _sim_geometry(self) -> dict:
        st = self.state
        return {"base_r": round(st.base_r, 1), "eff_r": round(st.eff_r, 1),
                "upper": round(st.upper_arm, 1), "lower": round(st.lower_arm, 1)}

    def _simulate(self, line: str) -> None:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            return
        kind = msg.get("type", "")
        cmd_id = msg.get("id")

        gen = self._sim_gen

        def reply(payload: dict, delay: float = 0.0) -> None:
            def fire():
                if delay:
                    time.sleep(delay)
                    if gen != self._sim_gen:         # был stop/disconnect — ответ устарел
                        return
                self._log("RX", json.dumps(payload, separators=(",", ":")))
                self._apply_message(payload)
                if self.on_message:
                    try:
                        self.on_message(payload)
                    except Exception:
                        pass
            if delay:
                threading.Thread(target=fire, daemon=True).start()
            else:
                fire()

        if kind == "info":
            st = self.state
            reply({"status": "info", "fw": "sim", "xlim": st.x_limit, "ylim": st.y_limit,
                   "zmin": st.z_min, "zmax": st.z_max, "zhome": st.z_home,
                   "amin": st.angle_min, "amax": st.angle_max,
                   "speed": st.speed, "feed": st.feed, "autofix": st.autofix, "held": st.motors_held,
                   "queue": 12, "gear": st.gear, "dir": list(st.motor_dir),
                   "steps_per_deg": round(8.8888 * st.gear, 2), "saved": st.config_saved,
                   **self._sim_geometry()})
        elif kind in ("setpos", "zero"):
            reply({"status": "position_synced",
                   "x": msg.get("x", 0.0), "y": msg.get("y", 0.0),
                   "z": msg.get("z", 700.0)})
        elif kind == "adopt":
            reply({"status": "position_synced", "adopt": True,
                   "x": msg.get("x", 0.0), "y": msg.get("y", 0.0), "z": msg.get("z", 700.0)})
        elif kind in ("move", "goto", "nudge", "home", "path", "pick"):
            st = self.state
            if kind == "home":
                x, y, z = 0.0, 0.0, st.z_home
            elif kind == "nudge":
                x = st.x + float(msg.get("dx", 0.0))
                y = st.y + float(msg.get("dy", 0.0))
                z = st.z + float(msg.get("dz", 0.0))
            elif kind == "path":
                x, y, z = msg["points"][-1]
            elif kind == "pick":
                x = float(msg.get("dropx", 0.0))
                y = float(msg.get("dropy", 0.0))
                z = float(msg.get("zsafe", st.z))
            else:
                x = float(msg.get("x", st.x))
                y = float(msg.get("y", st.y))
                z = float(msg.get("z", st.z))
            reply({"status": "moving", "id": cmd_id, "x": x, "y": y, "z": z})
            done = {"event": "done", "x": x, "y": y, "z": z, "q": 0, "fb": "driver"}
            if cmd_id is not None:
                done["id"] = cmd_id
            done.update(self._sim_enc_fields(x, y, z))
            reply(done, delay=0.35 if kind != "pick" else 1.2)
        elif kind in ("raw", "jog"):
            st = self.state
            steps = int(msg.get("steps", 0))
            if int(msg.get("motor", 0)) == 0:
                # все три мотора: чисто Z. +steps = вниз (как на железе)
                deg = steps / (8.8888 * max(st.gear, 0.1))
                from .delta_kinematics import DeltaKinematics
                kin = DeltaKinematics()
                a = (kin.arm_angle_at_z(st.z) or 9.57) + deg
                z = kin.z_from_arm_angle(a)
                if z is not None:
                    st.z = z
            st.synced = False
            reply({"status": "raw_moving", "synced": False, "mode": "abs"})
            reply({"event": "done", "x": st.x, "y": st.y, "z": st.z, "q": 0, "fb": "driver"}, delay=0.3)
        elif kind == "grip":
            reply({"status": "grip_ok", "angle": msg.get("angle", 90)})
        elif kind in ("vacuum", "vac"):
            reply({"status": "vacuum", "on": bool(msg.get("on", False))})
        elif kind == "stop":
            reply({"status": "stopped"})
        elif kind == "status":
            st = self.state
            reply({"status": "ok", "synced": st.synced, "moving": st.moving,
                   "x": st.x, "y": st.y, "z": st.z, "q": 0, "vac": st.vacuum})
        elif kind in ("speed", "config"):
            st = self.state
            if "gear" in msg:
                st.gear = float(msg["gear"])
            if "feed" in msg:
                st.feed = float(msg["feed"])
            if "ramp" in msg:
                st.ramp = int(msg["ramp"])
            if "autofix" in msg:
                st.autofix = bool(msg["autofix"])
            if "verify" in msg:
                st.verify_on = bool(msg["verify"])
            if "floor" in msg:                        # как у платы: защита пола приходит в config_ok
                st.floor_mm = float(msg["floor"])
            geo = {}
            for key, attr, lo, hi in (("base_r", "base_r", 0, 600), ("eff_r", "eff_r", 0, 300),
                                      ("upper", "upper_arm", 50, 1000), ("lower", "lower_arm", 100, 2000)):
                if key in msg:
                    v = float(msg[key])
                    if lo <= v <= hi and v != getattr(st, attr):
                        geo[attr] = v
            if geo:                                   # как у платы: смена геометрии сбрасывает синхронизацию
                for attr, v in geo.items():
                    setattr(st, attr, v)
                st.synced = False
                st.queue = 0
            reply({"status": "config_ok", "speed": msg.get("speed", st.speed), "feed": st.feed, "ramp": st.ramp,
                   "autofix": st.autofix, "verify": st.verify_on, "floor": st.floor_mm,
                   "gear": st.gear, "steps_per_deg": round(8.8888 * st.gear, 2),
                   **self._sim_geometry(), "synced": st.synced})
        elif kind == "drv":
            st = self.state
            # симулятор: импульсы считаем от «позы» по кинематике, чтобы мастер калибровки работал
            from .delta_kinematics import DeltaKinematics
            kin = DeltaKinematics()
            p0 = -85 if not hasattr(self, "_sim_zero") else self._sim_zero
            try:
                a = kin.arm_angle_at_z(st.z) or 9.57
            except Exception:
                a = 9.57
            pulses = int(round(a * 8.8888 * st.gear * -1)) - p0
            for m in (1, 2, 3):
                reply({"drv": m, "alive": True, "motion": 1, "protect": 0, "enabled": 1,
                       "pulses": pulses, "encoder": int(round(pulses * 5.12)), "fw_pulses": pulses})
            reply({"status": "drv_end"})
        elif kind == "verify":
            st = self.state
            fields = self._sim_enc_fields(st.x, st.y, st.z)
            reply({"status": "verify", "target": [0, 0, 0], **fields,
                   "x": st.x, "y": st.y, "z": st.z, "ok": True})
        elif kind == "enable":
            reply({"status": "motors_enabled", "on": bool(msg.get("on", True))})
        elif kind == "current":
            st = self.state
            if "ma" in msg: st.current_ma = int(msg["ma"])
            if "hold" in msg: st.hold_percent = int(msg["hold"]) if int(msg["hold"]) >= 10 else int(msg["hold"]) * 10
            if "mode" in msg: st.driver_mode = int(msg["mode"])
            if msg.get("save"): st.config_saved = True
            reply({"status": "current_ok", "ma": st.current_ma, "hold": st.hold_percent,
                   "drvmode": st.driver_mode, "ack": [1, 1, 1], "saved": st.config_saved})
        elif kind in ("limits", "save"):
            st = self.state
            if msg.get("reset"):
                vals = dict(xlim=350.0, ylim=350.0, zmin=450.0, zmax=1000.0,
                            zhome=700.0, amin=-50.0, amax=75.0, gear=1.0)
                name = "limits_reset"
            else:
                vals = dict(xlim=msg.get("xlim", st.x_limit), ylim=msg.get("ylim", st.y_limit),
                            zmin=msg.get("zmin", st.z_min), zmax=msg.get("zmax", st.z_max),
                            zhome=msg.get("zhome", st.z_home), amin=msg.get("amin", st.angle_min),
                            amax=msg.get("amax", st.angle_max), gear=msg.get("gear", st.gear))
                if "dir" in msg: st.motor_dir = tuple(msg["dir"])
                name = "config_saved" if kind == "save" else "limits_ok"
            saved = bool(msg.get("save")) or kind == "save" or st.config_saved
            if msg.get("reset"):
                st.motor_dir = (-1, -1, -1)
                st.base_r, st.eff_r, st.upper_arm, st.lower_arm = RobotState.base_r, RobotState.eff_r, \
                    RobotState.upper_arm, RobotState.lower_arm
            reply({"status": name, **vals, "dir": list(st.motor_dir), **self._sim_geometry(),
                   "steps_per_deg": round(8.8888 * vals["gear"], 2),
                   "speed": st.speed, "saved": saved and not msg.get("reset"),
                   "synced": st.synced})
        elif kind == "clear":
            reply({"status": "queue_cleared"})
