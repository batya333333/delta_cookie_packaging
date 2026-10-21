from dataclasses import dataclass
from enum import Enum
from typing import Optional


class DetectionSource(str, Enum):
    REAL_CV = "real_cv"
    SIMULATED_CV = "simulated_cv"
    REPLAY = "replay"


@dataclass
class CvDetection:
    """
    Выход одного детекта/трека из CV.

    Все координаты пока в пикселях, Z отсутствует.
    Пиксели -> мм будет делать CV-инженер или отдельный модуль.
    """
    id: int                      # ID печенья/трека
    x_px: float                  # центр bbox по X в пикселях
    y_px: float                  # центр bbox по Y в пикселях
    timestamp_ms: int            # время кадра (ms, монотонное или unix)
    confidence: float            # 0..1
    source: DetectionSource      # real_cv / simulated_cv / replay


@dataclass
class CookieTarget:
    """
    Цель для робота в системе координат конвейера.

    Это уже результат:
    - калибровки камеры,
    - прогноза по движению конвейера,
    - валидации координат.
    """
    id: int                      # тот же ID печенья, что и в CvDetection
    x_mm: float                  # координата на плоскости в мм
    y_mm: float
    z_mm: float                  # рабочая высота захвата
    eta_pick_ms: int             # ожидаемое время, когда робот должен взять печенье
    valid: bool                  # прошло ли валидацию
    reason_invalid: Optional[str] = None  # если valid == False — почему


class CommandType(str, Enum):
    MOVE = "move"
    PICK = "pick"
    PLACE = "place"
    HOME = "home"
    STOP = "stop"


@dataclass
class RobotCommand:
    """
    Логический контракт команды на Arduino.

    Физически она может преобразовываться в строку для Serial,
    но внутри Python работаем с таким объектом.
    """
    id: int                      # ID цели / команды (для трекинга)
    cmd_type: CommandType
    x_mm: Optional[float] = None
    y_mm: Optional[float] = None
    z_mm: Optional[float] = None

    vacuum_on: bool = False      # включить вакуум в конце движения (для PICK)
    vacuum_off: bool = False     # выключить вакуум (для PLACE)

    timeout_ms: int = 1000       # сколько ждать выполнения на Arduino


class RobotStatus(str, Enum):
    ACK = "ack"
    NACK = "nack"
    TIMEOUT = "timeout"
    ERROR = "error"


@dataclass
class RobotAck:
    """
    Ответ от Arduino на команду.
    """
    command_id: int
    status: RobotStatus
    error_code: Optional[str] = None   # текст/код ошибки, если есть
    timestamp_ms: Optional[int] = None