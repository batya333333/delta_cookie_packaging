import logging
import os
import time
from typing import Callable

from .coord_validator import CoordValidator, CookieCoord
from .command_queue import CommandQueue, RobotCommand
from .sources import BaseSource, CircleDemoSource, ReplaySource, RealCvSource
from .lifecycle import log_event
from robot_control.serial_interface import SerialInterface


def _make_source(mode: str) -> BaseSource:
    mode = mode.lower()
    if mode == "demo":
        return CircleDemoSource()
    if mode == "replay":
        path = os.getenv("REPLAY_FILE", "data/replay_coords.csv")
        return ReplaySource(path)
    if mode == "real":
        return RealCvSource()
    raise ValueError(f"Unknown SOURCE_MODE={mode!r}")


# Z-координата подъезда к печенью в системе координат Arduino (мм).
# Рабочая зона Arduino: Z [500, 900], Z_HOME=700, больше Z = выше.
_Z_APPROACH = 620.0


def _make_sender(serial: SerialInterface) -> Callable[[RobotCommand], None]:
    def sender(cmd: RobotCommand) -> None:
        if cmd.kind == "move":
            if cmd.x_mm is None or cmd.y_mm is None or cmd.z_mm is None:
                raise ValueError("move command requires x_mm, y_mm, z_mm")
            payload = {
                "type": "move",
                "x": round(cmd.x_mm, 1),
                "y": round(cmd.y_mm, 1),
                "z": round(cmd.z_mm, 1),
            }
        elif cmd.kind == "pick":
            payload = {"type": "grip", "close": True}
        elif cmd.kind == "place":
            payload = {"type": "grip", "close": False}
        else:
            payload = {"type": cmd.kind}

        serial.send_json(payload)

    return sender


def run_integration_loop(
    mode: str = "demo",
    *,
    x_min: float = -180.0,
    x_max: float = 180.0,
    y_min: float = -180.0,
    y_max: float = 180.0,
    z_min: float = 500.0,
    z_max: float = 900.0,
    max_speed_mm_per_s: float = 2000.0,
    max_age_ms: int = 200,
) -> None:
    """
    Запускает интеграционный сервис:
    source (CV/демо/реплей) → CoordValidator → CommandQueue → SerialInterface.

    Режим выбирается параметром mode: "demo" | "real" | "replay".
    Остальные параметры задают рабочую область и ограничения для валидатора.
    """

    logger = logging.getLogger(__name__)
    logger.info("Starting integration loop with SOURCE_MODE=%s", mode)

    source = _make_source(mode)
    validator = CoordValidator(
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        z_min=z_min,
        z_max=z_max,
        max_speed_mm_per_s=max_speed_mm_per_s,
        max_age_ms=max_age_ms,
    )

    serial = SerialInterface()
    queue = CommandQueue(sender=_make_sender(serial))

    try:
        while True:
            raw: CookieCoord | None = source.next_coord()
            if raw is not None:
                log_event("detected", cookie_id=raw.id, source=mode)
                validated = validator.validate(raw)
                if not validated.valid:
                    log_event(
                        "invalid",
                        cookie_id=raw.id,
                        reason=validated.reason_invalid,
                    )
                else:
                    cmd = RobotCommand(
                        id=validated.coord.id,
                        kind="move",
                        x_mm=validated.coord.x_mm,
                        y_mm=validated.coord.y_mm,
                        z_mm=_Z_APPROACH,
                        timeout_ms=5000,
                    )
                    queue.enqueue(cmd)

            queue.tick()
            time.sleep(0.01)
    finally:
        serial.close()

