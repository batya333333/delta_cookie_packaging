import logging
import time
from dataclasses import dataclass
from typing import Optional, Dict


@dataclass
class CookieCoord:
    """
    Базовая структура координаты печенья в системе робота.
    Все значения в миллиметрах, время в миллисекундах.
    """

    id: int
    x_mm: float
    y_mm: float
    z_mm: float
    timestamp_ms: int


@dataclass
class ValidatedCoord:
    """
    Результат валидации: исходная координата + флаг годности и причина брака.
    """

    coord: CookieCoord
    valid: bool
    reason_invalid: Optional[str] = None


class CoordValidator:
    """
    Проверяет координаты по:
    - рабочей области (границы по XYZ);
    - аномальной скорости/скачкам;
    - актуальности по времени.
    """

    def __init__(
        self,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        z_min: float,
        z_max: float,
        max_speed_mm_per_s: float,
        max_age_ms: int,
    ):
        self.logger = logging.getLogger(__name__)
        self.bounds = (x_min, x_max, y_min, y_max, z_min, z_max)
        self.max_speed = max_speed_mm_per_s
        self.max_age_ms = max_age_ms
        self._last: Dict[int, CookieCoord] = {}

    def validate(self, coord: CookieCoord) -> ValidatedCoord:
        now_ms = int(time.time() * 1000)

        # 1) актуальность координаты
        age = now_ms - coord.timestamp_ms
        if age > self.max_age_ms:
            reason = f"stale:{age}ms"
            self.logger.info("Coordinate %s dropped: %s", coord.id, reason)
            return ValidatedCoord(coord=coord, valid=False, reason_invalid=reason)

        # 2) рабочая область
        x_min, x_max, y_min, y_max, z_min, z_max = self.bounds
        if not (
            x_min <= coord.x_mm <= x_max
            and y_min <= coord.y_mm <= y_max
            and z_min <= coord.z_mm <= z_max
        ):
            reason = "out_of_workspace"
            self.logger.info("Coordinate %s dropped: %s", coord.id, reason)
            return ValidatedCoord(coord=coord, valid=False, reason_invalid=reason)

        # 3) скорость / скачки (если есть предыдущее значение)
        prev = self._last.get(coord.id)
        if prev is not None:
            dt_ms = coord.timestamp_ms - prev.timestamp_ms
            if dt_ms > 0:
                dt_s = dt_ms / 1000.0
                dx = coord.x_mm - prev.x_mm
                dy = coord.y_mm - prev.y_mm
                dz = coord.z_mm - prev.z_mm
                distance = (dx * dx + dy * dy + dz * dz) ** 0.5
                speed = distance / dt_s
                if speed > self.max_speed:
                    reason = f"too_fast:{speed:.1f}mm_s"
                    self.logger.info("Coordinate %s dropped: %s", coord.id, reason)
                    return ValidatedCoord(
                        coord=coord,
                        valid=False,
                        reason_invalid=reason,
                    )

        # если всё ок – запоминаем как последнюю координату и пропускаем дальше
        self._last[coord.id] = coord
        return ValidatedCoord(coord=coord, valid=True, reason_invalid=None)

