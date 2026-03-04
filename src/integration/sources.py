import logging
import math
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator, Optional

from .coord_validator import CookieCoord


class BaseSource(ABC):
    """
    Базовый интерфейс источника координат печенек.

    Реализации:
    - RealCvSource  – реальные координаты от CV;
    - CircleDemoSource – демо «кружок по экрану»;
    - ReplaySource – реплей координат из файла.
    """

    @abstractmethod
    def next_coord(self) -> Optional[CookieCoord]:
        """
        Возвращает следующую координату или None, если сейчас данных нет.
        """


class CircleDemoSource(BaseSource):
    """
    Генерирует координаты по окружности в рабочей области робота.
    Подходит для теста пайплайна без камеры и реального конвейера.
    """

    def __init__(
        self,
        radius_mm: float = 100.0,
        z_mm: float = 50.0,
        period_s: float = 5.0,
        center_x_mm: float = 150.0,
        center_y_mm: float = 150.0,
        cookie_id: int = 1,
    ):
        self.logger = logging.getLogger(__name__)
        self.radius_mm = radius_mm
        self.z_mm = z_mm
        self.period_s = max(0.1, period_s)
        self.center_x_mm = center_x_mm
        self.center_y_mm = center_y_mm
        self.cookie_id = cookie_id
        self._t0 = time.time()

    def next_coord(self) -> CookieCoord:
        now = time.time()
        dt = now - self._t0
        angle = 2 * math.pi * (dt % self.period_s) / self.period_s

        x = self.center_x_mm + self.radius_mm * math.cos(angle)
        y = self.center_y_mm + self.radius_mm * math.sin(angle)
        ts_ms = int(now * 1000)

        return CookieCoord(
            id=self.cookie_id,
            x_mm=float(x),
            y_mm=float(y),
            z_mm=self.z_mm,
            timestamp_ms=ts_ms,
        )


class ReplaySource(BaseSource):
    """
    Читает координаты из CSV-файла и отдаёт по одной за вызов next_coord().

    Формат CSV (без заголовка):
        id,x_mm,y_mm,z_mm,timestamp_ms
    """

    def __init__(self, path: str | Path):
        self.logger = logging.getLogger(__name__)
        self.path = Path(path)
        self._iter: Iterator[CookieCoord] = self._load_file()

    def _load_file(self) -> Iterator[CookieCoord]:
        if not self.path.exists():
            self.logger.warning("Replay file %s does not exist", self.path)
            return iter(())

        import csv

        with self.path.open("r", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                try:
                    cookie_id = int(row[0])
                    x_mm = float(row[1])
                    y_mm = float(row[2])
                    z_mm = float(row[3])
                    ts_ms = int(row[4])
                except (ValueError, IndexError):
                    self.logger.warning("Skipping invalid replay row: %s", row)
                    continue

                yield CookieCoord(
                    id=cookie_id,
                    x_mm=x_mm,
                    y_mm=y_mm,
                    z_mm=z_mm,
                    timestamp_ms=ts_ms,
                )

    def next_coord(self) -> Optional[CookieCoord]:
        try:
            return next(self._iter)
        except StopIteration:
            return None


class RealCvSource(BaseSource):
    """
    Заглушка для источника реальных координат от CV.

    Здесь должен быть код, который:
    - берёт кадр из камеры;
    - прогоняет через модель;
    - переводит пиксели в миллиметры;
    - формирует CookieCoord.
    Пока возвращает None.
    """

    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)

    def next_coord(self) -> Optional[CookieCoord]:
        # TODO: реализовать реальный источник CV → координаты
        self.logger.debug("RealCvSource.next_coord() is not implemented yet")
        time.sleep(0.01)
        return None

