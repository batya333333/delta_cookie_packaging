"""
calibration.py — калибровка по двум точкам: ВЕРХ и НИЗ.

Робот руками (raw-джогом, без кинематики) доводится до верхней точки,
запоминаются счётчики импульсов драйверов; потом до нижней — то же.
Пользователь измеряет линейкой расстояние между точками.

Из этого выводится:
  • масштаб (редуктор): сколько импульсов мотора приходится на градус плеча;
  • рабочая зона Z (верх…низ с запасом) и дом Z (середина);
  • текущая высота — чтобы сразу сделать setpos и не искать её вручную.

Никаких концевиков и датчиков не нужно: измерение делает человек с линейкой,
а модель кинематики переводит миллиметры в градусы плеча.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .delta_kinematics import DeltaKinematics

MOTOR_STEPS_PER_DEG = 3200.0 / 360.0      # импульсов на градус ВАЛА МОТОРА (MStep 16)
ENCODER_TICKS_PER_REV = 16384.0            # энкодер MKS: 0x4000 тиков на оборот вала
ENCODER_TICKS_PER_DEG = ENCODER_TICKS_PER_REV / 360.0     # 45.51
Z_MARGIN_MM = 3.0                          # запас от механического упора

# Калибруемся по ЭНКОДЕРУ, а не по счётчику импульсов: энкодер показывает,
# где вал реально стоит — даже если платформу двигали руками или мотор
# не доехал. Счётчик импульсов — лишь то, что прошивка скомандовала.


@dataclass
class CalPoint:
    pulses: tuple[int, int, int]
    encoder: tuple[int, int, int] = (0, 0, 0)

    def measure(self) -> tuple[float, float, float]:
        """Положение вала каждого мотора в ГРАДУСАХ — по энкодеру."""
        return tuple(e / ENCODER_TICKS_PER_DEG for e in self.encoder)


@dataclass
class CalResult:
    ok: bool
    message: str = ""
    gear: float = 0.0
    gear_per_motor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    z_top: float = 0.0
    z_bottom: float = 0.0
    z_home: float = 0.0
    z_min: float = 0.0
    z_max: float = 0.0
    angle_top: float = 0.0
    angle_bottom: float = 0.0
    warnings: list[str] = field(default_factory=list)
    slope: tuple[float, float, float] = (0.0, 0.0, 0.0)
    intercept: tuple[float, float, float] = (0.0, 0.0, 0.0)


class ZCalibration:
    def __init__(self, kinematics: Optional[DeltaKinematics] = None):
        self.kin = kinematics or DeltaKinematics()
        self.top: Optional[CalPoint] = None
        self.bottom: Optional[CalPoint] = None
        self.result: Optional[CalResult] = None

    def reset(self) -> None:
        self.top = self.bottom = self.result = None

    @property
    def ready(self) -> bool:
        return self.top is not None and self.bottom is not None

    def compute(self, distance_mm: float, z_bottom_abs: Optional[float] = None,
                z_home_default: float = 700.0) -> CalResult:
        """
        distance_mm  — измеренное расстояние верх→низ.
        z_bottom_abs — если мерили расстояние от плоскости моторов до платформы
                       внизу; иначе середина хода считается домом z_home_default.
        """
        if not self.ready:
            return CalResult(False, "Не запомнены обе точки: нужен ВЕРХ и НИЗ.")
        if distance_mm <= 5:
            return CalResult(False, "Расстояние верх→низ должно быть больше 5 мм.")

        if z_bottom_abs is not None and z_bottom_abs > 0:
            z_bot = float(z_bottom_abs)
            z_top = z_bot - distance_mm
        else:
            z_top = z_home_default - distance_mm / 2
            z_bot = z_home_default + distance_mm / 2
        if z_top <= 100:
            return CalResult(False, f"Верхняя точка вышла на z={z_top:.0f} — "
                                    "проверь расстояние или задай высоту низа.")

        a_top = self.kin.arm_angle_at_z(z_top)
        a_bot = self.kin.arm_angle_at_z(z_bot)
        if a_top is None or a_bot is None:
            return CalResult(False, "Кинематика не решается для этих высот: "
                                    "проверь расстояние и геометрию плеч.")

        if not any(self.top.encoder) and not any(self.bottom.encoder):
            return CalResult(False, "Драйверы не отдали энкодер — обнови показания кнопкой «Прочитать».")

        top_deg, bot_deg = self.top.measure(), self.bottom.measure()
        slopes, intercepts, gears, warnings = [], [], [], []
        for m in range(3):
            d_motor = bot_deg[m] - top_deg[m]          # градусы ВАЛА между точками
            da = a_bot - a_top                        # градусы ПЛЕЧА по модели
            if abs(d_motor) < 0.5:
                return CalResult(False, f"Мотор {m + 1}: вал между верхом и низом почти не "
                                        f"повернулся ({d_motor:.2f}°). Точки взяты в одном месте "
                                        f"или мотор не двигался.")
            k = d_motor / da                          # градусов вала на градус плеча = редуктор (со знаком)
            slopes.append(k)
            intercepts.append(top_deg[m] - k * a_top)
            gears.append(abs(k))

        gear = sum(gears) / 3
        spread = (max(gears) - min(gears)) / gear * 100 if gear else 0
        if spread > 5:
            warnings.append(f"Масштаб по моторам расходится на {spread:.0f}% "
                            f"({', '.join(f'{g:.2f}' for g in gears)}): точки взяты "
                            "с перекосом платформы или моторы двигались по-разному.")
        signs = {1 if k > 0 else -1 for k in slopes}
        if len(signs) > 1:
            warnings.append("Знаки хода моторов разные — у одного из них перевёрнуто "
                            "направление. Сначала выставь знаки в панели «Рабочая область».")

        lim = self.kin
        if a_top < lim.angle_min or a_bot > lim.angle_max:
            warnings.append(f"Углы плеч {a_top:.1f}°…{a_bot:.1f}° выходят за пределы "
                            f"{lim.angle_min:.0f}…{lim.angle_max:.0f}° — расширь их в "
                            "панели «Рабочая область», иначе часть зоны будет недоступна.")

        res = CalResult(
            ok=True, gear=round(gear, 3), gear_per_motor=tuple(round(g, 3) for g in gears),
            z_top=round(z_top, 1), z_bottom=round(z_bot, 1),
            z_home=round((z_top + z_bot) / 2, 1),
            z_min=round(z_top + Z_MARGIN_MM, 1), z_max=round(z_bot - Z_MARGIN_MM, 1),
            angle_top=round(a_top, 2), angle_bottom=round(a_bot, 2),
            warnings=warnings, slope=tuple(slopes), intercept=tuple(intercepts),
        )
        self.result = res
        return res

    def z_at_encoder(self, encoder: tuple[int, int, int]) -> Optional[float]:
        """Текущая высота по энкодерам драйверов (после compute)."""
        if self.result is None or not self.result.ok:
            return None
        zs = []
        for m in range(3):
            k, c = self.result.slope[m], self.result.intercept[m]
            angle = (encoder[m] / ENCODER_TICKS_PER_DEG - c) / k
            z = self.kin.z_from_arm_angle(angle)
            if z is not None:
                zs.append(z)
        return round(sum(zs) / len(zs), 1) if zs else None
