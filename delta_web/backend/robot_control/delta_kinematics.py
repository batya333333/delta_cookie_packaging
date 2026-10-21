"""
delta_kinematics.py — обратная кинематика дельта-робота.

Точная копия математики из прошивки delta_web/firmware (3.3-esp32): те же
геометрия, знаки и пределы углов. Робот по-прежнему считает углы сам — Python
использует кинематику, чтобы ЗАРАНЕЕ понять, достижима ли точка, и чтобы по
энкодерам восстанавливать X/Y/Z (прямая задача).

В исходном скетче (и в рабочем Tk-проекте) обратная задача была с ошибкой:
шарнир основания и шарнир платформы сидели на одном радиусе −(R−r), а в
коэффициентах прямой локтя — на нуле. Тяга получалась 723…750 мм вместо 710,
углы врали на 6…13°. Здесь — классическая формула (Trossen).

Z-соглашение: МЕНЬШЕ Z = ВЫШЕ (ik_z = -z).
"""

from __future__ import annotations

import logging
import math
from typing import Optional

# Геометрия — должна совпадать с прошивкой.
# Длины плеча и тяги между центрами шарниров: замеры владельца 2026-09-17.
# Это ЗАВОДСКИЕ значения; рабочие лежат в GEOMETRY и приходят от платы (3.7+).
BASE_RADIUS = 68.4
EFFECTOR_RADIUS = 28.8
UPPER_ARM = 300.0
LOWER_ARM = 510.0

# Текущая геометрия — одна на процесс: все экземпляры DeltaKinematics читают её
# в момент расчёта, поэтому следуют за платой без пересоздания.
#   base_r — от центра до оси мотора, eff_r — радиус платформы,
#   upper — плечо, lower — тяга (мм, между центрами шарниров)
GEOMETRY_DEFAULTS = {"base_r": BASE_RADIUS, "eff_r": EFFECTOR_RADIUS,
                     "upper": UPPER_ARM, "lower": LOWER_ARM}
GEOMETRY: dict = dict(GEOMETRY_DEFAULTS)


def set_geometry(base_r: Optional[float] = None, eff_r: Optional[float] = None,
                 upper: Optional[float] = None, lower: Optional[float] = None) -> bool:
    """Обновить геометрию (None — оставить). True, если что-то изменилось."""
    changed = False
    for key, val in (("base_r", base_r), ("eff_r", eff_r), ("upper", upper), ("lower", lower)):
        if val is None:
            continue
        val = float(val)
        if math.isfinite(val) and abs(GEOMETRY[key] - val) > 1e-6:
            GEOMETRY[key] = val
            changed = True
    return changed


def reset_geometry() -> None:
    GEOMETRY.update(GEOMETRY_DEFAULTS)
MOTOR_ANGLES = (-90.0, 30.0, 150.0)
STEPS_PER_DEGREE = 20.0
IK_Z_SIGN = -1.0

# Коробка границ по умолчанию — широкая; настоящий предел — углы плеч (поточечно).
# Достижимость проверяется по текущей геометрии и пределам углов в check().
X_LIMIT_MM = 350.0
Y_LIMIT_MM = 350.0
Z_MIN_MM = 450.0
Z_MAX_MM = 1000.0

RAW_ANGLE_MIN = -50.0
RAW_ANGLE_MAX = 75.0


class DeltaKinematics:
    def __init__(self, *, x_limit: float = X_LIMIT_MM, y_limit: float = Y_LIMIT_MM,
                 z_min: float = Z_MIN_MM, z_max: float = Z_MAX_MM,
                 angle_min: float = RAW_ANGLE_MIN, angle_max: float = RAW_ANGLE_MAX):
        self.logger = logging.getLogger(__name__)
        self.x_limit = x_limit
        self.y_limit = y_limit
        self.z_min = z_min
        self.z_max = z_max
        self.angle_min = angle_min
        self.angle_max = angle_max

    def update_limits(self, state) -> None:
        """Синхронизация с лимитами, которые сообщила прошивка (RobotState)."""
        self.x_limit = state.x_limit
        self.y_limit = state.y_limit
        # Границы Z могли ввести в любом порядке — зона между ними.
        self.z_min = min(state.z_min, state.z_max)
        self.z_max = max(state.z_min, state.z_max)
        self.angle_min = state.angle_min
        self.angle_max = state.angle_max

    # ---------------------------------------------------------------
    @staticmethod
    def _arm_angle(x: float, y: float, ik_z: float, motor_angle_deg: float) -> Optional[float]:
        """В плоскости плеча: ось мотора в (0, y1), y1 = −R; шарнир платформы в
        (x0, y0 − r, z). Локоть — на окружности плеча вокруг оси и на
        расстоянии тяги от шарнира. 0° = горизонтально, больше = ниже.
        Геометрия — из GEOMETRY на момент вызова."""
        g = GEOMETRY
        upper, lower = g["upper"], g["lower"]
        phi = math.radians(motor_angle_deg)
        x0 = x * math.cos(phi) + y * math.sin(phi)
        y0 = y * math.cos(phi) - x * math.sin(phi) - g["eff_r"]
        y1 = -g["base_r"]
        z0 = ik_z
        if abs(z0) < 0.001:
            return None

        a = (x0 * x0 + y0 * y0 + z0 * z0 + upper ** 2 - lower ** 2 - y1 * y1) / (2.0 * z0)
        b = (y1 - y0) / z0
        d = -((a + b * y1) ** 2) + upper ** 2 * (b * b + 1.0)
        if d < 0.0:
            return None

        yj = (y1 - a * b - math.sqrt(d)) / (b * b + 1.0)   # внешнее решение локтя
        zj = a + b * yj
        deg = math.degrees(math.atan2(-zj, (y1 - yj)))
        if yj > y1:
            deg += 180.0
        return deg

    def angles_raw(self, x: float, y: float, z: float) -> Optional[tuple[float, float, float]]:
        """Углы трёх плеч без проверки лимитов; None, если точка не решается."""
        ik_z = IK_Z_SIGN * z
        out = []
        for m in MOTOR_ANGLES:
            a = self._arm_angle(x, y, ik_z, m)
            if a is None or math.isnan(a):
                return None
            out.append(a)
        return tuple(out)

    def forward(self, angles: tuple[float, float, float],
                guess: tuple[float, float, float] = (0.0, 0.0, 700.0)) -> Optional[tuple[float, float, float]]:
        """
        Прямая задача: по углам плеч (например, с энкодеров) найти X/Y/Z.

        Считается численно — методом Ньютона поверх той же обратной кинематики,
        что стоит в прошивке. Так факт и задание всегда живут в одной модели,
        даже если геометрическая формула IK не идеальна.
        """
        p = [float(guess[0]), float(guess[1]), float(guess[2])]
        target = [float(a) for a in angles]
        for _ in range(40):
            cur = self.angles_raw(*p)
            if cur is None:
                return None
            r = [cur[i] - target[i] for i in range(3)]
            if max(abs(v) for v in r) < 1e-5:
                break
            # численный якобиан 3×3
            J = [[0.0] * 3 for _ in range(3)]
            h = 0.05
            for j in range(3):
                q = list(p); q[j] += h
                cq = self.angles_raw(*q)
                if cq is None:
                    return None
                for i in range(3):
                    J[i][j] = (cq[i] - cur[i]) / h
            # решаем J·d = r (Крамер)
            det = (J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
                   - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
                   + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]))
            if abs(det) < 1e-9:
                return None
            def solve_col(col):
                M = [row[:] for row in J]
                for i in range(3):
                    M[i][col] = r[i]
                return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) / det
            d = [solve_col(0), solve_col(1), solve_col(2)]
            for i in range(3):
                p[i] -= d[i]
        else:
            return None
        return (round(p[0], 2), round(p[1], 2), round(p[2], 2))

    def forward_robust(self, angles: tuple[float, float, float], guesses=()) -> Optional[tuple[float, float, float]]:
        """
        Прямая задача, которая не теряется: Ньютон из подсказок, потом из сетки по рабочей зоне.
        Подсказка «где плата думает» после неверного SetPos лежит в сотнях мм от правды, и
        Ньютон из неё уходит в недостижимое — тогда «факт» пропадал как раз тогда, когда нужен.
        Ответ проверяется обратной задачей (≤ 0,01°).
        """
        def good(p):
            if p is None:
                return False
            a = self.angles_raw(*p)
            return a is not None and max(abs(a[i] - angles[i]) for i in range(3)) < 0.01
        tried = [tuple(g) for g in guesses if g is not None] + [(0.0, 0.0, 700.0)]
        for g in tried:
            p = self.forward(angles, guess=g)
            if good(p):
                return p
        for z in (700.0, 550.0, 850.0, 450.0, 1000.0):
            for x in (0.0, -200.0, 200.0):
                for y in (0.0, -200.0, 200.0):
                    p = self.forward(angles, guess=(x, y, z))
                    if good(p):
                        return p
        return None

    def to_angles(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """Углы трёх плеч в градусах. ValueError, если точка недостижима."""
        reason = self.check(x, y, z)
        if reason:
            raise ValueError(reason)
        ik_z = IK_Z_SIGN * z
        angles = [self._arm_angle(x, y, ik_z, m) for m in MOTOR_ANGLES]
        return tuple(angles)  # type: ignore[return-value]

    def check(self, x: float, y: float, z: float) -> Optional[str]:
        """None = точка достижима, иначе текст причины (как коды ошибок прошивки)."""
        if abs(x) > self.x_limit or abs(y) > self.y_limit:
            return "XY_OUT_OF_RANGE"
        if z < self.z_min or z > self.z_max:
            return "Z_OUT_OF_RANGE"

        ik_z = IK_Z_SIGN * z
        for motor_angle in MOTOR_ANGLES:
            angle = self._arm_angle(x, y, ik_z, motor_angle)
            if angle is None or math.isnan(angle):
                return "MATH_FAIL"
            if angle < self.angle_min or angle > self.angle_max:
                return "ANGLE_OUT_OF_RANGE"
        return None

    def arm_angle_at_z(self, z: float) -> Optional[float]:
        """Угол плеча (°) в центре зоны (x=y=0) на высоте z. Лимиты не проверяет."""
        return self._arm_angle(0.0, 0.0, IK_Z_SIGN * z, MOTOR_ANGLES[0])

    def z_from_arm_angle(self, angle_deg: float, lo: float = 150.0, hi: float = 1500.0) -> Optional[float]:
        """
        Обратная задача для калибровки: по углу плеча найти z (x=y=0).
        На краях диапазона IK не решается (возвращает None), поэтому сначала
        ищем отрезок, где решение есть и угол проходит через искомый, потом бисекция.
        """
        prev_z, prev_a = None, None
        z = lo
        while z <= hi:
            a = self.arm_angle_at_z(z)
            if a is not None and prev_a is not None and \
                    (min(prev_a, a) <= angle_deg <= max(prev_a, a)):
                z_lo, z_hi, a_lo = prev_z, z, prev_a
                for _ in range(60):
                    mid = (z_lo + z_hi) / 2
                    a_mid = self.arm_angle_at_z(mid)
                    if a_mid is None:
                        return None
                    if (a_mid < angle_deg) == (a_lo < angle_deg):
                        z_lo, a_lo = mid, a_mid
                    else:
                        z_hi = mid
                return (z_lo + z_hi) / 2
            if a is not None:
                prev_z, prev_a = z, a
            z += 5.0
        return None

    def is_reachable(self, x: float, y: float, z: float) -> bool:
        return self.check(x, y, z) is None

    @staticmethod
    def angle_to_steps(angle_deg: float, dir_sign: int = -1) -> int:
        return int(round(angle_deg * STEPS_PER_DEGREE * dir_sign))
