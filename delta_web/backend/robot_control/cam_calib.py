"""
cam_calib.py — привязка камеры к роботу.

Зрение отдаёт координаты печенья в «мм камеры»: (0,0) = центр кадра, оси —
оси кадра, масштаб из высоты камеры. Робот же живёт в своих осях, и камера
над ним стоит как получилось. Привязка — аффинное преобразование
    [rx]   [a b] [vx]   [tx]
    [ry] = [c d] [vy] + [ty]
по парам «где печенье видит камера» ↔ «где над ним оказался схват».

2 точки — подобие (масштаб, поворот, сдвиг; зеркало — по флагу),
3 и больше — полное аффинное по МНК (ловит и неравный масштаб по осям),
5 и больше — проективное (гомография 3×3): камера, глядящая на поле
наискось, даёт перспективу, которую аффинная модель не ловит. Берётся та
модель, у которой невязка меньше. Хранится в JSON рядом с проектом.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


@dataclass
class CamPoint:
    vx: float           # мм камеры (до привязки)
    vy: float
    rx: float           # мм робота (где стоял схват)
    ry: float
    det_id: int = -1


@dataclass
class CamCalibration:
    points: list[CamPoint] = field(default_factory=list)
    mirror: bool = False                       # для 2 точек: камера смотрит «зеркально»
    matrix: list[list[float]] = field(default_factory=lambda: [row[:] for row in IDENTITY])
    homography: Optional[list[list[float]]] = None   # 3×3, если проективная модель точнее
    residual_mm: float = 0.0                   # средняя невязка по точкам
    pending: Optional[dict] = None             # отмеченное печенье, ждём «схват над ним»

    # ------------------------------------------------------------ математика
    def apply(self, vx: float, vy: float) -> tuple[float, float]:
        return self._apply_matrix(self.map_matrix(), vx, vy)

    @staticmethod
    def _apply_matrix(m: list[list[float]], vx: float, vy: float) -> tuple[float, float]:
        x = m[0][0] * vx + m[0][1] * vy + m[0][2]
        y = m[1][0] * vx + m[1][1] * vy + m[1][2]
        if len(m) == 3:                        # проективная: делим на w
            w = m[2][0] * vx + m[2][1] * vy + m[2][2]
            if abs(w) < 1e-9:
                return (x, y)
            return (x / w, y / w)
        return (x, y)

    def map_matrix(self) -> list[list[float]]:
        """Матрица, которой пользуется зрение: 3×3 (проективная) или 2×3 (аффинная)."""
        return self.homography if self.homography else self.matrix

    def recompute(self) -> None:
        pts = self.points
        self.homography = None
        if len(pts) < 2:
            self.matrix = [row[:] for row in IDENTITY]
            self.residual_mm = 0.0
            return
        if len(pts) == 2:
            self.matrix = self._similarity(pts[0], pts[1], self.mirror)
        else:
            self.matrix = self._affine_lsq(pts)
        self.residual_mm = self._residual(self.matrix)
        if len(pts) >= 5:
            H = self._homography_lsq(pts)
            if H is not None:
                res_h = self._residual(H)
                if res_h < 0.8 * self.residual_mm:      # берём проективную, только если заметно точнее
                    self.homography = H
                    self.residual_mm = res_h

    def _residual(self, m: list[list[float]]) -> float:
        errs = []
        for p in self.points:
            x, y = self._apply_matrix(m, p.vx, p.vy)
            errs.append(math.hypot(x - p.rx, y - p.ry))
        return round(sum(errs) / max(len(errs), 1), 2)

    @staticmethod
    def _homography_lsq(pts: list[CamPoint]) -> Optional[list[list[float]]]:
        """Гомография камера→робот по МНК (DLT, h33 = 1). None, если система вырождена."""
        try:
            import numpy as np
        except Exception:
            return None
        rows, rhs = [], []
        for p in pts:
            rows.append([p.vx, p.vy, 1, 0, 0, 0, -p.rx * p.vx, -p.rx * p.vy]); rhs.append(p.rx)
            rows.append([0, 0, 0, p.vx, p.vy, 1, -p.ry * p.vx, -p.ry * p.vy]); rhs.append(p.ry)
        A = np.array(rows, float); b = np.array(rhs, float)
        try:
            h, *_ = np.linalg.lstsq(A, b, rcond=None)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(h)):
            return None
        H = [[float(h[0]), float(h[1]), float(h[2])],
             [float(h[3]), float(h[4]), float(h[5])],
             [float(h[6]), float(h[7]), 1.0]]
        # перспектива не должна менять знак w внутри разумного поля (±300 мм камеры)
        for vx in (-300, 300):
            for vy in (-300, 300):
                if H[2][0] * vx + H[2][1] * vy + 1.0 <= 0.2:
                    return None
        return H

    @staticmethod
    def _similarity(p1: CamPoint, p2: CamPoint, mirror: bool) -> list[list[float]]:
        s = -1.0 if mirror else 1.0            # зеркало = переворот оси Y камеры
        v1 = (p1.vx, s * p1.vy); v2 = (p2.vx, s * p2.vy)
        dvx, dvy = v2[0] - v1[0], v2[1] - v1[1]
        drx, dry = p2.rx - p1.rx, p2.ry - p1.ry
        lv = math.hypot(dvx, dvy)
        if lv < 1e-6:
            return [row[:] for row in IDENTITY]
        scale = math.hypot(drx, dry) / lv
        ang = math.atan2(dry, drx) - math.atan2(dvy, dvx)
        a, b = scale * math.cos(ang), -scale * math.sin(ang)
        c, d = scale * math.sin(ang), scale * math.cos(ang)
        # учесть зеркало в самой матрице: M·diag(1, s)
        b *= s; d *= s
        tx = p1.rx - (a * p1.vx + b * p1.vy)
        ty = p1.ry - (c * p1.vx + d * p1.vy)
        return [[a, b, tx], [c, d, ty]]

    @staticmethod
    def _affine_lsq(pts: list[CamPoint]) -> list[list[float]]:
        # нормальные уравнения 3×3 для каждой строки матрицы (без numpy)
        A = [[p.vx, p.vy, 1.0] for p in pts]
        def solve(rhs):
            n = 3
            M = [[sum(A[k][i] * A[k][j] for k in range(len(A))) for j in range(n)] for i in range(n)]
            v = [sum(A[k][i] * rhs[k] for k in range(len(A))) for i in range(n)]
            # Гаусс с выбором главного элемента
            for col in range(n):
                piv = max(range(col, n), key=lambda r: abs(M[r][col]))
                if abs(M[piv][col]) < 1e-9:
                    return None
                M[col], M[piv] = M[piv], M[col]; v[col], v[piv] = v[piv], v[col]
                for r in range(n):
                    if r == col: continue
                    f = M[r][col] / M[col][col]
                    for cc in range(col, n): M[r][cc] -= f * M[col][cc]
                    v[r] -= f * v[col]
            return [v[i] / M[i][i] for i in range(n)]
        row_x = solve([p.rx for p in pts]); row_y = solve([p.ry for p in pts])
        if row_x is None or row_y is None:      # точки на одной прямой — берём подобие по крайним
            return CamCalibration._similarity(pts[0], pts[-1], False)
        return [row_x, row_y]

    # ------------------------------------------------------------ описание
    def describe(self) -> dict:
        m = self.matrix
        sx = math.hypot(m[0][0], m[1][0]); sy = math.hypot(m[0][1], m[1][1])
        det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
        ang = math.degrees(math.atan2(m[1][0], m[0][0]))
        return {
            "points": [p.__dict__ for p in self.points],
            "n": len(self.points), "pending": self.pending, "mirror": self.mirror,
            "matrix": [[round(v, 5) for v in row] for row in m],
            "scale_x": round(sx, 3), "scale_y": round(sy, 3), "angle_deg": round(ang, 1),
            "mirrored": det < 0, "residual_mm": self.residual_mm,
            "projective": self.homography is not None,
            "active": len(self.points) >= 2,
        }

    # ------------------------------------------------------------ файл
    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"points": [p.__dict__ for p in self.points], "mirror": self.mirror},
                                   ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CamCalibration":
        cal = cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            cal.points = [CamPoint(**p) for p in data.get("points", [])]
            cal.mirror = bool(data.get("mirror", False))
        except Exception:
            pass
        cal.recompute()
        return cal
