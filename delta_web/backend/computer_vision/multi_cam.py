"""
multi_cam.py — несколько верхних камер над полотном как одна система координат.

Камеры висят по разные стороны полотна и смотрят наискось, поэтому у каждой
своя привязка «пиксель кадра → мм робота» на плоскости верха печенья:

    3 точки    — аффинная (грубо: перспективу наклонной камеры не ловит);
    4 точки    — проективная (гомография) точно через 4 точки, проверить нечем;
    5+ точек   — проективная по МНК и честная ошибка «без этой точки» (LOO);
    10+ точек  — ещё радиальная дисторсия объектива, если она заметно помогает.

Точки бывают двух видов:
    касание    — печенье в кадре ↔ схват робота над ним (истина от робота);
    cam:A      — печенье, которое уже привязанная камера A видит в мм робота:
                 вторая камера учится у первой по печеньям, робот не нужен.

Слияние (Fuser): детекции всех камер в мм робота сводятся в общие печенья с
одним ID. Печенье, видимое двумя камерами, — одна строка: координата —
взвешенное среднее, «расхождение» — насколько камеры не согласны (главный
показатель, что привязки соотносятся). Печенье, закрытое от одной камеры
плечом робота или корпусом, продолжает жить по другой.
"""

from __future__ import annotations

import base64
import itertools
import json
import math
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Optional

import cv2
import numpy as np

ROLES = ("A", "B", "C")
_VERSIONS = itertools.count(1)       # номер каждой подгонки уникален среди всех привязок (ключ кэша в пульте)


# ═══════════════════════════════════════════════════════════════════════
# КАКИЕ КАМЕРЫ ПОДКЛЮЧЕНЫ
# ═══════════════════════════════════════════════════════════════════════

def list_cameras(timeout: float = 15.0) -> list[dict]:
    """
    Камеры в порядке индексов OpenCV: [{index, name, uid, model, port}].

    На macOS OpenCV (AVFoundation) нумерует камеры по возрастанию uniqueID, а не
    в порядке system_profiler. У двух одинаковых Brio uniqueID отличается номером
    USB-порта, поэтому индекс камеры постоянен, пока её не переткнули в другой порт.
    """
    if sys.platform != "darwin":
        return []
    try:
        out = subprocess.run(["system_profiler", "SPCameraDataType", "-json"],
                             capture_output=True, text=True, timeout=timeout).stdout
        items = json.loads(out).get("SPCameraDataType", [])
    except Exception:
        return []
    items = sorted(items, key=lambda it: str(it.get("spcamera_unique-id", "")))
    return [{"index": i, "name": str(it.get("_name", "?")), "uid": str(it.get("spcamera_unique-id", "")),
             "model": str(it.get("spcamera_model-id", "")), "port": port_label(str(it.get("spcamera_unique-id", "")))}
            for i, it in enumerate(items)]


def port_label(uid: str) -> str:
    """0x121200046d0943 → «USB 1212»: у USB-камер uniqueID = порт + VID + PID."""
    if uid.startswith("0x") and len(uid) > 10:
        loc = uid[2:-8].rstrip("0") or "0"
        return "USB " + loc
    return uid[:8] if uid else ""


# ═══════════════════════════════════════════════════════════════════════
# ОТПЕЧАТОК КАДРА: какая камера на каком месте
# ═══════════════════════════════════════════════════════════════════════
# Индекс камеры следует за USB-портом. Если камеры переткнули местами, индекс A
# достанется физической камере B, и её кадры пойдут через чужую привязку —
# координаты разъедутся молча. Поэтому при каждой точке привязки запоминаем
# мелкий «отпечаток» кадра (карта контуров 64×36), а при старте сравниваем.

THUMB_W, THUMB_H = 64, 36


def make_thumb(frame: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    g = cv2.resize(g, (THUMB_W * 4, THUMB_H * 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    mag = cv2.resize(mag, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
    top = float(mag.max())
    return np.clip(mag * (255.0 / top), 0, 255).astype(np.uint8) if top > 1e-6 else np.zeros((THUMB_H, THUMB_W), np.uint8)


def thumb_encode(t: np.ndarray) -> str:
    return base64.b64encode(t.astype(np.uint8).tobytes()).decode("ascii")


def thumb_decode(s: Optional[str]) -> Optional[np.ndarray]:
    try:
        a = np.frombuffer(base64.b64decode(s or ""), np.uint8)
        return a.reshape(THUMB_H, THUMB_W) if a.size == THUMB_W * THUMB_H else None
    except Exception:
        return None


def thumb_score(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    """Нормированная корреляция двух отпечатков: 1 — тот же вид, около 0 — чужой."""
    if a is None or b is None:
        return None
    x = a.astype(np.float32).ravel(); y = b.astype(np.float32).ravel()
    x -= x.mean(); y -= y.mean()
    n = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(x @ y / n) if n > 1e-6 else None


# ═══════════════════════════════════════════════════════════════════════
# ДИСТОРСИЯ: модель деления с одним коэффициентом
# ═══════════════════════════════════════════════════════════════════════
#   p_u = c + (p_d − c) / (1 + k1·r_d²),  r — радиус в долях полудиагонали кадра.
# k1 < 0 — «бочка» широкоугольника. Обратная функция решается в замкнутом виде.

def _undistort(pts: np.ndarray, k1: float, w: float, h: float) -> np.ndarray:
    if not k1:
        return pts
    c = np.array([w / 2.0, h / 2.0]); R = math.hypot(w, h) / 2.0
    d = (pts - c) / R
    r2 = (d * d).sum(axis=1, keepdims=True)
    return c + d / (1.0 + k1 * r2) * R


def _distort(pts: np.ndarray, k1: float, w: float, h: float) -> np.ndarray:
    if not k1:
        return pts
    c = np.array([w / 2.0, h / 2.0]); R = math.hypot(w, h) / 2.0
    u = (pts - c) / R
    ru = np.linalg.norm(u, axis=1)
    scale = np.ones_like(ru)
    disc = 1.0 - 4.0 * k1 * ru * ru
    nz = ru > 1e-12
    good = nz & (disc >= 0)
    scale[good] = ((1.0 - np.sqrt(disc[good])) / (2.0 * k1 * ru[good])) / ru[good]
    scale[nz & (disc < 0)] = np.nan                       # за пределом модели
    return c + u * scale[:, None] * R


# ═══════════════════════════════════════════════════════════════════════
# ПРИВЯЗКА ОДНОЙ КАМЕРЫ: пиксель → мм робота на плоскости печенья
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class CalPoint:
    px: float               # пиксель кадра (в разрешении, в котором записаны точки)
    py: float
    rx: float               # мм робота
    ry: float
    src: str = "touch"      # touch — схват над печеньем; cam:A — по камере A; manual; demo
    t: float = 0.0


class PlaneMap:
    MIN_HULL_FRAC = 0.01    # оболочка точек — хотя бы 1 % кадра, иначе точки «на одной линии»
    OUTLIER_MM = 15.0       # точка-выброс: ошибка без неё > max(15 мм, 4 × медианы)

    def __init__(self, w: int = 1920, h: int = 1080, points: Optional[list] = None):
        self.w, self.h = int(w), int(h)          # разрешение, в котором записаны точки
        self.points: list[CalPoint] = list(points or [])
        self.uid = ""                            # какой камерой сняты точки
        # точность, измеренная снаружи (автопривязка: ошибка «без точки» по меткам платформы, мм).
        # Точки автопривязки — расчётная сетка, её собственная ошибка ~0 и ничего не говорит.
        self.acc_mm: Optional[float] = None
        # проекция камеры из автопривязки: {"P": 3×4, "k1", "marks": {id: [dx, dy]}} — по ней
        # платформа находится в кадре, и позу робота можно восстановить без SetPos
        self.proj: Optional[dict] = None
        self.plane_h: float = 8.0                # на какой высоте над полотном лежат печенья в этой привязке
        self.thumb: Optional[str] = None         # отпечаток кадра этой камеры
        self._sx = self._sy = 1.0                # текущий кадр → разрешение точек
        self.aspect_warn = False
        self.version = 0
        self._model: tuple = (None, None, 0.0, 1.0)   # (M, M⁻¹, k1, знак w у точек) — меняется целиком
        self.fit()

    # ------------------------------------------------------------ кадр
    def set_frame(self, W: int, H: int) -> None:
        """Под какое разрешение идут детекции. Точки хранятся в своём и масштабируются."""
        if W <= 0 or H <= 0:
            return
        if not self.points:
            self.w, self.h = int(W), int(H)
        self._sx, self._sy = self.w / float(W), self.h / float(H)
        self.aspect_warn = abs(self.w / self.h - W / H) > 0.01

    def frame_to_cal(self, px: float, py: float) -> tuple[float, float]:
        return px * self._sx, py * self._sy

    # ------------------------------------------------------------ подгонка
    def fit(self) -> None:
        """Пересчитать привязку по точкам. Поток зрения в это время продолжает
        работать со старой моделью: новая публикуется одним присваиванием."""
        res = self._fit_local()
        self._model = (res["M"], res["Minv"], res["k1"], res["wref"])
        for k in ("kind", "errors", "fit_rms", "loo_rms", "loo_max", "excluded", "hull", "note"):
            setattr(self, k, res[k])
        self.version = next(_VERSIONS)

    def _fit_local(self) -> dict:
        out = {"M": None, "Minv": None, "k1": 0.0, "wref": 1.0, "kind": "none", "errors": [None] * len(self.points),
               "fit_rms": None, "loo_rms": None, "loo_max": None, "excluded": set(), "hull": [], "note": ""}
        self._fit_into(out)
        return out

    def _fit_into(self, o: dict) -> None:
        pts = list(self.points)
        n = len(pts)
        if n < 3:
            o["note"] = f"нужно ещё {3 - n} {'точка' if 3 - n == 1 else 'точки'}: привязка работает с 3, точная — с 5"
            return
        P = np.array([[p.px, p.py] for p in pts], float)
        R = np.array([[p.rx, p.ry] for p in pts], float)
        hull = cv2.convexHull(P.astype(np.float32))
        o["hull"] = hull.reshape(-1, 2).round(1).tolist()
        if cv2.contourArea(hull) < self.MIN_HULL_FRAC * self.w * self.h:
            o["note"] = "точки почти на одной линии — поставь печенье в других углах кадра"
            return
        kind = "homography" if n >= 4 else "affine"
        used = list(range(n))

        # Выбросы. Большая ошибка «без этой точки» у 6–8 точек чаще значит «точка на краю,
        # остальные её экстраполируют», чем «точка плохая». Поэтому исключаем, только если
        # без неё остальные точки согласуются хотя бы вдвое лучше, и не раньше 7 точек.
        if n >= 7:
            for _ in range(max(1, n // 6)):
                loo = self._loo(P[used], R[used], kind, 0.0)
                if loo is None or len(used) <= 6:
                    break
                j = int(np.argmax(loo)); med = float(np.median(loo))
                if loo[j] <= max(self.OUTLIER_MM, 4.0 * med):
                    break
                keep = [u for k, u in enumerate(used) if k != j]
                others = float(np.sqrt(np.mean(np.delete(loo, j) ** 2)))
                after = self._rms(self._loo(P[keep], R[keep], kind, 0.0))
                if after is None or after >= 0.5 * others:
                    break
                o["excluded"].add(used[j])
                used = keep

        # Дисторсия объектива — только когда точек много, и проверка вложенная: k1 для
        # каждой отложенной точки подбирается без неё, иначе подбор находит «улучшение»
        # в шуме и показывает точность лучше настоящей.
        k1 = 0.0
        nested_err = None
        if kind == "homography" and len(used) >= 15:
            base = self._rms(self._loo(P[used], R[used], kind, 0.0))
            if base is not None:
                errs_n = []
                for i in range(len(used)):
                    rest = [u for k, u in enumerate(used) if k != i]
                    ki, _ = self._golden(lambda k: self._rms(self._loo(P[rest], R[rest], kind, k)), -0.35, 0.35, iters=16)
                    Mi = self._solve(P[rest], R[rest], kind, ki)
                    if Mi is None:
                        errs_n = None
                        break
                    m = self._apply(Mi, _undistort(P[used[i]:used[i] + 1], ki, self.w, self.h))[0]
                    errs_n.append(float(np.hypot(*(m - R[used[i]]))))
                if errs_n and np.all(np.isfinite(errs_n)):
                    nested = float(np.sqrt(np.mean(np.square(errs_n))))
                    if nested < 0.8 * base and base - nested >= 0.5:
                        k1, _ = self._golden(lambda k: self._rms(self._loo(P[used], R[used], kind, k)), -0.35, 0.35)
                        nested_err = np.array(errs_n)

        M = self._solve(P[used], R[used], kind, k1)
        if M is not None and kind == "homography" and not self._sane(M, P[used], k1):
            o["note"] = "проективная привязка вырождена (точки подозрительные) — пока аффинная; проверь точки с большой ошибкой"
            kind = "affine"
            k1 = 0.0
            nested_err = None
            M = self._solve(P[used], R[used], kind, 0.0)
        if M is None:
            o["note"] = o["note"] or "привязка не решается — проверь точки"
            return
        try:
            Minv = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            o["note"] = "привязка вырождена"
            return
        wv = np.hstack([_undistort(P[used], k1, self.w, self.h), np.ones((len(used), 1))]) @ M[2]
        o.update(M=M, Minv=Minv, kind=kind, k1=k1, wref=1.0 if float(np.mean(wv)) >= 0 else -1.0)

        mapped = self._apply(M, _undistort(P, k1, self.w, self.h))
        fit_err = np.linalg.norm(mapped - R, axis=1)
        o["fit_rms"] = round(float(np.sqrt(np.mean(fit_err[used] ** 2))), 2)
        loo = nested_err if nested_err is not None else self._loo(P[used], R[used], kind, k1)
        errs: list[Optional[float]] = [None] * n
        if loo is not None:
            for k, u in enumerate(used):
                errs[u] = round(float(loo[k]), 1)
            o["loo_rms"] = round(float(np.sqrt(np.mean(loo ** 2))), 2)
            o["loo_max"] = round(float(loo.max()), 1)
        for u in o["excluded"]:
            errs[u] = round(float(fit_err[u]), 1)
        o["errors"] = errs
        if kind == "homography" and len(used) == 4:
            o["note"] = "4 точки: проективная проходит через них точно — ошибку покажет пятая"
        elif kind == "affine":
            o["note"] = o["note"] or "3 точки: аффинная, перспективу не ловит — добавь ещё"

    @staticmethod
    def _apply(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
        ph = np.hstack([pts, np.ones((len(pts), 1))]) @ M.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return ph[:, :2] / ph[:, 2:3]

    def _solve(self, P: np.ndarray, R: np.ndarray, kind: str, k1: float) -> Optional[np.ndarray]:
        Pu = _undistort(P, k1, self.w, self.h)
        if not np.all(np.isfinite(Pu)):
            return None
        if kind == "homography":
            if len(P) < 4:
                return None
            H, _ = cv2.findHomography(Pu.astype(np.float64), R.astype(np.float64), 0)
            if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12:
                return None
            return H / H[2, 2]
        if len(P) < 3:
            return None
        A = np.hstack([Pu, np.ones((len(Pu), 1))])
        sol, *_ = np.linalg.lstsq(A, R, rcond=None)          # (3, 2): [x y 1] @ sol = мм
        M = np.eye(3)
        M[:2, :] = sol.T
        return M

    def _sane(self, M: np.ndarray, P: np.ndarray, k1: float) -> bool:
        """
        Горизонт гомографии не должен проходить через область точек (их оболочку,
        раздутую на 15 %), масштаб — разумный. Углы кадра не проверяем: наклонная
        камера может видеть стену над полотном, это нормально — там просто нет плоскости.
        """
        Pu = _undistort(P, k1, self.w, self.h)
        c = Pu.mean(axis=0)
        hull = cv2.convexHull(Pu.astype(np.float32)).reshape(-1, 2).astype(float)
        test = np.vstack([Pu, c + (hull - c) * 1.15, c[None, :]])
        wv = np.hstack([test, np.ones((len(test), 1))]) @ M[2]
        if not (np.all(wv > 1e-9) or np.all(wv < -1e-9)):
            return False
        J = self._jac(M, 0.0, float(c[0]), float(c[1]))
        s = math.sqrt(abs(float(np.linalg.det(J)))) if J is not None else 0.0
        return 0.02 <= s <= 20.0

    def _jac(self, M, k1, px, py, eps=1.0) -> Optional[np.ndarray]:
        pts = np.array([[px - eps, py], [px + eps, py], [px, py - eps], [px, py + eps]], float)
        m = self._apply(M, _undistort(pts, k1, self.w, self.h))
        if not np.all(np.isfinite(m)):
            return None
        return np.array([[(m[1, 0] - m[0, 0]) / (2 * eps), (m[3, 0] - m[2, 0]) / (2 * eps)],
                         [(m[1, 1] - m[0, 1]) / (2 * eps), (m[3, 1] - m[2, 1]) / (2 * eps)]])

    def _loo(self, P: np.ndarray, R: np.ndarray, kind: str, k1: float) -> Optional[np.ndarray]:
        """Ошибка каждой точки по привязке, построенной БЕЗ неё: честная оценка точности."""
        n = len(P)
        need = 5 if kind == "homography" else 4
        if n < need:
            return None
        out = np.zeros(n)
        for i in range(n):
            keep = np.arange(n) != i
            M = self._solve(P[keep], R[keep], kind, k1)
            if M is None:
                return None
            m = self._apply(M, _undistort(P[i:i + 1], k1, self.w, self.h))[0]
            if not np.all(np.isfinite(m)):
                return None
            out[i] = float(np.hypot(*(m - R[i])))
        return out

    @staticmethod
    def _rms(v: Optional[np.ndarray]) -> Optional[float]:
        return None if v is None else float(np.sqrt(np.mean(v ** 2)))

    @staticmethod
    def _golden(f, lo: float, hi: float, iters: int = 24):
        g = (math.sqrt(5) - 1) / 2
        a, b = lo, hi
        c, d = b - g * (b - a), a + g * (b - a)
        fc, fd = f(c), f(d)
        big = float("inf")
        for _ in range(iters):
            if (fc if fc is not None else big) < (fd if fd is not None else big):
                b, d, fd = d, c, fc
                c = b - g * (b - a); fc = f(c)
            else:
                a, c, fc = c, d, fd
                d = a + g * (b - a); fd = f(d)
        k = (a + b) / 2
        return k, f(k)

    # ------------------------------------------------------------ применение
    @property
    def ok(self) -> bool:
        return self._model[0] is not None

    @property
    def M(self) -> Optional[np.ndarray]:
        return self._model[0]

    @property
    def k1(self) -> float:
        return self._model[2]

    def to_robot(self, px: float, py: float) -> Optional[tuple[float, float]]:
        r = self.to_robot_many(np.array([[px, py]], float))
        if r is None or not np.all(np.isfinite(r[0])):
            return None
        return (round(float(r[0, 0]), 1), round(float(r[0, 1]), 1))

    def to_robot_many(self, pts: np.ndarray) -> Optional[np.ndarray]:
        """(n, 2) пикселей текущего кадра → (n, 2) мм робота; NaN там, где отображение не определено."""
        M, _, k1, wref = self._model
        if M is None or len(pts) == 0:
            return None
        P = _undistort(np.asarray(pts, float) * np.array([self._sx, self._sy]), k1, self.w, self.h)
        ph = np.hstack([P, np.ones((len(P), 1))]) @ M.T
        with np.errstate(divide="ignore", invalid="ignore"):
            out = ph[:, :2] / ph[:, 2:3]
        out[(np.sign(ph[:, 2]) != wref) | (np.abs(ph[:, 2]) < 1e-9)] = np.nan   # за горизонтом плоскости
        return out

    def to_pixel_many(self, pts: np.ndarray) -> Optional[np.ndarray]:
        """(n, 2) мм робота → (n, 2) пикселей текущего кадра; NaN — за горизонтом или вне модели."""
        M, Minv, k1, wref = self._model
        if Minv is None or len(pts) == 0:
            return None
        ph = np.hstack([np.asarray(pts, float), np.ones((len(pts), 1))]) @ Minv.T
        with np.errstate(divide="ignore", invalid="ignore"):
            Pu = ph[:, :2] / ph[:, 2:3]
        # точка «за спиной» камеры: знак w у отображения обратно в мм не тот, что у точек привязки
        back = np.hstack([Pu, np.ones((len(Pu), 1))]) @ M[2]
        Pu[np.sign(back) != wref] = np.nan
        P = _distort(Pu, k1, self.w, self.h)
        return P / np.array([self._sx, self._sy])

    def jacobian(self, px: float, py: float) -> Optional[np.ndarray]:
        """d(мм робота)/d(пиксель) в точке текущего кадра, 2×2."""
        M, _, k1, _w = self._model
        if M is None:
            return None
        cx, cy = self.frame_to_cal(px, py)
        J = self._jac(M, k1, cx, cy)
        return None if J is None else J @ np.diag([self._sx, self._sy])

    def footprint(self, W: int, H: int, per_side: int = 12, clamp: float = 900.0) -> list:
        """Край кадра W×H в мм робота — что эта камера видит на полотне (для карты сверху)."""
        if not self.ok:
            return []
        t = np.linspace(0.0, 1.0, per_side, endpoint=False)
        edge = np.vstack([np.column_stack([t * W, np.zeros_like(t)]), np.column_stack([np.full_like(t, W), t * H]),
                          np.column_stack([(1 - t) * W, np.full_like(t, H)]), np.column_stack([np.zeros_like(t), (1 - t) * H])])
        m = self.to_robot_many(edge)
        if m is None:
            return []
        m = m[np.all(np.isfinite(m), axis=1)]
        return np.clip(m, -clamp, clamp).round(0).tolist()

    def sigma(self) -> float:
        """Ожидаемая ошибка привязки, мм — вес камеры в слиянии."""
        if not self.ok:
            return 1e9
        if self.kind == "affine":
            return 12.0
        if self.acc_mm and self._only_auto():
            return max(1.5, float(self.acc_mm))
        if self.loo_rms is not None:
            return max(1.5, float(self.loo_rms))
        return 6.0

    # ------------------------------------------------------------ точки
    def add(self, p: CalPoint, dedup_px: float = 0.0) -> None:
        """Точка в координатах ТЕКУЩЕГО кадра (переводится в разрешение точек).
        dedup_px > 0: точка того же источника ближе этого по пикселям заменяет старую."""
        self.add_many([p], dedup_px)

    def add_many(self, pts: list, dedup_px: float = 0.0) -> None:
        keep = list(self.points)
        for p in pts:
            if not all(math.isfinite(float(v)) for v in (p.px, p.py, p.rx, p.ry)):
                continue                           # NaN/inf в файле сломал бы JSON пульта
            p.px, p.py = self.frame_to_cal(p.px, p.py)
            if dedup_px > 0:
                keep = [q for q in keep if not (q.src == p.src and math.hypot(q.px - p.px, q.py - p.py) < dedup_px)]
            keep.append(p)
        self.points = keep
        self.fit()

    def remove(self, i: int) -> None:
        if 0 <= i < len(self.points):
            del self.points[i]
            self.fit()

    def clear(self, src: Optional[str] = None) -> None:
        self.points = [] if src is None else [q for q in self.points if q.src != src]
        self.fit()

    # ------------------------------------------------------------ описание и файл
    def _only_auto(self) -> bool:
        return bool(self.points) and all(p.src == "auto" for p in self.points)

    def describe(self) -> dict:
        n = len(self.points)
        used = n - len(self.excluded)
        auto = bool(self.acc_mm) and self._only_auto()
        return {
            "n": n, "used": used, "ok": self.ok, "kind": self.kind, "k1": round(self.k1, 4),
            "fit_rms": self.fit_rms, "loo_rms": self.acc_mm if auto else self.loo_rms,
            "loo_max": None if auto else self.loo_max, "auto": auto,
            "sigma": round(self.sigma(), 1) if self.ok else None, "note": self.note,
            "w": self.w, "h": self.h, "aspect_warn": self.aspect_warn, "version": self.version,
            "touch": sum(1 for p in self.points if p.src == "touch"),
            "points": [dict(asdict(p), i=i, err=self.errors[i] if i < len(self.errors) else None,
                            excluded=i in self.excluded) for i, p in enumerate(self.points)],
            "hull": self.hull,
        }

    def to_dict(self) -> dict:
        return {"w": self.w, "h": self.h, "uid": self.uid, "thumb": self.thumb, "acc_mm": self.acc_mm, "proj": self.proj,
                "points": [asdict(p) for p in self.points]}

    @classmethod
    def from_dict(cls, d) -> "PlaneMap":
        """Из cameras.json. Кривые записи пропускаются, а не роняют запуск пульта."""
        d = d if isinstance(d, dict) else {}
        pts = []
        for p in d.get("points") if isinstance(d.get("points"), list) else []:
            try:
                v = [float(p[k]) for k in ("px", "py", "rx", "ry")]
                if not all(math.isfinite(x) for x in v):
                    continue
                pts.append(CalPoint(*v, src=str(p.get("src", "touch")), t=float(p.get("t", 0.0) or 0.0)))
            except (TypeError, ValueError, KeyError, AttributeError):
                continue
        try:
            w, h = int(d.get("w") or 1920), int(d.get("h") or 1080)
        except (TypeError, ValueError):
            w, h = 1920, 1080
        m = cls(max(1, w), max(1, h), pts)
        m.uid = str(d.get("uid", "") or "")
        m.thumb = d.get("thumb") if isinstance(d.get("thumb"), str) else None
        try:
            m.acc_mm = float(d["acc_mm"]) if d.get("acc_mm") not in (None, "") else None
        except (TypeError, ValueError):
            m.acc_mm = None
        pj = d.get("proj")
        try:
            if isinstance(pj, dict) and np.array(pj["P"], float).shape == (3, 4):
                m.proj = {"P": np.array(pj["P"], float).tolist(), "k1": float(pj.get("k1", 0.0)),
                          "marks": {str(k): [float(v[0]), float(v[1])] for k, v in (pj.get("marks") or {}).items()}}
        except (TypeError, ValueError, KeyError):
            m.proj = None
        return m


# ═══════════════════════════════════════════════════════════════════════
# СЛИЯНИЕ: детекции всех камер → общие печенья с одним ID
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class CamObs:
    """Одна детекция одной камеры (вход слияния)."""
    cam: str
    tid: int                          # id трека этой камеры (YOLO track)
    px: float
    py: float
    bbox: tuple
    conf: float
    t: float                          # время кадра, с
    x: Optional[float] = None         # мм робота по привязке этой камеры (None — не привязана)
    y: Optional[float] = None
    edge: bool = False                # бокс упёрся в край кадра — центр смещён
    w: float = 1.0                    # вес в слиянии


@dataclass
class FusedTrack:
    gid: int
    born: float
    members: dict = field(default_factory=dict)       # камера → CamObs (последнее наблюдение)
    x: Optional[float] = None
    y: Optional[float] = None
    t: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    conf: float = 0.0
    spread: float = 0.0                               # насколько камеры не согласны, мм
    conflict: float = 0.0                             # рядом печенье другой камеры: камеры видят его по-разному, мм
    conflict_until: float = 0.0
    last_seen: float = 0.0
    hist: deque = field(default_factory=lambda: deque(maxlen=40))


class Fuser:
    """
    Детекции всех камер → общие печенья с одним ID.

    Шаг: 1) наблюдение, чья связь «трек камеры → печенье» подтверждается другими
    камерами (или прогнозом) в пределах GATE_KEEP, остаётся на месте; 2) остальные
    раздаются глобальным назначением по камерам (венгерский алгоритм), новые —
    новыми печеньями; 3) печенья от разных камер ближе CONFLICT, которые не слились,
    помечаются конфликтом: это одно печенье, которое камеры видят по-разному, и
    брать его нельзя, пока привязки не поправят. Непривязанная камера даёт печенью
    ID, но с чужими камерами не сводится: сверить нечем.
    """
    GATE_NEW = 30.0        # мм: наблюдение цепляется к печенью не дальше этого
    GATE_KEEP = 20.0       # мм: связь держится, пока наблюдение не дальше (меньше половины шага печений 45 мм)
    SPLIT = 30.0           # мм: камеры в одном печенье не согласны сильнее — разделить и пометить конфликт
    MERGE = 25.0           # мм: два печенья от разных камер ближе этого — одно и то же
    CONFLICT = 42.0        # мм: не слились, но ближе этого — конфликт (два настоящих печенья не бывают ближе 45)
    FAR_CONFLICT = 90.0    # мм: одиночки разных камер, каждая в поле зрения другой, — тоже конфликт (сбитая камера)
    MEMBER_TTL = 0.5       # с: наблюдение камеры, не приславшей кадр в этом шаге, считается свежим столько
    KEEP = 1.5             # с: печенье без наблюдений живёт столько (ID не теряется за плечом)
    VEL_WINDOW = 1.0       # с: окно оценки скорости
    EDGE_W = 0.3           # вес бокса, упёршегося в край кадра

    def __init__(self) -> None:
        self.cam_weight: dict[str, float] = {}
        self.footprints: dict[str, np.ndarray] = {}   # что камера видит на полотне, мм робота
        self.reset()

    def reset(self) -> None:
        self.tracks: dict[int, FusedTrack] = {}
        self.links: dict[tuple, int] = {}            # (камера, id трека камеры) → общий ID
        self.link_seen: dict[tuple, float] = {}
        self._next = 1
        self.total = 0
        self._batch: set = set()
        self.agree: deque = deque(maxlen=400)        # (время, расхождение) печений, видимых ≥ 2 камерами

    def set_sigma(self, cam: str, sigma_mm: float) -> None:
        s = max(1.0, float(sigma_mm))
        self.cam_weight[cam] = 1.0 / (s * s)

    def set_footprint(self, cam: str, poly) -> None:
        pts = np.asarray(poly or [], np.float32).reshape(-1, 2)
        if len(pts) >= 3:
            self.footprints[cam] = pts
        else:
            self.footprints.pop(cam, None)

    def _sees(self, cam: str, x: float, y: float) -> bool:
        poly = self.footprints.get(cam)
        return poly is not None and cv2.pointPolygonTest(poly, (float(x), float(y)), True) > 30.0

    # ------------------------------------------------------------ шаг
    def update(self, obs_by_cam: dict, now: float) -> list[FusedTrack]:
        """
        obs_by_cam — детекции камер, приславших кадр в этом шаге; now — время
        самого свежего кадра пачки (не часы после инференса: при медленной сети
        кадр камеры A иначе успевал «протухнуть», пока считалась камера B).
        """
        self._batch = set(obs_by_cam)
        for tr in self.tracks.values():
            for cam in list(tr.members):
                if cam in self._batch:
                    del tr.members[cam]
        order = [c for c in ROLES if c in obs_by_cam] + sorted(c for c in obs_by_cam if c not in ROLES)
        for cam in order:
            for o in obs_by_cam[cam]:
                if o.x is not None and not (math.isfinite(o.x) and math.isfinite(o.y)):
                    o.x = o.y = None
                o.w = max(1e-6, o.conf) * self.cam_weight.get(o.cam, 1.0) * (self.EDGE_W if o.edge else 1.0)

        # 1) связи, которые подтверждаются
        loose: dict[str, list] = {cam: [] for cam in order}
        for cam in order:
            for o in sorted(obs_by_cam[cam], key=lambda o: -o.conf):
                key = (o.cam, o.tid)
                self.link_seen[key] = now
                tr = self.tracks.get(self.links.get(key, -1))
                keep = False
                if tr is not None and o.cam not in tr.members:
                    if o.x is None:
                        keep = not tr.members                 # непривязанное — только в одиночку
                    elif not any(m.x is None for m in tr.members.values()):
                        ref = self._ref(tr, o.t)
                        keep = ref is None or math.hypot(ref[0] - o.x, ref[1] - o.y) <= self.GATE_KEEP
                if keep:
                    self._attach(tr, o)
                else:
                    self.links.pop(key, None)
                    loose[cam].append(o)

        # 2) остальное — глобальным назначением по камерам
        for cam in order:
            pos = [o for o in loose[cam] if o.x is not None]
            if pos:
                cand = [tr for tr in self.tracks.values()
                        if cam not in tr.members and now - tr.last_seen <= self.KEEP
                        and not any(m.x is None for m in tr.members.values())]
                refs = [self._ref(tr, now) for tr in cand]
                cand = [(tr, r) for tr, r in zip(cand, refs) if r is not None]
                for o, tr in self._assign(pos, cand):
                    if tr is None:
                        tr = self._new(now)
                    self.links[(o.cam, o.tid)] = tr.gid
                    self._attach(tr, o)
            for o in loose[cam]:
                if o.x is None:
                    tr = self._new(now)
                    self.links[(o.cam, o.tid)] = tr.gid
                    self._attach(tr, o)

        for tr in list(self.tracks.values()):
            self._refresh(tr, now)
        self._merge(now)
        self._conflicts(now)
        self._expire(now)
        return sorted((tr for tr in self.tracks.values() if self._fresh(tr, now)), key=lambda t: t.gid)

    def _assign(self, obs: list, cand: list) -> list:
        """[(наблюдение, печенье | None)] — минимум суммы расстояний, не дальше GATE_NEW."""
        if not cand:
            return [(o, None) for o in obs]
        big = 1e6
        C = np.full((len(obs), len(cand)), big)
        for i, o in enumerate(obs):
            for j, (tr, r) in enumerate(cand):
                d = math.hypot(r[0] - o.x, r[1] - o.y)
                if d <= self.GATE_NEW:
                    C[i, j] = d
        try:
            from scipy.optimize import linear_sum_assignment
            rows, cols = linear_sum_assignment(C)
            pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if C[i, j] < big]
        except Exception:                             # без scipy — по возрастанию расстояния
            pairs, ui, uj = [], set(), set()
            for d, i, j in sorted((C[i, j], i, j) for i in range(len(obs)) for j in range(len(cand))):
                if d >= big:
                    break
                if i not in ui and j not in uj:
                    pairs.append((i, j)); ui.add(i); uj.add(j)
        got = {i: cand[j][0] for i, j in pairs}
        return [(o, got.get(i)) for i, o in enumerate(obs)]

    def _ref(self, tr: FusedTrack, t: float) -> Optional[tuple]:
        """Где печенье по ДРУГИМ камерам (уже расставленным в этом шаге), иначе по прогнозу."""
        pos = [m for m in tr.members.values() if m.x is not None]
        if pos:
            W = sum(m.w for m in pos)
            dt = [max(-0.5, min(0.5, t - m.t)) for m in pos]
            return (sum(m.w * (m.x + tr.vx * d) for m, d in zip(pos, dt)) / W,
                    sum(m.w * (m.y + tr.vy * d) for m, d in zip(pos, dt)) / W)
        if tr.x is not None:
            dt = max(-0.5, min(0.5, t - tr.t))
            return tr.x + tr.vx * dt, tr.y + tr.vy * dt
        return None

    def _attach(self, tr: FusedTrack, o: CamObs) -> None:
        tr.members[o.cam] = o
        if tr.x is None and o.x is not None:          # новое печенье: позиция сразу, чтобы вторая камера нашла его
            tr.x, tr.y, tr.t = o.x, o.y, o.t

    def _new(self, now: float) -> FusedTrack:
        tr = FusedTrack(gid=self._next, born=now, last_seen=now)
        self._next += 1
        self.total += 1
        self.tracks[tr.gid] = tr
        return tr

    def _flag(self, a: FusedTrack, b: FusedTrack, d: float, now: float) -> None:
        for t in (a, b):
            t.conflict = max(t.conflict, round(d, 1))
            t.conflict_until = now + self.KEEP
        self.agree.append((now, d))

    def _refresh(self, tr: FusedTrack, now: float) -> None:
        if tr.members:
            tr.last_seen = max(tr.last_seen, max(o.t for o in tr.members.values()))
        for cam in [c for c, o in tr.members.items() if c not in self._batch and now - o.t > self.MEMBER_TTL]:
            del tr.members[cam]
        if not tr.members:
            return
        obs = list(tr.members.values())
        tr.conf = max(o.conf for o in obs)
        pos = [o for o in obs if o.x is not None]
        if not pos:                                   # видят только непривязанные камеры: координат нет
            tr.x = tr.y = None
            tr.vx = tr.vy = 0.0
            tr.hist.clear()
            tr.spread = 0.0
            return
        t_ref = max(o.t for o in pos)
        def at(o):                                    # наблюдение, приведённое ко времени t_ref
            dt = max(-0.5, min(0.5, t_ref - o.t))
            return o.x + tr.vx * dt, o.y + tr.vy * dt
        pts = {o.cam: at(o) for o in pos}
        if len(pos) >= 2:
            heavy = max(pos, key=lambda o: o.w)
            hx, hy = pts[heavy.cam]
            far = [o for o in pos if o is not heavy and math.hypot(pts[o.cam][0] - hx, pts[o.cam][1] - hy) > self.SPLIT]
            for o in far:                             # камеры видят разное: отдельное печенье и пометка конфликта
                d = math.hypot(pts[o.cam][0] - hx, pts[o.cam][1] - hy)
                del tr.members[o.cam]
                pts.pop(o.cam)
                nt = self._new(now)
                self.links[(o.cam, o.tid)] = nt.gid
                self._attach(nt, o)
                self._refresh(nt, now)
                self._flag(tr, nt, d, now)
            pos = [o for o in pos if o not in far]
        W = sum(o.w for o in pos)
        x = sum(o.w * pts[o.cam][0] for o in pos) / W
        y = sum(o.w * pts[o.cam][1] for o in pos) / W
        spread = 0.0
        for a, b in itertools.combinations(pos, 2):
            spread = max(spread, math.hypot(pts[a.cam][0] - pts[b.cam][0], pts[a.cam][1] - pts[b.cam][1]))
        tr.spread = round(spread, 1)
        if len(pos) >= 2 and not any(o.edge for o in pos):
            self.agree.append((now, spread))
        tr.x, tr.y, tr.t = x, y, t_ref
        if not tr.hist or t_ref > tr.hist[-1][0]:
            tr.hist.append((t_ref, x, y))
        self._velocity(tr)

    def _velocity(self, tr: FusedTrack) -> None:
        h = [p for p in tr.hist if tr.t - p[0] <= self.VEL_WINDOW]
        if len(h) < 3 or h[-1][0] - h[0][0] < 0.2:
            tr.vx = tr.vy = 0.0
            return
        ts = np.array([p[0] for p in h]); ts -= ts[0]
        A = np.vstack([ts, np.ones(len(ts))]).T
        tr.vx = float(np.linalg.lstsq(A, np.array([p[1] for p in h]), rcond=None)[0][0])
        tr.vy = float(np.linalg.lstsq(A, np.array([p[2] for p in h]), rcond=None)[0][0])

    def _merge(self, now: float) -> None:
        live = sorted((t for t in self.tracks.values() if t.x is not None and self._fresh(t, now)), key=lambda t: t.gid)
        gone: set[int] = set()
        for i, a in enumerate(live):
            if a.gid in gone:
                continue
            for b in live[i + 1:]:
                if b.gid in gone or set(a.members) & set(b.members):
                    continue
                if any(m.x is None for m in list(a.members.values()) + list(b.members.values())):
                    continue
                if math.hypot(a.x - b.x, a.y - b.y) > self.MERGE:
                    continue
                for cam, o in b.members.items():              # младшее печенье вливается в старшее
                    a.members[cam] = o
                    self.links[(cam, o.tid)] = a.gid
                gone.add(b.gid)
                self._refresh(a, now)
        for g in gone:
            self.tracks.pop(g, None)
            self.total -= 1                                   # это был дубль, а не новое печенье

    def _conflicts(self, now: float) -> None:
        live = [t for t in self.tracks.values() if t.x is not None and self._fresh(t, now)]
        for t in live:
            if now > t.conflict_until:
                t.conflict = 0.0
        for a, b in itertools.combinations(live, 2):
            if set(a.members) & set(b.members):
                continue
            d = math.hypot(a.x - b.x, a.y - b.y)
            if d <= self.CONFLICT:
                self._flag(a, b, d, now)
            elif d <= self.FAR_CONFLICT and len(a.members) == 1 and len(b.members) == 1:
                # печенье видит только A, рядом — только B, и каждое в поле зрения другой камеры:
                # скорее это одно печенье, а одна из камер сбита. Честные печенья видят обе и сливаются
                ca, cb = next(iter(a.members)), next(iter(b.members))
                if self._sees(cb, a.x, a.y) and self._sees(ca, b.x, b.y):
                    self._flag(a, b, d, now)

    def _expire(self, now: float) -> None:
        for gid in [g for g, t in self.tracks.items() if now - t.last_seen > self.KEEP]:
            del self.tracks[gid]
        for key in [k for k, t in self.link_seen.items() if now - t > self.KEEP]:
            self.link_seen.pop(key, None)
            self.links.pop(key, None)
        for key in [k for k, g in self.links.items() if g not in self.tracks]:
            self.links.pop(key, None)

    def _fresh(self, tr: FusedTrack, now: float) -> bool:
        return any(o.cam in self._batch or now - o.t <= self.MEMBER_TTL for o in tr.members.values())

    def gid_of(self, cam: str, tid: int) -> Optional[int]:
        return self.links.get((cam, tid))

    def agreement(self, now: float, window: float = 10.0) -> dict:
        """Насколько камеры согласны по общим печеньям за последние window секунд."""
        v = sorted(s for t, s in list(self.agree) if now - t <= window)   # копия: поток зрения дописывает
        if not v:
            return {"n": 0}
        return {"n": len(v), "median": round(v[len(v) // 2], 1),
                "p90": round(v[min(len(v) - 1, int(0.9 * len(v)))], 1), "max": round(v[-1], 1)}


# ═══════════════════════════════════════════════════════════════════════
# ПЕРЕКРЁСТНАЯ ПРИВЯЗКА: вторая камера по печеньям первой
# ═══════════════════════════════════════════════════════════════════════
# Эталонная камера уже знает, где печенья в мм робота; привязываемая видит те же
# печенья в пикселях, но какое из них какое — неизвестно. Перебираем тройки
# «три печенья тут ↔ три там» (аффинная гипотеза), считаем, сколько остальных
# печений тогда совпало, лучшие гипотезы уточняем гомографией. Если два разных
# соответствия объясняют картину почти одинаково (печенья стоят ровной сеткой),
# отказываемся: лучше попросить расставить неровно, чем привязать со сдвигом.

def _mutual_nn(mapped: np.ndarray, ref: np.ndarray, gate: float) -> list[tuple[int, int]]:
    D = np.linalg.norm(mapped[:, None, :] - ref[None, :, :], axis=2)
    D[~np.isfinite(D)] = np.inf
    a_of_b = D.argmin(axis=1)
    b_of_a = D.argmin(axis=0)
    return [(int(a), int(b)) for b, a in enumerate(a_of_b) if D[b, a] <= gate and b_of_a[a] == b]


def _fit_h(tgt: np.ndarray, ref: np.ndarray, pairs: list, handed: int = 0) -> Optional[np.ndarray]:
    if len(pairs) < 4:
        return None
    src = tgt[[b for _, b in pairs]].astype(np.float64)
    dst = ref[[a for a, _ in pairs]].astype(np.float64)
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12:
        return None
    H = H / H[2, 2]
    wv = np.hstack([tgt, np.ones((len(tgt), 1))]) @ H[2]
    if not (np.all(wv > 1e-9) or np.all(wv < -1e-9)):
        return None
    # Правдоподобие: у гомографии площадь масштабируется как det(H)/w³. Наклонная
    # камера над столом даёт перепад «далеко/близко» в разы, но не в десятки:
    # иначе это подгонка пяти точек под чужое соответствие, а не вид на плоскость.
    aw = np.abs(wv)
    if (aw.max() / aw.min()) ** 3 > 8.0:
        return None
    detH = float(np.linalg.det(H))
    scale = math.sqrt(abs(detH)) / float(np.median(aw)) ** 1.5
    if not (0.05 <= scale <= 5.0):
        return None
    if handed and np.sign(detH / wv[0] ** 3) != handed:     # зеркальная подгонка
        return None
    return H


def handedness(pmap: PlaneMap) -> int:
    """Знак ориентации «пиксель → мм» (+1/−1). У всех камер, глядящих на полотно
    сверху, он один и тот же, поэтому зеркальные сопоставления отбрасываются."""
    J = pmap.jacobian(pmap.w / 2 / pmap._sx, pmap.h / 2 / pmap._sy) if pmap.ok else None
    return int(np.sign(np.linalg.det(J))) if J is not None else 0


def match_layouts(ref_mm, tgt_px, guess: Optional[PlaneMap] = None, frame_wh=(1920, 1080),
                  max_points: int = 10, handed: int = 0) -> dict:
    """
    ref_mm — (nA, 2) печенья в мм робота по эталонной камере;
    tgt_px — (nB, 2) печенья в пикселях привязываемой камеры (текущий кадр);
    guess  — её текущая привязка, если есть (тогда сопоставление по ней);
    handed — знак ориентации эталонной привязки (см. handedness), 0 — не проверять.
    → {ok, pairs:[(i_ref, j_tgt)], rms, n, reason}
    """
    ref = np.asarray(ref_mm, float).reshape(-1, 2)[:max_points]
    tgt = np.asarray(tgt_px, float).reshape(-1, 2)[:max_points]
    nA, nB = len(ref), len(tgt)
    if nA < 5 or nB < 5:
        return {"ok": False, "pairs": [], "n": 0,
                "reason": f"нужно хотя бы 5 печений в обеих камерах (сейчас {nA} и {nB})"}
    dnn = np.linalg.norm(ref[:, None] - ref[None, :], axis=2)
    np.fill_diagonal(dnn, np.inf)
    spacing = float(np.median(dnn.min(axis=1)))
    gate1 = float(np.clip(0.3 * spacing, 8.0, 40.0))
    gate2 = float(np.clip(0.2 * spacing, 6.0, 25.0))

    def refine(mapped: np.ndarray, gate: float):
        pairs = _mutual_nn(mapped, ref, gate)
        H = None
        for _ in range(6):
            H = _fit_h(tgt, ref, pairs, handed)
            if H is None:
                return None
            m = PlaneMap._apply(H, tgt)
            new = _mutual_nn(m, ref, gate2)
            if sorted(new) == sorted(pairs):
                break
            pairs = new
        if H is None or len(pairs) < 5:
            return None
        m = PlaneMap._apply(H, tgt)
        err = np.array([float(np.hypot(*(m[b] - ref[a]))) for a, b in pairs])
        if np.any(err > gate2):                              # каждая пара — в пределах допуска, не только в среднем
            return None
        # ошибка «без этой пары»: гомография по 5–6 парам подгоняется и под чужое
        # соответствие, а отложенная пара такую подгонку выдаёт
        loo = []
        for i in range(len(pairs)):
            rest = [q for k, q in enumerate(pairs) if k != i]
            Hi = _fit_h(tgt, ref, rest, handed)
            if Hi is None:
                return None
            a, b = pairs[i]
            loo.append(float(np.hypot(*(PlaneMap._apply(Hi, tgt[b:b + 1])[0] - ref[a]))))
        return sorted(pairs), float(np.sqrt(np.mean(err ** 2))), float(np.sqrt(np.mean(np.square(loo))))

    cands = []
    if guess is not None and guess.ok:
        mapped = guess.to_robot_many(tgt)
        if mapped is not None:
            r = refine(mapped, float(np.clip(0.4 * spacing, 10.0, 45.0)))
            if r:
                cands.append(r)

    if not cands:
        W, Hh = frame_wh
        min_area = 0.002 * W * Hh
        Bh = np.hstack([tgt, np.ones((nB, 1))])
        perms = np.array(list(itertools.permutations(range(nA), 3)))
        Atrip = ref[perms]                                   # (P, 3, 2)
        top: list = []                                       # (счёт, T)
        for bt in itertools.combinations(range(nB), 3):
            M = Bh[list(bt)]
            if abs(np.linalg.det(M)) / 2.0 < min_area:       # тройка почти на одной линии
                continue
            T = np.einsum("ij,pjk->pik", np.linalg.inv(M), Atrip)          # [x y 1] @ T = мм
            L = T[:, :2, :]
            det = L[:, 0, 0] * L[:, 1, 1] - L[:, 0, 1] * L[:, 1, 0]
            fro2 = (L ** 2).sum(axis=(1, 2))
            disc = np.sqrt(np.maximum(fro2 ** 2 - 4 * det ** 2, 0.0))
            s1 = np.sqrt((fro2 + disc) / 2); s2 = np.sqrt(np.maximum((fro2 - disc) / 2, 1e-12))
            scale = np.sqrt(np.abs(det))
            ok = (scale > 0.05) & (scale < 5.0) & (s1 / s2 < 4.0)
            if handed:
                ok &= np.sign(det) == handed
            idx = np.nonzero(ok)[0]
            if not len(idx):
                continue
            mapped = np.einsum("nk,pkj->pnj", Bh, T[idx])                 # (k, nB, 2)
            D = np.linalg.norm(mapped[:, :, None, :] - ref[None, None, :, :], axis=3)
            dmin = D.min(axis=2)
            inl = dmin < gate1
            score = inl.sum(axis=1) - (np.where(inl, dmin, 0.0).sum(axis=1) / gate1) * 0.5
            # у наклонной широкоугольной камеры аффинная гипотеза по трём печеньям
            # накрывает лишь часть остальных, и верная может набрать меньше очков,
            # чем случайные — поэтому уточнять гомографией надо много гипотез, а не 30
            for k in np.argsort(-score)[:10]:
                top.append((float(score[k]), T[idx[k]]))
            if len(top) > 900:
                top.sort(key=lambda s: -s[0]); top = top[:300]
        top.sort(key=lambda s: -s[0])
        seen = set()
        for _, T in top[:300]:
            r = refine(Bh @ T, gate1)
            if r and tuple(r[0]) not in seen:
                seen.add(tuple(r[0]))
                cands.append(r)

    if not cands:
        return {"ok": False, "pairs": [], "n": 0,
                "reason": "не нашёл общих печений — видят ли обе камеры одни и те же печенья?"}
    cands.sort(key=lambda r: (-len(r[0]), r[2]))
    pairs, rms, loo = cands[0]
    res = {"ok": True, "pairs": [list(p) for p in pairs], "rms": round(rms, 1), "loo": round(loo, 1),
           "n": len(pairs), "spacing": round(spacing, 1)}
    by_b = {b: a for a, b in pairs}
    for other, orms, _ in cands[1:]:
        differs = sum(1 for a, b in other if by_b.get(b, a) != a or b not in by_b)
        if differs >= max(2, len(pairs) // 2) and len(other) >= len(pairs) - 1 and orms <= 2.0 * rms + 2.0:
            res.update(ok=False, reason="печенья стоят слишком ровно: два разных сопоставления одинаково "
                                        "похожи — сдвинь пару печений в сторону и повтори")
            return res
    need = 5 if (guess is not None and guess.ok) else 6       # без подсказки 5 пар — слишком мало проверки
    if len(pairs) < need:
        res.update(ok=False, reason=f"совпало только {len(pairs)} печений, нужно {need} — положи ещё печенья там, где их видят обе камеры")
    elif rms > 6.0 or loo > 10.0:
        res.update(ok=False, reason=f"совпадение слабое: невязка {rms:.1f} мм, без пары {loo:.1f} мм — проверь привязку эталонной камеры")
    return res


# ═══════════════════════════════════════════════════════════════════════
# АВТОПРИВЯЗКА: КАМЕРА КАК ПРОЕКТОР ПО МЕТКЕ НА ПЛАТФОРМЕ
# ═══════════════════════════════════════════════════════════════════════
#
# Робот сам объезжает точки на нескольких высотах, камера видит метку на платформе
# (печенье сверху). Пары «мм робота (x, y, высота над полотном) ↔ пиксель» на
# РАЗНЫХ высотах задают полную проекцию камеры P (3×4, DLT) и дисторсию k1 —
# а из неё привязку для любой плоскости, в том числе для верха печенья на полотне.
# Наводить схват руками не нужно, и обе камеры привязываются за один объезд.

def _dlt(X: np.ndarray, u: np.ndarray) -> Optional[np.ndarray]:
    """DLT с нормализацией Хартли: X (n×3, мм) → u (n×2, пиксели без дисторсии). P 3×4 или None."""
    n = len(X)
    if n < 6:
        return None
    mx = X.mean(0)
    sx = math.sqrt(3) / max(float(np.sqrt(((X - mx) ** 2).sum(1)).mean()), 1e-9)
    mu = u.mean(0)
    su = math.sqrt(2) / max(float(np.sqrt(((u - mu) ** 2).sum(1)).mean()), 1e-9)
    T3 = np.diag([sx, sx, sx, 1.0]); T3[:3, 3] = -sx * mx
    T2 = np.diag([su, su, 1.0]); T2[:2, 2] = -su * mu
    Xn = (T3 @ np.c_[X, np.ones(n)].T).T
    un = (T2 @ np.c_[u, np.ones(n)].T).T
    A = np.zeros((2 * n, 12))
    for i in range(n):
        Xi, x, y = Xn[i], un[i, 0], un[i, 1]
        A[2 * i, 4:8] = -Xi; A[2 * i, 8:12] = y * Xi
        A[2 * i + 1, 0:4] = Xi; A[2 * i + 1, 8:12] = -x * Xi
    try:
        _, sv, vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        return None
    if sv[-2] < 1e-9 * sv[0]:                               # вырождено: решение не единственное
        return None
    P = np.linalg.inv(T2) @ vt[-1].reshape(3, 4) @ T3
    nrm = float(np.linalg.norm(P[2, :3]))
    return P / nrm if nrm > 1e-12 else None


def project(P: np.ndarray, k1: float, X: np.ndarray, w: float, h: float) -> np.ndarray:
    """Точки X (n×3, мм) → пиксели кадра с дисторсией. За камерой — nan."""
    X = np.asarray(X, float).reshape(-1, 3)
    q = np.c_[X, np.ones(len(X))] @ P.T
    z = q[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = q[:, :2] / np.where(np.abs(z) < 1e-12, np.nan, z)
    return _distort(u, k1, w, h)


def fit_projection(X, u, w: float, h: float, min_n: int = 8) -> dict:
    """
    Проекция камеры по парам «мм робота (x, y, высота) ↔ пиксель».
    Выбросы (перепутанная детекция, метка закрыта плечом наполовину) снимаются по
    ошибке «без этой точки», пока остаётся min_n. Итог: {ok, P, k1, rms_px, loo_px,
    used, dropped, reason}.
    """
    X = np.asarray(X, float).reshape(-1, 3)
    u = np.asarray(u, float).reshape(-1, 2)
    res = {"ok": False, "P": None, "k1": 0.0, "rms_px": None, "loo_px": None,
           "used": [], "dropped": [], "reason": ""}
    if len(X) < min_n:
        res["reason"] = f"метка найдена только в {len(X)} точках, нужно {min_n}"
        return res
    if float(np.ptp(X[:, 2])) < 30.0:
        res["reason"] = "точки почти на одной высоте — проекцию не восстановить"
        return res

    def solve(idx, k1):
        return _dlt(X[idx], _undistort(u[idx], k1, w, h))

    def resid(idx, k1, P):
        r = np.linalg.norm(project(P, k1, X[idx], w, h) - u[idx], axis=1)
        return r if np.all(np.isfinite(r)) else None

    def rms_for(idx, k1):
        P = solve(idx, k1)
        r = resid(idx, k1, P) if P is not None else None
        return float(np.sqrt(np.mean(r ** 2))) if r is not None else None

    def best_k1(idx):
        if len(idx) < 16:                                   # меньше — дисторсия подгоняет шум
            return 0.0
        e0 = rms_for(idx, 0.0)
        k, ek = PlaneMap._golden(lambda kk: rms_for(idx, kk), -0.35, 0.35)
        # дисторсию берём, только если она заметно помогает (иначе подгоняем шум)
        return float(k) if ek is not None and (e0 is None or ek < 0.8 * e0) else 0.0

    def loo(idx, k1):
        out = np.full(len(idx), np.inf)
        for j in range(len(idx)):
            rest = np.delete(idx, j)
            P = solve(rest, k1)
            if P is None:
                continue
            r = resid(np.array([idx[j]]), k1, P)
            if r is not None:
                out[j] = float(r[0])
        return out

    idx = np.arange(len(X))
    dropped = []
    while True:
        k1 = best_k1(idx)
        e = loo(idx, k1)
        fin = e[np.isfinite(e)]
        if len(fin) < min_n:
            res["reason"] = "проекция не решается — точки легли вырожденно"
            return res
        med = float(np.median(fin))
        j = int(np.argmax(np.where(np.isfinite(e), e, 1e9)))
        if len(idx) > min_n and (not np.isfinite(e[j]) or e[j] > max(8.0, 3.0 * med)):
            dropped.append(int(idx[j]))
            idx = np.delete(idx, j)
            continue
        break
    P = solve(idx, k1)
    r = resid(idx, k1, P) if P is not None else None
    if r is None:
        res["reason"] = "проекция не решается"
        return res
    res.update(ok=True, P=P, k1=round(k1, 5), rms_px=round(float(np.sqrt(np.mean(r ** 2))), 2),
               loo_px=round(float(np.sqrt(np.mean(e[np.isfinite(e)] ** 2))), 2),
               used=[int(i) for i in idx], dropped=dropped)
    return res


def plane_pairs(P: np.ndarray, k1: float, w: int, h: int, height: float, reach_mm: float,
                n: int = 13, margin: float = 30.0, cap: int = 60) -> list[tuple[float, float, float, float]]:
    """
    Точки плоскости «высота height над полотном» внутри круга досягаемости робота → пары
    (px, py, x, y), попавшие в кадр. Сетка — в мм робота: дальше reach_mm проекция уже
    экстраполяция за объезженную зону. Не больше cap точек (подгонка PlaneMap — O(n²)).
    """
    xs = np.linspace(-reach_mm, reach_mm, n)
    grid = np.array([(x, y, float(height)) for x in xs for y in xs if math.hypot(x, y) <= reach_mm], float)
    if not len(grid):
        return []
    depth = (np.c_[grid, np.ones(len(grid))] @ P.T)[:, 2]
    px = project(P, k1, grid, w, h)
    ok = np.all(np.isfinite(px), axis=1) & (px[:, 0] >= margin) & (px[:, 0] <= w - margin) \
        & (px[:, 1] >= margin) & (px[:, 1] <= h - margin)
    if ok.any():
        ok &= depth * np.sign(np.median(depth[ok])) > 0           # по ту же сторону камеры, что и метки
    idx = np.flatnonzero(ok)
    if len(idx) > cap:
        idx = idx[np.linspace(0, len(idx) - 1, cap).round().astype(int)]
    return [(float(px[i, 0]), float(px[i, 1]), float(grid[i, 0]), float(grid[i, 1])) for i in idx]


def track_marker(dets: list, xyz: list, w: int, h: int, still_px: float = 12.0) -> tuple[dict, list]:
    """
    Метка на платформе среди детекций объезда. dets[i] — детекции камеры на точке i
    [(px, py, conf)], xyz[i] — где была метка (мм робота и высота). Неподвижные печенья
    на полотне стоят в одном пикселе почти на всех точках — их отбрасываем. Остаток может
    содержать ложные детекции, поэтому соответствие ищется RANSAC: проекция по случайным
    шести точкам, голосуют точки, где кандидат лёг рядом с предсказанием. Итог: (fit, индексы).
    """
    m = len(dets)

    def moving(i, p):
        same = sum(1 for j in range(m) if j != i and any(math.hypot(p[0] - q[0], p[1] - q[1]) < still_px for q in dets[j]))
        return same < max(3, 0.12 * (m - 1))
    cand = {i: [p for p in dets[i] if moving(i, p)] for i in range(m)}
    st = [i for i in range(m) if cand[i]]
    Xs = np.array([xyz[i] for i in st], float).reshape(-1, 3)

    def collect(P, k1, gate):
        pr = project(P, k1, Xs, w, h)
        got = []
        for k, i in enumerate(st):
            if not np.all(np.isfinite(pr[k])):
                continue
            d = [math.hypot(p[0] - pr[k][0], p[1] - pr[k][1]) for p in cand[i]]
            j = int(np.argmin(d))
            if d[j] < gate:
                got.append((i, cand[i][j], d[j]))
        return got

    best: list = []
    if len(st) >= 6:
        rng = np.random.default_rng(12345)
        for _ in range(500):
            pick = rng.choice(len(st), 6, replace=False)
            X = Xs[pick]
            if float(np.ptp(X[:, 2])) < 30.0:
                continue
            U = np.array([cand[st[k]][int(rng.integers(len(cand[st[k]])))][:2] for k in pick], float)
            P = _dlt(X, U)
            if P is None:
                continue
            got = collect(P, 0.0, 15.0)                   # дисторсию тут не считаем — допуск шире
            if len(got) > len(best) or (len(got) == len(best) and got and
                                        sum(g[2] for g in got) < sum(g[2] for g in best)):
                best = got
    if len(best) < 6:
        fit = fit_projection([], [], w, h)
        fit["reason"] = f"метку не удалось выделить: она ездит только в {len(st)} точках из {m}"
        fit["seen"] = len(st)
        return fit, []
    idx = [g[0] for g in best]
    fit = fit_projection([xyz[i] for i in idx], [g[1][:2] for g in best], w, h)
    if fit["ok"]:                                          # второй проход — уже с дисторсией и узким допуском
        again = collect(fit["P"], fit["k1"], 8.0)
        if len(again) >= len(fit["used"]):
            idx = [g[0] for g in again]
            fit = fit_projection([xyz[i] for i in idx], [g[1][:2] for g in again], w, h)
    fit["seen"] = len(st)
    return fit, idx


_ARUCO = None


def find_aruco(frame: np.ndarray, every: bool = False) -> dict:
    """
    Метки ArUco (DICT_4X4_50) в кадре: {id: {"cx", "cy", "side", "corners"}}. Центр — пересечение
    диагоналей: на наклонном виде это настоящий центр квадрата, а не среднее углов.
    every=True — {id: [все метки с этим номером]}: одинаковых может быть несколько (лист с
    метками на полу), и какая из них на платформе, решает уже объезд.
    """
    global _ARUCO
    if _ARUCO is None:
        prm = cv2.aruco.DetectorParameters()
        prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        # чувствительнее обычного: метки на платформе мелкие (25–30 px), наклонные и часто
        # не в фокусе; ложные номера отсеивают неподвижность и RANSAC в объезде
        prm.adaptiveThreshWinSizeMin, prm.adaptiveThreshWinSizeMax, prm.adaptiveThreshWinSizeStep = 3, 53, 4
        prm.minMarkerPerimeterRate = 0.01
        prm.minMarkerDistanceRate = 0.01
        prm.polygonalApproxAccuracyRate = 0.05
        prm.errorCorrectionRate = 0.8
        _ARUCO = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), prm)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    corners, ids, _ = _ARUCO.detectMarkers(gray)
    out: dict = {}
    if ids is None:
        return out
    for c, i in zip(corners, ids.ravel()):
        q = c.reshape(4, 2).astype(float)
        p1, p2, p3, p4 = q                                  # диагонали p1–p3 и p2–p4
        d1, d2 = p3 - p1, p4 - p2
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-9:
            continue
        t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
        cx, cy = p1 + t * d1
        side = float(np.mean([np.linalg.norm(q[k] - q[(k + 1) % 4]) for k in range(4)]))
        m = {"cx": round(float(cx), 2), "cy": round(float(cy), 2), "side": round(side, 2), "corners": q.round(2).tolist()}
        if every:
            out.setdefault(int(i), []).append(m)
        elif int(i) not in out or side > out[int(i)]["side"]:
            out[int(i)] = m
    return out


def rig_offsets(obs: dict, xyz: list, w: int, h: int, iters: int = 10) -> Optional[dict]:
    """
    Несколько меток на одной платформе: где каждая стоит относительно главной (в мм команды,
    по X/Y; все плашмя на одном уровне). obs = {id: {точка: (px, py)}}. Платформа ездит без
    поворота, поэтому метка k — это главная + постоянный сдвиг d_k; сдвиги и проекция камеры
    подбираются по очереди: проекция по всем меткам со сдвигами → сдвиги по проекции.
    Итог: {"primary", "d": {id: (dx, dy)}, "rms_px"} или None.
    """
    ids = [k for k in obs if len(obs[k]) >= 6]
    if len(ids) < 2:
        return None
    primary = max(ids, key=lambda k: len(obs[k]))
    X = {k: np.array([xyz[i] for i in obs[k]], float) for k in ids}
    U = {k: np.array([obs[k][i] for i in obs[k]], float) for k in ids}
    d = {k: np.zeros(2) for k in ids}
    Pp = _dlt(X[primary], U[primary])
    if Pp is None:
        return None
    Mp = Pp[:, :3]
    for k in ids:                                  # начальный сдвиг — из отдельной проекции каждой метки
        if k == primary:
            continue
        Pk = _dlt(X[k], U[k])
        if Pk is None:
            continue
        lam = float((Pk[:, :3] * Mp).sum() / (Mp * Mp).sum())
        try:
            dd = np.linalg.solve(Mp, Pk[:, 3] / lam - Pp[:, 3])
            d[k] = dd[:2]
        except np.linalg.LinAlgError:
            pass

    def world(k):
        return X[k] + np.c_[np.full(len(X[k]), d[k][0]), np.full(len(X[k]), d[k][1]), np.zeros(len(X[k]))]

    P = Pp
    for _ in range(iters):
        Pn = _dlt(np.vstack([world(k) for k in ids]), np.vstack([U[k] for k in ids]))
        if Pn is None:
            break
        P = Pn
        for k in ids:                               # сдвиг каждой метки при этой проекции (Гаусс–Ньютон)
            if k == primary:
                continue
            for _ in range(5):
                base = project(P, 0.0, world(k), w, h)
                r = (base - U[k]).ravel()
                J = np.zeros((len(r), 2))
                for c in range(2):
                    dk = d[k].copy()
                    d[k][c] += 1.0
                    J[:, c] = (project(P, 0.0, world(k), w, h) - base).ravel()
                    d[k] = dk
                if not np.all(np.isfinite(J)) or not np.all(np.isfinite(r)):
                    break
                step, *_ = np.linalg.lstsq(J, -r, rcond=None)
                d[k] = d[k] + step
                if float(np.hypot(*step)) < 0.01:
                    break
    res = np.concatenate([np.linalg.norm(project(P, 0.0, world(k), w, h) - U[k], axis=1) for k in ids])
    return {"primary": primary, "d": {k: (round(float(d[k][0]), 2), round(float(d[k][1]), 2)) for k in ids},
            "rms_px": round(float(np.sqrt(np.nanmean(res ** 2))), 2)}


class MarkerTracker:
    """
    Метка на платформе по шаблону. YOLO печенье на платформе не берёт (провода, плечи,
    чужой фон), поэтому метку ищем корреляцией: шаблон — само печенье и немного платформы
    вокруг, в нескольких масштабах (метка ближе к камере — крупнее). Точка метки — центр
    печенья, найденный по цвету в первом кадре.
    """
    SCALES = tuple(round(0.72 + 0.04 * i, 2) for i in range(13))     # 0.72 … 1.20

    def __init__(self, frame: np.ndarray, seed: tuple[float, float]):
        H, W = frame.shape[:2]
        sx, sy = int(round(seed[0])), int(round(seed[1]))
        r = 110
        x0, y0 = max(0, sx - r), max(0, sy - r)
        crop = frame[y0:min(H, sy + r), x0:min(W, sx + r)]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (5, 60, 70), (28, 255, 255))            # рыжее печенье на белом
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in cnts:
            a = cv2.contourArea(c)
            if a < 400:
                continue
            m = cv2.moments(c)
            cx, cy = m["m10"] / m["m00"] + x0, m["m01"] / m["m00"] + y0
            d = math.hypot(cx - seed[0], cy - seed[1])
            if best is None or d - 0.01 * a < best[0]:
                bx, by, bw, bh = cv2.boundingRect(c)
                best = (d - 0.01 * a, cx, cy, max(bw, bh))
        if best is not None and best[3] >= 30:
            _, cx, cy, size = best
        else:                                             # по цвету не вышло — берём точку клика
            cx, cy, size = float(seed[0]), float(seed[1]), 80
        self.cx, self.cy, self.size = float(cx), float(cy), int(size)
        self.found_by_color = best is not None and best[3] >= 30
        self.bank: list[tuple[np.ndarray, tuple[float, float]]] = []     # (шаблон, точка метки в нём)
        self._add(frame, self.cx, self.cy)

    def _add(self, frame: np.ndarray, cx: float, cy: float) -> None:
        """Шаблон — само печенье с тонкой каймой: тяги вокруг меняются от точки к точке, печенье — нет."""
        H, W = frame.shape[:2]
        half = int(round(self.size * 0.58))
        tx0, ty0 = max(0, int(cx) - half), max(0, int(cy) - half)
        tpl = frame[ty0:min(H, int(cy) + half), tx0:min(W, int(cx) + half)].copy()
        if tpl.shape[0] >= 20 and tpl.shape[1] >= 20:
            self.bank.append((tpl, (cx - tx0, cy - ty0)))
            self.bank = self.bank[:1] + self.bank[1:][-5:]      # первый (эталон) и пять свежих

    def learn(self, frame: np.ndarray, found: tuple[float, float, float], min_score: float = 0.8) -> bool:
        """Уверенную находку — в набор шаблонов: вид метки с новой точки обзора."""
        if found[2] < min_score or found[2] > 0.97:              # почти точная копия ничего не добавит
            return False
        self._add(frame, found[0], found[1])
        return True

    @property
    def tpl(self) -> np.ndarray:
        return self.bank[0][0]

    @staticmethod
    def _peaks(res: np.ndarray, k: int, rad: int, floor: float) -> list:
        res = res.copy()
        out = []
        for _ in range(k):
            _, v, _, (x, y) = cv2.minMaxLoc(res)
            if v < floor:
                break
            out.append((x, y, float(v)))
            res[max(0, y - rad):y + rad + 1, max(0, x - rad):x + rad + 1] = -1.0
        return out

    def find(self, frame: np.ndarray, k: int = 4, floor: float = 0.45) -> list[tuple[float, float, float]]:
        """До k мест, похожих на метку: [(px, py, похожесть)], лучшие первыми (по всем шаблонам набора)."""
        small = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        H, W = frame.shape[:2]
        found: list = []
        for tpl, off in self.bank:
            found += self._find_one(frame, small, tpl, off, k, floor)
        found.sort(key=lambda p: -p[2])
        out: list = []
        for p in found:                                    # одно место — один ответ, лучший из шаблонов
            if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 0.4 * self.size for q in out):
                out.append(p)
        return out[:k]

    def _find_one(self, frame, small, tpl, off, k, floor) -> list:
        coarse = []
        for s in self.SCALES:
            t = cv2.resize(tpl, None, fx=0.5 * s, fy=0.5 * s, interpolation=cv2.INTER_AREA)
            if t.shape[0] < 10 or t.shape[1] < 10 or t.shape[0] >= small.shape[0] or t.shape[1] >= small.shape[1]:
                continue
            res = cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED)
            for x, y, v in self._peaks(res, k, max(4, t.shape[0] // 2), floor - 0.1):
                coarse.append((v, (x + off[0] * 0.5 * s) * 2.0, (y + off[1] * 0.5 * s) * 2.0, s))
        coarse.sort(reverse=True)
        picked: list = []
        for v, x, y, s in coarse:                          # разные места, а не один пик в разных масштабах
            if all(math.hypot(x - p[1], y - p[2]) > 0.4 * self.size * s for p in picked):
                picked.append((v, x, y, s))
            if len(picked) >= k:
                break
        out = []
        H, W = frame.shape[:2]
        for v, x, y, s in picked:                          # уточнение в полном разрешении с долями пикселя
            best = None
            for ss in (s - 0.02, s, s + 0.02):
                t = cv2.resize(tpl, None, fx=ss, fy=ss, interpolation=cv2.INTER_AREA if ss < 1 else cv2.INTER_LINEAR)
                ox, oy = off[0] * ss, off[1] * ss
                wx0, wy0 = int(x - ox) - 10, int(y - oy) - 10
                wx1, wy1 = wx0 + t.shape[1] + 20, wy0 + t.shape[0] + 20
                if wx0 < 0 or wy0 < 0 or wx1 > W or wy1 > H:
                    continue
                res = cv2.matchTemplate(frame[wy0:wy1, wx0:wx1], t, cv2.TM_CCOEFF_NORMED)
                _, mv, _, (mx, my) = cv2.minMaxLoc(res)
                if best is None or mv > best[0]:
                    dx = dy = 0.0
                    if 0 < mx < res.shape[1] - 1:
                        a, b, c = res[my, mx - 1], res[my, mx], res[my, mx + 1]
                        den = a - 2 * b + c
                        dx = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
                    if 0 < my < res.shape[0] - 1:
                        a, b, c = res[my - 1, mx], res[my, mx], res[my + 1, mx]
                        den = a - 2 * b + c
                        dy = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
                    best = (float(mv), wx0 + mx + dx + ox, wy0 + my + dy + oy)
            if best is None:
                best = (v, x, y)
            if best[0] >= floor:
                out.append((round(best[1], 2), round(best[2], 2), round(best[0], 3)))
        return out


def mm_per_px(P: np.ndarray, k1: float, w: int, h: int, height: float, x: float, y: float) -> Optional[float]:
    """Сколько мм плоскости height приходится на пиксель около точки (x, y): перевод ошибки в мм."""
    p = project(P, k1, np.array([(x, y, height), (x + 10, y, height), (x, y + 10, height)]), w, h)
    if not np.all(np.isfinite(p)):
        return None
    d = (np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[2] - p[0])) / 2
    return 10.0 / d if d > 1e-6 else None


# ═══════════════════════════════════════════════════════════════════════
# ОТРИСОВКА ПРИВЯЗКИ НА КАДРЕ
# ═══════════════════════════════════════════════════════════════════════

CAM_COLORS = {"A": (255, 170, 80), "B": (60, 160, 255), "C": (140, 230, 120)}     # BGR: A синяя, B оранжевая


def draw_overlay(img: np.ndarray, s: float, pmap: PlaneMap, *, grid: bool = True, points: bool = True,
                 others: Optional[list] = None, step: int = 100, extent: int = 400) -> None:
    """
    Сетка мм робота, точки привязки и чужие оценки прямо на кадре камеры.
    img — уже уменьшенный кадр, s — его масштаб к кадру камеры.
    Если привязки двух камер соотносятся, сетка ложится на полотно одинаково
    в обоих кадрах, а метки чужой камеры садятся на те же печенья.
    """
    if not pmap.ok:
        return
    H, W = img.shape[:2]
    if grid:
        layer = img.copy()
        ts = np.arange(-extent, extent + 1, 10, dtype=float)
        for v in range(-extent, extent + 1, step):
            # линия y = v идёт вдоль X (ось X — красная), линия x = v — вдоль Y (ось Y — зелёная)
            for line, axis_col in ((np.column_stack([ts, np.full_like(ts, v)]), (70, 70, 230)),
                                   (np.column_stack([np.full_like(ts, v), ts]), (70, 190, 70))):
                px = pmap.to_pixel_many(line)
                if px is None:
                    continue
                px = px * s
                axis = v == 0
                colr = axis_col if axis else (200, 200, 200)
                seg = []
                for p in px:
                    if np.all(np.isfinite(p)) and -W < p[0] < 2 * W and -H < p[1] < 2 * H:
                        seg.append((int(p[0]), int(p[1])))
                    elif len(seg) > 1:
                        cv2.polylines(layer, [np.array(seg, np.int32)], False, colr, 2 if axis else 1, cv2.LINE_AA); seg = []
                    else:
                        seg = []
                if len(seg) > 1:
                    cv2.polylines(layer, [np.array(seg, np.int32)], False, colr, 2 if axis else 1, cv2.LINE_AA)
        cv2.addWeighted(layer, 0.45, img, 0.55, 0, img)
        lab = pmap.to_pixel_many(np.array([[0, 0], [150, 0], [0, 150]], float))
        if lab is not None:
            for (x, y), txt, c in zip(lab * s, ("0", "X+", "Y+"), ((230, 230, 230), (90, 90, 255), (90, 220, 90))):
                if np.isfinite(x) and np.isfinite(y) and 0 <= x < W and 0 <= y < H:
                    cv2.putText(img, txt, (int(x) + 4, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(img, txt, (int(x) + 4, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    if points and pmap.points:
        sx, sy = s / pmap._sx, s / pmap._sy
        if len(pmap.hull) >= 3:
            hull = np.array([[p[0] * sx, p[1] * sy] for p in pmap.hull], np.int32)
            cv2.polylines(img, [hull], True, (160, 160, 160), 1, cv2.LINE_AA)
        for i, p in enumerate(pmap.points):
            c = (int(p.px * sx), int(p.py * sy))
            e = pmap.errors[i] if i < len(pmap.errors) else None
            col = (140, 140, 140) if i in pmap.excluded else (90, 210, 90) if e is None or e < 3 else (40, 200, 240) if e < 8 else (60, 60, 235)
            cv2.circle(img, c, 5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.circle(img, c, 5, col, 2 if p.src == "touch" else 1, cv2.LINE_AA)
            cv2.putText(img, str(i + 1), (c[0] + 6, c[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    for x, y, cam in others or []:
        p = pmap.to_pixel_many(np.array([[x, y]], float))
        if p is None or not np.all(np.isfinite(p[0])):
            continue
        cx, cy = int(p[0, 0] * s), int(p[0, 1] * s)
        col = CAM_COLORS.get(cam, (255, 255, 255))
        pts = np.array([[cx, cy - 7], [cx + 7, cy], [cx, cy + 7], [cx - 7, cy]], np.int32)
        cv2.polylines(img, [pts], True, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, col, 2, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════
# ДЕМО: одно полотно, две «камеры» под разными углами
# ═══════════════════════════════════════════════════════════════════════

class DemoWorld:
    """
    Синтетическое полотно без камер: одни и те же печенья через две наклонные
    камеры с противоположных сторон, у каждой своя заслонка (плечо, корпус).
    Камера A в демо сразу привязана, B — нет: на ней можно проверить
    перекрёстную привязку по печеньям.
    """
    COOKIE = (60.0, 45.0)                  # мм
    TD = 900                               # верхний вид: 900×900 мм, 1 px = 1 мм

    def __init__(self) -> None:
        self.t0 = time.time()
        self.cookies = [(-190.0, -120.0, 0.25), (-40.0, 150.0, -0.4), (150.0, -60.0, 0.9),
                        (-120.0, 40.0, 1.3), (230.0, 170.0, 0.1), (60.0, 60.0, -1.1), (-250.0, 220.0, 0.6)]
        self.speed = 18.0                  # мм/с вдоль +X, по кругу
        self._td_cache: Optional[tuple] = None

    @staticmethod
    def view(role: str, w: int, h: int) -> np.ndarray:
        """Гомография «мм робота → пиксель» наклонной камеры: A с одной стороны, B с другой."""
        side = -1.0 if role == "A" else 1.0
        C = np.array([60.0 * side, 820.0 * side, 1050.0])        # камера над полотном, сбоку
        look = np.array([0.0, 60.0 * side, 0.0])
        f = 0.85 * w
        z = look - C; z /= np.linalg.norm(z)                    # ось взгляда
        down = np.array([0.0, 0.0, -1.0])
        y = down - (down @ z) * z; y /= np.linalg.norm(y)          # низ кадра — к полу
        x = np.cross(y, z)
        R = np.vstack([x, y, z])
        t = -R @ C
        K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]])
        H = K @ np.column_stack([R[:, 0], R[:, 1], t])
        return H / H[2, 2]

    MOVE_S, STILL_S = 6.0, 10.0            # лента едет 6 с, потом 10 с стоит (привязка по печеньям — на стоящих)

    def positions(self, t: float) -> list[tuple[float, float, float]]:
        el = max(0.0, t - self.t0)
        cyc = self.MOVE_S + self.STILL_S
        moved = (el // cyc) * self.MOVE_S + min(el % cyc, self.MOVE_S)
        out = []
        for x, y, a in self.cookies:
            xx = (x + self.speed * moved + 330.0) % 660.0 - 330.0
            out.append((xx, y, a))
        return out

    def _corners(self, x, y, a) -> np.ndarray:
        L, Wd = self.COOKIE
        c, s = math.cos(a), math.sin(a)
        loc = np.array([[-L / 2, -Wd / 2], [L / 2, -Wd / 2], [L / 2, Wd / 2], [-L / 2, Wd / 2]])
        return loc @ np.array([[c, s], [-s, c]]) + np.array([x, y])

    def frame(self, role: str, w: int, h: int, t: Optional[float] = None):
        t = time.time() if t is None else t
        Hv = self.view(role, w, h)
        td = np.full((self.TD, self.TD, 3), (170, 196, 214), np.uint8)       # полотно
        S = np.array([[1, 0, -self.TD / 2], [0, -1, self.TD / 2], [0, 0, 1]], float)   # пиксель верхнего вида → мм
        Sinv = np.linalg.inv(S)
        cookies = self.positions(t)
        for x, y, a in cookies:
            cr = self._corners(x, y, a)
            p = np.hstack([cr, np.ones((4, 1))]) @ Sinv.T
            poly = p[:, :2].astype(np.int32)
            cv2.fillConvexPoly(td, poly, (70, 140, 200), cv2.LINE_AA)
            cv2.polylines(td, [poly], True, (40, 95, 150), 3, cv2.LINE_AA)
            cv2.circle(td, tuple(poly.mean(axis=0).astype(int)), 8, (50, 110, 170), 2, cv2.LINE_AA)
        img = cv2.warpPerspective(td, Hv @ S, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(40, 55, 75))
        # заслонки: у A — «плечо» сверху слева, у B — «корпус мотора» справа
        occ = np.zeros((h, w), np.uint8)
        if role == "A":
            cv2.line(occ, (int(0.22 * w), 0), (int(0.42 * w), int(0.42 * h)), 255, int(0.07 * w))
        else:
            cv2.circle(occ, (int(0.72 * w), int(0.12 * h)), int(0.2 * w), 255, -1)
        img[occ > 0] = (95, 100, 108)
        dets = []
        for k, (x, y, a) in enumerate(cookies):
            cr = self._corners(x, y, a)
            p = PlaneMap._apply(Hv, cr)
            x1, y1 = p.min(axis=0); x2, y2 = p.max(axis=0)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if not (0 <= cx < w and 0 <= cy < h) or occ[int(cy), int(cx)]:
                continue
            x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(w - 1.0, x2), min(h - 1.0, y2)
            dets.append((k + 1, x1, y1, x2, y2, 0.9 - 0.03 * (k % 3)))
        return img, dets

    def demo_map(self, role: str, w: int, h: int) -> PlaneMap:
        """Точная привязка демо-камеры по сетке 3×3 (как если бы её откалибровали)."""
        Hv = self.view(role, w, h)
        grid = np.array([[x, y] for x in (-250.0, 0.0, 250.0) for y in (-200.0, 0.0, 200.0)])
        px = PlaneMap._apply(Hv, grid)
        return PlaneMap(w, h, [CalPoint(float(p[0]), float(p[1]), float(g[0]), float(g[1]), "demo")
                               for p, g in zip(px, grid)])
