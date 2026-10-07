"""
cup_guide.py — «куда попадёт присоска» на кадре камеры на платформе (камера B).

Камера прикручена к платформе, а платформа дельты не поворачивается — поза
камеры относительно платформы постоянна. Её и модель объектива снимает
tools/cup_guide_fit.py в cup_guide.json. Здесь только рисуем: ось присоски от
кончика вниз до поверхности под платформой (высота — по дальномеру), риски
через каждые 25 мм запаса и «мишень» — круг присоски на поверхности. Если
мишень за кадром — стрелка у края в её сторону.

Ближе снятого при калибровке (дальномер < fit.tof_range[0]) модель экстраполирует
и у самой присоски промахивается на ~230 px: там мишень не по модели, а между её
проекцией на нижней границе диапазона и пятном присоски на кадре (fit.cup_check) —
пунктиром, «~NN mm».

Система платформы: начало — окно дальномера на оси эффектора, оси — как X, Y
робота, Z вверх. Кончик присоски — Z = cup.tip, поверхность — Z = −tof.

pixel_to_plane — обратное: пиксель кадра → точка поверхности (наведение кликом, cmd_aim в app.py).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

COLOR = (255, 255, 0)            # BGR: голубой — ни сетка, ни боксы им не рисуются
SHADOW = (0, 0, 0)
STEP_MM = 5.0                    # шаг ломаной оси
TICK_MM = 25.0                   # риски — через столько мм запаса до поверхности
NO_TOF_DEPTH = 220.0             # без дальномера ось тянем до Z = −220
RING_N = 24                      # точек на круг присоски


def _vec(x, n) -> Optional[np.ndarray]:
    """Список из n конечных чисел → массив; нет его или он битый — None (необязательные поля fit)."""
    try:
        a = np.asarray(x, float).ravel()
    except (TypeError, ValueError):
        return None
    return a if len(a) == n and np.all(np.isfinite(a)) else None


@dataclass
class CupGuide:
    role: str
    w: int
    h: int
    K: np.ndarray
    dist: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    R: np.ndarray
    dx: float
    dy: float
    tip: float
    r: float
    rms: Optional[float]
    r_lim: float                 # |(x, y)/z| дальше — модель объектива «заворачивается», не рисуем
    tof_lo: Optional[float] = None          # ближе этого дальномера модель не подгонялась
    tof_hi: Optional[float] = None          # дальше — тоже
    blob_c: Optional[np.ndarray] = None     # центр пятна присоски на кадре g.w×g.h, px
    blob_semi: Optional[np.ndarray] = None  # его полуоси (большая — вдоль X кадра, малая), px

    @classmethod
    def from_dict(cls, d: dict) -> "CupGuide":
        K = np.asarray(d["K"], float).reshape(3, 3)
        dist = np.asarray(d.get("dist") or [0, 0, 0, 0, 0], float).ravel()
        rvec = np.asarray(d["rvec"], float).reshape(3, 1)
        tvec = np.asarray(d["tvec"], float).reshape(3, 1)
        w, h = int(d["w"]), int(d["h"])
        if w <= 0 or h <= 0 or K[0, 0] <= 0 or K[1, 1] <= 0 or not (np.all(np.isfinite(K)) and np.all(np.isfinite(dist))
                                                                    and np.all(np.isfinite(rvec)) and np.all(np.isfinite(tvec))):
            raise ValueError("битая модель камеры")
        cup = d.get("cup") or {}
        R, _ = cv2.Rodrigues(rvec)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        r_img = math.hypot(max(cx, w - cx) / fx, max(cy, h - cy) / fy)          # угол кадра без дисторсии
        # радиальная дисторсия r·(1 + k1 r² + k2 r⁴ + k3 r⁶) должна расти — где перестаёт, там предел
        k = np.zeros(5)
        k[:min(5, len(dist))] = dist[:5]
        rs = np.linspace(0.0, 3.0 * r_img, 600)
        rd = rs * (1 + k[0] * rs ** 2 + k[1] * rs ** 4 + k[4] * rs ** 6)
        bad = np.nonzero(np.diff(rd) <= 0)[0]
        r_lim = 0.95 * rs[bad[0]] if len(bad) else 3.0 * r_img
        fit = d.get("fit") or {}
        cc = fit.get("cup_check") or {}
        tr = _vec(fit.get("tof_range"), 2)
        return cls(role=str(d.get("role", "B")).upper(), w=w, h=h, K=K, dist=dist, rvec=rvec, tvec=tvec, R=R,
                   dx=float(cup.get("dx", 0.0)), dy=float(cup.get("dy", 0.0)),
                   tip=float(cup.get("tip", -70.0)), r=float(cup.get("r", 20.0)),
                   rms=None if d.get("rms_px") is None else float(d["rms_px"]), r_lim=float(r_lim),
                   tof_lo=float(tr[0]) if tr is not None and tr[0] > 0 else None,
                   tof_hi=float(tr[1]) if tr is not None and tr[1] > 0 else None,
                   blob_c=_vec(cc.get("blob_center"), 2), blob_semi=_vec(cc.get("blob_semi"), 2))

    def project(self, P) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Точки платформы (N×3, мм) → пиксели кадра модели (N×2), годность, координаты в камере (N×3)."""
        P = np.asarray(P, float).reshape(-1, 3)
        C = P @ self.R.T + self.tvec.ravel()
        z = C[:, 2]
        ok = z > 1.0
        zs = np.where(ok, z, 1.0)
        ok &= np.hypot(C[:, 0] / zs, C[:, 1] / zs) < self.r_lim
        px = np.full((len(P), 2), np.nan)
        if ok.any():
            q, _ = cv2.projectPoints(P[ok], self.rvec, self.tvec, self.K, self.dist)
            px[ok] = q.reshape(-1, 2)
        return px, ok, C


def pixel_to_plane(g: CupGuide, px: float, py: float, z: float) -> Optional[np.ndarray]:
    """
    Обратная к g.project: пиксель кадра модели (g.w×g.h) → (X, Y) мм системы платформы на плоскости
    Z = z (поверхность под платформой — z = −tof). Снимаем дисторсию, луч из камеры переводим в
    систему платформы (Rᵀ(p − t)) и пересекаем с плоскостью. None — луч её не пересекает (выше
    горизонта), пиксель за пределом модели объектива или обратная проекция не сошлась (> 1 px).
    """
    q = cv2.undistortPointsIter(np.array([[[float(px), float(py)]]], np.float64), g.K, g.dist, None, None,
                                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)).reshape(2)
    if not np.all(np.isfinite(q)) or math.hypot(*q) >= g.r_lim:
        return None
    c = -(g.R.T @ g.tvec).ravel()                    # центр камеры в системе платформы
    d = g.R.T @ np.array([q[0], q[1], 1.0])          # луч пикселя там же
    if abs(d[2]) < 1e-9:
        return None
    s = (float(z) - c[2]) / d[2]
    if s <= 0:
        return None
    p = c + s * d
    back, ok, _ = g.project([[p[0], p[1], float(z)]])
    if not ok[0] or math.hypot(back[0, 0] - px, back[0, 1] - py) > 1.0:
        return None                                  # у края кадра итерации дисторсии могли не сойтись
    return p[:2]


class CupGuideFile:
    """cup_guide.json, перечитывается при смене mtime; файла нет или он битый — None."""

    def __init__(self, path) -> None:
        self.path = Path(path)
        self.guide: Optional[CupGuide] = None
        self.error = ""
        self._mtime: Optional[int] = None
        self._checked = 0.0

    def get(self) -> Optional[CupGuide]:
        now = time.monotonic()
        if now - self._checked < 1.0:                # stat — не чаще раза в секунду, кадров больше
            return self.guide
        self._checked = now
        try:
            m = self.path.stat().st_mtime_ns
        except OSError:
            self._mtime, self.guide, self.error = None, None, ""
            return None
        if m != self._mtime:
            self._mtime = m
            try:
                self.guide, self.error = CupGuide.from_dict(json.loads(self.path.read_text(encoding="utf-8"))), ""
            except Exception as exc:                 # мог попасть на недописанный файл — перечитаем через секунду
                self.guide, self.error, self._mtime = None, f"{self.path.name}: {exc}", None
        return self.guide


def _line(img, pts, t, closed=False) -> None:
    if len(pts) < 2:
        return
    a = np.round(np.asarray(pts)).astype(np.int32)
    cv2.polylines(img, [a], closed, SHADOW, t + 2, cv2.LINE_AA)
    cv2.polylines(img, [a], closed, COLOR, t, cv2.LINE_AA)


def _text(img, txt, org, fs, t) -> None:
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, SHADOW, t + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, COLOR, t, cv2.LINE_AA)


def _down_label(img, txt, x, y, u, t, W) -> None:
    """Стрелка вниз + «NN mm»; не влезает справа от x — ставим слева."""
    fs = 0.55 * u
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
    aw = int(10 * u)
    if x + aw + 4 * u + tw > W - 4:
        x = x - (aw + 4 * u + tw) - 12 * u
    x0, y0 = int(x), int(y)
    for c, tt in ((SHADOW, t + 2), (COLOR, t)):
        cv2.arrowedLine(img, (x0 + aw // 2, y0 - th - 2), (x0 + aw // 2, y0 + 2), c, tt, cv2.LINE_AA, tipLength=0.45)
    _text(img, txt, (x0 + aw + 4 * u, y0), fs, t)


def _dashed(img, pts, t, closed=False, step=8.0) -> None:
    """Пунктир по ломаной: штрих и пропуск по step px."""
    p = np.asarray(pts, float)
    if closed and len(p) > 1:
        p = np.vstack([p, p[:1]])
    if len(p) < 2:
        return
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if s[-1] < 1.0:
        return
    n = max(2, int(s[-1] / step) + 1)
    q = np.column_stack([np.interp(np.linspace(0.0, s[-1], n), s, p[:, i]) for i in (0, 1)])
    for i in range(0, n - 1, 2):
        _line(img, q[i:i + 2], t)


def _edge_arrow(img, v, label, u, t, t1) -> None:
    """Мишень за кадром: стрелка у края из центра кадра в направлении v и подпись."""
    H, W = img.shape[:2]
    nv = float(np.hypot(*v))
    if nv <= 1e-6:
        return
    v = v / nv
    m = 14 * u
    s = min((W / 2 - m) / abs(v[0]) if abs(v[0]) > 1e-9 else 1e9,
            (H / 2 - m) / abs(v[1]) if abs(v[1]) > 1e-9 else 1e9)
    tip = np.array([W / 2, H / 2]) + v * s
    tail = tip - v * 46 * u
    for col, tt in ((SHADOW, t + t1 + 2), (COLOR, t + t1)):
        cv2.arrowedLine(img, tuple(int(x) for x in tail), tuple(int(x) for x in tip), col, tt, cv2.LINE_AA, tipLength=0.35)
    lx = tail[0] - v[0] * 8 * u - (30 * u if v[0] < 0 else 0)
    ly = tail[1] - v[1] * 8 * u + (10 * u if v[1] < 0 else 0)
    _down_label(img, label, min(max(lx, 4), W - 4), min(max(ly, 18 * u), H - 6), u, t1, W)


def _inside(p, W, H) -> bool:
    return bool(np.all(np.isfinite(p)) and 0 <= p[0] < W and 0 <= p[1] < H)


def _draw_near(img, g: "CupGuide", tof: float, clear: int, k, u, t, t1) -> dict:
    """
    Дальномер ближе снятого при калибровке (tof < g.tof_lo). Ось и мишень по модели тут легли бы
    на саму присоску, а потом за кадр, — поэтому точка посадки — смесь проекции (dx, dy, −tof_lo),
    где модель проверена, и центра пятна присоски на кадре: при касании присоска садится под собой.
    Вес пятна w = (tof_lo − tof) / (tof_lo + tip). Пятна нет — только ось до −tof_lo и подпись.
    """
    H, W = img.shape[:2]
    lo = g.tof_lo
    label = f"~{clear} mm"
    if g.blob_c is None:
        zs = np.arange(g.tip, -lo - 1e-6, -STEP_MM)
        if len(zs) == 0 or zs[-1] > -lo + 1e-6:
            zs = np.append(zs, -lo)
        px, ok, _ = g.project(np.column_stack([np.full_like(zs, g.dx), np.full_like(zs, g.dy), zs]))
        px = px * k
        for seg in _segments(px, ok, W, H):
            _line(img, seg, t)
        vis = [p for p, o in zip(px, ok) if o and _inside(p, W, H)]
        if vis:                                      # подпись — у нижней видимой точки оси
            _down_label(img, label, vis[-1][0] + 8 * u, vis[-1][1] + 6 * u, u, t1, W)
        return {"clear": clear, "seen": None, "approx": True}

    a = np.linspace(0, 2 * np.pi, RING_N, endpoint=False)
    P = np.vstack([np.column_stack([g.dx + g.r * np.cos(a), g.dy + g.r * np.sin(a), np.full(RING_N, -lo)]),
                   [[g.dx, g.dy, -lo]]])
    px, ok, _ = g.project(P)
    px = px * k
    bc = g.blob_c * k
    den = lo + g.tip
    w = 1.0 if den <= 1e-6 else min(1.0, max(0.0, (lo - tof) / den))
    c0 = px[-1] if ok[-1] else bc
    land = (1 - w) * c0 + w * bc
    seen = _inside(land, W, H)
    if seen or _inside(bc, W, H):
        _dashed(img, [bc, land], t1, step=6 * u)     # от присоски на кадре — куда сядет
    if seen:
        if ok.all():
            rel = px[:RING_N] - px[-1]
            if g.blob_semi is not None:              # размер круга — к размеру пятна
                semi = np.ptp(rel, axis=0) / 2
                rel = rel * (1 + w * (np.asarray(g.blob_semi) * k / np.maximum(semi, 1e-6) - 1))
            ring = land + rel
            _dashed(img, ring, t1, closed=True, step=8 * u)
            xr = float(ring[:, 0].max())
        else:
            xr = land[0]
        p = tuple(int(v) for v in np.round(land))
        cv2.circle(img, p, int(2 * u) + 2, SHADOW, -1, cv2.LINE_AA)
        cv2.circle(img, p, int(2 * u), COLOR, -1, cv2.LINE_AA)
        _down_label(img, label, xr + 8 * u, land[1] + 6 * u, u, t1, W)
    elif not _inside(bc, W, H):                      # стрелка — только если и присоски на кадре не видно
        _edge_arrow(img, land - (W / 2, H / 2), label, u, t, t1)
    return {"clear": clear, "seen": seen, "approx": True}


def _segments(px, ok, W, H):
    """Ломаная по годным точкам, разрывы там, где точка негодна или улетела далеко за кадр."""
    seg, out = [], []
    for p, g in zip(px, ok):
        if g and -W < p[0] < 2 * W and -H < p[1] < 2 * H:
            seg.append(p)
        else:
            if len(seg) > 1:
                out.append(seg)
            seg = []
    if len(seg) > 1:
        out.append(seg)
    return out


def draw_cup_guide(img: np.ndarray, g: CupGuide, tof: Optional[float]) -> Optional[dict]:
    """
    Рисует ось присоски и мишень на кадре img (любой масштаб кадра модели g.w×g.h).
    tof — показание дальномера, мм (None — нет). Возвращает {clear, seen}: запас кончика
    над поверхностью, мм (None без дальномера) и видна ли мишень в кадре; ближе снятого
    при калибровке — ещё approx: True (мишень примерная).
    """
    H, W = img.shape[:2]
    kx, ky = W / g.w, H / g.h
    if abs(kx - ky) > 0.02 * kx:
        return None                                  # другой формат кадра — модель к нему не подходит
    u = W / 960.0                                    # толщины и шрифт — от ширины превью пульта
    t = max(1, int(round(2 * u)))
    t1 = max(1, int(round(u)))                       # тонкие: крест, подписи
    has_tof = tof is not None and tof > 0
    # присоска уже упёрлась (дальномер ближе кончика) — мишень на кончике
    floor = min(-float(tof), g.tip) if has_tof else -NO_TOF_DEPTH
    clear = max(0, int(round(tof + g.tip))) if has_tof else None
    if has_tof and g.tof_lo is not None and tof < g.tof_lo:
        return _draw_near(img, g, float(tof), clear, (kx, ky), u, t, t1)

    # все точки — одним вызовом projectPoints: ось, риски (с соседом для направления), круг, крест
    zs = np.arange(g.tip, floor - 1e-6, -STEP_MM) if floor < g.tip else np.array([g.tip])
    if floor < g.tip and zs[-1] > floor + 1e-6:
        zs = np.append(zs, floor)
    axis = np.column_stack([np.full_like(zs, g.dx), np.full_like(zs, g.dy), zs])
    ticks = []
    if has_tof:
        c = TICK_MM
        while floor + c <= g.tip + 1e-6:
            ticks.append(c)
            c += TICK_MM
    tk = np.array([[g.dx, g.dy, floor + c + dz] for c in ticks for dz in (0.0, 2.0)]).reshape(-1, 3)
    a = np.linspace(0, 2 * np.pi, RING_N, endpoint=False)
    ring = np.column_stack([g.dx + g.r * np.cos(a), g.dy + g.r * np.sin(a), np.full(RING_N, floor)])
    L = 1.5 * g.r
    cross = np.array([[g.dx - L, g.dy, floor], [g.dx + L, g.dy, floor],
                      [g.dx, g.dy - L, floor], [g.dx, g.dy + L, floor], [g.dx, g.dy, floor]])
    P = np.vstack([axis, tk, ring, cross])
    px, ok, C = g.project(P)
    px = px * (kx, ky)
    n0, n1, n2 = len(axis), len(axis) + len(tk), len(axis) + len(tk) + RING_N
    a_px, a_ok = px[:n0], ok[:n0]
    t_px, t_ok = px[n0:n1], ok[n0:n1]
    r_px, r_ok = px[n1:n2], ok[n1:n2]
    c_px, c_ok = px[n2:], ok[n2:]

    for seg in _segments(a_px, a_ok, W, H):
        _line(img, seg, t)
    if a_ok[0] and 0 <= a_px[0, 0] < W and 0 <= a_px[0, 1] < H:
        p = tuple(int(v) for v in np.round(a_px[0]))
        cv2.circle(img, p, int(3 * u) + 2, SHADOW, -1, cv2.LINE_AA)
        cv2.circle(img, p, int(3 * u), COLOR, -1, cv2.LINE_AA)   # кончик присоски

    # риски поперёк оси (от поверхности вверх); слипшиеся — пропускаем, подписи — где есть место
    last_tick = last_lab = None
    for i, c in enumerate(ticks):
        p, q = t_px[2 * i], t_px[2 * i + 1]
        if not (t_ok[2 * i] and t_ok[2 * i + 1]) or not (0 <= p[0] < W and 0 <= p[1] < H):
            continue
        if last_tick is not None and np.hypot(*(p - last_tick)) < 6 * u:
            continue
        d = q - p
        n = float(np.hypot(*d))
        if n < 1e-6:
            continue
        nv = np.array([-d[1], d[0]]) / n * 7 * u
        _line(img, [p - nv, p + nv], t)
        last_tick = p
        if last_lab is None or np.hypot(*(p - last_lab)) >= 16 * u:
            side = nv if nv[0] >= 0 else -nv
            _text(img, f"{c:.0f}", p + side * 1.4 + (0, 4 * u), 0.4 * u, t1)
            last_lab = p

    land = c_px[4]
    seen = bool(c_ok[4] and 0 <= land[0] < W and 0 <= land[1] < H) if has_tof else None
    label = f"{clear} mm"
    if seen:
        if r_ok.all():
            _line(img, r_px, t, closed=True)
        for i in (0, 2):
            if c_ok[i] and c_ok[i + 1]:
                _line(img, [c_px[i], c_px[i + 1]], t1)
        xr = float(np.nanmax(r_px[:, 0])) if r_ok.any() else land[0]
        _down_label(img, label, xr + 8 * u, land[1] + 6 * u, u, t1, W)
    elif has_tof:
        # мишень за кадром: стрелка у края из центра кадра в её сторону
        if c_ok[4]:
            v = land - (W / 2, H / 2)
        else:
            cz = C[n2 + 4]
            fx, fy, cx, cy = g.K[0, 0], g.K[1, 1], g.K[0, 2], g.K[1, 2]
            if cz[2] > 1.0:
                v = np.array([(fx * cz[0] / cz[2] + cx) * kx - W / 2, (fy * cz[1] / cz[2] + cy) * ky - H / 2])
            else:
                v = np.array([fx * cz[0] * kx, fy * cz[1] * ky])     # за спиной камеры — хотя бы в какую сторону
        _edge_arrow(img, v, label, u, t, t1)
    return {"clear": clear, "seen": seen}
