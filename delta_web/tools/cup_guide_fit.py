"""
cup_guide_fit.py — модель камеры B (на платформе) для «куда попадёт присоска»: по съёмке
tools/cup_guide_capture.py пишет cup_guide.json (его читает backend/computer_vision/cup_guide.py).

Платформа дельты не поворачивается, B прикручена к ней — поза B в системе платформы одна на все
кадры. Система платформы: начало — окно дальномера на оси эффектора в командных (x, y), оси — как
X, Y робота, Z вверх. Точка крышки (X, Y, 110) мм робота в позе (x, y, z) — это (X − x, Y − y, 110 − Hp),
Hp = floor_level − z (по карте просадки это и есть высота окна дальномера над полом).

  1) крышка по камере A (проекция P, k1 из cameras.json): метки 1–4 в A_park и во всех A_k;
     A и робот на одной раме, рама качается — крышка от позы к позе уезжает в своей плоскости
     на ±10 мм, поэтому крышка позы k берётся из A_k той же позы;
  2) пары «пиксель A ↔ пиксель B_k» на крышке: углы меток 1–4 (в B видны 2 и 4, и то не во всех
     кадрах) и рисунок крышки — обе камеры разворачиваются в вид сверху по текущей модели
     (A — проекцией P, B — моделью), SIFT рядом с предсказанием + RANSAC (печенье выше крышки
     на 8 мм — параллакс B его отсекает); крышку под самой платформой (низ кадра B — там посадка)
     A_k не видит — её берём из A_j, где платформа дальше всего, со сдвигом крышки j → k;
     модель → пары → модель, два прохода;
  3) МНК (soft_l1) по всем кадрам сразу: f (= fx = fy), cx, cy, k1, k2, одна поза платформа → B
     (rvec, tvec) и высота крышки в проекции A h_A: DLT A привязан на высотах платформы
     (270–330 мм) и вниз, к крышке, врёт по масштабу — при 110 метки 50 мм выходят по ~60 мм.
     Каждому кадру — свой малый наклон (σ 1°, в среднем ноль): платформа в разных точках чуть
     качается, а камера в 15 см от крышки чувствует и 0.5°. На присоску наклоны не влияют —
     ось присоски жёстко с камерой. Кадры с большой невязкой — вон;
  4) присоска: пятно вверху B, неподвижное во всех кадрах, — низ присоски; сверяем с проекцией
     круга r на Z = tip (только отчёт, ось присоски — (0, 0), не подгоняем).

  python3 tools/cup_guide_fit.py dataset/cupcal_20261007_0956 [--h-a 110] [--no-tilt] [--no-write]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from computer_vision.multi_cam import _undistort, find_aruco, project  # noqa: E402

CAMERAS = ROOT / "cameras.json"
OUT = ROOT / "cup_guide.json"
W, H = 1920, 1080
BOX_IDS = (1, 2, 3, 4)
LID = 110.0               # мм: верх крышки над полом (истинная высота, для системы платформы)
MARKER = 50.0             # мм: сторона меток 1–4 по печати (markers/aruco_markers_A4.pdf)
CUP = {"dx": 0.0, "dy": 0.0, "tip": -70.0, "r": 20.0}
H_A_GRID = np.arange(80.0, 301.0, 20.0)   # где искать высоту крышки в проекции A (первый проход, по меткам)
F0 = (900.0, 1100.0, 1300.0)               # начальные фокусы (Brio 500 на 1920×1080 — ~1000–1400)
TILT_SIG = math.radians(1.0)               # σ наклона платформы в кадре
DROP_PX = 4.0             # кадр с медианой невязки больше max(DROP_PX, 3 медианы) — выброс
RES = 0.5                 # мм/px вида сверху для SIFT
GATES = (50.0, 25.0)      # мм: пара SIFT не дальше этого от предсказания — первый и второй проход
SIFT = cv2.SIFT_create(nfeatures=8000)
BF = cv2.BFMatcher()


# ─────────────────────────── 1. крышка по камере A ───────────────────────────

def load_a():
    pj = json.loads(CAMERAS.read_text(encoding="utf-8"))["maps"]["A"]["proj"]
    return np.array(pj["P"], float), float(pj.get("k1", 0.0))


def plane_inv(PA, h):
    """Пиксель A без дисторсии → мм робота на высоте h (3×3)."""
    M = PA[:, [0, 1, 3]].copy()
    M[:, 2] += h * PA[:, 2]
    return np.linalg.inv(M)


def a_to_robot(px, PA, k1, h):
    """Пиксели A → (X, Y) мм робота на высоте h: то же, что least_squares по project() в cmd_box_find, в замкнутом виде."""
    u = _undistort(np.asarray(px, float).reshape(-1, 2), k1, W, H)
    return cv2.perspectiveTransform(u[None], plane_inv(PA, h))[0]


def a_to_robot_ls(px, PA, k1, h):
    """Как в app.py cmd_box_find: least_squares по (x, y) через project()."""
    out = []
    for u in np.asarray(px, float).reshape(-1, 2):
        s = least_squares(lambda p: project(PA, k1, np.array([(p[0], p[1], h)]), W, H)[0] - u, [0.0, 0.0])
        out.append(s.x)
    return np.array(out)


def marks(img, ids=BOX_IDS) -> dict:
    """Метки ids в кадре: {id: углы 4×2}. Один номер в разных местах — неоднозначно, пропуск;
    двойное срабатывание на одной метке — берём самое крупное (внешняя рамка)."""
    out = {}
    for mid, ms in find_aruco(img, every=True).items():
        if mid not in ids or not ms:
            continue
        c0 = np.array([ms[0]["cx"], ms[0]["cy"]])
        if any(math.hypot(m["cx"] - c0[0], m["cy"] - c0[1]) > 10 for m in ms):
            continue
        out[mid] = np.array(max(ms, key=lambda m: m["side"])["corners"], float)
    return out


def rot2(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


def box_model(a_obs: dict, PA, k1, h):
    """
    a_obs = {кадр: {id: углы px}} → модель крышки M {id: 4×2 мм} и сдвиги {кадр: (θ, tx, ty)}
    (точка в кадре = R(θ)·M + t; средний сдвиг по кадрам — ноль), невязка, мм.
    """
    names = sorted(a_obs)
    xy = {(n, m): a_to_robot(q, PA, k1, h) for n in names for m, q in a_obs[n].items()}
    mids = sorted({m for (_, m) in xy})
    M0 = np.array([np.mean([xy[(n, m)] for n in names if (n, m) in xy], axis=0) for m in mids])
    nm = len(mids)

    def res(v):
        M = v[:8 * nm].reshape(nm, 4, 2)
        tp = v[8 * nm:].reshape(-1, 3)
        out = []
        for j, n in enumerate(names):
            R = rot2(tp[j, 0])
            for i, m in enumerate(mids):
                if (n, m) in xy:
                    out.append((M[i] @ R.T + tp[j, 1:] - xy[(n, m)]).ravel())
        out.append(tp.mean(0) * [1000.0, 10.0, 10.0])
        return np.concatenate(out)

    s = least_squares(res, np.r_[M0.ravel(), np.zeros(3 * len(names))], loss="soft_l1", f_scale=1.0)
    M = s.x[:8 * nm].reshape(nm, 4, 2)
    tp = s.x[8 * nm:].reshape(-1, 3)
    r = res(s.x)[:-3].reshape(-1, 2)
    return ({m: M[i] for i, m in enumerate(mids)}, {n: tp[j] for j, n in enumerate(names)},
            float(np.sqrt((r ** 2).sum(1).mean())))


def box_shifts(shifts: dict, frames: list) -> dict:
    """Сдвиг крышки в каждой позе B: из A той же позы; нет его — по линейной зависимости от (x, y, z)."""
    got = [(f, shifts[f"{f['i']:03d}"]) for f in frames if f"{f['i']:03d}" in shifts]
    A = np.array([[1.0, f["x"], f["y"], f["z"]] for f, _ in got])
    coef = np.linalg.lstsq(A, np.array([s for _, s in got]), rcond=None)[0] if len(got) >= 6 else None
    out = {}
    for f in frames:
        k = f"{f['i']:03d}"
        if k in shifts:
            out[f["i"]] = shifts[k]
        else:
            out[f["i"]] = np.array([1.0, f["x"], f["y"], f["z"]]) @ coef if coef is not None else np.zeros(3)
    return out


# ─────────────────────────── 2. модель B и пары ───────────────────────────

def hp_of(f, fl=890.0):
    return float(f.get("floor_level") or fl) - float(f["z"])


def unpack(v):
    """Вектор параметров: f, cx, cy, k1, k2, rvec, tvec → K, dist, rvec, tvec."""
    f, cx, cy, k1, k2 = v[:5]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    return K, np.array([k1, k2, 0.0, 0.0, 0.0]), np.asarray(v[5:8], float), np.asarray(v[8:11], float)


def reproject(v, X):
    K, d, rv, tv = unpack(v)
    return cv2.projectPoints(np.asarray(X, float).reshape(-1, 1, 3), rv, tv, K, d)[0].reshape(-1, 2)


def marker_corr(b_obs: dict, frames: list, M: dict, sh: dict):
    """Углы меток в B ↔ точки в системе платформы (по модели крышки A): X, u, кадр."""
    X, U, F = [], [], []
    for f in frames:
        i = f["i"]
        R, t = rot2(sh[i][0]), sh[i][1:]
        for mid, q in b_obs.get(i, {}).items():
            if mid in M:
                xy = M[mid] @ R.T + t
                X.append(np.c_[xy[:, 0] - f["x"], xy[:, 1] - f["y"], np.full(4, LID - f["_hp"])])
                U.append(q); F += [i] * 4
    return np.vstack(X), np.vstack(U), np.array(F)


def fit_rigid(X, U, F):
    """Первый проход по меткам: одна поза на все кадры, без наклонов; начальная поза — solvePnP по кадру с наибольшим числом углов."""
    best = None
    i0 = max(set(F.tolist()), key=lambda i: (F == i).sum())
    m0 = F == i0
    for f0 in F0:
        K0 = np.array([[f0, 0, W / 2], [0, f0, H / 2], [0, 0, 1.0]])
        ok, rv, tv = cv2.solvePnP(X[m0], U[m0], K0, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            continue
        ok, rv, tv = cv2.solvePnP(X, U, K0, None, rv, tv, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        v0 = np.r_[f0, W / 2, H / 2, 0.0, 0.0, rv.ravel(), tv.ravel()]
        s = least_squares(lambda v: np.nan_to_num((reproject(v, X) - U).ravel(), nan=1e4), v0,
                          loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=4000)
        if best is None or s.cost < best.cost:
            best = s
    keep = np.ones(len(F), bool)
    e = np.linalg.norm(reproject(best.x, X) - U, axis=1)
    return best.x, float(np.sqrt((e ** 2).mean())), keep


class TopView:
    """Вид сверху на крышку (мм робота, RES мм/px) — общий для A и B, чтобы SIFT сравнивал похожее."""

    def __init__(self, M: dict, margin=25.0):
        c = np.vstack(list(M.values()))
        self.x0, self.y0 = c.min(0) - margin
        x1, y1 = c.max(0) + margin
        self.GX, self.GY = np.meshgrid(np.arange(self.x0, x1, RES), np.arange(self.y0, y1, RES))

    def to_mm(self, q):
        return np.c_[self.x0 + q[:, 0] * RES, self.y0 + q[:, 1] * RES]

    def from_a(self, img, PA, k1, h):
        pts = np.c_[self.GX.ravel(), self.GY.ravel(), np.full(self.GX.size, h)]
        u = project(PA, k1, pts, W, H).reshape(self.GX.shape + (2,)).astype(np.float32)
        return cv2.remap(img, u[..., 0], u[..., 1], cv2.INTER_LINEAR, borderValue=0)

    def from_b(self, img, v, f):
        pts = np.c_[self.GX.ravel() - f["x"], self.GY.ravel() - f["y"], np.full(self.GX.size, LID - f["_hp"])]
        K, d, rv, tv = unpack(v)
        R, _ = cv2.Rodrigues(rv)
        cz = (pts @ R.T + tv)[:, 2]
        u = reproject(v, pts).reshape(self.GX.shape + (2,)).astype(np.float32)
        u[(cz < 20).reshape(self.GX.shape) | ~np.isfinite(u).all(2)] = -1
        return cv2.remap(img, u[..., 0], u[..., 1], cv2.INTER_LINEAR, borderValue=0), u


def sift_pairs(oa, ob, gate_mm):
    """SIFT между видами сверху A и B: пары точек вида (A, B), только рядом и согласные с одной гомографией."""
    ga, gb = cv2.cvtColor(oa, cv2.COLOR_BGR2GRAY), cv2.cvtColor(ob, cv2.COLOR_BGR2GRAY)
    k9 = np.ones((9, 9), np.uint8)
    ka, da = SIFT.detectAndCompute(ga, cv2.erode((ga > 0).astype(np.uint8) * 255, k9))
    kb, db = SIFT.detectAndCompute(gb, cv2.erode((gb > 0).astype(np.uint8) * 255, k9))
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return None
    pa = np.float32([k.pt for k in ka]); pb = np.float32([k.pt for k in kb])
    good = []
    for ms in BF.knnMatch(db, da, k=10):
        near = [m for m in ms if np.linalg.norm(pb[m.queryIdx] - pa[m.trainIdx]) < gate_mm / RES]
        if near and (len(near) == 1 or near[0].distance < 0.8 * near[1].distance):
            good.append(near[0])
    if len(good) < 12:
        return None
    qa = np.float32([pa[g.trainIdx] for g in good]); qb = np.float32([pb[g.queryIdx] for g in good])
    Hh, inl = cv2.findHomography(qb, qa, cv2.RANSAC, 3.0 / RES, maxIters=5000, confidence=0.999)
    if Hh is None or inl.sum() < 12:
        return None
    inl = inl.ravel().astype(bool)
    return qa[inl], qb[inl]


def lid_pairs(frames, imgs_b, a_frames, b_obs, v, tv_: TopView, PA, k1A, h0, gate, sway: dict, own: dict):
    """
    Пары (пиксель A, пиксель B_k) на крышке: углы меток, видимых в A_k и B_k, и SIFT по виду сверху.
    Крышку прямо под платформой A_k не видит (закрыта самой платформой) — а это низ кадра B, где
    и садится присоска, — поэтому второй источник: кадр A_j, где платформа дальше всего, со
    сдвигом крышки j → k (sway — сдвиг в каждой позе, own — измеренные по A_j).
    Итог: {k: (пиксели A, пиксели B, число углов меток, сдвиг (dθ, tx, ty) на точку)}.
    """
    frames_by = {f["i"]: f for f in frames}
    pairs = {}
    srcs = [n for n in own if n != "park" and int(n) in a_frames]
    for f in frames:
        i = f["i"]
        if i not in a_frames:
            continue
        uA, uB, T = [], [], []
        ma = marks(a_frames[i])
        for mid, q in b_obs.get(i, {}).items():
            if mid in ma:
                uA.append(ma[mid]); uB.append(q); T.append(np.zeros((4, 3)))
        n_m = sum(len(q) for q in uA)
        ob, ub = tv_.from_b(imgs_b[i], v, f)
        far = max(srcs, key=lambda n: math.hypot(frames_by[int(n)]["x"] - f["x"], frames_by[int(n)]["y"] - f["y"])) if srcs else None
        for src in [None] + ([far] if far is not None and int(far) != i else []):
            if src is None:
                img, dT = a_frames[i], np.zeros(3)
            else:
                # точка в позе j → в позу k: p_k = R(θk − θj)(p_j − t_j) + t_k
                tj, tk = own[src], sway[i]
                dth = tk[0] - tj[0]
                img, dT = a_frames[int(src)], np.r_[dth, tk[1:] - rot2(dth) @ tj[1:]]
            oa = tv_.from_a(img, PA, k1A, h0)
            if src is not None:
                # вид сверху A_j сдвигаем в позу k, чтобы SIFT искал рядом с предсказанием
                A2 = np.c_[rot2(dT[0]), dT[1:] / RES + 0.0]
                A2[:, 2] = (rot2(dT[0]) @ np.array([tv_.x0, tv_.y0]) + dT[1:] - [tv_.x0, tv_.y0]) / RES
                oa = cv2.warpAffine(oa, A2, (oa.shape[1], oa.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
            r = sift_pairs(oa, ob, gate)
            if r is None:
                continue
            qa, qb = r
            xa = tv_.to_mm(qa)
            if src is not None:                              # обратно в мм позы j — там пиксели A_j
                xa = (xa - dT[1:]) @ rot2(dT[0])
            ua = project(PA, k1A, np.c_[xa, np.full(len(xa), h0)], W, H)
            bx = cv2.remap(ub[..., 0], qb[:, 0].reshape(-1, 1), qb[:, 1].reshape(-1, 1), cv2.INTER_LINEAR).ravel()
            by = cv2.remap(ub[..., 1], qb[:, 0].reshape(-1, 1), qb[:, 1].reshape(-1, 1), cv2.INTER_LINEAR).ravel()
            ok = (bx > 0) & (by > 0) & (bx < W) & (by < H)
            uA.append(ua[ok]); uB.append(np.c_[bx, by][ok]); T.append(np.tile(dT, (int(ok.sum()), 1)))
        if uA:
            pairs[i] = (np.vstack(uA), np.vstack(uB), n_m, np.vstack(T))
    return pairs


# ─────────────────────────── 3. общий МНК ───────────────────────────

class Fit:
    """
    Все кадры сразу: f, cx, cy, k1, k2, rvec, tvec, h_A (+ наклон каждого кадра ω_k, σ TILT_SIG).
    Точка крышки в кадре k: пиксель A → мм робота на высоте h_A → (X − x, Y − y, 110 − Hp) → R(ω_k) → B.
    """

    def __init__(self, pairs: dict, byi: dict, PA, k1A, tilt=True, free_h=True, h0=110.0, pp_sig=None):
        self.ids = sorted(pairs)
        self.byi, self.PA, self.tilt, self.free_h, self.h0, self.pp_sig = byi, PA, tilt, free_h, h0, pp_sig
        self.uA = np.vstack([_undistort(pairs[i][0], k1A, W, H) for i in self.ids])
        self.U = np.vstack([pairs[i][1] for i in self.ids])
        self.F = np.concatenate([[i] * len(pairs[i][0]) for i in self.ids])
        self.is_m = np.concatenate([np.arange(len(pairs[i][0])) < pairs[i][2] for i in self.ids])   # углы меток — первые в кадре
        self.xy = np.vstack([np.tile([byi[i]["x"], byi[i]["y"]], (len(pairs[i][0]), 1)) for i in self.ids])
        T = np.vstack([pairs[i][3] for i in self.ids])     # сдвиг крышки из позы кадра A в позу кадра B
        self.c, self.s, self.t = np.cos(T[:, 0]), np.sin(T[:, 0]), T[:, 1:]
        self.z = np.concatenate([np.full(len(pairs[i][0]), LID - byi[i]["_hp"]) for i in self.ids])
        self.keep = np.ones(len(self.F), bool)

    def X(self, h):
        p = cv2.perspectiveTransform(self.uA[None], plane_inv(self.PA, h))[0]
        p = np.c_[self.c * p[:, 0] - self.s * p[:, 1], self.s * p[:, 0] + self.c * p[:, 1]] + self.t
        return np.c_[p - self.xy, self.z]

    def split(self, p, ids):
        g = p[:11]
        o = 11
        h = p[o] if self.free_h else self.h0
        o += self.free_h
        om = p[o:].reshape(-1, 3) if self.tilt else np.zeros((len(ids), 3))
        return g, h, om

    def proj(self, p, ids, sel):
        g, h, om = self.split(p, ids)
        X = self.X(h)[sel]
        F = self.F[sel]
        out = np.zeros((len(X), 2))
        for k, i in enumerate(ids):
            m = F == i
            if m.any():
                Rw, _ = cv2.Rodrigues(om[k])
                out[m] = reproject(g, X[m] @ Rw.T)
        return out

    def run(self, v0, h_init, log=print):
        """МНК с отсевом кадров и точек-выбросов; возвращает словарь итогов."""
        dropped = []
        for _ in range(6):
            sel = self.keep & ~np.isin(self.F, dropped)
            ids = [i for i in self.ids if i not in dropped]
            p0 = np.r_[v0, [h_init] if self.free_h else [], np.zeros(3 * len(ids)) if self.tilt else []]
            F = self.F[sel]
            nres = 2 * int(sel.sum()) + (3 * len(ids) if self.tilt else 0) + (2 if self.pp_sig else 0)
            sp = lil_matrix((nres, len(p0)), dtype=int)
            ng = 11 + self.free_h
            sp[:, :ng] = 1
            if self.tilt:
                rows = np.repeat(np.arange(len(F)), 2) * 2 + np.tile([0, 1], len(F))
                fk = {i: k for k, i in enumerate(ids)}
                for r_, i in zip(rows, np.repeat(F, 2)):
                    sp[r_, ng + 3 * fk[i]: ng + 3 * fk[i] + 3] = 1
                for k in range(len(ids)):
                    sp[2 * len(F) + 3 * k: 2 * len(F) + 3 * k + 3, ng + 3 * k: ng + 3 * k + 3] = 1
            U = self.U[sel]

            def res(p):
                r = np.nan_to_num((self.proj(p, ids, sel) - U).ravel(), nan=1e4)
                if self.tilt:
                    _, _, om = self.split(p, ids)
                    r = np.r_[r, (om / TILT_SIG).ravel()]   # среднее ω — сама же априорная часть тянет к нулю
                if self.pp_sig:
                    r = np.r_[r, (p[1] - W / 2) / self.pp_sig, (p[2] - H / 2) / self.pp_sig]
                return r
            s = least_squares(res, p0, loss="soft_l1", f_scale=2.0, x_scale="jac", jac_sparsity=sp, max_nfev=200)
            p = s.x
            e = np.linalg.norm(self.proj(p, ids, sel) - U, axis=1)
            pf = {i: float(np.median(e[F == i])) for i in ids}
            med = float(np.median(e))
            bad = [i for i, x in pf.items() if x > max(DROP_PX, 3.0 * float(np.median(list(pf.values()))))]
            # точки-выбросы (неверный SIFT, печенье) — вон один раз, по всем кадрам сразу
            far = np.zeros(len(self.F), bool)
            far[np.nonzero(sel)[0][e > max(15.0, 5.0 * med)]] = True
            if not bad and not far.any():
                break
            if bad:
                dropped += bad
                log(f"  выбросы: кадры {bad} (медиана невязки {[round(pf[i], 1) for i in bad]} px)")
            if far.any():
                self.keep &= ~far
            v0, h_init = p[:11], (p[11] if self.free_h else h_init)
        g, h, om = self.split(p, ids)
        return {"v": g, "h": float(h), "om": om, "ids": ids, "sel": sel, "e": e, "pf": pf, "dropped": dropped,
                "rms": float(np.sqrt((e ** 2).mean())), "med": float(np.median(e)), "p90": float(np.percentile(e, 90)),
                "n": int(sel.sum())}


def landing_check(fit: "Fit", res: dict, v, near_mm=70.0, min_n=10):
    """
    Посадка без модели: в каждом кадре — гомография «крышка (мм платформы) → B» по парам в near_mm
    от оси, в ней точка (0, 0); против проекции моделью (0, 0, Z крышки). Разница — смещение модели
    плюс ошибка позы платформы в кадре.
    """
    K, dist, _, _ = unpack(v)
    X = fit.X(res["h"])
    d = []
    for i in res["ids"]:
        m = res["sel"] & (fit.F == i) & (np.hypot(X[:, 0], X[:, 1]) < near_mm)
        if m.sum() < min_n:
            continue
        ub = cv2.undistortPoints(fit.U[m].reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
        Hh, _ = cv2.findHomography(X[m, :2], ub, cv2.RANSAC, 4.0)
        if Hh is None:
            continue
        q = cv2.perspectiveTransform(np.zeros((1, 1, 2)), Hh).ravel()
        n = np.linalg.solve(K, np.r_[q, 1.0])
        q = cv2.projectPoints(n.reshape(1, 3), np.zeros(3), np.zeros(3), K, dist)[0].ravel()
        p = reproject(v, np.array([[0.0, 0.0, X[m][0, 2]]]))[0]
        d.append(p - q)
    if not d:
        return None
    d = np.array(d)
    return {"n": len(d), "mean": d.mean(0).round(1).tolist(), "std": d.std(0).round(1).tolist()}


# ─────────────────────────── 4. присоска ───────────────────────────

def cup_blob(imgs):
    """Неподвижное во всех кадрах B пятно у верхнего края (низ присоски): маска и эллипс по его кромке."""
    g = np.array([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs], np.float32)
    sd = cv2.GaussianBlur(g.std(0), (9, 9), 0)
    still = (sd < 20).astype(np.uint8)
    still[int(0.35 * H):] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(still, 8)
    best = None
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if y == 0 and a > 2000 and (best is None or a > st[best][4]):
            best = k
    if best is None:
        return None
    mask = (lab == best).astype(np.uint8)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea).reshape(-1, 2)
    edge = c[c[:, 1] > 2]                                  # верхний край кадра — не кромка
    e = cv2.fitEllipse(edge.astype(np.float32)) if len(edge) >= 5 else None
    return {"mask": mask, "contour": c, "ellipse": e, "low": int(c[:, 1].max()),
            "x": (int(c[:, 0].min()), int(c[:, 0].max()))}


def ring_pts(cup, z, n=180):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[cup["dx"] + cup["r"] * np.cos(a), cup["dy"] + cup["r"] * np.sin(a), np.full(n, z)]


def cup_check(v, blob, cup):
    """Проекция круга присоски на Z = tip против пятна: центр, полуось по X, низ."""
    if blob is None:
        return None
    rp = reproject(v, ring_pts(cup, cup["tip"]))
    c = reproject(v, np.array([[cup["dx"], cup["dy"], cup["tip"]]]))[0]
    out = {"tip_px": [round(float(c[0]), 1), round(float(c[1]), 1)],
           "ring_x": [round(float(rp[:, 0].min()), 1), round(float(rp[:, 0].max()), 1)],
           "ring_low_y": round(float(rp[:, 1].max()), 1),
           "blob_x": list(blob["x"]), "blob_low_y": blob["low"],
           "low_dy_px": round(float(rp[:, 1].max() - blob["low"]), 1)}
    if blob["ellipse"] is not None:
        (ex, ey), ax, _ = blob["ellipse"]
        out.update({"blob_center": [round(ex, 1), round(ey, 1)], "blob_semi": [round(max(ax) / 2, 1), round(min(ax) / 2, 1)],
                    "ring_semi_x": round(float(np.ptp(rp[:, 0]) / 2), 1),
                    "center_dx_px": round(float(c[0] - ex), 1), "center_dy_px": round(float(c[1] - ey), 1)})
        # где был бы центр кончика по пятну: на луче через центр эллипса, на дальности, где круг r той же ширины
        K, dist, rv, tv = unpack(v)
        R, _ = cv2.Rodrigues(rv)
        ray = cv2.undistortPoints(np.array([[[ex, ey]]], float), K, dist).ravel()
        ray = R.T @ np.r_[ray, 1.0]
        ray /= np.linalg.norm(ray)
        C = (-R.T @ tv.reshape(3, 1)).ravel()
        semi = max(ax) / 2

        def width(t):
            q = reproject(v, ring_pts({**cup, "dx": 0.0, "dy": 0.0}, 0.0) + (C + t * ray))
            return float(np.ptp(q[:, 0]) / 2) - semi
        ts = np.linspace(40.0, 400.0, 73)
        ws = [width(t) for t in ts]
        k = next((j for j in range(len(ts) - 1) if ws[j] > 0 >= ws[j + 1]), None)
        if k is not None:
            from scipy.optimize import brentq
            p = C + brentq(width, ts[k], ts[k + 1]) * ray
            out["tip_by_blob_mm"] = [round(float(x), 1) for x in p]
    return out


# ─────────────────────────── картинки ───────────────────────────

def preview(img, v, f, cup, blob, pts=None):
    """pts — (детекции, проекции, метки?) кадра: метки красным/зелёным, рисунок крышки — мелко."""
    out = img.copy()
    if pts is not None:
        U, P, is_m = pts
        for p, q, m in zip(U, P, is_m):
            if not np.all(np.isfinite(q)):
                continue
            p, q = tuple(int(a) for a in p), tuple(int(a) for a in q)
            if m:
                cv2.circle(out, p, 8, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.circle(out, q, 4, (0, 255, 0), -1, cv2.LINE_AA)
            else:
                cv2.circle(out, p, 2, (0, 0, 255), -1)
                cv2.circle(out, q, 2, (0, 255, 0), -1)
            cv2.line(out, p, q, (0, 255, 255), 1, cv2.LINE_AA)
    if blob is not None:
        cv2.drawContours(out, [blob["contour"].reshape(-1, 1, 2)], -1, (255, 0, 255), 1, cv2.LINE_AA)
    tof = f.get("tof_mm")
    floor = -float(tof) if tof else -220.0
    zs = np.linspace(cup["tip"], floor, 60)
    a = reproject(v, np.c_[np.full(60, cup["dx"]), np.full(60, cup["dy"]), zs])
    cv2.polylines(out, [np.round(a).astype(np.int32)], False, (255, 255, 0), 3, cv2.LINE_AA)
    rp = reproject(v, ring_pts(cup, cup["tip"], 72))
    cv2.polylines(out, [np.round(rp).astype(np.int32)], True, (255, 0, 255), 2, cv2.LINE_AA)
    rp = reproject(v, ring_pts(cup, floor, 72))
    cv2.polylines(out, [np.round(rp).astype(np.int32)], True, (255, 255, 0), 3, cv2.LINE_AA)
    cv2.drawMarker(out, tuple(int(t) for t in a[-1]), (255, 255, 0), cv2.MARKER_CROSS, 30, 3)
    txt = f"B_{f['i']:03d} ({f['x']:.0f},{f['y']:.0f},{f['z']:.0f}) tof {tof}"
    for col, t in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(out, txt, (20, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, t, cv2.LINE_AA)
    return out


# ─────────────────────────── главное ───────────────────────────

def main():
    ap = argparse.ArgumentParser(description="камера B на платформе → cup_guide.json")
    ap.add_argument("dir", help="папка съёмки tools/cup_guide_capture.py")
    ap.add_argument("--h-a", type=float, default=None, help="высота крышки в проекции A, мм (по умолчанию — подбор)")
    ap.add_argument("--no-tilt", action="store_true", help="без наклона платформы по кадрам")
    ap.add_argument("--pp", type=float, default=None, help="σ, px: главная точка тянется к центру кадра")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    d = Path(args.dir)
    if not d.is_absolute():
        d = (ROOT / d) if (ROOT / d).exists() else d.resolve()
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    frames = [f for f in meta["frames"] if "i" in f and (d / f"B_{f['i']:03d}.jpg").exists()]
    fl = next((f["floor_level"] for f in frames if f.get("floor_level")), 890.0)
    for f in frames:
        f["_hp"] = hp_of(f, fl)
    byi = {f["i"]: f for f in frames}
    PA, k1A = load_a()

    # 1. крышка по A
    a_frames = {f["i"]: cv2.imread(str(d / f"A_{f['i']:03d}.jpg")) for f in frames if (d / f"A_{f['i']:03d}.jpg").exists()}
    a_obs = {f"{i:03d}": marks(im) for i, im in a_frames.items()}
    if (d / "A_park.jpg").exists():
        a_obs["park"] = marks(cv2.imread(str(d / "A_park.jpg")))
    a_obs = {k: v for k, v in a_obs.items() if v}
    if "park" not in a_obs:
        raise SystemExit("в A_park нет меток крышки")
    print(f"A: метки крышки в A_park {sorted(a_obs['park'])} (остальные закрыты платформой), по всем кадрам A — "
          f"{sorted({m for o in a_obs.values() for m in o})}, наблюдений {sum(len(o) for o in a_obs.values())}")
    print(f"  A_park на высоте {LID:.0f} (как cmd_box_find):")
    for mid, q in sorted(a_obs["park"].items()):
        xy = a_to_robot_ls(q, PA, k1A, LID)
        dx = float(np.abs(xy - a_to_robot(q, PA, k1A, LID)).max())
        s = [np.linalg.norm(xy[k] - xy[(k + 1) % 4]) for k in range(4)]
        dg = [np.linalg.norm(xy[0] - xy[2]) / math.sqrt(2), np.linalg.norm(xy[1] - xy[3]) / math.sqrt(2)]
        print(f"    метка {mid}: центр ({xy[:, 0].mean():+.1f}, {xy[:, 1].mean():+.1f}), стороны "
              f"{', '.join(f'{x:.1f}' for x in s)} мм (печать {MARKER:.0f}), диагонали/√2 {dg[0]:.1f}/{dg[1]:.1f}"
              f" (замкнутая формула ±{dx:.2f})")
    M110, sh110, rms110 = box_model(a_obs, PA, k1A, LID)
    print("  крышка по всем кадрам A (h 110): " + "; ".join(
        f"{m}: ({q[:, 0].mean():+.0f}, {q[:, 1].mean():+.0f}) сторона {np.mean([np.linalg.norm(q[k] - q[(k + 1) % 4]) for k in range(4)]):.1f}"
        for m, q in sorted(M110.items())) + f" мм; невязка жёсткой модели {rms110:.1f} мм")
    shv = np.array([sh110[k] for k in sh110 if k != "park"])
    print(f"  крышка гуляет по позам (рама качается): X {shv[:, 1].min():+.1f}…{shv[:, 1].max():+.1f}, "
          f"Y {shv[:, 2].min():+.1f}…{shv[:, 2].max():+.1f} мм, поворот до {np.degrees(np.abs(shv[:, 0]).max()):.2f}°")

    # 2. метки в B; первый проход — только по меткам, одна поза
    imgs = {f["i"]: cv2.imread(str(d / f"B_{f['i']:03d}.jpg")) for f in frames}
    b_obs = {i: marks(im) for i, im in imgs.items()}
    print(f"B: кадров {len(frames)}, с метками 1–4 {sum(1 for o in b_obs.values() if o)}, меток "
          f"{sum(len(o) for o in b_obs.values())} ({', '.join(f'{m}:{sum(1 for o in b_obs.values() if m in o)}' for m in BOX_IDS)})")
    dh = [f["tof_mm"] + LID - f["_hp"] for f in frames if f.get("tof_mm")]
    print(f"  Hp = floor_level − z против дальномер + {LID:.0f}: медиана {np.median(dh):+.1f} мм, "
          f"разброс {min(dh):+.0f}…{max(dh):+.0f} (дальномер в углу платформы — бывает и не над крышкой)")

    def rigid(h):
        M, sh, _ = box_model(a_obs, PA, k1A, h)
        X, U, F = marker_corr(b_obs, frames, M, box_shifts(sh, frames))
        v, rms, _ = fit_rigid(X, U, F)
        return v, rms, M, sh
    if args.h_a is None:
        scan = [(h, rigid(h)[1]) for h in H_A_GRID]
        h0 = float(min(scan, key=lambda t: t[1])[0])
        print("  первый проход (метки, одна поза): h_A → невязка " + ", ".join(f"{h:.0f}:{e:.1f}" for h, e in scan))
    else:
        h0 = args.h_a
    v, rms0, M0, sh0 = rigid(h0)
    sway0 = box_shifts(sh0, frames)
    print(f"  первый проход при h_A {h0:.0f}: невязка {rms0:.1f} px, f {v[0]:.0f}")

    # 3. пары по рисунку крышки и общий МНК, два прохода
    tview = TopView(M0)
    res = None
    for gate in GATES:
        pairs = lid_pairs(frames, imgs, a_frames, b_obs, v, tview, PA, k1A, h0, gate, sway0, sh0)
        npts = sum(len(p[0]) for p in pairs.values())
        print(f"  пары A↔B (ворота {gate:.0f} мм): кадров {len(pairs)}, точек {npts}, из них углов меток "
              f"{sum(p[2] for p in pairs.values())}")
        fit = Fit(pairs, byi, PA, k1A, tilt=not args.no_tilt, free_h=args.h_a is None, h0=h0, pp_sig=args.pp)
        res = fit.run(v, res["h"] if res else h0)
        v = res["v"]
        print(f"  МНК: невязка медиана {res['med']:.2f}, rms {res['rms']:.2f}, 90% {res['p90']:.1f} px по {res['n']} точкам, "
              f"{len(res['ids'])} кадров; h_A {res['h']:.1f}")
    K, dist, rv, tv = unpack(v)
    h_a = res["h"]
    Mh, shh, rmsh = box_model(a_obs, PA, k1A, h_a)
    print(f"h_A = {h_a:.1f} мм: стороны меток по A "
          + "; ".join(f"{m}: {np.mean([np.linalg.norm(q[k] - q[(k + 1) % 4]) for k in range(4)]):.1f}" for m, q in sorted(Mh.items()))
          + f" мм (печать {MARKER:.0f}; при 110 — "
          + "/".join(f"{np.mean([np.linalg.norm(q[k] - q[(k + 1) % 4]) for k in range(4)]):.0f}" for _, q in sorted(M110.items())) + ")")
    print(f"B: f {K[0, 0]:.1f}, c ({K[0, 2]:.1f}, {K[1, 2]:.1f}), k1 {dist[0]:+.4f}, k2 {dist[1]:+.4f}")
    Rm, _ = cv2.Rodrigues(rv)
    C = (-Rm.T @ tv.reshape(3, 1)).ravel()
    look = Rm.T @ np.array([0, 0, 1.0])
    print(f"  камера в системе платформы: ({C[0]:+.1f}, {C[1]:+.1f}, {C[2]:+.1f}) мм, в {math.hypot(C[0], C[1]):.0f} мм от оси; "
          f"смотрит ({look[0]:+.2f}, {look[1]:+.2f}, {look[2]:+.2f}) — вниз на {math.degrees(math.asin(-look[2])):.0f}°")
    if not args.no_tilt:
        om = np.degrees(res["om"])
        print(f"  наклон платформы по кадрам: rms ({', '.join(f'{x:.2f}' for x in np.sqrt((om ** 2).mean(0)))})°, "
              f"до {np.abs(om).max():.1f}°")
    print("  медиана невязки по кадрам, px: " + ", ".join(f"{i}:{e:.1f}" for i, e in res["pf"].items()))
    for tof in (150, 210):
        p = reproject(v, np.array([[CUP["dx"], CUP["dy"], -tof]]))[0]
        print(f"  точка посадки при дальномере {tof}: ({p[0]:.0f}, {p[1]:.0f}) px")
    lc = landing_check(fit, res, v)
    if lc:
        print(f"  проверка посадки без модели (крышка под командной (x, y) по парам рядом, {lc['n']} кадров): "
              f"модель − крышка в среднем ({lc['mean'][0]:+.0f}, {lc['mean'][1]:+.0f}) px, разброс ±({lc['std'][0]:.0f}, {lc['std'][1]:.0f})")

    # 4. присоска
    blob = cup_blob(list(imgs.values()))
    cc = cup_check(v, blob, CUP)
    if cc:
        print(f"присоска: центр кончика (0, 0, {CUP['tip']:.0f}) → {cc['tip_px']}; низ круга r {CUP['r']:.0f} → y {cc['ring_low_y']}, "
              f"x {cc['ring_x']}; неподвижное пятно: x {cc['blob_x']}, низ y {cc['blob_low_y']}"
              + (f", эллипс кромки — центр {cc['blob_center']}, полуоси {cc['blob_semi']}; расхождение центра "
                 f"({cc['center_dx_px']:+.0f}, {cc['center_dy_px']:+.0f}) px, низа {cc['low_dy_px']:+.0f} px, "
                 f"полуось {cc['ring_semi_x']} против {cc['blob_semi'][0]}" if "blob_center" in cc else ""))
        if cc.get("tip_by_blob_mm"):
            print(f"  по пятну (круг r {CUP['r']:.0f}) центр кончика был бы в {cc['tip_by_blob_mm']} мм системы платформы "
                  f"(принято ({CUP['dx']:.0f}, {CUP['dy']:.0f}, {CUP['tip']:.0f})) — не подгоняем, только отчёт")
    else:
        print("присоска: неподвижного пятна у верхнего края не нашлось")

    # превью
    pv = d / "fit_preview"
    pv.mkdir(exist_ok=True)
    show = [i for i in (0, 5, 13, 17, 22, 28, 31) if i in byi]
    sel = res["sel"]
    allp = fit.proj(np.r_[v, [h_a] if fit.free_h else [], res["om"].ravel() if fit.tilt else []], res["ids"], sel)
    Fs, Us = fit.F[sel], fit.U[sel]
    for i in show:
        m = Fs == i
        pts = (Us[m], allp[m], fit.is_m[sel][m]) if m.any() else None
        cv2.imwrite(str(pv / f"B_{i:03d}.jpg"), preview(imgs[i], v, byi[i], CUP, blob, pts))
    print(f"превью: {pv} ({', '.join(str(i) for i in show)})")

    # диапазон дальномера в подогнанных кадрах: ближе — модель экстраполирует (у присоски — на ~230 px), пульт там не верит ей
    tr = [byi[i]["tof_mm"] for i in res["ids"] if byi[i].get("tof_mm")]
    tof_range = [round(float(min(tr)), 1), round(float(max(tr)), 1)] if tr else None
    out = {"role": "B", "w": W, "h": H, "K": K.round(3).tolist(), "dist": [round(float(x), 6) for x in dist],
           "rvec": [round(float(x), 6) for x in rv], "tvec": [round(float(x), 3) for x in tv],
           "cup": dict(CUP), "rms_px": round(res["rms"], 2), "n_frames": len(res["ids"]), "n_points": res["n"],
           "t": round(time.time(), 1),
           "note": (f"{d.name}: крышка по A (h_A {h_a:.0f} мм, сдвиг рамы по позам), пары — углы меток и SIFT рисунка; "
                    f"f, cx, cy, k1, k2 + поза" + ("" if args.no_tilt else " + наклон платформы по кадрам")
                    + f"; медиана невязки {res['med']:.1f} px; выброшены кадры {res['dropped']}"),
           "fit": {"h_a": round(h_a, 1), "median_px": round(res["med"], 2), "p90_px": round(res["p90"], 1),
                   "per_frame_median_px": {str(i): round(e, 2) for i, e in res["pf"].items()},
                   "dropped": res["dropped"], "cam_in_platform": [round(float(x), 1) for x in C],
                   "tilt_rms_deg": None if args.no_tilt else [round(float(x), 2) for x in np.degrees(np.sqrt((res["om"] ** 2).mean(0)))],
                   "tof_range": tof_range, "landing_check": lc, "cup_check": cc, "seconds": round(time.time() - t0)}}
    if not args.no_write:
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"записано: {OUT}")
    else:
        print(json.dumps({k: x for k, x in out.items() if k != "fit"}, ensure_ascii=False))
    print(f"за {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
