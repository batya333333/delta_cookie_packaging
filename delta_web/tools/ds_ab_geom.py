"""
Где печенье, найденное камерой A, лежит в кадре B — для проверки и деления разметки B.

B висит на платформе и смотрит на крышку наискось с ~15 см. Платформа дельта-робота не
поворачивается, поэтому B в каждой позе — одна и та же камера, сдвинутая на позу платформы.
A и робот на одной раме; крышка от съёмки к съёмке уезжает только в своей плоскости (рама
качается), поэтому гомография крышки «пиксель A_k → пиксель B_k» в позе k одна на все раскладки.

  1) проекция B относительно платформы P_B (3×4): метки 1–4 крышки, видимые в B, и они же в A
     (мм робота — проекцией A из cameras.json на высоте крышки h); h — по наименьшей ошибке;
  2) гомография крышки в каждой позе: SIFT между пустой крышкой A_k и B_k (L99). A_k сначала
     разворачивается в вид B по P_B, пары берутся только рядом (рисунок крышки повторяется);
     что лучше по меткам — уточнённая или по P_B, — то и берётся;
  3) верх печенья выше крышки на COOKIE_T — параллакс: разность проекций P_B точки на высоте
     крышки и на высоте верха печенья.
Итог — labels_auto/ab_geom.json (ошибки по меткам по позам — там же). Считается сам из
ds_prelabel.py, если файла нет; заново: python3 tools/ds_ab_geom.py
"""
import json, sys, time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from computer_vision.multi_cam import _dlt, _undistort, project  # noqa: E402

P = None                # модуль ds_prelabel (кадры, метки, пути) — задаёт вызывающий: AB.P = ds_prelabel

CAMERAS = ROOT / "cameras.json"
COOKIE_T = 8.0          # мм: верх печенья над крышкой (мм робота; толщина печенья)
H_GRID = np.arange(60.0, 320.0, 5.0)   # где искать высоту крышки в мм проекции A
GATE = 120              # px: пара SIFT A↔B не дальше этого от предсказания по P_B
MIN_INL = 15            # инлаеров меньше — уточнение позы не принимается
W, H = 1920, 1080
SIFT = cv2.SIFT_create(nfeatures=20000)
BF = cv2.BFMatcher()


def load_pa(path: Path = CAMERAS):
    """Проекция камеры A (мм робота x, y, высота → пиксель) из привязки пульта."""
    pj = json.loads(path.read_text(encoding="utf-8"))["maps"]["A"]["proj"]
    return np.array(pj["P"], float), float(pj.get("k1", 0.0))


def plane_inv(PA, h):
    """Пиксель A (без дисторсии) → мм робота на высоте h: 3×3."""
    M = PA[:, [0, 1, 3]].copy()
    M[:, 2] += h * PA[:, 2]
    return np.linalg.inv(M)


def to_robot(pts, PA, k1, h):
    u = _undistort(np.asarray(pts, float).reshape(-1, 2), k1, W, H)
    return cv2.perspectiveTransform(u[None], plane_inv(PA, h))[0]


def rel(xy, p, dz=0.0):
    """Точки крышки (мм робота) → относительно платформы в позе p = (x, y, z)."""
    return np.c_[xy[:, 0] - p[0], xy[:, 1] - p[1], np.full(len(xy), p[2] + dz)]


def poses(ref_dir: Path) -> dict:
    return {m["i"]: (float(m["x"]), float(m["y"]), float(m["z"])) for m in P.meta(ref_dir)}


def lid_moves(lay: str, ks: list):
    """
    Крышка в A одной съёмки: кадры, гомографии «парковка 0 → поза k» по рисунку крышки (SIFT)
    и метки 1–4 парковки в координатах позы 0 (закрытые на 0 берутся с 8).
    """
    imgs = {k: P.imread(P.DATASET / lay / f"A_{k:03d}.jpg") for k in ks}
    found = {kp: P.lid_marks(imgs[kp]) for kp in P.PARK if kp in imgs}
    roi = cv2.dilate(P.lid_roi([m for m in found.values() if m], (H, W)), P.ell(121)) * 255
    f0 = P.feats(imgs[0], roi)
    Hs = {0: np.eye(3)}
    for k in ks:
        if k:
            Hs[k] = P.match_h(f0, P.feats(imgs[k], roi))[0]
    marks = {i: q for i, (_, q) in found.get(0, {}).items()}
    for kp, mk in found.items():
        for i, (_, q) in mk.items():
            if i not in marks and Hs.get(kp) is not None:
                marks[i] = cv2.perspectiveTransform(q[None].astype(np.float64), np.linalg.inv(Hs[kp]))[0]
    return imgs, Hs, marks


def marker_obs(layouts: list, ks: list, log=print) -> tuple:
    """
    Метки 1–4, видимые в B_k, и они же в A_k той же съёмки (найдена в A_k — как есть; закрыта
    роботом — с парковки по крышке): [(раскладка, k, id, углы A, углы B)]; и крышка пустой (L99).
    """
    out, ref_moves = [], None
    for n, lay in enumerate(layouts):
        imgs, Hs, marks = lid_moves(lay, ks)
        if n == 0:
            ref_moves = (imgs, Hs)
        for k in ks:
            pb = P.DATASET / lay / f"B_{k:03d}.jpg"
            if not pb.exists():
                continue
            mb, ma = P.lid_marks(P.imread(pb)), P.lid_marks(imgs[k])
            for i in mb:
                if i in ma:
                    qa = ma[i][1].astype(float)
                elif i in marks and Hs.get(k) is not None:
                    qa = cv2.perspectiveTransform(marks[i][None].astype(np.float64), Hs[k])[0]
                else:
                    continue
                out.append((lay, k, i, qa, mb[i][1].astype(float)))
    log(f"  A→B: меток 1–4 в B с парой в A — {len(out)}")
    return out, ref_moves


def fit_pb(obs, PA, k1, pz, h):
    """P_B по углам меток с отсевом выбросов (перепутанная метка): (P, ошибка меток px [n])."""
    X, U, G = [], [], []
    for g, (_, k, _, qa, qb) in enumerate(obs):
        X.append(rel(to_robot(qa, PA, k1, h), pz[k])); U.append(qb); G += [g] * 4
    X, U, G = np.vstack(X), np.vstack(U), np.array(G)
    keep = np.ones(len(obs), bool)
    Pb = err = None
    for _ in range(6):
        Pb = _dlt(X[keep[G]], U[keep[G]])
        if Pb is None:
            return None, None
        e = np.linalg.norm(project(Pb, 0.0, X, W, H) - U, axis=1)
        e = np.nan_to_num(e, nan=1e6)
        err = np.array([np.median(e[G == g]) for g in range(len(obs))])
        keep = err < max(15.0, 3.0 * float(np.median(err[keep])))
    return Pb, err


def m_pred(geom, k, dz=0.0):
    """Гомография «пиксель A_k (без дисторсии) → B_k» по P_B на высоте крышки + dz."""
    x, y, z = geom["poses"][k]
    T = np.array([[1, 0, -x], [0, 1, -y], [0, 0, z + dz], [0, 0, 1]], float)
    return geom["P_B"] @ T @ plane_inv(geom["P_A"], geom["h"] + dz)


def refine(imgA, imgB, roiA, M0):
    """Уточнить гомографию крышки SIFT-ом рядом с предсказанием: (M, инлаеров)."""
    wa = cv2.warpPerspective(imgA, M0, (W, H))
    wr = cv2.warpPerspective(roiA * 255, M0, (W, H), flags=cv2.INTER_NEAREST)
    top = int(0.22 * H)                                  # верх B — штора и рейки
    wr[:top] = 0
    mb = np.full((H, W), 255, np.uint8); mb[:top] = 0
    ka, da = SIFT.detectAndCompute(cv2.cvtColor(wa, cv2.COLOR_BGR2GRAY), wr)
    kb, db = SIFT.detectAndCompute(cv2.cvtColor(imgB, cv2.COLOR_BGR2GRAY), mb)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return None, 0
    pa = np.float32([p.pt for p in ka]); pb = np.float32([p.pt for p in kb])
    good = []
    for ms in BF.knnMatch(da, db, k=8):
        near = [m for m in ms if np.linalg.norm(pa[m.queryIdx] - pb[m.trainIdx]) < GATE]
        if near and (len(near) == 1 or near[0].distance < 0.85 * near[1].distance):
            good.append(near[0])
    if len(good) < MIN_INL:
        return None, len(good)
    Hr, inl = cv2.findHomography(np.float32([pa[g.queryIdx] for g in good]),
                                 np.float32([pb[g.trainIdx] for g in good]), cv2.RANSAC, 4.0,
                                 maxIters=10000, confidence=0.999)
    if Hr is None or int(inl.sum()) < MIN_INL:
        return None, int(inl.sum()) if inl is not None else 0
    return Hr @ M0, int(inl.sum())


def calibrate(layouts: list, ref: str, log=print) -> dict:
    t0 = time.time()
    PA, k1 = load_pa()
    pz = poses(P.DATASET / ref)
    ks = sorted(pz)
    obs, (imgs_ref, Hs_ref) = marker_obs([ref] + [L for L in layouts if L != ref], ks, log)
    if len(obs) < 6:
        raise RuntimeError(f"меток 1–4, видимых сразу в A и B, всего {len(obs)}")
    best = None
    for h in H_GRID:
        Pb, err = fit_pb(obs, PA, k1, pz, h)
        if Pb is not None and (best is None or np.median(err) < best[0]):
            best = (float(np.median(err)), float(h), Pb, err)
    _, h, Pb, err = best
    geom = {"P_A": PA, "k1_A": k1, "h": h, "t": COOKIE_T, "P_B": Pb, "poses": pz, "M": {}, "check": {}}
    roiA = cv2.dilate(P.lid_roi([P.lid_marks(imgs_ref[kp]) for kp in P.PARK], (H, W)), P.ell(61))
    for k in ks:
        M0 = m_pred(geom, k)
        imgB = P.imread(P.DATASET / ref / f"B_{k:03d}.jpg")
        # крышка рядом с платформой в A_k часто под роботом — пробуем и кадр парковки, сдвинутый в позу k
        M, n = refine(imgs_ref[k], imgB, roiA, M0)
        if k and Hs_ref.get(k) is not None:
            Mp, n_p = refine(imgs_ref[0], imgB, roiA, M0 @ Hs_ref[k])
            if Mp is not None and n_p > n:
                M, n = Mp @ np.linalg.inv(Hs_ref[k]), n_p
        ob = [o for o in obs if o[1] == k]

        def e_of(Mx):
            if Mx is None or not ob:
                return None
            return round(float(np.median([np.median(np.linalg.norm(
                cv2.perspectiveTransform(_undistort(o[3], k1, W, H)[None], Mx)[0] - o[4], axis=1)) for o in ob])), 1)
        e0, e1 = e_of(M0), e_of(M)
        use = M if M is not None and (e1 is None or e0 is None or e1 <= e0 + 2.0) else M0
        geom["M"][k] = use
        geom["check"][k] = {"inliers": n, "marks": len(ob), "err_pred_px": e0, "err_sift_px": e1,
                            "used": "sift" if use is M else "P_B"}
        log(f"  A→B поза {k}: SIFT инлаеров {n}, ошибка по меткам {e0} → {e1} px, взята {geom['check'][k]['used']}")
    geom["fit"] = {"marks": len(obs), "median_err_px": round(best[0], 1), "h": h,
                   "dropped": int((err >= max(15.0, 3.0 * float(np.median(err)))).sum()),
                   "seconds": round(time.time() - t0)}
    log(f"  A→B: высота крышки h = {h:.0f} мм (по проекции A), меток {len(obs)}, ошибка P_B {best[0]:.1f} px")
    return geom


def save(geom: dict, path: Path):
    js = {k: v for k, v in geom.items() if k not in ("P_A", "P_B", "M", "poses")}
    js.update({"P_A": geom["P_A"].tolist(), "P_B": geom["P_B"].tolist(),
               "M": {str(k): v.tolist() for k, v in geom["M"].items()},
               "poses": {str(k): v for k, v in geom["poses"].items()}})
    path.write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")


def load(path: Path):
    if not path.exists():
        return None
    js = json.loads(path.read_text(encoding="utf-8"))
    g = dict(js)
    g["P_A"], g["P_B"] = np.array(js["P_A"], float), np.array(js["P_B"], float)
    g["M"] = {int(k): np.array(v, float) for k, v in js["M"].items()}
    g["poses"] = {int(k): tuple(v) for k, v in js["poses"].items()}
    g["check"] = {int(k): v for k, v in js["check"].items()}
    return g


def project_quad(geom: dict, k: int, quad, n: int = 12):
    """
    Повёрнутая рамка печенья из A_k (4 угла) → многоугольник верха печенья в B_k (n точек на
    сторону) или None (за камерой B / далеко за кадром). Гомография крышки + параллакс верха.
    """
    if k not in geom["M"]:
        return None
    q = np.asarray(quad, float).reshape(4, 2)
    a = np.vstack([q[i] + (q[(i + 1) % 4] - q[i]) * f for i in range(4) for f in np.linspace(0, 1, n, endpoint=False)])
    a = _undistort(a, geom["k1_A"], W, H)
    u = cv2.perspectiveTransform(a[None], geom["M"][k])[0]
    p = geom["poses"][k]
    lo = rel(cv2.perspectiveTransform(a[None], plane_inv(geom["P_A"], geom["h"]))[0], p)
    hi = rel(cv2.perspectiveTransform(a[None], plane_inv(geom["P_A"], geom["h"] + geom["t"]))[0], p, geom["t"])
    for X in (lo, hi):                                              # обе точки — перед камерой B
        d = np.c_[X, np.ones(len(X))] @ geom["P_B"].T
        if not (np.all(d[:, 2] > 0) or np.all(d[:, 2] < 0)):
            return None
    u = u + (project(geom["P_B"], 0.0, hi, W, H) - project(geom["P_B"], 0.0, lo, W, H))
    if not np.all(np.isfinite(u)) or np.abs(u).max() > 8 * W:
        return None
    return u.astype(np.float32)


def main():
    global P
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ds_prelabel
    P = ds_prelabel
    ap = argparse.ArgumentParser(description="геометрия A → B для авторазметки (labels_auto/ab_geom.json)")
    ap.add_argument("--root", default=str(P.DATASET))
    ap.add_argument("--ref", default=P.EMPTY)
    args = ap.parse_args()
    P.DATASET = Path(args.root)
    ref_meta = P.meta(P.DATASET / args.ref)
    lays = sorted(p.name for p in P.DATASET.glob("L[0-9][0-9]") if p.is_dir() and p.name not in P.SKIP
                  and P.same_poses(P.meta(p), ref_meta))
    geom = calibrate(lays, args.ref)
    out = P.DATASET / "labels_auto" / "ab_geom.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    save(geom, out)
    print(f"готово: {out}")


if __name__ == "__main__":
    main()
