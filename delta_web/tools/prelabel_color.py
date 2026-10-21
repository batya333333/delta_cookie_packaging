"""
Авторазметка печенья «по цвету»: попиксельный классификатор печенье / не печенье.

Отличие от ds_prelabel.py (разность с пустой крышкой): разность здесь нужна только как
учитель — откуда брать примеры. Сегментирует каждый кадр сам классификатор, поэтому
печенье находится и там, где разность слабая (печенье на рисунке похожего цвета,
перевёрнутое, жирные пятна рядом).

Камера A (неподвижная, над крышкой):
  1) совмещение: каждый кадр → опорный L99/A_000 по рисунку крышки (SIFT, сдвиг <= 45 px —
     рисунок повторяется, дальние пары ложные; RANSAC-гомография), затем SIFT по «чистой
     крышке» и уточнение ECC (рама качается, крышка в кадре уезжает до ~30 px, робот в кадре
     стоит на месте);
  2) «чистая крышка» в опорных координатах: медиана по 13 раскладкам для каждой позы
     (печенье уходит), затем в каждом пикселе — позы, медианы которых совпадают (крышка
     одна, робот в разных позах разный). Нужна для яркости, ECC и учителя;
  3) учитель: положительные пиксели — сильная разность Lnn/k одновременно с чистой крышкой,
     с L99/k как снят и с L99/k, совмещённым по крышке (гистерезис ΔE 28/14, цвет печенья,
     кромка 2 px срезана); отрицательные — все пиксели L99 в ROI (крышка, робот, пол у
     края; половина — из жёлто-оранжевого рисунка) и пиксели Lnn/k без разности (ΔE < 8)
     дальше 9 px от печенья;
  4) признаки пикселя (17): Lab при σ 1/4/10 px; max/min яркости в круге r 8/16 px (у
     печенья рядом нет белого фона, у рисунка есть); min/max желтизны b; разброс яркости
     σ 4/10 и градиент (тиснение, кромка). Классификатор — MLP 17→64→64→1 (torch, CPU),
     второй круг с трудным фоном (где первый ошибся: кабели, рисунок);
  5) вероятность в каждой из 9 поз → в опорные координаты → в пикселе среднее трёх
     наибольших (печенье, закрытое штангами парковки или платформой в части поз,
     остаётся; ложное на кабелях — в одной-двух позах, не повторяется) — амодальная карта;
  6) гистерезис 0.65/0.45 → закрыть, залить дыры, открыть → куски >= 700 px² (обломки
     тоже, класс 0); кусок > 1.35 типичного или рыхлый делится: эрозией (перемычка), иначе
     k-средних + водораздел по тёмному шву между печеньями;
  7) кусок переносится в позу k гомографией, рамка — амодальная (весь кусок). Видимость —
     доля ядра куска, где в позе k печенье похоже на себя (оттенок, насыщенность — тень
     допускается) и (классификатор видит печенье или кадр отличается от L99/k как снят:
     робот в позе k там же, закрытый пиксель в обоих одинаков). < 0.5 — рамки нет.
Камера B (на платформе): свой классификатор (признаки на кадре ×0.4) с учителем «разность
с L99/B_k, совмещённым по крышке»; каждая поза размечается сама — видимая в кадре часть,
обрезки у края кадра уже 40 px не размечаются; слипшиеся делятся только эрозией.

Выход:
  dataset/top_20261006/alt_color/labels/<Lnn>/{A,B}_<k>.txt   YOLO xywh, класс 0
  dataset/top_20261006/alt_color/boxes.json                  {"Lnn": {"A_k": [[x1,y1,x2,y2,видимость], ...],
                                                                       "B_k": [[x1,y1,x2,y2,ср. вероятность], ...]}}
  dataset/top_20261006/alt_color/preview/<Lnn>/{A,B}_<k>.jpg рамки на кадре
  dataset/top_20261006/alt_color/summary.json             счёт по раскладкам, пороги, флаги

  python3 tools/prelabel_color.py --cams A B          # L01–L12, обе камеры (~15 мин без кэша)
  python3 tools/prelabel_color.py L03 --cache DIR     # кэш совмещений, моделей, вероятностей
"""
import argparse, json, pickle, sys, time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from computer_vision.multi_cam import find_aruco  # noqa: E402  (только чтение)

DATASET = ROOT / "dataset" / "top_20261006"
OUT = DATASET / "alt_color"
EMPTY = "L99"
LAYOUTS = [f"L{i:02d}" for i in range(1, 13)]
POSES = list(range(9))
PARK = (0, 8)
W, H = 1920, 1080

# ── пороги ──
MAX_SHIFT = 45          # px: крышка между кадрами уезжает до ~30 px; дальше — ложные пары (рисунок повторяется)
RANSAC_PX = 2.0
ROI_GROW = 70           # px: крышка + поле на свисающее печенье
ROB_DE = 16.0           # ΔE: L99/k против чистой крышки — робот/тень (маска для ECC и яркости)
POS_DE_HI, POS_DE_LO = 28.0, 14.0   # ΔE учителя: зерно / рост
NEG_DE = 8.0            # ΔE: ниже — фон в кадре с печеньем
NEG_GAP = 9             # px: отступ отрицательных от положительных
POS_ERODE = 2           # px: положительные — без самой кромки
P_HI, P_LO = 0.65, 0.45 # вероятность (слитая по позам): зерно / рост
MIN_AREA = 700          # px² (A, полное разрешение): меньше — не обломок, а мусор
VIS_MIN = 0.5           # амодальная рамка в позе, если видно >= 50 % куска
TOL = 2                 # px: ΔE до ближайшего пикселя в окне ±TOL (дрожание, JPEG)
SPLIT_AREA_K = 1.35     # кусок больше 1.35 типичного печенья — пробуем делить
SPLIT_SOLID = 0.85      # или рыхлый (площадь / выпуклая оболочка)
VIS_HUE, VIS_CHROMA = 25.0, 0.3   # видимость: оттенок ±25° и насыщенность >= 0.3 от эталона печенья
VIS_DE = 8.0            # ΔE: пиксель печенья в позе k отличается от L99/k как снят — виден (робот: медиана ~2)

SIFT = cv2.SIFT_create(nfeatures=10000)
BF = cv2.BFMatcher()


def ell(k):
    k = int(k) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def imread(L, cam, k):
    p = DATASET / L / f"{cam}_{k:03d}.jpg"
    im = cv2.imread(str(p))
    if im is None:
        raise SystemExit(f"нет кадра {p}")
    return im


def lab(img):
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def delta_e(a_lab, b_lab, tol=TOL):
    """ΔE каждого пикселя a до ближайшего по цвету пикселя b в окне ±tol."""
    h, w = a_lab.shape[:2]
    bp = cv2.copyMakeBorder(b_lab, tol, tol, tol, tol, cv2.BORDER_REPLICATE)
    best = None
    for dy in range(-tol, tol + 1):
        for dx in range(-tol, tol + 1):
            s = bp[tol + dy: tol + dy + h, tol + dx: tol + dx + w]
            d = np.sqrt(((a_lab - s) ** 2).sum(2))
            best = d if best is None else np.minimum(best, d)
    return best


def fill_holes(m):
    h, w = m.shape
    inv = (m == 0).astype(np.uint8)
    ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(inv, ff, (0, 0), 0)
    return ((m > 0) | (inv > 0)).astype(np.uint8)


def warp(img, Hm, inter=cv2.INTER_LINEAR, border=0):
    return cv2.warpPerspective(img, Hm, (W, H), flags=inter, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


# ═══════════════════════════════════════════════════════════════════════
# 1. СОВМЕЩЕНИЕ ПО КРЫШКЕ
# ═══════════════════════════════════════════════════════════════════════

def sift_h(img, ref_kd, mask=None):
    """Гомография кадр → опорный по SIFT; пары со сдвигом > MAX_SHIFT отброшены. (H, инлаеры)."""
    kR, dR = ref_kd
    kF, dF = SIFT.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mask)
    if dF is None or len(kF) < 10:
        return None, 0
    good = [p[0] for p in BF.knnMatch(dF, dR, k=2) if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    P = np.float32([kF[g.queryIdx].pt for g in good]); Q = np.float32([kR[g.trainIdx].pt for g in good])
    near = np.linalg.norm(Q - P, axis=1) < MAX_SHIFT
    P, Q = P[near], Q[near]
    if len(P) < 20:
        return None, len(P)
    Hm, inl = cv2.findHomography(P, Q, cv2.RANSAC, RANSAC_PX, maxIters=10000, confidence=0.999)
    if Hm is None:
        return None, 0
    return Hm, int(inl.sum())


def ecc_refine(Hm, img, clean, roi_ref, bad=None):
    """
    Уточнение гомографии кадр → опорный по всей крышке (ECC на половинном размере).
    Шаблон — чистая крышка (без робота); в кадре маскируются робот/печенье (bad).
    """
    s = 0.5
    S = np.diag([s, s, 1.0]); Si = np.diag([1 / s, 1 / s, 1.0])
    tg = cv2.GaussianBlur(cv2.cvtColor(np.clip(clean, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    ig = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    tg = cv2.resize(tg, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
    ig = cv2.resize(ig, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
    Hinv = np.linalg.inv(Hm)                              # опорный → кадр (так считает ECC)
    roi_f = warp(roi_ref, Hinv, cv2.INTER_NEAREST)
    m = roi_f.copy()
    if bad is not None:
        m[bad > 0] = 0
    m = cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    w0 = (S @ Hinv @ Si).astype(np.float32)
    w0 /= w0[2, 2]
    try:
        _, w1 = cv2.findTransformECC(tg, ig, w0, cv2.MOTION_HOMOGRAPHY,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), m, 5)
    except cv2.error:
        return Hm, False
    Hn = np.linalg.inv(Si @ w1.astype(np.float64) @ S)
    Hn /= Hn[2, 2]
    # защита: уточнение не должно уводить дальше 6 px от SIFT по углам крышки
    ys, xs = np.nonzero(roi_ref)
    corners = np.float32([[xs.min(), ys.min()], [xs.max(), ys.min()], [xs.max(), ys.max()], [xs.min(), ys.max()]])
    d = np.abs(cv2.perspectiveTransform(corners[None], np.linalg.inv(Hn))[0]
               - cv2.perspectiveTransform(corners[None], Hinv)[0]).max()
    return (Hn, True) if d < 6 else (Hm, False)



def gain_fit(img, ref, mask):
    """Яркость/баланс белого (Brio): на канал img ≈ g·ref, g — медиана отношений по фону."""
    sel = mask > 0
    a = img[sel].astype(np.float32); b = ref[sel].astype(np.float32)
    ok = (b > 20).all(1) & (a > 5).all(1)
    if ok.sum() < 1000:
        return np.ones(3, np.float32)
    return np.median(a[ok] / b[ok], axis=0).astype(np.float32)


def lid_polygon(clean, marks):
    """
    Крышка в опорных координатах: светлая область вокруг меток 1–4 (пол тёмный).
    Возвращает маску 0/1 крышки, маску ROI (крышка + ROI_GROW) и порог яркости.
    """
    pts = np.vstack(list(marks.values())).astype(np.float32)
    hull = cv2.convexHull(pts).astype(np.int32)
    seed = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(seed, hull, 1)
    g = cv2.GaussianBlur(cv2.cvtColor(np.clip(clean, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (0, 0), 3)
    big = cv2.dilate(seed, ell(301))
    inside = np.median(g[seed > 0])
    floor = g[(big > 0) & (seed == 0) & (g < inside - 40)]
    thr = 0.5 * (inside + (np.median(floor) if floor.size else inside - 80))
    m = ((g > thr) & (big > 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ell(15))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    hit = np.bincount(lb[seed > 0], minlength=n); hit[0] = 0
    m = (lb == int(hit.argmax())).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull2 = cv2.convexHull(max(cs, key=cv2.contourArea))
    lid = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(lid, hull2, 1)
    lid |= seed
    roi = cv2.dilate(lid, ell(2 * ROI_GROW + 1))
    return lid, roi, float(thr)


AGREE_DE = 10.0         # ΔE: медианы двух поз «видят одно и то же» (крышку)
POSE_CLASSES = [(0, 8)] + [(k,) for k in range(1, 8)]   # парковки 0 и 8 — одна поза


def pose_medians(Hs, sl, layouts, gains=None):
    """
    Медиана по раскладкам кадров каждой позы в опорных координатах (вырез sl): печенье
    в разных раскладках в разных местах — медиана его убирает; робот остаётся.
    """
    y0, y1, x0, x1 = sl
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    out = []
    for cls in POSE_CLASSES:
        st = []
        for L in layouts:
            for k in cls:
                img = imread(L, "A", k).astype(np.float32)
                if gains is not None:
                    img = img / gains[(L, k)]
                st.append(cv2.warpPerspective(img, T @ Hs[(L, k)], (x1 - x0, y1 - y0),
                                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        out.append(np.median(np.stack(st), axis=0).astype(np.float32))
    return out


def clean_from_medians(meds):
    """
    Чистая крышка: в каждом пикселе берутся позы, медианы которых совпадают между собой
    (крышка одна и та же, а робот в разных позах разный). Возвращает (крышка BGR,
    маска «поза c видит крышку» [8, h, w], число согласных поз).
    """
    labs = [cv2.GaussianBlur(lab(m), (0, 0), 1.5) for m in meds]
    n = len(labs)
    agree = np.zeros((n, n) + labs[0].shape[:2], bool)
    for i in range(n):
        agree[i, i] = True
        for j in range(i + 1, n):
            a = np.sqrt(((labs[i] - labs[j]) ** 2).sum(2)) < AGREE_DE
            agree[i, j] = agree[j, i] = a
    score = agree.sum(1).astype(np.float32)               # [n, h, w]
    # при равенстве — светлее и цветнее (крышка белая/цветная, штанги серые)
    for i in range(n):
        Lc, ac, bc = labs[i][..., 0], labs[i][..., 1], labs[i][..., 2]
        score[i] += 0.01 * Lc / 100 + 0.01 * np.minimum(np.hypot(ac, bc), 50) / 50
    best = score.argmax(0)
    member = np.take_along_axis(agree, best[None, None], 0)[0]   # [n, h, w]: согласна с лучшей
    st = np.stack(meds)                                      # [n, h, w, 3]
    w = member[..., None].astype(np.float32)
    clean = (st * w).sum(0) / np.maximum(w.sum(0), 1)
    return clean.astype(np.float32), member, member.sum(0)


def stage_align(log):
    """Совмещение всех кадров A с опорным, чистая крышка, маски робота по позам."""
    R = imread(EMPTY, "A", 0)
    mk = {i: np.float32(m["corners"]) for i, m in find_aruco(R).items() if i in (1, 2, 3, 4)}
    hull = cv2.convexHull(np.vstack(list(mk.values()))).astype(np.int32)
    seed = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(seed, hull, 1)
    roi0 = cv2.dilate(seed, ell(81))
    big = cv2.dilate(seed, ell(2 * (ROI_GROW + 120) + 1))
    ys, xs = np.nonzero(big)
    sl = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
    y0, y1, x0, x1 = sl
    allL = [EMPTY] + LAYOUTS
    frames = [(L, k) for L in allL for k in POSES]

    def sift_all(ref_img, ref_mask):
        kd = SIFT.detectAndCompute(cv2.cvtColor(np.clip(ref_img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY),
                                   ref_mask)
        Hs, inl = {}, {}
        for L, k in frames:
            if ref_mask is roi0 and (L, k) == (EMPTY, 0):
                Hs[(L, k)], inl[(L, k)] = np.eye(3), 9999
                continue
            Hm, n = sift_h(imread(L, "A", k), kd)
            if Hm is None:
                raise SystemExit(f"{L}/A_{k}: крышка не совместилась (SIFT, {n} пар)")
            Hs[(L, k)], inl[(L, k)] = Hm, n
        return Hs, inl

    def gains_for(Hs, clean_full, rob=None):
        g = {}
        for L, k in frames:
            img = imread(L, "A", k)
            Hi = np.linalg.inv(Hs[(L, k)])
            ck = warp(clean_full, Hi)
            m = warp(seed, Hi, cv2.INTER_NEAREST)
            if rob is not None:
                m &= 1 - rob[k]
            g[(L, k)] = gain_fit(img, ck, m)
        return g

    def build(Hs, gains):
        meds = pose_medians(Hs, sl, allL, gains)
        clean_c, member, nagree = clean_from_medians(meds)
        clean = np.zeros((H, W, 3), np.float32); clean[y0:y1, x0:x1] = clean_c
        na = np.zeros((H, W), np.uint8); na[y0:y1, x0:x1] = nagree
        return clean, na, meds

    def robot_masks(Hs, clean, gains):
        rob = {}
        for k in POSES:
            img = imread(EMPTY, "A", k).astype(np.float32) / gains[(EMPTY, k)]
            Hi = np.linalg.inv(Hs[(EMPTY, k)])
            ck = warp(clean, Hi)
            v = warp(big, Hi, cv2.INTER_NEAREST)
            de = delta_e(lab(img), lab(ck))
            m = ((de > ROB_DE) | (v == 0)).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ell(5))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(15))
            rob[k] = cv2.dilate(m, ell(7))
        return rob

    t = time.time()
    Hs, inl = sift_all(R, roi0)
    log(f"SIFT по L99/A_000: инлаеров min {min(inl.values())}, медиана {int(np.median(list(inl.values())))}"
        f"  ({time.time() - t:.0f} c)")
    ones = {f: np.ones(3, np.float32) for f in frames}
    clean, na, _ = build(Hs, ones)
    gains = gains_for(Hs, clean)
    clean, na, _ = build(Hs, gains)
    # второй проход: SIFT по чистой крышке (на ней нет штанг) + ECC
    lid0 = cv2.dilate(seed, ell(41)) & (na >= 2).astype(np.uint8)
    Hs, inl = sift_all(clean, lid0)
    log(f"SIFT по чистой крышке: инлаеров min {min(inl.values())}, медиана {int(np.median(list(inl.values())))}")
    rob = robot_masks(Hs, clean, gains)
    nref = 0
    for (L, k) in frames:
        Hn, ok = ecc_refine(Hs[(L, k)], imread(L, "A", k), clean, lid0, bad=rob[k])
        Hs[(L, k)] = Hn; nref += ok
    log(f"ECC уточнил {nref} из {len(frames)}")
    gains = gains_for(Hs, clean, rob)
    clean, na, meds = build(Hs, gains)
    rob = robot_masks(Hs, clean, gains)
    lid, roi, thr = lid_polygon(clean, mk)
    log(f"крышка: {int(lid.sum())} px², порог яркости {thr:.0f}; пикселей крышки, где согласны < 2 поз: "
        f"{int(((na < 2) & (lid > 0)).sum())}")
    return {"H": Hs, "inl": inl, "gain": gains, "clean": clean, "nagree": na, "rob": rob, "lid": lid,
            "roi": roi, "marks": mk, "sl": sl}


# ═══════════════════════════════════════════════════════════════════════
# 2. УЧИТЕЛЬ, ПРИЗНАКИ, КЛАССИФИКАТОР
# ═══════════════════════════════════════════════════════════════════════

FEAT_NAMES = ["L1", "a1", "b1", "L4", "a4", "b4", "L10", "a10", "b10",
              "Lmax8", "Lmax16", "Lmin8", "bmin8", "bmax8", "Lstd4", "Lstd10", "grad4"]


def features(img):
    """
    Признаки пикселя (вырез кадра, BGR float32 с поправленной яркостью) → [h, w, 17]:
    Lab в трёх масштабах (σ 1, 4, 10 px); max/min яркости в круге r 8/16 px — у печенья
    рядом нет белого фона, у рисунка крышки есть; min/max желтизны b; разброс яркости и
    градиент (тиснение, кромка).
    """
    lb = lab(img)
    g1 = cv2.GaussianBlur(lb, (0, 0), 1.0)
    g4 = cv2.GaussianBlur(lb, (0, 0), 4.0)
    g10 = cv2.GaussianBlur(lb, (0, 0), 10.0)
    L1 = np.ascontiguousarray(g1[..., 0]); b1 = np.ascontiguousarray(g1[..., 2])
    f = [g1, g4, g10,
         cv2.dilate(L1, ell(17))[..., None], cv2.dilate(L1, ell(33))[..., None], cv2.erode(L1, ell(17))[..., None],
         cv2.erode(b1, ell(17))[..., None], cv2.dilate(b1, ell(17))[..., None]]
    for s in (4.0, 10.0):
        m = cv2.GaussianBlur(L1, (0, 0), s); q = cv2.GaussianBlur(L1 * L1, (0, 0), s)
        f.append(np.sqrt(np.maximum(q - m * m, 0))[..., None])
    gx = cv2.Sobel(L1, cv2.CV_32F, 1, 0); gy = cv2.Sobel(L1, cv2.CV_32F, 0, 1)
    f.append(cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 4.0)[..., None])
    return np.concatenate(f, 2).astype(np.float32)


def bbox_of(m, pad=0):
    ys, xs = np.nonzero(m)
    return (max(int(ys.min()) - pad, 0), min(int(ys.max()) + 1 + pad, H),
            max(int(xs.min()) - pad, 0), min(int(xs.max()) + 1 + pad, W))


def frame_ctx(A, L, k):
    """Кадр с поправленной яркостью, чистая крышка и ROI в его координатах, вырез."""
    img = imread(L, "A", k).astype(np.float32) / A["gain"][(L, k)]
    Hi = np.linalg.inv(A["H"][(L, k)])
    roi = warp(A["roi"], Hi, cv2.INTER_NEAREST)
    sl = bbox_of(roi, pad=40)
    return img, Hi, roi, sl


def teacher(A, L, k):
    """
    Учитель для Lnn/k: (положительные 0/1, отрицательные 0/1, ΔE) в координатах кадра.
    ΔE — минимум из разностей с чистой крышкой (совмещённой), с L99/k как снят (робот на
    месте) и с L99/k, совмещённым по крышке: печенье отличается от всех трёх, робот и
    крышка — хотя бы от одного нет (чистая крышка в центре, где платформа бывает чаще всего,
    не идеальна — её подстраховывают два других).
    """
    img, Hi, roi, (y0, y1, x0, x1) = frame_ctx(A, L, k)
    s = (slice(y0, y1), slice(x0, x1))
    ck = warp(A["clean"], Hi)[s]
    e99 = imread(EMPTY, "A", k).astype(np.float32) / A["gain"][(EMPTY, k)]
    raw = e99[s]                                              # робот на месте, крышка сдвинута
    al = warp(e99, Hi @ A["H"][(EMPTY, k)])[s]                # крышка на месте, робот сдвинут
    li = lab(img[s])
    de = np.minimum(np.minimum(delta_e(li, lab(ck)), delta_e(li, lab(raw))), delta_e(li, lab(al)))
    r = roi[s] > 0
    de[~r] = 0
    lo = cv2.morphologyEx(((de > POS_DE_LO) & r).astype(np.uint8), cv2.MORPH_OPEN, ell(7))
    n, lb, st, _ = cv2.connectedComponentsWithStats(lo, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lb[(de > POS_DE_HI) & (lo > 0)])] = True
    keep[0] = False
    for i in range(1, n):
        if keep[i]:
            sel = lb == i
            Lm, am, bm = (float(v) for v in li[sel].mean(0))
            # цвет печенья: светло-коричневый (кабели, тени, штанги — нет)
            if st[i, cv2.CC_STAT_AREA] < 400 or not (30 <= Lm <= 88 and bm >= 14 and am >= -2):
                keep[i] = False
    pos = fill_holes(keep[lb].astype(np.uint8))
    pos_core = cv2.erode(pos, ell(2 * POS_ERODE + 1))
    far = cv2.dilate(pos, ell(2 * NEG_GAP + 1)) == 0
    neg = ((de < NEG_DE) & r & far).astype(np.uint8)
    full = lambda m: _paste(m, (y0, y1, x0, x1))
    return full(pos_core), full(neg), full(pos)


def _paste(m, sl):
    y0, y1, x0, x1 = sl
    out = np.zeros((H, W), m.dtype); out[y0:y1, x0:x1] = m
    return out


def sample_idx(mask, n, rng, prefer=None):
    """Случайные пиксели маски; prefer — половина выборки из «трудных» (жёлтый рисунок)."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return idx
    if prefer is not None:
        hard = np.flatnonzero(mask & prefer)
        a = rng.choice(idx, min(n // 2, idx.size), replace=False)
        b = rng.choice(hard, min(n - a.size, hard.size), replace=False) if hard.size else hard
        return np.concatenate([a, b])
    return rng.choice(idx, min(n, idx.size), replace=False)


def stage_samples(A, log, n_pos=8000, n_neg=8000, n_empty=40000, seed=0):
    """Обучающие пиксели: признаки X, метки y, раскладка (для проверки на отложенных)."""
    rng = np.random.default_rng(seed)
    X, y, grp = [], [], []
    stats = {}
    for L in [EMPTY] + LAYOUTS:
        for k in POSES:
            img, Hi, roi, (y0, y1, x0, x1) = frame_ctx(A, L, k)
            F = features(img[y0:y1, x0:x1])
            if L == EMPTY:
                neg = roi[y0:y1, x0:x1] > 0
                yellow = F[..., 2] > 25                       # жёлтое/оранжевое на крышке — трудные
                ni = sample_idx(neg, n_empty, rng, yellow)
                pi = np.array([], int)
            else:
                pos, neg, posfull = teacher(A, L, k)
                pos, neg = pos[y0:y1, x0:x1] > 0, neg[y0:y1, x0:x1] > 0
                yellow = F[..., 2] > 25
                pi = sample_idx(pos, n_pos, rng)
                ni = sample_idx(neg, n_neg, rng, yellow)
                stats[(L, k)] = int(posfull.sum())
            Ff = F.reshape(-1, F.shape[2])
            X += [Ff[pi], Ff[ni]]
            y += [np.ones(pi.size, np.float32), np.zeros(ni.size, np.float32)]
            grp += [np.full(pi.size + ni.size, (LAYOUTS + [EMPTY]).index(L), np.int16)]
    X = np.concatenate(X); y = np.concatenate(y); grp = np.concatenate(grp)
    log(f"выборка: {int(y.sum())} печенье, {int((1 - y).sum())} фон")
    return X, y, grp, stats


class MLP:
    """Маленький MLP 17→64→64→1 (torch, CPU): попиксельная вероятность печенья."""

    def __init__(self, nin, seed=0):
        import torch
        torch.manual_seed(seed)
        self.torch = torch
        self.net = torch.nn.Sequential(torch.nn.Linear(nin, 64), torch.nn.ReLU(),
                                       torch.nn.Linear(64, 64), torch.nn.ReLU(),
                                       torch.nn.Linear(64, 1))
        self.mu = np.zeros(nin, np.float32); self.sd = np.ones(nin, np.float32)

    def fit(self, X, y, epochs=8, bs=8192, lr=3e-3, log=print):
        torch = self.torch
        self.mu = X.mean(0); self.sd = X.std(0) + 1e-6
        Xt = torch.from_numpy((X - self.mu) / self.sd); yt = torch.from_numpy(y)
        w_pos = float((1 - y).sum() / max(y.sum(), 1))     # баланс классов
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(y) + bs - 1) // bs))
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w_pos))
        self.net.train()
        for ep in range(epochs):
            perm = torch.randperm(len(y)); tot = 0.0
            for i in range(0, len(y), bs):
                b = perm[i:i + bs]
                opt.zero_grad()
                loss = lossf(self.net(Xt[b])[:, 0], yt[b])
                loss.backward(); opt.step(); sched.step()
                tot += float(loss) * len(b)
            log(f"  эпоха {ep + 1}: потери {tot / len(y):.4f}")
        self.net.eval()
        return self

    def predict(self, X, bs=1 << 18):
        torch = self.torch
        out = np.empty(len(X), np.float32)
        with torch.no_grad():
            for i in range(0, len(X), bs):
                xb = torch.from_numpy((X[i:i + bs] - self.mu) / self.sd)
                out[i:i + bs] = torch.sigmoid(self.net(xb)[:, 0]).numpy()
        return out

    def prob_map(self, F):
        h, w, c = F.shape
        return self.predict(F.reshape(-1, c)).reshape(h, w)

    def state(self):
        return {"net": {k: v.numpy() for k, v in self.net.state_dict().items()}, "mu": self.mu, "sd": self.sd}


def hard_negatives(A, model, n_per=4000, thr=0.3, seed=1):
    """Второй круг: фон, на котором классификатор ошибается (кабели, рисунок) — в выборку ещё раз."""
    rng = np.random.default_rng(seed)
    X = []
    for L in [EMPTY] + LAYOUTS:
        for k in POSES:
            img, Hi, roi, (y0, y1, x0, x1) = frame_ctx(A, L, k)
            F = features(img[y0:y1, x0:x1])
            if L == EMPTY:
                neg = roi[y0:y1, x0:x1] > 0
            else:
                neg = teacher(A, L, k)[1][y0:y1, x0:x1] > 0
            p = model.prob_map(F)
            idx = np.flatnonzero(neg & (p > thr))
            if idx.size:
                X.append(F.reshape(-1, F.shape[2])[rng.choice(idx, min(n_per, idx.size), replace=False)])
    return np.concatenate(X) if X else np.zeros((0, len(FEAT_NAMES)), np.float32)


# ═══════════════════════════════════════════════════════════════════════
# 3. ВЕРОЯТНОСТИ ПО ПОЗАМ → КАРТА РАСКЛАДКИ → КУСКИ
# ═══════════════════════════════════════════════════════════════════════

def frame_prob(A, model, L, k):
    """Вероятность печенья в кадре L/A_k (координаты кадра, float16, вне ROI 0)."""
    img, Hi, roi, (y0, y1, x0, x1) = frame_ctx(A, L, k)
    p = np.zeros((H, W), np.float16)
    p[y0:y1, x0:x1] = model.prob_map(features(img[y0:y1, x0:x1])) * (roi[y0:y1, x0:x1] > 0)
    return p


TOP_K = 3               # слияние поз: среднее трёх наибольших вероятностей пикселя из 9 поз


def fuse(A, L, probs):
    """
    Карта раскладки в опорных координатах: в каждом пикселе — среднее TOP_K наибольших
    вероятностей по 9 позам. Печенье, закрытое роботом в части поз (штанги парковки,
    платформа), остаётся; ложное срабатывание на роботе (кабели) — в одной-двух позах
    и в одном месте крышки не повторяется. Маски робота тут не нужны (платформа белая,
    как фон крышки, — маска по разности в ней дырявая).
    Возвращает (карта, сколько поз видят пиксель печеньем >= 0.5).
    """
    st = np.zeros((len(POSES), H, W), np.float16)
    for k in POSES:
        st[k] = warp(probs[k].astype(np.float32), A["H"][(L, k)])
    srt = np.sort(st, axis=0)
    P = srt[-TOP_K:].astype(np.float32).mean(0)
    nvote = (st >= 0.5).sum(0).astype(np.uint8)
    return P * (A["roi"] > 0), nvote


def layout_mask(P):
    """Маска печенья по слитой карте: гистерезис, закрыть тиснение, залить дыры, снять мелочь."""
    grow = (P >= P_LO).astype(np.uint8)
    n, lb = cv2.connectedComponents(grow, connectivity=8)
    keep = np.zeros(n, bool); keep[np.unique(lb[P >= P_HI])] = True; keep[0] = False
    m = keep[lb].astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(7))
    m = fill_holes(m)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ell(9))
    return m


def solidity(sub):
    cs, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return 0.0
    pts = np.vstack([c.reshape(-1, 2) for c in cs])
    return float(sub.sum()) / max(cv2.contourArea(cv2.convexHull(pts)), 1.0)


def rect_of(sub):
    ys, xs = np.nonzero(sub)
    return cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))


def erosion_split(comp, min_frac=0.12):
    """Слипшиеся с перемычкой: порог карты расстояний растёт, пока не будет >= 2 крупных ядер."""
    pad = 3
    c = cv2.copyMakeBorder(comp, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(c, cv2.DIST_L2, 5)
    for r in np.arange(3, dist.max(), 2.0):
        n, lb, st, _ = cv2.connectedComponentsWithStats((dist > r).astype(np.uint8), connectivity=8)
        if n <= 2:
            if n <= 1:
                break
            continue
        tot = st[1:, cv2.CC_STAT_AREA].sum()
        big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_frac * tot]
        if len(big) < 2:
            continue
        return assign_to_seeds(c, [lb == i for i in big])[:, pad:-pad, pad:-pad]
    return None


def assign_to_seeds(comp, seeds):
    """Каждый пиксель куска — ближайшему ядру (геодезически не нужно: ядра внутри куска)."""
    best = np.full(comp.shape, np.inf, np.float32); own = np.zeros(comp.shape, np.int32)
    for j, s in enumerate(seeds, 1):
        d = cv2.distanceTransform((~s).astype(np.uint8), cv2.DIST_L2, 5)
        upd = d < best
        best[upd] = d[upd]; own[upd] = j
    own[comp == 0] = 0
    return np.stack([(own == j).astype(np.uint8) for j in range(1, len(seeds) + 1)])


def seam_split(comp, n, dark):
    """
    n печений вплотную без перемычки: k-средних по координатам → ядра (эрозия) → водораздел
    по «темноте» снимка (кромки печенья тёмные, шов между двумя — тёмная полоса).
    """
    ys, xs = np.nonzero(comp)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, lbl, _ = cv2.kmeans(pts, n, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    mk = np.zeros(comp.shape, np.int32)
    for j in range(n):
        q = np.zeros(comp.shape, np.uint8)
        q[ys[lbl.ravel() == j], xs[lbl.ravel() == j]] = 1
        q = cv2.erode(q, ell(21))
        if q.sum() == 0:
            return None
        mk[q > 0] = j + 1
    mk[comp == 0] = n + 1                                   # фон — свой маркер
    d8 = np.clip(dark, 0, 255).astype(np.uint8)
    ws = cv2.watershed(cv2.merge([d8, d8, d8]), mk.copy())
    parts = np.stack([((ws == j + 1) & (comp > 0)).astype(np.uint8) for j in range(n)])
    # граница водораздела (-1) — к ближайшей части
    rest = (comp > 0) & (parts.sum(0) == 0)
    if rest.any():
        parts = assign_to_seeds(comp, [p > 0 for p in parts]) | parts
        parts = parts.astype(np.uint8)
    return parts


def instances(P, ref_bgr, a_typ, log=None):
    """
    Куски печенья в опорных координатах: [(маска 0/1 полного кадра, заметка)].
    Кусок больше 1.5 типичного или рыхлый — делим: эрозией (перемычка), иначе по шву.
    """
    m = layout_mask(P)
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    g = cv2.GaussianBlur(cv2.cvtColor(np.clip(ref_bgr, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (0, 0), 2)
    dark = 255 - g.astype(np.float32)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if area < MIN_AREA:
            continue
        pad = 4
        y0, y1, x0, x1 = max(y - pad, 0), min(y + h + pad, H), max(x - pad, 0), min(x + w + pad, W)
        sub = (lb[y0:y1, x0:x1] == i).astype(np.uint8)
        sol = solidity(sub)
        parts, note = None, ""
        if area > SPLIT_AREA_K * a_typ or sol < SPLIT_SOLID:
            parts = erosion_split(sub)
            note = "эрозия"
            k = int(round(area / a_typ))
            if parts is None and k >= 2:
                parts = seam_split(sub, k, dark[y0:y1, x0:x1]); note = f"шов k={k}"
            if parts is not None:
                parts = [p for p in parts if p.sum() >= MIN_AREA]
                if len(parts) < 2:
                    parts = None
        for p in (parts if parts is not None else [sub]):
            full = np.zeros((H, W), np.uint8); full[y0:y1, x0:x1] = p
            out.append((full, note if parts is not None else ""))
    return out


def typical_area(Ps):
    """Площадь целого печенья: медиана плотных кусков с пропорциями печенья (по всем раскладкам)."""
    areas = []
    for P in Ps:
        m = layout_mask(P)
        n, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            a = int(st[i, cv2.CC_STAT_AREA])
            if a < MIN_AREA:
                continue
            x, y, w, h = (int(v) for v in st[i, :4])
            sub = (lb[y:y + h, x:x + w] == i).astype(np.uint8)
            (_, _), (rw, rh), _ = rect_of(sub)
            asp = max(rw, rh) / max(min(rw, rh), 1)
            if solidity(sub) > 0.93 and 1.2 <= asp <= 1.6:
                areas.append(a)
    areas = sorted(areas)
    # верхняя половина: целые печенья (обломки и квадратные половинки меньше)
    return float(np.median(areas[len(areas) // 3:])) if areas else 13000.0


# ═══════════════════════════════════════════════════════════════════════
# 4. ПО ПОЗАМ: АМОДАЛЬНАЯ РАМКА + ВИДИМОСТЬ
# ═══════════════════════════════════════════════════════════════════════

def hue_chroma(lab_img):
    b = cv2.GaussianBlur(lab_img, (0, 0), 1.5)
    return np.degrees(np.arctan2(b[..., 2], b[..., 1])), np.hypot(b[..., 1], b[..., 2]), b[..., 0]


def per_pose(A, L, inst, probs, cref):
    """
    Для каждой позы k: [(x1, y1, x2, y2, видимость, поддержка, № куска)].
    Пиксель ядра куска (маска без 3 px кромки) виден в позе k, если
      (а) он похож на это же печенье, каким оно видно без помех (cref — кадр позы, где
          классификатор увереннее всего): оттенок ±VIS_HUE°, насыщенность >= VIS_CHROMA
          от эталонной (тень темнит и гасит цвет, но не меняет оттенок; штанги, белая
          платформа, чёрные детали — не похожи), и
      (б) классификатор видит печенье или кадр отличается от L99/k как снят (робот в позе k
          стоит там же — закрытый роботом пиксель в обоих кадрах одинаков).
    Видимость — доля видимых пикселей ядра; поддержка — доля, где классификатор >= 0.5.
    """
    out = {}
    for k in POSES:
        Hi = np.linalg.inv(A["H"][(L, k)])
        masks = [warp(m, Hi, cv2.INTER_NEAREST) for m, _ in inst]
        if not masks:
            out[k] = []
            continue
        uni = np.zeros((H, W), np.uint8)
        for mk in masks:
            uni |= mk
        y0, y1, x0, x1 = bbox_of(cv2.dilate(uni, ell(9)))
        s = (slice(y0, y1), slice(x0, x1))
        img = imread(L, "A", k).astype(np.float32)[s] / A["gain"][(L, k)]
        e99 = imread(EMPTY, "A", k).astype(np.float32)[s] / A["gain"][(EMPTY, k)]
        li = lab(img)
        de = np.zeros((H, W), np.float32); de[s] = delta_e(li, lab(e99))
        hk, ck, lk = hue_chroma(li)
        hr, cr, _ = hue_chroma(lab(warp(cref, Hi)[s]))
        dh = np.abs((hk - hr + 180) % 360 - 180)
        rat = ck / np.maximum(cr, 1.0)
        like = np.zeros((H, W), bool)
        like[s] = (dh < VIS_HUE) & (rat > VIS_CHROMA) & (rat < 1.6) & (lk > 8)
        pk = probs[k].astype(np.float32)
        rows = []
        for j, mk in enumerate(masks):
            if mk.sum() == 0:
                continue
            core = cv2.erode(mk, ell(7))
            if core.sum() < 50:
                core = mk
            full_area = float(inst[j][0].sum())
            sel = core > 0
            seen = like[sel] & ((pk[sel] >= 0.5) | (de[sel] > VIS_DE))
            frac_in = min(1.0, mk.sum() / max(full_area, 1.0))      # доля куска в кадре
            vis = float(seen.mean()) * frac_in
            sup = float((pk[sel] >= 0.5).mean())
            ys, xs = np.nonzero(mk)
            rows.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1,
                         round(vis, 3), round(sup, 3), j))
        out[k] = rows
    return out


def yolo_line(b):
    x1, y1, x2, y2 = (float(v) for v in b[:4])
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    return f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def draw_preview(img, rows, inst_masks_k, path, note):
    v = img.copy()
    for mk in inst_masks_k:
        cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(v, cs, -1, (0, 220, 255), 1)
    for x1, y1, x2, y2, vis, sup, j in rows:
        ok = vis >= VIS_MIN
        col = (60, 220, 60) if ok else (40, 40, 230)
        cv2.rectangle(v, (x1, y1), (x2, y2), col, 3 if ok else 1)
        txt = f"#{j} v{vis:.2f}"
        cv2.putText(v, txt, (x1 + 2, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(v, txt, (x1 + 2, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.putText(v, note, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4)
    cv2.putText(v, note, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    v = cv2.resize(v, None, fx=2 / 3, fy=2 / 3, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), v, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ═══════════════════════════════════════════════════════════════════════
# ЗАПУСК
# ═══════════════════════════════════════════════════════════════════════

def run_a(layouts, cache, log, hard=True):
    def cached(name, fn):
        if cache is not None and (cache / name).exists():
            log(f"кэш: {name}")
            return pickle.loads((cache / name).read_bytes())
        v = fn()
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
            (cache / name).write_bytes(pickle.dumps(v, protocol=4))
        return v

    A = cached("A_align.pkl", lambda: stage_align(log))

    def train():
        X, y, grp, stats = stage_samples(A, log)
        m = MLP(X.shape[1]).fit(X, y, epochs=8, log=log)
        if hard:
            Xh = hard_negatives(A, m)
            log(f"трудный фон (p > 0.3 на фоне): {len(Xh)} пикселей — второй круг")
            X2 = np.concatenate([X, Xh]); y2 = np.concatenate([y, np.zeros(len(Xh), np.float32)])
            m = MLP(X.shape[1]).fit(X2, y2, epochs=8, log=log)
        return {"state": m.state(), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                "n_hard": int(len(Xh)) if hard else 0}

    mres = cached("A_model.pkl", train)
    model = MLP(len(FEAT_NAMES))
    import torch
    model.net.load_state_dict({k: torch.from_numpy(v) for k, v in mres["state"]["net"].items()})
    model.mu, model.sd = mres["state"]["mu"], mres["state"]["sd"]
    model.net.eval()

    probs, Ps = {}, {}
    t = time.time()
    for L in LAYOUTS:                                        # типичная площадь — по всем
        probs[L] = cached(f"A_probs_{L}.pkl", lambda L=L: {k: frame_prob(A, model, L, k) for k in POSES})
        Ps[L], _ = fuse(A, L, probs[L])
    log(f"вероятности и слияние: {time.time() - t:.0f} c")
    a_typ = typical_area(list(Ps.values()))
    log(f"типичное печенье: {a_typ:.0f} px²")

    boxes, summary, flags = {}, {}, []
    for L in layouts:
        st = np.stack([warp(imread(L, "A", k).astype(np.float32) / A["gain"][(L, k)], A["H"][(L, k)])
                       for k in POSES])
        ref = np.median(st, axis=0)
        # эталон печенья: в каждом пикселе — кадр той позы, где классификатор увереннее всего
        best = np.stack([warp(probs[L][k].astype(np.float32), A["H"][(L, k)]) for k in POSES]).argmax(0)
        cref = np.take_along_axis(st, best[None, ..., None], 0)[0]
        del st
        inst = instances(Ps[L], ref, a_typ)
        rows = per_pose(A, L, inst, probs[L], cref)
        boxes[L] = {}
        lab_dir = OUT / "labels" / L
        lab_dir.mkdir(parents=True, exist_ok=True)
        cnt = {}
        for k in POSES:
            keep = [r for r in rows[k] if r[4] >= VIS_MIN]
            boxes[L][f"A_{k}"] = [[r[0], r[1], r[2], r[3], r[4]] for r in keep]
            (lab_dir / f"A_{k}.txt").write_text("".join(yolo_line(r) + "\n" for r in keep))
            cnt[k] = len(keep)
            Hi = np.linalg.inv(A["H"][(L, k)])
            draw_preview(imread(L, "A", k), rows[k], [warp(m, Hi, cv2.INTER_NEAREST) for m, _ in inst],
                         OUT / "preview" / L / f"A_{k}.jpg",
                         f"{L} A_{k}  boxes {len(keep)}/{len(inst)}  (green: vis>=0.5, red: dropped)")
            for r in rows[k]:
                # флаг: видно (не закрыто), а классификатор печенья почти не видит
                if r[4] >= VIS_MIN and r[5] < 0.3:
                    flags.append(f"{L}/A_{k} кусок #{r[6]}: видимость {r[4]:.2f}, а классификатор {r[5]:.2f}")
        notes = [n for _, n in inst if n]
        areas = [int(m.sum()) for m, _ in inst]
        summary[L] = {"park0": cnt[0], "park8": cnt[8], "per_pose": [cnt[k] for k in POSES],
                      "pieces": len(inst), "splits": notes,
                      "areas_rel": [round(a / a_typ, 2) for a in areas]}
        log(f"{L}: кусков {len(inst)}; парковка 0/8: {cnt[0]}/{cnt[8]}; по позам {[cnt[k] for k in POSES]}"
            + (f"; деление: {notes}" if notes else ""))
    return boxes, summary, flags, {"a_typ": a_typ, "model": {k: v for k, v in mres.items() if k != "state"}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layouts", nargs="*", default=LAYOUTS)
    ap.add_argument("--cams", nargs="+", default=["A"], choices=["A", "B"])
    ap.add_argument("--cache", default=None, help="папка кэша (совмещение, модель, вероятности)")
    ap.add_argument("--no-hard", action="store_true", help="без второго круга с трудным фоном")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f} c] {s}", flush=True)
    cache = Path(args.cache) if args.cache else None
    OUT.mkdir(parents=True, exist_ok=True)
    bj = OUT / "boxes.json"
    boxes = json.loads(bj.read_text()) if bj.exists() else {}
    sj = OUT / "summary.json"
    summ = json.loads(sj.read_text()) if sj.exists() else {}
    if "A" in args.cams:
        bA, sA, fA, info = run_a(args.layouts, cache, log, hard=not args.no_hard)
        for L, d in bA.items():
            boxes.setdefault(L, {}).update(d)
        summ["A"] = {"layouts": {**summ.get("A", {}).get("layouts", {}), **sA}, "flags": fA, **info}
    if "B" in args.cams:
        bB, sB, fB, infoB = run_b(args.layouts, cache, log)
        for L, d in bB.items():
            boxes.setdefault(L, {}).update(d)
        summ["B"] = {"layouts": {**summ.get("B", {}).get("layouts", {}), **sB}, "flags": fB, **infoB}
    summ["thresholds"] = {k: globals()[k] for k in (
        "MAX_SHIFT", "RANSAC_PX", "ROI_GROW", "ROB_DE", "POS_DE_HI", "POS_DE_LO", "NEG_DE", "NEG_GAP",
        "POS_ERODE", "P_HI", "P_LO", "MIN_AREA", "VIS_MIN", "TOL", "SPLIT_AREA_K", "SPLIT_SOLID", "VIS_DE",
        "VIS_HUE", "VIS_CHROMA",
        "TOP_K", "AGREE_DE")}
    summ["features"] = FEAT_NAMES
    bj.write_text(json.dumps({L: boxes[L] for L in sorted(boxes)}, ensure_ascii=False))
    sj.write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    log(f"готово: {OUT}")


# ═══════════════════════════════════════════════════════════════════════
# КАМЕРА B (на платформе): каждая поза сама по себе
# ═══════════════════════════════════════════════════════════════════════
# Вид сбоку-сверху с ~20 см: печенье 150–500 px, робот крышку не закрывает (присоска и
# платформа — вверху кадра и неподвижны относительно камеры). Рамка — видимая в кадре часть;
# печенье, обрезанное краем кадра, размечается, если от него осталась не полоска.
B_SCALE = 0.4           # признаки/классификатор на уменьшенном кадре (масштаб окон как в A)
B_TOL = 3               # px: окно ΔE учителя (камера ближе, совмещение грубее)
B_MAX_SHIFT = 40        # px: сдвиг крышки Lnn/B_k против L99/B_k
B_MIN_AREA = 3000       # px²: меньше — не печенье и не обломок
B_EDGE_SHORT = 40       # px: обрезок у края кадра уже этого — полоска, не размечаем
B_CLOSE, B_OPEN = 5, 15     # закрытие маленькое: печенья в перспективе стоят почти вплотную
B_MERGE = 0.3           # куски одного печенья в тени: пересечение рамок / меньшая >= 0.3 — одно печенье


def b_align(img, ref):
    """Гомография Lnn/B_k → L99/B_k по крышке: точки нижней части кадра (крышка), сдвиг <= 40 px."""
    m = np.zeros((H, W), np.uint8); m[int(0.35 * H):] = 1
    kR, dR = SIFT.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), m)
    kF, dF = SIFT.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), m)
    if dF is None or dR is None or len(kF) < 10 or len(kR) < 10:
        return np.eye(3), 0
    good = [p[0] for p in BF.knnMatch(dF, dR, k=2) if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    P = np.float32([kF[g.queryIdx].pt for g in good]); Q = np.float32([kR[g.trainIdx].pt for g in good])
    near = np.linalg.norm(Q - P, axis=1) < B_MAX_SHIFT
    P, Q = P[near], Q[near]
    if len(P) < 20:
        return np.eye(3), len(P)
    Hm, inl = cv2.findHomography(P, Q, cv2.RANSAC, 3.0, maxIters=5000, confidence=0.999)
    if Hm is None:
        return np.eye(3), 0
    return Hm, int(inl.sum())


def b_teacher(img, e99, Hm):
    """
    Учитель B: ΔE до L99/B_k — совмещённого по крышке и как снят (присоска, платформа на
    месте) — минимум; гистерезис, цвет печенья, площадь. (положительные ядра, отрицательные, все положительные)
    """
    g = gain_fit(img, e99, np.ones((H, W), np.uint8))
    ref_al = warp(e99.astype(np.float32), np.linalg.inv(Hm), border=0) * g
    ref_raw = e99.astype(np.float32) * g
    li = lab(img.astype(np.float32))
    valid = warp(np.ones((H, W), np.uint8), np.linalg.inv(Hm), cv2.INTER_NEAREST) > 0
    de = np.minimum(delta_e(li, lab(ref_al), B_TOL), delta_e(li, lab(ref_raw), B_TOL))
    de[~valid] = 0
    lo = cv2.morphologyEx((de > POS_DE_LO).astype(np.uint8), cv2.MORPH_OPEN, ell(11))
    n, lb, st, _ = cv2.connectedComponentsWithStats(lo, connectivity=8)
    # тень платформы под камерой B: печенье и крышка там тёмные, ΔE меньше — зерно и по цвету
    hue = np.degrees(np.arctan2(li[..., 2], li[..., 1]))
    tan = (li[..., 2] >= 12) & (hue > 50) & (hue < 90)
    keep = np.zeros(n, bool)
    keep[np.unique(lb[((de > POS_DE_HI) | ((de > POS_DE_LO + 4) & tan & (li[..., 0] < 40))) & (lo > 0)])] = True
    keep[0] = False
    for i in range(1, n):
        if keep[i]:
            sel = lb == i
            Lm, am, bm = (float(v) for v in li[sel].mean(0))
            if st[i, cv2.CC_STAT_AREA] < B_MIN_AREA or not (15 <= Lm <= 88 and bm >= 12 and am >= -2):
                keep[i] = False
    pos = fill_holes(keep[lb].astype(np.uint8))
    core = cv2.erode(pos, ell(7))
    far = cv2.dilate(pos, ell(41)) == 0
    neg = ((de < NEG_DE) & far & valid).astype(np.uint8)
    return core, neg, pos


def b_small(m):
    return cv2.resize(m, (int(W * B_SCALE), int(H * B_SCALE)), interpolation=cv2.INTER_NEAREST)


def b_feat(img):
    return features(cv2.resize(img.astype(np.float32), (int(W * B_SCALE), int(H * B_SCALE)),
                               interpolation=cv2.INTER_AREA))


def b_prob(model, img):
    p = model.prob_map(b_feat(img))
    return cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR)


def b_boxes(p, img_lab=None):
    """Куски печенья в кадре B: [(x1, y1, x2, y2, средняя вероятность, заметка)]."""
    grow = (p >= P_LO).astype(np.uint8)
    n, lb = cv2.connectedComponents(grow, connectivity=8)
    keep = np.zeros(n, bool); keep[np.unique(lb[p >= P_HI])] = True; keep[0] = False
    m = keep[lb].astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(B_CLOSE))
    m = fill_holes(m)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ell(B_OPEN))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if area < B_MIN_AREA:
            continue
        sub = (lb[y:y + h, x:x + w] == i).astype(np.uint8)
        parts, note = None, ""
        if solidity(sub) < SPLIT_SOLID:
            parts = erosion_split(sub)
            if parts is not None:
                parts = [q for q in parts if q.sum() >= B_MIN_AREA]
                # части должны быть плотными: иначе это одно печенье в тени, рваное по маске
                ok = len(parts) >= 2 and all(solidity(q) >= SPLIT_SOLID for q in parts)
                parts = parts if ok else None
                note = "эрозия" if parts else ""
        for q in (parts if parts is not None else [sub]):
            ys, xs = np.nonzero(q)
            x1, y1, x2, y2 = x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1
            edge = x1 <= 2 or y1 <= 2 or x2 >= W - 2 or y2 >= H - 2
            if edge and min(x2 - x1, y2 - y1) < B_EDGE_SHORT:
                continue
            sc = float(p[y:y + h, x:x + w][q > 0].mean())
            out.append([x1, y1, x2, y2, sc, int(q.sum()), note + (" край" if edge else "")])
    # тень платформы рвёт печенье на куски — сильно перекрытые рамки сливаем
    merged = True
    while merged:
        merged = False
        for a in range(len(out)):
            for b in range(a + 1, len(out)):
                A_, B_ = out[a], out[b]
                ix = max(0, min(A_[2], B_[2]) - max(A_[0], B_[0])); iy = max(0, min(A_[3], B_[3]) - max(A_[1], B_[1]))
                small = min((A_[2] - A_[0]) * (A_[3] - A_[1]), (B_[2] - B_[0]) * (B_[3] - B_[1]))
                if ix * iy >= B_MERGE * small:
                    n_ = A_[5] + B_[5]
                    out[a] = [min(A_[0], B_[0]), min(A_[1], B_[1]), max(A_[2], B_[2]), max(A_[3], B_[3]),
                              (A_[4] * A_[5] + B_[4] * B_[5]) / n_, n_, "слито" + (" край" if "край" in A_[6] + B_[6] else "")]
                    out.pop(b)
                    merged = True
                    break
            if merged:
                break
    return [(o[0], o[1], o[2], o[3], round(o[4], 3), o[6]) for o in out]


def run_b(layouts, cache, log):
    def cached(name, fn):
        if cache is not None and (cache / name).exists():
            log(f"кэш: {name}")
            return pickle.loads((cache / name).read_bytes())
        v = fn()
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
            (cache / name).write_bytes(pickle.dumps(v, protocol=4))
        return v

    def align_all():
        Hs = {}
        for k in POSES:
            e99 = imread(EMPTY, "B", k)
            for L in LAYOUTS:
                Hs[(L, k)] = b_align(imread(L, "B", k), e99)
        return Hs

    Hs = cached("B_align.pkl", align_all)
    log(f"B: совмещение, инлаеров min {min(v[1] for v in Hs.values())}")

    def train():
        rng = np.random.default_rng(0)
        X, y = [], []
        for k in POSES:
            e99 = imread(EMPTY, "B", k)
            F = b_feat(e99).reshape(-1, len(FEAT_NAMES))
            yellow = (F[:, 2] > 25)
            idx = sample_idx(np.ones(len(F), bool), 30000, rng, yellow)
            X.append(F[idx]); y.append(np.zeros(idx.size, np.float32))
            for L in LAYOUTS:
                img = imread(L, "B", k)
                core, neg, _ = b_teacher(img, e99, Hs[(L, k)][0])
                F = b_feat(img).reshape(-1, len(FEAT_NAMES))
                pc_, ng = b_small(core).ravel() > 0, b_small(neg).ravel() > 0
                pi = sample_idx(pc_, 6000, rng); ni = sample_idx(ng, 6000, rng, F[:, 2] > 25)
                X += [F[pi], F[ni]]; y += [np.ones(pi.size, np.float32), np.zeros(ni.size, np.float32)]
        X = np.concatenate(X); y = np.concatenate(y)
        log(f"B: выборка {int(y.sum())} печенье, {int((1 - y).sum())} фон")
        m = MLP(X.shape[1]).fit(X, y, epochs=8, log=log)
        # второй круг: трудный фон
        Xh = []
        for k in POSES:
            e99 = imread(EMPTY, "B", k)
            for L in [EMPTY] + LAYOUTS:
                img = imread(L, "B", k)
                F = b_feat(img)
                p = m.prob_map(F).ravel()
                ng = np.ones(p.size, bool) if L == EMPTY else b_small(b_teacher(img, e99, Hs[(L, k)][0])[1]).ravel() > 0
                idx = np.flatnonzero(ng & (p > 0.3))
                if idx.size:
                    Xh.append(F.reshape(-1, len(FEAT_NAMES))[rng.choice(idx, min(3000, idx.size), replace=False)])
        Xh = np.concatenate(Xh) if Xh else np.zeros((0, len(FEAT_NAMES)), np.float32)
        log(f"B: трудный фон {len(Xh)} — второй круг")
        m = MLP(X.shape[1]).fit(np.concatenate([X, Xh]), np.concatenate([y, np.zeros(len(Xh), np.float32)]),
                                epochs=8, log=log)
        return {"state": m.state(), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), "n_hard": int(len(Xh))}

    mres = cached("B_model.pkl", train)
    import torch
    model = MLP(len(FEAT_NAMES))
    model.net.load_state_dict({k: torch.from_numpy(v) for k, v in mres["state"]["net"].items()})
    model.mu, model.sd = mres["state"]["mu"], mres["state"]["sd"]
    model.net.eval()

    boxes, summary, flags = {}, {}, []
    for L in layouts:
        boxes[L] = {}
        cnt = []
        for k in POSES:
            img = imread(L, "B", k)
            p = b_prob(model, img)
            rows = b_boxes(p)
            boxes[L][f"B_{k}"] = [[r[0], r[1], r[2], r[3], r[4]] for r in rows]
            d = OUT / "labels" / L
            d.mkdir(parents=True, exist_ok=True)
            (d / f"B_{k}.txt").write_text("".join(yolo_line(r) + "\n" for r in rows))
            cnt.append(len(rows))
            v = img.copy()
            heat = (p >= 0.5)
            v[heat] = (0.7 * v[heat] + 0.3 * np.array([0, 140, 255])).astype(np.uint8)
            for j, r in enumerate(rows):
                cv2.rectangle(v, (r[0], r[1]), (r[2], r[3]), (60, 220, 60), 3)
                txt = (f"#{j} p{r[4]:.2f}" + (" edge" if "край" in r[5] else "") + (" split" if "эрозия" in r[5] else "")
                       + (" merged" if "слито" in r[5] else ""))
                cv2.putText(v, txt, (r[0] + 4, max(r[1] - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
                cv2.putText(v, txt, (r[0] + 4, max(r[1] - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 220, 60), 2)
            note = f"{L} B_{k}  boxes {len(rows)}  (orange tint: p>=0.5)"
            cv2.putText(v, note, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4)
            cv2.putText(v, note, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
            pth = OUT / "preview" / L / f"B_{k}.jpg"
            pth.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(pth), cv2.resize(v, None, fx=2 / 3, fy=2 / 3, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            for r in rows:
                if r[4] < 0.6:
                    flags.append(f"{L}/B_{k}: рамка {r[:4]} с низкой средней вероятностью {r[4]:.2f}")
        summary[L] = {"park0": cnt[0], "park8": cnt[8], "per_pose": cnt}
        log(f"{L} B: по позам {cnt}")
    return boxes, summary, flags, {"model": {k: v for k, v in mres.items() if k != "state"},
                                   "B_SCALE": B_SCALE, "B_MIN_AREA": B_MIN_AREA, "B_EDGE_SHORT": B_EDGE_SHORT,
                                   "B_TOL": B_TOL, "B_CLOSE": B_CLOSE, "B_OPEN": B_OPEN, "B_MERGE": B_MERGE}


if __name__ == "__main__":
    main()
