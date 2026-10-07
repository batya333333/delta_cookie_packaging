"""
Авторазметка печенья «вычитанием» пустой крышки (подход sub) — альтернатива ds_prelabel.py.

Данные: dataset/top_20261006/L99 — пустая крышка, L01..L12 — раскладки; в каждой одни и те же
9 поз (0 и 8 — парковка). Внутри раскладки печенье не двигается.

Камера A. Рама качается: крышка/пол в кадре уезжают до ~30 px от позы к позе (и до ~10 px между
съёмками одной позы), а робот в кадре почти стоит на месте. Поэтому всё считается в общей
системе «крышки» (опорный кадр L99/A_008, кроп вокруг крышки), и для каждой позы k раскладки:
  Dpark — разность с пустой парковкой L99/0, L99/8, совмещённой по крышке (робот-free эталон);
  Dsame — с пустой L99/k, совмещённой по крышке (те же тени робота);
  Dcam  — с L99/k, совмещённой так же, как сам кадр (= по камере: робот совпадает).
  Разность = max(ΔE Lab, K_RATIO·|Δ ln яркости|) — второе держит печенье в тени робота.
  «изменилось» (печенье видно) = min(Dsame, Dcam) > T_k: отличие и от пустой крышки,
  и от робота в той же позе. «чистая крышка» = Dpark < T_LID.
Перед ΔE: гомография по SIFT + RANSAC, доуточнение по DIS-потоку (крышка, RANSAC 1 px),
фотометрия — покан. gain/offset по неизменившимся пикселям крышки (итеративно, MAD-отсев),
выравнивание резкости (автофокус Brio мажет отдельные кадры), допуск сдвига ±2 px.
Порог T_k адаптивный: медиана + NOISE_K·σ(MAD) разности на крышке вне печенья, в [T_MIN, T_MAX]
(на этих данных шум σ 0.4–1.1, порог почти всегда упирается в нижнюю границу 10).

Мастер (амодальный) по всем 9 позам: пиксель — печенье, если «изменилось» хотя бы в VOTE_MIN позах
и таких поз не меньше, чем поз «чистая крышка» (консенсус); зёрна — сильное изменение в >= 3
позах внутри крышки. Так часть печенья под штангами парковки достраивается из поз 1..7, а провода,
тени и рука в отдельной позе отсеиваются. Слипшиеся куски делятся: эрозия сырой маски до
распада + водораздел по карте разности (швы между печеньями тёмные), иначе — k-means по
площади (кратно типичному печенью). Обломки — от FRAG_K типичной площади.

Рамка в каждой позе = мастер-маска, перенесённая гомографией в этот кадр (амодальная).
Видимость в позе k = доля пикселей печенья, видимых в k («изменилось» или цветность печенья
сохранилась), / та же доля в 3 лучших позах. < VIS_MIN — рамка в разметку не идёт (в превью —
красным); оценка в boxes.json — как есть, порог можно сменить. Оценка занижена для печенья
в глубокой тени платформы, поэтому VIS_MIN = 0.40 (подобрано по кропам: см. ниже).

Камера B (на платформе, косой вид). Плоскость крышки A -> L99/B_k: гомография по меткам 1–4
(в B видно 1–2; в позе 2 меток не видно — начало от другой позы), уточнение SIFT между A,
перенесённым в вид B, и B (итеративно). L99/B_k -> Lnn/B_k — SIFT по крышке. Куски мастера A
переносятся в B («следы»), разность Lnn/B_k с пустой L99/B_k (так же «и от несдвинутого») даёт,
где печенье в B на самом деле (верх + ближний бок); слипшиеся делятся водоразделом от ядер
следов. Рамка = разность ∪ след, не шире следа на B_GROW. Видимость = доля следа в кадре
(в B робот печенье не закрывает); < VIS_MIN_B — не в разметку. Нет гомографии — запасной путь:
компоненты разности целиком.

Выход: dataset/top_20261006/alt_sub/
  labels/<Lnn>/A_<k>.txt, B_<k>.txt   YOLO (класс 0, весь кадр 1920×1080)
  boxes.json                          {"Lnn": {"A_k": [[x1,y1,x2,y2,vis], ...], "B_k": [...]}}
  preview/<Lnn>/A_<k>.jpg, B_<k>.jpg  рамки на кадре
  summary.json                        счёт по раскладкам, пороги, флаги

  python3 tools/prelabel_sub.py                 # L01..L12, камеры A и B
  python3 tools/prelabel_sub.py L03 --cams A -j 4
"""
import argparse, json, os, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from computer_vision.multi_cam import find_aruco  # noqa: E402  (только чтение)

DATA = ROOT / "dataset" / "top_20261006"
OUT = DATA / "alt_sub"
EMPTY = "L99"
LAYOUTS = [f"L{i:02d}" for i in range(1, 13)]
POSES = range(9)
PARK = (0, 8)
W, H = 1920, 1080

# ── пороги ──
TOL = 2                 # px: допуск сдвига при сравнении (дрожание, JPEG, субпиксель)
BLUR = 1.0              # σ общего сглаживания перед ΔE
K_RATIO = 40.0          # вес ln-яркости: 10 ед. = яркость отличается на ~22 % (печенье в тени робота)
T_MIN, T_MAX = 10.0, 16.0   # ΔE: «изменилось» в позе — адаптивно в этих пределах
NOISE_K = 8.0           # T_k = clip(медиана + NOISE_K·σ шума позы); σ(MAD) ~0.4–1.1
T_STRONG = 20.0         # ΔE: «сильно» — для зёрен
T_LID = 8.0             # ΔE против пустой парковки: «чистая крышка»
VOTE_MIN = 2            # поз с «изменилось», чтобы пиксель вошёл в мастер
SEED_VOTES = 3          # поз с сильным изменением для зерна
CLOSE_K, OPEN_K = 7, 5  # морфология мастера
A_TYP = 13300.0         # px² — типичное целое печенье в A (медиана по L01..L12, ~136×101)
FRAG_K = 0.10           # мин. площадь куска / A_TYP (обломки от ~15 % — с запасом)
SPLIT_K = 1.40          # кусок больше — пробуем делить
SPLIT_SOLID = 0.90      # или больше 1.1·A_TYP и выпуклость хуже этого
VIS_MIN_B = 0.5         # B: доля следа печенья в кадре (геометрия, без смещения)
VIS_MIN = 0.40          # оценка видимости ниже — рамку не ставим. Оценка по разности занижена в тени
                        # робота (тёмное печенье ≈ тёмная крышка): по 180 пограничным кропам оценка
                        # 0.40–0.50 — это в основном 50–75 % видимого печенья, < 0.35 — почти всё закрыто
T_VIS = 10.0            # ΔE: пиксель печенья «виден» в позе (одинаково во всех позах)
VIS_CHROMA = 0.035      # или цветность (r,g,b)/(r+g+b) отличается от «своей» меньше этого
# B
B_TOP = 300             # px: выше — присоска, рама, шторы (крышка всегда ниже)
B_T, B_T_SEED = 10.0, 22.0  # разность в B (половинное разрешение): рост / зерно
B_AREA_MIN = 6000       # px² куска в B (полное разрешение)
B_CLOSE, B_OPEN = 9, 7  # морфология (половинное разрешение)
B_YELLOW = 12.0         # медиана b* куска (печенье желтее крышки/робота) — только запасной путь
B_SC = 0.5              # B считается в половинном разрешении
B_MARGIN = 41           # px (половинное): разность учитывается не дальше этого от следа куска A
B_GROW = 0.15           # рамка B не шире следа куска A больше чем на 15 % с каждой стороны
B_EDGE_MIN = 40         # px: обрезок у края кадра уже этого — не размечать

CACHE = os.environ.get("PRELABEL_SUB_CACHE")   # каталог кэша карт поз (для подбора порогов)
SIFT = cv2.SIFT_create(nfeatures=12000)
BF = cv2.BFMatcher()


def ell(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def imread(L, cam, k):
    im = cv2.imread(str(DATA / L / f"{cam}_{k:03d}.jpg"))
    if im is None:
        raise FileNotFoundError(f"{L}/{cam}_{k:03d}.jpg")
    return im


def gray(im):
    return cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_BGR2GRAY)


def to_lab(bgr):
    return cv2.cvtColor((bgr / 255.0).astype(np.float32), cv2.COLOR_BGR2Lab)


def fill_holes(m):
    m = (m > 0).astype(np.uint8)
    ff = np.pad(m, 1)
    mk = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, mk, (0, 0), 1)
    return m | (1 - ff[1:-1, 1:-1])


def keep_seeded(grow, seed):
    """морфологическая реконструкция: компоненты grow, где есть seed"""
    n, lb = cv2.connectedComponents(grow.astype(np.uint8))
    keep = np.zeros(n, bool)
    keep[np.unique(lb[(seed > 0) & (grow > 0)])] = True
    keep[0] = False
    return keep[lb]


# ═══════════════════════════════════════════════════════════════════════
# ГЕОМЕТРИЯ И ФОТОМЕТРИЯ
# ═══════════════════════════════════════════════════════════════════════

class Frame:
    """опорная система: кроп вокруг крышки в кадре L99/A_008"""

    def __init__(self):
        ref = imread(EMPTY, "A", 8)
        mk = find_aruco(ref)
        C = np.array([[mk[i]["cx"], mk[i]["cy"]] for i in (1, 2, 4, 3)], np.float32)
        self.c0 = C.mean(0)
        self.C = C
        big = self.poly(1.5)
        self.x0, self.y0 = [int(max(v, 0)) for v in big.min(0)]
        self.x1, self.y1 = int(min(big[:, 0].max(), W)), int(min(big[:, 1].max(), H))
        self.cw, self.ch = self.x1 - self.x0, self.y1 - self.y0
        self.T = np.array([[1, 0, -self.x0], [0, 1, -self.y0], [0, 0, 1]], float)
        full = np.zeros((H, W), np.uint8)
        cv2.fillPoly(full, [self.poly(1.25).astype(np.int32)], 255)
        self.ref_kd = SIFT.detectAndCompute(gray(ref), full)
        self.ref_c = self.warp(ref, self.T)
        self.lid = self.mask(1.15)          # крышка (фото-подгонка, шум)
        self.seedroi = self.mask(1.22)      # зёрна печенья — на крышке
        self.growroi = self.mask(1.5)       # рост — со свесом за край
        self.valid = self.mask(1.25)        # доуточнение совмещения

    def poly(self, s):
        return (self.c0 + (self.C - self.c0) * s).astype(np.float32)

    def mask(self, s):
        m = np.zeros((self.ch, self.cw), np.uint8)
        cv2.fillPoly(m, [(self.poly(s) - [self.x0, self.y0]).astype(np.int32)], 1)
        return m > 0

    def warp(self, img, Hc, interp=cv2.INTER_LINEAR):
        return cv2.warpPerspective(img, Hc, (self.cw, self.ch), flags=interp,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def match_h(kd_a, kd_b, thr=3.0, ratio=0.8):
    ka, da = kd_a
    kb, db = kd_b
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return None, 0
    m = BF.knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < ratio * x[1].distance]
    if len(good) < 12:
        return None, 0
    p = np.float32([ka[g.queryIdx].pt for g in good])
    q = np.float32([kb[g.trainIdx].pt for g in good])
    Hm, inl = cv2.findHomography(p, q, cv2.RANSAC, thr, maxIters=5000, confidence=0.999)
    return Hm, int(inl.sum()) if inl is not None else 0


def flow_refine(a, b, valid, step=6):
    """остаточная гомография по DIS-потоку b->a (кроп), RANSAC 1 px; вернуть H: b-кроп -> a-кроп"""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    g1, g2 = cv2.equalizeHist(gray(b)), cv2.equalizeHist(gray(a))
    f = dis.calc(g1, g2, None)
    ys, xs = np.mgrid[0:a.shape[0]:step, 0:a.shape[1]:step]
    gm = cv2.magnitude(cv2.Sobel(g1, cv2.CV_32F, 1, 0), cv2.Sobel(g1, cv2.CV_32F, 0, 1))[ys, xs]
    v = valid[ys, xs] & (gm > 40) & (a.max(2)[ys, xs] > 0)
    if v.sum() < 50:
        return np.eye(3), 0
    p = np.stack([xs[v], ys[v]], 1).astype(np.float32)
    q = p + f[ys[v], xs[v]]
    Hm, inl = cv2.findHomography(p, q, cv2.RANSAC, 1.0, maxIters=3000)
    if Hm is None:
        return np.eye(3), 0
    return Hm, int(inl.sum())


def register_a(fr, im):
    """кадр A -> кроп опорного по крышке; (H cam->crop, число совпадений SIFT)"""
    roi = np.zeros((H, W), np.uint8)
    cv2.fillPoly(roi, [fr.poly(1.35).astype(np.int32)], 255)
    Hm, ni = match_h(SIFT.detectAndCompute(gray(im), roi), fr.ref_kd)
    if Hm is None:
        Hm = np.eye(3)
    Hc = fr.T @ Hm
    H1, _ = flow_refine(fr.warp(im, Hc), fr.ref_c, fr.valid)
    return np.linalg.inv(H1) @ Hc, ni


def photo_fit(src, dst, mask, it=4):
    """покан. dst ≈ g·src + o по mask, итеративно с отсевом по MAD"""
    out = []
    m = mask > 0
    for c in range(3):
        s = src[..., c][m].astype(np.float32)
        d = dst[..., c][m].astype(np.float32)
        keep = np.ones(len(s), bool)
        g, o = 1.0, 0.0
        for _ in range(it):
            if keep.sum() < 500:
                break
            A = np.stack([s[keep], np.ones(keep.sum(), np.float32)], 1)
            g, o = np.linalg.lstsq(A, d[keep], rcond=None)[0]
            r = d - (g * s + o)
            mad = np.median(np.abs(r[keep])) * 1.4826 + 1e-3
            keep = np.abs(r) < 2.5 * mad
        out.append((float(g), float(o)))
    return out


def photo_apply(src, fit):
    o = src.astype(np.float32).copy()
    for c, (g, b) in enumerate(fit):
        o[..., c] = o[..., c] * g + b
    return np.clip(o, 0, 255)


def blur_match(a, b, m):
    """размыть более резкий из a, b до другого (автофокус); вернуть a', b', σ"""
    ga, gb = gray(a).astype(np.float32), gray(b).astype(np.float32)
    lap = lambda g: cv2.Laplacian(g, cv2.CV_32F)[m].var()
    swap = lap(ga) < lap(gb)
    hi, lo = (b, a) if swap else (a, b)
    ghi, glo = (gb, ga) if swap else (ga, gb)
    best = (np.median(np.abs(ghi - glo)[m]), 0.0)
    for s in (0.7, 1.0, 1.4, 2.0, 2.8, 4.0):
        e = np.median(np.abs(cv2.GaussianBlur(ghi, (0, 0), s) - glo)[m])
        if e < best[0]:
            best = (e, s)
    if best[1] > 0:
        hi = cv2.GaussianBlur(hi, (0, 0), best[1])
    return (lo, hi, best[1]) if swap else (hi, lo, best[1])


def feat(bgr):
    """Lab + K_RATIO·ln(яркость): второе — разность в тени (отношение яркостей не зависит от тени)"""
    lab = to_lab(bgr)
    g = K_RATIO * np.log(cv2.cvtColor(bgr.astype(np.float32), cv2.COLOR_BGR2GRAY) + 5.0)
    return np.dstack([lab, g]).astype(np.float32)


def de_tol(A, B, tol=TOL):
    """min по сдвигам |d|<=tol max(ΔE Lab, |Δ K·ln Y|) между A и сдвинутым B (feat)"""
    best = np.full(A.shape[:2], np.inf, np.float32)
    Bp = cv2.copyMakeBorder(B, tol, tol, tol, tol, cv2.BORDER_REPLICATE)
    h, w = A.shape[:2]
    for dy in range(-tol, tol + 1):
        for dx in range(-tol, tol + 1):
            if dx * dx + dy * dy > tol * tol + 1:
                continue
            d = A - Bp[tol + dy:tol + dy + h, tol + dx:tol + dx + w]
            de = np.sqrt((d[..., :3] ** 2).sum(2))
            np.minimum(best, np.maximum(de, np.abs(d[..., 3])), out=best)
    return best


def compare(I, R, m):
    """разность I и R после фото-подгонки R под I и выравнивания резкости; inf вне R"""
    okR = R.max(2) > 0
    base = m & okR
    keep = base.copy()
    for _ in range(3):
        fit = photo_fit(R, I, keep)
        Ra = photo_apply(R, fit)
        keep = base & (np.abs(Ra - I).max(2) < 20)
    a, b, s = blur_match(I, Ra, base)
    d = de_tol(feat(cv2.GaussianBlur(a, (0, 0), BLUR)), feat(cv2.GaussianBlur(b, (0, 0), BLUR)))
    d[~okR] = np.inf
    return d, s, fit


# ═══════════════════════════════════════════════════════════════════════
# КАМЕРА A
# ═══════════════════════════════════════════════════════════════════════

_FR = None
_E = None   # {k: (img, H cam->crop, warped float)}


def _init():
    global _FR, _E
    cv2.setNumThreads(2)
    _FR = Frame()
    _E = {}
    for k in POSES:
        im = imread(EMPTY, "A", k)
        Hc, _ = register_a(_FR, im)
        _E[k] = (im, Hc, _FR.warp(im, Hc).astype(np.float32))


def pose_maps(L, k):
    """карты одной позы раскладки в кропе: chg (min(Dsame,Dcam)), Dpark, H, служебное"""
    fr = _FR
    im = imread(L, "A", k)
    Hn, ni = register_a(fr, im)
    I = fr.warp(im, Hn).astype(np.float32)
    okI = I.max(2) > 0
    m = fr.lid & okI
    info = {"sift": ni}
    # против пустой парковки (по крышке)
    dpark = np.full((fr.ch, fr.cw), np.inf, np.float32)
    for j in PARK:
        d, s, fit = compare(I, _E[j][2], m)
        np.minimum(dpark, d, out=dpark)
    if k in PARK:
        dsame = dpark
        dcam = np.full_like(dpark, np.inf)
        for j in PARK:
            d, s, _ = compare(I, fr.warp(_E[j][0], Hn).astype(np.float32), m)
            np.minimum(dcam, d, out=dcam)
    else:
        dsame, s, fit = compare(I, _E[k][2], m)
        dcam, _, _ = compare(I, fr.warp(_E[k][0], Hn).astype(np.float32), m)
    info["blur_sigma"] = s
    info["gain"] = [round(g, 3) for g, _ in fit]
    chg = np.minimum(dsame, dcam)
    chg[~okI | ~np.isfinite(chg)] = 0
    dpark[~okI | ~np.isfinite(dpark)] = 99
    return chg.astype(np.float16), dpark.astype(np.float16), Hn, info, I.astype(np.uint8)


def split_comp(comp, raw, score, a_typ):
    """делит кусок на печенья: эрозия сырой маски до распада, иначе k-means по площади"""
    area = comp.sum()
    ys, xs = np.nonzero(comp)
    y0, y1, x0, x1 = ys.min() - 3, ys.max() + 4, xs.min() - 3, xs.max() + 4
    y0, x0 = max(y0, 0), max(x0, 0)
    c = comp[y0:y1, x0:x1].astype(np.uint8)
    r = (fill_holes(raw[y0:y1, x0:x1] & c) > 0).astype(np.uint8)
    sc = score[y0:y1, x0:x1]
    markers = None
    how = ""
    for e in range(3, 41, 2):
        er = cv2.erode(r, ell(e))
        n, lb, st, _ = cv2.connectedComponentsWithStats(er)
        big = [i for i in range(1, n) if st[i, 4] >= max(40, 0.02 * a_typ)]
        if len(big) >= 2:
            markers = np.zeros(c.shape, np.int32)
            for t, i in enumerate(big):
                markers[lb == i] = t + 1
            how = f"erode{e}"
            break
        if len(big) == 0:
            break
    nexp = int(round(area / a_typ))
    if markers is None and nexp >= 2:
        pts = np.column_stack(np.nonzero(c)).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
        _, lab, _ = cv2.kmeans(pts, nexp, None, crit, 5, cv2.KMEANS_PP_CENTERS)
        markers = np.zeros(c.shape, np.int32)
        tmp = np.zeros(c.shape, np.uint8)
        for t in range(nexp):
            tmp[:] = 0
            p = pts[lab.ravel() == t].astype(int)
            tmp[p[:, 0], p[:, 1]] = 1
            markers[cv2.erode(tmp, ell(15)) > 0] = t + 1
        how = f"kmeans{nexp}"
    if markers is None:
        return [comp], ""
    # водораздел: рельеф = инверсия сглаженной разности (швы тёмные) + край маски
    rel = 255 - np.clip(cv2.GaussianBlur(sc, (0, 0), 2.0) * 4, 0, 255).astype(np.uint8)
    rel3 = cv2.cvtColor(rel, cv2.COLOR_GRAY2BGR)
    mk = markers.copy()
    bg = markers.max() + 1
    mk[cv2.dilate(c, ell(3)) == 0] = bg
    cv2.watershed(rel3, mk)
    parts = []
    for t in range(1, bg):
        p = (mk == t) & (c > 0)
        p = cv2.morphologyEx(p.astype(np.uint8), cv2.MORPH_OPEN, ell(5)) > 0
        if p.sum() < FRAG_K * a_typ:
            return [comp], ""
        full = np.zeros_like(comp)
        full[y0:y1, x0:x1] = p
        parts.append(full)
    return parts, how


def solidity(p):
    cnt, _ = cv2.findContours(p.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return p.sum() / max(cv2.contourArea(cv2.convexHull(max(cnt, key=cv2.contourArea))), 1)


def split_rec(comp, raw, score, area, solid, depth=0, how=""):
    """делить, пока куски крупнее/невыпуклее нормы (до 3 уровней)"""
    if depth >= 3 or not (area > SPLIT_K * A_TYP or (area > 1.1 * A_TYP and solid < SPLIT_SOLID)):
        return [(comp, how)]
    ps, h = split_comp(comp, raw, score, A_TYP)
    if len(ps) < 2:
        return [(comp, how)]
    out = []
    for p in ps:
        out += split_rec(p, raw, score, p.sum(), solidity(p), depth + 1, (how + " " + h).strip())
    return out


def master(chg, dpark, thr):
    """амодальная маска и куски печенья из всех поз"""
    fr = _FR
    nchg = np.zeros(chg[0].shape, np.int16)
    nstr = np.zeros_like(nchg)
    nlid = np.zeros_like(nchg)
    for c, dp, t in zip(chg, dpark, thr):
        c = c.astype(np.float32)
        nchg += c > t
        nstr += c > T_STRONG
        nlid += dp.astype(np.float32) < T_LID
    cand = (nchg >= VOTE_MIN) & (nchg >= nlid) & fr.growroi
    seed = (nstr >= SEED_VOTES) & fr.seedroi
    seed = cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_OPEN, ell(5)) > 0
    raw = keep_seeded(cand, seed)
    m = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE, ell(CLOSE_K))
    m = fill_holes(m)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ell(OPEN_K))
    # оценка «насколько печенье»: 3-я по величине разность по позам
    st = np.sort(np.stack([c.astype(np.float32) for c in chg]), 0)
    score = st[-3]
    n, lb, sts, _ = cv2.connectedComponentsWithStats(m)
    parts = []
    for j in range(1, n):
        if sts[j, 4] < FRAG_K * A_TYP:
            continue
        comp = lb == j
        cnt, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solid = sts[j, 4] / max(cv2.contourArea(cv2.convexHull(max(cnt, key=cv2.contourArea))), 1)
        for p, how in split_rec(comp, raw, score, sts[j, 4], solid):
            if p.sum() >= FRAG_K * A_TYP:
                parts.append((p, how))
    return parts, {"nchg": nchg, "nlid": nlid, "score": score}


def noise_thr(c, excl):
    """адаптивный порог позы: медиана + NOISE_K·σ(MAD) ΔE на крышке вне печенья, в [T_MIN, T_MAX]"""
    v = c.astype(np.float32)[_FR.lid & ~excl & (c > 0)]
    if v.size < 1000:
        return T_MAX, 0.0
    med = float(np.median(v))
    sig = float(np.median(np.abs(v - med)) * 1.4826)
    return float(np.clip(med + NOISE_K * sig, T_MIN, T_MAX)), sig


def box_in_cam(part, Hc):
    """контур куска из кропа -> кадр камеры (амодальная рамка, обрезанная кадром)"""
    cnt, _ = cv2.findContours(part.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.vstack([c.reshape(-1, 2) for c in cnt]).astype(np.float32)
    q = cv2.perspectiveTransform(pts[None], np.linalg.inv(Hc))[0]
    x1, y1 = q.min(0)
    x2, y2 = q.max(0) + 1
    return [float(np.clip(x1, 0, W)), float(np.clip(y1, 0, H)), float(np.clip(x2, 0, W)), float(np.clip(y2, 0, H))]


def visibility(parts, chg, imgs):
    """доля пикселей куска, видимых в каждой позе: «изменилось» ИЛИ цвет печенья сохранился
    (в тени робота печенье и крышка темнеют вместе и разность падает, а цветность — нет;
    штанга/платформа над печеньем — серые/белые/чёрные, цветность другая)"""
    det = np.zeros((len(parts), 9))
    for i, (p, _) in enumerate(parts):
        ys, xs = np.nonzero(p)
        sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        pm = p[sl]
        I = np.stack([im[sl].astype(np.float32) for im in imgs])[:, pm]          # 9×n×3
        C = np.stack([c[sl].astype(np.float32) for c in chg])[:, pm] > T_VIS   # 9×n
        ch = (I + 3) / (I.sum(-1, keepdims=True) + 9)
        Y = I.mean(-1)
        with np.errstate(all="ignore"):
            import warnings
            warnings.simplefilter("ignore")
            ref = np.nanmedian(np.where(C[..., None], ch, np.nan), 0)
            yref = np.nanmedian(np.where(C, Y, np.nan), 0)
            cd = np.sqrt(((ch - ref[None]) ** 2).sum(-1))
            ratio = Y / (yref[None] + 1e-3)
            same = (cd < VIS_CHROMA) & (ratio > 0.3) & (ratio < 1.3)
        same &= np.isfinite(cd)
        vis = C | same
        det[i] = vis.mean(1)
    return det


def run_a(L):
    t0 = time.time()
    fr = _FR
    chg, dpark, Hs, infos, imgs = [], [], [], [], []
    cache = Path(CACHE) / f"{L}_A.pkl" if CACHE else None
    if cache and cache.exists():
        chg, dpark, Hs, infos, imgs = pickle.loads(cache.read_bytes())
    else:
        for k in POSES:
            c, dp, Hn, info, iw = pose_maps(L, k)
            chg.append(c), dpark.append(dp), Hs.append(Hn), infos.append(info), imgs.append(iw)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(pickle.dumps((chg, dpark, Hs, infos, imgs)))
    # проход 1: пороги с запасом, мастер; проход 2: пороги по шуму вне найденного печенья
    thr = [T_MAX] * 9
    parts, aux = master(chg, dpark, thr)
    excl = np.zeros(chg[0].shape, bool)
    for p, _ in parts:
        excl |= p
    excl = cv2.dilate(excl.astype(np.uint8), ell(31)) > 0
    tn = [noise_thr(c, excl) for c in chg]
    thr = [t for t, _ in tn]
    parts, aux = master(chg, dpark, thr)
    aux["parts"] = parts
    det = visibility(parts, chg, imgs)
    res = {}
    for k in POSES:
        boxes = []
        for i, (p, how) in enumerate(parts):
            best = np.sort(det[i])[-3:].mean()
            vis = float(min(1.0, det[i, k] / max(best, 1e-6)))
            b = box_in_cam(p, Hs[k])
            boxes.append(b + [round(vis, 3)])
        res[k] = boxes
    meta = {
        "parts": [{"area": int(p.sum()), "split": how, "det": det[i].round(2).tolist()}
                  for i, (p, how) in enumerate(parts)],
        "thr": [round(t, 1) for t in thr], "noise_sigma": [round(n, 2) for _, n in tn],
        "poses": infos, "sec": round(time.time() - t0, 1),
    }
    return res, meta, aux


# ═══════════════════════════════════════════════════════════════════════
# КАМЕРА B
# ═══════════════════════════════════════════════════════════════════════

_HAB = None   # поза -> (H: опорный кадр A (L99/A_008) -> L99/B_k по плоскости крышки, как найдено)


def _corners(img):
    mk = find_aruco(img)
    return {i: np.array(mk[i]["corners"], np.float32) for i in (1, 2, 3, 4) if i in mk}


def _refine_ab(H0, A8, Bk, it=3):
    """уточнить A->B: A, перенесённый в вид B, против самого B (SIFT по крышке, RANSAC);
    повторять, пока растёт число совпадений"""
    lid = np.zeros((H, W), np.uint8)
    cv2.fillPoly(lid, [_FR.poly(1.2).astype(np.int32)], 255)
    best = (None, 0)
    Hc = H0
    for _ in range(it):
        lidB = cv2.warpPerspective(lid, Hc, (W, H))
        lidB[:B_TOP] = 0
        if lidB.sum() < 255 * 20000:
            break
        Aw = cv2.warpPerspective(A8, Hc, (W, H))
        H1, ni = match_h(SIFT.detectAndCompute(gray(Aw), lidB),
                         SIFT.detectAndCompute(gray(Bk), cv2.dilate(lidB, ell(61))), thr=4.0)
        if H1 is None or ni <= best[1]:
            break
        Hc = H1 @ Hc
        best = (Hc, ni)
    if best[1] < 20:
        return None, best[1]
    return best


def h_ab_all():
    """гомографии A->B для всех поз: начало по меткам 1–4 в L99/B_k (если их там нет — по
    уточнённой гомографии другой позы, лучшая по числу совпадений), уточнение SIFT"""
    global _HAB
    if _HAB is not None:
        return _HAB
    A8 = imread(EMPTY, "A", 8)
    ca = _corners(A8)
    Bs = {k: imread(EMPTY, "B", k) for k in POSES}
    _HAB = {}
    for k in POSES:
        cb = _corners(Bs[k])
        ids = [i for i in cb if i in ca]
        if not ids:
            continue
        H0, _ = cv2.findHomography(np.vstack([ca[i] for i in ids]), np.vstack([cb[i] for i in ids]), 0)
        Hr, ni = _refine_ab(H0, A8, Bs[k])
        _HAB[k] = (Hr, f"aruco{ids}+sift{ni}") if Hr is not None else (H0, f"aruco{ids}")
    for k in POSES:
        if k in _HAB:
            continue
        best = (None, 0, "")
        for j, (Hj, _) in list(_HAB.items()):
            Hr, ni = _refine_ab(Hj, A8, Bs[k])
            if Hr is not None and ni > best[1]:
                best = (Hr, ni, f"from{j}+sift{ni}")
        if best[0] is not None and best[1] >= 40:
            _HAB[k] = (best[0], best[2])
    return _HAB


def b_diff(L, k):
    """разность Lnn/B_k с пустой L99/B_k (половинное разрешение) и гомография L99/B_k -> Lnn/B_k"""
    e = imread(EMPTY, "B", k)
    im = imread(L, "B", k)
    roi = np.zeros((H, W), np.uint8)
    roi[B_TOP:] = 255                        # крышка/пол — ниже присоски
    Hm, ni = match_h(SIFT.detectAndCompute(gray(e), roi), SIFT.detectAndCompute(gray(im), roi), thr=3.0)
    if Hm is None or ni < 30:
        Hm = None
    E_raw = e.astype(np.float32)
    Ew = cv2.warpPerspective(e, Hm, (W, H)).astype(np.float32) if Hm is not None else E_raw
    sc = B_SC
    rs = lambda x: cv2.resize(x, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    Is, Ews, Ers = rs(im.astype(np.float32)), rs(Ew), rs(E_raw)
    ms = rs((roi > 0).astype(np.uint8)) > 0
    d1, _, _ = compare(Is, Ews, ms & (Ews.max(2) > 0))
    d2, _, _ = compare(Is, Ers, ms)          # против несдвинутого: присоска/провода в кадре B
    d = np.minimum(d1, d2)
    d[~np.isfinite(d)] = 0
    d[~ms] = 0
    seed = cv2.morphologyEx((d > B_T_SEED).astype(np.uint8), cv2.MORPH_OPEN, ell(5))
    m = keep_seeded(d > B_T, seed).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ell(3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(B_CLOSE))
    m = fill_holes(m)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ell(B_OPEN))
    return d, m > 0, Hm, ni, Is


def run_b(L, k, parts):
    """B: куски мастера A переносятся в кадр B по плоскости крышки (метки + SIFT), разность с
    пустой L99/B_k уточняет, где печенье в B (верх и ближний бок), и делит слипшиеся по «ядрам»
    перенесённых кусков. Видимость = доля перенесённого куска в кадре (в B робот печенье не
    закрывает). Без гомографии A->B — запасной путь: компоненты разности целиком."""
    d, m, Hm, ni, Is = b_diff(L, k)
    sc = B_SC
    hs, ws = m.shape
    hab = h_ab_all().get(k)
    info = {"sift_inl": ni, "hab": hab[1] if hab else None}
    boxes = []
    if hab is None or Hm is None:
        info["mode"] = "fallback"
        lab = to_lab(Is)
        n, lb, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        for j in range(1, n):
            if st[j, 4] < B_AREA_MIN * sc * sc:
                continue
            reg = lb == j
            if float(np.median(lab[..., 2][reg])) < B_YELLOW:
                continue
            x, y, w, h = st[j, :4]
            boxes.append([x / sc, y / sc, (x + w) / sc, (y + h) / sc, 1.0])
        return boxes, info
    info["mode"] = "A->B"
    Ht = np.diag([sc, sc, 1.0]) @ Hm @ hab[0] @ np.linalg.inv(_FR.T)   # кроп A -> B (половинное)
    # знак гомографии: у меток крышки (заведомо перед камерой) w > 0
    c0 = _FR.c0 - [_FR.x0, _FR.y0]
    if (Ht @ np.array([c0[0], c0[1], 1.0]))[2] < 0:
        Ht = -Ht
    foot, vis = [], []
    for p, _ in parts:
        cnt, _ = cv2.findContours(p.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnt, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        q = (Ht @ np.c_[c, np.ones(len(c))].T).T
        if (q[:, 2] <= 1e-6).any():          # за камерой / за горизонтом — не видно
            foot.append(None), vis.append(0.0)
            continue
        q = q[:, :2] / q[:, 2:]
        area = cv2.contourArea(q.astype(np.float32))
        if area < 1 or np.abs(q).max() > 1e5:
            foot.append(None), vis.append(0.0)
            continue
        f = np.zeros((hs, ws), np.uint8)
        cv2.fillPoly(f, [np.round(q).astype(np.int32)], 1)
        foot.append(f > 0)
        vis.append(float(min(1.0, f.sum() / area)))
    # ядра следов — маркеры водораздела по маске разности
    live = [i for i, f in enumerate(foot) if f is not None and f.sum() > 30]
    mk = np.zeros((hs, ws), np.int32)
    allf = np.zeros((hs, ws), np.uint8)
    for t, i in enumerate(live):
        dt = cv2.distanceTransform(foot[i].astype(np.uint8), cv2.DIST_L2, 5)
        mk[(dt > 0.45 * dt.max())] = t + 1
        allf |= foot[i].astype(np.uint8)
    dom = m & (cv2.dilate(allf, ell(B_MARGIN)) > 0)
    bg = len(live) + 1
    mk[~dom & (mk == 0)] = bg
    rel = 255 - np.clip(cv2.GaussianBlur(d, (0, 0), 2.0) * 4, 0, 255).astype(np.uint8)
    cv2.watershed(cv2.cvtColor(rel, cv2.COLOR_GRAY2BGR), mk)
    for t, i in enumerate(live):
        f = foot[i]
        r = (mk == t + 1) & dom
        if r.sum() >= 0.3 * f.sum():
            reg = r | f
        else:
            reg = f
        ys, xs = np.nonzero(reg)
        fy, fx = np.nonzero(f)
        # не дальше B_GROW от следа (тени, соседи)
        gx, gy = B_GROW * (fx.max() - fx.min() + 1), B_GROW * (fy.max() - fy.min() + 1)
        x1 = max(xs.min(), fx.min() - gx, 0)
        y1 = max(ys.min(), fy.min() - gy, 0)
        x2 = min(xs.max() + 1, fx.max() + 1 + gx, ws)
        y2 = min(ys.max() + 1, fy.max() + 1 + gy, hs)
        if min(x2 - x1, y2 - y1) / sc < B_EDGE_MIN:
            continue
        boxes.append([x1 / sc, y1 / sc, x2 / sc, y2 / sc, round(vis[i], 3)])
    # куски разности без следа A — не печенье из мастера (провод, тень); только счёт для отчёта
    n, lb, st, _ = cv2.connectedComponentsWithStats((m & (cv2.dilate(allf, ell(B_MARGIN)) == 0)).astype(np.uint8))
    info["orphans"] = int(sum(1 for j in range(1, n) if st[j, 4] >= B_AREA_MIN * sc * sc))
    return boxes, info


# ═══════════════════════════════════════════════════════════════════════
# ВЫХОД
# ═══════════════════════════════════════════════════════════════════════

def yolo(b):
    x1, y1, x2, y2 = b[:4]
    return f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def write_pose(L, cam, k, boxes):
    lab_dir = OUT / "labels" / L
    pv_dir = OUT / "preview" / L
    lab_dir.mkdir(parents=True, exist_ok=True)
    pv_dir.mkdir(parents=True, exist_ok=True)
    vmin = VIS_MIN if cam == "A" else VIS_MIN_B
    kept = [b for b in boxes if b[4] >= vmin and b[2] - b[0] >= 4 and b[3] - b[1] >= 4]
    (lab_dir / f"{cam}_{k}.txt").write_text("".join(yolo(b) + "\n" for b in kept))
    im = imread(L, cam, k)
    for b in boxes:
        ok = b[4] >= vmin
        col = (0, 230, 0) if ok else (0, 0, 255)
        p1, p2 = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
        cv2.rectangle(im, p1, p2, col, 3 if ok else 1)
        cv2.putText(im, f"{b[4]:.2f}", (p1[0] + 3, p1[1] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    cv2.putText(im, f"{L} {cam}_{k}  boxes={len(kept)}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    cv2.imwrite(str(pv_dir / f"{cam}_{k}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return len(kept)


def job(args):
    L, cams = args
    out = {"L": L, "boxes": {}, "meta": {}}
    res, meta, aux = run_a(L)               # B опирается на мастер A
    if "A" in cams:
        out["meta"]["A"] = meta
        for k in POSES:
            out["boxes"][f"A_{k}"] = [[round(v, 1) for v in b[:4]] + [b[4]] for b in res[k]]
            write_pose(L, "A", k, res[k])
        dbg = OUT / "debug"
        dbg.mkdir(parents=True, exist_ok=True)
        sc = np.clip(aux["score"] * 5, 0, 255).astype(np.uint8)
        cv2.imwrite(str(dbg / f"{L}_A_score.jpg"), sc)
    if "B" in cams:
        out["meta"]["B"] = {}
        for k in POSES:
            bx, info = run_b(L, k, aux["parts"])
            out["meta"]["B"][k] = info
            out["boxes"][f"B_{k}"] = [[round(v, 1) for v in b[:4]] + [b[4]] for b in bx]
            write_pose(L, "B", k, bx)
    print(f"{L}: готово", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layouts", nargs="*", default=LAYOUTS)
    ap.add_argument("--cams", default="AB")
    ap.add_argument("-j", type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(a.j, initializer=_init) as pool:
        outs = pool.map(job, [(L, a.cams) for L in a.layouts], chunksize=1)
    bj_path = OUT / "boxes.json"
    allb = json.loads(bj_path.read_text()) if bj_path.exists() else {}
    sm_path = OUT / "summary.json"
    summ = json.loads(sm_path.read_text()) if sm_path.exists() else {"layouts": {}}
    for o in outs:
        allb.setdefault(o["L"], {}).update(o["boxes"])
        cnt = {key: sum(1 for b in v if b[4] >= (VIS_MIN if key[0] == "A" else VIS_MIN_B))
               for key, v in o["boxes"].items()}
        summ["layouts"].setdefault(o["L"], {}).update({"count": cnt, "meta": o["meta"]})
    summ["thresholds"] = {
        "TOL_px": TOL, "BLUR_sigma": BLUR, "K_RATIO": K_RATIO, "T_change_dE": [T_MIN, T_MAX], "NOISE_K": NOISE_K,
        "T_STRONG": T_STRONG, "T_LID": T_LID, "VOTE_MIN": VOTE_MIN, "SEED_VOTES": SEED_VOTES,
        "A_TYP_px2": A_TYP, "FRAG_K": FRAG_K, "SPLIT_K": SPLIT_K, "VIS_MIN": VIS_MIN, "VIS_MIN_B": VIS_MIN_B, "T_VIS": T_VIS, "VIS_CHROMA": VIS_CHROMA,
        "B_T": [B_T, B_T_SEED], "B_AREA_MIN": B_AREA_MIN, "B_MARGIN": B_MARGIN, "B_GROW": B_GROW,
    }
    bj_path.write_text(json.dumps(allb, ensure_ascii=False))
    sm_path.write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=lambda x: None))
    print("\nрамок в разметке (A: видимость >= %.2f, B: >= %.2f)" % (VIS_MIN, VIS_MIN_B))
    print("раскладка  A_0  A_8  A_1..7              B_0..8")
    for L in sorted(summ["layouts"]):
        c = summ["layouts"][L].get("count", {})
        sw = " ".join(f"{c.get(f'A_{k}', '-')}" for k in range(1, 8))
        bb = " ".join(f"{c.get(f'B_{k}', '-')}" for k in POSES)
        print(f"  {L}      {c.get('A_0', '-'):>3}  {c.get('A_8', '-'):>3}  {sw:<20} {bb}")
    print(f"время {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
