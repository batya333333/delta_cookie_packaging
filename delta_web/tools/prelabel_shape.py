"""
Авторазметка печенья «по форме» (альтернатива ds_prelabel.py, пишет только в dataset/top_20261006/alt_shape/).

Всё делается в плоскости крышки (выпрямленный вид сверху, PPM px/мм), где печенье — прямоугольник
одного размера независимо от места в кадре A.
  1) плоскость: гомография L99/A_000 → мм по меткам 1–4 (совместная подгонка: каждая метка — квадрат 50 мм,
     их взаимное положение неизвестно);
  2) каждый кадр A сводится к плоскости по рисунку крышки (SIFT + MAGSAC). Робот висит на раме вместе
     с камерой и в кадре стоит на месте, а крышка «плавает» до ~40 px;
  3) пустая крышка M — консенсус кадров поз 1..7 (L99 и все раскладки; см. Empty). Штанги парковки —
     L99/A_000 против M, прямые полосы (линейное открытие + fitLine, на весь кадр);
  4) «изменилось» = отличие от всех трёх опор (L99 той же позы по крышке, L99 как снят, M):
     max(ΔE, угол оттенка) с гистерезисом. Парковки 0 и 8 вместе: C — печенье, U — под штангами
     (не знаем), E — пустая видимая крышка. Под штангами — подсказки поз 1..7 (штанги там в другом
     месте): «изменилось» в >= 2 позах и дотягивается до печенья парковки → C; совпало с M в >= 3 позах → E
     (ключ --park-only выключает; кандидаты всё равно только с парковки);
  5) типичное печенье (длина×ширина, мм) — медиана старшей моды чистых одиночных кусков всех раскладок;
  6) жадный подбор прямоугольников этого размера (свёртка карт с повёрнутым прямоугольником: ΣC − β·ΣE −
     ε·ΣU − γ·ΣC в кольце снаружи): слипшиеся куски делятся, обрезанные штангой достраиваются; края
     подгоняются к видимым краям печенья (snap_rect), невидимый край — по типичному размеру. Что осталось
     непокрытым — обломки/нетипичные (minAreaRect остатка; куски по разные стороны штанги сливаются);
     b* (желтизна) в рамке < COOKIE_B_MIN — тень/кабель, выкидывается;
  7) рамки (повёрнутые, в мм) переносятся во все позы гомографией кадра. Видимость позы k = доля
     пикселей печенья (изменившихся хоть в одной позе), изменившихся и в позе k; рамка амодальная,
     обрезана кадром; < VIS_MIN — в позе не ставим.
Камера B (на платформе, вид почти вдоль крышки): гомография «плоскость → B» по меткам в кадре B
(или от той же позы другой раскладки) + уточнение SIFT по M, нарисованной в вид B; фокус — из всех
гомографий; печенье — коробка высотой COOKIE_H_MM, 8 углов в кадр B. Видимость B = доля проекции
в кадре, не под плитой платформы и не за ближним печеньем. Кадры B без гомографии не размечаются.

Выход (dataset/top_20261006/alt_shape/):
  labels/<Lnn>/{A,B}_<k>.txt   YOLO, класс 0, весь кадр 1920×1080
  boxes.json                   {"Lnn": {"A_k": [[x1,y1,x2,y2,видимость], ...], "B_k": [...]}}
  details.json                 рамки в мм (вид cookie/piece, оценки, видимость по позам), гомографии B, пороги
  preview/<Lnn>/{A,B}_<k>.jpg  зелёные — печенье, голубые — обломки/нетипичные, красные тонкие — отброшены
  summary.json                 счёт по раскладкам (парковка 0 и 8), отдельные подборы 0/8 и их совпадение

  python3 tools/prelabel_shape.py                     # L01..L12, камеры A и B (~10 мин)
  python3 tools/prelabel_shape.py L03 L09 --debug     # + alt_shape/debug/<Lnn>_plane.jpg
  python3 tools/prelabel_shape.py --cams A --park-only
"""
import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from computer_vision.multi_cam import find_aruco  # noqa: E402

DATASET = ROOT / "dataset" / "top_20261006"
OUT = DATASET / "alt_shape"
EMPTY = "L99"
LAYOUTS = [f"L{i:02d}" for i in range(1, 13)]
POSES = range(9)
PARK = (0, 8)
LID_IDS = (1, 2, 3, 4)
MARK_MM = 50.0

# ── пороги ──
PPM = 2.0             # px/мм в плоскости крышки (в кадре A ~1.7 px/мм)
MARGIN_MM = 70.0      # поле вокруг меток: печенье свисает с края крышки
TOL = 2               # px плоскости: ΔE с ближайшим в окне ±TOL (остаток совмещения, JPEG)
DE_HI, DE_LO = 20.0, 12.0   # ΔE: зерно / рост «изменилось» (гистерезис)
DE_ROBOT = 18.0       # ΔE: L99/A_0 против M → штанги парковки
K_ANG = 2.0           # угол оттенка RGB (градусы) → в шкалу ΔE (печенье в тени платформы)
ANG_MIN_V = 30        # угол — где оба пикселя светлее (0..255)
NEG_DE = 8.0          # под штангами парковки «пусто», если в позе 1..7 пиксель совпал с M ближе этого
NEG_POSES = 3         # ... хотя бы в стольких позах
COOKIE_B_MIN = 18.0   # медиана b* (желтизна, Lab) видимого печенья в рамке: ниже — тень/кабель на полу
COOKIE_H_MM = 8.0     # B: высота печенья (коробка для проекции)
B_STATIC_MAD = 6.0    # B: неподвижное в кадре (плита платформы) — разброс по всем кадрам B меньше этого
B_MIN_INL = 20        # B: уточнение гомографии — инлаеров SIFT не меньше
B_MIN_W, B_MIN_H = 16, 10   # B: рамка меньше — не ставим (печенье у горизонта)
B_RIG_OK_PX = 25.0    # B: установка (без уточнения) годится, если с хорошими кадрами расходится меньше, px
BETA = 1.5            # вес пустой видимой крышки в W (печенье +1, «не знаем» 0)
ANG_STEP = 3          # градусы, грубый подбор
FIT_SEEN = 0.30       # принять прямоугольник: видно печенья >= доли площади (иначе догадка под штангой)
FIT_EMPTY = 0.15      # ... пустой видимой крышки внутри <= доли площади
FIT_PURE = 0.80       # ... среди видимого внутри печенья >= доли
U_EPS = 0.02          # вес «не знаем» (чуть отрицательный: не уезжать под штангу без нужды)
OVERLAP_PX = 3        # соседние прямоугольники могут заходить друг в друга на столько px
CLEAN_FILL = 0.88     # чистый кусок для типичного размера: площадь / minAreaRect
FIT_DS = 2            # грубый подбор в 2 раза мельче плоскости
FIT_COARSE = 0.96     # грубый подбор — чуть меньше типичного (углы печенья скруглены), края потом snap_rect
RING_MM = (2.0, 5.0)  # кольцо снаружи прямоугольника: печенье там — штраф (разводит касающиеся)
GAMMA = 0.6           # вес печенья в кольце
SNAP_OUT_K = 0.12     # край может уйти наружу на долю типичного размера
ROD_GAP_MM = 45.0     # обломки по разные стороны штанги: дотянуться через неё не дальше
PIECE_MERGE_K = 1.12  # слитый через штангу кусок не больше типичного печенья ×
FILL_POSES = 2        # дорисовка под штангами: «изменилось» хотя бы в стольких позах 1..7
ROI_MM = 40.0         # поиск печенья: крышка (метки + 15 мм) + столько мм (свисает с края)
TRIM_MAX = 0.45       # подрезка стороны до этой доли (обломок, принятый целым)
PIECE_MIN_K = 0.10    # обломок: площадь остатка >= доли типичного печенья
PIECE_SHORT_MM = 12.0 # ... и короткая сторона >= мм (полоски по краям — не печенье)
PIECE_FILL = 0.55     # ... и заполняет свой minAreaRect не меньше (не тонкая кривая полоса)
VIS_MIN = 0.5         # видимость ниже — в позе не ставим
SIZE_DEFAULT = (80.8, 58.9)  # мм, если чистых кусков не нашлось (так вышло на L01..L12)
CONS_DE = 10.0        # ΔE: кадры «согласны» о пикселе пустой крышки
ROD_LEN = 151         # px кадра: линейный элемент для штанг парковки
ROD_GROW = 9          # px кадра: запас вокруг штанг (крышка между съёмками плавает до ~5 px)

SIFT = cv2.SIFT_create(nfeatures=12000, contrastThreshold=0.02)
BF = cv2.BFMatcher()
DEBUG = False


def ell(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


_cache = {}


def imread(L, name):
    key = (L, name)
    if key not in _cache:
        im = cv2.imread(str(DATASET / L / f"{name}.jpg"))
        if im is None:
            raise SystemExit(f"нет кадра {L}/{name}")
        _cache[key] = im
    return _cache[key]


def lab(img):
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


# ═══════════════════════════════════════════════════════════════════════
# ПЛОСКОСТЬ КРЫШКИ
# ═══════════════════════════════════════════════════════════════════════

def lid_marks(img):
    out = {}
    for i, ms in find_aruco(img, every=True).items():
        if i in LID_IDS:
            m = max(ms, key=lambda m: m["side"])
            out[i] = np.array(m["corners"], np.float64)
    return out


def plane_from_marks(marks):
    """
    Гомография кадр → мм: каждая метка — квадрат 50 мм (углы в порядке ArUco), место и поворот
    меток 2..4 неизвестны (подгоняются), метка 1 задаёт начало. Затем ось x — от метки 3 к 4.
    """
    loc = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float64) * MARK_MM / 2
    ids = sorted(marks)
    H0, _ = cv2.findHomography(marks[ids[0]], loc)
    p0 = list(H0.ravel()[:8] / H0[2, 2])
    for i in ids[1:]:
        q = cv2.perspectiveTransform(marks[i][None], H0)[0]
        c = q.mean(0); v = q[1] - q[0]
        p0 += [c[0], c[1], np.arctan2(v[1], v[0])]

    def res(p):
        H = np.append(p[:8], 1.0).reshape(3, 3)
        r = [cv2.perspectiveTransform(marks[ids[0]][None], H)[0] - loc]
        for j, i in enumerate(ids[1:]):
            tx, ty, th = p[8 + 3 * j: 11 + 3 * j]
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            r.append(cv2.perspectiveTransform(marks[i][None], H)[0] - (loc @ R.T + [tx, ty]))
        return np.concatenate(r).ravel()

    sol = least_squares(res, np.array(p0), x_scale="jac")
    H = np.append(sol.x[:8], 1.0).reshape(3, 3)
    rms = float(np.sqrt(np.mean(sol.fun ** 2)))
    # ось x вдоль нижнего края крышки (метка 3 → 4), если обе есть
    cen = {i: cv2.perspectiveTransform(marks[i][None], H)[0].mean(0) for i in ids}
    if 3 in cen and 4 in cen:
        v = cen[4] - cen[3]; a = -np.arctan2(v[1], v[0])
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        H = R @ H
    return H, rms


class Plane:
    """Холст плоскости: мм → px (PPM), рамка — метки + поле MARGIN_MM."""

    def __init__(self, ref_img):
        marks = lid_marks(ref_img)
        if len(marks) < 3:
            raise SystemExit(f"на опорном кадре меток крышки {sorted(marks)} — мало")
        Hmm, self.rms = plane_from_marks(marks)
        pts = np.concatenate([cv2.perspectiveTransform(q[None], Hmm)[0] for q in marks.values()])
        lo = pts.min(0) - MARGIN_MM; hi = pts.max(0) + MARGIN_MM
        S = np.array([[PPM, 0, -lo[0] * PPM], [0, PPM, -lo[1] * PPM], [0, 0, 1]])
        self.ref2pl = S @ Hmm                     # кадр L99/A_000 → px плоскости
        self.size = (int(np.ceil((hi[0] - lo[0]) * PPM)), int(np.ceil((hi[1] - lo[1]) * PPM)))
        self.marks_pl = {i: cv2.perspectiveTransform(q[None], self.ref2pl)[0] for i, q in marks.items()}

    def warp(self, img, img2pl, interp=cv2.INTER_LINEAR, border=0):
        return cv2.warpPerspective(img, img2pl, self.size, flags=interp, borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=border)


# ═══════════════════════════════════════════════════════════════════════
# СОВМЕЩЕНИЕ ПО КРЫШКЕ
# ═══════════════════════════════════════════════════════════════════════

def feats(img, mask):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return SIFT.detectAndCompute(g, mask)


def match_h(fa, fb, min_inl=25):
    """Гомография a→b по SIFT (Лоу 0.8, MAGSAC 2.5 px): (H, инлаеры, rms)."""
    (ka, da), (kb, db) = fa, fb
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None, 0, None
    good = [p[0] for p in BF.knnMatch(da, db, k=2) if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < min_inl:
        return None, len(good), None
    A = np.float32([ka[g.queryIdx].pt for g in good]); B = np.float32([kb[g.trainIdx].pt for g in good])
    H, inl = cv2.findHomography(A, B, cv2.USAC_MAGSAC, 2.5, maxIters=10000, confidence=0.9999)
    if H is None:
        return None, 0, None
    inl = inl.ravel().astype(bool)
    r = cv2.perspectiveTransform(A[inl][None], H)[0] - B[inl]
    rms = float(np.sqrt((r ** 2).sum(1).mean())) if inl.any() else None
    return (H if inl.sum() >= min_inl else None), int(inl.sum()), rms


class Reg:
    """
    Гомографии «кадр → плоскость» для всех кадров A. Опора — L99/A_000 (её признаки только на крышке
    и без робота). Робот в кадре неподвижен, крышка плавает, поэтому признаки кадра тоже берём вне
    робота той же позы (маска робота из L99, после первого прохода).
    """

    def __init__(self, pl: Plane):
        self.pl = pl
        ref = imread(EMPTY, "A_000")
        lid_pl = np.zeros(pl.size[::-1], np.uint8)
        hull = cv2.convexHull(np.concatenate(list(pl.marks_pl.values())).astype(np.float32))
        cv2.fillConvexPoly(lid_pl, hull.round().astype(np.int32), 1)
        lid_pl = cv2.dilate(lid_pl, ell(int(30 * PPM) | 1))
        self.lid_pl = lid_pl                       # крышка с полем 15 мм (печенье бывает и за краем)
        self.pl2ref = np.linalg.inv(pl.ref2pl)
        self.lid_ref = cv2.warpPerspective(lid_pl, self.pl2ref, ref.shape[1::-1], flags=cv2.INTER_NEAREST)
        self.ref_img = ref
        self.ref_f = None
        self.H = {}                                # (L, k) → кадр → плоскость
        self.info = {}
        self.frame_f = {}

    def set_ref_mask(self, robot_ref):
        m = self.lid_ref.copy()
        if robot_ref is not None:
            m[cv2.dilate(robot_ref, ell(15)) > 0] = 0
        self.ref_f = feats(self.ref_img, m * 255)

    def register(self, L, k):
        key = (L, k)
        if key not in self.frame_f:
            img = imread(L, f"A_{k:03d}")
            # признаки кадра: область крышки с запасом на «плавание» (~60 px)
            m = cv2.dilate(self.lid_ref, ell(121))
            self.frame_f[key] = feats(img, m * 255)
        if self.ref_f is None:
            self.set_ref_mask(None)
        H, n, rms = match_h(self.frame_f[key], self.ref_f)
        if H is not None:                          # крышка плавает на десятки px, не больше
            c = np.float32([[[600, 300], [1300, 300], [600, 900], [1300, 900]]])
            if np.abs(cv2.perspectiveTransform(c, H) - c).max() > 90:
                H = None
        if H is None:
            raise SystemExit(f"{L}/A_{k}: не совместился с пустой крышкой (инлаеров {n})")
        self.H[key] = self.pl.ref2pl @ H
        self.info[key] = {"inl": n, "rms": round(rms, 2)}
        return self.H[key]


# ═══════════════════════════════════════════════════════════════════════
# ЯРКОСТЬ, РАЗНОСТЬ
# ═══════════════════════════════════════════════════════════════════════

def gain_fit(src, dst, mask):
    """По каналам dst ≈ g·src на mask (медиана отношений, потом по инлаерам: печенье, робот — выбросы)."""
    sel = (mask > 0) & (src.min(2) > 40) & (dst.min(2) > 40)
    x_all = src[sel].astype(np.float32); y_all = dst[sel].astype(np.float32)
    if len(x_all) < 500:
        return [(1.0, 0.0)] * 3
    if len(x_all) > 200000:
        idx = np.random.default_rng(0).choice(len(x_all), 200000, replace=False)
        x_all, y_all = x_all[idx], y_all[idx]
    fit = []
    for ch in range(3):
        x, y = x_all[:, ch], y_all[:, ch]
        g = float(np.median(y / x))
        for _ in range(3):
            w = np.abs(y - g * x) < 0.08 * y + 4
            if w.sum() < 100:
                break
            g = float(np.median(y[w] / x[w]))
        fit.append((g, 0.0))
    return fit


def gain_apply(img, fit):
    out = img.astype(np.float32).copy()
    for ch, (g, o) in enumerate(fit):
        out[..., ch] = g * out[..., ch] + o
    return np.clip(out, 0, 255)


def delta_e(img, ref, tol=TOL):
    """
    Отличие каждого пикселя img от ближайшего по цвету пикселя ref в окне ±tol:
    max(ΔE76, K_ANG·угол между векторами RGB, градусы). Угол от освещённости не зависит: печенье в тени
    платформы на затенённой крышке по ΔE почти теряется (всё тёмное), по оттенку — нет. На тёмном
    (среднее < ANG_MIN_V) угол шумит — там только ΔE.
    """
    a, b = lab(img), lab(ref)
    fa = img.astype(np.float32) + 1.0; fb = ref.astype(np.float32) + 1.0
    ua = fa / np.sqrt((fa * fa).sum(2, keepdims=True)); ub = fb / np.sqrt((fb * fb).sum(2, keepdims=True))
    lit_a = img.astype(np.float32).mean(2) >= ANG_MIN_V
    lit_b = ref.astype(np.float32).mean(2) >= ANG_MIN_V
    h, w = a.shape[:2]
    pad = lambda x: cv2.copyMakeBorder(x, tol, tol, tol, tol, cv2.BORDER_REPLICATE)
    bp, ubp, lbp = pad(b), pad(ub), pad(lit_b.astype(np.uint8))
    best = None
    for dy in range(-tol, tol + 1):
        for dx in range(-tol, tol + 1):
            sl = (slice(tol + dy, tol + dy + h), slice(tol + dx, tol + dx + w))
            d = np.sqrt(((a - bp[sl]) ** 2).sum(2))
            if K_ANG:
                cos = (ua * ubp[sl]).sum(2)
                ang = np.sqrt(np.maximum(2.0 * (1.0 - cos), 0.0)) * 57.2958
                ang[~lit_a | (lbp[sl] == 0)] = 0
                d = np.maximum(d, K_ANG * ang)
            best = d if best is None else np.minimum(best, d)
    return best


def hyst(de, hi=DE_HI, lo=DE_LO, valid=None):
    """Гистерезис: области ΔE > lo, в которых есть ΔE > hi."""
    m = (de > lo).astype(np.uint8)
    if valid is not None:
        m &= valid
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ell(3))
    n, lb = cv2.connectedComponents(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lb[(de > hi) & (m > 0)])] = True
    keep[0] = False
    return keep[lb].astype(np.uint8)


# ═══════════════════════════════════════════════════════════════════════
# ПУСТАЯ КРЫШКА И РОБОТ (из L99)
# ═══════════════════════════════════════════════════════════════════════

class Empty:
    """
    M — пустая крышка в плоскости. Медиана девяти кадров L99 не годится: середину крышки робот закрывает
    в половине поз. Поэтому консенсус по кадрам поз 1..7 всех раскладок и L99: для каждого пикселя кандидат —
    значение одного из кадров-кандидатов, поддержка — сколько кадров совпадает с ним (ΔE < CONS_DE).
    Крышка видна в большинстве (поза × раскладка), робот позы k — в 13 кадрах одной позы, печенье — в
    одной раскладке. Парковки не голосуют: штанги парковки стоят в 26 кадрах и перебивают крышку под собой.
    Яркость кадров сведена к L99/A_000.
    rods — штанги парковки в координатах кадра.
    """

    def __init__(self, reg: Reg, layouts):
        self.reg = reg; pl = reg.pl
        keys = [(EMPTY, k) for k in POSES] + [(L, k) for L in layouts for k in POSES]
        cand = [(EMPTY, k) for k in POSES if k not in PARK] + [(L, k) for L in layouts for k in (1, 3, 5, 7)]
        full = np.full(imread(EMPTY, "A_000").shape[:2], 255, np.uint8)
        ref_w = None
        small, vsm, fits = {}, {}, {}
        for key in keys:
            L, k = key
            H = reg.H[key]
            w = pl.warp(imread(L, f"A_{k:03d}"), H)
            v = pl.warp(full, H, cv2.INTER_NEAREST) > 0
            if ref_w is None:
                ref_w = w; fit = [(1.0, 0.0)] * 3
            else:
                fit = gain_fit(w, ref_w, (v & (reg.lid_pl > 0)).astype(np.uint8))
            fits[key] = fit
            sm = cv2.resize(cv2.GaussianBlur(gain_apply(w, fit), (5, 5), 0), None, fx=0.5, fy=0.5,
                            interpolation=cv2.INTER_AREA)
            small[key] = lab(sm)
            vsm[key] = cv2.resize(v.astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST) > 0
        hs, ws = small[keys[0]].shape[:2]
        best_sup = np.full((hs, ws), -1.0, np.float32)
        best = np.zeros((hs, ws, 3), np.float32)
        vote = [key for key in keys if key[1] not in PARK]
        for c in cand:
            sup = np.zeros((hs, ws), np.float32)
            for key in vote:
                d = np.sqrt(((small[c] - small[key]) ** 2).sum(2))
                sup += (d < CONS_DE) & vsm[key]
            sup[~vsm[c]] = -1
            upd = sup > best_sup
            best_sup[upd] = sup[upd]; best[upd] = small[c][upd]
        # полное разрешение: среднее кадров, совпавших с победителем
        acc = np.zeros(pl.size[::-1] + (3,), np.float32); cnt = np.zeros(pl.size[::-1], np.float32)
        best_up = cv2.resize(best, pl.size, interpolation=cv2.INTER_LINEAR)
        for key in vote:
            L, k = key
            d = np.sqrt(((small[key] - best) ** 2).sum(2))
            s_ = cv2.resize(((d < CONS_DE) & vsm[key]).astype(np.uint8), pl.size, interpolation=cv2.INTER_NEAREST)
            w = gain_apply(pl.warp(imread(L, f"A_{k:03d}"), reg.H[key]), fits[key])
            acc += w * s_[..., None]; cnt += s_
        self.M = (acc / np.maximum(cnt, 1)[..., None]).astype(np.float32)
        self.cnt = cnt
        self.support = cv2.resize(best_sup, pl.size, interpolation=cv2.INTER_NEAREST)
        self.valid = (cnt >= 3).astype(np.uint8)
        self.rods = self._park_rods()

    def to_cam(self, k, L=EMPTY):
        """M в координатах кадра L/A_k."""
        H = np.linalg.inv(self.reg.H[(L, k)])
        img = imread(L, f"A_{k:03d}")
        return cv2.warpPerspective(self.M, H, img.shape[1::-1], flags=cv2.INTER_LINEAR)

    def _park_rods(self):
        """
        Штанги на парковке (координаты кадра; робот в кадре неподвижен — годится для всех раскладок).
        L99/A_000 против M: штанги — длинные прямые полосы; пятна там, где M испорчен роботом поз 1..7
        (середина крышки), отсекаются открытием линейным элементом 151 px по углам, где полос много.
        """
        img = imread(EMPTY, "A_000")
        Hi = np.linalg.inv(self.reg.H[(EMPTY, 0)])
        Mc = cv2.warpPerspective(self.M, Hi, img.shape[1::-1])
        roi = cv2.warpPerspective(cv2.dilate(self.reg.lid_pl, ell(81)), Hi, img.shape[1::-1], flags=cv2.INTER_NEAREST)
        m0 = ((delta_e(img, Mc) > DE_ROBOT) & (roi > 0)).astype(np.uint8)
        res = []
        for th in range(0, 180, 3):
            o = cv2.morphologyEx(m0, cv2.MORPH_OPEN, line_kernel(ROD_LEN, th))
            res.append((int(o.sum()), o))
        top = max(r[0] for r in res)
        u = np.zeros_like(m0)
        for n, o in res:
            if n > 0.15 * top:
                u |= o
        u = cv2.morphologyEx(u, cv2.MORPH_CLOSE, ell(15))
        # штанга прямая: по каждой полосе — прямая (fitLine) и ширина по длине; полоса закрашивается целиком,
        # иначе там, где M испорчен роботом, в маске дыра (штанга совпала с «пустой» M)
        out = np.zeros_like(u)
        n, lb, st, _ = cv2.connectedComponentsWithStats(u, connectivity=8)
        H_, W_ = u.shape
        yy, xx = np.mgrid[0:H_, 0:W_]
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < 3000:
                continue
            ys, xs = np.nonzero(lb == i)
            pts = np.stack([xs, ys], 1).astype(np.float32)
            vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            t = (xs - x0) * vx + (ys - y0) * vy
            dn = np.abs((xs - x0) * vy - (ys - y0) * vx)
            if t.max() - t.min() < 2 * ROD_LEN:
                out[lb == i] = 1                       # не вытянутая — как есть
                continue
            # полуширина вдоль штанги: 95-й перцентиль по участкам, линейно по t
            bins = np.linspace(t.min(), t.max(), 9)
            tc, hw = [], []
            for b0, b1 in zip(bins[:-1], bins[1:]):
                sel = (t >= b0) & (t < b1)
                if sel.sum() > 200:
                    tc.append((b0 + b1) / 2); hw.append(np.percentile(dn[sel], 95))
            k_, b_ = np.polyfit(tc, hw, 1) if len(tc) >= 3 else (0.0, float(np.percentile(dn, 95)))
            T = (xx - x0) * vx + (yy - y0) * vy
            D = np.abs((xx - x0) * vy - (yy - y0) * vx)
            # штанги парковки проходят через весь кадр (от платформы за краем крышки до края кадра) —
            # полоса продлевается на весь кадр: печенье свисает с крышки и под штангой за её краем
            band = D <= k_ * np.clip(T, t.min(), t.max()) + b_ + 2
            out[band] = 1
            out[lb == i] = 1
        return cv2.dilate(out, ell(2 * ROD_GROW + 1))


def line_kernel(n, th):
    k = np.zeros((n, n), np.uint8); c = n // 2
    dx, dy = np.cos(np.radians(th)) * c, np.sin(np.radians(th)) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return k


# ═══════════════════════════════════════════════════════════════════════
# «ИЗМЕНИЛОСЬ» В ПЛОСКОСТИ
# ═══════════════════════════════════════════════════════════════════════

def plane_change(reg: Reg, emp: Empty, L, k, want_m=False):
    """
    ΔE кадра L/A_k против пустой крышки в плоскости: минимум по трём опорам —
    L99/A_k, совмещённый по крышке (та же поза, те же тени и пятна); L99/A_k как снят (робот на месте:
    в плоскость кладётся той же гомографией, что и кадр); M (чистая крышка у краёв робота).
    Печенье отличается от всех трёх. Возвращает (ΔE, в кадре[, ΔE против одной M]).
    """
    pl = reg.pl
    F = imread(L, f"A_{k:03d}"); E = imread(EMPTY, f"A_{k:03d}")
    HF, HE = reg.H[(L, k)], reg.H[(EMPTY, k)]
    ones = np.full(F.shape[:2], 255, np.uint8)
    Fp = pl.warp(F, HF)
    inF = pl.warp(ones, HF, cv2.INTER_NEAREST) > 0
    inE = pl.warp(ones, HE, cv2.INTER_NEAREST) > 0
    bg = (reg.lid_pl > 0) & inF & inE
    de = None
    for ref, ok in ((pl.warp(E, HE), inE), (pl.warp(E, HF), inF), (emp.M, emp.valid > 0)):
        fit = gain_fit(ref, Fp, (bg & ok).astype(np.uint8))
        d = delta_e(Fp, gain_apply(ref, fit))
        d[~ok] = 1e3
        de = d if de is None else np.minimum(de, d)
    de[~inF] = 0
    d[~inF] = 1e3                                    # d — последняя опора, M: для «пусто» под штангами
    if want_m:
        return de.astype(np.float32), inF.astype(np.uint8), d.astype(np.float32)
    return de.astype(np.float32), inF.astype(np.uint8)


def clean_change(de, inF):
    c = hyst(de, DE_HI, DE_LO, inF)
    c = cv2.morphologyEx(c, cv2.MORPH_OPEN, ell(5))
    c = cv2.morphologyEx(c, cv2.MORPH_CLOSE, ell(7))
    return fill_holes(c)


def fill_holes(m):
    h, w = m.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    inv = (m == 0).astype(np.uint8)
    cv2.floodFill(inv, ff, (0, 0), 0)
    return ((m > 0) | (inv > 0)).astype(np.uint8)


def park_maps(reg: Reg, emp: Empty, L, k):
    """Парковка: C — печенье, U — не знаем (штанги с запасом, вне кадра), E — пустая видимая крышка."""
    de, inF = plane_change(reg, emp, L, k)
    U = reg.pl.warp(emp.rods * 255, reg.H[(L, k)], cv2.INTER_NEAREST) > 0
    U |= inF == 0
    C = clean_change(de, inF) & ~U
    E = ~C & ~U
    return C.astype(np.uint8), U.astype(np.uint8), E.astype(np.uint8), de


# ═══════════════════════════════════════════════════════════════════════
# ТИПИЧНОЕ ПЕЧЕНЬЕ И ПОДБОР ПРЯМОУГОЛЬНИКОВ
# ═══════════════════════════════════════════════════════════════════════

def clean_pieces(C, U, roi):
    """Чистые одиночные куски: не касаются «не знаем», плотно заполняют свой minAreaRect. → [(длина, ширина) мм]."""
    near_u = cv2.dilate(U, ell(7))
    n, lb, st, _ = cv2.connectedComponentsWithStats(C & roi, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if area < (25 * PPM) ** 2:
            continue
        sub = (lb[y:y + h, x:x + w] == i).astype(np.uint8)
        if (near_u[y:y + h, x:x + w] & sub).any():
            continue
        cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(max(cs, key=cv2.contourArea))
        if area / max(rw * rh, 1) < CLEAN_FILL:
            continue
        lo, sh = max(rw, rh) / PPM, min(rw, rh) / PPM
        if 30 <= sh and lo <= 90 and lo / sh <= 1.6:
            out.append((lo, sh))
    return out


def rect_mask(shape, rect, grow=0.0):
    (cx, cy), (w, h), a = rect
    m = np.zeros(shape, np.uint8)
    box = cv2.boxPoints(((cx, cy), (max(w + 2 * grow, 1), max(h + 2 * grow, 1)), a))
    cv2.fillConvexPoly(m, np.round(box * 16).astype(np.int32), 1, lineType=cv2.LINE_8, shift=4)
    return m


def rect_kernel(w, h, ang):
    n = int(np.ceil(np.hypot(w, h))) | 1
    n += 2
    return rect_mask((n, n), ((n // 2, n // 2), (w, h), ang)).astype(np.float32)


def typical_size(sizes):
    """Типичное печенье (длина, ширина) мм: старшая мода длин (обломки мельче), медиана по ней."""
    if len(sizes) < 3:
        return SIZE_DEFAULT, 0
    a = np.array(sizes)
    top = np.percentile(a[:, 0], 80)
    sel = a[np.abs(a[:, 0] - top) <= 0.08 * top]
    return (float(np.median(sel[:, 0])), float(np.median(sel[:, 1]))), int(len(sel))


def wsum(Wmaps, rect):
    """ΣC, ΣE, ΣU и площадь внутри повёрнутого прямоугольника (полное разрешение)."""
    C, E, U = Wmaps
    m = rect_mask(C.shape, rect) > 0
    return float(C[m].sum()), float(E[m].sum()), float(U[m].sum()), float(m.sum())


class Fitter:
    """
    Жадный подбор прямоугольников типичного размера по картам парковки (в плоскости; грубо — в FIT_DS раз
    мельче, потом уточнение в полном разрешении). Очки прямоугольника: ΣC − β·ΣE − ε·ΣU − γ·ΣC в кольце
    снаружи (2..5 мм от края). Кольцо разводит слипшиеся печенья: прямоугольник посередине двух
    касающихся печений «режет» оба и получает печенье в кольце с двух сторон, а прижатый к краю — с одной.
    Принят, если видно печенья >= FIT_SEEN площади, пустого <= FIT_EMPTY, среди видимого печенья >= FIT_PURE.
    После выбора: печенье внутри «объяснено» (C=0), вход внутрь запрещён (E=3, с запасом OVERLAP_PX).
    Затем стороны подгоняются к краям (snap_rect): видимый край — по профилю C/E, край под штангой — по
    типичному размеру от противоположного.
    """

    def __init__(self, size_mm, ds=FIT_DS):
        self.size = size_mm; self.ds = ds
        self.kers = []
        w, h = size_mm[0] * PPM / ds * FIT_COARSE, size_mm[1] * PPM / ds * FIT_COARSE
        r0, r1 = RING_MM[0] * PPM / ds, RING_MM[1] * PPM / ds
        for a in range(0, 180, ANG_STEP):
            k = rect_kernel(w, h, a)
            ko = rect_kernel(w + 2 * r1, h + 2 * r1, a); ki = rect_kernel(w + 2 * r0, h + 2 * r0, a)
            n = ko.shape[0]; ring = ko - pad_to(ki, n)
            self.kers.append((a, pad_to(k, n), ring, float(k.sum())))

    @staticmethod
    def _conv(img, k):
        return cv2.filter2D(img, cv2.CV_32F, k, borderType=cv2.BORDER_CONSTANT)

    @staticmethod
    def _ok(sc, se, area):
        return (sc >= FIT_SEEN * area) & (se <= FIT_EMPTY * area) & (sc >= FIT_PURE * (sc + se))

    @staticmethod
    def _score(sc, se, su, sr):
        return sc - BETA * se - U_EPS * su - GAMMA * sr

    def fit(self, C, U, E):
        ds = self.ds
        full = [C.astype(np.float32), E.astype(np.float32), U.astype(np.float32)]
        Cw, Ew, Uw = [cv2.resize(x, (x.shape[1] // ds, x.shape[0] // ds), interpolation=cv2.INTER_AREA) for x in full]
        Cr = Cw.copy()                           # для кольца — исходное печенье (объяснённое тоже соседнее)
        rects = []
        if not (Cw > 0.5).any():
            return rects
        maps = [[self._conv(Cw, k), self._conv(Ew, k), self._conv(Uw, k), self._conv(Cr, r)] for _, k, r, _ in self.kers]
        Cf, Ef, Uf = full[0].copy(), full[1].copy(), full[2]
        ban = np.zeros(Cw.shape, bool)          # места, где полное разрешение не подтвердило
        tried = 0
        while len(rects) < 40 and tried < 80:
            tried += 1
            best = None
            for (a, k, r, area), (sc, se, su, sr) in zip(self.kers, maps):
                ok = self._ok(sc, se, area) & ~ban
                if not ok.any():
                    continue
                score = np.where(ok, self._score(sc, se, su, sr), -1e9)
                j = int(np.argmax(score)); v = float(score.flat[j])
                if best is None or v > best[0]:
                    yy, xx = divmod(j, score.shape[1])
                    best = (v, xx, yy, a, area)
            if best is None or best[0] <= 0.25 * best[4]:
                break
            _, xx, yy, a, _ = best
            rect0 = (((xx + 0.5) * ds - 0.5, (yy + 0.5) * ds - 0.5),
                     (self.size[0] * PPM * FIT_COARSE, self.size[1] * PPM * FIT_COARSE), float(a))
            rect, st = self._refine(rect0, (Cf, Ef, Uf), C)
            if rect is None:                     # в полном разрешении не прошёл — это место больше не предлагать
                cv2.circle(ban.view(np.uint8), (int(xx), int(yy)), 3, 1, -1)
                continue
            rects.append({"rect": rect, "kind": "cookie", **st})
            mf = rect_mask(Cf.shape, rect); mfi = rect_mask(Cf.shape, rect, grow=-OVERLAP_PX)
            Cf[mf > 0] = 0; Ef[mfi > 0] = 3.0
            (cx, cy), (w, h), a = rect
            cs = ((cx + 0.5) / ds - 0.5, (cy + 0.5) / ds - 0.5)
            ms = rect_mask(Cw.shape, (cs, (w / ds, h / ds), a))
            msi = rect_mask(Cw.shape, (cs, (w / ds, h / ds), a), grow=-OVERLAP_PX / ds)
            Cw[ms > 0] = 0; Ew[msi > 0] = 3.0
            self._update(maps, Cw, Ew, ms)
        return rects

    def _update(self, maps, Cw, Ew, m):
        ys, xs = np.nonzero(m)
        if not len(ys):
            return
        for (a, k, r, area), mp in zip(self.kers, maps):
            q = k.shape[0] // 2 + 1
            ry0, ry1 = max(ys.min() - q, 0), min(ys.max() + q + 1, Cw.shape[0])
            rx0, rx1 = max(xs.min() - q, 0), min(xs.max() + q + 1, Cw.shape[1])
            sy0, sy1 = max(ry0 - q, 0), min(ry1 + q, Cw.shape[0])
            sx0, sx1 = max(rx0 - q, 0), min(rx1 + q, Cw.shape[1])
            for idx, src in ((0, Cw), (1, Ew)):
                r_ = self._conv(np.ascontiguousarray(src[sy0:sy1, sx0:sx1]), k)
                mp[idx][ry0:ry1, rx0:rx1] = r_[ry0 - sy0: ry1 - sy0, rx0 - sx0: rx1 - sx0]

    def _refine(self, rect0, full, C0):
        """Полное разрешение: сдвиг ±3 px, угол ±2° по тем же очкам (без кольца), потом края — snap_rect."""
        (cx, cy), (w, h), a0 = rect0
        best = None
        for da in (-2, -1, 0, 1, 2):
            for dy in (-3, -1.5, 0, 1.5, 3):
                for dx in (-3, -1.5, 0, 1.5, 3):
                    r = ((cx + dx, cy + dy), (w, h), a0 + da)
                    sc, se, su, ar = wsum(full, r)
                    if not self._ok(sc, se, ar):
                        continue
                    v = sc - BETA * se - U_EPS * su
                    if best is None or v > best[0]:
                        best = (v, r)
        if best is None:
            return None, None
        r, how = snap_rect(best[1], full, (self.size[0] * PPM, self.size[1] * PPM))
        sc, se, su, ar = wsum(full, r)
        return r, {"seen": round(sc / ar, 3), "empty": round(se / ar, 3), "unknown": round(su / ar, 3), "snap": how}


def pad_to(k, n):
    m = (n - k.shape[0]) // 2
    return cv2.copyMakeBorder(k, m, n - k.shape[0] - m, m, n - k.shape[1] - m, cv2.BORDER_CONSTANT, value=0)


def snap_rect(rect, full, size_px):
    """
    Края прямоугольника к краям печенья. В системе прямоугольника профиль по линиям, параллельным
    стороне (средние 70% длины): печенье C против пустого E. Для каждой стороны край e (от центра)
    выбирается из [dim·(0.5−TRIM_MAX), dim·0.5 + SNAP_OUT] по максимуму Σ(C−E) от центра до e;
    сторона «не видна» (у типичного края видимого < 30%) — она ставится по типичному размеру от
    противоположной видимой; обе не видны — остаются. Так и обломок, принятый целым, получает свой размер.
    """
    C, E, U = full
    (cx, cy), (w, h), a = rect
    m = int(SNAP_OUT_K * max(w, h)) + 4
    n = int(np.ceil(max(w, h))) + 2 * m
    M = cv2.getRotationMatrix2D((cx, cy), a, 1.0)
    M[0, 2] += n / 2 - cx; M[1, 2] += n / 2 - cy
    warp = lambda x: cv2.warpAffine(np.minimum(x, 1.0), M, (n, n), flags=cv2.INTER_NEAREST)
    Cp, Ep = warp(C), warp(E)
    c0 = n / 2
    new = {}
    how = []
    for axis, dim, typ in ((0, w, size_px[0]), (1, h, size_px[1])):
        other = h if axis == 0 else w
        lo, hi = int(round(c0 - 0.35 * other)), int(round(c0 + 0.35 * other))
        if axis == 0:                                  # линии — столбцы, по строкам средней части
            pc, pe = Cp[lo:hi, :].sum(0), Ep[lo:hi, :].sum(0)
        else:
            pc, pe = Cp[:, lo:hi].sum(1), Ep[:, lo:hi].sum(1)
        L_ = max(hi - lo, 1)
        edges = {}
        for sgn in (-1, 1):
            e_min, e_max = int(dim * (0.5 - TRIM_MAX)), int(min(dim * 0.5 + SNAP_OUT_K * typ, n / 2 - 1))
            idx = np.clip(np.round(c0 + sgn * np.arange(0, e_max + 1)).astype(int), 0, n - 1)
            prof = pc[idx] - pe[idx]
            vis = (pc[idx] + pe[idx]) / L_
            cum = np.cumsum(prof)
            # дальше первой «невидимой» линии (штанга) край не ищем: что под ней — не знаем
            u_run = np.nonzero(vis[e_min:] < 0.3)[0]
            u_start = e_min + int(u_run[0]) if len(u_run) else None
            hi_ = e_max if u_start is None else min(e_max, u_start)
            if hi_ <= e_min:
                edges[sgn] = None
                continue
            j = e_min + int(np.argmax(cum[e_min:hi_ + 1]))
            if u_start is not None and j >= u_start - 3 and u_start < typ / 2 + SNAP_OUT_K * typ:
                edges[sgn] = None                       # печенье уходит под штангу — край по типичному
            else:
                edges[sgn] = float(j) + 0.5
        lo_e, hi_e = edges[-1], edges[1]
        if lo_e is None and hi_e is None:
            lo_e = hi_e = dim / 2; how.append("U")
        elif lo_e is None:
            lo_e = max(typ - hi_e, dim * (0.5 - TRIM_MAX)); how.append("U-")
        elif hi_e is None:
            hi_e = max(typ - lo_e, dim * (0.5 - TRIM_MAX)); how.append("U+")
        else:
            how.append("v")
        new[axis] = (lo_e, hi_e)
    (l, r_), (t, b) = new[0], new[1]
    nw, nh = l + r_, t + b
    du, dv = (r_ - l) / 2.0, (b - t) / 2.0
    th = np.radians(a)
    ncx = cx + du * np.cos(th) - dv * np.sin(th)
    ncy = cy + du * np.sin(th) + dv * np.cos(th)
    return ((ncx, ncy), (nw, nh), a), "".join(how)


def geodesic_touch(a, b, via, steps):
    """Дотягивается ли кусок a до куска b через via (штанги) за steps шагов по 4 px."""
    cur = a.copy(); allow = (via | a | b) > 0
    k = ell(9)
    for _ in range(steps):
        nxt = cv2.dilate(cur, k) & allow
        if (nxt & b).any():
            return True
        if (nxt == cur).all():
            return False
        cur = nxt.astype(np.uint8)
    return False


def pieces(C, U, E, rects, size_mm):
    """
    Обломки и печенье нетипичного размера: что из C не покрыто принятыми прямоугольниками (запас 3 px).
    Куски по разные стороны штанги, которые дотягиваются друг до друга через неё, сливаются, если общий
    minAreaRect не больше типичного печенья ×PIECE_MERGE_K и внутри него мало пустого (печенье под штангой).
    Кусок площадью >= PIECE_MIN_K типичного и шириной >= PIECE_SHORT_MM → его minAreaRect.
    """
    rest = C.copy()
    for r in rects:
        rest[rect_mask(C.shape, r["rect"], grow=3) > 0] = 0
    rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, ell(7))
    n, lb, st, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
    a_typ = size_mm[0] * size_mm[1] * PPM * PPM
    near_u = cv2.dilate(U, ell(7))
    comps = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 0.03 * a_typ:
            comps.append(lb == i)
    # слияние через штангу
    parent = list(range(len(comps)))
    find = lambda i: i if parent[i] == i else find(parent[i])
    steps = int(ROD_GAP_MM * PPM / 4) + 1
    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            if find(i) == find(j):
                continue
            ci, cj = comps[i].astype(np.uint8), comps[j].astype(np.uint8)
            if not ((near_u & ci).any() and (near_u & cj).any()):
                continue
            if not geodesic_touch(ci, cj, U, steps):
                continue
            ys, xs = np.nonzero(ci | cj)
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
            lo, sh = max(rw, rh) / PPM, min(rw, rh) / PPM
            if lo > size_mm[0] * PIECE_MERGE_K or sh > size_mm[1] * PIECE_MERGE_K:
                continue
            m = rect_mask(C.shape, ((cx, cy), (rw, rh), ang)) > 0
            if E[m].sum() > FIT_EMPTY * m.sum():
                continue
            parent[find(j)] = find(i)
    groups = {}
    for i in range(len(comps)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for g in groups.values():
        sub = np.zeros(C.shape, bool)
        for i in g:
            sub |= comps[i]
        area = int(sub.sum())
        if area < PIECE_MIN_K * a_typ:
            continue
        ys, xs = np.nonzero(sub)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        fill = area / max(rw * rh, 1)
        if min(rw, rh) < PIECE_SHORT_MM * PPM or (len(g) == 1 and fill < PIECE_FILL):
            continue
        m = rect_mask(C.shape, ((cx, cy), (rw, rh), ang)) > 0
        out.append({"rect": ((cx, cy), (rw, rh), ang), "kind": "piece", "seen": round(fill, 3),
                    "empty": round(float(E[m].sum()) / max(m.sum(), 1), 3),
                    "unknown": round(float(U[m].sum()) / max(m.sum(), 1), 3),
                    "touch_u": bool((near_u & sub).any()), "merged": len(g), "snap": ""})
    return out


def detect(fitter, C, U, E, roi, size_mm, bvals=None):
    """
    Прямоугольники печенья и обломков в плоскости по картам парковки. bvals — b* (желтизна) кадра парковки
    на видимом печенье (NaN вне его): медиана внутри рамки < COOKIE_B_MIN — это тень/кабель, не печенье.
    """
    C = C & roi
    E = E & roi
    U = U | (1 - roi)
    rects = fitter.fit(C, U, E)
    out = rects + pieces(C, U, E, rects, size_mm)
    if bvals is not None:
        keep = []
        for r in out:
            v = bvals[rect_mask(C.shape, r["rect"]) > 0]
            v = v[np.isfinite(v)]
            r["b_med"] = round(float(np.median(v)), 1) if len(v) else None
            if not len(v) or r["b_med"] >= COOKIE_B_MIN:
                keep.append(r)
        out = keep
    return out


# ═══════════════════════════════════════════════════════════════════════
# РАСКЛАДКА: ПАРКОВКА → РАМКИ → ВСЕ ПОЗЫ
# ═══════════════════════════════════════════════════════════════════════

def sweep_fill(C, U, D_sweep, min_poses=FILL_POSES):
    """
    Под штангами парковки (U) печенье дорисовывается по позам 1..7, где штанги в другом месте: пиксель U,
    который «изменился» в >= min_poses позах и дотягивается через U до печенья парковки (не дальше ROD_GAP_MM).
    Только положительные свидетельства: «не изменилось» в позе может значить и «закрыто роботом».
    """
    S = np.sum([d.astype(np.uint8) for d in D_sweep], axis=0)
    cand = (U > 0) & (S >= min_poses)
    if not cand.any():
        return np.zeros_like(C)
    cur = C.copy(); allow = (cand | (C > 0)).astype(np.uint8)
    for _ in range(int(ROD_GAP_MM * PPM / 4) + 1):
        nxt = cv2.dilate(cur, ell(9)) & allow
        if (nxt == cur).all():
            break
        cur = nxt
    return (cur & cand.astype(np.uint8) & (1 - C)).astype(np.uint8)


def poly_cam(reg, L, k, rect):
    """Углы прямоугольника плоскости в кадре L/A_k."""
    box = cv2.boxPoints(rect).astype(np.float64)[None]
    return cv2.perspectiveTransform(box, np.linalg.inv(reg.H[(L, k)]))[0]


def process_layout(reg, emp, fitter, roi, L, size_mm, park_only=False):
    t0 = time.time()
    de, inF, D, deM = {}, {}, {}, {}
    for k in POSES:
        de[k], inF[k], deM[k] = plane_change(reg, emp, L, k, want_m=True)
        D[k] = clean_change(de[k], inF[k])
    pm = {}
    for k in PARK:
        U = reg.pl.warp(emp.rods * 255, reg.H[(L, k)], cv2.INTER_NEAREST) > 0
        U |= inF[k] == 0
        C = (D[k] > 0) & ~U
        pm[k] = (C.astype(np.uint8), U.astype(np.uint8), (~C & ~U).astype(np.uint8))
    C = pm[0][0] | pm[8][0]; U = pm[0][1] | pm[8][1]; E = pm[0][2] & pm[8][2] & (1 - C)
    if park_only:
        fill = np.zeros_like(C); neg = np.zeros_like(C)
    else:
        sweeps = [k for k in POSES if k not in PARK]
        fill = sweep_fill(C & roi, U, [D[k] for k in sweeps])
        # «пусто» под штангами: в позах 1..7 пиксель совпал с чистой M и не «изменился»
        nneg = np.sum([((deM[k] < NEG_DE) & (D[k] == 0)).astype(np.uint8) for k in sweeps], axis=0)
        neg = ((U > 0) & (fill == 0) & (nneg >= NEG_POSES)).astype(np.uint8)
    Cc, Uc, Ec = C | fill, U & (1 - fill) & (1 - neg), E | neg
    bstar = np.nanmean([lab(reg.pl.warp(imread(L, f"A_{k:03d}"), reg.H[(L, k)]))[..., 2] for k in PARK], axis=0)
    bvals = np.where(C > 0, bstar, np.nan).astype(np.float32)
    rects = detect(fitter, Cc, Uc, Ec, roi, size_mm, bvals)
    # для сверки — каждая парковка отдельно (с той же дорисовкой)
    alone = {}
    for k in PARK:
        Ck, Uk, Ek = pm[k]
        alone[k] = detect(fitter, Ck | fill, Uk & (1 - fill) & (1 - neg), Ek | neg, roi, size_mm, bvals)
    # видимость в позах
    Dall = np.zeros_like(C)
    for k in POSES:
        Dall |= D[k]
    Dall |= Cc
    H, W = imread(L, "A_000").shape[:2]
    per_pose = {k: [] for k in POSES}
    for i, r in enumerate(rects):
        m = rect_mask(C.shape, r["rect"]) > 0
        ref = m & (Dall > 0)
        r["vis"] = {}
        for k in POSES:
            if ref.sum() >= 0.2 * m.sum():
                v = float((ref & (D[k] > 0)).sum()) / float(ref.sum())
            else:
                v = float((m & (D[k] > 0)).sum()) / float(m.sum())
            P = poly_cam(reg, L, k, r["rect"])
            x1, y1 = P.min(0); x2, y2 = P.max(0)
            # доля амодальной рамки в кадре
            inside = max(0.0, min(x2, W) - max(x1, 0)) * max(0.0, min(y2, H) - max(y1, 0)) / max((x2 - x1) * (y2 - y1), 1)
            v = min(v, inside)
            r["vis"][k] = round(v, 3)
            per_pose[k].append({"i": i, "poly": P, "box": [float(np.clip(x1, 0, W)), float(np.clip(y1, 0, H)),
                                                        float(np.clip(x2, 0, W)), float(np.clip(y2, 0, H))],
                                "vis": round(v, 3), "kind": r["kind"], "keep": v >= VIS_MIN})
    info = {"time": round(time.time() - t0, 1), "fill_px": int(fill.sum()),
            "alone": {k: len(alone[k]) for k in PARK},
            "agree": {k: match_count(rects, alone[k]) for k in PARK}}
    info["neg_px"] = int(neg.sum())
    dbg = {"C": C, "U": U, "fill": fill, "Cc": Cc, "neg": neg} if DEBUG else None
    return rects, per_pose, info, dbg


def rect_iou(a, b, shape):
    ma, mb = rect_mask(shape, a) > 0, rect_mask(shape, b) > 0
    return float((ma & mb).sum()) / max(float((ma | mb).sum()), 1.0)


def match_count(ra, rb):
    """Сколько прямоугольников ra нашли пару в rb с IoU >= 0.5 (жадно)."""
    if not ra or not rb:
        return 0
    allp = np.concatenate([cv2.boxPoints(r["rect"]) for r in ra + rb])
    shape = (int(allp[:, 1].max()) + 4, int(allp[:, 0].max()) + 4)
    used = set(); n = 0
    for a in ra:
        best, bj = 0.0, None
        for j, b in enumerate(rb):
            if j in used:
                continue
            iou = rect_iou(a["rect"], b["rect"], shape)
            if iou > best:
                best, bj = iou, j
        if bj is not None and best >= 0.5:
            used.add(bj); n += 1
    return n


# ═══════════════════════════════════════════════════════════════════════
# КАМЕРА B: рамки плоскости → B через гомографию «плоскость → B» и модель камеры
# ═══════════════════════════════════════════════════════════════════════

class CamB:
    """
    Камера B на платформе смотрит почти вдоль крышки. Гомография «плоскость крышки → кадр B» для каждого
    кадра: начальная — по меткам 1–4 в кадре B (их углы в плоскости известны из A); нет меток — от той же позы
    другой раскладки с поправкой на сдвиг крышки, измеренный в A. Уточнение: M (пустая крышка) рисуется в вид
    B по текущей гомографии и совмещается с кадром по SIFT (вид уже почти тот же) — 2 прохода.
    Фокус f — из всех гомографий (ортогональность и равные длины столбцов K⁻¹G; центр — середина кадра),
    дальше G = K[r1 r2 t] → печенье как коробка высотой COOKIE_H_MM, 8 углов в кадр.
    Робот в B (плита платформы, присоска) неподвижен в кадре — маска по разбросу всех кадров B.
    """

    def __init__(self, reg: Reg, emp: Empty, layouts):
        self.reg, self.emp = reg, emp
        self.keys = [(L, k) for L in [EMPTY] + list(layouts) for k in POSES]
        img0 = imread(EMPTY, "B_000")
        self.hw = img0.shape[:2]
        self.static = self._static()
        self.M8 = np.clip(emp.M, 0, 255).astype(np.uint8)
        self.Mvalid = (emp.valid > 0).astype(np.uint8) * 255
        self.G, self.info = {}, {}
        # 1) кадры с метками: гомография по меткам → уточнение SIFT
        good = []
        for key in self.keys:
            g = self._from_marks(key)
            if g is None:
                continue
            g2 = self._refine(key, g)
            if g2 is not None:
                self.G[key] = g2; good.append(key); self.info[key]["how"] = "метки+SIFT"
        # 2) фокус и «установка» камеры B на платформе по хорошим кадрам
        self.f = self._focal(good)
        self.rig = self._fit_rig(good)
        # 3) остальные кадры: начальная гомография — из установки (платформа дельты только сдвигается),
        #    уточнение SIFT; не уточнилась — гомография установки, если она сошлась с хорошими кадрами
        for key in self.keys:
            if key in self.G:
                continue
            g0 = self._rig_G(key)
            if g0 is None:
                self.info.setdefault(key, {}).update(ok=False, why="нет установки")
                continue
            g2 = self._refine(key, g0)
            if g2 is not None:
                self.G[key] = g2; self.info[key]["how"] = "установка+SIFT"
            elif self.rig is not None and self.rig["err_px"] <= B_RIG_OK_PX:
                self.G[key] = g0; self.info[key].update(ok=True, how="установка")

    # ── установка камеры B: x_cam = R0·[S·X + u; 0] + t0 − Q·(p − p_ref) ──
    # X — точка крышки (мм) в своей раскладке/позе; (S, u) — куда крышка «уплыла» относительно L99/A_000
    # (жёсткое 2D по гомографиям A); p — положение платформы из meta.jsonl; R0, t0, Q — подгонка.

    def _lid_motion(self, L, k):
        """Жёсткое 2D (S, u в мм): координаты крышки L/A_k → координаты L99/A_000 того же места."""
        T = self.reg.H[(EMPTY, 0)] @ np.linalg.inv(self.reg.H[(L, k)])
        ys, xs = np.nonzero(self.reg.lid_pl[::40, ::40])
        P0 = np.stack([xs * 40, ys * 40], 1).astype(np.float64)
        P1 = cv2.perspectiveTransform(P0[None], T)[0]
        a, b = P0 / PPM, P1 / PPM
        ma, mb = a.mean(0), b.mean(0)
        U_, _, Vt = np.linalg.svd((a - ma).T @ (b - mb))
        S = (U_ @ Vt).T
        if np.linalg.det(S) < 0:
            Vt[-1] *= -1; S = (U_ @ Vt).T
        return S, mb - S @ ma

    def _K(self):
        return np.array([[self.f, 0, self.hw[1] / 2], [0, self.f, self.hw[0] / 2], [0, 0, 1.0]])

    def _decomp(self, G):
        A = np.linalg.inv(self._K()) @ G @ np.diag([PPM, PPM, 1.0])
        lam = 2.0 / (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
        q = np.linalg.inv(G) @ np.array([self.hw[1] / 2, self.hw[0] * 0.95, 1.0]); q = q / q[2]
        if (A @ np.array([q[0] / PPM, q[1] / PPM, 1.0]) * lam)[2] < 0:
            lam = -lam
        r1, r2, t = A[:, 0] * lam, A[:, 1] * lam, A[:, 2] * lam
        U_, _, Vt = np.linalg.svd(np.stack([r1, r2, np.cross(r1, r2)], 1))
        return U_ @ Vt, t, A * lam

    def _fit_rig(self, good):
        if len(good) < 6:
            return None
        Rs, cs, ds, Su = [], [], [], {}
        for key in good:
            L, k = key
            S, u = self._lid_motion(L, k); Su[key] = (S, u)
            R, t, _ = self._decomp(self.G[key])
            B3 = np.eye(3); B3[:2, :2] = S
            Rs.append(R @ B3.T)
        M_ = np.sum(Rs, 0); U_, _, Vt = np.linalg.svd(M_); R0 = U_ @ Vt
        for key in good:
            L, k = key
            S, u = Su[key]
            R, t, _ = self._decomp(self.G[key])
            cs.append(t - R0 @ np.array([u[0], u[1], 0.0]))
            ds.append(pose_xyz(L, k))
        cs, ds = np.array(cs), np.array(ds)
        dm, cm = ds.mean(0), cs.mean(0)
        # c = t0 − Q·d  →  (c − c̄) = −Q (d − d̄): ортогональная Q (знак/зеркало осей робота неизвестны)
        U_, _, Vt = np.linalg.svd((ds - dm).T @ (-(cs - cm)))
        Q = (U_ @ Vt).T
        t0 = cm + Q @ dm
        rig = {"R0": R0, "t0": t0, "Q": Q}
        self.rig = rig
        # согласие с хорошими кадрами: средний сдвиг точек крышки в кадре
        errs = []
        for key in good:
            g0 = self._rig_G(key)
            V = cv2.warpPerspective(self.Mvalid, self.G[key], (self.hw[1], self.hw[0]), flags=cv2.INTER_NEAREST)
            ys, xs = np.nonzero(V[::60, ::60])
            if not len(xs):
                continue
            pts = np.stack([xs * 60, ys * 60], 1).astype(np.float64)[None]
            back = cv2.perspectiveTransform(pts, np.linalg.inv(self.G[key]))
            errs.append(float(np.median(np.linalg.norm(cv2.perspectiveTransform(back, g0)[0] - pts[0], axis=1))))
        rig["err_px"] = float(np.median(errs)) if errs else 1e9
        rig["n"] = len(good)
        return rig

    def _rig_G(self, key):
        if getattr(self, "rig", None) is None:
            return None
        L, k = key
        S, u = self._lid_motion(L, k)
        R0, t0, Q = self.rig["R0"], self.rig["t0"], self.rig["Q"]
        d = pose_xyz(L, k)
        c1 = R0 @ np.array([S[0, 0], S[1, 0], 0.0]); c2 = R0 @ np.array([S[0, 1], S[1, 1], 0.0])
        c3 = R0 @ np.array([u[0], u[1], 0.0]) + t0 - Q @ d
        G = self._K() @ np.stack([c1, c2, c3], 1) @ np.diag([1 / PPM, 1 / PPM, 1.0])
        return G / G[2, 2]

    def _static(self):
        fr = []
        for L, k in self.keys[::2]:
            fr.append(cv2.resize(imread(L, f"B_{k:03d}"), (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32))
        A = np.stack(fr); med = np.median(A, 0)
        mad = np.median(np.abs(A - med), 0).mean(2)
        st = (mad < B_STATIC_MAD).astype(np.uint8)
        st = cv2.morphologyEx(st, cv2.MORPH_OPEN, ell(5))
        n, lb, stt, _ = cv2.connectedComponentsWithStats(st, connectivity=8)
        keep = np.zeros_like(st)
        for i in range(1, n):                         # только крупное и у верхнего края (плита платформы)
            if stt[i, cv2.CC_STAT_AREA] > 400 and stt[i, cv2.CC_STAT_TOP] < 20:
                keep[lb == i] = 1
        keep = cv2.dilate(keep, ell(7))
        return cv2.resize(keep, (self.hw[1], self.hw[0]), interpolation=cv2.INTER_NEAREST)

    def _from_marks(self, key):
        L, k = key
        mk = lid_marks(imread(L, f"B_{k:03d}"))
        mk = {i: q for i, q in mk.items() if i in self.reg.pl.marks_pl}
        if not mk:
            return None
        src = np.concatenate([self.reg.pl.marks_pl[i] for i in sorted(mk)]).astype(np.float32)
        dst = np.concatenate([mk[i] for i in sorted(mk)]).astype(np.float32)
        G, _ = cv2.findHomography(src, dst, 0)
        self.info[key] = {"marks": sorted(mk)}
        return G

    def _refine(self, key, G):
        L, k = key
        img = imread(L, f"B_{k:03d}")
        H_, W_ = self.hw
        info = self.info.setdefault(key, {})
        for it in range(2):
            R = cv2.warpPerspective(self.M8, G, (W_, H_), flags=cv2.INTER_LINEAR)
            V = cv2.warpPerspective(self.Mvalid, G, (W_, H_), flags=cv2.INTER_NEAREST)
            V = cv2.erode(V, ell(9)); V[self.static > 0] = 0
            if V.sum() < 255 * 8000:
                info.update(ok=False, why="крышки в кадре мало")
                return None
            mi = cv2.dilate(V, ell(61)); mi[self.static > 0] = 0
            fr, fi = feats(R, V), feats(img, mi)
            D, n, rms = match_h(fr, fi, min_inl=B_MIN_INL)
            if D is None:
                if it == 0:
                    info.update(ok=False, why=f"SIFT: инлаеров {n}")
                    return None
                return G / G[2, 2]                       # второй проход не нужен
            c = np.float32([[[W_ * 0.25, H_ * 0.6], [W_ * 0.75, H_ * 0.6], [W_ * 0.5, H_ * 0.9]]])
            if np.abs(cv2.perspectiveTransform(c, D) - c).max() > 250:
                if it == 0:
                    info.update(ok=False, why="поправка слишком большая")
                    return None
                return G / G[2, 2]
            G = D @ G
            info.update(ok=True, inl=n, rms=round(rms, 2))
        return G / G[2, 2]

    def _focal(self, keys):
        cx, cy = self.hw[1] / 2, self.hw[0] / 2
        S = np.diag([PPM, PPM, 1.0])
        est = []
        for key in keys:
            G = self.G[key]
            g = G @ S
            u = g[0] - cx * g[2]; v = g[1] - cy * g[2]; w = g[2]
            f2a = -(u[0] * u[1] + v[0] * v[1]) / (w[0] * w[1]) if abs(w[0] * w[1]) > 1e-12 else np.nan
            den = w[1] ** 2 - w[0] ** 2
            f2b = (u[0] ** 2 + v[0] ** 2 - u[1] ** 2 - v[1] ** 2) / den if abs(den) > 1e-12 else np.nan
            for f2 in (f2a, f2b):
                if np.isfinite(f2) and f2 > 0:
                    est.append(np.sqrt(f2))
        est = np.array([e for e in est if 500 < e < 4000])
        return float(np.median(est)) if len(est) else 1400.0

    def project(self, key, rect, h_mm=None):
        """8 углов коробки печенья (низ на крышке, верх на h_mm) в кадр B; (точки, глубины) или None."""
        G = self.G.get(key)
        if G is None:
            return None
        h_mm = COOKIE_H_MM if h_mm is None else h_mm
        K = self._K()
        Rm, t, Araw = self._decomp(G)
        up = Rm[:, 2] * (-1.0 if Rm[2, 2] > 0 else 1.0)       # «вверх» от крышки — к камере (глубина меньше)
        box = cv2.boxPoints(rect).astype(np.float64) / PPM     # мм
        out, dep = [], []
        for z in (0.0, h_mm):
            for x, y in box:
                X = Araw @ np.array([x, y, 1.0]) + up * z      # низ — ровно гомография G
                if X[2] <= 1.0:
                    return None
                p = K @ X
                out.append(p[:2] / p[2]); dep.append(X[2])
        return np.array(out), np.array(dep)


_META = {}


def pose_xyz(L, k):
    """Положение платформы (x, y, z мм) кадра L/k из meta.jsonl."""
    if L not in _META:
        rows = [json.loads(x) for x in (DATASET / L / "meta.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        _META[L] = {r["i"]: np.array([r["x"], r["y"], r["z"]], np.float64) for r in rows}
    return _META[L][k]


def label_b(camb: CamB, L, rects):
    """Рамки B для раскладки: видимость = доля проекции в кадре, не под роботом и не за ближним печеньем."""
    H_, W_ = camb.hw
    per_pose = {}
    for k in POSES:
        key = (L, k)
        items = []
        for i, r in enumerate(rects):
            pr = camb.project(key, r["rect"])
            if pr is None:
                continue
            pts, dep = pr
            if np.abs(pts).max() > 20000:
                continue
            hull = cv2.convexHull(pts.astype(np.float32))
            items.append((float(dep.mean()), i, pts, hull))
        items.sort(key=lambda x: x[0])               # ближние первыми
        cover = camb.static.copy()
        boxes = []
        for d, i, pts, hull in items:
            # маска на холсте с полями (часть проекции за кадром)
            pad = 400
            m = np.zeros((H_ + 2 * pad, W_ + 2 * pad), np.uint8)
            cv2.fillConvexPoly(m, np.round(hull.reshape(-1, 2) + pad).astype(np.int32), 1)
            area = float(m.sum())
            inside = m[pad:pad + H_, pad:pad + W_]
            vis = float((inside & (1 - cover)).sum()) / max(area, 1.0)
            cover |= inside
            x1, y1 = pts.min(0); x2, y2 = pts.max(0)
            bx = [float(np.clip(x1, 0, W_)), float(np.clip(y1, 0, H_)), float(np.clip(x2, 0, W_)), float(np.clip(y2, 0, H_))]
            ok = vis >= VIS_MIN and bx[2] - bx[0] >= B_MIN_W and bx[3] - bx[1] >= B_MIN_H
            boxes.append({"i": i, "poly": hull.reshape(-1, 2), "box": bx, "vis": round(vis, 3), "kind": rects[i]["kind"],
                          "keep": ok})
        per_pose[k] = boxes
    return per_pose


# ═══════════════════════════════════════════════════════════════════════
# ВЫХОД
# ═══════════════════════════════════════════════════════════════════════

COL = {"cookie": (0, 220, 0), "piece": (255, 200, 0)}


def write_layout(L, rects, per_pose, cam="A", size_hw=(1080, 1920)):
    H, W = size_hw
    (OUT / "labels" / L).mkdir(parents=True, exist_ok=True)
    (OUT / "preview" / L).mkdir(parents=True, exist_ok=True)
    boxes = {}
    for k in POSES:
        if k not in per_pose:
            continue
        lines, bl = [], []
        img = imread(L, f"{cam}_{k:03d}").copy()
        for b in per_pose[k]:
            x1, y1, x2, y2 = b["box"]
            poly = np.round(b["poly"]).astype(np.int32)
            if b["keep"] and x2 - x1 >= 4 and y2 - y1 >= 4:
                lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                bl.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), b["vis"]])
                c = COL[b["kind"]]
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
                cv2.polylines(img, [poly], True, c, 1, cv2.LINE_AA)
                cv2.putText(img, f"{b['vis']:.2f}", (int(x1) + 3, int(y1) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
            else:
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)
                cv2.putText(img, f"{b['vis']:.2f}", (int(x1) + 3, int(y1) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.putText(img, f"{L} {cam}_{k}  boxes {len(lines)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
        (OUT / "labels" / L / f"{cam}_{k}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        cv2.imwrite(str(OUT / "preview" / L / f"{cam}_{k}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        boxes[f"{cam}_{k}"] = bl
    return boxes


def rect_json(r):
    (cx, cy), (w, h), a = r["rect"]
    d = {k: v for k, v in r.items() if k not in ("rect",)}
    d["rect_mm"] = {"cx": round(cx / PPM, 2), "cy": round(cy / PPM, 2), "w": round(w / PPM, 2), "h": round(h / PPM, 2),
                    "ang": round(a, 1)}
    d["vis"] = {f"A_{k}": v for k, v in r.get("vis", {}).items()}
    return d


def thresholds():
    keys = ["PPM", "MARGIN_MM", "TOL", "DE_HI", "DE_LO", "DE_ROBOT", "CONS_DE", "ROD_LEN", "ROD_GROW", "BETA", "U_EPS",
            "GAMMA", "RING_MM", "FIT_SEEN", "FIT_EMPTY", "FIT_PURE", "FIT_COARSE", "FIT_DS", "ANG_STEP", "OVERLAP_PX",
            "TRIM_MAX", "SNAP_OUT_K", "CLEAN_FILL", "PIECE_MIN_K", "PIECE_SHORT_MM", "PIECE_FILL", "PIECE_MERGE_K",
            "ROD_GAP_MM", "FILL_POSES", "VIS_MIN", "ROI_MM", "K_ANG", "ANG_MIN_V", "NEG_DE", "NEG_POSES",
            "COOKIE_B_MIN", "COOKIE_H_MM", "B_STATIC_MAD", "B_MIN_INL", "B_MIN_W", "B_MIN_H", "B_RIG_OK_PX"]
    g = globals()
    return {k: g[k] for k in keys}


def main():
    global DEBUG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layouts", nargs="*", default=LAYOUTS)
    ap.add_argument("--park-only", action="store_true", help="не дорисовывать печенье под штангами по позам 1..7")
    ap.add_argument("--cams", default="AB", help="A — только верхняя камера; AB — и камера B (по умолчанию)")
    ap.add_argument("--debug", action="store_true", help="alt_shape/debug/<Lnn>_plane.jpg — карты в плоскости")
    ap.add_argument("--cache", help="pickle совмещения, M и типичного размера (для отладки; вне датасета)")
    a = ap.parse_args()
    DEBUG = a.debug
    t0 = time.time()
    pl = Plane(imread(EMPTY, "A_000"))
    reg = Reg(pl)
    roi = cv2.dilate(reg.lid_pl, ell(int(2 * ROI_MM * PPM) | 1))
    cache = Path(a.cache) if a.cache else None
    if cache and cache.exists():
        import pickle
        cd = pickle.loads(cache.read_bytes())
        reg.H, reg.info = cd["H"], cd["info"]
        emp = Empty.__new__(Empty); emp.reg = reg
        emp.M, emp.valid, emp.rods = cd["M"], cd["valid"], cd["rods"]
        sizes = cd["sizes"]
    else:
        # совмещение: все раскладки нужны и для M (консенсус), даже если размечаем не все
        for L in [EMPTY] + LAYOUTS:
            for k in POSES:
                reg.register(L, k)
        emp = Empty(reg, LAYOUTS)
        reg.set_ref_mask(emp.rods)                 # второй проход: признаки опоры без штанг парковки
        for L in [EMPTY] + LAYOUTS:
            for k in POSES:
                reg.register(L, k)
        # типичное печенье — по чистым кускам парковок всех раскладок
        sizes = []
        for L in LAYOUTS:
            for k in PARK:
                de, inF = plane_change(reg, emp, L, k)
                U = (pl.warp(emp.rods * 255, reg.H[(L, k)], cv2.INTER_NEAREST) > 0) | (inF == 0)
                C = clean_change(de, inF) & ~U
                sizes += clean_pieces(C.astype(np.uint8), U.astype(np.uint8), roi)
        if cache:
            import pickle
            cache.write_bytes(pickle.dumps({"H": reg.H, "info": reg.info, "M": emp.M, "valid": emp.valid,
                                            "rods": emp.rods, "sizes": sizes}))
    print(f"плоскость: rms меток {pl.rms:.2f} мм; совмещение, M, размер — {time.time() - t0:.0f} с", flush=True)
    size_mm, n_size = typical_size(sizes)
    print(f"типичное печенье {size_mm[0]:.1f}×{size_mm[1]:.1f} мм (по {n_size} чистым кускам из {len(sizes)})", flush=True)
    fitter = Fitter(size_mm)
    camb = None
    if "B" in a.cams:
        t1 = time.time()
        camb = CamB(reg, emp, LAYOUTS)
        nb = sum(1 for key in camb.G if key[0] != EMPTY)
        rig = camb.rig or {}
        print(f"камера B: f = {camb.f:.0f} px; установка по {rig.get('n', 0)} кадрам, расхождение "
              f"{rig.get('err_px', float('nan')):.1f} px; гомография есть у {nb} кадров из {len(LAYOUTS) * len(POSES)}; "
              f"{time.time() - t1:.0f} с", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    all_boxes, details, summary = {}, {}, {}
    old = {}
    if (OUT / "boxes.json").exists() and set(a.layouts) != set(LAYOUTS):
        old = json.loads((OUT / "boxes.json").read_text(encoding="utf-8"))
        old_det = json.loads((OUT / "details.json").read_text(encoding="utf-8")).get("layouts", {})
        old_sum = json.loads((OUT / "summary.json").read_text(encoding="utf-8")).get("layouts", {})
    for L in a.layouts:
        rects, per_pose, info, dbg = process_layout(reg, emp, fitter, roi, L, size_mm, a.park_only)
        all_boxes[L] = write_layout(L, rects, per_pose)
        details[L] = {"rects": [rect_json(r) for r in rects], "info": info,
                      "reg": {f"A_{k}": reg.info[(L, k)] for k in POSES}}
        if camb is not None:
            pb = label_b(camb, L, rects)
            pb = {k: v for k, v in pb.items() if (L, k) in camb.G}
            all_boxes[L].update(write_layout(L, rects, pb, cam="B"))
            for k in POSES:                                  # кадры B без гомографии — пустые метки не пишем
                if (L, k) not in camb.G:
                    f_ = OUT / "labels" / L / f"B_{k}.txt"
                    if f_.exists():
                        f_.unlink()
            details[L]["B"] = {f"B_{k}": {**{kk: vv for kk, vv in camb.info.get((L, k), {}).items()},
                                          "boxes": [{"i": b["i"], "vis": b["vis"], "keep": b["keep"]} for b in pb.get(k, [])]}
                               for k in POSES}
        nk = {k: len(all_boxes[L][f"A_{k}"]) for k in POSES}
        nb = {k: len(all_boxes[L][f"B_{k}"]) if f"B_{k}" in all_boxes[L] else None for k in POSES}
        summary[L] = {"park_0": nk[0], "park_8": nk[8], "detected": len(rects),
                      "cookie": sum(r["kind"] == "cookie" for r in rects), "piece": sum(r["kind"] == "piece" for r in rects),
                      "alone_0": info["alone"][0], "alone_8": info["alone"][8],
                      "agree_0": info["agree"][0], "agree_8": info["agree"][8],
                      "per_pose": [nk[k] for k in POSES], "per_pose_B": [nb[k] for k in POSES]}
        print(f"{L}: печенье {summary[L]['cookie']} + обломки {summary[L]['piece']}; рамок A_0 {nk[0]}, A_8 {nk[8]}; "
              f"по позам {summary[L]['per_pose']}; отдельно 0/8: {info['alone'][0]}/{info['alone'][8]} "
              f"(совпало {info['agree'][0]}/{info['agree'][8]}); B по позам {summary[L]['per_pose_B']}; {info['time']} с",
              flush=True)
        if DEBUG and dbg is not None:
            dd = OUT / "debug"; dd.mkdir(exist_ok=True)
            v = pl.warp(imread(L, "A_000"), reg.H[(L, 0)])
            v[dbg["U"] > 0] = (v[dbg["U"] > 0] * 0.6).astype(np.uint8)
            v[dbg["fill"] > 0] = (v[dbg["fill"] > 0] * 0.5 + np.array([120, 0, 120])).astype(np.uint8)
            v[dbg["neg"] > 0] = (v[dbg["neg"] > 0] * 0.6 + np.array([0, 90, 0])).astype(np.uint8)
            cs, _ = cv2.findContours(dbg["C"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(v, cs, -1, (255, 255, 0), 1)
            for r in rects:
                cv2.polylines(v, [np.round(cv2.boxPoints(r["rect"])).astype(np.int32)], True, COL[r["kind"]], 3)
            cv2.imwrite(str(dd / f"{L}_plane.jpg"), v)
    if old:
        for L, b in old.items():
            all_boxes.setdefault(L, b)
        for L, d in old_det.items():
            details.setdefault(L, d)
        for L, d in old_sum.items():
            summary.setdefault(L, d)
    all_boxes = {L: all_boxes[L] for L in sorted(all_boxes)}
    (OUT / "boxes.json").write_text(json.dumps(all_boxes, ensure_ascii=False), encoding="utf-8")
    meta = {"size_mm": [round(size_mm[0], 2), round(size_mm[1], 2)], "size_from": n_size, "plane_rms_mm": round(pl.rms, 3),
            "park_only": a.park_only, "cams": a.cams, "B_focal_px": round(camb.f, 1) if camb else None,
            "B_rig": ({"n": camb.rig["n"], "err_px": round(camb.rig["err_px"], 2), "Q": np.round(camb.rig["Q"], 4).tolist()}
                      if camb and camb.rig else None),
            "thresholds": thresholds()}
    (OUT / "details.json").write_text(json.dumps({**meta, "layouts": {L: details[L] for L in sorted(details)}},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    tot = {"park_0": sum(s["park_0"] for s in summary.values()), "park_8": sum(s["park_8"] for s in summary.values())}
    (OUT / "summary.json").write_text(json.dumps({**meta, "total": tot, "layouts": {L: summary[L] for L in sorted(summary)}},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"итого рамок на парковке: A_0 {tot['park_0']}, A_8 {tot['park_8']}; {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
