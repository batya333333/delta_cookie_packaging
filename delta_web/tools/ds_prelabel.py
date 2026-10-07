"""
Авторазметка печенья по разности с пустой крышкой — без ручной разметки.

Раскладки Lnn сняты ds_capture.py sweep по тем же 9 позам, что и пустая крышка L99
(0 и 8 — парковка). Печенье внутри раскладки не двигается, робот в позе k стоит там же,
где в L99/k, поэтому «что изменилось против L99/k» — это печенье.

Камера A (над крышкой). Рама качается: крышка в кадре уезжает до ~30 px от позы к позе
и до ~10 px между съёмками одной позы, а робот в кадре стоит на месте. Поэтому:
  1) парковка (0, 8) — главный кадр. Крышка на месте — метки 1–4, медиана сдвига <= 2 px;
     2–8 px (задели крышку, качнулась рама) — совмещение по рисунку крышки и флаг;
     больше — раскладка пропускается (--strict-align: пропуск уже от 2 px);
     разность с пустой парковкой → куски печенья;
  2) позы 1..7 сводятся к парковке по рисунку крышки (SIFT + RANSAC, гомография);
     пустой кадр совмещается по крышке, а «изменилось» засчитывается, только если
     пиксель отличается и от несдвинутого пустого кадра — так штанги (они не сдвигаются
     вместе с крышкой) не дают ложной разницы по краям;
  3) голоса «изменилось» из поз 1..7 (>= 2) достраивают печенье под штангами парковки —
     рамка амодальная (всё печенье, а не видимый кусок);
  4) рамки переносятся в каждую позу; видимость = доля пикселей печенья, которые в этой
     позе отличаются от L99 (штанги, платформа закрывают); < 0.5 — в разметку не идёт.
Камера B (на платформе): каждая поза размечается сама — своя разность с L99/k после
совмещения по крышке; видимая часть, обрезанные краем кадра тоже. Если отброшен крупный
кусок, похожий на печенье (в тени платформы, слиплись), или принятая рамка рыхлая (часто это
два печенья в одной рамке), кадр помечается «под сомнением» —
ds_build.py такие не берёт: там может остаться печенье без рамки.
Слипшиеся печенья делятся эрозией; в A, если не вышло, — по площади (k-средних, флаг).

Выход:
  dataset/top_<дата>/labels_auto/<Lnn>/<cam>_<k>.txt   YOLO, класс 0
  dataset/top_<дата>/labels_auto/<Lnn>/boxes.json      повёрнутые рамки, видимость, флаги
  dataset/top_<дата>/preview/<Lnn>/<cam>_<k>.jpg       рамки на кадре
  dataset/top_<дата>/labels_auto/summary.{json,csv}    сколько печений где, флаги, пороги

  python3 tools/ds_prelabel.py                     # все раскладки, кроме L00 и L99
  python3 tools/ds_prelabel.py L01 L03 --cams A
"""
import argparse, csv, json, sys, time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from computer_vision.multi_cam import find_aruco  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_ab_geom as AB  # noqa: E402

DATASET = ROOT / "dataset" / "top_20261006"
EMPTY = "L99"
SKIP = ("L00", "L99")                 # L00 — «watch» при калибровке, позы не совпадают с L99
LID_IDS = (1, 2, 3, 4)
PARK = (0, 8)

# ── пороги (обоснование — в summary.json → "thresholds" и в отчёте) ──
ALIGN_PX = 2.0          # парковка A: медиана сдвига меток 1–4 против L99, px — «на месте»
PARK_REG_MAX = 8.0      # до стольких px — совмещаем по рисунку крышки и помечаем, дальше — пропуск
STRICT = False          # --strict-align: пропускать всё, что сдвинуто больше ALIGN_PX
TOL = 2                 # px: сравнение с окрестностью ±2 px (дрожание, JPEG, субпиксель)
DE_LO, DE_HI = 12.0, 22.0   # ΔE (CIE76): рост области / зерно (гистерезис)
K_ANG = 2.0             # угол цвета (градусы) → в шкалу ΔE; 0 — только ΔE
ANG_MIN_V = 60          # угол считается там, где оба кадра светлее этого (0..255)
OPEN_K, CLOSE_K = 7, 15     # морфология: снять полоски по краям / залить тиснение
VOTE_MIN = 2            # A: сколько поз 1..7 должны видеть пиксель печенья, чтобы достроить
VIS_MIN = 0.5           # A: ниже — печенье закрыто, рамку в этой позе не ставим
# A, видимость — по заслонению, а не по «изменилось против L99»: в тени платформы печенье и крышка
# темнеют вместе, ΔE до зерна DE_HI не доходит, и видимое печенье теряло рамку. Цвет же в тени
# почти тот же (угол RGB к цвету этого печенья на парковке ~4–8°), а заслоняет серое, белое и
# чёрное (штанги, платформа, метки, камера B — 14–20°)
VIS_BLUR = 7            # px: сглаживание перед углом цвета (шум JPEG в тени)
VIS_ANG = 11.0          # градусы: угол к цвету печенья — меньше, пиксель печенья виден
VIS_DARK = 10           # 0..255: темнее — цвет не различить, считается закрытым
VIS_OPEN = 17           # px: тонкие жёлто-оранжевые провода цвета печенья — снять открытием
VIS_ERODE = 9           # px: амодальная маска без кромки (совмещение ±2 px)
# печенье — светло-коричневое: средний цвет куска в Lab. Оттенок и насыщенность, а не яркость:
# в тени платформы печенье темнеет до L≈30, но остаётся жёлто-коричневым (оттенок 70–85°);
# рука — розовее (≈50°), метки и штанги — серые (насыщенность < 10), пол — темнее L 25
COOKIE_HUE = (62.0, 90.0)   # atan2(b, a), градусы
COOKIE_CHROMA = 15.0        # sqrt(a² + b²) не меньше
COOKIE_L = 25.0             # L не меньше
# A, 1920×1080: размеры амодального печенья — от типичного, найденного по данным (a_typical)
A_FRAG_MIN = 600        # px²: кусок печенья на парковке (между штангами бывает узкий)
A_AREA_K = (0.30, 1.60) # площадь / типичная: с L08 есть обломки (≈0.5) и квадратное печенье покрупнее
A_SHORT_K = 0.50        # короткая сторона >= 0.5 типичной (уже — полоска, обрезок)
A_LONG_K = 1.30         # длинная сторона <= 1.3 типичной; длиннее — слиплись, делим
A_SOLID = 0.75          # площадь / выпуклая оболочка (обломки и надкушенные — с выемками)
A_FIT_TOL = 0.15        # «рамка размером с одно печенье»: обе стороны в ±15% от типичных
A_SOLID_FIT = 0.60      # …тогда рыхлость допускается до этой
A_SPLIT_K = 1.35        # кусок больше 1.35 типичного пробуем делить эрозией (слиплись)
A_KMEANS_K = 1.80       # эрозия не поделила: >= 1.8 типичных по площади или длиннее A_LONG_K — делим по площади
# B, 1920×1080, вид с ~15 см: печенье от ~120 px вдали до ~500 px у нижнего края
B_CLOSE_K = 9           # меньше, чем в A: щели между печеньями тут 10–20 px
B_AREA_MIN = 6000       # px²
B_SOLID = 0.70          # мягче, чем в A: печенье на оранжевом рисунке крышки выходит с выемками
B_SPLIT_SOLID = 0.88    # кусок рыхлее — пробуем делить эрозией (два печенья через перемычку)
B_SURE_SOLID = 0.80     # принятая рамка рыхлее — кадр «под сомнением»: часто это два печенья в одной рамке
B_ASPECT = 3.5          # длинная / короткая для печенья, не обрезанного краем кадра
B_EDGE = 6              # px: касание края кадра — печенье обрезано, вытянутость не проверять
B_EDGE_SHORT = 60       # px: обрезок у края уже этого — полоска, не размечать
# B по проекции печенья из A (ds_ab_geom.py: гомография крышки A_k → B_k + параллакс верха печенья)
B_POLY_COV = 0.30       # кусок накрывает столько видимой в кадре части печенья из A — оно в этом куске
B_POLY_MIN = 500        # px²: печенье из A, от которого в кадре меньше, не учитывается
B_EXPECT_IN = 0.40      # печенье из A в кадре хотя бы на столько — должно иметь рамку, иначе кадр под сомнением
B_COVER = 0.50          # …рамка считается его, если накрывает столько его видимой части
B_STRAY = 0.10          # рамка, где печенья из A меньше этой доли, — «рамка без печенья»: под сомнением
B_SHIFT = 24            # px: досовмещение проекции с маской изменений (±), берётся, если IoU растёт на B_SHIFT_GAIN
B_SHIFT_GAIN = 0.05
B_HUE_AREA = 0.30       # отброшенный кусок цвета печенья (только оттенок, без L — тень) от этой доли печенья — под сомнением
B_TYP_AREA = 30000      # px²: типичное печенье в B, если сравнить не с чем

SPLIT_PART_SOLID = 0.88 # деление принимается, только если каждая часть плотная (сама похожа на печенье)

DEBUG = False
SIFT = cv2.SIFT_create(nfeatures=8000)
BF = cv2.BFMatcher()


# ═══════════════════════════════════════════════════════════════════════
# ОБЩЕЕ
# ═══════════════════════════════════════════════════════════════════════

def ell(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def imread(p: Path):
    im = cv2.imread(str(p))
    if im is None:
        raise SystemExit(f"нет кадра {p}")
    return im


def meta(folder: Path) -> list:
    f = folder / "meta.jsonl"
    return [json.loads(s) for s in f.read_text(encoding="utf-8").splitlines() if s.strip()] if f.exists() else []


def lab(img):
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def lid_marks(img) -> dict:
    """Метки крышки 1–4: {id: (центр (2,), углы (4,2))}; при повторе — самая крупная."""
    out = {}
    for i, ms in find_aruco(img, every=True).items():
        if i in LID_IDS:
            m = max(ms, key=lambda m: m["side"])
            out[i] = (np.array([m["cx"], m["cy"]]), np.array(m["corners"], np.float32))
    return out


def marks_quads(img) -> list:
    """Все метки в кадре (и на платформе) — их места не сравнивать."""
    return [np.array(m["corners"], np.float32) for ms in find_aruco(img, every=True).values() for m in ms
            if m["side"] > 15]


def quads_mask(shape, quads, grow=14):
    m = np.zeros(shape[:2], np.uint8)
    for q in quads:
        cv2.fillConvexPoly(m, q.round().astype(np.int32), 1)
    return cv2.dilate(m, ell(2 * grow + 1)) if quads else m


def fill_holes(m):
    h, w = m.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    inv = (m == 0).astype(np.uint8)
    cv2.floodFill(inv, ff, (0, 0), 0)               # фон, связанный с краем, гасим
    return (m > 0).astype(np.uint8) | inv


def feats(img, mask):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return SIFT.detectAndCompute(g, mask)


def match_h(fa, fb, min_inl=40):
    """Гомография a→b по SIFT (отношение Лоу 0.75, RANSAC 2 px): (H, инлаеры, rms) или (None, n, None)."""
    (ka, da), (kb, db) = fa, fb
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None, 0, None
    good = [p[0] for p in BF.knnMatch(da, db, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < min_inl:
        return None, len(good), None
    P = np.float32([ka[g.queryIdx].pt for g in good]); Q = np.float32([kb[g.trainIdx].pt for g in good])
    H, inl = cv2.findHomography(P, Q, cv2.RANSAC, 2.0, maxIters=5000, confidence=0.999)
    if H is None:
        return None, 0, None
    inl = inl.ravel().astype(bool)
    r = cv2.perspectiveTransform(P[inl][None], H)[0] - Q[inl]
    rms = float(np.sqrt((r ** 2).sum(1).mean())) if inl.any() else None
    return (H if inl.sum() >= min_inl else None), int(inl.sum()), rms


def photo_fit(ref, img, mask):
    """Яркость/цвет пустого кадра под кадр с печеньем: на канал img ≈ g·ref + o по фону (робастно)."""
    sel = mask > 0
    x_all = ref[sel].astype(np.float32); y_all = img[sel].astype(np.float32)
    if len(x_all) > 300000:
        idx = np.random.default_rng(0).choice(len(x_all), 300000, replace=False)
        x_all, y_all = x_all[idx], y_all[idx]
    fit = []
    for ch in range(3):
        x, y = x_all[:, ch], y_all[:, ch]
        w = np.ones(x.size, bool); g, o = 1.0, 0.0
        for _ in range(5):                            # печенье и мусор уходят в выбросы
            A = np.stack([x[w], np.ones(int(w.sum()), np.float32)], 1)
            g, o = np.linalg.lstsq(A, y[w], rcond=None)[0]
            r = np.abs(y - (g * x + o))
            w = r < max(6.0, 2.5 * 1.4826 * float(np.median(r[w])))
        fit.append((float(g), float(o)))
    return fit


def photo_apply(ref, fit):
    out = ref.astype(np.float32).copy()
    for ch, (g, o) in enumerate(fit):
        out[..., ch] = g * out[..., ch] + o
    return np.clip(out, 0, 255)


def delta_e(img, ref, tol=TOL):
    """
    Разница каждого пикселя с ближайшим по цвету пикселем опоры в окне ±tol:
    max(ΔE, K_ANG·угол между векторами RGB). Угол не зависит от освещённости — печенье в тени
    платформы на затенённой крышке по ΔE почти теряется, по углу нет. На тёмном угол шумит —
    там только ΔE.
    """
    a, b = lab(img), lab(ref)
    fa, fb = img.astype(np.float32) + 1.0, ref.astype(np.float32) + 1.0
    na = np.sqrt((fa * fa).sum(2))
    lit_a = img.astype(np.float32).mean(2) >= ANG_MIN_V
    h, w = a.shape[:2]
    pad = lambda x: cv2.copyMakeBorder(x, tol, tol, tol, tol, cv2.BORDER_REPLICATE)
    bp, fbp = pad(b), pad(fb)
    best = None
    for dy in range(-tol, tol + 1):
        for dx in range(-tol, tol + 1):
            sl = (slice(tol + dy, tol + dy + h), slice(tol + dx, tol + dx + w))
            s, fs = bp[sl], fbp[sl]
            d = np.sqrt(((a - s) ** 2).sum(2))
            if K_ANG:
                cos = (fa * fs).sum(2) / (na * np.sqrt((fs * fs).sum(2)))
                ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
                ang[~lit_a | ((fs.mean(2) - 1.0) < ANG_MIN_V)] = 0
                d = np.maximum(d, K_ANG * ang)
            best = d if best is None else np.minimum(best, d)
    return best


def change(img, ref_warp, ref_raw, roi, ignore, close_k=None):
    """
    Маска «изменилось против пустого кадра» в координатах img. ref_warp — пустой кадр,
    совмещённый по крышке; ref_raw — как снят (робот на месте). Изменением считается
    отличие от обоих. Возвращает (маска 0/1, ΔE, подгонка яркости).
    """
    ys, xs = np.nonzero(roi)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sl = (slice(y0, y1), slice(x0, x1))
    bg = (roi[sl] > 0) & (ignore[sl] == 0)
    fit = photo_fit(ref_warp[sl], img[sl], bg.astype(np.uint8))
    de = delta_e(img[sl], photo_apply(ref_warp[sl], fit))
    if ref_raw is not None:
        de = np.minimum(de, delta_e(img[sl], photo_apply(ref_raw[sl], fit)))
    de[~bg] = 0
    lo = cv2.morphologyEx((de > DE_LO).astype(np.uint8), cv2.MORPH_OPEN, ell(OPEN_K))
    n, lb = cv2.connectedComponents(lo, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lb[(de > DE_HI) & (lo > 0)])] = True
    keep[0] = False
    m = keep[lb].astype(np.uint8)
    m = fill_holes(cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(close_k or CLOSE_K)))
    full = np.zeros(img.shape[:2], np.uint8); full[sl] = m & bg
    de_full = np.zeros(img.shape[:2], np.float32); de_full[sl] = de
    return full, de_full, fit


def solidity(m) -> float:
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0.0
    return float(m.sum()) / max(cv2.contourArea(cv2.convexHull(np.vstack(cs))), 1.0)


def split_touching(comp, max_r, depth=0, dist=None):
    """
    Слипшиеся печенья: эрозия растущим кругом (порог карты расстояний до края), пока кусок
    не распадётся на >= 2 крупных ядра; затем каждый пиксель — ближайшему ядру.
    Выпуклая фигура (одно печенье) эрозией не делится. comp — 0/1 одного куска с полем
    нулей по краю; результат — список масок 0/1 той же формы или None.
    """
    if dist is None:
        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
    for r in range(3, max_r + 1, 3):
        e = (dist > r).astype(np.uint8)
        n, lb, st, _ = cv2.connectedComponentsWithStats(e, connectivity=8)
        if n <= 1:
            break
        tot = st[1:, cv2.CC_STAT_AREA].sum()
        big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.12 * tot]
        if len(big) < 2:
            continue
        seeds = np.zeros(comp.shape, np.uint8)
        for j, i in enumerate(big, 1):
            seeds[lb == i] = j
        _, near = cv2.distanceTransformWithLabels((seeds == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_CCOMP)
        lut = np.zeros(int(near.max()) + 1, np.uint8)
        for j in range(1, len(big) + 1):
            ys, xs = np.nonzero(seeds == j)
            lut[near[ys[0], xs[0]]] = j
        own = lut[near] * comp
        if any(solidity((own == j).astype(np.uint8)) < SPLIT_PART_SOLID for j in range(1, len(big) + 1)):
            continue                                           # рыхлые половинки — это одно печенье с выемкой
        parts = []
        for j in range(1, len(big) + 1):
            pj = (own == j).astype(np.uint8)
            sub = split_touching(pj, max_r, depth + 1) if depth < 3 else None
            parts += sub if sub else [pj]
        return parts
    return None


def kmeans_split(comp, n):
    """Сплошной кусок из n печений (касаются без щели): k-средних по координатам пикселей."""
    ys, xs = np.nonzero(comp)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, lbl, _ = cv2.kmeans(pts, n, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    parts = []
    for j in range(n):
        q = np.zeros(comp.shape, np.uint8)
        q[ys[lbl.ravel() == j], xs[lbl.ravel() == j]] = 1
        parts.append(q)
    return parts


def split_part(sub, need_split, count, max_r, depth=0):
    """Один кусок → список кусков: эрозией, иначе по площади (k-средних); части проверяются снова."""
    area = int(sub.sum())
    if need_split is None or depth > 3 or not need_split(area, solidity(sub)):
        return [sub], []
    pad = 2                                                     # ноль вокруг: край окна — край куска
    big = cv2.copyMakeBorder(sub, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    parts = split_touching(big, max_r)
    parts = parts and [q[pad:-pad, pad:-pad] for q in parts]
    how = "эрозией"
    if not parts and count is not None:
        cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        n_k = count(area, max(cv2.minAreaRect(np.vstack(cs).astype(np.float32))[1]))
        if n_k >= 2:
            parts = kmeans_split(sub, n_k)
            how = "по площади (k-средних) — проверить глазами"
    if not parts:
        return [sub], []
    out, notes = [], [f"кусок {area} px² поделён {how} на {len(parts)}"]
    for q in parts:
        o, nn = split_part(q, need_split, count, max_r, depth + 1)
        out += o; notes += nn
    return out, notes


def components(mask, need_split=None, max_r=40, count=None):
    """
    Метки связных кусков: (метки, сколько, заметки). Кусок, для которого need_split(площадь,
    плотность), делится эрозией; не поделился, а count(площадь, длинная сторона) >= 2 — k-средних.
    """
    n, lb, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros(mask.shape, np.int32); m = 0; notes = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        sub = (lb[y:y + h, x:x + w] == i).astype(np.uint8)
        parts, nn = split_part(sub, need_split, count, max_r)
        notes += [f"{t} (у {x + w // 2}, {y + h // 2})" for t in nn]
        for q in parts:
            m += 1
            out[y:y + h, x:x + w][q > 0] = m
    return out, m, notes


def blobs(lb, n, img_lab, min_area):
    """Свойства кусков: площадь, повёрнутая рамка, плотность, средний цвет (Lab)."""
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lb == i)
        area = len(ys)
        if area < min_area:
            continue
        x, y = int(xs.min()), int(ys.min()); w, h = int(xs.max()) - x + 1, int(ys.max()) - y + 1
        sub = (lb[y:y + h, x:x + w] == i).astype(np.uint8)
        cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = (np.vstack([c.reshape(-1, 2) for c in cs]) + (x, y)).astype(np.float32)
        hull = cv2.convexHull(pts)
        rect = cv2.minAreaRect(pts)
        L, a, b = (float(v) for v in img_lab[ys, xs].mean(0))
        out.append({"label": i, "area": area, "bbox": (x, y, w, h), "rect": rect,
                    "solidity": area / max(cv2.contourArea(hull), 1.0),
                    "long": float(max(rect[1])), "short": float(min(rect[1])),
                    "lab": (round(L, 1), round(a, 1), round(b, 1))})
    return out


def cookie_color(lab3) -> bool:
    L, a, b = lab3
    hue = float(np.degrees(np.arctan2(b, a)))
    return L >= COOKIE_L and float(np.hypot(a, b)) >= COOKIE_CHROMA and COOKIE_HUE[0] <= hue <= COOKIE_HUE[1]


def rect_json(rect):
    (cx, cy), (w, h), ang = rect
    q = cv2.boxPoints(rect)
    return {"cx": round(cx, 1), "cy": round(cy, 1), "w": round(w, 1), "h": round(h, 1), "angle": round(ang, 1),
            "quad": q.round(1).tolist()}


def yolo_line(xyxy, W, H):
    x0, y0, x1, y1 = xyxy
    return f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"


def clip_box(q, W, H):
    """Повёрнутая рамка → прямоугольник xyxy в кадре и доля, оставшаяся в кадре."""
    x0, y0 = q.min(0); x1, y1 = q.max(0)
    full = max((x1 - x0) * (y1 - y0), 1.0)
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None, 0.0
    return (float(cx0), float(cy0), float(cx1), float(cy1)), float((cx1 - cx0) * (cy1 - cy0) / full)


def preview(img, items, path: Path, mask=None, note=""):
    """items: [(quad|None, xyxy|None, текст, ok)] — зелёные идут в разметку, красные нет."""
    v = img.copy()
    if mask is not None:
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(v, cs, -1, (0, 220, 255), 1)
    for q, xyxy, txt, ok in items:
        col = (60, 220, 60) if ok else (40, 40, 230)
        if q is not None:
            cv2.polylines(v, [np.round(q).astype(np.int32)], True, col, 2)
        if xyxy is not None and (ok or q is None):
            x0, y0, x1, y1 = (int(round(t)) for t in xyxy)
            cv2.rectangle(v, (x0, y0), (x1, y1), (255, 160, 0) if q is not None else col, 1 if q is not None else 2)
        p = (q.min(0) if q is not None else np.array(xyxy[:2])).astype(int)
        cv2.putText(v, txt, (int(p[0]), max(int(p[1]) - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.putText(v, note, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
    cv2.putText(v, note, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    v = cv2.resize(v, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), v, [cv2.IMWRITE_JPEG_QUALITY, 85])


def ang_to(img_f, ref):
    """Угол (градусы) между цветом каждого пикселя и цветом ref (BGR) — от яркости не зависит."""
    a = img_f + 1.0
    b = np.asarray(ref, np.float32) + 1.0
    cos = (a * b).sum(2) / (np.sqrt((a * a).sum(2)) * float(np.linalg.norm(b)))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def vis_by_color(img: dict, Hn: dict, Cp: dict, cookies: list):
    """
    Видимость печенья в каждой позе: доля амодальной маски (перенесённой в позу по крышке),
    где виден цвет этого печенья (угол к его цвету на парковке < VIS_ANG, не темнее VIS_DARK;
    тонкие провода сняты открытием). Часть маски за кадром — не видна.
    Возвращает ({j: {k: доля}}, [цвет BGR печенья j]).
    """
    Hh, Ww = img[0].shape[:2]
    pad = VIS_OPEN + 8
    blur = {k: cv2.blur(img[k], (VIS_BLUR, VIS_BLUR)).astype(np.float32) for k in Cp}
    er = [cv2.erode(own.astype(np.uint8), ell(VIS_ERODE)) for _, own, _ in cookies]
    refs = []
    for e in er:
        sel = (e > 0) & (Cp[0] > 0) if 0 in Cp else None             # видно на парковке 0
        refs.append(np.median(blur[0][sel], 0) if sel is not None and sel.sum() >= 300 else None)
    known = [r for r in refs if r is not None]
    refs = [r if r is not None else (np.median(known, 0) if known else None) for r in refs]
    vis = {j: {} for j in range(len(cookies))}
    for j, e in enumerate(er):
        if refs[j] is None or not e.any():
            continue
        ys, xs = np.nonzero(e)
        x0, y0 = int(xs.min()), int(ys.min())
        crop = e[y0:int(ys.max()) + 1, x0:int(xs.max()) + 1]
        ch, cw = crop.shape
        S = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], float)
        box = np.float32([[[0, 0], [cw, 0], [cw, ch], [0, ch]]])
        for k in blur:
            Hk = (np.eye(3) if k == 0 else Hn[k]) @ S
            q = cv2.perspectiveTransform(box, Hk)[0]
            tx0, ty0 = (int(v) - pad for v in np.floor(q.min(0)))
            tx1, ty1 = (int(v) + pad for v in np.ceil(q.max(0)))
            T = np.array([[1, 0, -tx0], [0, 1, -ty0], [0, 0, 1]], float)
            m = cv2.warpPerspective(crop, T @ Hk, (tx1 - tx0, ty1 - ty0), flags=cv2.INTER_NEAREST)
            tot = int(m.sum())
            ok = np.zeros(m.shape, np.uint8)
            fx0, fy0, fx1, fy1 = max(tx0, 0), max(ty0, 0), min(tx1, Ww), min(ty1, Hh)
            if tot and fx1 > fx0 and fy1 > fy0:
                b = blur[k][fy0:fy1, fx0:fx1]
                ok[fy0 - ty0:fy1 - ty0, fx0 - tx0:fx1 - tx0] = (ang_to(b, refs[j]) < VIS_ANG) & (b.mean(2) >= VIS_DARK)
                ok = cv2.morphologyEx(ok, cv2.MORPH_OPEN, ell(VIS_OPEN))
            vis[j][k] = round(float((ok & m).sum()) / tot, 3) if tot else 0.0
    return vis, refs


# ═══════════════════════════════════════════════════════════════════════
# КАМЕРА A
# ═══════════════════════════════════════════════════════════════════════

def marks_dev(ma: dict, mb: dict):
    """Сдвиг меток 1–4 между кадрами: (медиана, {id: px})."""
    d = {i: float(np.linalg.norm(ma[i][0] - mb[i][0])) for i in ma if i in mb}
    return (float(np.median(list(d.values()))) if d else None), {i: round(v, 2) for i, v in d.items()}


def lid_roi(marks_list, shape, scale=1.10):
    """Крышка по углам меток 1–4 (оболочка, растянутая от центра): маска 0/1."""
    pts = np.vstack([q for mk in marks_list for _, q in mk.values()])
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    c = hull.mean(0)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [(c + (hull - c) * scale).round().astype(np.int32)], 1)
    return m


def park_ref(mk0: dict, mk_empty: dict):
    """Какой пустой кадр парковки брать: меньше всего сдвинутых меток, затем меньшая медиана сдвига."""
    best = None
    for r in PARK:
        dm, d = marks_dev(mk0, mk_empty[r])
        moved = [i for i, v in d.items() if v > ALIGN_PX]
        key = (dm is None or len(d) < 2, len(moved), dm if dm is not None else 1e9)
        if best is None or key < best[0]:
            best = (key, r, dm, d, moved)
    _, r, dm, d, moved = best
    ok = dm is not None and len(d) >= 2 and dm <= ALIGN_PX
    return r, {"ref_frame": r, "median_dev_px": dm and round(dm, 2), "dev_px": d, "moved_markers": moved}, ok


def park_align(img0, mk0: dict, emp: dict, mk_e: dict):
    """
    Пустой кадр парковки для раскладки и гомография крышки G: пустой → раскладка (SIFT по рисунку).
    Метки 1–4, медиана сдвига: <= ALIGN_PX — на месте; до PARK_REG_MAX — крышка сместилась
    относительно камеры и робота (задели при раскладке, качнулась рама): совмещаем по крышке
    и помечаем; больше, не совместилось или после совмещения метки не сходятся — пропуск.
    --strict-align: всё, что больше ALIGN_PX, — пропуск.
    Возвращает (номер пустого кадра, сведения, G|None, "aligned" | "registered" | "skip").
    """
    r, info, ok = park_ref(mk0, mk_e)
    roi_feat = cv2.dilate(lid_roi([mk0, mk_e[r]], img0.shape), ell(121)) * 255
    G, n, rms = match_h(feats(emp[r], roi_feat), feats(img0, roi_feat))
    info["reg"] = {"inliers": n, "rms": rms and round(rms, 2)}
    after = {}
    if G is not None:
        for i in mk0:
            if i in mk_e[r]:
                c = cv2.perspectiveTransform(mk_e[r][i][0].reshape(1, 1, 2).astype(np.float32), G)[0, 0]
                after[i] = round(float(np.linalg.norm(c - mk0[i][0])), 2)
        info["dev_after_reg_px"] = after
        info["moved_markers"] = [i for i, v in after.items() if v > ALIGN_PX]   # переложенные — уже после совмещения
    dm = info["median_dev_px"]
    if ok:
        state = "aligned"
        G = G if G is not None else np.eye(3)
    elif (STRICT or G is None or dm is None or dm > PARK_REG_MAX or len(after) < 2
          or float(np.median(list(after.values()))) > ALIGN_PX):
        state = "skip"
    else:
        state = "registered"
    info["state"] = state
    return r, info, G, state


def a_typical(names: list, ref: str) -> dict:
    """
    Размер одного печенья в A — из самих данных: парковка каждой раскладки против пустой,
    куски цвета печенья, плотные (>= 0.95) и прямоугольные (заполнение рамки >= 0.85);
    медиана, затем медиана тех, что в 0.5–1.5 от неё (обрезки штангой и слипшиеся уходят).
    """
    rows = []
    emp = {r: imread(DATASET / ref / f"A_{r:03d}.jpg") for r in PARK}
    mk_e = {r: lid_marks(emp[r]) for r in PARK}
    for lay in names:
        p = DATASET / lay / "A_000.jpg"
        if not p.exists():
            continue
        img = imread(p)
        mk = lid_marks(img)
        r, _, G, state = park_align(img, mk, emp, mk_e)
        if state == "skip":
            continue
        roi = lid_roi([mk, mk_e[r]], img.shape)
        warp = cv2.warpPerspective(emp[r], G, img.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ign = quads_mask(img.shape, marks_quads(img) + [cv2.perspectiveTransform(q[None], G)[0] for q in marks_quads(emp[r])])
        m, _, _ = change(img, warp, emp[r], roi, ign)
        lb, n, _ = components(m)
        for b in blobs(lb, n, lab(img), A_FRAG_MIN):
            if cookie_color(b["lab"]) and b["solidity"] >= 0.95 and b["area"] / max(b["long"] * b["short"], 1) >= 0.85:
                rows.append((b["area"], b["long"], b["short"]))
    if not rows:
        return {"area": 12500.0, "long": 135.0, "short": 97.0, "n": 0, "from": "по умолчанию"}
    a = np.array(rows, float)
    med = np.median(a[:, 0])
    sel = a[(a[:, 0] >= 0.5 * med) & (a[:, 0] <= 1.5 * med)]
    t = np.median(sel, 0)
    return {"area": round(float(t[0]), 1), "long": round(float(t[1]), 1), "short": round(float(t[2]), 1),
            "n": int(len(sel)), "n_all": int(len(a)), "from": "парковки раскладок"}


def a_ranges(typ: dict) -> dict:
    """Диапазоны амодального печенья в A от типичного размера."""
    return {"area": (round(A_AREA_K[0] * typ["area"]), round(A_AREA_K[1] * typ["area"])),
            "short_min": round(A_SHORT_K * typ["short"], 1), "long_max": round(A_LONG_K * typ["long"], 1),
            "solidity_min": A_SOLID, "split_area": round(A_SPLIT_K * typ["area"]), "typical_area": typ["area"],
            "typical_long": typ["long"], "typical_short": typ["short"]}


def clean(out_lab: Path, out_prev: Path, cam: str):
    """Старая разметка этой камеры — вон: пропущенная поза не должна остаться с прошлым файлом."""
    for f in list(out_lab.glob(f"{cam}_*.txt")) + list(out_prev.glob(f"{cam}_*.jpg")):
        f.unlink()


def label_A(lay: str, ref: str, out_lab: Path, out_prev: Path, ks: list, log: list, rng: dict):
    clean(out_lab, out_prev, "A")
    D, R = DATASET / lay, DATASET / ref
    img = {k: imread(D / f"A_{k:03d}.jpg") for k in ks}
    emp = {k: imread(R / f"A_{k:03d}.jpg") for k in ks}
    Hh, Ww = img[0].shape[:2]
    mk = {k: lid_marks(img[k]) for k in ks}
    mk0 = {k: lid_marks(emp[k]) for k in ks}
    res = {"cam": "A", "ref": ref, "flags": [], "poses": {}}

    # 1) парковка: какой пустой кадр брать, на месте ли крышка (метки 1–4), совмещение крышки G
    rp, res["park"], G, state = park_align(img[0], mk[0], {r: emp[r] for r in PARK}, {r: mk0[r] for r in PARK})
    if state == "skip":
        res["flags"].append(f"крышка в A сдвинута против {ref}/{rp} и не совмещается: {res['park']} — раскладка пропущена")
        log.append(f"{lay} A: ПРОПУСК — {res['flags'][-1]}")
        res["skipped"] = True
        return res
    if state == "registered":
        res["flags"].append(f"крышка в A на парковке сдвинута против {ref}/{rp} на {res['park']['median_dev_px']} px "
                            f"(метки {res['park']['dev_px']}) — совмещено по рисунку крышки, после совмещения "
                            f"{res['park']['dev_after_reg_px']}")
    if res["park"]["moved_markers"]:
        res["flags"].append(f"метки {res['park']['moved_markers']} стоят иначе, чем в {ref}/{rp} "
                            f"(переложены) — их места не сравниваются")
    roi0 = lid_roi([mk[0], mk0[rp]], img[0].shape)
    roi_feat = cv2.dilate(roi0, ell(121))                     # крышка уезжает до ~30 px

    # 2) гомографии «парковка → поза k» по рисунку крышки: раскладка (от 0) и пустая (от rp)
    f_n = {k: feats(img[k], roi_feat * 255) for k in ks}
    f_e = {k: feats(emp[k], roi_feat * 255) for k in ks}
    Hn, He = {0: np.eye(3)}, {rp: np.eye(3)}
    for k in ks:
        pk = res["poses"].setdefault(k, {})
        if k != 0:
            Hn[k], n, rms = match_h(f_n[0], f_n[k])
            pk["reg_layout"] = {"inliers": n, "rms": rms and round(rms, 2)}
        if k != rp:
            He[k], n, rms = match_h(f_e[rp], f_e[k])
            pk["reg_empty"] = {"inliers": n, "rms": rms and round(rms, 2)}

    # 3) изменения в каждой позе (в её координатах) и они же в координатах парковки
    C, Cp = {}, {}
    for k in ks:
        pk = res["poses"][k]
        rk = rp if k in PARK else k                               # парковка — лучший пустой кадр парковки
        if Hn.get(k) is None or He.get(rk) is None:
            pk["flag"] = "не совместилось по крышке"
            res["flags"].append(f"A/{k}: не совместилось по крышке")
            continue
        M = Hn[k] @ G @ np.linalg.inv(He[rk])                     # пустой кадр rk → кадр k раскладки
        warp = cv2.warpPerspective(emp[rk], M, (Ww, Hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        roi_k = cv2.warpPerspective(roi0, Hn[k], (Ww, Hh), flags=cv2.INTER_NEAREST)
        ign = quads_mask(img[k].shape, marks_quads(img[k]) + [cv2.perspectiveTransform(q[None], M)[0]
                                                              for q in marks_quads(emp[rk])])
        m, de, fit = change(img[k], warp, emp[rk], roi_k, ign)
        C[k] = m
        Cp[k] = m if k == 0 else cv2.warpPerspective(m, np.linalg.inv(Hn[k]), (Ww, Hh), flags=cv2.INTER_NEAREST)
        sh = cv2.perspectiveTransform(np.float32([[[Ww / 2, Hh / 2]]]), Hn[k])[0, 0] - (Ww / 2, Hh / 2)
        sh_e = cv2.perspectiveTransform(np.float32([[[Ww / 2, Hh / 2]]]), M)[0, 0] - (Ww / 2, Hh / 2)
        dm_k, _ = marks_dev(mk[k], mk0[rk])
        bgv = de[(roi_k > 0) & (ign == 0) & (m == 0)]
        pk.update({"empty_frame": rk,
                   "lid_shift_vs_park_px": [round(float(sh[0]), 1), round(float(sh[1]), 1)],
                   "lid_shift_vs_empty_px": [round(float(sh_e[0]), 1), round(float(sh_e[1]), 1)],
                   "marks_dev_vs_empty_px": dm_k and round(dm_k, 2),
                   "gain_offset": [[round(g, 3), round(o, 1)] for g, o in fit],
                   "de_bg_p50_p99": [round(float(np.percentile(bgv, 50)), 1), round(float(np.percentile(bgv, 99)), 1)]
                   if bgv.size else None})

    # 4) печенье на парковке: куски цвета печенья (0 и 8 вместе) — зёрна; голоса поз 1..7 достраивают
    lab0 = lab(img[0])
    park = np.zeros((Hh, Ww), np.uint8)
    for k in PARK:
        if k in Cp:
            park |= Cp[k]
    lbp, n_p, _ = components(park)
    seeds = np.zeros((Hh, Ww), np.uint8)
    res["park_blobs"] = []
    for f in blobs(lbp, n_p, lab0, A_FRAG_MIN):
        res["park_blobs"].append({"area": f["area"], "lab": f["lab"], "solidity": round(f["solidity"], 3),
                                  "long": round(f["long"], 1), "short": round(f["short"], 1),
                                  "cookie_color": cookie_color(f["lab"])})
        if cookie_color(f["lab"]):
            seeds[lbp == f["label"]] = 1
    votes = np.zeros((Hh, Ww), np.uint8)
    for k in ks:
        if k not in PARK and k in Cp:
            votes += Cp[k]
    support = seeds | ((votes >= VOTE_MIN) & (roi0 > 0)).astype(np.uint8)
    support = cv2.morphologyEx(support, cv2.MORPH_CLOSE, ell(CLOSE_K))
    support = fill_holes(cv2.morphologyEx(support, cv2.MORPH_OPEN, ell(OPEN_K)))
    if DEBUG:
        dbg = img[0].copy(); dbg[votes >= 1] = (0, 0, 255); dbg[votes >= VOTE_MIN] = (0, 255, 255)
        dbg[seeds > 0] = (0, 255, 0)
        out_prev.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_prev / "_votes_A.jpg"), cv2.addWeighted(img[0], 0.5, dbg, 0.5, 0))
    def count(area, long):
        big = area >= A_KMEANS_K * rng["typical_area"] or long > rng["long_max"]
        return max(2, int(round(area / rng["typical_area"]))) if big else 1
    lbs, n_s, notes = components(support, lambda a, s: a > rng["split_area"] or (s < 0.9 and a > 0.8 * rng["area"][0]),
                                 count=count)
    res["flags"] += [f"A: {t}" for t in notes]
    cookies = []
    for c in blobs(lbs, n_s, lab0, A_FRAG_MIN):
        own = lbs == c["label"]
        seed_px = int((seeds[own] > 0).sum())
        if seed_px == 0:                                          # без опоры на парковке — не печенье
            continue
        info = {"area": c["area"], "long": round(c["long"], 1), "short": round(c["short"], 1),
                "solidity": round(c["solidity"], 3), "lab": c["lab"], "seed_px": seed_px}
        why = []
        if not (rng["area"][0] <= c["area"] <= rng["area"][1]):
            why.append("площадь")
        if c["short"] < rng["short_min"] or c["long"] > rng["long_max"]:
            why.append("стороны")
        # рыхлый кусок (часть под штангой не достроилась голосами) берём, если его повёрнутая
        # рамка — ровно одно печенье по размеру: рамка по крайним точкам от выемок не зависит
        fits = (abs(c["long"] / rng["typical_long"] - 1) <= A_FIT_TOL
                and abs(c["short"] / rng["typical_short"] - 1) <= A_FIT_TOL)
        if c["solidity"] < rng["solidity_min"] and not (fits and c["solidity"] >= A_SOLID_FIT):
            why.append("плотность")
        if (c["long"] < (1 - A_FIT_TOL) * rng["typical_long"] and c["short"] >= (1 - A_FIT_TOL) * rng["typical_short"]
                and not why):
            res["flags"].append(f"A: печенье у ({c['rect'][0][0]:.0f}, {c['rect'][0][1]:.0f}) короче типичного "
                                f"({c['long']:.0f} < {rng['typical_long']:.0f} px) — край мог остаться под штангой")
        if c["solidity"] < rng["solidity_min"] and not why:
            info["note"] = "рыхлое, принято по размеру рамки"
        if why:
            res["flags"].append(f"A: отброшен кусок {info} ({', '.join(why)})")
            continue
        cookies.append((c, own, info))

    # 5) видимость и разметка по позам
    res["cookies"] = []
    vis_c, refs = vis_by_color(img, Hn, Cp, cookies)
    for j, (c, own, info) in enumerate(cookies):
        n_own = float(own.sum())
        vis_ch = {k: round(float((Cp[k][own] > 0).sum()) / n_own, 3) for k in Cp}   # прежняя мера, для сравнения
        vis = {k: vis_c[j].get(k, 0.0) for k in Cp}
        res["cookies"].append({"id": j, **rect_json(c["rect"]), **info,
                               "color_bgr": refs[j] is not None and [round(float(v), 1) for v in refs[j]],
                               "vis": vis, "vis_change": vis_ch})
        v0, v8 = vis.get(0), vis.get(8)
        if v0 is not None and v8 is not None and abs(v0 - v8) > 0.25:
            res["flags"].append(f"A: печенье {j} на парковке 0 и 8 видно по-разному ({v0} / {v8})")
    q0 = {j: cv2.boxPoints(c["rect"]).astype(np.float32) for j, (c, _, _) in enumerate(cookies)}
    for k in ks:
        pk = res["poses"][k]
        if k not in C:
            continue
        lines, items, boxes = [], [], []
        for j in q0:
            q = cv2.perspectiveTransform(q0[j][None], Hn[k])[0] if k else q0[j]
            v = res["cookies"][j]["vis"][k]
            xyxy, inside = clip_box(q, Ww, Hh)
            ok = v >= VIS_MIN and xyxy is not None and inside >= 0.5
            boxes.append({"id": j, "quad": q.round(1).tolist(), "xyxy": xyxy and [round(t, 1) for t in xyxy],
                          "vis": v, "vis_change": res["cookies"][j]["vis_change"][k], "kept": ok})
            if ok:
                lines.append(yolo_line(xyxy, Ww, Hh))
            items.append((q, xyxy, f"{j}:{v:.2f}", ok))
        pk["boxes"] = boxes
        pk["n"] = len(lines)
        (out_lab / f"A_{k}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        preview(img[k], items, out_prev / f"A_{k}.jpg", C[k],
                f"{lay} A/{k}  labels {len(lines)}/{len(q0)}  lid shift {pk.get('lid_shift_vs_park_px')}")
    # перекрёстная проверка парковок: печенье по одному кадру 0 и по одному кадру 8
    if 0 in Cp and 8 in Cp:
        a0, a8 = (Cp[0] & seeds) > 0, (Cp[8] & seeds) > 0
        res["park_cross"] = {"iou_0_8": round(float((a0 & a8).sum()) / max(float((a0 | a8).sum()), 1.0), 3),
                             "cookies_0": sum(1 for c in res["cookies"] if c["vis"].get(0, 0) >= VIS_MIN),
                             "cookies_8": sum(1 for c in res["cookies"] if c["vis"].get(8, 0) >= VIS_MIN)}
    res["n_cookies"] = len(cookies)
    log.append(f"{lay} A: печений {len(cookies)}  по позам " +
               " ".join(f"{k}:{res['poses'][k].get('n', '-')}" for k in ks))
    return res


# ═══════════════════════════════════════════════════════════════════════
# КАМЕРА B
# ═══════════════════════════════════════════════════════════════════════

_PLAT = {}


def platform_mask(ref: str, ks: list, shape):
    """Платформа и присоска в кадре B неподвижны: малый разброс яркости по всем позам пустой крышки."""
    if ref not in _PLAT:
        g = np.stack([cv2.GaussianBlur(cv2.cvtColor(imread(DATASET / ref / f"B_{k:03d}.jpg"), cv2.COLOR_BGR2GRAY),
                                       (9, 9), 0).astype(np.float32) for k in ks])
        m = (g.std(0) < 12).astype(np.uint8)
        m[shape[0] // 2:] = 0                                      # платформа — только верх кадра
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ell(9))
        _PLAT[ref] = cv2.dilate(m, ell(41))
    return _PLAT[ref]


WHY_EN = {"цвет": "color", "площадь": "area", "плотность": "solid", "вытянутость": "aspect", "полоска": "sliver"}


def a_quads(resA) -> dict:
    """Амодальные рамки печений из A по позам (координаты A_k): {k: [(id, quad)]}."""
    if not resA or resA.get("skipped"):
        return {}
    return {int(k): [(b["id"], np.array(b["quad"], float)) for b in p.get("boxes", [])]
            for k, p in resA.get("poses", {}).items() if p.get("boxes")}


def b_polys(geom, k, quads, shape) -> list:
    """Печенья из A в кадре B_k: [{id, poly, area (весь верх), in_px (в кадре), mask, ybot}]."""
    Hh, Ww = shape[:2]
    out = []
    for j, q in quads:
        u = AB.project_quad(geom, k, q)
        if u is None:
            continue
        m = np.zeros((Hh, Ww), np.uint8)
        cv2.fillPoly(m, [np.round(u).astype(np.int32)], 1)
        n = int(m.sum())
        if n < B_POLY_MIN:
            continue
        out.append({"id": j, "poly": u, "area": float(cv2.contourArea(u)), "in_px": n, "mask": m,
                    "ybot": float(u[:, 1].max())})
    return out


def b_align(polys, m, roi):
    """Сдвиг проекции к маске изменений (±B_SHIFT, по 1/4 кадра): ((dx, dy), IoU до, после)."""
    s = 4
    sm = lambda x: cv2.resize(x, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_NEAREST)
    u = np.zeros(m.shape, np.uint8)
    for p in polys:
        u |= p["mask"]
    u, mm, rr = sm(u), sm(m) > 0, sm(roi) > 0

    def iou(dx, dy):
        t = cv2.warpAffine(u, np.float32([[1, 0, dx / s], [0, 1, dy / s]]), u.shape[::-1], flags=cv2.INTER_NEAREST) > 0
        t &= rr
        return float((t & mm).sum()) / max(float((t | (mm & rr)).sum()), 1.0)
    i0 = iou(0, 0)
    best = max(((iou(dx, dy), dx, dy) for dx in range(-B_SHIFT, B_SHIFT + 1, 6) for dy in range(-B_SHIFT, B_SHIFT + 1, 6)))
    if best[0] - i0 < B_SHIFT_GAIN:
        return (0, 0), i0, i0
    return (best[1], best[2]), i0, best[0]


def shift_polys(polys, dx, dy):
    if not (dx or dy):
        return polys
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    out = []
    for p in polys:
        m = cv2.warpAffine(p["mask"], M, p["mask"].shape[::-1], flags=cv2.INTER_NEAREST)
        out.append({**p, "poly": p["poly"] + (dx, dy), "mask": m, "in_px": int(m.sum()), "ybot": p["ybot"] + dy})
    return [p for p in out if p["in_px"] >= B_POLY_MIN]


def split_by_polys(sub, pms, ybots):
    """Кусок → части по ближайшему печенью из A; где многоугольники перекрылись — ближнее к камере (ниже в кадре)."""
    rank = np.argsort(np.argsort(-np.asarray(ybots)))
    score = np.stack([cv2.distanceTransform((1 - pm).astype(np.uint8), cv2.DIST_L2, 5) + 0.01 * r
                      for pm, r in zip(pms, rank)])
    own = score.argmin(0)
    return [((own == j) & sub).astype(np.uint8) for j in range(len(pms)) if ((own == j) & sub).any()]


def b_parts(m, polys):
    """
    Куски маски B. Кусок на двух и больше печеньях из A делится между ними (слипшиеся печенья
    почти выпуклы — по плотности их не видно); на одном — как есть; без проекции и на кусках
    без печенья из A — эрозией, как раньше. Возвращает (метки, сколько, заметки, {метка: id из A}).
    """
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros(m.shape, np.int32); cnt = 0; notes = []; split_ids = {}
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        sub = lb[y:y + h, x:x + w] == i
        hit = []
        if polys is not None:
            hit = [j for j, p in enumerate(polys)
                   if int((p["mask"][y:y + h, x:x + w] & sub).sum()) >= B_POLY_COV * p["in_px"]]
        if len(hit) >= 2:
            parts = split_by_polys(sub, [polys[j]["mask"][y:y + h, x:x + w] for j in hit], [polys[j]["ybot"] for j in hit])
            ids = [polys[j]["id"] for j in hit]
            notes.append(f"кусок {area} px² у ({x + w // 2}, {y + h // 2}) поделён по печеньям A {ids}")
        elif polys is None or not hit:
            parts, nn = split_part(sub.astype(np.uint8), lambda a, s_: s_ < B_SPLIT_SOLID, None, 90)
            notes += [f"{t} (у {x + w // 2}, {y + h // 2})" for t in nn]
        else:
            parts = [sub.astype(np.uint8)]
        for q in parts:
            cnt += 1
            out[y:y + h, x:x + w][q > 0] = cnt
            if len(hit) >= 2:
                split_ids[cnt] = True
    return out, cnt, notes, split_ids


def hue_cookie(lab3) -> bool:
    """Оттенок печенья без порога яркости: в тени печенье темнеет до L≈20 и краснеет до ~65°."""
    L, a, b = lab3
    hue = float(np.degrees(np.arctan2(b, a)))
    return float(np.hypot(a, b)) >= 10.0 and COOKIE_HUE[0] - 8 <= hue <= COOKIE_HUE[1]


def label_B(lay: str, ref: str, out_lab: Path, out_prev: Path, ks: list, log: list, geom=None, quadsA=None):
    clean(out_lab, out_prev, "B")
    D, R = DATASET / lay, DATASET / ref
    res = {"cam": "B", "ref": ref, "flags": [], "poses": {}, "geom": bool(geom and quadsA)}
    first = imread(D / "B_000.jpg")
    Hh, Ww = first.shape[:2]
    work = (1 - platform_mask(ref, ks, first.shape)).astype(np.uint8)
    work[: int(Hh * 0.25)] = 0                                     # верх — штора и рейки, крышки там нет
    for k in ks:
        img, emp = imread(D / f"B_{k:03d}.jpg"), imread(R / f"B_{k:03d}.jpg")
        pk = res["poses"].setdefault(k, {})
        H, n, rms = match_h(feats(emp, work * 255), feats(img, work * 255), min_inl=30)
        pk["reg"] = {"inliers": n, "rms": rms and round(rms, 2)}
        if H is None:
            pk["flag"] = "не совместилось"
            res["flags"].append(f"B/{k}: не совместилось с {ref} (инлаеров {n}) — без разметки")
            preview(img, [], out_prev / f"B_{k}.jpg", None, f"{lay} B/{k}  NOT REGISTERED")
            continue
        warp = cv2.warpPerspective(emp, H, (Ww, Hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        roi = work & cv2.warpPerspective(np.ones((Hh, Ww), np.uint8), H, (Ww, Hh), flags=cv2.INTER_NEAREST)
        ign = quads_mask(img.shape, marks_quads(img) + [cv2.perspectiveTransform(q[None], H)[0]
                                                        for q in marks_quads(emp)], grow=20)
        m, de, fit = change(img, warp, None, roi, ign, close_k=B_CLOSE_K)
        sh = cv2.perspectiveTransform(np.float32([[[Ww / 2, Hh * 0.75]]]), H)[0, 0] - (Ww / 2, Hh * 0.75)
        pk.update({"shift_px": [round(float(sh[0]), 1), round(float(sh[1]), 1)],
                   "gain_offset": [[round(g, 3), round(o, 1)] for g, o in fit]})
        # печенья из A в этом кадре
        polys = None
        if geom and quadsA and k in quadsA:
            polys = b_polys(geom, k, quadsA[k], img.shape)
            if polys:
                (dx, dy), i0, i1 = b_align(polys, m, roi)
                polys = shift_polys(polys, dx, dy)
                pk["proj"] = {"n": len(polys), "shift": [dx, dy], "iou": [round(i0, 3), round(i1, 3)]}
            else:
                pk["proj"] = {"n": 0}
        lb, nb, notes, split_ids = b_parts(m, polys)
        pk["splits"] = notes
        lines, items, boxes, rej, doubt = [], [], [], [], []
        acc_rects = []
        for b in blobs(lb, nb, lab(img), 1500):
            x, y, w, h = b["bbox"]
            edge = x <= B_EDGE or y <= B_EDGE or x + w >= Ww - B_EDGE or y + h >= Hh - B_EDGE
            split = b["label"] in split_ids
            why = []
            if not cookie_color(b["lab"]) and not (split and hue_cookie(b["lab"])):
                why.append("цвет")
            if b["area"] < B_AREA_MIN:
                why.append("площадь")
            if b["solidity"] < B_SOLID:
                why.append("плотность")
            if not edge and b["long"] / max(b["short"], 1) > B_ASPECT:
                why.append("вытянутость")
            if edge and b["short"] < B_EDGE_SHORT:
                why.append("полоска")
            info = {"area": b["area"], "lab": b["lab"], "solidity": round(b["solidity"], 3),
                    "long": round(b["long"], 1), "short": round(b["short"], 1), "edge": edge}
            xyxy = (float(x), float(y), float(x + w - 1), float(y + h - 1))
            if polys:                                                 # чьё это печенье из A
                own = lb[y:y + h, x:x + w] == b["label"]
                cov = [(int((p["mask"][y:y + h, x:x + w] & own).sum()) / max(b["area"], 1), p["id"]) for p in polys]
                best = max(cov) if cov else (0.0, None)
                info.update({"a_id": best[1] if best[0] > 0 else None, "a_share": round(best[0], 3)})
            if split:
                info["split_by_A"] = True
            if why:
                rej.append({**info, "why": why, "xyxy": [round(t, 1) for t in xyxy]})
                items.append((None, xyxy, ",".join(WHY_EN[t] for t in why), False))
                # крупное и плотное, но отброшено — возможно, печенье без рамки: кадр под сомнением
                if b["area"] >= B_AREA_MIN and "полоска" not in why and (cookie_color(b["lab"]) or b["solidity"] >= 0.85):
                    doubt.append({**info, "why": why})
                continue
            if b["solidity"] < B_SURE_SOLID and not split:            # рыхлая: два печенья слиплись или маска с дырой
                doubt.append({**info, "why": ["рыхлая рамка"]})
            boxes.append({**rect_json(b["rect"]), "xyxy": [round(t, 1) for t in xyxy], **info})
            acc_rects.append((x, y, x + w, y + h))
            lines.append(yolo_line(xyxy, Ww, Hh))
            items.append((None, xyxy, f"{len(lines) - 1}{' edge' if edge else ''}{' split' if split else ''}", True))
        acc = np.zeros((Hh, Ww), bool)
        for x0, y0, x1, y1 in acc_rects:
            acc[y0:y1, x0:x1] = True
        # отброшенный кусок цвета печенья (и в тени) размером с заметную часть печенья, не внутри рамки
        typ = float(np.median([p["area"] for p in polys])) if polys else \
            float(np.median([bx["area"] for bx in boxes])) if boxes else B_TYP_AREA
        for r in rej:
            if not hue_cookie(r["lab"]):
                continue
            t_r = typ
            if polys and r.get("a_id") is not None and r.get("a_share", 0) >= 0.2:
                t_r = next(p["area"] for p in polys if p["id"] == r["a_id"])
            x0, y0, x1, y1 = (int(v) for v in r["xyxy"])
            if acc[y0:y1 + 1, x0:x1 + 1].mean() >= 0.5:               # внутри принятой рамки — кусок того же печенья
                continue
            if r["area"] >= B_HUE_AREA * t_r:
                doubt.append({"area": r["area"], "lab": r["lab"], "solidity": r["solidity"],
                              "why": [f"отброшен кусок цвета печенья ({r['area']} px² >= {B_HUE_AREA} × {t_r:.0f})"]})
        # печенье из A, видимое в кадре, без рамки; рамка без печенья из A; две середины в одной рамке
        missing, stray, multi = [], [], []
        if polys:
            for p in polys:
                if p["in_px"] < B_EXPECT_IN * p["area"] or (p["mask"] & roi).sum() < 0.5 * p["in_px"]:
                    continue
                if not any(p["mask"][y0:y1, x0:x1].sum() >= B_COVER * p["in_px"] for x0, y0, x1, y1 in acc_rects):
                    missing.append(p["id"])
            for bi, (x0, y0, x1, y1) in enumerate(acc_rects):
                ra = max((x1 - x0) * (y1 - y0), 1)
                if max((p["mask"][y0:y1, x0:x1].sum() / ra for p in polys), default=0) < B_STRAY:
                    stray.append(bi)
                cen = []
                for p in polys:
                    mo = cv2.moments(p["mask"], binaryImage=True)
                    if mo["m00"]:
                        cx, cy = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
                        if x0 <= cx < x1 and y0 <= cy < y1:
                            cen.append(p["id"])
                if len(cen) >= 2:
                    multi.append((bi, cen))
            if missing:
                doubt.append({"why": [f"печенье из A {missing} в кадре без рамки"]})
            if stray:
                doubt.append({"why": [f"рамка {stray} без печенья из A"]})
            if multi:
                doubt.append({"why": [f"в рамке {bi} середины печений A {c}" for bi, c in multi]})
        pk.update({"boxes": boxes, "rejected": rej, "n": len(lines), "doubtful": bool(doubt),
                   "doubt": [d["why"] for d in doubt]})
        if missing or stray or multi:
            pk.update({"a_missing": missing, "a_stray": stray, "a_multi": multi})
        if doubt:
            res["flags"].append(f"B/{k}: под сомнением — {[(d.get('area'), d.get('lab'), d.get('solidity'), d['why']) for d in doubt]}")
        (out_lab / f"B_{k}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        tag = []
        if missing: tag.append(f"miss A{missing}")
        if stray: tag.append("stray")
        if multi: tag.append("2 in box")
        if doubt and not tag: tag.append("rejected cookie-like")
        if polys:
            for p in polys:
                col = (255, 0, 255) if p["id"] in missing else (255, 255, 0)
                cv2.polylines(img, [np.round(p["poly"]).astype(np.int32)], True, col, 2)
                c = p["poly"].mean(0)
                cv2.putText(img, f"A{p['id']}", (int(c[0]), int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
        preview(img, items, out_prev / f"B_{k}.jpg", m, f"{lay} B/{k}  labels {len(lines)}  shift {pk['shift_px']}"
                + (f"  proj A {pk['proj'].get('shift')}" if pk.get("proj", {}).get("n") else "")
                + ("  DOUBTFUL: " + "; ".join(tag) if doubt else ""))
    log.append(f"{lay} B: по позам " + " ".join(f"{k}:{res['poses'][k].get('n', '-')}" for k in ks))
    return res


# ═══════════════════════════════════════════════════════════════════════

def int_keys(lay_res: dict) -> dict:
    """После JSON номера поз — строки; вернуть int."""
    for r in lay_res.values():
        if isinstance(r, dict) and "poses" in r:
            r["poses"] = {int(k): v for k, v in r["poses"].items()}
            for c in r.get("cookies", []):
                c["vis"] = {int(k): v for k, v in c["vis"].items()}
    return lay_res


def same_poses(a: list, b: list) -> bool:
    if len(a) != len(b):
        return False
    return all(max(abs((p.get(c) or 0) - (q.get(c) or 0)) for c in "xyz") <= 1.0 for p, q in zip(a, b))


def main():
    global DATASET, DEBUG, STRICT
    ap = argparse.ArgumentParser(description="авторазметка печенья по разности с пустой крышкой")
    ap.add_argument("layouts", nargs="*", help="L01 L02 … (по умолчанию все, кроме L00 и L99)")
    ap.add_argument("--root", default=str(DATASET))
    ap.add_argument("--ref", default=EMPTY)
    ap.add_argument("--cams", default="AB")
    ap.add_argument("--debug", action="store_true", help="карта голосов A в preview/<Lnn>/_votes_A.jpg")
    ap.add_argument("--strict-align", action="store_true",
                    help=f"A: раскладку, где крышка сдвинута > {ALIGN_PX} px, пропускать, а не совмещать")
    ap.add_argument("--recal-geom", action="store_true", help="B: пересчитать геометрию A → B (labels_auto/ab_geom.json)")
    ap.add_argument("--no-geom", action="store_true", help="B: без проекции печенья из A (как раньше)")
    args = ap.parse_args()
    DATASET, DEBUG, STRICT = Path(args.root), args.debug, args.strict_align
    out_root, prev_root = DATASET / "labels_auto", DATASET / "preview"
    names = args.layouts or sorted(p.name for p in DATASET.glob("L[0-9][0-9]") if p.is_dir() and p.name not in SKIP)
    ref_meta = meta(DATASET / args.ref)
    ks = [m["i"] for m in ref_meta]
    old_p = out_root / "summary.json"
    old = json.loads(old_p.read_text(encoding="utf-8")) if old_p.exists() else {}
    summary = {k: int_keys(v) for k, v in old.items() if not k.startswith("_") and "skipped" not in v}
    log, rows = [], []
    t0 = time.time()
    good = []
    for lay in names:
        if same_poses(meta(DATASET / lay), ref_meta):
            good.append(lay)
        else:
            log.append(f"{lay}: позы не совпадают с {args.ref} — пропуск")
            summary[lay] = {"skipped": "позы не совпадают с " + args.ref}
            print(log[-1], flush=True)
    typ = rng = None
    if "A" in args.cams:
        every = sorted(p.name for p in DATASET.glob("L[0-9][0-9]") if p.is_dir() and p.name not in SKIP
                       and same_poses(meta(p), ref_meta))
        typ = a_typical(every, args.ref)                    # размер печенья — по всем раскладкам, не только этим
        rng = a_ranges(typ)
        print(f"A: типичное печенье {typ}\n   диапазоны {rng}", flush=True)
    geom = None
    if "B" in args.cams and not args.no_geom:               # где печенье из A лежит в кадре B
        AB.P = sys.modules[__name__]
        gp = out_root / "ab_geom.json"
        geom = None if args.recal_geom else AB.load(gp)
        if geom is None:
            print("A→B: считаю геометрию (ds_ab_geom.py)…", flush=True)
            try:
                every_b = sorted(p.name for p in DATASET.glob("L[0-9][0-9]") if p.is_dir() and p.name not in SKIP
                                 and same_poses(meta(p), ref_meta))
                geom = AB.calibrate(every_b, args.ref, log=lambda t: print(t, flush=True))
                out_root.mkdir(parents=True, exist_ok=True)
                AB.save(geom, gp)
            except Exception as e:                           # без геометрии B размечается по-старому
                print(f"A→B: геометрия не сложилась ({e}) — B без проекции печенья из A", flush=True)
                log.append(f"A→B: геометрия не сложилась ({e})")
                geom = None
        if geom is not None:
            log.append(f"A→B: высота крышки {geom['h']:.0f}, по позам " +
                       " ".join(f"{k}:{c['used']}/{c['err_sift_px'] if c['used'] == 'sift' else c['err_pred_px']}px"
                                for k, c in sorted(geom["check"].items())))
    for lay in good:
        out_lab, out_prev = out_root / lay, prev_root / lay
        out_lab.mkdir(parents=True, exist_ok=True)
        prev = out_lab / "boxes.json"                       # другие камеры прошлого прогона не теряем
        summary[lay] = int_keys(json.loads(prev.read_text(encoding="utf-8"))) if prev.exists() else {}
        for cam in args.cams:
            r = (label_A(lay, args.ref, out_lab, out_prev, ks, log, rng) if cam == "A"
                 else label_B(lay, args.ref, out_lab, out_prev, ks, log, geom, a_quads(summary[lay].get("A"))))
            summary[lay][cam] = r
            print(log[-1], flush=True)
        prev.write_text(json.dumps(summary[lay], ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for lay, s in summary.items():
        if "skipped" in s:
            continue
        mt = meta(DATASET / lay)
        for cam, r in s.items():
            for k in ks:
                p = r["poses"].get(k, {})
                rows.append({"layout": lay, "cam": cam, "pose": k, "tag": mt[k].get("tag") if k < len(mt) else "",
                             "labels": p.get("n", ""), "cookies_A": r.get("n_cookies", ""),
                             "flag": p.get("flag") or ("под сомнением" if p.get("doubtful") else "")})
    th = dict(old.get("_thresholds", {}))
    if typ is None:                                          # A в этот раз не считали — прежние размеры
        typ, rng = th.get("A_typical"), th.get("A_ranges")
    summary["_thresholds"] = {
        "ALIGN_PX": ALIGN_PX, "PARK_REG_MAX": PARK_REG_MAX, "STRICT": STRICT, "TOL": TOL, "DE_LO": DE_LO, "DE_HI": DE_HI, "OPEN_K": OPEN_K, "CLOSE_K": CLOSE_K,
        "B_CLOSE_K": B_CLOSE_K, "K_ANG": K_ANG, "ANG_MIN_V": ANG_MIN_V, "B_SPLIT_SOLID": B_SPLIT_SOLID, "VOTE_MIN": VOTE_MIN, "VIS_MIN": VIS_MIN, "COOKIE_HUE": COOKIE_HUE, "COOKIE_CHROMA": COOKIE_CHROMA, "COOKIE_L": COOKIE_L,
        "A_FRAG_MIN": A_FRAG_MIN, "A_FIT_TOL": A_FIT_TOL, "A_SOLID_FIT": A_SOLID_FIT, "A_KMEANS_K": A_KMEANS_K, "A_typical": typ, "A_ranges": rng,
        "B_AREA_MIN": B_AREA_MIN, "B_SOLID": B_SOLID, "B_ASPECT": B_ASPECT, "B_EDGE_SHORT": B_EDGE_SHORT, "B_SURE_SOLID": B_SURE_SOLID,
        "VIS_BLUR": VIS_BLUR, "VIS_ANG": VIS_ANG, "VIS_DARK": VIS_DARK, "VIS_OPEN": VIS_OPEN, "VIS_ERODE": VIS_ERODE,
        "B_POLY_COV": B_POLY_COV, "B_EXPECT_IN": B_EXPECT_IN, "B_COVER": B_COVER, "B_STRAY": B_STRAY,
        "B_HUE_AREA": B_HUE_AREA, "B_SHIFT": B_SHIFT, "COOKIE_T": AB.COOKIE_T}
    summary["_stats"] = stats(summary)
    summary["_log"] = log
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float),
                                           encoding="utf-8")
    with open(out_root / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["layout"])
        w.writeheader(); w.writerows(rows)
    print_table(summary, ks)
    print(f"готово за {time.time() - t0:.0f} с: {out_root}", flush=True)


def stats(summary: dict) -> dict:
    """Разброс свойств принятых и отброшенных кусков — по нему выбраны диапазоны фильтра."""
    lays = [s for lay, s in summary.items() if not lay.startswith("_") and "skipped" not in s]
    a = [c for s in lays if "A" in s for c in s["A"].get("cookies", [])]
    pb = [c for s in lays if "A" in s for c in s["A"].get("park_blobs", [])]
    b = [x for s in lays if "B" in s for p in s["B"]["poses"].values() for x in p.get("boxes", [])]
    rb = [x for s in lays if "B" in s for p in s["B"]["poses"].values() for x in p.get("rejected", [])]

    def rng(v):
        return [round(float(np.min(v)), 3), round(float(np.median(v)), 3), round(float(np.max(v)), 3)] if v else None

    def col(v):
        return {"L": rng([x["lab"][0] for x in v]), "a": rng([x["lab"][1] for x in v]),
                "b": rng([x["lab"][2] for x in v])}
    return {"A_cookies_min_med_max": {"n": len(a), "area": rng([c["area"] for c in a]),
                                      "long": rng([c["long"] for c in a]), "short": rng([c["short"] for c in a]),
                                      "solidity": rng([c["solidity"] for c in a]), **col(a),
                                      "vis_park0": rng([c["vis"].get(0, 0) for c in a])},
            "A_park_blobs_not_cookie_color": {"n": sum(1 for x in pb if not x["cookie_color"]),
                                              **col([x for x in pb if not x["cookie_color"]])},
            "B_boxes_min_med_max": {"n": len(b), "area": rng([x["area"] for x in b]),
                                    "solidity": rng([x["solidity"] for x in b]), **col(b)},
            "B_rejected": {"n": len(rb), "why": {w: sum(w in x["why"] for x in rb) for w in WHY_EN}}}


def print_table(summary: dict, ks: list):
    print("\n(? — кадр под сомнением: отброшен крупный кусок, похожий на печенье, или рамка рыхлая)")
    print("раскладка кам  печ | " + " ".join(f"{k:>3}" for k in ks) + " | флаги")
    for lay, s in summary.items():
        if lay.startswith("_") or "skipped" in s:
            continue
        for cam, r in s.items():
            n = [str(r["poses"].get(k, {}).get("n", "-")) + ("?" if r["poses"].get(k, {}).get("doubtful") else "")
                 for k in ks]
            print(f"{lay:>9} {cam:>3} {str(r.get('n_cookies', '')):>4} | " + " ".join(f"{str(v):>3}" for v in n)
                  + f" | {len(r['flags'])}")
            for fl in r["flags"]:
                print("            ·", fl)


if __name__ == "__main__":
    main()
