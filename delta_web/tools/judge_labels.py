"""
Судья авторазметки печенья: сравнивает подходы (auto = ds_prelabel.py → labels_auto,
sub / color / shape → alt_<X>/labels) с визуальной разметкой парковок и собирает labels_final.

Эталон (GT) — центры печенья на парковке L<nn>/A_000 (±20 px), разметка глазами; рамки — где известны
(рамки L01–L04 в эталоне сняты с вывода auto → в IoU/размере не участвуют, иначе судья подыгрывает auto).
Поза k в A сдвинута относительно позы 0 (рама качается, крышка «плывёт» до ~30 px):
сдвиг берётся из labels_auto/summary.json (lid_shift_vs_park_px), иначе — медиана смещений рамок.

Парковки (A_0, A_8): рамка «попала» в печенье, если содержит его центр или её центр ближе 40 px;
сопоставление один-к-одному (венгерский алгоритм по расстоянию центров). Считаются:
  found / missed — найдено / пропущено печений;
  extra  — рамки без печенья;
  double — вторая (третья…) рамка на одном печенье (в т.ч. разрез одного печенья на два);
  merged — рамка накрыла центры двух печений, одно из которых при этом пропущено.
Дополнительно: IoU с рамкой эталона, ошибка размеров (где есть W×H), ошибка центра.

Позы 1..7 (эталона нет): то же сопоставление со сдвинутыми центрами (extra/double) + голосование:
для каждого печенья в позе — сколько подходов поставили рамку (>= 3 из 4 — есть, <= 1 — нет, 2 — спор).
Случаи, где подходы не согласны, проверены глазами:
  --audit          кропы спорных случаев → labels_final/audit/<Lnn>_*.jpg (слева парковка, справа поза k)
  --audit-agree0   кропы случаев «все подходы сняли рамку» → audit/z_<Lnn>_*.jpg
  vis_audit.json   вердикты {"Lnn/k/i": 1|0|null} (1 — видно >= 50 %, 0 — меньше, null — пограничный);
                   есть файл — ошибки поз 1..7 считаются по нему, нет — против большинства.

Выбор. Ключ подхода (по раскладке и в сумме): (ошибки парковок, ошибки поз 1..7, extra+double поз 1..7,
ошибка размера). Лучший в сумме берётся для всех раскладок; другой подход — только там, где он строго
лучше по парковкам (эталону). Так рамки одного стиля во всём наборе.
Сборка (--write): A_0..A_8 копируются из выбранного подхода, затем в позах 1..7 применяются вердикты
(--no-apply-audit выключает): 0 — рамка снимается, 1 — недостающая рамка берётся у подхода из ADD_PREF.
B_k: --b-from sub (по умолчанию) берёт рамки sub из alt_sub/boxes.json с видимостью >= --b-vis (0.10)
и не меньше B_MIN_WH — так в B остаются печенья, обрезанные краем кадра (в alt_sub/labels порог 0.5);
плюс обрезанные краем кадра куски, которых у sub нет совсем: рамка color, подтверждённая auto, или color
одна, если кусок не меньше B_EDGE_SOLO px (--no-b-edge выключает);
--b-from same — B из выбранного для A подхода (при отсутствии файла — следующий по рангу).

  python3 tools/judge_labels.py                     # таблица + выбор, без записи
  python3 tools/judge_labels.py --audit --audit-agree0
  python3 tools/judge_labels.py --write --preview L04 L09 L12
"""
import argparse, json, shutil
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "dataset" / "top_20261006"
OUT = DS / "labels_final"
W, H = 1920, 1080
LAYOUTS = [f"L{i:02d}" for i in range(1, 13)]
POSES = range(9)
PARK = (0, 8)
TOL = 40.0                     # центр рамки ближе TOL px к центру эталона — попадание
APPROACHES = {                 # имя -> папка с <Lnn>/{A,B}_k.txt
    "auto": DS / "labels_auto",
    "sub": DS / "alt_sub" / "labels",
    "color": DS / "alt_color" / "labels",
    "shape": DS / "alt_shape" / "labels",
}
BOXES_JSON = {"sub": DS / "alt_sub" / "boxes.json", "color": DS / "alt_color" / "boxes.json",
              "shape": DS / "alt_shape" / "boxes.json"}
ADD_PREF = ["color", "sub", "shape", "auto"]   # откуда брать рамку, которую вердикт велит добавить (по плотности)
B_MIN_WH = (40, 20)            # B: рамка уже/ниже — не ставим (щепка у края кадра)
B_EDGE_SOLO = 60               # B: обрезанный краем кусок только у color — берём, если он не меньше по обеим сторонам
GT_BOX_FROM_AUTO = {"L01", "L02", "L03", "L04"}

# Эталон глазами по L<nn>/A_000: (cx, cy, вид, рамка [x1,y1,x2,y2] | размер (w,h) | None).
# вид: w — целое лицом вверх, u — целое перевёрнутое, f — обломок.
GT = {
    "L01": [(958, 398, "w", [878, 314, 1038, 482]), (711, 482, "w", [628, 395, 792, 568]),
            (941, 614, "w", [855, 528, 1027, 697]), (1194, 644, "w", [1107, 562, 1281, 727])],
    "L02": [(871, 347, "w", [792, 264, 951, 430]), (1104, 404, "w", [1032, 323, 1177, 486]),
            (829, 611, "w", [743, 533, 916, 689]), (861, 722, "w", [784, 662, 938, 781])],
    "L03": [(768, 462, "w", [691, 402, 845, 523]), (788, 556, "w", [710, 494, 866, 618]),
            (936, 414, "w", [853, 332, 1020, 495]), (1104, 404, "w", [1031, 323, 1177, 486]),
            (1055, 576, "w", [976, 499, 1134, 653]), (1226, 595, "w", [1139, 518, 1312, 672]),
            (1014, 760, "w", [925, 678, 1102, 841])],
    "L04": [(907, 386, "w", [840, 308, 974, 465]), (797, 481, "w", [725, 400, 864, 560]),
            (1193, 457, "w", [1126, 379, 1260, 535]), (964, 569, "w", [882, 483, 1044, 654]),
            (1180, 637, "w", [1100, 549, 1260, 724]), (786, 708, "w", [703, 619, 869, 798]),
            (1014, 760, "w", [926, 679, 1102, 840])],
    "L05": [(1193, 456, "w", [1133, 380, 1255, 531]), (833, 630, "w", [769, 565, 900, 700])],
    "L06": [(897, 597, "w", [842, 522, 960, 672]), (996, 632, "w", [932, 558, 1062, 708])],
    "L07": [(677, 497, "w", [597, 430, 759, 565]), (903, 443, "f", [840, 389, 966, 498]),
            (1285, 650, "w", [1217, 572, 1350, 728])],
    "L08": [(830, 461, "w", [750, 394, 908, 528]), (1027, 416, "f", [975, 358, 1080, 472]),
            (1023, 658, "u", [950, 575, 1097, 742])],
    "L09": [(986, 363, "f", (96, 96)), (1176, 379, "u", [1124, 305, 1228, 452]),
            (668, 464, "u", [590, 404, 746, 525]), (829, 507, "f", (78, 97)),
            (807, 694, "u", [730, 610, 887, 780]), (1020, 658, "u", (102, 126)),
            (1146, 660, "f", None)],
    "L10": [(911, 360, "u", None), (989, 472, "f", (82, 97)), (823, 494, "f", (72, 96)),
            (852, 623, "w", None), (1022, 656, "u", (102, 126)), (1146, 660, "f", None),
            (1217, 588, "w", [1145, 510, 1290, 665])],
    "L11": [(850, 425, "u", [775, 357, 935, 495]), (752, 503, "f", (72, 96)),
            (1117, 380, "w", [1040, 315, 1195, 445]), (1025, 591, "f", (100, 100)),
            (798, 688, "w", [718, 615, 875, 775]), (1031, 752, "f", (83, 97))],
    "L12": [(1035, 407, "u", (101, 137)), (721, 510, "f", (71, 101)),
            (978, 555, "u", [903, 503, 1050, 609]), (1008, 719, "u", (146, 104)),
            (1206, 666, "f", (103, 91)), (1151, 775, "f", [1094, 720, 1208, 830])],
}


# ---------------------------------------------------------------- загрузка
def load_labels(app, L, cam, k):
    """YOLO → Nx4 xyxy в пикселях; None — файла нет (поза не размечена подходом)."""
    f = APPROACHES[app] / L / f"{cam}_{k}.txt"
    if not f.exists():
        return None
    rows = [r.split() for r in f.read_text().splitlines() if r.strip()]
    b = np.array([[float(v) for v in r[1:5]] for r in rows], float).reshape(-1, 4)
    cx, cy, w, h = b[:, 0] * W, b[:, 1] * H, b[:, 2] * W, b[:, 3] * H
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


def to_yolo(b):
    x1, y1, x2, y2 = np.clip(b[0], 0, W), np.clip(b[1], 0, H), np.clip(b[2], 0, W), np.clip(b[3], 0, H)
    return f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def load_shifts():
    """{L: {k: (dx, dy) | None}} — сдвиг крышки в позе k относительно позы 0 (labels_auto/summary.json)."""
    out = {}
    f = DS / "labels_auto" / "summary.json"
    s = json.loads(f.read_text()) if f.exists() else {}
    for L in LAYOUTS:
        poses = s.get(L, {}).get("A", {}).get("poses", {})
        out[L] = {k: tuple(poses[str(k)]["lid_shift_vs_park_px"]) if poses.get(str(k), {}).get("lid_shift_vs_park_px")
                  else None for k in POSES}
    return out


def box_shift(L, k):
    """Запасной сдвиг: медиана смещения рамок позы k к ближайшей рамке парковки (все подходы)."""
    d = []
    for a in APPROACHES:
        b0, bk = load_labels(a, L, "A", 0), load_labels(a, L, "A", k)
        if b0 is None or bk is None or not len(b0) or not len(bk):
            continue
        c0, ck = ctr(b0), ctr(bk)
        for c in ck:
            j = np.argmin(np.hypot(*(c0 - c).T))
            if np.hypot(*(c0[j] - c)) < 50:
                d.append(c - c0[j])
    return tuple(np.median(d, 0)) if d else (0.0, 0.0)


def ctr(b):
    return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def gt_box(g, sh=(0, 0)):
    """Рамка эталона (x1,y1,x2,y2) со сдвигом; из W×H — вокруг центра; None — неизвестна."""
    cx, cy, _, bb = g
    if bb is None:
        return None
    if len(bb) == 2:
        bb = [cx - bb[0] / 2, cy - bb[1] / 2, cx + bb[0] / 2, cy + bb[1] / 2]
    return [bb[0] + sh[0], bb[1] + sh[1], bb[2] + sh[0], bb[3] + sh[1]]


# ---------------------------------------------------------------- сопоставление
def match(boxes, gts, sh=(0, 0), geom=True):
    """Один-к-одному: рамка ↔ печенье (содержит центр или центр ближе TOL).
    assign[i] = индекс печенья | -1 (extra) | -2-j (дубль на печенье j)."""
    n, m = len(boxes), len(gts)
    g = np.array([[x + sh[0], y + sh[1]] for x, y, *_ in gts], float).reshape(-1, 2)
    ok = np.zeros((n, m), bool)
    dist = np.zeros((n, m))
    if n and m:
        c = ctr(boxes)
        dist = np.hypot(c[:, None, 0] - g[None, :, 0], c[:, None, 1] - g[None, :, 1])
        inside = ((boxes[:, None, 0] <= g[None, :, 0]) & (g[None, :, 0] <= boxes[:, None, 2]) &
                  (boxes[:, None, 1] <= g[None, :, 1]) & (g[None, :, 1] <= boxes[:, None, 3]))
        ok = inside | (dist <= TOL)
    assign = [-1] * n
    if n and m:
        r, c_ = linear_sum_assignment(np.where(ok, dist, 1e6))
        for i, j in zip(r, c_):
            if ok[i, j]:
                assign[i] = int(j)
        for i in range(n):
            if assign[i] == -1 and ok[i].any():
                assign[i] = -2 - int(np.argmin(np.where(ok[i], dist[i], 1e9)))
    found = {a for a in assign if a >= 0}
    res = {"found": len(found), "missed": m - len(found),
           "extra": sum(a == -1 for a in assign), "double": sum(a <= -2 for a in assign),
           "assign": assign, "missed_idx": [j for j in range(m) if j not in found], "merged": 0}
    for i in range(n):
        ins = [j for j in range(m) if boxes[i, 0] <= g[j, 0] <= boxes[i, 2] and boxes[i, 1] <= g[j, 1] <= boxes[i, 3]]
        if len(ins) >= 2 and any(j in res["missed_idx"] for j in ins):
            res["merged"] += 1
    ious, serr, cerr = [], [], []
    for i, j in enumerate(assign):
        if j < 0:
            continue
        cerr.append(float(dist[i, j]))
        gb = gt_box(gts[j], sh) if geom else None
        if gb is None:
            continue
        bw, bh = boxes[i, 2] - boxes[i, 0], boxes[i, 3] - boxes[i, 1]
        gw, gh = gb[2] - gb[0], gb[3] - gb[1]
        serr.append((abs(bw - gw) / gw + abs(bh - gh) / gh) / 2)
        if len(gts[j][3]) == 4:
            ious.append(iou(boxes[i], gb))
    res.update(iou=ious, size_err=serr, ctr_err=cerr)
    return res


def present(mt, m):
    a = {x for x in mt["assign"] if x >= 0}
    return [int(j in a) for j in range(m)]


# ---------------------------------------------------------------- оценка
def evaluate(shifts, audit):
    R = {}
    for L in LAYOUTS:
        gts = GT[L]
        R[L] = {}
        sh = {k: shifts[L][k] if shifts[L][k] is not None else box_shift(L, k) for k in POSES}
        pres = {}
        for a in APPROACHES:
            r = {"park": {}, "pose": {}, "missing_files": []}
            for k in POSES:
                b = load_labels(a, L, "A", k)
                if b is None:
                    r["missing_files"].append(f"A_{k}")
                    b = np.zeros((0, 4))
                mt = match(b, gts, sh[k], geom=L not in GT_BOX_FROM_AUTO)
                (r["park"] if k in PARK else r["pose"])[k] = mt
                pres.setdefault(a, {})[k] = present(mt, len(gts))
            R[L][a] = r
        apps = list(APPROACHES)
        votes, disputed = {}, []
        for k in POSES:
            if k in PARK:
                continue
            for j in range(len(gts)):
                v = sum(pres[a][k][j] for a in apps)
                votes[(k, j)] = v
                if 0 < v < len(apps):
                    disputed.append((k, j, [a for a in apps if pres[a][k][j]]))
        R[L]["_votes"], R[L]["_disputed"], R[L]["_shift"], R[L]["_pres"] = votes, disputed, sh, pres
        for a in apps:
            r = R[L][a]
            wrong_maj = tie = wrong_aud = aud_n = 0
            for (k, j), v in votes.items():
                p = pres[a][k][j]
                if v == 2:
                    tie += 1
                elif (v >= 3) != bool(p):
                    wrong_maj += 1
                verdict = audit.get(f"{L}/{k}/{j}")
                if verdict is not None:
                    aud_n += 1
                    wrong_aud += int(bool(verdict) != bool(p))
            pk, po = r["park"].values(), r["pose"].values()
            s = r["sum"] = {
                "found": sum(m["found"] for m in pk), "missed": sum(m["missed"] for m in pk),
                "extra": sum(m["extra"] for m in pk), "double": sum(m["double"] for m in pk),
                "merged": sum(m["merged"] for m in pk),
                "iou": float(np.mean(sum((m["iou"] for m in pk), []) or [np.nan])),
                "size_err": float(np.mean(sum((m["size_err"] for m in pk), []) or [np.nan])),
                "ctr_err": float(np.mean(sum((m["ctr_err"] for m in pk), []) or [np.nan])),
                "p_boxes": sum(sum(pres[a][k]) for k in POSES if k not in PARK),
                "p_extra": sum(m["extra"] for m in po), "p_double": sum(m["double"] for m in po),
                "p_wrong_major": wrong_maj, "p_ties": tie,
                "p_wrong_audit": wrong_aud if audit else None, "audit_n": aud_n,
            }
            s["park_err"] = s["missed"] + s["extra"] + s["double"] + 10 * len(r["missing_files"])
            s["pose_err"] = s["p_wrong_audit"] if audit else s["p_wrong_major"]
            se = s["size_err"] if s["size_err"] == s["size_err"] else 0.0
            s["key"] = (s["park_err"], s["pose_err"], s["p_extra"] + s["p_double"], round(se, 3))
    return R


def choose(R):
    tot = {a: tuple(np.round(np.sum([R[L][a]["sum"]["key"] for L in LAYOUTS], 0), 3)) for a in APPROACHES}
    best = min(APPROACHES, key=lambda a: tot[a])
    pick, rank = {}, {}
    for L in LAYOUTS:
        order = sorted(APPROACHES, key=lambda a: R[L][a]["sum"]["key"])
        pe = {a: R[L][a]["sum"]["park_err"] for a in APPROACHES}
        pick[L] = best if pe[best] == min(pe.values()) else order[0]
        rank[L] = [pick[L]] + [a for a in order if a != pick[L]]
    return pick, rank, tot, best


def print_table(R, pick, tot, best):
    apps = list(APPROACHES)
    print("Столбцы подхода: [*выбран] парковки A_0+A_8 найдено/всего пропущено лишних двойных(сливаний),"
          " IoU и ошибка размера с рамкой эталона (L05–L12), ошибка центра px |"
          " позы 1..7: рамок, ошибок по вердиктам глазами (a) или против большинства (m), споров 2:2, лишних+двойных")
    hdr = f"{'':4}" + "".join(f" | {a:^39}" for a in apps) + " | выбор"
    print(hdr)
    print("-" * len(hdr))
    for L in LAYOUTS:
        n = len(GT[L])
        line = f"{L:4}"
        for a in apps:
            s = R[L][a]["sum"]
            mark = "*" if pick[L] == a else " "
            pe = f"{s['p_wrong_audit']}a" if s["p_wrong_audit"] is not None else f"{s['p_wrong_major']}m"
            iou_s = f"{s['iou']:.2f} {s['size_err']:.2f}" if s["iou"] == s["iou"] else "  -    - "
            line += (f" |{mark}{s['found']:2}/{2*n:<2} {s['missed']} {s['extra']} {s['double']}({s['merged']})"
                     f" {iou_s} {s['ctr_err']:4.1f} {s['p_boxes']:2} {pe:>3} {s['p_ties']} {s['p_extra'] + s['p_double']}")
            if R[L][a]["missing_files"]:
                line += "!"
        print(line + f" | {pick[L]}")
    print("-" * len(hdr))
    for a in apps:
        S = {k: sum(R[L][a]["sum"][k] for L in LAYOUTS) for k in
             ("found", "missed", "extra", "double", "merged", "p_boxes", "p_extra", "p_double", "p_wrong_major")}
        aud = [R[L][a]["sum"]["p_wrong_audit"] for L in LAYOUTS if R[L][a]["sum"]["p_wrong_audit"] is not None]
        ious = [R[L][a]["sum"]["iou"] for L in LAYOUTS]
        se = [R[L][a]["sum"]["size_err"] for L in LAYOUTS]
        print(f"{a:6} парковки: найдено {S['found']}/{2*sum(len(g) for g in GT.values())}, пропущено {S['missed']},"
              f" лишних {S['extra']}, двойных {S['double']}, сливаний {S['merged']},"
              f" IoU {np.nanmean(ious):.3f}, ошибка размера {np.nanmean(se):.3f} |"
              f" позы 1..7: рамок {S['p_boxes']}, ошибок по вердиктам {sum(aud) if aud else '-'},"
              f" против большинства {S['p_wrong_major']}, лишних {S['p_extra']}, двойных {S['p_double']} | ключ {tot[a]}")
    print(f"Лучший в целом: {best}")


# ---------------------------------------------------------------- кропы
def ref_boxes(L):
    """Амодальная рамка каждого печенья на парковке A_0: медиана сопоставленных рамок всех подходов."""
    gts = GT[L]
    acc = [[] for _ in gts]
    for a in APPROACHES:
        b = load_labels(a, L, "A", 0)
        if b is None:
            continue
        for i, j in enumerate(match(b, gts)["assign"]):
            if j >= 0:
                acc[j].append(b[i])
    return [np.median(x, 0) if x else np.array(gt_box(g) or [g[0] - 70, g[1] - 70, g[0] + 70, g[1] + 70], float)
            for x, g in zip(acc, gts)]


def crop(img, b, m=45, s=260):
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    x1, y1, x2, y2 = max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)
    c = img[y1:y2, x1:x2]
    f = s / max(c.shape[:2])
    return cv2.resize(c, None, fx=f, fy=f), (x1, y1, f)


def draw_ref(c, org, b, col, th=2):
    x0, y0, f = org
    cv2.rectangle(c, (int((b[0] - x0) * f), int((b[1] - y0) * f)), (int((b[2] - x0) * f), int((b[3] - y0) * f)), col, th)


def make_audit(R, agree0=False):
    """Кропы спорных случаев (с agree0 — случаев «все подходы сняли рамку») для проверки глазами."""
    d = OUT / "audit"
    d.mkdir(parents=True, exist_ok=True)
    tmpl, pre = {}, "z_" if agree0 else ""
    for L in LAYOUTS:
        dis = ([(k, j, []) for (k, j), v in sorted(R[L]["_votes"].items()) if v == 0] if agree0
               else R[L]["_disputed"])
        if not dis:
            continue
        refs = ref_boxes(L)
        park = cv2.imread(str(DS / L / "A_000.jpg"))
        tiles = []
        for k, j, yes in dis:
            img = cv2.imread(str(DS / L / f"A_{k:03d}.jpg"))
            sh = R[L]["_shift"][k]
            rb = refs[j]
            rk = rb + np.array([sh[0], sh[1], sh[0], sh[1]])
            c0, o0 = crop(park, rb, s=360)
            ck, ok_ = crop(img, rk, s=360)
            draw_ref(c0, o0, rb, (0, 255, 255), 1)
            draw_ref(ck, ok_, rk, (0, 255, 255), 1)
            t = np.full((400, 740, 3), 30, np.uint8)
            t[:c0.shape[0], :c0.shape[1]] = c0
            t[:ck.shape[0], 370:370 + ck.shape[1]] = ck
            cv2.putText(t, f"{L}/{k}/{j} v{len(yes)}: " + ",".join(yes), (6, 390), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(t)
            tmpl[f"{L}/{k}/{j}"] = None
        cols, nrow = (3, 4) if agree0 else (2, 3)
        rows = [np.hstack(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols])))
                for i in range(0, len(tiles), cols)]
        for p in range(0, len(rows), nrow):
            cv2.imwrite(str(d / f"{pre}{L}_{p // nrow}.jpg"), np.vstack(rows[p:p + nrow]),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
    (d / f"{pre}vis_audit_template.json").write_text(json.dumps(tmpl, indent=1, ensure_ascii=False))
    print(f"{'все без рамки' if agree0 else 'спорных'}: {len(tmpl)}; кропы и шаблон вердиктов в {d}")


# ---------------------------------------------------------------- сборка
def final_A(R, L, k, a, audit, apply_audit):
    """Рамки A позы k из подхода a (+ правки по вердиктам). → [(xyxy, источник)], журнал правок."""
    b = load_labels(a, L, "A", k)
    b = np.zeros((0, 4)) if b is None else b
    if k in PARK or not apply_audit:
        return [(x, a) for x in b], []
    sh, gts = R[L]["_shift"][k], GT[L]
    mt = match(b, gts, sh)
    out, log = [], []
    for i, j in enumerate(mt["assign"]):
        if j >= 0 and audit.get(f"{L}/{k}/{j}") == 0:
            log.append(f"{L}/A_{k} #{j}: снята рамка {a} (вердикт: видно < 50 %)")
            continue
        out.append((b[i], a))
    have = set(x for x in mt["assign"] if x >= 0)
    for j in range(len(gts)):
        if audit.get(f"{L}/{k}/{j}") == 1 and j not in have:
            for src in ADD_PREF:
                if src == a:
                    continue
                bs = load_labels(src, L, "A", k)
                if bs is None:
                    continue
                ms = match(bs, gts, sh)
                hit = [i for i, jj in enumerate(ms["assign"]) if jj == j]
                if hit:
                    out.append((bs[hit[0]], src))
                    log.append(f"{L}/A_{k} #{j}: добавлена рамка из {src} (вердикт: видно >= 50 %)")
                    break
            else:
                log.append(f"{L}/A_{k} #{j}: вердикт «видно», но рамки нет ни у одного подхода")
    return out, log


def overlap_min(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1.0, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def edge_B(L, k, have):
    """Печенье, обрезанное краем кадра B, которого нет в have: рамка color, подтверждённая auto (IoU >= 0.5),
    или color одна, если кусок не щепка (>= B_EDGE_SOLO px по обеим сторонам)."""
    col, aut = load_labels("color", L, "B", k), load_labels("auto", L, "B", k)
    out = []
    for x in ([] if col is None else col):
        if not (x[3] >= H - 3 or x[0] <= 3 or x[2] >= W - 3):
            continue
        if any(overlap_min(x, h) > 0.3 for h in list(have) + out):
            continue
        conf = aut is not None and any(iou(x, y) >= 0.5 for y in aut)
        if conf or min(x[2] - x[0], x[3] - x[1]) >= B_EDGE_SOLO:
            out.append(x)
    return out


def final_B(L, k, src, b_vis, rank, edge=True):
    """Рамки B позы k → (список xyxy, источник). src: подход или 'same' (rank — порядок для same)."""
    order = rank if src == "same" else [src]
    for a in order:
        bj = BOXES_JSON.get(a)
        if src != "same" and b_vis is not None and bj is not None and bj.exists():
            d = json.loads(bj.read_text())
            if f"B_{k}" not in d.get(L, {}):
                continue
            out = []
            for x1, y1, x2, y2, v in d[L][f"B_{k}"]:
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
                if v >= b_vis and x2 - x1 >= B_MIN_WH[0] and y2 - y1 >= B_MIN_WH[1]:
                    out.append(np.array([x1, y1, x2, y2], float))
            ex = edge_B(L, k, out) if edge else []
            return out + ex, f"{a}(vis>={b_vis})" + (f"+edge{len(ex)}" if ex else "")
        b = load_labels(a, L, "B", k)
        if b is not None:
            return list(b), a
    return None, None


def assemble(R, pick, rank, audit, apply_audit, b_from, b_vis, b_edge=True):
    for p in OUT.glob("L*"):
        if p.is_dir():
            shutil.rmtree(p)
    prov, log = {}, []
    for L in LAYOUTS:
        a = pick[L]
        (OUT / L).mkdir(parents=True, exist_ok=True)
        prov[L] = {"A": a, "A_added": {}, "B": {}}
        for k in POSES:
            boxes, lg = final_A(R, L, k, a, audit, apply_audit)
            log += lg
            (OUT / L / f"A_{k}.txt").write_text("".join(to_yolo(x) + "\n" for x, _ in boxes))
            added = [s for _, s in boxes if s != a]
            if added:
                prov[L]["A_added"][str(k)] = added
            bb, src = final_B(L, k, b_from, b_vis, rank[L], b_edge)
            prov[L]["B"][str(k)] = src
            if bb is not None:
                (OUT / L / f"B_{k}.txt").write_text("".join(to_yolo(x) + "\n" for x in bb))
    return prov, log


def preview(L, prov, R, audit):
    d = OUT / "preview" / L
    d.mkdir(parents=True, exist_ok=True)
    refs = ref_boxes(L)
    a = prov[L]["A"]
    for cam in "AB":
        for k in POSES:
            img = cv2.imread(str(DS / L / f"{cam}_{k:03d}.jpg"))
            f = OUT / L / f"{cam}_{k}.txt"
            if img is None:
                continue
            fin = load_final(f)
            if cam == "A":
                sh = R[L]["_shift"][k]
                mt = match(fin, GT[L], sh)
                src = load_labels(a, L, "A", k)
                for j in mt["missed_idx"]:     # печенье есть, рамки нет (закрыто): серым, с вердиктом
                    rb = refs[j] + np.array([sh[0], sh[1], sh[0], sh[1]])
                    v = audit.get(f"{L}/{k}/{j}", "-")
                    cv2.rectangle(img, tuple(int(x) for x in rb[:2]), tuple(int(x) for x in rb[2:]), (170, 170, 170), 1)
                    cv2.putText(img, f"#{j} drop v={v}", (int(rb[0]) + 3, int(rb[3]) - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 1, cv2.LINE_AA)
                for x, jj in zip(fin, mt["assign"]):
                    own = src is not None and len(src) and np.abs(src - x).max(1).min() < 1.5
                    col = (0, 255, 0) if own else (255, 0, 255)   # зелёный — выбранный подход, малиновый — добавлено
                    cv2.rectangle(img, (int(x[0]), int(x[1])), (int(x[2]), int(x[3])), col, 2)
                    if jj >= 0:
                        cv2.putText(img, f"#{jj}", (int(x[0]) + 4, int(x[1]) + 20), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, col, 2, cv2.LINE_AA)
                src_txt = a
            else:
                for x in fin:
                    cv2.rectangle(img, (int(x[0]), int(x[1])), (int(x[2]), int(x[3])), (0, 255, 0), 3)
                src_txt = prov[L]["B"].get(str(k))
            cv2.putText(img, f"{L} {cam}_{k} from {src_txt}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(d / f"{cam}_{k}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def load_final(f):
    if not f.exists():
        return np.zeros((0, 4))
    rows = [list(map(float, r.split()[1:])) for r in f.read_text().splitlines() if r.strip()]
    b = np.array(rows, float).reshape(-1, 4)
    return np.stack([(b[:, 0] - b[:, 2] / 2) * W, (b[:, 1] - b[:, 3] / 2) * H,
                     (b[:, 0] + b[:, 2] / 2) * W, (b[:, 1] + b[:, 3] / 2) * H], 1)


def write_readme(R, pick, rank, tot, best, prov, audit, log, args):
    n1 = sum(v == 1 for v in audit.values())
    n0 = sum(v == 0 for v in audit.values())
    nn = sum(v is None for v in audit.values())
    dis = {f"{L}/{k}/{j}" for L in LAYOUTS for k, j, _ in R[L]["_disputed"]}
    nd = len(dis)

    def dv(x):
        return sum(audit.get(key, "?") == x if x is not None else audit.get(key, "?") is None for key in dis)
    cnt = {L: [len(load_final(OUT / L / f"A_{k}.txt")) for k in POSES] for L in LAYOUTS}
    cntb = {L: [len(load_final(OUT / L / f"B_{k}.txt")) if (OUT / L / f"B_{k}.txt").exists() else "-" for k in POSES]
            for L in LAYOUTS}
    lines = [
        "labels_final — итоговая авторазметка печенья (класс 0, целые и обломки), YOLO xywh, кадр 1920x1080.",
        "Собрано tools/judge_labels.py из четырёх подходов авторазметки:",
        "  auto  — tools/ds_prelabel.py      → labels_auto/",
        "  sub   — tools/prelabel_sub.py     → alt_sub/  (вычитание пустой крышки; порог видимости A 0.40)",
        "  color — tools/prelabel_color.py   → alt_color/ (классификатор цвета + слияние 9 поз)",
        "  shape — tools/prelabel_shape.py   → alt_shape/ (подбор прямоугольников в плоскости крышки)",
        "",
        "Как выбирали",
        "  Парковки A_0/A_8 сопоставлены с центрами печений, размеченными глазами (эталон — в judge_labels.py;",
        "  попадание — рамка содержит центр или центр рамки ближе 40 px). Все четыре подхода нашли 58/58 печений",
        "  на обеих парковках без лишних и двойных рамок. Различие — в позах 1..7 (что считать закрытым) и в",
        "  плотности рамок. Все случаи поз 1..7, где подходы расходятся, проверены глазами по кропам",
        f"  (audit/<Lnn>_*.jpg, {nd} шт.): {dv(1)} — видно >= 50 %, {dv(0)} — меньше, {dv(None)} — пограничные 40–60 %;",
        f"  случаи «все сняли рамку» (audit/z_*.jpg, {n1 + n0 + nn - nd} шт.) тоже просмотрены — явно видимых нет",
        "  (3 пограничных: L10/5/6, L11/5/3, L11/6/3).",
        "  Вердикты: vis_audit.json (ключ Lnn/поза/номер печенья в эталоне).",
        f"  Лучший подход в целом: {best}. Ключ (ошибки парковок, ошибки поз 1..7 по вердиктам, лишние+двойные,",
        "  ошибка размера на L05–L12): " + "; ".join(f"{a} {tot[a]}" for a in APPROACHES),
        "  Он же взят для всех раскладок, где другой подход не лучше по эталону парковок.",
        "",
        "Источник по раскладкам",
    ]
    for L in LAYOUTS:
        add = prov[L]["A_added"]
        add_s = ("; добавлено по вердиктам: " + ", ".join(f"A_{k}←{'+'.join(v)}" for k, v in add.items())) if add else ""
        bs = sorted(set(str(v) for v in prov[L]["B"].values()))
        lines.append(f"  {L}: A ← {pick[L]} (ранг {' > '.join(rank[L])}){add_s}; B ← {', '.join(bs)}")
    lines += [
        "",
        "Правки по вердиктам (позы 1..7):" if log else "Правок по вердиктам нет.",
        *[f"  {x}" for x in log],
        "",
        "Правила",
        "  A: рамка амодальная (всё печенье), ставится, если видно >= 50 % (решение подхода, поправленное",
        "     вердиктами; пограничные 40–60 % оставлены как решил подход). В позе k рамка сдвинута вместе с",
        "     крышкой (рама качается до ~30 px).",
        f"  B: рамки sub (видимая часть: верх и ближний бок), из alt_sub/boxes.json с видимостью >= {args.b_vis}"
        if args.b_from == "sub" and args.b_vis is not None else f"  B: из {args.b_from}.",
        f"     и не меньше {B_MIN_WH[0]}x{B_MIN_WH[1]} px — печенье, обрезанное нижним краем кадра, размечено по видимой",
        "     части (в alt_sub/labels порог 0.5 его выкидывал). Обрезанные краем куски, которых у sub нет",
        f"     вовсе, добраны из color (подтверждены auto или не меньше {B_EDGE_SOLO} px по обеим сторонам) — «+edgeN».",
        "",
        "Рамок A по позам 0..8:",
        *[f"  {L}: {' '.join(str(c) for c in cnt[L])}" for L in LAYOUTS],
        "Рамок B по позам 0..8:",
        *[f"  {L}: {' '.join(str(c) for c in cntb[L])}" for L in LAYOUTS],
        "",
        "Файлы: <Lnn>/A_<k>.txt, B_<k>.txt; judge.json — все метрики и происхождение; vis_audit.json — вердикты;",
        "audit/ — кропы проверки; preview/<Lnn>/ — проверочные кадры (зелёные — рамки выбранного подхода,",
        "малиновые — добавлены по вердикту, серые «drop» — печенье в позе не размечено как закрытое, v — вердикт).",
        "Пересборка: python3 tools/judge_labels.py --write --preview L04 L09 L12",
    ]
    (OUT / "README.txt").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true", help="кропы спорных случаев поз 1..7")
    ap.add_argument("--audit-agree0", action="store_true", help="кропы случаев, где рамку сняли все подходы")
    ap.add_argument("--write", action="store_true", help="собрать labels_final")
    ap.add_argument("--preview", nargs="*", default=None, help="превью итога для раскладок (пусто — все)")
    ap.add_argument("--no-apply-audit", action="store_true", help="не править A по вердиктам")
    ap.add_argument("--b-from", default="sub", choices=["same"] + list(APPROACHES))
    ap.add_argument("--b-vis", type=float, default=0.10, help="порог видимости B из boxes.json (sub/color/shape)")
    ap.add_argument("--no-b-edge", action="store_true", help="не добирать в B печенье у края кадра из color/auto")
    ap.add_argument("--force", default="", help="ручной выбор, напр. L04=sub,L09=shape")
    args = ap.parse_args()

    audit = {}
    for f in (OUT / "vis_audit.json",):
        if f.exists():
            audit.update(json.loads(f.read_text()))
    R = evaluate(load_shifts(), audit)
    pick, rank, tot, best = choose(R)
    for kv in filter(None, args.force.split(",")):
        L, a = kv.split("=")
        pick[L], rank[L] = a, [a] + [x for x in rank[L] if x != a]
    print_table(R, pick, tot, best)
    for L in LAYOUTS:
        if R[L]["_disputed"]:
            print(f"{L} спорные (поза/печенье: за кого → вердикт): " + "; ".join(
                f"{k}/{j}:{','.join(y)}→{audit.get(f'{L}/{k}/{j}', '?')}" for k, j, y in R[L]["_disputed"]))
    if args.audit:
        make_audit(R)
    if args.audit_agree0:
        make_audit(R, agree0=True)
    if not args.write:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    prov, log = assemble(R, pick, rank, audit, not args.no_apply_audit, args.b_from, args.b_vis, not args.no_b_edge)
    write_readme(R, pick, rank, tot, best, prov, audit, log, args)
    dump = {L: {"pick": pick[L], "rank": rank[L], "prov": prov[L],
                "shift": {k: [float(x) for x in v] for k, v in R[L]["_shift"].items()},
                "disputed": [[k, j, y, audit.get(f"{L}/{k}/{j}")] for k, j, y in R[L]["_disputed"]],
                "metrics": {a: {**R[L][a]["sum"], "missing_files": R[L][a]["missing_files"]} for a in APPROACHES}}
            for L in LAYOUTS}
    (OUT / "judge.json").write_text(json.dumps({"best": best, "total_key": {a: list(map(float, t)) for a, t in tot.items()},
                                                "edits": log, "layouts": dump}, indent=1, ensure_ascii=False, default=float))
    print(f"записано в {OUT}; правок по вердиктам: {len(log)}")
    for x in log:
        print("  " + x)
    if args.preview is not None:
        for L in (args.preview or LAYOUTS):
            preview(L, prov, R, audit)
        print("превью:", ", ".join(args.preview or LAYOUTS))


if __name__ == "__main__":
    main()
