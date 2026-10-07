"""
Сборка датасета Ultralytics из авторазметки ds_prelabel.py.

  камера A → datasets/cookie_top/     (верхний вид; --roi — вырезать крышку по меткам 1–4 + поле)
  камера B → datasets/cookie_hand/    (вид с платформы, кадр целиком)

Деление строго по раскладкам (печенье внутри раскладки одно и то же — кадры одной раскладки
в train и val дали бы подсказку). По умолчанию при >= 5 раскладках последняя — test,
предпоследняя — val; иначе всё в train и val = train (только для проверки, что учится).
Пустая крышка L99 идёт негативами (пустые файлы разметки) в --neg-split (train).
Кадр без файла разметки (поза не совместилась) не берётся: пустой файл значил бы «печенья нет».

  python3 tools/ds_build.py --roi
  python3 tools/ds_build.py --roi --val L04 --test L05
  python3 tools/ds_build.py --cam B
"""
import argparse, json, shutil, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_prelabel as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dataset" / "top_20261006"
OUT = {"A": ROOT / "datasets" / "cookie_top", "B": ROOT / "datasets" / "cookie_hand"}
MARGIN = 40             # px вокруг меток 1–4 при --roi
MIN_KEEP = 0.5          # рамка, обрезанная окном больше чем наполовину, — не размечается


def read_yolo(p: Path) -> list:
    out = []
    for s in p.read_text(encoding="utf-8").splitlines():
        v = s.split()
        if len(v) == 5:
            out.append([float(t) for t in v[1:]])
    return out


def ref_window() -> tuple:
    """Окно крышки по пустой крышке (парковка 8: там видны все метки 1–4 и на своих местах): углы ± MARGIN."""
    best = None
    for k in reversed(P.PARK):
        mk = P.lid_marks(P.imread(SRC / P.EMPTY / f"A_{k:03d}.jpg"))
        if best is None or len(mk) > len(best):
            best = mk
    if len(best) < 4:
        print(f"ВНИМАНИЕ: на парковке {P.EMPTY} видно меток 1–4 только {sorted(best)} — окно может быть мало")
    pts = np.vstack([q for _, q in best.values()])
    x0, y0 = pts.min(0) - MARGIN
    x1, y1 = pts.max(0) + MARGIN
    return best, (float(x0), float(y0), float(x1), float(y1))


def lid_crops(lay: str, ks: list, ref) -> dict:
    """
    Окно крышки в каждом кадре A раскладки — одного размера для всех раскладок (по пустой крышке):
    на парковке сдвинуто на медианный сдвиг меток 1–4 против пустой, в позе k — ещё на сдвиг
    рисунка крышки от парковки (рама качается, метки бывают закрыты штангами).
    {k: (x0, y0, x1, y1)} или {k: None}, если поза не совместилась.
    """
    ref_mk, (x0, y0, x1, y1) = ref
    img0 = P.imread(SRC / lay / "A_000.jpg")
    H, W = img0.shape[:2]
    mk = {}
    for k in P.PARK:                                   # метки, закрытые на одной парковке, видны на другой
        for i, v in P.lid_marks(P.imread(SRC / lay / f"A_{k:03d}.jpg")).items():
            mk.setdefault(i, v)
    common = [i for i in mk if i in ref_mk]
    if not common:
        raise SystemExit(f"{lay}: на парковке не видно ни одной метки 1–4")
    sx, sy = np.median([mk[i][0] - ref_mk[i][0] for i in common], axis=0)
    x0, y0, x1, y1 = x0 + sx, y0 + sy, x1 + sx, y1 + sy
    roi_feat = cv2.dilate(P.lid_roi([mk], img0.shape), P.ell(121)) * 255
    f0 = P.feats(img0, roi_feat)
    c0 = np.float32([[[(x0 + x1) / 2, (y0 + y1) / 2]]])
    w, h = int(round(x1 - x0)), int(round(y1 - y0))
    out = {}
    for k in ks:
        if k == 0:
            dx = dy = 0.0
        else:
            Hk, _, _ = P.match_h(f0, P.feats(P.imread(SRC / lay / f"A_{k:03d}.jpg"), roi_feat))
            if Hk is None:
                out[k] = None
                continue
            dx, dy = (cv2.perspectiveTransform(c0, Hk)[0, 0] - c0[0, 0])
        ax = int(round(min(max(x0 + dx, 0), W - w))); ay = int(round(min(max(y0 + dy, 0), H - h)))
        out[k] = (ax, ay, ax + w, ay + h)
    return out


def doubtful(lay: str, cam: str) -> set:
    """Позы, которые ds_prelabel пометил «под сомнением» (отброшен крупный кусок, похожий на печенье)."""
    p = SRC / "labels_auto" / lay / "boxes.json"
    if not p.exists():
        return set()
    poses = json.loads(p.read_text(encoding="utf-8")).get(cam, {}).get("poses", {})
    return {int(k) for k, v in poses.items() if v.get("doubtful")}


def crop_labels(rows: list, crop, W: int, H: int) -> list:
    """YOLO целого кадра → YOLO окна; рамки, оставшиеся в окне меньше чем наполовину, — вон."""
    x0, y0, x1, y1 = crop
    cw, ch = x1 - x0, y1 - y0
    out = []
    for cx, cy, w, h in rows:
        bx0, by0, bx1, by1 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
        ix0, iy0, ix1, iy1 = max(bx0, x0), max(by0, y0), min(bx1, x1), min(by1, y1)
        if ix1 <= ix0 or iy1 <= iy0 or (ix1 - ix0) * (iy1 - iy0) < MIN_KEEP * (bx1 - bx0) * (by1 - by0):
            continue
        out.append([((ix0 + ix1) / 2 - x0) / cw, ((iy0 + iy1) / 2 - y0) / ch, (ix1 - ix0) / cw, (iy1 - iy0) / ch])
    return out


def main():
    global SRC
    ap = argparse.ArgumentParser(description="датасет Ultralytics из авторазметки (деление по раскладкам)")
    ap.add_argument("--cam", default="A", choices=["A", "B"])
    ap.add_argument("--roi", action="store_true", help="A: вырезать крышку по меткам 1–4 + поле")
    ap.add_argument("--val", nargs="*", default=None, help="раскладки в val (по умолчанию — см. описание)")
    ap.add_argument("--test", nargs="*", default=None, help="раскладки в test")
    ap.add_argument("--layouts", nargs="*", default=None, help="какие раскладки брать (по умолчанию все размеченные)")
    ap.add_argument("--neg", default=P.EMPTY, help="пустая крышка — негативы ('' — без них)")
    ap.add_argument("--neg-split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--keep-doubtful", action="store_true",
                    help="брать и кадры «под сомнением» (по умолчанию нет: там может быть печенье без рамки)")
    ap.add_argument("--labels", default="labels_auto", help="папка разметки внутри --src (labels_final — после судьи)")
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    SRC = Path(args.src); P.DATASET = SRC
    cam = args.cam
    out = Path(args.out) if args.out else OUT[cam]
    if args.roi and cam == "B":
        print("--roi только для камеры A — B берётся целым кадром")
        args.roi = False
    lab_root = SRC / args.labels
    lays = args.layouts or sorted(p.name for p in lab_root.glob("L[0-9][0-9]") if p.is_dir()
                                  and any(p.glob(f"{cam}_*.txt")))
    lays = [L for L in lays if L != args.neg]
    if not lays:
        raise SystemExit(f"нет разметки {cam} в {lab_root} — сначала tools/ds_prelabel.py")

    # деление по раскладкам
    val, test = args.val, args.test
    if val is None and test is None:
        if len(lays) >= 5:
            test, val = [lays[-1]], [lays[-2]]
        else:
            val, test = [], []
            print(f"ВНИМАНИЕ: раскладок {len(lays)} (< 5) — всё в train, val = train: метрики ничего не скажут "
                  f"о новых раскладках. Наберите ещё или задайте --val/--test.")
    val, test = val or [], test or []
    split = {L: ("test" if L in test else "val" if L in val else "train") for L in lays}
    for L in val + test:
        if L not in lays:
            raise SystemExit(f"{L} нет среди размеченных: {lays}")

    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
    for s in ("train", "val", "test"):
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)

    ks = [m["i"] for m in P.meta(SRC / P.EMPTY)] or list(range(9))
    manifest, counts = [], {}
    sources = [(L, split[L], False) for L in lays]
    if args.neg and (SRC / args.neg).exists():
        sources.append((args.neg, args.neg_split, True))
    ref = ref_window() if (args.roi and cam == "A") else None
    for L, sp, neg in sources:
        crops = lid_crops(L, ks, ref) if ref else None
        doubt = set() if (neg or args.keep_doubtful) else doubtful(L, cam)
        for k in ks:
            src = SRC / L / f"{cam}_{k:03d}.jpg"
            lab = lab_root / L / f"{cam}_{k}.txt"
            if not src.exists():
                continue
            if not neg and not lab.exists():                      # поза не совместилась — кадр не берём
                manifest.append({"layout": L, "pose": k, "split": None, "skip": "нет разметки"})
                continue
            if k in doubt:
                manifest.append({"layout": L, "pose": k, "split": None, "skip": "под сомнением"})
                continue
            rows = [] if neg else read_yolo(lab)
            stem = f"{L}_{cam}_{k}"
            dst = out / "images" / sp / f"{stem}.jpg"
            crop = None
            if crops is not None:
                crop = crops.get(k)
                if crop is None:
                    manifest.append({"layout": L, "pose": k, "split": None, "skip": "окно крышки не найдено"})
                    continue
                img = P.imread(src)
                Hh, Ww = img.shape[:2]
                rows = crop_labels(rows, crop, Ww, Hh)
                x0, y0, x1, y1 = crop
                cv2.imwrite(str(dst), img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                shutil.copy2(src, dst)
            (out / "labels" / sp / f"{stem}.txt").write_text(
                "".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for cx, cy, w, h in rows), encoding="utf-8")
            manifest.append({"layout": L, "pose": k, "split": sp, "image": str(dst), "boxes": len(rows),
                             "negative": neg, "crop": crop})
            c = counts.setdefault(sp, {"images": 0, "boxes": 0, "negatives": 0})
            c["images"] += 1; c["boxes"] += len(rows); c["negatives"] += int(neg)

    val_dir = "images/val" if counts.get("val", {}).get("images") else "images/train"
    yaml = (f"# собрано tools/ds_build.py (камера {cam}{', окно крышки' if args.roi else ''})\n"
            f"path: {out.resolve()}\ntrain: images/train\nval: {val_dir}\n"
            + ("test: images/test\n" if counts.get("test", {}).get("images") else "")
            + "names:\n  0: cookie\n")
    (out / "data.yaml").write_text(yaml, encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"cam": cam, "roi": args.roi, "margin": MARGIN if args.roi else None,
                                                   "window": ref and [round(v, 1) for v in ref[1]],
                                                   "split": split, "negatives": args.neg, "neg_split": args.neg_split,
                                                   "counts": counts, "frames": manifest},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    for p in out.rglob("*.cache"):
        p.unlink()
    print(f"датасет: {out}")
    for L in lays:
        print(f"  {L} → {split[L]}")
    if args.neg:
        print(f"  {args.neg} (пустая) → {args.neg_split}")
    for sp, c in counts.items():
        print(f"  {sp:5}: кадров {c['images']:3}  рамок {c['boxes']:4}  пустых {c['negatives']}")
    skipped = [m for m in manifest if m.get("skip")]
    for m in skipped:
        print(f"  пропущен {m['layout']}/{cam}_{m['pose']}: {m['skip']}")
    if val_dir == "images/train":
        print("  val = train (нет раскладок для val)")
    print(f"  {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
