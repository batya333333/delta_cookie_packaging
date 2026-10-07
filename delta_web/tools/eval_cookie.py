"""
Проверка детектора печенья на датасете из ds_build.py: полнота при IoU 0.5, точность,
ошибка центра (px кадра датасета; окно --roi не масштабируется — это px камеры),
ложные срабатывания на пустой крышке (кадры-негативы из manifest.json) и AP50.

  python3 tools/eval_cookie.py runs/cookie_top/weights/best.pt --old     # новая против прежней
  python3 tools/eval_cookie.py runs/x/weights/best.pt --split val --conf 0.4
  python3 tools/eval_cookie.py --old --data datasets/cookie_hand/data.yaml

Негативы по умолчанию лежат в train — их ложные срабатывания для обученной на них модели
оптимистичны (в отчёте помечено, в каком разделе они были).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "backend" / "computer_vision" / "models" / "medium" / "best.pt"
DATA = ROOT / "datasets" / "cookie_top" / "data.yaml"
IOU = 0.5


def read_yaml(p: Path) -> dict:
    """data.yaml из ds_build.py — простые «ключ: значение», без библиотеки."""
    out = {}
    for s in p.read_text(encoding="utf-8").splitlines():
        if ":" in s and not s.startswith((" ", "#")):
            k, v = s.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def gt_boxes(lbl: Path, w: int, h: int) -> np.ndarray:
    rows = []
    if lbl.exists():
        for s in lbl.read_text(encoding="utf-8").splitlines():
            v = s.split()
            if len(v) == 5:
                cx, cy, bw, bh = (float(t) for t in v[1:])
                rows.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(rows, float).reshape(-1, 4)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU всех пар: a (n,4), b (m,4) → (n,m)."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(pred: np.ndarray, conf: np.ndarray, gt: np.ndarray):
    """Жадно по уверенности: [(уверенность, tp?, ошибка центра|None)], число пропущенных."""
    order = np.argsort(-conf)
    used = np.zeros(len(gt), bool)
    m = iou(pred[order], gt)
    out = []
    for r, i in enumerate(order):
        j = -1
        if len(gt):
            cand = np.where(~used, m[r], -1.0)
            j = int(np.argmax(cand))
            if cand[j] < IOU:
                j = -1
        if j >= 0:
            used[j] = True
            pc = (pred[i, :2] + pred[i, 2:]) / 2; gc = (gt[j, :2] + gt[j, 2:]) / 2
            out.append((float(conf[i]), True, float(np.linalg.norm(pc - gc))))
        else:
            out.append((float(conf[i]), False, None))
    return out, int((~used).sum())


def ap50(scored: list, n_gt: int) -> float:
    """AP при IoU 0.5: площадь под огибающей точность–полнота (как в VOC, все точки)."""
    if not n_gt:
        return float("nan")
    scored = sorted(scored, key=lambda t: -t[0])
    tp = np.cumsum([t[1] for t in scored]); fp = np.cumsum([not t[1] for t in scored])
    rec = tp / n_gt; prec = tp / np.maximum(tp + fp, 1)
    rec = np.concatenate([[0], rec, [1]]); prec = np.concatenate([[1], prec, [0]])
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    k = np.where(rec[1:] != rec[:-1])[0]
    return float(((rec[k + 1] - rec[k]) * prec[k + 1]).sum())


def predict(model, paths: list, args) -> dict:
    """{путь: (xyxy (n,4), conf (n,))} — при уверенности от 0.001 (для AP), отбор по --conf потом."""
    out = {}
    for i in range(0, len(paths), 16):
        for r in model.predict([str(p) for p in paths[i:i + 16]], imgsz=args.imgsz, conf=0.001, iou=0.6,
                               device=args.device, verbose=False, max_det=100):
            b = r.boxes
            out[Path(r.path)] = (b.xyxy.cpu().numpy().reshape(-1, 4), b.conf.cpu().numpy().reshape(-1))
    return out


def evaluate(weights: Path, items: list, empties: list, args) -> dict:
    from ultralytics import YOLO
    model = YOLO(str(weights))
    preds = predict(model, [p for p, _ in items] + empties, args)
    scored, n_gt, miss, errs, per = [], 0, 0, [], {}
    tp_op = fp_op = 0
    for img, gt in items:
        box, conf = preds.get(img, (np.zeros((0, 4)), np.zeros(0)))
        s_all, _ = match(box, conf, gt)
        scored += [(c, t) for c, t, _ in s_all]
        keep = conf >= args.conf
        s_op, fn = match(box[keep], conf[keep], gt)
        tp = sum(t for _, t, _ in s_op); fp = len(s_op) - tp
        tp_op += tp; fp_op += fp; miss += fn; n_gt += len(gt)
        errs += [e for _, t, e in s_op if t]
        lay = img.stem.split("_")[0]
        d = per.setdefault(lay, {"gt": 0, "tp": 0, "fp": 0})
        d["gt"] += len(gt); d["tp"] += tp; d["fp"] += fp
    neg_fp, neg_imgs, neg_max = 0, 0, 0.0
    for img in empties:
        _, conf = preds.get(img, (None, np.zeros(0)))
        k = int((conf >= args.conf).sum())
        neg_fp += k; neg_imgs += int(k > 0)
        neg_max = max(neg_max, float(conf.max()) if len(conf) else 0.0)
    e = np.array(errs) if errs else np.zeros(0)
    return {"weights": str(weights), "images": len(items), "gt": n_gt, "tp": tp_op, "fp": fp_op, "fn": miss,
            "recall@0.5": round(tp_op / n_gt, 4) if n_gt else None,
            "precision": round(tp_op / (tp_op + fp_op), 4) if tp_op + fp_op else None,
            "AP50": round(ap50(scored, n_gt), 4) if n_gt else None,
            "centre_err_px": {"mean": round(float(e.mean()), 2), "median": round(float(np.median(e)), 2),
                              "p90": round(float(np.percentile(e, 90)), 2)} if len(e) else None,
            "empty": {"images": len(empties), "fp": neg_fp, "images_with_fp": neg_imgs,
                      "max_conf": round(neg_max, 3)},
            "per_layout": {k: {**v, "recall": round(v["tp"] / v["gt"], 3) if v["gt"] else None}
                           for k, v in sorted(per.items())}}


def main():
    ap = argparse.ArgumentParser(description="полнота / ложные / ошибка центра детектора печенья")
    ap.add_argument("weights", nargs="*", help="веса .pt (несколько — сравнение)")
    ap.add_argument("--old", action="store_true", help=f"добавить прежнюю модель {OLD.relative_to(ROOT)}")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--split", default="auto", help="test | val | train | auto (test, если есть, иначе val)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None, help="JSON с результатом")
    args = ap.parse_args()
    ws = [Path(w) for w in args.weights] + ([OLD] if args.old else [])
    if not ws:
        raise SystemExit("нужны веса или --old")
    if args.device == "auto":
        try:
            import torch
            args.device = "mps" if torch.backends.mps.is_available() else "cpu"
        except Exception:
            args.device = "cpu"

    data = Path(args.data)
    y = read_yaml(data)
    base = Path(y.get("path", data.parent))
    man_p = base / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {"frames": []}
    neg_paths = {Path(f["image"]).resolve() for f in man["frames"] if f.get("negative") and f.get("image")}
    split = args.split
    if split == "auto":
        split = next((s for s in ("test", "val") if any((base / "images" / s).glob("*.jpg"))), "train")
    img_dir = base / "images" / split
    paths = sorted(img_dir.glob("*.jpg"))
    if not paths:
        raise SystemExit(f"нет кадров в {img_dir}")
    import cv2
    items = []
    for p in paths:
        if p.resolve() in neg_paths:
            continue
        h, w = cv2.imread(str(p)).shape[:2]
        items.append((p, gt_boxes(base / "labels" / split / (p.stem + ".txt"), w, h)))
    empties = sorted(neg_paths)
    neg_split = man.get("neg_split")
    print(f"данные: {base}  раздел {split}: кадров с раскладками {len(items)}, рамок {sum(len(g) for _, g in items)}")
    print(f"пустая крышка: {len(empties)} кадров (лежат в {neg_split or '?'})"
          + ("  — ВНИМАНИЕ: модель на них училась, ложные оптимистичны" if neg_split == "train" else ""))
    if split == "train":
        print("ВНИМАНИЕ: оценка на train — цифры ничего не говорят о новых раскладках")
    res = []
    for w in ws:
        r = evaluate(w, items, empties, args)
        res.append(r)
    print(f"\nуверенность >= {args.conf}, IoU >= {IOU}")
    print(f"{'веса':48} {'полнота':>8} {'точн.':>6} {'AP50':>6} {'центр px (сред/мед/p90)':>24} {'ложн. пустая':>13}")
    for r in res:
        c = r["centre_err_px"]
        cs = f"{c['mean']:.1f}/{c['median']:.1f}/{c['p90']:.1f}" if c else "—"
        name = r["weights"] if len(r["weights"]) <= 48 else "…" + r["weights"][-47:]
        print(f"{name:48} {str(r['recall@0.5']):>8} {str(r['precision']):>6} {str(r['AP50']):>6} {cs:>24} "
              f"{r['empty']['fp']:>4} в {r['empty']['images_with_fp']}/{r['empty']['images']}")
        for lay, v in r["per_layout"].items():
            print(f"    {lay}: найдено {v['tp']}/{v['gt']}  ложных {v['fp']}")
    if args.out:
        Path(args.out).write_text(json.dumps({"split": split, "conf": args.conf, "results": res},
                                             ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n{args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
