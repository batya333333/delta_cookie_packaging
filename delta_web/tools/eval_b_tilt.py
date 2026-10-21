"""
Тест детектора на камере B после наклона: эталон глазами (dataset/gt_b_tilt/gt.json) против модели
при разных imgsz и порогах. Найдено — центр рамки модели внутри эталонной или IoU >= 0.3.

  python3 tools/eval_b_tilt.py [--weights backend/computer_vision/models/cookie_all/best.pt]
"""
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "dataset"


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def match(gt, det):
    """жадно: пары (gt, det) по лучшему IoU / попаданию центра; возвращает (найдено, лишних, пропущенные gt)"""
    used, hit = set(), set()
    pairs = []
    for gi, g in enumerate(gt):
        for di, (d, c) in enumerate(det):
            cx, cy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
            inside = g[0] <= cx <= g[2] and g[1] <= cy <= g[3]
            s = max(iou(g, d), 0.31 if inside else 0.0)
            if s >= 0.3:
                pairs.append((s, gi, di))
    for s, gi, di in sorted(pairs, reverse=True):
        if gi in hit or di in used:
            continue
        hit.add(gi); used.add(di)
    return len(hit), len(det) - len(used), [g for gi, g in enumerate(gt) if gi not in hit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "backend/computer_vision/models/cookie_all/best.pt"))
    ap.add_argument("--sizes", nargs="*", type=int, default=[640, 960, 1280])
    ap.add_argument("--confs", nargs="*", type=float, default=[0.25, 0.4, 0.5])
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    from ultralytics import YOLO
    import cv2
    gt = json.loads((DS / "gt_b_tilt" / "gt.json").read_text(encoding="utf-8"))
    tofs = {}
    for f in gt:
        folder, name = f["frame"].split("/")
        meta = json.loads((DS / folder / "meta.json").read_text(encoding="utf-8"))["frames"]
        i = int(name[2:5])
        m = next((x for x in meta if x.get("i") == i), {})
        tofs[f["frame"]] = m.get("tof_mm")
    model = YOLO(a.weights)
    preds = {}
    for sz in a.sizes:
        for f in gt:
            img = cv2.imread(str(DS / f["frame"]))
            r = model.predict(img, imgsz=sz, conf=min(a.confs), verbose=False, device=a.device)[0]
            preds[(sz, f["frame"])] = [([float(v) for v in b], float(c)) for b, c in
                                       zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
    bands = [("ToF < 140 (низко)", lambda t: t is not None and t < 140), ("140–180", lambda t: t is not None and 140 <= t < 180),
             (">= 180 (переезд)", lambda t: t is not None and t >= 180)]
    n_gt = sum(len(f["cookies"]) for f in gt)
    print(f"кадров {len(gt)}, печений в эталоне {n_gt} (из них обрезаны краем {sum(c['cut'] for f in gt for c in f['cookies'])})")
    print(f"{'imgsz':>5} {'conf':>5} {'найдено':>9} {'полнота':>8} {'лишних':>7}   " + "  ".join(f"{b[0]}" for b in bands) + "   полнота без обрезанных")
    out = {}
    for sz in a.sizes:
        for c in a.confs:
            tot_hit = tot_fp = 0; band = {b[0]: [0, 0] for b in bands}; nc_hit = nc_tot = 0; misses = []
            for f in gt:
                g = [x["box"] for x in f["cookies"]]
                det = [(b, s) for b, s in preds[(sz, f["frame"])] if s >= c]
                h, fp, miss = match(g, det)
                tot_hit += h; tot_fp += fp
                for name, fn in bands:
                    if fn(tofs[f["frame"]]):
                        band[name][0] += h; band[name][1] += len(g)
                g2 = [x["box"] for x in f["cookies"] if not x["cut"]]
                h2, _, _ = match(g2, det)
                nc_hit += h2; nc_tot += len(g2)
                misses += [(f["frame"], m) for m in miss]
            out[f"{sz}/{c}"] = {"recall": tot_hit / max(1, n_gt), "fp": tot_fp, "bands": band, "recall_uncut": nc_hit / max(1, nc_tot),
                                "misses": misses}
            bs = "  ".join(f"{band[b[0]][0]}/{band[b[0]][1]}".rjust(len(b[0])) for b in bands)
            print(f"{sz:>5} {c:>5} {tot_hit:>4}/{n_gt:<4} {tot_hit / max(1, n_gt):>8.1%} {tot_fp:>7}   {bs}   {nc_hit / max(1, nc_tot):.1%}")
    (DS / "gt_b_tilt" / "eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
