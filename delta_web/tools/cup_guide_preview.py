"""
Проверка «куда попадёт присоска» без робота: рисует ту же разметку, что пульт на камере B
(computer_vision/cup_guide.draw_cup_guide), на кадрах съёмки tools/cup_guide_capture.py.

Дальномер — из meta.json съёмки. Кадр уменьшается до ширины превью пульта (960), как в пульте;
--full — в полном размере. Заодно самопроверка масштаба: разметка на кадре 1920 и 960
должна совпасть с точностью до пары пикселей.

  python3 tools/cup_guide_preview.py                       # все кадры B, лист-сводка
  python3 tools/cup_guide_preview.py --frames 0 5 12 --guide /tmp/cup_guide.json
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from computer_vision.cup_guide import COLOR, CupGuideFile, draw_cup_guide  # noqa: E402

PREVIEW_W = 960                     # как PREVIEW_W в app.py


def guide_mask(img):
    """Голубое на чёрном пустом кадре (тень разметки — чёрная, сливается с фоном)."""
    return np.abs(img.astype(int) - COLOR).max(axis=2) < 140


def scale_check(g, tof):
    """
    Разметка на пустом кадре g.w и на вдвое меньшем: уменьшенная большая должна лечь на малую.
    Возвращает 95-й перцентиль расстояния (px малого кадра) от голубого одной к голубому другой.
    """
    big = np.zeros((g.h, g.w, 3), np.uint8)
    small = np.zeros((g.h // 2, g.w // 2, 3), np.uint8)
    draw_cup_guide(big, g, tof)
    draw_cup_guide(small, g, tof)
    mb = cv2.resize(guide_mask(big).astype(np.float32), small.shape[1::-1], interpolation=cv2.INTER_AREA) > 0.2
    ms = guide_mask(small)
    if not mb.any() or not ms.any():
        return None
    d = []
    for a, b in ((ms, mb), (mb, ms)):
        dt = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 3)
        d.append(float(np.percentile(dt[a], 95)))
    return max(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guide", default=str(ROOT / "cup_guide.json"))
    ap.add_argument("--dataset", default=str(ROOT / "dataset" / "cupcal_20261007_0956"))
    ap.add_argument("--frames", type=int, nargs="*", help="номера кадров B (по умолчанию все)")
    ap.add_argument("--tof", type=float, help="подменить дальномер, мм")
    ap.add_argument("--full", action="store_true", help="рисовать на полном кадре, а не на превью")
    ap.add_argument("--out", help="папка для картинок (по умолчанию <съёмка>/guide_preview)")
    a = ap.parse_args()

    g = CupGuideFile(a.guide).get()
    if g is None:
        raise SystemExit(f"нет модели: {a.guide}")
    ds = Path(a.dataset)
    out = Path(a.out) if a.out else ds / "guide_preview"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    frames = {f["i"]: f for f in meta["frames"] if "i" in f}
    ids = a.frames if a.frames else sorted(frames)
    print(f"модель {a.guide}: роль {g.role}, {g.w}×{g.h}, присоска dx {g.dx:+.1f} dy {g.dy:+.1f} "
          f"кончик {g.tip:.0f} r {g.r:.0f}, rms {g.rms}", flush=True)

    d = scale_check(g, 200.0)
    print(f"масштаб 1920↔960: расхождение разметки {d:.2f} px" if d is not None
          else "масштаб: разметка в пустой кадр не попала (мишень и ось за кадром?)", flush=True)

    thumbs = []
    for i in ids:
        f, p = frames.get(i), ds / f"B_{i:03d}.jpg"
        if f is None or not p.exists():
            print(f"#{i}: нет кадра", flush=True)
            continue
        img = cv2.imread(str(p))
        if not a.full and img.shape[1] > PREVIEW_W:
            s = PREVIEW_W / img.shape[1]
            img = cv2.resize(img, (PREVIEW_W, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
        tof = a.tof if a.tof is not None else f.get("tof_mm")
        info = draw_cup_guide(img, g, float(tof) if tof else None)
        cv2.putText(img, f"#{i} ({f['x']:+.0f},{f['y']:+.0f},{f['z']:.0f}) tof {tof}", (8, img.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"B_{i:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"#{i}: поза ({f['x']:+.0f}, {f['y']:+.0f}, {f['z']:.0f}), дальномер {tof} → {info}", flush=True)
        thumbs.append(cv2.resize(img, (480, int(480 * img.shape[0] / img.shape[1]))))
    if thumbs:
        cols = 4
        th, tw = thumbs[0].shape[:2]
        sheet = np.zeros((th * ((len(thumbs) + cols - 1) // cols), tw * cols, 3), np.uint8)
        for k, t in enumerate(thumbs):
            r, c = divmod(k, cols)
            sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = t
        cv2.imwrite(str(out / "sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("готово:", out, flush=True)


if __name__ == "__main__":
    main()
