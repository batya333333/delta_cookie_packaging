"""
Дообучение детектора печенья (YOLOv8s, один класс) на датасете из ds_build.py.

Старт — models/medium/best.pt (прежний детектор). Результат — runs/<name>/weights/best.pt;
в пульт его ставят вручную (скрипт ничего не копирует):
    mkdir -p backend/computer_vision/models/cookie_top
    cp runs/<name>/weights/best.pt backend/computer_vision/models/cookie_top/best.pt

  python3 tools/train_cookie.py                                  # datasets/cookie_top, 100 эпох
  python3 tools/train_cookie.py --epochs 1 --batch 4 --name smoke # проверка, что всё запускается
  python3 tools/train_cookie.py --data datasets/cookie_hand/data.yaml --name cookie_hand
"""
import argparse, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "backend" / "computer_vision" / "models" / "medium" / "best.pt"
DATA = ROOT / "datasets" / "cookie_top" / "data.yaml"
PROJECT = ROOT / "runs"

# аугментация: камера смотрит сверху — печенье лежит как угодно, отражения и повороты честные;
# яркость/насыщенность — Brio сам подстраивает экспозицию, свет в комнате меняется
AUG = dict(flipud=0.5, fliplr=0.5, degrees=15.0, mosaic=1.0, scale=0.4, hsv_s=0.5, hsv_v=0.4)


def pick_device(want: str) -> str:
    if want != "auto":
        return want
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "0"
    except Exception:
        pass
    return "cpu"


def main():
    ap = argparse.ArgumentParser(description="дообучение YOLO на печенье")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto", help="auto | mps | cpu | 0 …  (auto: mps, при сбое — cpu)")
    ap.add_argument("--name", default="cookie_top")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--cache", default="ram", help="ram | disk | none")
    args = ap.parse_args()

    from ultralytics import YOLO
    data = Path(args.data).resolve()
    if not data.exists():
        raise SystemExit(f"нет {data} — сначала tools/ds_build.py")
    dev = pick_device(args.device)
    kw = dict(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
              project=str(PROJECT), name=args.name, exist_ok=False, single_cls=True, patience=args.patience,
              cache=(False if args.cache == "none" else args.cache), plots=True, **AUG)
    print(f"старт: {args.weights}\nданные: {data}\nустройство: {dev}  эпох {args.epochs}  imgsz {args.imgsz}",
          flush=True)
    t0 = time.time()
    try:
        res = YOLO(args.weights).train(device=dev, **kw)
    except Exception as e:                                  # mps бывает неполным — повтор на процессоре
        if args.device != "auto" or dev == "cpu":
            raise
        print(f"\n{dev} не справился ({type(e).__name__}: {str(e)[:200]}) — повтор на cpu\n", flush=True)
        dev = "cpu"
        res = YOLO(args.weights).train(device=dev, **kw)
    save_dir = Path(getattr(res, "save_dir", "") or "")
    if not save_dir.name:                                   # train() вернул None — берём последний запуск
        runs = sorted(PROJECT.glob(args.name + "*"), key=lambda p: p.stat().st_mtime)
        save_dir = runs[-1] if runs else PROJECT / args.name
    best = save_dir / "weights" / "best.pt"
    print(f"\nготово за {time.time() - t0:.0f} с на {dev}")
    print(f"лучшие веса: {best}" + ("" if best.exists() else "  (НЕ найдены)"))
    print("поставить в пульт (вручную, после проверки tools/eval_cookie.py):")
    print(f"  mkdir -p {ROOT / 'backend/computer_vision/models/cookie_top'}")
    print(f"  cp {best} {ROOT / 'backend/computer_vision/models/cookie_top/best.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
