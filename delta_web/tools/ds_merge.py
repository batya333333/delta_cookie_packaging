"""
Общий датасет для одной модели на обе камеры: datasets/cookie_top (A) + datasets/cookie_hand (B)
→ datasets/cookie_all. Деление по раскладкам то же, что в исходных (ds_build.py с теми же --val/--test).
Кадры, отмеченные проверкой как плохие, можно исключить: --exclude L03_B_5 L06_B_5 …

  python3 tools/ds_merge.py
  python3 tools/ds_merge.py --exclude-file dataset/top_20261006/qa_B/bad.txt
"""
import argparse, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRCS = [ROOT / "datasets" / "cookie_top", ROOT / "datasets" / "cookie_hand"]
OUT = ROOT / "datasets" / "cookie_all"


def main():
    ap = argparse.ArgumentParser(description="общий датасет A+B")
    ap.add_argument("--exclude", nargs="*", default=[], help="имена кадров без расширения, например L03_B_5")
    ap.add_argument("--exclude-file", default=None, help="файл: по имени кадра в строке")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    skip = set(args.exclude)
    if args.exclude_file:
        skip |= {s.strip() for s in Path(args.exclude_file).read_text(encoding="utf-8").splitlines() if s.strip()}
    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
    counts, dropped = {}, []
    for src in SRCS:
        for sp in ("train", "val", "test"):
            (out / "images" / sp).mkdir(parents=True, exist_ok=True)
            (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
            for img in sorted((src / "images" / sp).glob("*.jpg")):
                if img.stem in skip:
                    dropped.append(img.stem)
                    continue
                lab = src / "labels" / sp / (img.stem + ".txt")
                shutil.copy2(img, out / "images" / sp / img.name)
                shutil.copy2(lab, out / "labels" / sp / lab.name)
                n = sum(1 for s in lab.read_text(encoding="utf-8").splitlines() if s.strip())
                c = counts.setdefault(f"{sp}/{src.name}", {"images": 0, "boxes": 0})
                c["images"] += 1; c["boxes"] += n
    has_test = any((out / "images" / "test").glob("*.jpg"))
    (out / "data.yaml").write_text(
        f"# собрано tools/ds_merge.py: {', '.join(s.name for s in SRCS)}\npath: {out.resolve()}\n"
        f"train: images/train\nval: images/val\n" + ("test: images/test\n" if has_test else "") + "names:\n  0: cookie\n",
        encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"sources": [str(s) for s in SRCS], "counts": counts,
                                                   "excluded": sorted(dropped)}, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    for p in out.rglob("*.cache"):
        p.unlink()
    print(f"датасет: {out}")
    for k, c in sorted(counts.items()):
        print(f"  {k:22} кадров {c['images']:3}  рамок {c['boxes']:4}")
    if dropped:
        print(f"  исключено {len(dropped)}: {' '.join(sorted(dropped))}")


if __name__ == "__main__":
    main()
