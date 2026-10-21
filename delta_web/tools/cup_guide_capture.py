"""
Съёмка для калибровки «куда попадёт присоска» на камере B (камера жёстко на платформе).

Робот (через пульт) встаёт в парковку — кадр A, где видны все 4 метки коробки (их углы в мм
робота считает верхняя камера по своей привязке), — потом объезжает сетку на безопасных высотах
(кончик присоски не ниже ~8 см над коробкой) и в каждой точке снимает кадр B + позу + дальномер.
Дальше — tools/cup_guide_fit.py.

  python3 tools/cup_guide_capture.py
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_capture as d  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset" / ("cupcal_" + time.strftime("%Y%m%d_%H%M"))
PARK = (-150, 100, 570)
GRID_X = (-60, 0, 60, 120)
GRID_Y = (-120, -40, 40, 120)
HEIGHTS = (570, 620)


def grab(cam):
    import urllib.request
    return urllib.request.urlopen(f"{d.URL}/raw.jpg?cam={cam}", timeout=10).read()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not d.state().get("synced"):
        raise SystemExit("нет синхронизации")
    s = d.state()
    if s["z"] > 570:
        d.go(s["x"], s["y"], 570)
    meta = []
    if not d.go(*PARK):
        raise SystemExit("парковка недостижима")
    time.sleep(1.5)
    (OUT / "A_park.jpg").write_bytes(grab("A"))
    meta.append({"tag": "park", **{k: d.state().get(k) for k in ("x", "y", "z", "tof_mm")}})
    n = 0
    for zi, z in enumerate(HEIGHTS):
        ys = GRID_Y if zi % 2 == 0 else GRID_Y[::-1]
        for j, y in enumerate(ys):
            for x in (GRID_X if j % 2 == 0 else GRID_X[::-1]):
                if not d.go(x, y, z):
                    print(f"({x},{y},{z}) недостижима — пропуск", flush=True)
                    continue
                time.sleep(0.9)
                st = d.state()
                (OUT / f"B_{n:03d}.jpg").write_bytes(grab("B"))
                (OUT / f"A_{n:03d}.jpg").write_bytes(grab("A"))
                meta.append({"i": n, "x": st["x"], "y": st["y"], "z": st["z"], "tof_mm": st.get("tof_mm"),
                             "floor_level": st.get("floor_level"), "sag_on": st.get("sag_on")})
                print(f"#{n} ({x},{y},{z}) дальномер {st.get('tof_mm')}", flush=True)
                n += 1
    d.go(0, 0, 570)
    s = d.state()
    (OUT / "meta.json").write_text(json.dumps({"frames": meta, "sag_grid": s.get("sag_grid"), "sag_span": s.get("sag_span"),
                                               "geometry": {k: s.get(k) for k in ("base_r", "eff_r", "upper_arm", "lower_arm", "gear")}},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("готово:", OUT, flush=True)


if __name__ == "__main__":
    main()
