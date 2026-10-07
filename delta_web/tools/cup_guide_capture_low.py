"""
Досъёмка для калибровки линии присоски на камере B — ниже, ближе к касанию.

В каждой точке: подъезд на высоте переезда; если дальномер видит не ровно коробку — пропуск;
защита пола на 95 мм; вниз по дальномеру до ~140 и ~115 мм от датчика до коробки (кончик присоски
~7 и ~4.5 см над коробкой); кадр B (+A) в каждой остановке; вверх. Формат тот же, что у
cup_guide_capture.py (meta.json + B_NNN.jpg), папка cupcal_<дата>_low.
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_capture as d  # noqa: E402
from cup_guide_capture import grab  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset" / ("cupcal_" + time.strftime("%Y%m%d_%H%M") + "_low")
TRAVEL = 570.0
BOX_TOF = 210.0          # дальномер над коробкой на высоте переезда
TARGETS = (140.0, 115.0)
MIN_TOF = 105.0
Z_MAX = 690.0
POINTS = [(x, y) for y in (-120, -40, 40, 120) for x in (-60, 0, 60, 120)]


def floor(mm):
    d.cmd("send_raw", {"line": json.dumps({"type": "config", "floor": float(mm)})})
    time.sleep(0.3)


def tof(n=9):
    v = []
    for _ in range(n):
        t = d.state().get("tof_mm") or -1
        if t > 0:
            v.append(t)
        time.sleep(0.08)
    return sorted(v)[len(v) // 2] if v else -1


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = d.state()
    if not s.get("synced"):
        raise SystemExit("нет синхронизации")
    if s["z"] > TRAVEL:
        d.go(s["x"], s["y"], TRAVEL)
    floor0 = float(s.get("floor_mm") or 100.0)
    meta, n = [], 0
    try:
        for j, (x, y) in enumerate(POINTS):
            if not d.go(x, y, TRAVEL):
                print(f"({x},{y}) недостижима", flush=True); continue
            time.sleep(0.4)
            t = tof()
            if t < 0 or abs(t - BOX_TOF) > 25:
                print(f"({x},{y}) дальномер {t} — не ровно коробка, пропуск", flush=True); continue
            floor(95)
            z = TRAVEL
            for tgt in TARGETS:
                zn = min(z + (t - tgt), Z_MAX)
                if zn <= z + 2:
                    continue
                r = d.cmd("move", {"x": x, "y": y, "z": round(zn, 1), "single": True})
                if not r.get("ok"):
                    print(f"({x},{y},{zn:.0f}) не принят: {r}", flush=True); break
                time.sleep(0.3)
                if not d.idle().get("synced"):
                    raise SystemExit("синхронизация потеряна")
                z = zn
                time.sleep(0.8)
                t = tof()
                if t < MIN_TOF:
                    print(f"({x},{y}) дальномер {t} < {MIN_TOF} — вверх, дальше не снимаю", flush=True)
                    break
                st = d.state()
                (OUT / f"B_{n:03d}.jpg").write_bytes(grab("B"))
                (OUT / f"A_{n:03d}.jpg").write_bytes(grab("A"))
                meta.append({"i": n, "x": st["x"], "y": st["y"], "z": st["z"], "tof_mm": t,
                             "floor_level": st.get("floor_level"), "sag_on": st.get("sag_on")})
                print(f"#{n} ({x},{y},{z:.0f}) дальномер {t}", flush=True)
                n += 1
            d.go(x, y, TRAVEL)
            floor(floor0)
    finally:
        floor(floor0)
        try:
            s = d.state()
            if s.get("synced") and s["z"] > TRAVEL + 1:
                d.go(s["x"], s["y"], TRAVEL)
        except Exception:
            pass
    d.go(0, 0, TRAVEL)
    s = d.state()
    (OUT / "meta.json").write_text(json.dumps({"frames": meta, "sag_grid": s.get("sag_grid"), "sag_span": s.get("sag_span"),
                                               "geometry": {k: s.get(k) for k in ("base_r", "eff_r", "upper_arm", "lower_arm", "gear")}},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("готово:", OUT, n, "кадров", flush=True)


if __name__ == "__main__":
    main()
