"""
Съёмка кадров для дообучения детектора печенья — через пульт (http://127.0.0.1:8765).

  watch L  — пока робот ездит сам (калибровка, демо): кадр A и B в каждой новой остановке
  sweep L  — объезд над крышкой по точкам (робот должен быть синхронизирован и свободен)
  snap  L  — один кадр A и B на месте

Кадры: delta_web/dataset/top_<дата>/L<NN>/<cam>_<NNN>.jpg, рядом meta.jsonl (поза, дальномер, время).
Без разметки; разметка — отдельным шагом. Печенье во время съёмки не трогать.
"""
import json, sys, time, urllib.request, urllib.error
from pathlib import Path

URL = "http://127.0.0.1:8765"
ROOT = Path(__file__).resolve().parents[1] / "dataset" / ("top_" + time.strftime("%Y%m%d"))


def state():
    return json.load(urllib.request.urlopen(URL + "/api/state", timeout=5))["state"]


def cmd(action, args):
    req = urllib.request.Request(URL + "/api/cmd", data=json.dumps({"action": action, "args": args}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=10))
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": e.read().decode()[:200]}


def shoot(folder: Path, tag: str = "") -> int:
    folder.mkdir(parents=True, exist_ok=True)
    n = len(list(folder.glob("A_*.jpg")))
    s = state()
    got = {}
    for cam in ("A", "B"):
        try:
            jpg = urllib.request.urlopen(f"{URL}/raw.jpg?cam={cam}", timeout=10).read()
        except Exception:
            continue
        (folder / f"{cam}_{n:03d}.jpg").write_bytes(jpg)
        got[cam] = len(jpg)
    with open(folder / "meta.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"i": n, "t": round(time.time(), 2), "tag": tag, "cams": list(got),
                            "x": s.get("x"), "y": s.get("y"), "z": s.get("z"), "synced": s.get("synced"),
                            "tof": s.get("tof_mm")}, ensure_ascii=False) + "\n")
    return n


def idle():
    for _ in range(200):
        s = state()
        if not s.get("moving") and not s.get("queue"):
            return s
        time.sleep(0.25)
    raise SystemExit("робот не встал")


def go(x, y, z, step=60.0):
    s = state()
    x0, y0, z0 = s["x"], s["y"], s["z"]
    n = max(1, int(max(abs(x - x0), abs(y - y0)) // step) + 1)     # короткие ходы: без провисания
    for k in range(1, n + 1):
        r = cmd("move", {"x": round(x0 + (x - x0) * k / n, 1), "y": round(y0 + (y - y0) * k / n, 1),
                         "z": round(z0 + (z - z0) * k / n, 1), "single": True})
        if not r.get("ok"):
            return False
        time.sleep(0.3)
        if not idle().get("synced"):
            raise SystemExit("синхронизация потеряна — съёмка остановлена")
    return True


def watch(folder: Path, seconds: float):
    last, t_last, t0 = None, 0.0, time.time()
    while time.time() - t0 < seconds:
        s = state()
        pose = (round(s.get("x") or 0), round(s.get("y") or 0), round(s.get("z") or 0))
        moved = last is None or max(abs(a - b) for a, b in zip(pose, last)) > 12
        if not s.get("moving") and (moved or time.time() - t_last > 15):
            time.sleep(0.5)                                          # дать кадру устояться
            i = shoot(folder, "watch")
            print(f"{folder.name} #{i} поза {pose} дальномер {s.get('tof_mm')}", flush=True)
            last, t_last = pose, time.time()
        time.sleep(0.7)


# точки объезда: над крышкой на высоте переезда и одна пониже; первая и последняя — парковка
SWEEP = [(-150, 200, 520), (0, -100, 560), (100, -150, 560), (150, 0, 560), (100, 100, 560), (0, 50, 560),
         (-50, -50, 560), (50, -50, 620), (-150, 200, 520)]


def sweep(folder: Path, points=SWEEP):
    if not state().get("synced"):
        raise SystemExit("нет синхронизации")
    s = state()
    if s["z"] > 560:                                                 # сначала строго вверх
        go(s["x"], s["y"], 560)
    for k, (x, y, z) in enumerate(points):
        if not go(x, y, z):
            print(f"точка ({x},{y},{z}) недостижима — пропуск", flush=True)
            continue
        time.sleep(1.0)
        i = shoot(folder, "park" if k in (0, len(points) - 1) else "sweep")
        print(f"{folder.name} #{i} ({x},{y},{z}) дальномер {state().get('tof_mm')}", flush=True)


if __name__ == "__main__":
    mode, layout = sys.argv[1], int(sys.argv[2])
    folder = ROOT / f"L{layout:02d}"
    if mode == "watch":
        watch(folder, float(sys.argv[3]) if len(sys.argv) > 3 else 900)
    elif mode == "sweep":
        sweep(folder)
    elif mode == "snap":
        print(shoot(folder, "snap"))
    print("готово:", folder, flush=True)
