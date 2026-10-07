"""
Самопроверка наведения кликом (cmd_aim в backend/app.py) без робота и без пульта — ничего не шлёт.

 (i)  камера B (cup_guide.json): точка поверхности в системе платформы → пиксель (CupGuide.project) →
      обратно (pixel_to_plane) — расхождение < 0.5 мм, при нескольких показаниях дальномера.
 (ii) камера A (cameras.json, проекция автопривязки): центры меток крышки на A_park.jpg → мм робота
      как в cmd_box_find (least_squares по project, h 110) рядом с тем, что считает cmd_aim
      (RobotApp._aim_point: та же высота и верх печенья 118).
 (iii) кадры B той же съёмки: центры меток крышки по B через RobotApp._aim_point (поза и дальномер —
      из meta.json) против A. Модель B подгонялась по этим же кадрам — это сверка кода, не точности.
 (iv) логика хода cmd_aim на поддельной связи (настоящая кинематика, ходы только записываются):
      ни одного хода вниз, подъём строго вертикальный, все точки в зоне и с плечами ≤ 75°.
 (v)  камера B: плоскость клика — верх печенья (дальномер на крышке; above 8; коробка найдена, а дальномер
      на полу), мимо коробки — пол; ближе tof_lo — отказ без операции и без мишени.

  python3 tools/aim_check.py [--dir dataset/cupcal_20261007_0956]
"""
import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from computer_vision.cup_guide import CupGuide, CupGuideFile, pixel_to_plane  # noqa: E402
from computer_vision.multi_cam import PlaneMap, find_aruco, project  # noqa: E402
from robot_control.delta_kinematics import DeltaKinematics, set_geometry  # noqa: E402
from robot_control.delta_link import DeltaLink  # noqa: E402
import app as appmod  # noqa: E402

RA = appmod.RobotApp
GUIDE = ROOT / "cup_guide.json"
BOX_IDS = (1, 2, 3, 4)
LID = 110.0
FAILS: list[str] = []


def check(ok: bool, what: str) -> str:
    if not ok:
        FAILS.append(what)
    return "ок" if ok else "ОШИБКА"


def box_marks(img) -> dict:
    """Центры меток крышки, как в cmd_box_find: один номер в разных местах — пропуск, двойное — среднее."""
    out = {}
    for mid, ms in find_aruco(img, every=True).items():
        if mid not in BOX_IDS or not ms:
            continue
        c0 = np.array([ms[0]["cx"], ms[0]["cy"]])
        if any(np.hypot(m["cx"] - c0[0], m["cy"] - c0[1]) > 10 for m in ms):
            continue
        out[mid] = (np.mean([[m["cx"], m["cy"]] for m in ms], axis=0),
                    np.array(max(ms, key=lambda m: m["side"])["corners"], float))
    return out


def box_find_xy(P, k1, W, H, u, h):
    """Ровно как cmd_box_find."""
    sol = least_squares(lambda p: project(P, k1, np.array([(p[0], p[1], h)]), W, H)[0] - u, [0.0, 0.0])
    return (float(sol.x[0]), float(sol.x[1])) if float(np.hypot(*sol.fun)) < 2.0 else None


def state(**kw):
    """Состояние платы для поддельной связи: пределы и геометрия — как у робота на 2026-10-07."""
    s = dict(x=0.0, y=0.0, z=570.0, tof_mm=210, tof_ok=True, floor_level=890.0, synced=True, moving=False, queue=0,
             x_limit=400.0, y_limit=400.0, z_min=50.0, z_max=2500.0, angle_min=-90.0, angle_max=90.0,
             sag_on=False, sag_span=150.0, sag_grid=())
    s.update(kw)
    return SimpleNamespace(**s)


class FakeLink:
    """Связь без платы: ход сразу «доехал», все ходы записываются."""

    def __init__(self, st):
        self.state, self.connected, self.last_error, self.moves = st, True, "", []

    def move(self, x, y, z, **_):
        self.moves.append((float(x), float(y), float(z)))
        self.state.x, self.state.y, self.state.z = float(x), float(y), float(z)
        return len(self.moves)

    def wait_done(self, _id, timeout=None):
        return True

    def _sag_at(self, x, y):
        return DeltaLink._sag_at(self, x, y)


def fake_app(st, pm_a=None, box=None):
    """RobotApp без __init__: только то, что трогают cmd_aim и _aim_point. Порт и потоки пульта не открываются."""
    a = RA.__new__(RA)
    a.link = FakeLink(st)
    a.auto = SimpleNamespace(kinematics=DeltaKinematics())
    a.picker = SimpleNamespace(is_busy=lambda: False)
    a.hand = SimpleNamespace(busy=False)
    a.hand_auto, a.top_servo = {}, {}
    a._op_lock, a._op_name, a._motion_cancel = threading.Lock(), None, threading.Event()
    a.cup_guide = CupGuideFile(GUIDE)
    a.engines, a.demo_world, a.demo_maps = {}, None, {}
    a.cam_maps = {"A": pm_a} if pm_a is not None else {}
    a._aim_marks = {}
    a.toasts = []
    a.toast = lambda text, kind="": a.toasts.append((kind, text))
    a._log = lambda kind, text: None
    a._emit_state = lambda: None
    if box:
        a.box = box
    return a


def run_aim(app, args, timeout=10.0):
    """cmd_aim и ожидание его потока. → (ответ или текст отказа, записанные ходы)."""
    try:
        r = app.cmd_aim(args)
    except appmod.CommandError as exc:
        return f"отказ: {exc}", []
    t0 = time.monotonic()
    while app._op_name and time.monotonic() - t0 < timeout:
        time.sleep(0.02)
    return r, list(app.link.moves)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default=str(ROOT / "dataset" / "cupcal_20261007_0956"))
    args = ap.parse_args()
    d = Path(args.dir)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    geo = meta.get("geometry") or {}
    set_geometry(geo.get("base_r"), geo.get("eff_r"), geo.get("upper_arm"), geo.get("lower_arm"))
    g = CupGuide.from_dict(json.loads(GUIDE.read_text(encoding="utf-8")))

    # (i) круг туда-обратно по модели B
    print(f"(i) B: проекция → pixel_to_plane, модель {GUIDE.name} (диапазон дальномера {g.tof_lo:.0f}…{g.tof_hi:.0f})")
    xs = np.arange(-250.0, 250.1, 10.0)
    worst_all = 0.0
    for tof in (90.0, 120.0, 153.0, 180.0, 210.0, 230.0, 280.0, 320.0):
        P = np.array([(x, y, -tof) for x in xs for y in xs])
        px, ok, _ = g.project(P)
        inside = ok & (px[:, 0] >= 0) & (px[:, 0] < g.w) & (px[:, 1] >= 0) & (px[:, 1] < g.h)
        err, miss = [], 0
        for p, q in zip(P[inside], px[inside]):
            r = pixel_to_plane(g, q[0], q[1], -tof)
            if r is None:
                miss += 1
                continue
            err.append(math.hypot(r[0] - p[0], r[1] - p[1]))
        e = max(err) if err else float("nan")
        worst_all = max(worst_all, e if err else 0.0)
        land = g.project([[g.dx, g.dy, -tof]])[0][0]
        back = pixel_to_plane(g, land[0], land[1], -tof)
        mv = (back[0] - g.dx, back[1] - g.dy) if back is not None else (float("nan"),) * 2
        print(f"  дальномер {tof:3.0f}: точек в кадре {inside.sum():4d}, без решения {miss}, макс. ошибка {e:.2e} мм "
              f"{check(bool(err) and e < 0.5 and miss == 0, f'(i) tof {tof}')}; клик по мишени присоски "
              f"({land[0]:.0f}, {land[1]:.0f}) px → ход ({mv[0]:+.3f}, {mv[1]:+.3f}) мм")
    for px_, py_ in ((g.w / 2, 0.0), (5.0, 5.0)):
        r = pixel_to_plane(g, px_, py_, -200.0)
        print(f"  пиксель ({px_:.0f}, {py_:.0f}) при дальномере 200 → "
              f"{'нет пересечения' if r is None else f'({r[0]:+.0f}, {r[1]:+.0f}) мм'}")

    # (ii) камера A: центры меток крышки
    cams = json.loads((ROOT / "cameras.json").read_text(encoding="utf-8"))
    pm = PlaneMap.from_dict(cams["maps"]["A"])
    PA, k1 = np.array(pm.proj["P"], float), float(pm.proj["k1"])
    img = cv2.imread(str(d / "A_park.jpg"))
    H, W = img.shape[:2]
    h_a = float((json.loads(GUIDE.read_text(encoding="utf-8")).get("fit") or {}).get("h_a") or 0.0)
    print(f"\n(ii) A: {d.name}/A_park.jpg {W}×{H}, проекция автопривязки (k1 {k1:g})")
    app_a = fake_app(state(), pm, box={"height": LID})
    a_ref = {}
    for mid, (u, q) in sorted(box_marks(img).items()):
        bf = box_find_xy(PA, k1, W, H, u, LID)
        r110 = app_a._aim_point("A", u[0] / W, u[1] / H, {"height": LID})
        r118 = app_a._aim_point("A", u[0] / W, u[1] / H, {})
        rha = app_a._aim_point("A", u[0] / W, u[1] / H, {"height": h_a}) if h_a else None
        dd = math.hypot(r110["sx"] - bf[0], r110["sy"] - bf[1]) if bf else float("nan")
        side = {}
        for hh in (LID, h_a):
            c = np.array([RA._plane_xy(PA, k1, W, H, p[0], p[1], hh) for p in q])
            side[hh] = np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)])
        a_ref[mid] = {LID: (r110["sx"], r110["sy"]), h_a: (rha["sx"], rha["sy"]) if rha else None}
        print(f"  метка {mid} ({u[0]:.0f}, {u[1]:.0f}) px: cmd_box_find h110 ({bf[0]:+.1f}, {bf[1]:+.1f}) · cmd_aim h110 "
              f"({r110['sx']:+.1f}, {r110['sy']:+.1f}) Δ {dd:.3f} мм {check(dd < 0.1, f'(ii) метка {mid}')} · "
              f"cmd_aim h{r118['h']:.0f} (по умолчанию) ({r118['sx']:+.1f}, {r118['sy']:+.1f})"
              + (f" · h{h_a:.0f} ({rha['sx']:+.1f}, {rha['sy']:+.1f})" if rha else "")
              + f" · сторона метки {side[LID]:.1f} мм при h110" + (f", {side[h_a]:.1f} при h{h_a:.0f}" if h_a else "")
              + " (печать 50)")
    if not a_ref:
        FAILS.append("(ii) меток крышки на A_park нет")

    # (iii) кадры B: метки крышки по B через cmd_aim против A
    print(f"\n(iii) B: центры меток крышки по кадрам B (поза и дальномер из meta.json) против A_park")
    errs = {LID: [], h_a: []}
    used = 0
    for f in meta["frames"]:
        if "i" not in f or not (d / f"B_{f['i']:03d}.jpg").exists():
            continue
        lid_tof = f["floor_level"] - f["z"] - LID
        if abs(f["tof_mm"] - lid_tof) > 15:          # дальномер в углу платформы — бывает и не над крышкой
            continue
        imb = cv2.imread(str(d / f"B_{f['i']:03d}.jpg"))
        app_b = fake_app(state(x=f["x"], y=f["y"], z=f["z"], tof_mm=f["tof_mm"]))
        for mid, (u, _) in box_marks(imb).items():
            if mid not in a_ref:
                continue
            try:
                r = app_b._aim_point("B", u[0] / imb.shape[1], u[1] / imb.shape[0], {"above": 0})   # метки — на крышке
            except appmod.CommandError:
                continue
            used += 1
            for hh in errs:
                if a_ref[mid].get(hh):
                    errs[hh].append((r["sx"] - a_ref[mid][hh][0], r["sy"] - a_ref[mid][hh][1]))
    print(f"  меток: {used}")
    for hh, e in errs.items():
        if e:
            e = np.array(e)
            n = np.hypot(e[:, 0], e[:, 1])
            print(f"  против A h{hh:.0f}: среднее ({e[:, 0].mean():+.1f}, {e[:, 1].mean():+.1f}), σ ({e[:, 0].std():.1f}, "
                  f"{e[:, 1].std():.1f}), медиана |Δ| {np.median(n):.1f}, 90% {np.percentile(n, 90):.1f}, макс {n.max():.1f} мм")

    # (iv) логика хода на поддельной связи
    print("\n(iv) cmd_aim на поддельной связи: настоящая кинематика, ходы только записываются")
    fl, lim = 890.0, RA.AIM_MAX_ARM
    z_tr = fl - RA.AIM_TRAVEL_MM
    sag = dict(sag_on=True, sag_span=float(meta.get("sag_span", 150.0)), sag_grid=tuple(meta.get("sag_grid") or ()))

    def click_b(st, X, Y):
        """Доли кадра B для точки поверхности (X, Y) системы платформы при текущем дальномере."""
        q = g.project([[X, Y, -float(st.tof_mm)]])[0][0]
        return {"cam": "B", "fx": q[0] / g.w, "fy": q[1] / g.h}

    def click_a(x, y, h=118.0):
        q = project(PA, k1, np.array([(x, y, h)]), W, H)[0]
        return {"cam": "A", "fx": q[0] / W, "fy": q[1] / H}

    cases = [
        ("рядом и высоко (B)", state(x=0.0, y=0.0, z=600.0, tof_mm=180, **sag), lambda s: click_b(s, 25.0, -20.0), "same_height"),
        ("рядом, но низко над крышкой (B, дальномер < tof_lo)", state(x=20.0, y=-30.0, z=680.0, tof_mm=100, **sag),
         lambda s: click_b(s, 30.0, 10.0), "отказ"),
        ("рядом, но низко над крышкой (A)", state(x=20.0, y=-30.0, z=680.0, tof_mm=100, **sag),
         lambda s: click_a(40.0, -10.0), "via_travel"),
        ("далеко (B)", state(x=0.0, y=0.0, z=600.0, tof_mm=180, **sag), lambda s: click_b(s, 120.0, 60.0), "via_travel"),
        ("рядом, высоко над полом, но кончик ниже верха коробки (B)", state(x=0.0, y=0.0, z=730.0, tof_mm=160, **sag),
         lambda s: click_b(s, 20.0, 0.0), "via_travel"),
        ("выше высоты переезда (A)", state(x=0.0, y=0.0, z=520.0, tof_mm=260, **sag), lambda s: click_a(100.0, -80.0), "via_travel"),
        ("нет дальномера (A)", state(x=0.0, y=0.0, z=600.0, tof_mm=-1, tof_ok=False, **sag),
         lambda s: click_a(10.0, 10.0), "via_travel"),
        ("нет дальномера (B)", state(x=0.0, y=0.0, z=600.0, tof_mm=-1, tof_ok=False, **sag),
         lambda s: {"cam": "B", "fx": 0.5, "fy": 0.6}, "отказ"),
        ("недостижимо (A)", state(x=0.0, y=0.0, z=600.0, tof_mm=180, **sag), lambda s: click_a(330.0, 330.0), "отказ"),
    ]
    for name, st, mk, want in cases:
        app = fake_app(st, pm, box={"height": LID})
        x0, y0, z0 = st.x, st.y, st.z
        cmd = mk(st)
        r, moves = run_aim(app, cmd)
        if isinstance(r, str):
            print(f"  {name}: {r} {check(want == 'отказ' and not moves and app._op_name is None and not app._aim_marks, f'(iv) {name}')}")
            continue
        pts = [(x0, y0, z0)] + moves
        down = max(b[2] - a[2] for a, b in zip(pts, pts[1:])) if moves else 0.0
        bad = [p for p in moves if not app._arm_ok(*p, lim)]
        tgt = (r["target"]["x"], r["target"]["y"])
        end = moves[-1] if moves else (x0, y0, z0)
        lift_ok = True
        if r["mode"] == "via_travel" and z0 > z_tr + 1:
            k = next(i for i, p in enumerate(moves) if abs(p[2] - z_tr) < 0.11)
            lift_ok = all(abs(p[0] - x0) < 0.11 and abs(p[1] - y0) < 0.11 for p in moves[:k + 1]) and \
                all(abs(p[2] - z_tr) < 0.11 for p in moves[k:])
        ok = (r["mode"] == want and down <= 0.05 and not bad and lift_ok
              and math.hypot(end[0] - tgt[0], end[1] - tgt[1]) < 0.11 and (r["mode"] != "same_height" or abs(end[2] - z0) < 0.11))
        print(f"  {name}: {r['mode']} → ({tgt[0]:+.0f}, {tgt[1]:+.0f}), ходов {len(moves)}, Z {z0:.0f}→{end[2]:.0f}, "
              f"вниз {max(down, 0):.2f} мм, вне досягаемого {len(bad)}"
              + (f" · {', '.join(r['why'])}" if r["why"] else "") + f" {check(ok, f'(iv) {name}')}")
        m = app._aim_marks.get(cmd["cam"])
        if m is None or m["until"] is None:
            FAILS.append(f"(iv) {name}: мишень на кадре не закрыта по окончании хода")

    # (v) плоскость клика по B
    print("\n(v) B: плоскость клика (верх печенья — 8 мм над крышкой, крышка 110)")
    ck = RA.AIM_COOKIE_MM
    z0 = 600.0
    up = fl - z0                                     # окно дальномера над полом
    lid = up - LID                                   # до крышки
    pts = [(X, Y) for X in (-60.0, 0.0, 60.0) for Y in (-40.0, 0.0, 60.0)]
    box_xy = {"height": LID, "x": [-200.0, 200.0], "y": [-200.0, 200.0]}

    def plane_err(name, st, zp, args, box, sx=0.0, sy=0.0):
        app = fake_app(st, box=box)
        worst, miss, n = 0.0, 0, 0
        for X, Y in pts:
            q = g.project([[X + sx, Y + sy, zp]])[0][0]
            if not (0 <= q[0] < g.w and 0 <= q[1] < g.h):
                continue
            if zp < -(lid - ck) - 1 and box and box.get("x"):    # пол мимо коробки: луч не должен задевать её верх
                c = pixel_to_plane(g, q[0], q[1], -(lid - ck))
                if c is None or (box["x"][0] - 10 <= st.x + c[0] <= box["x"][1] + 10
                                 and box["y"][0] - 10 <= st.y + c[1] <= box["y"][1] + 10):
                    continue
            n += 1
            try:
                r = app._aim_point("B", q[0] / g.w, q[1] / g.h, args)
            except appmod.CommandError:
                miss += 1
                continue
            worst = max(worst, math.hypot(r["sx"] - st.x - X - sx, r["sy"] - st.y - Y - sy))
        print(f"  {name}: точек {n}, макс. ошибка {worst:.3f} мм, без решения {miss} "
              f"{check(n > 0 and worst < 1.0 and miss == 0, f'(v) {name}')}")

    plane_err("дальномер на крышке, верх печенья", state(z=z0, tof_mm=lid), -(lid - ck), {}, {"height": LID})
    plane_err("дальномер на крышке, above 8", state(z=z0, tof_mm=lid), -(lid - ck), {"above": 8}, {"height": LID})
    plane_err("дальномер на печенье", state(z=z0, tof_mm=lid - ck), -(lid - ck), {}, {"height": LID})
    plane_err("коробка найдена, дальномер на полу, клик по печенью на ней", state(x=100.0, z=z0, tof_mm=up),
              -(lid - ck), {}, box_xy)
    box_s = {"height": LID, "x": [-100.0, 100.0], "y": [-100.0, 100.0]}
    plane_err("коробка найдена, дальномер на крышке, клик мимо — по полу (модель пола)", state(x=150.0, z=z0, tof_mm=lid),
              -up, {}, box_s, sx=60.0)
    plane_err("коробка найдена, дальномер на полу, клик мимо — по полу", state(x=150.0, z=z0, tof_mm=up),
              -up, {}, box_s, sx=60.0)
    plane_err("коробки нет, дальномер на полу — пол", state(z=z0, tof_mm=up), -up, {}, {"height": LID})
    app = fake_app(state(z=z0, tof_mm=up), box={"height": LID})
    q = g.project([[0.0, 0.0, -up]])[0][0]
    r = app._aim_point("B", q[0] / g.w, q[1] / g.h, {})
    print(f"  дальномер {up:.0f} > tof_hi: предупреждение {check(any('дальше снятого' in n for n in r['notes']), '(v) tof_hi')}")

    print("\nИТОГ: " + ("всё сошлось" if not FAILS else "не сошлось — " + "; ".join(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
