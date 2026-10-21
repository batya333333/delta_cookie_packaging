"""
Самопроверка отключения моторов по простою (RobotApp._idle_* в backend/app.py) без робота и без пульта —
порт не открывается, ничего не шлётся: связь поддельная, ходы и команды только записываются,
дальномер считается от уровня пола (и коробки, если она под платформой). Кинематика — настоящая.

 (1) отсчёт: действие сбрасывает, опрос (status, idle без полей) — нет; ход, очередь, операция держат на нуле;
     моторы отпущены / выключено — не считает; в state для пульта — on, minutes, left_s, phase
 (2) предупреждение за 60 с — один раз; опоздавшее (поток стоял) — после него всё равно минута
 (3) нет позы / нет дальномера: ни хода, ни команды, ни отключения; отсчёт стоит до действия
 (4) стоянка: вверх → на стоянку → вниз; защита пола 95 на спуске и обратно; stop, отключение — последним
     (a — геометрия робота 186.8/28.8/300/510, стоянка у центра; b — заводская, спуск останавливает дальномер)
 (5) под стоянкой коробка: остаётся на высоте переезда, защиту не трогает, не отключает
 (6) СТОП и любое действие посреди спуска: не отключает, защита пола восстановлена, отсчёт заново;
     и когда потом другая команда сбрасывает общую отмену (_motion_cancel.clear)
 (7) упор на спуске: обратно вверх, не отключает
 (8) стоянка (-150, 100) на геометрии робота: ниже ≈300 мм над полом не опустить — отказ без хода
 (9) idle.json: битый → по умолчанию, битое поле → по умолчанию; cmd_idle проверяет и сохраняет
(10) setpos / setpos_tof посреди парковки: отказ (они сбрасывают отмену), не отключает
(11) авто-режим или цикл захвата включили в обход пульта посреди спуска: последняя проверка — не отключает
(12) упор платы на спуске: плата 2 раза отвечает BUSY_STALL — возврат защиты и подачи повторяется до
     config_ok; «упор», не «отменено»; до действия не пытается снова. Плата не приняла возврат вовсе — тревога

  python3 tools/idle_check.py
"""
import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from robot_control.delta_kinematics import DeltaKinematics, reset_geometry, set_geometry  # noqa: E402
from robot_control.delta_link import DeltaLink, RobotState  # noqa: E402
import app as appmod  # noqa: E402

RA = appmod.RobotApp
FL = 890.0                                   # уровень пола
Z_TR = FL - RA.IDLE_TRAVEL                   # высота переезда
BOX = {"x": (-110.0, 110.0), "y": (-160.0, 110.0), "h": 110.0}   # коробка по калибровке над ней 2026-10-07
ROBOT_GEO = (186.8, 28.8, 300.0, 510.0)
FAILS: list[str] = []


def check(ok: bool, what: str) -> str:
    if not ok:
        FAILS.append(what)
    return "ок" if ok else "ОШИБКА"


class FakeLink:
    """Связь без платы: ход сразу «доехал», дальномер — от пола или коробки; всё пишется в calls."""

    def __init__(self, st, box=None, stuck_z=None, on_move=None):
        self.state, self.connected, self.last_error = st, True, ""
        self.port, self.simulated, self.ready = "FAKE", False, threading.Event()
        self.calls: list = []
        self.busy = 0                    # столько config подряд плата отклонит (BUSY_STALL после упора)
        self.fail_wait = False           # ход не подтверждён (упор)
        self.box, self.stuck_z, self.on_move = box, stuck_z, on_move
        self._tof()

    def _tof(self):
        st = self.state
        z = st.z if self.stuck_z is None else min(st.z, self.stuck_z)    # упёрлась — физически выше задания
        h = self.box["h"] if self.box and self.box["x"][0] <= st.x <= self.box["x"][1] \
            and self.box["y"][0] <= st.y <= self.box["y"][1] else 0.0
        st.tof_mm = int(round(FL - z - h))

    def move(self, x, y, z, **_):
        self.calls.append(("move", float(x), float(y), float(z)))
        self.state.x, self.state.y, self.state.z = float(x), float(y), float(z)
        self._tof()
        if self.on_move:
            self.on_move(self)
        return len(self.calls)

    def wait_done(self, _id, timeout=None):
        return not self.fail_wait

    def _sag_at(self, x, y):
        return DeltaLink._sag_at(self, x, y)

    def send(self, payload, with_id=True):
        self.calls.append(("send", dict(payload)))
        if payload.get("type") == "config":
            self._config(payload)

    def _config(self, p):
        if self.busy > 0:                # BUSY_STALL: config_ok не придёт
            self.busy -= 1
            return
        for k, attr, cast in (("floor", "floor_mm", float), ("feed", "feed", float), ("ramp", "ramp", int)):
            if p.get(k) is not None:
                setattr(self.state, attr, cast(p[k]))

    def speed(self, value=None, feed=None, save=False, ramp=None):
        self.calls.append(("speed", feed, ramp))
        self._config({"feed": feed, "ramp": ramp})

    def stop(self):
        self.calls.append(("stop",))
        self.state.synced, self.state.moving = False, False

    def enable_motors(self, on):
        self.calls.append(("enable", bool(on)))
        self.state.motors_held = bool(on)

    def vacuum(self, on):
        self.calls.append(("vacuum", bool(on)))

    def status(self):
        self.calls.append(("status",))


def state(**kw) -> RobotState:
    """Состояние платы: пределы как у робота на 2026-10-07 (robot_backup_gear306.json)."""
    st = RobotState()
    for k, v in dict(x=40.0, y=-30.0, z=640.0, synced=True, tof_ok=True, floor_level=FL, floor_mm=100.0,
                     feed=15.0, ramp=1200, motors_held=True, x_limit=310.0, y_limit=310.0, z_min=50.0,
                     z_max=2500.0, angle_min=-90.0, angle_max=90.0).items():
        setattr(st, k, v)
    for k, v in kw.items():
        setattr(st, k, v)
    return st


def fake_app(st, tmp: Path, park=(-30.0, 20.0), **link_kw):
    """RobotApp без __init__: только то, что трогают простой, СТОП и handle. Потоки пульта не стартуют."""
    a = RA.__new__(RA)
    a.link = FakeLink(st, **link_kw)
    a.auto = SimpleNamespace(kinematics=DeltaKinematics(), sent_count=0)
    a.picker = SimpleNamespace(is_busy=lambda: False, state="idle", cycles_done=0, abort=lambda *_: None)
    a.hand = SimpleNamespace(busy=False)
    a.hand_auto, a.top_servo = {"on": False}, {"on": False}
    a.auto_cfg = SimpleNamespace(mode="off")
    a._op_lock, a._op_name, a._motion_cancel = threading.Lock(), None, threading.Event()
    a._idle_abort = threading.Event()
    a._clients_lock, a._clients = threading.Lock(), []
    a.follow, a.connecting = False, False
    a.idle_path = tmp / "idle.json"
    a.idle_cfg = {"on": True, "minutes": 10.0, "park": list(park)}
    a._idle_last, a._idle_warned, a._idle_blocked, a._idle_running = time.monotonic(), False, "", False
    a._idle_thread, a._idle_spot_cache, a._idle_spot_t, a._idle_err = None, None, 0.0, ""
    a.IDLE_PAUSE = 0.0
    a.pose_state = {"phase": "unknown", "msg": "", "src": "", "t": 0.0}
    a._pose_requests = []                            # поза сама (после СТОП и т.п.) — здесь только записываем
    a._pose_request = lambda reason, delay=1.0: a._pose_requests.append(reason)
    a._pose_busy = False
    a.toasts, a.logs = [], []
    a.toast = lambda text, kind="": a.toasts.append((kind, text))
    a._log = lambda kind, text: a.logs.append((kind, text))
    a._emit_state = lambda: None
    return a


def fire(app) -> None:
    """Довести отсчёт до нуля (с предупреждением) и дождаться потока отключения."""
    app._idle_touch()
    t = app._idle_last
    app._idle_tick(t + 541.0)
    app._idle_tick(t + 601.0)
    th = app._idle_thread
    if th is not None:
        th.join(30.0)


def moves(app) -> list:
    return [c[1:] for c in app.link.calls if c[0] == "move"]


def toast_has(app, text) -> bool:
    return any(text in t for _, t in app.toasts)


def main():
    tmp_dir = tempfile.TemporaryDirectory()
    tmp = Path(tmp_dir.name)
    set_geometry(*ROBOT_GEO)

    # (1) отсчёт
    print("(1) отсчёт простоя")
    app = fake_app(state(), tmp)
    app._idle_touch()
    T = app._idle_last
    app._idle_tick(T + 300.0)
    ph, left, _ = app._idle_status(T + 300.0)
    print(f"  через 5 мин: {ph}, осталось {left} с {check(ph == 'idle' and left == 300, '(1) отсчёт')}")
    app.handle("status", {})
    app.handle("idle", {})
    print(f"  опрос (status, idle без полей) не сбрасывает {check(app._idle_last == T, '(1) опрос сбросил')}")
    app.handle("vacuum", {"on": False})
    print(f"  действие (vacuum) сбрасывает {check(app._idle_last > T, '(1) действие не сбросило')}")
    T = app._idle_last
    app.link.state.moving = True
    app._idle_tick(T + 400.0)
    app.link.state.moving = False
    print(f"  ход держит на нуле {check(app._idle_last == T + 400.0, '(1) ход не сбросил')}")
    app.link.state.queue = 2
    app._idle_tick(T + 800.0)
    app.link.state.queue = 0
    app._op_name = "калибровка над коробкой"
    app._idle_tick(T + 1200.0)
    app._op_name = None
    print(f"  очередь и операция держат на нуле {check(app._idle_last == T + 1200.0, '(1) очередь/операция')}")
    app.link.state.motors_held = False
    app._idle_tick(T + 5000.0)
    ph, left, note = app._idle_status(T + 5000.0)
    print(f"  моторы отпущены: {ph} ({note}), отсчёт стоит {check(ph == 'off' and left is None and app._idle_thread is None, '(1) отпущены')}")
    app.link.state.motors_held = True
    app.idle_cfg["on"] = False
    app._idle_tick(T + 9000.0)
    print(f"  выключено: {app._idle_status()[0]} {check(app._idle_status()[0] == 'off' and app._idle_thread is None, '(1) выключено')}")
    app.idle_cfg["on"] = True
    js = app._state_json()["idle"]
    print(f"  state.idle: {sorted(js)} {check({'on', 'minutes', 'left_s', 'phase'} <= set(js), '(1) state.idle')}")

    # (2) предупреждение
    print("\n(2) предупреждение за минуту")
    app = fake_app(state(), tmp)
    app._idle_touch()
    T = app._idle_last
    app._idle_tick(T + 539.0)
    n0 = len(app.toasts)
    app._idle_tick(T + 541.0)
    app._idle_tick(T + 550.0)
    warn = [t for k, t in app.toasts if "Через минуту моторы отключатся" in t]
    ph = app._idle_status(T + 550.0)[0]
    print(f"  за 61 с — нет, за 59 — одно, фаза {ph} "
          f"{check(n0 == 0 and len(warn) == 1 and ph == 'warned' and app._idle_thread is None, '(2) предупреждение')}")
    app = fake_app(state(), tmp)
    app._idle_touch()
    T = app._idle_last
    app._idle_tick(T + 900.0)                             # поток стоял и проспал и минуту, и ноль
    left = app._idle_status(T + 900.0)[1]
    print(f"  опоздавшее: отключения нет, осталось {left} с {check(app._idle_thread is None and left == 60, '(2) опоздало')}")

    # (3) нет позы / нет дальномера
    print("\n(3) нет позы или дальномера")
    for name, kw in (("нет позы", dict(synced=False)), ("нет дальномера", dict(tof_ok=False))):
        app = fake_app(state(**kw), tmp)
        fire(app)
        T = app._idle_last
        app._idle_tick(T + 2000.0)
        blocked = app._idle_status()[0] == "off" and app._idle_thread is not None and len(
            [t for t in app.toasts if "моторы не отключены" in t[1]]) == 1
        ok = not app.link.calls and toast_has(app, f"{name} — моторы не отключены, отключите сами, отведя платформу с коробки") \
            and blocked and app._op_name is None
        print(f"  {name}: команд {len(app.link.calls)}, «{app._idle_status()[2]}» {check(ok, f'(3) {name}')}")
        app.handle("vacuum", {"on": False})
        print(f"    после действия — снова считает: {app._idle_status()[0]} {check(app._idle_status()[0] == 'idle', f'(3) {name}: не ожил')}")

    # (4) стоянка
    for tag, geo, park, box, start in (("a", ROBOT_GEO, (-30.0, 20.0), None, (40.0, -30.0, 640.0)),
                                       ("b", None, (0.0, 0.0), None, (60.0, -40.0, 520.0))):
        reset_geometry()
        if geo:
            set_geometry(*geo)
        print(f"\n(4{tag}) стоянка ({park[0]:+.0f}, {park[1]:+.0f}), геометрия {'робота' if geo else 'заводская'}, "
              f"старт ({start[0]:+.0f}, {start[1]:+.0f}, {start[2]:.0f})")
        app = fake_app(state(x=start[0], y=start[1], z=start[2]), tmp, park=park, box=box)
        spot = app._idle_spot()
        fire(app)
        calls = app.link.calls
        mv = moves(app)
        i_guard = next((i for i, c in enumerate(calls) if c[0] == "send" and c[1].get("floor") == RA.IDLE_GUARD), -1)
        i_rest = next((i for i, c in enumerate(calls) if c[0] == "send" and c[1].get("floor") == 100.0), -1)
        i_mv = [i for i, c in enumerate(calls) if c[0] == "move"]
        # вверх: на месте до высоты переезда (если ниже) → на высоте переезда (не ниже) до стоянки → вниз на стоянке
        k = 0
        while k < len(mv) and abs(mv[k][0] - start[0]) < 0.11 and abs(mv[k][1] - start[1]) < 0.11:
            k += 1
        up_ok = (k > 0 and abs(mv[k - 1][2] - Z_TR) < 0.11 and all(b[2] <= a[2] + 0.05 for a, b in zip(mv, mv[1:k]))
                 if start[2] > Z_TR + 1 else k == 0)
        at_spot = [i for i in range(k, len(mv)) if abs(mv[i][0] - spot["x"]) < 0.11 and abs(mv[i][1] - spot["y"]) < 0.11]
        j = at_spot[0] if at_spot else len(mv)
        travel_ok = bool(at_spot) and abs(mv[j][2] - Z_TR) < 0.11 and all(p[2] <= Z_TR + 0.11 for p in mv[k:j + 1])
        down = mv[j + 1:]
        down_ok = bool(down) and all(abs(p[0] - spot["x"]) < 0.11 and abs(p[1] - spot["y"]) < 0.11 for p in down) \
            and all(b[2] >= a[2] - 0.05 for a, b in zip(mv[j:], mv[j + 1:]))
        end_z = mv[-1][2]
        tof_end = app.link.state.tof_mm
        order_ok = 0 <= i_guard < i_mv[j + 1] if down else False
        order_ok = order_ok and i_mv[-1] < i_rest < len(calls) - 2 and calls[-2] == ("stop",) and calls[-1] == ("enable", False)
        n_en = sum(1 for c in calls if c[0] == "enable")
        bad = [p for p in mv if not app._arm_ok(*p, RA.IDLE_MAX_ARM)]
        ok = (up_ok and travel_ok and down_ok and order_ok and n_en == 1 and not bad and end_z <= FL - 100 + 0.05
              and tof_end <= RA.IDLE_TOF_MAX and not app.link.state.synced and toast_has(app, "Моторы отключены по простою"))
        print(f"  ходов {len(mv)}: вверх {up_ok}, переезд {travel_ok}, спуск {len(down)} {down_ok}; дальномер в конце {tof_end} мм "
              f"(модель: {spot['h']}), Z {end_z:.0f}; защита {RA.IDLE_GUARD:.0f} до спуска и 100 после; "
              f"stop → enable(False) последними {order_ok}; вне досягаемого {len(bad)} {check(ok, f'(4{tag}) стоянка')}")
        if tag == "b":
            print(f"    спуск остановил дальномер ≈{RA.IDLE_TOF_GOAL:.0f}: {tof_end} {check(abs(tof_end - RA.IDLE_TOF_GOAL) <= 10, '(4b) дальномер')}")
        rest = calls[i_rest][1] if i_rest >= 0 else {}
        st4 = app.link.state
        ok = rest.get("feed") == 15.0 and rest.get("ramp") == 1200 and (st4.feed, st4.ramp, st4.floor_mm) == (15.0, 1200, 100.0)
        print(f"    защита и скорость одной командой: {rest} {check(ok, '(4) скорость')}")
    reset_geometry()
    set_geometry(*ROBOT_GEO)

    # (5) коробка под стоянкой
    print("\n(5) под стоянкой коробка")
    app = fake_app(state(), tmp, park=(-30.0, 20.0), box=BOX)
    fire(app)
    mv = moves(app)
    ok = (bool(mv) and abs(mv[-1][2] - Z_TR) < 0.11 and not any(c[0] == "enable" for c in app.link.calls)
          and not any(c[0] == "send" and "floor" in c[1] for c in app.link.calls) and app.link.state.synced
          and toast_has(app, "не пол") and app._idle_status()[0] == "off")
    print(f"  ходов {len(mv)}, остался на Z {mv[-1][2] if mv else '—'}, отключений 0: «{app._idle_status()[2][:70]}…» {check(ok, '(5) коробка')}")

    # (6) СТОП и любое действие посреди спуска
    print("\n(6) отмена посреди спуска")
    for name, act, args, clr in (("СТОП", "stop", {}, False), ("любое действие (vacuum)", "vacuum", {"on": False}, False),
                                 ("действие, потом сброс отмены", "vacuum", {"on": False}, True)):
        app = fake_app(state(), tmp, park=(-30.0, 20.0))
        hits = []

        def on_move(link, app=app, act=act, args=args, hits=hits, clr=clr):
            if link.state.floor_mm == RA.IDLE_GUARD and not hits:      # первый ход вниз под защитой
                hits.append(1)
                app.handle(act, args)
                if clr:
                    app._motion_cancel.clear()     # другая команда (цикл захвата, привязка) сбросила общую отмену
        app.link.on_move = on_move
        fire(app)
        calls = app.link.calls
        floors = [c[1]["floor"] for c in calls if c[0] == "send" and "floor" in c[1]]
        ok = (hits and not any(c == ("enable", False) for c in calls) and floors == [RA.IDLE_GUARD, 100.0]
              and app._idle_status()[0] == "idle" and toast_has(app, "отменено") and app._op_name is None)
        print(f"  {name}: отключений 0, защита {floors}, снова считает {app._idle_status()[0]} {check(bool(ok), f'(6) {name}')}")

    # (7) упор на спуске
    print("\n(7) упор на спуске")
    app = fake_app(state(), tmp, park=(-30.0, 20.0), stuck_z=Z_TR + 20.0)
    fire(app)
    mv = moves(app)
    floors = [c[1]["floor"] for c in app.link.calls if c[0] == "send" and "floor" in c[1]]
    ok = (abs(mv[-1][2] - Z_TR) < 0.11 and max(p[2] for p in mv) > Z_TR + 50 and not any(c[0] == "enable" for c in app.link.calls)
          and floors == [RA.IDLE_GUARD, 100.0] and toast_has(app, "упор на спуске"))
    print(f"  ниже всего Z {max(p[2] for p in mv):.0f}, вернул на {mv[-1][2]:.0f}, защита {floors} {check(ok, '(7) упор')}")

    # (8) стоянка по умолчанию на геометрии робота
    print("\n(8) стоянка (-150, 100), геометрия робота")
    app = fake_app(state(), tmp, park=(-150.0, 100.0))
    spot = app._idle_spot()
    fire(app)
    ok = spot is not None and not spot["ok"] and not app.link.calls and toast_has(app, "не опустить")
    print(f"  модель: ({spot['x']:+.0f}, {spot['y']:+.0f}) ниже ≈{spot['h']} мм над полом не опустить "
          f"(плечи ≤ {RA.IDLE_MAX_ARM:.0f}°) → отказ, команд {len(app.link.calls)} {check(ok, '(8) не опустить')}")

    # (9) файл настроек
    print("\n(9) idle.json и cmd_idle")
    app = fake_app(state(), tmp)
    app.idle_path.write_text("{битый", encoding="utf-8")
    app._load_idle()
    d1 = app.idle_cfg == RA.IDLE_DEFAULTS
    app.idle_path.write_text(json.dumps({"on": False, "minutes": 500, "park": [-40, 30]}), encoding="utf-8")
    app._load_idle()
    d2 = app.idle_cfg == {"on": False, "minutes": 10.0, "park": [-40.0, 30.0]}
    print(f"  битый файл → по умолчанию {check(d1, '(9) битый')}; minutes 500 → по умолчанию, остальное из файла {check(d2, '(9) поле')}")
    errs = []
    for bad in ({"minutes": 1}, {"minutes": 121}, {"park": [1]}, {"park": [500, 0]}, {"park": [400, 400]}):
        try:
            app.cmd_idle(bad)
            errs.append(f"принял {bad}")
        except appmod.CommandError:
            pass
    r = app.cmd_idle({"on": True, "minutes": "15", "park": ["-20", "10,5"]})
    saved = json.loads(app.idle_path.read_text(encoding="utf-8"))
    ok = not errs and saved == {"on": True, "minutes": 15.0, "park": [-20.0, 10.5]} and r["minutes"] == 15.0 \
        and {"on", "minutes", "left_s", "phase"} <= set(r)
    print(f"  отказы на 1 / 121 мин, [1], ±500, недостижимую; сохранил {saved} {check(ok, '(9) cmd_idle ' + '; '.join(errs))}")

    # (10) команды, сбрасывающие отмену, посреди парковки
    print("\n(10) setpos / setpos_tof посреди парковки")
    for act, args in (("setpos", {"x": 0, "y": 0, "z": 600}), ("setpos_tof", {})):
        app = fake_app(state(), tmp, park=(-30.0, 20.0))
        res = []

        def on_move(link, app=app, act=act, args=args, res=res):
            if link.state.floor_mm == RA.IDLE_GUARD and not res:
                try:
                    app.handle(act, args)
                    res.append("принял")
                except appmod.CommandError as e:
                    res.append(str(e))
        app.link.on_move = on_move
        fire(app)
        ok = (res and "Идёт отключение по простою" in res[0] and not any(c == ("enable", False) for c in app.link.calls)
              and app._op_name is None and toast_has(app, "отменено") and app.link.state.floor_mm == 100.0)
        print(f"  {act}: «{res[0] if res else '—'}», отключений 0 {check(bool(ok), f'(10) {act}')}")

    # (11) авто-режим / цикл захвата в обход пульта посреди спуска
    print("\n(11) последняя проверка перед отключением")
    for name, setter in (("авто-режим", lambda a: setattr(a.auto_cfg, "mode", "move")),
                         ("цикл захвата", lambda a: setattr(a, "picker", SimpleNamespace(
                             is_busy=lambda: True, state="run", cycles_done=0, abort=lambda *_: None)))):
        app = fake_app(state(), tmp, park=(-30.0, 20.0))
        hits = []

        def on_move(link, app=app, hits=hits, setter=setter):
            if link.state.floor_mm == RA.IDLE_GUARD and not hits:
                hits.append(1)
                setter(app)
        app.link.on_move = on_move
        fire(app)
        ok = hits and not any(c == ("enable", False) for c in app.link.calls) and not any(c == ("stop",) for c in app.link.calls) \
            and app.link.state.floor_mm == 100.0 and toast_has(app, "отменено")
        print(f"  {name}: stop и отключения нет, защита {app.link.state.floor_mm:.0f} {check(bool(ok), f'(11) {name}')}")

    # (12) упор платы на спуске
    print("\n(12) упор платы на спуске")
    for name, busy in (("BUSY_STALL на 2 возврата", 2), ("плата не приняла возврат", 99)):
        app = fake_app(state(), tmp, park=(-30.0, 20.0))
        hits = []

        def on_move(link, app=app, hits=hits, busy=busy):
            if link.state.floor_mm == RA.IDLE_GUARD and not hits:
                hits.append(1)
                st = link.state
                st.stalls, st.synced, st.moving, st.queue = st.stalls + 1, False, False, 0
                st.last_stall = "упор (ток), мотор 2, ошибка вала 4.0°"
                link.last_error, link.fail_wait, link.busy = "STALL", True, busy
                app._abort_automation("упор")              # как _on_msg на event stall
        app.link.on_move = on_move
        t0 = time.monotonic()
        fire(app)
        dt = time.monotonic() - t0
        calls = app.link.calls
        rest = [c[1] for c in calls if c[0] == "send" and c[1].get("floor") == 100.0]
        st = app.link.state
        crit = [t for k, t in app.toasts if k == "crit"]
        common = (hits and not any(c[0] == "enable" for c in calls) and any("упор при парковке" in t for t in crit)
                  and not toast_has(app, "отменено") and app._idle_status()[0] == "off"
                  and "упор при парковке" in app._idle_blocked and app._op_name is None)
        if busy < 8:
            ok = common and len(rest) == busy + 1 and (st.floor_mm, st.feed, st.ramp) == (100.0, 15.0, 1200) \
                and all(r.get("feed") == 15.0 and r.get("ramp") == 1200 for r in rest)
            print(f"  {name}: возвратов {len(rest)}, защита {st.floor_mm:.0f}, подача {st.feed:g}/{st.ramp}, "
                  f"«{app._idle_blocked[:40]}…» {check(bool(ok), f'(12) {name}')}")
        else:
            ok = common and len(rest) == 8 and st.floor_mm == RA.IDLE_GUARD and any("верните вручную" in t for t in crit) \
                and any(k == "er" and "плата не приняла возврат" in t for k, t in app.logs)
            print(f"  {name}: попыток {len(rest)} за {dt:.1f} с, тревога «{next((t for t in crit if 'вручную' in t), '—')}» "
                  f"{check(bool(ok), f'(12) {name}')}")

    reset_geometry()
    tmp_dir.cleanup()
    print("\nИТОГ: " + ("всё сошлось" if not FAILS else "не сошлось — " + "; ".join(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
