"""
Самопроверка «поза сама» (robot_control/pose_keeper.py и RobotApp._pose_*) без робота: порт не
открывается, камеры не запускаются — связь через симулятор DeltaLink, события платы подставляются.

Решение (pose_keeper.decide) на случаях 2026-10-07/08:
 (1) после упора: энкодеры, камера A и дальномер сходятся → поза по энкодерам
 (2) неверный SetPos (0,0,700): плата и энкодеры думают (-230,98,570), дальномер 490 → без камеры — мини-калибровка,
     с камерой (-323,161) — поза по камере и дальномеру (Z 400, под датчиком пол)
 (3) после перезагрузки опора не проверена: без камеры — мини-калибровка; камера сошлась — энкодеры
 (4) камера спорит, дальномер за энкодеры (опора цела) — позу не трогать, предупредить
 (5) у края коробки дальномер врёт, высоту подтвердили метки — энкодеры; метки против — камера + дальномер
 (6) лоток под датчиком у точки сброса — позу не трогать
 (7) ручной SetPos (0,0,700) против дальномера 490 и с ошибкой на высоту коробки — расхождение
Пульт (RobotApp на симуляторе):
 (7) упор → stall_done → поза сама, без SetPos по полям, синхронизация есть
 (8) перезагрузка платы без восстановления → мини-калибровка, синхронизации нет
 (9) SetPos по полям против дальномера — отказ; force — принят
(10) СТОП → поза сама; отпустить моторы → «released», включить → поза сама

  python3 tools/pose_check.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from robot_control import pose_keeper as pk  # noqa: E402
from robot_control.delta_kinematics import set_geometry  # noqa: E402

FAILS: list = []


def check(ok: bool, what: str) -> None:
    print(("  ок      " if ok else "  ОШИБКА  ") + what)
    if not ok:
        FAILS.append(what)


def M(**kw):
    kw.setdefault("floor", 890.0)
    kw.setdefault("box_h", 110.0)
    return pk.Measures(**kw)


def C(n, by_h, h_free=None):
    """Метки камеры A: by_h — высота меток над полом → (невязка px, x, y)."""
    return pk.Cam(n=n, by_h={float(k): v for k, v in by_h.items()}, h_free=h_free)


def decide_cases() -> None:
    print("решение:")
    # (1) после упора: z 570 → метки на 320 над полом; дальномер 209 — крышка
    d = pk.decide(M(enc=(-42.0, -90.0, 570.0), enc_trusted=True, tof=209.0,
                    cam=C(3, {320: (2.1, -41.0, -88.0), 209: (9.0, -30.0, -80.0)}, h_free=318.0)))
    check(d.pose == (-42.0, -90.0, 570.0) and d.src == "энкодеры", f"(1) упор: {d.src} {d.pose}")

    # (2) неверный SetPos (0,0,700): плата и энкодеры думают (-230,98,570), на деле (-323,161,400), под датчиком пол
    wrong = (-230.0, 98.0, 570.0)
    d = pk.decide(M(enc=wrong, enc_trusted=True, tof=490.0))
    check(d.pose is None, f"(2) неверный SetPos без камеры — мини-калибровка: {d.why}")
    d = pk.decide(M(enc=wrong, enc_trusted=True, tof=490.0,
                    cam=C(2, {320: (24.0, -250.0, 110.0), 490: (2.0, -323.0, 161.0), 600: (11.0, -340.0, 170.0)})))
    check(d.pose is not None and abs(d.pose[2] - 400.0) < 0.5 and d.src.startswith("камера"),
          f"(2) неверный SetPos с камерой: {d.src} {d.pose}")

    # (3) загрузка: опора не проверена
    d = pk.decide(M(enc=(10.0, 20.0, 600.0), enc_trusted=False, tof=180.0))
    check(d.pose is None, f"(3) загрузка без камеры — мини-калибровка: {d.why}")
    d = pk.decide(M(enc=(10.0, 20.0, 600.0), enc_trusted=False, tof=180.0,
                    cam=C(3, {290: (2.5, 12.0, 18.0), 180: (7.0, 5.0, 10.0)}, h_free=288.0)))
    check(d.src == "энкодеры" and d.pose == (10.0, 20.0, 600.0), f"(3) загрузка, камера сошлась: {d.src}")
    d = pk.decide(M(enc=(10.0, 20.0, 600.0), enc_trusted=False, tof=180.0,
                    cam=C(2, {290: (2.5, 26.0, 4.0), 180: (6.0, 20.0, 0.0)})))
    check(d.pose is None, f"(3) загрузка: камера спорит по XY, дальномер за энкодеры — не выдумывать: {d.why}")

    # (4) камера спорит, дальномер за энкодеры, опора цела — позу не трогать
    d = pk.decide(M(enc=(-230.0, 98.0, 570.0), enc_trusted=True, tof=312.0, board=(-230.0, 98.0, 570.0),
                    cam=C(2, {320: (3.0, -243.0, 88.0), 312: (3.1, -243.0, 88.0), 422: (5.0, -250.0, 80.0)})))
    check(d.keep and "камера" in d.why, f"(4) камера спорит: оставить — {d.why}")

    # (5) край коробки: дальномер 215 — смесь пола и крышки (ждали 290/180)
    edge = dict(enc=(100.0, 0.0, 600.0), enc_trusted=True, tof=215.0, board=(100.0, 0.0, 600.0))
    d = pk.decide(M(**edge, cam=C(3, {290: (2.0, 100.5, 0.3), 215: (6.0, 98.0, 0.0), 325: (5.0, 101.0, 0.0)}, h_free=292.0)))
    check(d.src == "энкодеры" and d.keep, f"(5) край, метки за высоту энкодеров: {d.src}, keep={d.keep}")
    d = pk.decide(M(**edge, cam=C(2, {290: (1.2, 100.5, 0.3), 215: (1.4, 99.0, 0.0), 325: (1.5, 101.0, 0.0)})))
    check(d.src == "энкодеры" and d.keep and d.tof_odd,
          f"(5) край, 2 метки, высоту не различить, опора цела — позу не трогать: {d.src} keep={d.keep}")
    d = pk.decide(M(**dict(edge, enc_trusted=False),
                    cam=C(2, {290: (1.2, 100.5, 0.3), 215: (1.4, 99.0, 0.0), 325: (1.5, 101.0, 0.0)})))
    check(d.pose is None, f"(5) то же без проверенной опоры — не подменять Z дальномером: {d.why}")

    # (6) лоток под датчиком у точки сброса: дальномер 230, ни пол, ни крышка; метки за энкодеры
    d = pk.decide(M(enc=(0.0, 0.0, 600.0), enc_trusted=True, tof=230.0, board=(0.0, 0.0, 600.0),
                    cam=C(2, {290: (1.0, 0.5, 0.3), 230: (4.0, 0.0, 0.0), 340: (3.5, 1.0, 0.0)})))
    check(d.keep and d.src == "энкодеры", f"(6) лоток под датчиком: позу не трогать — {d.why}")

    # (7) ручной SetPos
    bad = pk.check_declared(0.0, 0.0, 700.0, M(tof=490.0))
    check(bool(bad) and "дальномер" in bad[0], f"(7) SetPos (0,0,700) при просвете 490: {bad}")
    check(not pk.check_declared(0.0, 0.0, 400.0, M(tof=490.0)), "(7) SetPos (0,0,400) при просвете 490 — сходится")
    # ошибка ровно на высоту коробки: у сброса под датчиком пол (320), объявили z 460 (метки на 430 = 320 + 110)
    bad = pk.check_declared(130.0, -180.0, 460.0, M(tof=320.0, cam=C(2, {430: (29.0, 140.0, -170.0), 320: (1.8, 130.0, -180.0)})))
    check(bool(bad) and "метки" in " ".join(bad), f"(7) ошибка на высоту коробки: {bad}")


def board(link, msg: dict) -> None:
    """Сообщение «от платы» — тем же путём, что строка из порта (с колбэками пульта)."""
    link._handle_line(json.dumps(msg, ensure_ascii=False))


def wait(cond, t=8.0):
    t_end = time.time() + t
    while time.time() < t_end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def app_cases() -> None:
    print("пульт на симуляторе:")
    import app as appmod
    app = appmod.RobotApp()
    app.vision_cfg["cams"] = []                      # камеры не открывать
    app.cmd_connect({"simulate": True})
    set_geometry(186.8, 28.8, 300.0, 510.0)
    link, st = app.link, app.link.state
    link.setpos(10.0, 20.0, 600.0, wait=2.0)
    check(wait(lambda: st.synced), "SetPos симулятора — есть синхронизация")
    time.sleep(0.3)

    # (7) упор: плата сбрасывает синхронизацию, после отвода — поза сама
    board(link, {"event": "stall", "why": "settle", "motor": 1, "shaft_err_deg": 26.9, "retract_deg": 3.0})
    check(not st.synced, "(7) упор сбросил синхронизацию")
    board(link, {"event": "stall_done", "count": 1, "enc": [0, 0, 0], "err": [0, 0, 0],
                         "ang": list(app.auto.kinematics.angles_raw(10.0, 20.0, 600.0)), "synced": False})
    ok = wait(lambda: st.synced and app.pose_state.get("phase") == "ok", 10.0)
    check(ok, f"(7) поза сама после упора: {app.pose_state}")
    check(any("SetPos в измеренной точке" in r["text"] for r in app.log),
          "(7) прошивка < 3.8: поза — SetPos в измеренной точке, не по полям")

    # (8) перезагрузка без восстановления: опора не проверена, камеры нет → мини-калибровка
    link.connected_at = time.time() - 60
    board(link, {"status": "ready", "synced": False, "restored": "moved", "fw": "3.7.2-esp32"})
    ok = wait(lambda: app.pose_state.get("phase") == "need_cal", 12.0)
    check(ok and not st.synced, f"(8) перезагрузка → мини-калибровка: {app.pose_state.get('phase')}")

    # (9) ручной SetPos против дальномера
    st.floor_level, st.tof_ok, st.tof_mm = 890.0, True, 490
    try:
        app.cmd_setpos({"x": 0, "y": 0, "z": 700})
        check(False, "(9) SetPos (0,0,700) при просвете 490 — должен быть отказ")
    except appmod.CommandError as e:
        check("не сходится с датчиками" in str(e), f"(9) отказ: {str(e)[:90]}…")
    app.cmd_setpos({"x": 0, "y": 0, "z": 700, "force": True})
    check(wait(lambda: st.synced), "(9) force — принят")
    st.tof_ok, st.floor_level = False, 0.0

    # (10) СТОП → поза сама
    time.sleep(0.5)
    app.cmd_stop({})
    board(link, {"status": "stopped"})
    ok = wait(lambda: st.synced and app.pose_state.get("phase") == "ok", 10.0)
    check(ok, f"(10) СТОП → поза сама: {app.pose_state}")
    app.cmd_enable({"on": False})
    check(app.pose_state.get("phase") == "released", "(10) моторы отпущены → ждём включения")
    st.motors_held = False
    time.sleep(0.2)
    st.motors_held = True
    app.cmd_enable({"on": True})
    ok = wait(lambda: st.synced and app.pose_state.get("phase") == "ok", 10.0)
    check(ok, f"(10) моторы включены → поза сама: {app.pose_state}")

    # (11) прошивка 3.8: поза по энкодерам — adopt (энкодеры драйверов не трогаются)
    sent = []
    orig_send = link.send
    link.send = lambda payload, with_id=True: (sent.append(payload.get("type")), orig_send(payload, with_id))[1]
    st.firmware = "3.8.0-esp32"
    app.cmd_stop({})
    ok = wait(lambda: st.synced and app.pose_state.get("phase") == "ok", 10.0)
    check(ok and "adopt" in sent and "setpos" not in sent, f"(11) 3.8: adopt, без setpos — {sent}")

    # (12) 3.8 отвечает NO_REF: позу по энкодерам не принимаем через setpos, меряем заново → камеры нет — мини-калибровка
    sent.clear()
    link.adopt = lambda x, y, z, tol_deg=0.6: board(link, {"error": "NO_REF"})
    app.cmd_stop({})
    ok = wait(lambda: app.pose_state.get("phase") == "need_cal", 12.0)
    check(ok and "setpos" not in sent and not st.synced, f"(12) NO_REF → мини-калибровка без setpos: {app.pose_state.get('phase')} {sent}")
    del link.adopt

    # (13) калибровка редуктора: джог → СТОП → позу сами не трогаем; «Сбросить» → определить
    app._enc_ref_ok, st.enc_ref = True, None
    link.setpos(0.0, 0.0, 700.0, wait=2.0)
    wait(lambda: st.synced)
    time.sleep(1.2)
    sent.clear()
    app.cmd_cal_jog({"steps": 50, "motor": 0})
    app.cmd_stop({})
    time.sleep(2.0)
    check(app.pose_state.get("phase") == "calibration" and "setpos" not in sent and "adopt" not in sent,
          f"(13) калибровка: поза не трогается — {app.pose_state.get('phase')} {sent}")
    app.cmd_cal_reset({})
    ok = wait(lambda: st.synced and app.pose_state.get("phase") == "ok", 10.0)
    check(ok, f"(13) после «Сбросить» — поза сама: {app.pose_state.get('phase')}")
    link.send = orig_send

    # (14) отключение посреди ожидания — не застревает в «определяю»
    app.cmd_stop({})
    app.cmd_disconnect({})
    check(app.pose_state.get("phase") == "unknown", f"(14) отключились — {app.pose_state.get('phase')}")
    app._bg_stop.set()


if __name__ == "__main__":
    set_geometry(186.8, 28.8, 300.0, 510.0)
    decide_cases()
    app_cases()
    print("\nИТОГ:", "всё сходится" if not FAILS else f"{len(FAILS)} ошибок")
    sys.exit(1 if FAILS else 0)
