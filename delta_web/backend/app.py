"""
app.py — ядро веб-варианта пульта: одно состояние робота, команды, события.

Всё, что делает интерфейс, проходит через RobotApp:
    handle(action, args)  — команда из браузера → бэкенд (DeltaLink, зрение, калибровка)
    snapshot()            — полное состояние для первой отрисовки
    subscribe()           — очередь событий для одного SSE-клиента

Ни одна команда не блокирует поток HTTP дольше нескольких миллисекунд:
подключение к плате, загрузка модели и калибровка идут в фоновых потоках,
а результат приходит событием. Именно этого не хватало Tk-приложению.
"""

from __future__ import annotations

import collections
from pathlib import Path
import json
import dataclasses
import queue
import threading
import time
from typing import Any, Callable, Optional

import cv2

from robot_control.delta_link import DeltaLink, find_arduino, is_system_port, list_serial_ports
from robot_control.pick_machine import AutoConfig, AutoController, PickConfig, PickMachine
from robot_control.calibration import CalPoint, ZCalibration
from robot_control.cam_calib import CamCalibration, CamPoint
from computer_vision.vision_engine import HudInfo, VisionConfig, VisionEngine, available_models
from computer_vision.compute_device import detect_devices

VISION_EVENT_PERIOD = 0.10      # с — как часто слать детекции в браузер
JPEG_QUALITY = 78
FOLLOW_PERIOD = 0.5             # с — опрос энкодеров в режиме «следить»

# Коробка «максимум по геометрии» — как в прошивке по умолчанию
MAX_LIMITS = dict(x_limit=350, y_limit=350, z_min=450, z_max=1000, z_home=700)


class CommandError(ValueError):
    """Ошибка, которую надо показать человеку как есть."""


class RobotApp:
    def __init__(self) -> None:
        self.link = DeltaLink(on_line=self._on_line, on_message=self._on_msg,
                              on_state=lambda st: self._emit_state())
        self.link.on_drivers = self._on_drivers

        self.pick_cfg = PickConfig()
        self.picker = PickMachine(self.link, self.pick_cfg)
        self.auto_cfg = AutoConfig()
        self.auto = AutoController(self.link, self.picker, self.auto_cfg)
        self.cal = ZCalibration(self.auto.kinematics)
        # привязка камеры к роботу — переживает перезапуск
        self.cam_cal_path = Path(__file__).resolve().parent.parent / "camera_robot.json"
        self.cam_cal = CamCalibration.load(self.cam_cal_path)

        self._clients: list[queue.Queue] = []
        self._clients_lock = threading.Lock()
        self.log: collections.deque = collections.deque(maxlen=600)
        self.errors: collections.deque = collections.deque(maxlen=20)

        # зрение
        self.engine: Optional[VisionEngine] = None
        self._cv_thread: Optional[threading.Thread] = None
        self._cv_stop = threading.Event()
        self._cv_commands: queue.Queue = queue.Queue()
        self._frame_lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._dets: list = []
        self._fps = 0.0
        self._last_vision_emit = 0.0
        self.vision_cfg: dict[str, Any] = {"camera": 0, "model": "medium", "conf": 0.40,
                                           "cam_h": 400.0, "device": "auto", "demo": False}
        self.vision_starting = False
        self.vision_error: Optional[str] = None

        # калибровка / диагностика
        self._drv_wait: Optional[str] = None
        self.drivers: dict = {}
        self._cal_pending_z: Optional[float] = None
        self.cal_quick_gear: Optional[float] = None
        self.follow = False
        self._follow_thread = threading.Thread(target=self._follow_loop, daemon=True)
        self._follow_thread.start()
        # авто-принятие позы: плечи сдвинули рукой при отпущенных моторах
        self._adopt_timer: Optional[threading.Timer] = None

        self.connecting = False
        self._state_emit_ts = 0.0
        self._state_timer: Optional[threading.Timer] = None

    # ══════════════════════════════════════════════════════ события
    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=800)
        with self._clients_lock:
            self._clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._clients_lock:
            if q in self._clients:
                self._clients.remove(q)

    def emit(self, kind: str, data: Any = None) -> None:
        with self._clients_lock:
            clients = list(self._clients)
        for q in clients:
            try:
                q.put_nowait((kind, data))
            except queue.Full:
                pass                      # клиент не успевает — старое ему не нужно

    def toast(self, text: str, kind: str = "") -> None:
        self.emit("toast", {"text": text, "kind": kind})

    def _log(self, kind: str, text: str) -> None:
        rec = {"t": time.strftime("%H:%M:%S"), "k": kind, "text": text}
        self.log.append(rec)
        if kind == "er":
            self.errors.append(rec)
        self.emit("line", rec)

    def _on_line(self, direction: str, text: str) -> None:
        self._log({"TX": "tx", "RX": "rx"}.get(direction, "ap"), text)

    def _on_msg(self, msg: dict) -> None:
        if "error" in msg:
            self._log("er", f"Плата: {msg['error']}" + (f" (id {msg['id']})" if "id" in msg else ""))
            if msg["error"] == "NEED_SETPOS":
                self.toast("Плата ждёт SetPos — координатные команды отклоняются", "warn")
            elif msg["error"] == "BAD_LIMITS":
                self.toast("Плата не приняла границы: X/Y 1…1500, каждая Z-граница 50…2500, угол мин < макс", "crit")
        if msg.get("warn") == "POSITION_ERROR":
            text = self.link.state.last_position_warning
            after = msg.get("after_fix")
            if after:
                self._log("er", f"Позиционирование: не подогнал за {after} прох. — " + text)
                self.toast(f"Не удалось подогнать за {after} прох. — {text}. Проверь ток и защиту драйвера", "crit")
            else:
                self._log("er", "Позиционирование: " + text)
                self.toast("Ошибка позиционирования — " + text, "crit")
        event = msg.get("event")
        if event == "fix":
            errs = " / ".join(f"{float(e):+.1f}" for e in msg.get("err", []))
            self._log("ap", f"Подгон, проход {msg.get('pass')}: промах {errs} имп")
        elif event == "done" and msg.get("fix"):
            self._log("ap", f"Подогнано за {msg['fix']} прох., промах {' / '.join(f'{float(e):+.1f}' for e in msg.get('err', []))} имп")
        elif event == "enc":
            self._on_enc_live()
        status = msg.get("status")
        if status in ("limits_ok", "config_saved") and self._cal_pending_z is not None:
            z = self._cal_pending_z
            self._cal_pending_z = None
            self.link.setpos(0.0, 0.0, z, wait=0)
            self.toast(f"Калибровка записана в плату, SetPos на z={z:.1f}", "ok")
            self.emit("cal", self._cal_json())
        if status in ("raw_moving", "test_done", "stopped"):
            self.toast("Синхронизация сброшена — нужен SetPos", "warn")
        if status == "verify":
            if self.link.state.synced:
                self.emit("verify", {"ok": bool(msg.get("ok"))})
            else:
                # До SetPos плата не знает нулевое смещение плеч — сравнивать не с чем.
                self.toast("Энкодеры прочитаны. Сравнение с заданием — после SetPos", "")
        if msg.get("event") == "done" and self.follow:
            self.link.request_drivers()
        self.emit("msg", msg)

    # ---------- поза по энкодерам
    def _adopt_pose(self, why: str) -> dict:
        """Принять факт с энкодеров как текущую позицию (SetPos без движения)."""
        st = self.link.state
        if not st.actual_xyz:
            raise CommandError("Нет данных с энкодеров — нажми «Проверить сейчас»")
        x, y, z = st.actual_xyz
        self.auto.kinematics.update_limits(st)
        code = self.auto.kinematics.check(x, y, z)
        if code:
            raise CommandError(f"Факт ({x:.0f}, {y:.0f}, {z:.0f}) вне зоны — принять нельзя ({code})")
        self.link.setpos(x, y, z, wait=0)
        self._log("ap", f"{why}: позиция принята по энкодерам → {x:.1f} · {y:.1f} · {z:.1f}")
        self.toast(f"Позиция принята по энкодерам: {x:.0f} · {y:.0f} · {z:.0f}", "ok")
        self._emit_state()
        return {"x": x, "y": y, "z": z}

    def _adopt_wanted(self) -> bool:
        st = self.link.state
        return (st.autofix and self.link.connected and st.synced and not st.moving and st.queue == 0
                and not st.motors_held and self.picker.state == "idle"
                and any(abs(e) > st.err_limit_pulses for e in st.enc_err_pulses))

    def _on_enc_live(self) -> None:
        """Плата прислала энкодеры из покоя. Моторы отпущены и плечи ушли от задания —
        через секунду без изменений принимаем новую позу (авто-подгон)."""
        if self._adopt_timer is not None:
            self._adopt_timer.cancel()
            self._adopt_timer = None
        if not self._adopt_wanted():
            return
        self._adopt_timer = threading.Timer(1.0, self._adopt_if_still)
        self._adopt_timer.daemon = True
        self._adopt_timer.start()

    def _adopt_if_still(self) -> None:
        self._adopt_timer = None
        if not self._adopt_wanted():
            return
        try:
            self._adopt_pose("Плечи сдвинули рукой")
        except CommandError as e:
            self._log("wa", f"Поза по энкодерам не принята: {e}")

    def _on_drivers(self, drivers: dict) -> None:
        self.drivers = drivers
        self.emit("drivers", drivers)
        which = self._drv_wait
        self._drv_wait = None
        if which:
            try:
                pulses = tuple(int(drivers[m]["pulses"]) for m in (1, 2, 3))
                enc = tuple(int(drivers[m].get("encoder", 0)) for m in (1, 2, 3))
            except (KeyError, TypeError, ValueError):
                self.toast("Драйверы ответили не полностью — повтори", "crit")
                return
            point = CalPoint(pulses, enc)
            if which == "top":
                self.cal.top = point
            else:
                self.cal.bottom = point
            self.toast(("Верх" if which == "top" else "Низ") + " запомнен", "ok")
            self.emit("cal", self._cal_json())

    def _emit_state(self) -> None:
        """Состояние меняется на каждую строку от платы — сглаживаем до 20 Гц."""
        now = time.time()
        if now - self._state_emit_ts >= 0.05:
            self._state_emit_ts = now
            self.emit("state", self._state_json())
        elif self._state_timer is None:
            def later():
                self._state_timer = None
                self._state_emit_ts = time.time()
                self.emit("state", self._state_json())
            self._state_timer = threading.Timer(0.06, later)
            self._state_timer.daemon = True
            self._state_timer.start()

    # ══════════════════════════════════════════════════════ снимки
    def _state_json(self) -> dict:
        st = dataclasses.asdict(self.link.state)
        st.update(connected=self.link.connected, port=self.link.port,
                  simulated=self.link.simulated, connecting=self.connecting,
                  ready=self.link.ready.is_set(), pick_state=self.picker.state,
                  auto_mode=self.auto_cfg.mode, sent=self.auto.sent_count,
                  cycles=self.picker.cycles_done, follow=self.follow)
        return st

    def ports(self) -> list[dict]:
        board = find_arduino()
        return [{"device": d, "desc": desc, "board": d == board, "system": is_system_port(d)}
                for d, desc in list_serial_ports()]

    def _det_why(self, d) -> str:
        """Почему авто-режим не возьмёт это печенье (пусто = возьмёт)."""
        cfg = self.auto_cfg
        if d.conf < cfg.min_conf:
            return f"conf {d.conf:.2f} < {cfg.min_conf:.2f}"
        if abs(d.x_mm) > cfg.xy_limit_mm or abs(d.y_mm) > cfg.xy_limit_mm:
            return f"вне предела XY ±{cfg.xy_limit_mm:.0f}"
        self.auto.kinematics.update_limits(self.link.state)
        if not self.auto.kinematics.is_reachable(d.x_mm, d.y_mm, self.pick_cfg.z_approach):
            return f"плечи не достают на Z подлёта {self.pick_cfg.z_approach:.0f}"
        if cfg.mode == "pick" and not self.auto.kinematics.is_reachable(d.x_mm, d.y_mm, self.pick_cfg.z_pick):
            return f"плечи не достают на Z захвата {self.pick_cfg.z_pick:.0f}"
        return ""

    def _dets_json(self) -> list[dict]:
        out = []
        for d in self._dets:
            why = self._det_why(d)
            out.append({"id": d.id, "x": d.x_mm, "y": d.y_mm, "xr": d.x_raw, "yr": d.y_raw, "vx": d.vx, "vy": d.vy,
                        "speed": d.speed, "conf": round(d.conf, 2), "ok": not why, "why": why})
        return out

    def _vision_json(self) -> dict:
        eng = self.engine
        return {"on": self._cv_alive(), "starting": self.vision_starting, "error": self.vision_error,
                "cfg": self.vision_cfg,
                "device_label": eng.device_label if eng else "", "device_key": eng.device_key if eng else self.vision_cfg["device"],
                "infer_ms": round(eng.inference_ms, 1) if eng else 0.0, "fps": round(self._fps, 1),
                "total": eng.tracker.total if eng else 0, "dets": self._dets_json(),
                "cal": self.cam_cal.describe(),
                "devices": [dataclasses.asdict(d) for d in detect_devices()],
                "models": list(available_models())}

    def _cal_json(self) -> dict:
        res = self.cal.result
        enc = None
        try:
            enc = [int(self.drivers[m]["encoder"]) for m in (1, 2, 3)] if self.drivers else None
        except (KeyError, TypeError, ValueError):
            enc = None
        z_now = self.cal.z_at_encoder(tuple(enc)) if (enc and res and res.ok) else None
        return {
            "top": dataclasses.asdict(self.cal.top) if self.cal.top else None,
            "bottom": dataclasses.asdict(self.cal.bottom) if self.cal.bottom else None,
            "result": dataclasses.asdict(res) if res else None,
            "z_now": z_now, "quick_gear": self.cal_quick_gear,
        }

    def snapshot(self) -> dict:
        return {
            "state": self._state_json(), "ports": self.ports(),
            "vision": self._vision_json(),
            "auto": {"xy_limit": self.auto_cfg.xy_limit_mm, "min_conf": self.auto_cfg.min_conf},
            "pick": dataclasses.asdict(self.pick_cfg),
            "cal": self._cal_json(), "drivers": self.drivers,
            "log": list(self.log)[-250:], "errors": list(self.errors),
        }

    # ══════════════════════════════════════════════════════ команды
    def handle(self, action: str, args: dict) -> dict:
        fn: Optional[Callable[[dict], dict]] = getattr(self, "cmd_" + action, None)
        if fn is None:
            raise CommandError(f"Неизвестное действие: {action}")
        return fn(args or {}) or {}

    # ---------- helpers
    def _num(self, args: dict, key: str, default: Optional[float] = None) -> float:
        val = args.get(key, default)
        if val is None or val == "":
            raise CommandError(f"Не задано поле «{key}»")
        try:
            return float(str(val).replace(",", "."))
        except ValueError:
            raise CommandError(f"Некорректное число в поле «{key}»: {val}")

    def _require_connected(self) -> None:
        if not self.link.connected:
            raise CommandError("Нет подключения — нажми «Подключить»")

    def _require_synced(self) -> None:
        self._require_connected()
        if not self.link.state.synced:
            raise CommandError("Нет синхронизации — нажми SetPos. Её сбрасывают СТОП, raw jog, тест моторов и переподключение")

    def _zrange(self) -> tuple:
        """Зона по Z как (верх, низ) независимо от того, в каком порядке её ввели."""
        st = self.link.state
        return (min(st.z_min, st.z_max), max(st.z_min, st.z_max))

    def _check_point(self, x: float, y: float, z: float) -> None:
        st = self.link.state
        self.auto.kinematics.update_limits(st)
        code = self.auto.kinematics.check(x, y, z)
        if code is None:
            return
        if code == "Z_OUT_OF_RANGE":
            lo, hi = self._zrange()
            raise CommandError(f"Z = {z:g} вне зоны {lo:.0f}…{hi:.0f} (меньше Z = выше)")
        if code == "XY_OUT_OF_RANGE":
            raise CommandError(f"X/Y = {x:g}/{y:g} вне зоны ±{st.x_limit:.0f}/±{st.y_limit:.0f}")
        if code == "ANGLE_OUT_OF_RANGE":
            ang = self.auto.kinematics.angles_raw(x, y, z)
            angs = " / ".join(f"{a:.0f}°" for a in ang) if ang else "?"
            raise CommandError(f"Точка ({x:g}, {y:g}, {z:g}) внутри коробки, но плечи там были бы {angs} "
                               f"при пределе {st.angle_min:.0f}…{st.angle_max:.0f}° (Настройки → угол мин/макс). "
                               f"Коробка X/Y/Z — грубый фильтр, настоящий предел — углы плеч")
        raise CommandError(f"Точка ({x:g}, {y:g}, {z:g}) недостижима: {code}")

    # ---------- подключение
    def cmd_ports(self, a: dict) -> dict:
        return {"ports": self.ports()}

    def cmd_connect(self, a: dict) -> dict:
        if self.link.connected:
            raise CommandError("Уже подключено")
        if a.get("simulate"):
            self.link.connect_simulated()
            self.emit("connected", {"ok": True, "port": "SIMULATOR"})
            self._emit_state()
            return {"ok": True}
        port = a.get("port") or find_arduino()
        if not port:
            raise CommandError("Плата не найдена среди портов — подключи её или включи симулятор")
        self.connecting = True
        self._emit_state()

        def worker():
            ok = self.link.connect(port)
            self.connecting = False
            self.emit("connected", {"ok": ok, "port": port})
            self._emit_state()
            if ok:
                self.link.status()     # плата скажет, есть ли у неё SetPos, поза и очередь
            if ok and not self.link.simulated:
                time.sleep(3.0)
                if self.link.connected and self.link.rx_count == 0:
                    board = find_arduino()
                    self.toast(f"Порт {port} открыт, но плата молчит — похоже, не тот порт"
                               + (f" (плата: {board})" if board and board != port else ""), "crit")
        threading.Thread(target=worker, daemon=True).start()
        return {"pending": True}

    def cmd_disconnect(self, a: dict) -> dict:
        self._stop_vision_auto()
        self.link.disconnect()
        self._emit_state()
        return {}

    # ---------- движение
    def cmd_setpos(self, a: dict) -> dict:
        self._require_connected()
        x, y, z = self._num(a, "x", 0), self._num(a, "y", 0), self._num(a, "z", self.link.state.z_home)
        self._check_point(x, y, z)
        self.link.setpos(x, y, z, wait=0)
        return {}

    def cmd_move(self, a: dict) -> dict:
        self._require_synced()
        x, y, z = self._num(a, "x"), self._num(a, "y"), self._num(a, "z")
        self._check_point(x, y, z)
        return {"id": self.link.move(x, y, z)}

    def cmd_nudge(self, a: dict) -> dict:
        self._require_synced()
        st = self.link.state
        dx, dy, dz = self._num(a, "dx", 0), self._num(a, "dy", 0), self._num(a, "dz", 0)
        self._check_point(st.x + dx, st.y + dy, st.z + dz)
        return {"id": self.link.nudge(dx, dy, dz)}

    def cmd_home(self, a: dict) -> dict:
        self._require_synced()
        return {"id": self.link.home()}

    def cmd_stop(self, a: dict) -> dict:
        self.auto_cfg.mode = "off"
        self.picker.abort()
        if self.link.connected:
            self.link.stop()
        self._log("wa", "СТОП: очередь очищена, авто-режим выключен")
        self._emit_state()
        return {}

    def cmd_clear(self, a: dict) -> dict:
        self._require_connected()
        self.link.clear_queue()
        return {}

    def cmd_grip(self, a: dict) -> dict:
        self._require_connected()
        if "angle" in a:
            self.link.grip(angle=self._num(a, "angle"))
        else:
            self.link.grip(close=bool(a.get("close", True)))
        return {}

    def cmd_vacuum(self, a: dict) -> dict:
        self._require_connected()
        self.link.vacuum(bool(a.get("on")))
        return {}

    def cmd_speed(self, a: dict) -> dict:
        """value — потолок по валу (об/мин), feed — скорость платформы (мм/с)."""
        self._require_connected()
        rpm = self._num(a, "value") if a.get("value") not in (None, "") else None
        feed = self._num(a, "feed") if a.get("feed") not in (None, "") else None
        ramp = int(self._num(a, "ramp")) if a.get("ramp") not in (None, "") else None
        if rpm is None and feed is None and ramp is None:
            raise CommandError("Задай скорость платформы (мм/с), разгон (мс) или потолок по валу (об/мин)")
        if ramp is not None and not 0 <= ramp <= 2000:
            raise CommandError("Разгон: 0…2000 мс")
        if rpm is not None and not 10 <= rpm <= 3000:
            raise CommandError("Потолок по валу: 10…3000 об/мин")
        if feed is not None and not 1 <= feed <= 3000:
            raise CommandError("Скорость платформы: 1…3000 мм/с")
        self.link.speed(rpm, feed, save=bool(a.get("save")), ramp=ramp)
        return {}

    def cmd_adopt(self, a: dict) -> dict:
        """Принять факт с энкодеров как позицию — после ручного сдвига или срыва."""
        self._require_connected()
        if self.link.state.moving:
            raise CommandError("Робот едет — дождись остановки")
        return self._adopt_pose("По кнопке")

    def cmd_raw(self, a: dict) -> dict:
        self._require_connected()
        motor = int(self._num(a, "motor", 0))
        steps = int(self._num(a, "steps"))
        payload = {"type": "raw", "motor": motor, "steps": steps}
        if a.get("rel"):
            payload["rel"] = True
        self.link.state.synced = False
        self.link.send(payload, with_id=False)
        return {}

    def cmd_test(self, a: dict) -> dict:
        self._require_connected()
        self.link.motor_test()
        return {}

    def cmd_send_raw(self, a: dict) -> dict:
        self._require_connected()
        line = str(a.get("line", "")).strip()
        if not line:
            raise CommandError("Пустая строка")
        self.link.send_raw(line)
        return {}

    def cmd_info(self, a: dict) -> dict:
        self._require_connected()
        self.link.info()
        return {}

    def cmd_status(self, a: dict) -> dict:
        self._require_connected()
        self.link.status()
        return {}

    # ---------- контроль по энкодерам
    def cmd_verify(self, a: dict) -> dict:
        self._require_connected()
        self.link.verify()
        return {}

    def cmd_set_verify(self, a: dict) -> dict:
        self._require_connected()
        lim = a.get("err_limit")
        on = bool(a["on"]) if "on" in a else None
        autofix = bool(a["autofix"]) if "autofix" in a else None
        self.link.set_verify(on, float(lim) if lim not in (None, "") else None, autofix)
        return {}

    # ---------- рабочая область и привод
    def cmd_limits(self, a: dict) -> dict:
        self._require_connected()
        kw = {}
        for key in ("x_limit", "y_limit", "z_min", "z_max", "z_home", "angle_min", "angle_max", "gear"):
            if a.get(key) not in (None, ""):
                kw[key] = self._num(a, key)
        if isinstance(a.get("dirs"), list) and len(a["dirs"]) == 3:
            kw["motor_dir"] = [1 if int(v) >= 0 else -1 for v in a["dirs"]]
        if not kw:
            raise CommandError("Нечего применять")
        # Поля независимы: Z-границы уходят как введены, зона — между ними (прошивка 3.1).
        self.link.set_limits(save=bool(a.get("save")), **kw)
        return {}

    def cmd_limits_max(self, a: dict) -> dict:
        self._require_connected()
        self.link.set_limits(save=True, **MAX_LIMITS)
        return {}

    def cmd_limits_reset(self, a: dict) -> dict:
        self._require_connected()
        self.link.reset_limits()
        return {}

    def cmd_save(self, a: dict) -> dict:
        self._require_connected()
        self.link.save_config()
        return {}

    def cmd_gear(self, a: dict) -> dict:
        self._require_connected()
        g = self._num(a, "value")
        if not (0.1 <= g <= 200):
            raise CommandError("Редуктор: 0.1 … 200")
        self.link.set_gear(g, save=bool(a.get("save")))
        return {}

    def cmd_current(self, a: dict) -> dict:
        self._require_connected()
        ma = a.get("ma")
        hold = a.get("hold")
        ma_v = int(self._num(a, "ma")) if ma not in (None, "") else None
        hold_v = int(self._num(a, "hold")) if hold not in (None, "") else None
        if ma_v is not None and not (0 <= ma_v <= 5200):
            raise CommandError("Рабочий ток: 0…5200 мА")
        self.link.set_current(ma=ma_v, hold_percent=hold_v, save=bool(a.get("save")))
        return {}

    def cmd_drv(self, a: dict) -> dict:
        self._require_connected()
        self.link.request_drivers()
        return {}

    def cmd_release(self, a: dict) -> dict:
        self._require_connected()
        self.link.send({"type": "release"}, with_id=False)
        return {}

    def cmd_enable(self, a: dict) -> dict:
        self._require_connected()
        self.link.enable_motors(bool(a.get("on", True)))
        self.link.state.synced = False
        self._emit_state()
        return {}

    # ---------- калибровка
    def cmd_cal_jog(self, a: dict) -> dict:
        """Джог импульсами мимо кинематики: motor 0 = все три (чистый Z), 1..3 — одно плечо."""
        self._require_connected()
        steps = int(self._num(a, "steps"))
        motor = int(self._num(a, "motor", 0))
        if motor not in (0, 1, 2, 3):
            raise CommandError("Мотор: 0 (все), 1, 2 или 3")
        self.link.raw(motor, steps)
        return {}

    def cmd_setpos_level(self, a: dict) -> dict:
        """SetPos по известному углу плеч: все три плеча выставлены под одним углом
        (0° = горизонтально, по уровню). Модель сама считает высоту платформы —
        без угадывания, где «дом»."""
        self._require_connected()
        angle = self._num(a, "angle", 0.0)
        st = self.link.state
        self.auto.kinematics.update_limits(st)
        z = self.auto.kinematics.z_from_arm_angle(angle)
        if z is None:
            raise CommandError(f"Для угла {angle:g}° нет решения по геометрии")
        lo, hi = self._zrange()
        if not lo <= z <= hi:
            raise CommandError(f"При плечах {angle:g}° платформа на z = {z:.0f}, а зона Z {lo:.0f}…{hi:.0f} — расширь зону")
        self._check_point(0.0, 0.0, z)
        self.link.setpos(0.0, 0.0, round(z, 1), wait=0)
        self._log("ap", f"SetPos по плечам {angle:g}°: платформа в (0, 0, {z:.1f})")
        self.toast(f"Плечи {angle:g}° → позиция 0 · 0 · {z:.0f} принята", "ok")
        return {"z": round(z, 1)}

    def cmd_cal_follow(self, a: dict) -> dict:
        self.follow = bool(a.get("on"))
        self._emit_state()
        return {"follow": self.follow}

    def cmd_cal_capture(self, a: dict) -> dict:
        self._require_connected()
        which = a.get("which")
        if which not in ("top", "bottom"):
            raise CommandError("which: top | bottom")
        self._drv_wait = which
        self.link.request_drivers()
        return {"pending": True}

    def cmd_cal_reset(self, a: dict) -> dict:
        self.cal.reset()
        self.emit("cal", self._cal_json())
        return {}

    def _cal_compute(self, a: dict):
        dist = self._num(a, "distance")
        zabs = self._num(a, "z_bottom_abs") if a.get("z_bottom_abs") not in (None, "") else None
        res = self.cal.compute(dist, zabs, z_home_default=self.link.state.z_home or 700.0)
        if not res.ok:
            raise CommandError(res.message)
        return res

    def cmd_cal_compute(self, a: dict) -> dict:
        self._cal_compute(a)
        out = self._cal_json()
        self.emit("cal", out)
        return out

    def cmd_cal_apply(self, a: dict) -> dict:
        self._require_connected()
        res = self._cal_compute(a)
        cal = self._cal_json()
        self._cal_pending_z = cal["z_now"] if cal["z_now"] is not None else res.z_bottom
        self.link.enable_motors(True)
        self.link.set_limits(z_min=res.z_min, z_max=res.z_max, z_home=res.z_home, gear=res.gear, save=True)
        return cal

    def cmd_cal_quick(self, a: dict) -> dict:
        cmd, meas = self._num(a, "commanded"), self._num(a, "measured")
        if cmd <= 0 or meas <= 0:
            raise CommandError("Обе величины должны быть больше нуля")
        gear_now = self.link.state.gear or 1.0
        self.cal_quick_gear = round(gear_now * cmd / meas, 3)
        if a.get("apply"):
            self._require_connected()
            self.link.set_gear(self.cal_quick_gear, save=True)
            self.link.state.synced = False
            self._emit_state()
        return {"gear": self.cal_quick_gear, "gear_now": gear_now}

    def cmd_cal_dir_test(self, a: dict) -> dict:
        self._require_connected()
        motor = int(self._num(a, "motor"))
        if motor not in (1, 2, 3):
            raise CommandError("Мотор 1, 2 или 3")
        self.link.send({"type": "raw", "motor": motor, "steps": 80, "rel": True}, with_id=False)
        self.link.state.synced = False
        return {}

    def cmd_dirs(self, a: dict) -> dict:
        self._require_connected()
        dirs = a.get("dirs")
        if not (isinstance(dirs, list) and len(dirs) == 3):
            raise CommandError("dirs: три знака ±1")
        self.link.set_limits(motor_dir=[1 if int(v) >= 0 else -1 for v in dirs], save=bool(a.get("save")))
        return {}

    # ---------- зрение
    def _cv_alive(self) -> bool:
        return bool(self._cv_thread and self._cv_thread.is_alive())

    def cmd_vision_start(self, a: dict) -> dict:
        if self._cv_alive() or self.vision_starting:
            raise CommandError("Зрение уже запущено")
        cfg = dict(self.vision_cfg)
        for key in ("camera", "model", "conf", "cam_h", "device", "demo"):
            if key in a and a[key] not in (None, ""):
                cfg[key] = a[key]
        cfg["camera"] = int(cfg["camera"])
        cfg["conf"] = float(cfg["conf"])
        cfg["cam_h"] = float(cfg["cam_h"])
        cfg["demo"] = bool(cfg["demo"])
        self.vision_cfg = cfg
        self.vision_starting = True
        self.vision_error = None
        self.emit("vision", self._vision_json())

        def worker():
            engine = VisionEngine(VisionConfig(
                camera_index=cfg["camera"], model_size=cfg["model"], conf=cfg["conf"],
                camera_height_mm=cfg["cam_h"], demo_mode=cfg["demo"], device=cfg["device"]))
            try:
                engine.open()
            except Exception as exc:
                self.vision_starting = False
                self.vision_error = str(exc)
                self._log("er", "Зрение: " + str(exc).replace("\n", " "))
                self.toast("Зрение не запустилось: " + str(exc).split("\n")[0], "crit")
                self.emit("vision", self._vision_json())
                return
            engine.set_robot_map(self.cam_cal.matrix)
            self.engine = engine
            self.vision_starting = False
            self._cv_stop.clear()
            self._cv_thread = threading.Thread(target=self._cv_loop, daemon=True)
            self._cv_thread.start()
            if engine.device_warning:
                self.toast(engine.device_warning, "warn")
            self._log("ap", f"Зрение запущено: {'демо' if cfg['demo'] else cfg['model']}, {engine.device_label}")
            self.emit("vision", self._vision_json())
        threading.Thread(target=worker, daemon=True).start()
        return {"pending": True}

    def cmd_cameras(self, a: dict) -> dict:
        """Список камер с именами в порядке индексов OpenCV (macOS: system_profiler)."""
        import subprocess, sys as _sys
        if _sys.platform != "darwin":
            return {"cameras": [], "note": "список имён есть только на macOS; пробуй индексы 0, 1, 2"}
        try:
            out = subprocess.run(["system_profiler", "SPCameraDataType", "-json"],
                                 capture_output=True, text=True, timeout=15).stdout
            items = json.loads(out).get("SPCameraDataType", [])
        except Exception as exc:
            raise CommandError(f"Не удалось опросить камеры: {exc}")
        cams = [{"index": i, "name": it.get("_name", "?"), "model": it.get("spcamera_model-id", "")}
                for i, it in enumerate(items)]
        return {"cameras": cams}

    def cmd_vision_stop(self, a: dict) -> dict:
        self._stop_vision_auto()
        return {}

    def _stop_vision_auto(self) -> None:
        self.auto_cfg.mode = "off"
        self.picker.abort()
        self._cv_stop.set()
        if self._cv_thread and self._cv_thread.is_alive():
            self._cv_thread.join(timeout=1.5)
        self._cv_thread = None
        if self.engine is not None:
            self.engine.close()
            self.engine = None
        with self._frame_lock:
            self._jpeg = None
            self._dets = []
        self.emit("vision", self._vision_json())
        self._emit_state()

    def cmd_vision_device(self, a: dict) -> dict:
        key = str(a.get("key", "auto"))
        self.vision_cfg["device"] = key
        if self.engine is not None:
            self._cv_commands.put(("device", key))
        return {}

    def cmd_vision_bench(self, a: dict) -> dict:
        if self.engine is None:
            raise CommandError("Сначала запусти зрение")
        if self.engine.cfg.demo_mode:
            raise CommandError("В демо-режиме сеть не работает, мерить нечего")
        self._cv_commands.put(("bench", None))
        return {"pending": True}

    def cmd_vision_conf(self, a: dict) -> dict:
        self.vision_cfg["conf"] = float(self._num(a, "conf"))
        if "cam_h" in a:
            self.vision_cfg["cam_h"] = float(self._num(a, "cam_h"))
        if self.engine is not None:
            self.engine.cfg.conf = self.vision_cfg["conf"]
            self.engine.cfg.camera_height_mm = self.vision_cfg["cam_h"]
        return {}

    def _cv_loop(self) -> None:
        misses = 0
        mode_text = {"off": "VIEW ONLY", "move": "MOVE-ONLY", "pick": "PICK-AND-PLACE"}
        while not self._cv_stop.is_set() and self.engine is not None:
            self._drain_cv_commands()
            hud = HudInfo(serial_online=self.link.connected, ready=self.link.ready.is_set(),
                          state_text="READY" if self.link.ready.is_set() else self.picker.state,
                          mode_text=mode_text[self.auto_cfg.mode])
            try:
                vf = self.engine.read(hud)
            except Exception as exc:
                self._log("er", f"Ошибка зрения: {exc}")
                break
            if vf is None:
                misses += 1
                if misses > 30:
                    self._log("er", "Камера перестала отдавать кадры")
                    break
                time.sleep(0.05)
                continue
            misses = 0
            ok, buf = cv2.imencode(".jpg", vf.image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            with self._frame_lock:
                if ok:
                    self._jpeg = buf.tobytes()
                self._dets = vf.detections
                self._fps = vf.fps
            try:
                message = self.auto.process(vf.detections)
            except Exception as exc:
                message = f"Ошибка авто-режима: {exc}"
                self.auto_cfg.mode = "off"
            if message:
                self._log("ap", message)
            now = time.time()
            if now - self._last_vision_emit >= VISION_EVENT_PERIOD:
                self._last_vision_emit = now
                self.emit("vision", self._vision_json())
        self.emit("vision", self._vision_json())

    def _drain_cv_commands(self) -> None:
        while True:
            try:
                kind, payload = self._cv_commands.get_nowait()
            except queue.Empty:
                return
            if self.engine is None:
                continue
            if kind == "device":
                warning = self.engine.set_device(payload)
                self.toast(warning if warning else f"Вычислитель: {self.engine.device_label}",
                           "warn" if warning else "ok")
                self.emit("vision", self._vision_json())
            elif kind == "bench":
                original = self.engine.device_key
                results = []
                for info in detect_devices():
                    if not info.available or info.key == "auto":
                        continue
                    self.engine.set_device(info.key)
                    for _ in range(4):
                        self.engine.read()
                    for _ in range(12):
                        self.engine.read()
                    results.append(f"{info.label}: {self.engine.inference_ms:.0f} мс")
                self.engine.set_device(original)
                text = "Замер: " + "  |  ".join(results)
                self._log("ap", text)
                self.toast(text, "ok")
                self.emit("vision", self._vision_json())

    def latest_jpeg(self) -> Optional[bytes]:
        with self._frame_lock:
            return self._jpeg

    # ---------- авто-режим и параметры захвата
    def cmd_pick_params(self, a: dict) -> dict:
        for key in ("z_approach", "z_pick", "drop_x", "drop_y"):
            if a.get(key) not in (None, ""):
                setattr(self.pick_cfg, key, self._num(a, key))
        if a.get("drop_z") not in (None, ""):
            self.pick_cfg.drop_z = self._num(a, "drop_z")
        if "use_vacuum" in a:
            self.pick_cfg.use_vacuum = bool(a["use_vacuum"])
        if "firmware_cycle" in a:
            self.pick_cfg.firmware_cycle = bool(a["firmware_cycle"])
        if a.get("xy_limit") not in (None, ""):
            self.auto_cfg.xy_limit_mm = self._num(a, "xy_limit")
        if a.get("min_conf") not in (None, ""):
            self.auto_cfg.min_conf = self._num(a, "min_conf")
        st = self.link.state
        problem = self.pick_cfg.validate(*self._zrange())
        if problem:
            raise CommandError(problem)
        return {"pick": dataclasses.asdict(self.pick_cfg),
                "auto": {"xy_limit": self.auto_cfg.xy_limit_mm, "min_conf": self.auto_cfg.min_conf}}

    def cmd_auto_mode(self, a: dict) -> dict:
        mode = str(a.get("mode", "off"))
        if mode not in ("off", "move", "pick"):
            raise CommandError("mode: off | move | pick")
        if mode != "off":
            self._require_synced()
            if not self._cv_alive():
                raise CommandError("Сначала запусти зрение")
            problem = self.pick_cfg.validate(*self._zrange())
            if problem:
                raise CommandError(problem)
        self.auto_cfg.mode = mode
        self.auto.reset()
        self._log("ap", f"Авто-режим: {mode}")
        self._emit_state()
        return {}

    def _det_by_id(self, a: dict):
        try:
            det_id = int(a.get("id"))
        except (TypeError, ValueError):
            raise CommandError("Не указан id печенья")
        with self._frame_lock:
            dets = list(self._dets)
        for d in dets:
            if d.id == det_id:
                return d
        raise CommandError("Это печенье уже вышло из кадра")

    # ---------- привязка камеры к роботу
    def _cam_cal_changed(self) -> None:
        self.cam_cal.recompute()
        try:
            self.cam_cal.save(self.cam_cal_path)
        except Exception as exc:
            self._log("wa", f"Привязка камеры не сохранилась: {exc}")
        if self.engine is not None:
            self.engine.set_robot_map(self.cam_cal.matrix)
        self.emit("vision", self._vision_json())

    def cmd_cam_cal_mark(self, a: dict) -> dict:
        """Шаг 1: отметить печенье в кадре — запоминаем, где его видит камера."""
        d = self._det_by_id(a)
        self.cam_cal.pending = {"det_id": d.id, "vx": d.x_raw, "vy": d.y_raw}
        self.toast(f"Печенье ID {d.id} отмечено. Подведи схват ровно над ним и нажми «схват над ним»", "ok")
        self.emit("vision", self._vision_json())
        return self.cam_cal.describe()

    def cmd_cam_cal_here(self, a: dict) -> dict:
        """Шаг 2: схват стоит над отмеченным печеньем — берём текущие X/Y робота."""
        self._require_synced()
        p = self.cam_cal.pending
        if not p:
            raise CommandError("Сначала отметь печенье в таблице («точка»)")
        if self.link.state.moving:
            raise CommandError("Робот ещё едет — дождись остановки")
        st = self.link.state
        self.cam_cal.points.append(CamPoint(vx=p["vx"], vy=p["vy"], rx=st.x, ry=st.y, det_id=p["det_id"]))
        self.cam_cal.pending = None
        self._cam_cal_changed()
        d = self.cam_cal.describe()
        n = d["n"]
        self._log("ap", f"Привязка камеры: точка {n}: камера ({p['vx']:+.0f}, {p['vy']:+.0f}) → робот ({st.x:+.0f}, {st.y:+.0f})")
        if n == 1:
            self.toast("Точка 1 записана. Нужна ещё хотя бы одна, лучше две, подальше от первой", "ok")
        else:
            self.toast(f"Привязка по {n} точкам: масштаб {d['scale_x']:.2f}, поворот {d['angle_deg']:+.0f}°"
                       + (", зеркало" if d["mirrored"] else "") + f", невязка {d['residual_mm']:.1f} мм", "ok")
        return d

    def cmd_cam_cal_reset(self, a: dict) -> dict:
        self.cam_cal.points.clear()
        self.cam_cal.pending = None
        self._cam_cal_changed()
        self.toast("Привязка камеры сброшена: (0,0) = центр кадра", "warn")
        return self.cam_cal.describe()

    def cmd_cam_cal_mirror(self, a: dict) -> dict:
        self.cam_cal.mirror = bool(a.get("on"))
        self._cam_cal_changed()
        return self.cam_cal.describe()

    def cmd_det_move(self, a: dict) -> dict:
        self._require_synced()
        d = self._det_by_id(a)
        if not self.auto.in_workspace(d.x_mm, d.y_mm):
            raise CommandError(f"({d.x_mm:+.1f}, {d.y_mm:+.1f}) мм вне предела ±{self.auto_cfg.xy_limit_mm:.0f}")
        self.link.move(d.x_mm, d.y_mm, self.pick_cfg.z_approach)
        self._log("ap", f"[MOVE] ID={d.id} → ({d.x_mm:+.1f}, {d.y_mm:+.1f})")
        return {}

    def cmd_det_pick(self, a: dict) -> dict:
        self._require_synced()
        d = self._det_by_id(a)
        problem = self.pick_cfg.validate(*self._zrange())
        if problem:
            raise CommandError(problem)
        if self.picker.is_busy():
            raise CommandError("Предыдущий цикл захвата ещё не завершён")
        if not self.picker.start(d.x_mm, d.y_mm, d.id):
            raise CommandError("Команда захвата не ушла")
        self.auto.picked_ids.add(d.id)
        self._log("ap", f"[PICK] ID={d.id} → ({d.x_mm:+.1f}, {d.y_mm:+.1f})")
        return {}

    # ---------- фон: слежение за энкодерами
    def _follow_loop(self) -> None:
        while True:
            time.sleep(FOLLOW_PERIOD)
            if self.follow and self.link.connected and not self.link.state.moving:
                self.link.request_drivers()

    def shutdown(self) -> None:
        self._stop_vision_auto()
        if self.link.connected:
            try:
                self.link.stop()
            except Exception:
                pass
        self.link.disconnect()
