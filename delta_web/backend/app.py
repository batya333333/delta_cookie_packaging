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
from computer_vision.hand_cam import HandCam
from computer_vision.platform_mark import find_mark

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
        self.hand = HandCam(Path(__file__).resolve().parent.parent / "hand_cam.json")
        self.hand_cfg = {"camera": 1, "step_mm": 10.0, "tol_mm": 1.5, "max_iter": 3,
                         "detector": "color", "model": "", "conf": 0.25}
        # автодоводка: держать печенье под инструментом и при попадании в центр опускаться
        self.hand_auto = {"on": False, "action": "descend", "state": "off", "gain": 1.0, "miss": None, "note": ""}
        self._hand_auto_stop = threading.Event()
        # наведение по верхней камере: параллакс метки по высоте (px на мм Z) и состояние
        self.top_servo = {"v_px_per_mm": None, "z_floor": None, "on": False, "state": "off", "note": "", "mark": None}
        self._top_servo_stop = threading.Event()
        # общая отмена всех фоновых движений (доводка, наведение, калибровка): ставится по СТОП/упору
        self._motion_cancel = threading.Event()
        # право на фоновую операцию с движением выдаётся атомарно, до старта потока
        self._op_lock = threading.Lock()
        self._op_name: Optional[str] = None
        self.segment_mm = 50.0                 # длинные ходы режем на отрезки (провисание по Z ≤ 0.7 мм)
        self.params_path = Path(__file__).resolve().parent.parent / "pick_params.json"
        self._load_params()
        self.picker.aligner = self._hand_aligner
        self.picker.on_finish = self._on_pick_finish
        self.picker.mover = lambda x, y, z: self.link.move_segmented(x, y, z, self.segment_mm, check=self._check_point)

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
        self._raw_jpeg: Optional[bytes] = None
        self._raw_frame = None                 # последний сырой кадр верхней камеры (ndarray)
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
        self._bg_stop = threading.Event()
        self._pick_thread = threading.Thread(target=self._pick_ticker, daemon=True, name="pick-ticker")
        self._sensor_thread = threading.Thread(target=self._sensor_loop, daemon=True, name="sensors")
        self._pick_thread.start()
        self._sensor_thread.start()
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
                # клиент не успевает: выбрасываем самое старое, свежее важнее
                try:
                    q.get_nowait()
                    q.put_nowait((kind, data))
                except (queue.Empty, queue.Full):
                    pass

    def toast(self, text: str, kind: str = "") -> None:
        self.emit("toast", {"text": text, "kind": kind})

    def _log(self, kind: str, text: str) -> None:
        rec = {"t": time.strftime("%H:%M:%S"), "k": kind, "text": text}
        self.log.append(rec)
        if kind == "er":
            self.errors.append(rec)
        self.emit("line", rec)

    # опрос датчиков идёт дважды в секунду — в журнале это был бы сплошной шум
    _SENSOR_NOISE = ('{"type":"imu"}', '{"type":"tof"}', '"status":"imu"', '"status":"tof",')

    def _on_line(self, direction: str, text: str) -> None:
        if any(part in text for part in self._SENSOR_NOISE):
            return
        self._log({"TX": "tx", "RX": "rx"}.get(direction, "ap"), text)

    def _on_msg(self, msg: dict) -> None:
        if "error" in msg:
            self._log("er", f"Плата: {msg['error']}" + (f" (id {msg['id']})" if "id" in msg else ""))
            if msg["error"] == "NEED_SETPOS":
                self.toast("Плата ждёт SetPos — координатные команды отклоняются", "warn")
            elif msg["error"] == "MOVE_TIMEOUT":
                self.toast("Драйверы не подтвердили ход: плата остановилась, очередь очищена, нужен SetPos", "crit")
                self._abort_automation("ход не подтверждён драйверами")
            elif msg["error"] == "BAD_LIMITS":
                self.toast("Плата не приняла границы: X/Y 1…1500, каждая Z-граница 50…2500, угол мин < макс", "crit")
        ev = msg.get("event")
        if msg.get("status") == "ready" and msg.get("synced"):
            why = {"pulses": "счётчики драйверов совпали",
                   "enc_abs": "по абсолютному магнитному энкодеру (драйверы перезапускались)"}.get(
                       str(msg.get("restored")), str(msg.get("restored")))
            self._log("ap", f"Поза восстановлена после перезагрузки: {msg.get('x')} · {msg.get('y')} · {msg.get('z')} — {why}")
            self.toast(f"Поза восстановлена: {msg.get('x')} · {msg.get('y')} · {msg.get('z')}", "ok")
        elif msg.get("status") == "ready" and msg.get("restored") not in (None, "", "no_saved"):
            why = {"pulses": "счётчики драйверов разошлись", "moved": "плечи сдвинулись",
                   "tof": "просвет под платформой не совпал", "no_drv": "драйверы молчат",
                   "unreachable": "сохранённая точка вне зоны"}.get(str(msg.get("restored")), str(msg.get("restored")))
            self._log("wa", f"Поза после перезагрузки не восстановлена: {why} — нужен SetPos")
        if msg.get("status") == "ready":
            if time.time() - getattr(self.link, "connected_at", 0.0) < 6.0:
                self._log("ap", f"Плата загрузилась после открытия порта (сброс: {msg.get('reset', '?')})")
            else:
                self._log("wa", f"Плата перезагрузилась (причина: {msg.get('reset', '?')}) — синхронизация потеряна, нужен SetPos")
                self.toast("Плата перезагрузилась: позиция потеряна, нужен SetPos", "crit")
                self._abort_automation("перезагрузка платы")
        if ev == "stall":
            st = self.link.state
            self._log("er", f"УПОР: {st.last_stall}. Плата остановила моторы и отводит плечи вверх на {msg.get('retract_deg', '?')}°; синхронизация сброшена")
            self.toast(f"Упор! {st.last_stall}. Плечи отведены вверх, нужен SetPos", "crit")
            self._abort_automation("упор")
        elif ev == "desync":
            st = self.link.state
            self._log("wa", f"Рассинхрон: {st.last_stall}")
            self.toast("Валы сдвинулись в покое (рукой или перезагрузка драйверов) — плата сбросила синхронизацию, нужен SetPos", "warn")
            self._abort_automation("рассинхрон")
        elif ev == "floor":
            st = self.link.state
            if msg.get("why") == "block":
                self._log("wa", f"Защита по просвету: {st.last_floor}")
                self.toast(f"Ход вниз отклонён: {st.last_floor}", "warn")
            else:
                self._log("er", f"ЗАЩИТА ПО ПРОСВЕТУ: {st.last_floor}. Плата остановила ход и отводит плечи вверх")
                self.toast(f"Мало места под платформой ({msg.get('mm', '?')} мм) — стоп и отвод вверх, нужен SetPos", "crit")
                self._abort_automation("просвет под платформой")
        elif ev == "ceil":
            st = self.link.state
            if msg.get("why") == "block":
                self._log("wa", f"Потолок: {st.last_floor}")
                self.toast(f"Подъём отклонён: {st.last_floor}", "warn")
            else:
                self._log("er", f"ПОТОЛОК: {st.last_floor}. Плата остановила подъём")
                self.toast(f"Платформа дошла до потолка ({msg.get('mm', '?')} мм) — стоп, нужен SetPos", "crit")
                self._abort_automation("потолок по просвету")
        elif ev == "tof_desync":
            self._log("er", f"Поза разошлась с дальномером: ждали просвет {msg.get('expect')} мм, датчик показывает {msg.get('mm')} — синхронизация сброшена")
            self.toast(f"Платформа уехала мимо ведома платы: просвет {msg.get('mm')} вместо {msg.get('expect')} мм — нужен SetPos", "crit")
            self._abort_automation("просвет разошёлся с позой")
        elif ev == "tof_lost":
            self._log("wa", "Дальномер пропал с шины — защита по просвету неактивна, пока он не вернётся")
            self.toast("Дальномер отвалился: защита по просвету не работает", "warn")
        elif ev == "tof_back":
            self._log("ap", "Дальномер вернулся на шину")
        elif ev == "imu_lost":
            self._log("wa", "Акселерометр пропал с шины")
        elif ev == "imu_back":
            self._log("ap", "Акселерометр вернулся на шину")
        elif ev == "stall_done":
            ang = msg.get("ang")
            self._log("ap", f"Отвод после упора закончен; плечи по энкодерам: {ang}")
        elif ev == "done" and "shaft_max_deg" in msg:
            try:
                if float(msg["shaft_max_deg"]) > 0.5 * max(self.link.state.guard_deg, 0.1):
                    self._log("wa", f"Ошибка вала за ход {float(msg['shaft_max_deg']):.2f}° — близко к порогу сторожа {self.link.state.guard_deg:.1f}°")
            except (TypeError, ValueError):
                pass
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
        if status in ("raw_moving", "test_start", "test_done", "stopped"):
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
                "hand": self._hand_json(),
                "top": self._top_json(),
                "devices": [dataclasses.asdict(d) for d in detect_devices()],
                "models": list(available_models())}

    # ---------- параметры захвата живут в файле, а не только в памяти
    PARAM_FIELDS = ("z_approach", "z_pick", "drop_x", "drop_y", "drop_z", "use_vacuum", "firmware_cycle", "align_before_pick")

    def _load_params(self) -> None:
        try:
            data = json.loads(self.params_path.read_text(encoding="utf-8"))
        except Exception:
            return
        for k in self.PARAM_FIELDS:
            if k in data:
                setattr(self.pick_cfg, k, data[k])
        for k in ("xy_limit_mm", "min_conf"):
            if k in data:
                setattr(self.auto_cfg, k, float(data[k]))
        for k in ("camera", "step_mm", "tol_mm", "max_iter", "detector", "model", "conf"):
            if k in data.get("hand", {}):
                self.hand_cfg[k] = data["hand"][k]
        if data.get("hand", {}).get("auto_action") in ("descend", "pick", "hold"):
            self.hand_auto["action"] = data["hand"]["auto_action"]
        top = data.get("top") or {}
        if isinstance(top.get("v_px_per_mm"), list) and len(top["v_px_per_mm"]) == 2:
            self.top_servo["v_px_per_mm"] = [float(v) for v in top["v_px_per_mm"]]
        if top.get("z_floor") is not None:
            self.top_servo["z_floor"] = float(top["z_floor"])

    def _save_params(self) -> None:
        data = {k: getattr(self.pick_cfg, k) for k in self.PARAM_FIELDS}
        data["xy_limit_mm"] = self.auto_cfg.xy_limit_mm
        data["min_conf"] = self.auto_cfg.min_conf
        data["hand"] = dict(self.hand_cfg, auto_action=self.hand_auto["action"])
        data["top"] = {"v_px_per_mm": self.top_servo.get("v_px_per_mm"), "z_floor": self.top_servo.get("z_floor")}
        try:
            self.params_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception as exc:
            self._log("wa", f"Параметры не сохранились: {exc}")

    def _hand_json(self) -> dict:
        h = self.hand
        return {"on": h.on, "camera": h.index if h.on else self.hand_cfg["camera"],
                "busy": h.busy, "error": h.error, "last": h.last, "cal": h.cal.describe(),
                "step_mm": self.hand_cfg["step_mm"], "tol_mm": self.hand_cfg["tol_mm"],
                "frame": [h.frame_w, h.frame_h], "auto": dict(self.hand_auto),
                "detector": {"mode": h.detector, "model": h.yolo_name, "conf": h.yolo_conf, "device": h.yolo_device,
                             "error": h.yolo_error, "models": list(available_models().keys())}}

    def _apply_hand_detector(self) -> None:
        mode = str(self.hand_cfg.get("detector") or "color")
        name = str(self.hand_cfg.get("model") or "")
        models = available_models()
        if mode in ("yolo", "auto"):
            if not name or name not in models:
                name = next(iter(models), "")
                self.hand_cfg["model"] = name
            if not name:
                raise CommandError("В папке models/ нет весов — положи best.pt в models/<имя>/")
            # нижняя камера считает на CPU: две модели на MPS из разных потоков роняют процесс
            self.hand.set_detector(mode, model_name=name, model_path=models[name],
                                   conf=float(self.hand_cfg.get("conf") or 0.25), device="cpu")
        else:
            self.hand.set_detector("color", conf=float(self.hand_cfg.get("conf") or 0.25))

    def cmd_hand_detector(self, a: dict) -> dict:
        """Детектор для камеры платформы: color | yolo | auto, модель — папка в models/."""
        mode = str(a.get("mode") or self.hand_cfg.get("detector") or "color")
        if mode not in ("color", "yolo", "auto"):
            raise CommandError("детектор: color | yolo | auto")
        if a.get("model") not in (None, ""):
            self.hand_cfg["model"] = str(a["model"])
        if a.get("conf") not in (None, ""):
            self.hand_cfg["conf"] = self._num(a, "conf")
        self.hand_cfg["detector"] = mode
        try:
            self._apply_hand_detector()
        except CommandError:
            raise
        except Exception as exc:
            raise CommandError(f"Модель не загрузилась: {exc}")
        self._save_params()
        h = self.hand
        self._log("ap", f"Детектор камеры платформы: {mode}" + (f", модель {h.yolo_name} на {h.yolo_device}" if mode != "color" else ""))
        self.emit("vision", self._vision_json())
        return self._hand_json()

    # ---------- автодоводка (фоновый цикл)
    def cmd_hand_auto(self, a: dict) -> dict:
        on = bool(a.get("on"))
        action = str(a.get("action") or self.hand_auto["action"])
        if action not in ("descend", "pick", "hold"):
            raise CommandError("action: descend | pick | hold")
        self.hand_auto["action"] = action
        self._save_params()
        if on:
            self._require_synced()
            if not self.hand.on:
                raise CommandError("Сначала включи камеру платформы")
            if not self.hand.cal.ok:
                raise CommandError("Камера платформы не откалибрована — нажми «калибровать»")
            if self.hand_auto["on"]:
                return self._hand_json()
            th = getattr(self, "_hand_auto_thread", None)
            if th is not None and th.is_alive():
                raise CommandError("Автодоводка ещё останавливается — подожди секунду")
            self._hand_auto_stop.clear()
            self._motion_cancel.clear()
            self.hand_auto.update(on=True, state="search", gain=1.0, miss=None, note="")
            self._hand_auto_thread = threading.Thread(target=self._hand_auto_loop, daemon=True, name="hand-auto")
            self._hand_auto_thread.start()
            self._log("ap", f"Автодоводка включена: после центра — {action}")
        else:
            self._hand_auto_stop.set()
            self.hand_auto.update(on=False, state="off", note="")
            self._log("ap", "Автодоводка выключена")
        self.emit("vision", self._vision_json())
        return self._hand_json()

    def _hand_auto_loop(self) -> None:
        """
        Цикл: кадр → промах → сдвиг, пока промах не станет меньше допуска два раза
        подряд; тогда действие (спуск / захват / стоять). Шаг адаптивный: если после
        сдвига печенье уехало в кадре меньше ожидаемого (наклон платформы, люфт),
        следующий шаг увеличивается, и наоборот.
        """
        A = self.hand_auto; stop = self._hand_auto_stop; h = self.hand
        tol = float(self.hand_cfg["tol_mm"])
        centered = 0; prev = None; down_since = None
        def set_state(st, note=""):
            A["state"] = st; A["note"] = note
            self.emit("vision", self._vision_json())
        try:
            while not stop.is_set() and not self._cancelled():
                st = self.link.state
                if not self.link.connected or not st.synced or self.picker.is_busy() or h.busy or not h.on:
                    stop.wait(0.5); continue
                if st.moving:
                    stop.wait(0.2); continue
                z_top = float(self.pick_cfg.z_approach)
                if A["state"] == "down":
                    # стоим внизу: ждём, пока печенье заберут / мода выключится / прошло 4 с при действии descend
                    if A["action"] == "descend" and down_since and time.time() - down_since > 4.0:
                        if stop.is_set() or self._cancelled(): break
                        if not self.link.move(st.x, st.y, z_top, wait=True, timeout=20):
                            raise CommandError("робот не подтвердил подъём")
                        set_state("search", "поднялся, жду печенье"); centered = 0; prev = None
                        # ждём, пока это печенье уйдёт из-под камеры (иначе будем опускаться на него снова)
                        t0 = time.time()
                        while not stop.is_set() and time.time() - t0 < 30:
                            info = h.analyze_stable(settle=0.5)
                            if not info or not info.get("found"): break
                            stop.wait(0.5)
                    else:
                        stop.wait(0.5)
                    continue
                info = h.analyze_stable(settle=0.3 if prev is None else 1.0)
                if not info or not info.get("found"):
                    centered = 0; prev = None
                    set_state("search", "печенья под камерой нет"); stop.wait(0.5); continue
                if abs(st.z - z_top) > 2:
                    if stop.is_set() or self._cancelled(): break
                    if not self.link.move(st.x, st.y, z_top, wait=True, timeout=20):
                        raise CommandError("робот не подтвердил подъём")
                    prev = None; continue
                dx, dy = info["dx_mm"], info["dy_mm"]; miss = (dx * dx + dy * dy) ** 0.5
                A["miss"] = round(miss, 1)
                if prev is not None:
                    # адаптация усиления: ожидали, что промах уменьшится на сделанный шаг
                    exp_dx, exp_dy = prev["step"]
                    got = ((prev["dx"] - dx) * exp_dx + (prev["dy"] - dy) * exp_dy)
                    want = exp_dx * exp_dx + exp_dy * exp_dy
                    if want > 1e-6:
                        ratio = got / want                    # 1 = как ожидали, 0 = не сдвинулось
                        if ratio < 0.3: A["gain"] = min(A["gain"] * 1.5, 3.0)
                        elif ratio > 1.5: A["gain"] = max(A["gain"] / 1.4, 0.3)
                        else: A["gain"] = max(0.3, min(3.0, A["gain"] * (1 / max(ratio, 0.5)) ** 0.5))
                if miss <= tol:
                    centered += 1; prev = None
                    set_state("centered", f"в центре, промах {miss:.1f} мм ({centered}/2)")
                    if centered < 2:
                        stop.wait(0.3); continue
                    # действие
                    if A["action"] == "hold":
                        stop.wait(0.5); continue
                    if A["action"] == "descend":
                        set_state("down", f"спуск на z {self.pick_cfg.z_pick:.0f}")
                        if stop.is_set() or self._cancelled(): break
                        if not self.link.move(st.x, st.y, float(self.pick_cfg.z_pick), wait=True, timeout=20):
                            raise CommandError("робот не подтвердил спуск")
                        down_since = time.time(); self._log("ap", f"Автодоводка: центр, спуск в ({st.x:+.1f}, {st.y:+.1f})")
                        continue
                    if A["action"] == "pick":
                        set_state("down", "цикл захвата")
                        self._log("ap", f"Автодоводка: центр, захват в ({st.x:+.1f}, {st.y:+.1f})")
                        self.picker.start(st.x, st.y, None, skip_align=True)
                        while not stop.is_set() and self.picker.is_busy(): stop.wait(0.3)
                        set_state("search", "цикл завершён, жду печенье"); centered = 0; prev = None
                        continue
                centered = 0
                k = A["gain"]; step = min(miss * k, 30.0) / miss
                sx, sy = dx * step, dy * step
                set_state("align", f"промах {miss:.1f} мм, сдвиг ({sx:+.1f}, {sy:+.1f}), усиление {k:.2f}")
                prev = {"dx": dx, "dy": dy, "step": (sx, sy)}
                if stop.is_set() or self._cancelled(): break
                if not self.link.move(st.x + sx, st.y + sy, z_top, wait=True, timeout=20):
                    raise CommandError("робот не подтвердил сдвиг")
        except Exception as exc:
            self._log("er", f"Автодоводка: {exc}")
        finally:
            A.update(on=False, state="off")
            self.emit("vision", self._vision_json())

    # ---------- камера на платформе: доводка
    def _hand_align_run(self, x: float, y: float, z: float, max_time: float = 25.0) -> Optional[tuple[float, float]]:
        """
        Доводка по камере платформы с адаптивным усилением: сдвиг = промах × усиление;
        если печенье в кадре уехало меньше ожидаемого (наклон, люфт), усиление растёт.
        Успех — промах меньше допуска два раза подряд. None — печенья не видно или
        не сошлось за max_time.
        """
        h = self.hand
        if not h.cal.ok:
            raise CommandError("Камера платформы не откалибрована — нажми «Калибровать»")
        if abs(z - h.cal.z_cal) > 8:
            self._log("wa", f"Доводка на z={z:.0f}, а калибровка была на z={h.cal.z_cal:.0f}: масштаб приблизительный")
        tol = float(self.hand_cfg["tol_mm"]); gain = 1.0; prev = None; centered = 0
        t0 = time.time(); i = 0
        while time.time() - t0 < max_time:
            info = h.analyze_stable(settle=0.3 if prev is None else 1.0)
            if not info or not info.get("found"):
                self._log("wa", "Доводка: печенье не видно в кадре камеры платформы")
                return None
            dx, dy = info["dx_mm"], info["dy_mm"]; miss = (dx * dx + dy * dy) ** 0.5
            if prev is not None:
                ex, ey = prev["step"]; want = ex * ex + ey * ey
                if want > 1e-6:
                    ratio = ((prev["dx"] - dx) * ex + (prev["dy"] - dy) * ey) / want
                    if ratio < 0.3: gain = min(gain * 1.5, 3.0)
                    elif ratio > 1.5: gain = max(gain / 1.4, 0.3)
                    else: gain = max(0.3, min(3.0, gain * (1 / max(ratio, 0.5)) ** 0.5))
            self._log("ap", f"Доводка {i}: промах {miss:.1f} мм ({dx:+.1f}, {dy:+.1f}), усиление {gain:.2f}" + ("  обрезано краем кадра" if info.get("cut") else ""))
            if miss <= tol:
                centered += 1; prev = None
                if centered >= 2:
                    return (x, y)
                time.sleep(0.3); continue
            centered = 0
            step = min(miss * gain, 30.0) / miss
            sx, sy = dx * step, dy * step
            prev = {"dx": dx, "dy": dy, "step": (sx, sy)}
            if self._cancelled():
                self._log("wa", "Доводка отменена"); return None
            x, y = x + sx, y + sy
            if not self.link.move(x, y, z, wait=True, timeout=15):
                raise CommandError("Робот не подтвердил сдвиг доводки")
            i += 1
        self._log("wa", f"Доводка: не сошлась за {max_time:.0f} с, беру текущую точку")
        return (x, y)

    def _hand_aligner(self, x: float, y: float, done: Callable) -> None:
        """Вызывается автоматом захвата: доводка в фоне, результат — в done."""
        def worker():
            self.hand.busy = "align"
            try:
                res = self._hand_align_run(x, y, self.pick_cfg.z_approach)
            except Exception as exc:
                self._log("er", f"Доводка: {exc}")
                res = None
            finally:
                self.hand.busy = None
                self.emit("vision", self._vision_json())
            done(res)
        try:
            threading.Thread(target=worker, daemon=True, name="hand-align").start()
        except BaseException:
            self.hand.busy = None; self._end_op(); raise

    def cmd_hand_start(self, a: dict) -> dict:
        cam = int(self._num(a, "camera", self.hand_cfg["camera"]))
        self.hand_cfg["camera"] = cam
        self._save_params()
        try:
            self.hand.start(cam)
        except Exception as exc:
            raise CommandError(str(exc))
        try:
            self._apply_hand_detector()          # детектор из настроек (цвет / YOLO)
        except Exception as exc:
            self._log("wa", f"Детектор камеры платформы из настроек не загрузился: {exc}")
        self.hand.analyze()
        self._log("ap", f"Камера платформы: индекс {cam}, {self.hand.frame_w}×{self.hand.frame_h}")
        self.emit("vision", self._vision_json())
        return self._hand_json()

    def cmd_hand_stop(self, a: dict) -> dict:
        self.hand.stop()
        self.emit("vision", self._vision_json())
        return self._hand_json()

    def cmd_hand_params(self, a: dict) -> dict:
        for key in ("step_mm", "tol_mm", "max_iter"):
            if a.get(key) not in (None, ""):
                self.hand_cfg[key] = self._num(a, key)
        if a.get("tool_x") not in (None, "") and a.get("tool_y") not in (None, ""):
            self.hand.set_tool_px(self._num(a, "tool_x"), self._num(a, "tool_y"))
        self._save_params()
        self.emit("vision", self._vision_json())
        return self._hand_json()

    def cmd_hand_snapshot(self, a: dict) -> dict:
        if not self.hand.on:
            raise CommandError("Камера платформы выключена")
        info = self.hand.analyze()
        self.emit("vision", self._vision_json())
        return {"last": info}

    def cmd_hand_calibrate(self, a: dict) -> dict:
        self._require_synced()
        if not self.hand.on:
            raise CommandError("Сначала включи камеру платформы")
        if self.link.state.moving or self.picker.is_busy() or self.hand.busy:
            raise CommandError("Робот занят — дождись остановки")
        self._begin_op("калибровка камеры платформы")
        st = self.link.state
        x0, y0, z0 = st.x, st.y, st.z
        step = float(self.hand_cfg["step_mm"])
        cur = [x0, y0]
        def move_rel(dx, dy):
            # относительно ТЕКУЩЕЙ точки: +D, потом −D возвращает в исходную (формула калибровки это предполагает)
            if self._cancelled():
                raise RuntimeError("отменено")
            cur[0] += dx; cur[1] += dy
            if not self.link.move(cur[0], cur[1], z0, wait=True, timeout=15):
                raise RuntimeError("робот не подтвердил сдвиг")
        self.hand.busy = "cal"
        def worker():
            try:
                d = self.hand.calibrate(move_rel, step, z0)
                self.toast(f"Камера платформы: {d['px_per_mm']} px/мм, поворот {d['angle_deg']:+.0f}°" + (", зеркально" if d["mirrored"] else "") + f", z={d['z_cal']:.0f}", "ok")
                self._log("ap", f"Камера платформы откалибрована: {d}")
            except Exception as exc:
                self.toast(f"Калибровка камеры платформы: {exc}", "crit")
                self._log("er", f"Калибровка камеры платформы: {exc}")
            finally:
                try:
                    if not self._cancelled():
                        self.link.move(x0, y0, z0, wait=True, timeout=15)
                except Exception:
                    pass
                self.hand.busy = None
                self._end_op()
                self.emit("vision", self._vision_json())
        try:
            threading.Thread(target=worker, daemon=True, name="hand-cal").start()
        except BaseException:
            self.hand.busy = None; self._end_op(); raise
        self.emit("vision", self._vision_json())
        return {"started": True}

    def cmd_hand_align(self, a: dict) -> dict:
        self._require_synced()
        if not self.hand.on:
            raise CommandError("Сначала включи камеру платформы")
        if self.link.state.moving or self.picker.is_busy() or self.hand.busy:
            raise CommandError("Робот занят — дождись остановки")
        self._begin_op("доводка по камере платформы")
        st = self.link.state
        x0, y0, z0 = st.x, st.y, st.z
        self.hand.busy = "align"
        def worker():
            try:
                res = self._hand_align_run(x0, y0, z0)
                if res is None:
                    self.toast("Доводка: печенье не видно", "warn")
                else:
                    self.toast(f"Доводка: робот в ({res[0]:+.1f}, {res[1]:+.1f})", "ok")
            except Exception as exc:
                self.toast(f"Доводка: {exc}", "crit")
                self._log("er", f"Доводка: {exc}")
            finally:
                self.hand.busy = None
                self._end_op()
                self.emit("vision", self._vision_json())
        threading.Thread(target=worker, daemon=True, name="hand-align").start()
        self.emit("vision", self._vision_json())
        return {"started": True}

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
                self.link.info()       # пределы, редуктор, состояние защит
                self.link.request_sag()  # карта просадки нужна пульту: без неё «факт» по
                                         # энкодерам разойдётся с координатами платы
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
        self._motion_cancel.clear()               # новая синхронизация — старая отмена не действует
        return {}

    def cmd_move(self, a: dict) -> dict:
        self._require_synced()
        self._require_free()
        x, y, z = self._num(a, "x"), self._num(a, "y"), self._num(a, "z")
        self._check_point(x, y, z)
        return {"id": self._move_segmented(x, y, z)}

    def cmd_nudge(self, a: dict) -> dict:
        self._require_synced()
        self._require_free()
        st = self.link.state
        dx, dy, dz = self._num(a, "dx", 0), self._num(a, "dy", 0), self._num(a, "dz", 0)
        self._check_point(st.x + dx, st.y + dy, st.z + dz)
        if not st.moving and st.queue == 0:
            return {"id": self._move_segmented(st.x + dx, st.y + dy, st.z + dz)}
        return {"id": self.link.nudge(dx, dy, dz)}

    def cmd_home(self, a: dict) -> dict:
        self._require_synced()
        self._require_free()
        st = self.link.state
        return {"id": self._move_segmented(0.0, 0.0, float(st.z_home))}

    def cmd_stop(self, a: dict) -> dict:
        self._abort_automation("СТОП")          # авто-режим, цикл захвата, автодоводка, наведение, калибровки
        if self.link.connected:
            self.link.stop()
        self._log("wa", "СТОП: очередь очищена, вся автоматика выключена")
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
        """Принять факт с энкодеров как позицию — после ручного сдвига, упора или срыва.

        Синхронизация для этого не нужна: углы плеч плата знает по энкодерам всегда,
        и именно это спасает после упора, когда «SetPos здесь» принял бы цифры из полей.
        """
        self._require_connected()
        st = self.link.state
        if st.moving or st.queue:
            raise CommandError("Робот едет — дождись остановки")
        if a.get("fresh", True):
            before = st.actual_angles
            self.link.verify()                    # свежий замер энкодеров
            for _ in range(25):
                time.sleep(0.08)
                if st.actual_angles and st.actual_angles != before:
                    break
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

    def _abort_automation(self, why: str) -> None:
        """После СТОП/упора/рассинхрона/перезагрузки никакая автоматика продолжать не должна."""
        self._motion_cancel.set()
        try:
            if self.auto_cfg.mode != "off":
                self.auto_cfg.mode = "off"
                self._log("ap", f"Авто-режим выключен: {why}")
            if self.picker.is_busy():
                self.picker.abort(why)
                self._log("ap", f"Цикл захвата прерван: {why}")
            if self.hand_auto.get("on"):
                self._hand_auto_stop.set()
                self.hand_auto.update(on=False, state="off", note=why)
            if self.top_servo.get("on"):
                self._top_servo_stop.set()
        except Exception:
            pass
        self.emit("state", self._state_json())

    def _begin_op(self, name: str) -> None:
        """Взять право на фоновую операцию с движением; вторая одновременно — отказ."""
        with self._op_lock:
            st = self.link.state
            if self._op_name:
                raise CommandError(f"Робот занят: идёт {self._op_name}")
            if st.moving or self.picker.is_busy() or self.hand.busy or self.hand_auto.get("on") or self.top_servo.get("on"):
                raise CommandError("Робот занят — дождись остановки")
            self._motion_cancel.clear()
            self._op_name = name

    def _end_op(self) -> None:
        with self._op_lock:
            self._op_name = None

    def _cancelled(self) -> bool:
        return self._motion_cancel.is_set()

    def cmd_guard(self, a: dict) -> dict:
        """Сторож упора (3.5) и просвет под платформой по дальномеру (3.6)."""
        self._require_connected()
        g = self._num(a, "guard") if a.get("guard") not in (None, "") else None
        r = self._num(a, "retract") if a.get("retract") not in (None, "") else None
        d = self._num(a, "desync") if a.get("desync") not in (None, "") else None
        b = int(self._num(a, "bump")) if a.get("bump") not in (None, "") else None
        f = self._num(a, "floor") if a.get("floor") not in (None, "") else None
        c = self._num(a, "ceil") if a.get("ceil") not in (None, "") else None
        if g is not None and not (0 <= g <= 90):
            raise CommandError("Порог сторожа: 0 (выкл) … 90°")
        if r is not None and not (0.5 <= r <= 20):
            raise CommandError("Отвод: 0.5 … 20°")
        if d is not None and not (5 <= d <= 5000):
            raise CommandError("Рассинхрон: 5 … 5000 имп")
        if f is not None and not (0 <= f <= 1000):
            raise CommandError("Просвет под платформой: 0 (выкл) … 1000 мм")
        if c is not None and not (0 <= c <= 2000):
            raise CommandError("Потолок по просвету: 0 (выкл) … 2000 мм")
        if f is not None and c is not None and c and f >= c:
            raise CommandError("Нижний предел должен быть меньше потолка")
        self.link.set_guard(g, r, d, b, f, c, save=bool(a.get("save")))
        return {}

    def cmd_tof_zero(self, a: dict) -> dict:
        """Привязка дальномера: под платформой сейчас ровно столько миллиметров."""
        self._require_connected()
        if not self.link.state.tof_ok:
            raise CommandError("Дальномер не отвечает")
        if a.get("reset"):                       # убрать поправку монтажа совсем
            self.link.set_guard(tof_off_mm=0.0, save=True)
            return {}
        mm = self._num(a, "mm") if a.get("mm") not in (None, "") else 0.0
        if not (0 <= mm <= 1000):
            raise CommandError("Зазор при привязке: 0 … 1000 мм")
        if self.link.state.tof_raw_mm <= 0:
            raise CommandError("Дальномер не видит цели — привязывать не от чего")
        self.link.tof_zero(mm)
        return {}

    def cmd_sag(self, a: dict) -> dict:
        """Карта просадки по X/Y: загрузка сетки 5×5, включение, запрос текущей."""
        self._require_connected()
        grid = a.get("grid")
        if grid is not None:
            if not isinstance(grid, list) or len(grid) != 49:
                raise CommandError("Карта просадки: нужна сетка 7×7 = 49 значений")
            try:
                grid = [float(v) for v in grid]
            except (TypeError, ValueError):
                raise CommandError("Карта просадки: значения должны быть числами")
            if any(abs(v) > 200 for v in grid):
                raise CommandError("Карта просадки: поправка вне ±200 мм")
        span = self._num(a, "span") if a.get("span") not in (None, "") else None
        if span is not None and not (20 <= span <= 1000):
            raise CommandError("Полусторона карты: 20 … 1000 мм")
        on = bool(a["on"]) if "on" in a else None
        if grid is None and span is None and on is None:
            self.link.request_sag()
            return {}
        self.link.set_sag(grid, span, on, save=bool(a.get("save")))
        return {}

    def cmd_fix(self, a: dict) -> dict:
        """Подогнать позицию по энкодерам один раз."""
        self._require_synced()
        self._require_free()
        return {"id": self.link.fix_now()}

    def cmd_imu_reinit(self, a: dict) -> dict:
        """Переподнять акселерометр: после сбоев шины у него слетают настройки диапазона."""
        self._require_connected()
        self.link.send({"type": "imu_reinit"}, with_id=False)
        return {}

    def cmd_home_ref(self, a: dict) -> dict:
        """Опорная точка драйверов: сюда плечи вернутся сами при подаче питания."""
        self._require_connected()
        self._require_free()
        st = self.link.state
        if st.moving or st.queue:
            raise CommandError("Робот едет — дождись остановки")
        mode = int(self._num(a, "mode", 2))
        speed = int(self._num(a, "speed", 1))
        if mode not in (0, 1, 2) or not (0 <= speed <= 4):
            raise CommandError("Режим: 0 выкл, 1 по направлению, 2 кратчайшим; скорость 0…4")
        self.link.home_ref(bool(a.get("set", True)), mode, speed, int(self._num(a, "dir", 0)))
        where = f"{st.x:.0f} · {st.y:.0f} · {st.z:.0f}" if st.synced else "текущая поза"
        self._log("ap", f"Опорная точка драйверов записана: {where}")
        self.toast(f"Опорная точка записана: {where} — сюда плечи вернутся при включении", "ok")
        return {}

    def cmd_mplyer(self, a: dict) -> dict:
        """Внутреннее дробление шага драйверов."""
        self._require_connected()
        self.link.set_mplyer(bool(a.get("on", True)))
        return {}

    def cmd_tof_check(self, a: dict) -> dict:
        """Сверка позы с дальномером: допуск в мм, 0 — выключить."""
        self._require_connected()
        tol = self._num(a, "tol", 35)
        if not (0 <= tol <= 300):
            raise CommandError("Допуск сверки: 0 (выкл) … 300 мм")
        self.link.set_tof_check(tol, save=bool(a.get("save")))
        return {}

    def cmd_vac_polarity(self, a: dict) -> dict:
        """Реле присоски: включается высоким или низким уровнем."""
        self._require_connected()
        low = bool(a.get("low"))
        self.link.set_vacuum_polarity(low)
        self._log("ap", f"Реле присоски: включение {'низким' if low else 'высоким'} уровнем")
        return {}

    def cmd_tof_reinit(self, a: dict) -> dict:
        """Переподнять дальномер."""
        self._require_connected()
        self.link.send({"type": "tof_reinit"}, with_id=False)
        return {}

    def cmd_imu_zero(self, a: dict) -> dict:
        """Принять текущий наклон платформы за ноль."""
        self._require_connected()
        if not self.link.state.imu_ok:
            raise CommandError("Акселерометр не отвечает")
        self.link.imu_zero()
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
        self._cv_stop.clear()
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
            if self._cv_stop.is_set():                    # пока грузили модель, нажали «стоп»
                try: engine.close()
                except Exception: pass
                self.vision_starting = False
                self._log("ap", "Зрение: запуск отменён")
                self.emit("vision", self._vision_json())
                return
            engine.set_robot_map(self.cam_cal.map_matrix())
            self.engine = engine
            self.vision_starting = False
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
        self._cv_stop.set()
        th = self._cv_thread
        if th and th.is_alive():
            th.join(timeout=3.0)
        self._cv_thread = None
        eng = self.engine
        self.engine = None
        if eng is not None and not (th and th.is_alive()):
            eng.close()                                   # поток жив — закроет сам в finally _cv_loop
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
        eng = self.engine
        try:
            self._cv_loop_body()
        finally:
            if self._cv_stop.is_set() and eng is not None:
                if self.engine is eng:
                    self.engine = None
                try: eng.close()
                except Exception: pass

    def _cv_loop_body(self) -> None:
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
            ok_raw, buf_raw = (cv2.imencode(".jpg", vf.raw, [cv2.IMWRITE_JPEG_QUALITY, 92])
                               if vf.raw is not None else (False, None))
            with self._frame_lock:
                if ok:
                    self._jpeg = buf.tobytes()
                if ok_raw:
                    self._raw_jpeg = buf_raw.tobytes()
                if vf.raw is not None:
                    self._raw_frame = vf.raw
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

    def latest_raw_jpeg(self) -> Optional[bytes]:
        with self._frame_lock:
            return self._raw_jpeg

    def latest_raw_frame(self):
        with self._frame_lock:
            return self._raw_frame

    # ---------- наведение по верхней камере (метка платформы над печеньем)
    def _mark_px(self, near=None, tries: int = 3) -> Optional[tuple]:
        """Центр жёлтой метки платформы в кадре верхней камеры (среднее по нескольким кадрам)."""
        pts = []
        for _ in range(tries):
            fr = self.latest_raw_frame()
            if fr is not None:
                m = find_mark(fr, near)
                if m:
                    pts.append((m["cx"], m["cy"])); near = (m["cx"], m["cy"])
            time.sleep(0.15)
        if not pts:
            return None
        return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))

    def _top_json(self) -> dict:
        t = self.top_servo
        return {"on": t["on"], "state": t["state"], "note": t["note"], "mark": t["mark"],
                "v_px_per_mm": t["v_px_per_mm"], "z_floor": t["z_floor"]}

    def cmd_top_parallax(self, a: dict) -> dict:
        """Замер параллакса: поднимаем платформу на dz и смотрим, на сколько px уехала метка."""
        self._require_synced()
        if not self._cv_alive():
            raise CommandError("Зрение не запущено")
        dz = float(self._num(a, "dz", 40.0))
        z_floor = self._num(a, "z_floor") if a.get("z_floor") not in (None, "") else None
        self._begin_op("замер параллакса")
        st = self.link.state
        if z_floor is not None:
            self.top_servo["z_floor"] = z_floor
        x0, y0, z0 = st.x, st.y, st.z
        self.top_servo.update(on=True, state="parallax", note="замер параллакса")
        def worker():
            try:
                time.sleep(1.0)
                p0 = self._mark_px()
                if p0 is None: raise CommandError("метка платформы не видна")
                if self._cancelled(): raise CommandError("отменено")
                if not self.link.move(x0, y0, z0 - dz, wait=True, timeout=60): raise CommandError("робот не подтвердил подъём")
                time.sleep(1.2); p1 = self._mark_px(near=p0)
                if self._cancelled(): raise CommandError("отменено")
                if not self.link.move(x0, y0, z0, wait=True, timeout=60): raise CommandError("робот не подтвердил возврат")
                if p1 is None: raise CommandError("метка платформы не видна после подъёма")
                v = ((p1[0] - p0[0]) / (-dz), (p1[1] - p0[1]) / (-dz))     # px на мм увеличения Z (вниз)
                self.top_servo["v_px_per_mm"] = [round(v[0], 4), round(v[1], 4)]
                self._save_params()
                self._log("ap", f"Параллакс метки: {v[0]:+.3f}, {v[1]:+.3f} px/мм (подъём на {dz:.0f} мм сдвинул метку на {p1[0]-p0[0]:+.1f}, {p1[1]-p0[1]:+.1f} px)")
                self.toast(f"Параллакс: {v[0]:+.3f} / {v[1]:+.3f} px на мм высоты", "ok")
            except Exception as exc:
                self._log("er", f"Параллакс: {exc}"); self.toast(f"Параллакс: {exc}", "crit")
            finally:
                self.top_servo.update(on=False, state="off", note="")
                self._end_op()
                self.emit("vision", self._vision_json())
        try:
            threading.Thread(target=worker, daemon=True, name="top-parallax").start()
        except BaseException:
            self.top_servo.update(on=False, state="off", note=""); self._end_op(); raise
        return {"started": True}

    def cmd_top_align(self, a: dict) -> dict:
        """Навести платформу над печеньем замкнутым контуром по верхней камере."""
        self._require_synced()
        if not self._cv_alive():
            raise CommandError("Зрение не запущено")
        d = self._det_by_id(a)
        st = self.link.state
        z = float(self._num(a, "z", st.z))
        tol_px = float(self._num(a, "tol_px", 3.0)); max_iter = int(self._num(a, "max_iter", 6))
        self._check_point(st.x, st.y, z)
        self._begin_op("наведение по верхней камере")
        det_id = d.id
        self._top_servo_stop.clear()
        self.top_servo.update(on=True, state="align", note=f"ID {det_id}")
        def worker():
            try:
                res = self._top_align_run(det_id, z, tol_px, max_iter)
                if res is None:
                    self.toast(f"Наведение над ID {det_id}: не сошлось", "warn")
                else:
                    self.toast(f"Платформа над ID {det_id}: ({res[0]:+.1f}, {res[1]:+.1f}), остаток {res[2]:.1f} px", "ok")
            except Exception as exc:
                self._log("er", f"Наведение: {exc}"); self.toast(f"Наведение: {exc}", "crit")
            finally:
                self.top_servo.update(on=False, state="off", note="")
                self._end_op()
                self.emit("vision", self._vision_json())
        try:
            threading.Thread(target=worker, daemon=True, name="top-align").start()
        except BaseException:
            self.top_servo.update(on=False, state="off", note=""); self._end_op(); raise
        return {"started": True}

    def _top_align_run(self, det_id: int, z: float, tol_px: float, max_iter: int):
        st = self.link.state
        v = self.top_servo.get("v_px_per_mm") or [0.0, 0.0]
        z_floor = self.top_servo.get("z_floor")
        if z_floor is None:
            z_floor = float(self.pick_cfg.z_pick)
        # линейная часть привязки: мм робота на мм камеры; мм камеры на px — масштаб движка
        m = self.cam_cal.matrix
        A = [[m[0][0], m[0][1]], [m[1][0], m[1][1]]]
        try:
            mm_per_px = self.engine.cfg.camera_height_mm * 1.2 / self.engine.cfg.frame_width
        except Exception:
            mm_per_px = 0.75
        x, y = st.x, st.y
        near = None; best = None
        for it in range(max_iter + 1):
            if self._top_servo_stop.is_set() or self._cancelled():
                return best
            time.sleep(1.2 if it else 0.6)
            det = next((d for d in self._dets if d.id == det_id), None)
            if det is None:
                self._log("wa", f"Наведение: печенье ID {det_id} пропало из кадра"); return best
            mark = self._mark_px(near=near)
            if mark is None:
                self._log("wa", "Наведение: метка платформы не видна"); return best
            near = mark; self.top_servo["mark"] = [round(mark[0], 1), round(mark[1], 1)]
            # где должна быть метка, когда платформа над печеньем: печенье минус параллакс на разницу высот
            exp = (det.x_px - v[0] * (z_floor - z), det.y_px - v[1] * (z_floor - z))
            err = (exp[0] - mark[0], exp[1] - mark[1]); e = (err[0] ** 2 + err[1] ** 2) ** 0.5
            if best is None or e < best[2]:
                best = (x, y, e)
            self._log("ap", f"Наведение {it}: метка ({mark[0]:.0f},{mark[1]:.0f}), цель ({exp[0]:.0f},{exp[1]:.0f}), промах {err[0]:+.0f}/{err[1]:+.0f} px")
            self.top_servo["note"] = f"ID {det_id}: промах {e:.0f} px"
            self.emit("vision", self._vision_json())
            if e <= tol_px or it == max_iter:
                return best
            cx_mm, cy_mm = err[0] * mm_per_px, err[1] * mm_per_px          # в «мм камеры»
            dx = A[0][0] * cx_mm + A[0][1] * cy_mm
            dy = A[1][0] * cx_mm + A[1][1] * cy_mm
            n = (dx * dx + dy * dy) ** 0.5
            k = 0.7 if it == 0 else 0.85
            if n > 25.0:
                k *= 25.0 / n
            x, y = x + dx * k, y + dy * k
            self._check_point(x, y, z)
            if self._top_servo_stop.is_set() or self._cancelled():
                return best
            if not self.link.move(x, y, z, wait=True, timeout=60):
                raise CommandError("робот не подтвердил сдвиг")
        return best

    def cmd_top_stop(self, a: dict) -> dict:
        self._top_servo_stop.set()
        return {}

    # ---------- длинные ходы: отрезки по segment_mm (прошивка ведёт прямую в углах моторов, не в XYZ)
    def _move_segmented(self, x: float, y: float, z: float) -> Optional[int]:
        """Ход к точке с нарезкой длинных ходов (см. DeltaLink.move_segmented)."""
        return self.link.move_segmented(x, y, z, float(self.segment_mm or 0), check=self._check_point)

    def _require_free(self) -> None:
        """Ручной ход во время цикла захвата или доводки вклинился бы в их очередь."""
        if self.picker.is_busy():
            raise CommandError("Идёт цикл захвата — сначала СТОП")
        if self.hand.busy or self._op_name or self.hand_auto.get("on") or self.top_servo.get("on"):
            raise CommandError(f"Идёт {self._op_name or 'автоматика'} — сначала СТОП")

    # ---------- авто-режим и параметры захвата
    def cmd_pick_params(self, a: dict) -> dict:
        # правим копию; в рабочий конфиг — только целиком и только после проверки
        new = dataclasses.replace(self.pick_cfg)
        for key in ("z_approach", "z_pick", "drop_x", "drop_y"):
            if a.get(key) not in (None, ""):
                setattr(new, key, self._num(a, key))
        if "drop_z" in a:
            new.drop_z = self._num(a, "drop_z") if a.get("drop_z") not in (None, "") else None
        if "use_vacuum" in a:
            new.use_vacuum = bool(a["use_vacuum"])
        if "firmware_cycle" in a:
            new.firmware_cycle = bool(a["firmware_cycle"])
        if "align_before_pick" in a:
            new.align_before_pick = bool(a["align_before_pick"])
        xy_limit = self._num(a, "xy_limit") if a.get("xy_limit") not in (None, "") else None
        min_conf = self._num(a, "min_conf") if a.get("min_conf") not in (None, "") else None
        if xy_limit is not None and not (10 <= xy_limit <= 2000):
            raise CommandError("Предел XY: 10 … 2000 мм")
        if min_conf is not None and not (0 <= min_conf <= 1):
            raise CommandError("Мин. conf: 0 … 1")
        problem = new.validate(*self._zrange())
        if problem:
            raise CommandError(problem)
        if self.picker.is_busy():
            self._log("wa", "Параметры захвата применены во время цикла: оставшиеся шаги пойдут по новым значениям")
        for f in dataclasses.fields(new):
            setattr(self.pick_cfg, f.name, getattr(new, f.name))
        if xy_limit is not None:
            self.auto_cfg.xy_limit_mm = xy_limit
        if min_conf is not None:
            self.auto_cfg.min_conf = min_conf
        st = self.link.state
        self._save_params()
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
        if mode != "off":
            self._motion_cancel.clear()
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
            self.engine.set_robot_map(self.cam_cal.map_matrix())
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

    def cmd_cam_cal_add(self, a: dict) -> dict:
        """Точка привязки по готовым числам: камера (vx,vy) мм → робот (rx,ry) мм. Для авто-калибровки."""
        vx = self._num(a, "vx"); vy = self._num(a, "vy")
        rx = self._num(a, "rx"); ry = self._num(a, "ry")
        self.cam_cal.points.append(CamPoint(vx=vx, vy=vy, rx=rx, ry=ry, det_id=int(self._num(a, "det_id", 0))))
        self.cam_cal.pending = None
        self._cam_cal_changed()
        d = self.cam_cal.describe()
        self._log("ap", f"Привязка камеры: точка {d['n']}: камера ({vx:+.0f}, {vy:+.0f}) → робот ({rx:+.0f}, {ry:+.0f})")
        return d

    def cmd_pixel_to_mm(self, a: dict) -> dict:
        """Пиксель кадра → мм камеры той же формулой, что и у детекций."""
        if not self._cv_alive():
            raise CommandError("Зрение не запущено")
        x, y = self.engine.pixel_to_robot_mm(self._num(a, "px"), self._num(a, "py"))
        return {"vx": x, "vy": y}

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
        self._require_free()
        d = self._det_by_id(a)
        if not self.auto.in_workspace(d.x_mm, d.y_mm):
            raise CommandError(f"({d.x_mm:+.1f}, {d.y_mm:+.1f}) мм вне предела ±{self.auto_cfg.xy_limit_mm:.0f}")
        self._move_segmented(d.x_mm, d.y_mm, self.pick_cfg.z_approach)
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
        self._motion_cancel.clear()
        if not self.picker.start(d.x_mm, d.y_mm, d.id):
            raise CommandError("Команда захвата не ушла")
        self.auto.picked_ids.add(d.id)
        self._log("ap", f"[PICK] ID={d.id} → ({d.x_mm:+.1f}, {d.y_mm:+.1f})")
        return {}

    # ---------- фон: слежение за энкодерами
    def _follow_loop(self) -> None:
        while not self._bg_stop.wait(FOLLOW_PERIOD):
            if self.follow and self.link.connected and not self.link.state.moving:
                self.link.request_drivers()

    def _sensor_loop(self) -> None:
        """Дальномер и акселерометр: дважды в секунду, пока плата на связи."""
        while not self._bg_stop.wait(0.5):
            if not self.link.connected or self.link.simulated:
                continue
            try:
                self.link.request_imu()
                self.link.request_tof()
            except Exception:
                pass

    def _pick_ticker(self) -> None:
        """Активный цикл захвата обслуживается всегда — не только в авто-режиме и не только по кадрам."""
        while not self._bg_stop.wait(0.1):
            try:
                if self.picker.is_busy():
                    msg = self.picker.tick()
                    if msg:
                        self._log("ap", msg)
                        self._emit_state()
            except Exception as exc:
                self._log("er", f"Цикл захвата: {exc}")
                self.picker.abort()

    def _on_pick_finish(self, cookie_id, ok: bool, error: str) -> None:
        """Результат цикла: в «взятые» попадают только подтверждённые."""
        self.auto.in_flight_id = None
        if ok and cookie_id is not None:
            self.auto.picked_ids.add(cookie_id)
            self._log("ap", f"[PICK] ID={cookie_id}: цикл завершён")
        elif not ok:
            self._log("er", f"[PICK] ID={cookie_id}: цикл не выполнен — {error}")
            self.toast(f"Захват ID {cookie_id} не выполнен: {error}", "crit")
        self._emit_state()

    def shutdown(self) -> None:
        self._abort_automation("выход")
        self._bg_stop.set()
        self._stop_vision_auto()
        try:
            self.hand.stop()
        except Exception:
            pass
        if self.link.connected:
            try:
                self.link.stop()
            except Exception:
                pass
        self.link.disconnect()
