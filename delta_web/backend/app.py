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
import math
import queue
import threading
import time
import types
from typing import Any, Callable, Optional

import cv2
import numpy as np

from robot_control.delta_link import DeltaLink, find_arduino, is_system_port, list_serial_ports
from robot_control.pick_machine import AutoConfig, AutoController, PickConfig, PickMachine
from robot_control.calibration import CalPoint, ZCalibration
from robot_control.delta_kinematics import GEOMETRY_DEFAULTS
from robot_control import pose_keeper
from computer_vision.vision_engine import Detection, HudInfo, VisionConfig, VisionEngine, available_models, id_color
from computer_vision.multi_cam import (ROLES, CamObs, DemoWorld, Fuser, MarkerTracker, PlaneMap, draw_overlay, find_aruco,
                                       fit_projection, handedness, list_cameras, make_thumb, match_layouts, mm_per_px,
                                       plane_pairs, port_label, project, rig_offsets, thumb_decode, thumb_encode,
                                       thumb_score, track_marker)
# точка привязки камеры; CalPoint — это точка калибровки Z (верх/низ), имена не путать
from computer_vision.multi_cam import CalPoint as CamPoint
from computer_vision.multi_cam import _undistort
from computer_vision.compute_device import detect_devices
from computer_vision.cup_guide import CupGuideFile, draw_cup_guide, pixel_to_plane
from computer_vision.hand_cam import HandCam
from computer_vision.platform_mark import find_mark

VISION_EVENT_PERIOD = 0.10      # с — как часто слать детекции в браузер
JPEG_QUALITY = 78
PREVIEW_W = 960                 # ширина кадра камеры в пульте (детекция идёт по полному кадру)
SPREAD_LIMIT_MM = 20.0          # камеры расходятся сильнее — авто-режим такое печенье не берёт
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
        # отмена парковки по простою: снимает только запуск парковки, другие команды её не сбрасывают
        self._idle_abort = threading.Event()
        # право на фоновую операцию с движением выдаётся атомарно, до старта потока
        self._op_lock = threading.Lock()
        self._op_name: Optional[str] = None
        self.segment_mm = 50.0                 # длинные ходы режем на отрезки (провисание по Z ≤ 0.7 мм)
        self.params_path = Path(__file__).resolve().parent.parent / "pick_params.json"
        self._load_params()
        self.picker.aligner = self._hand_aligner
        self.picker.on_finish = self._on_pick_finish
        self.picker.mover = lambda x, y, z: self.link.move_segmented(x, y, z, self.segment_mm, check=self._check_point)
        self.picker.guard = self._pick_guard
        self._pick_guard_saved: Optional[tuple] = None
        # авто-режим не начинает ход, пока робот занят операцией (определение позы, калибровки)
        self.auto.hold = lambda: bool(self._op_name) or self._pose_busy

        self._clients: list[queue.Queue] = []
        self._clients_lock = threading.Lock()
        self.log: collections.deque = collections.deque(maxlen=600)
        self.errors: collections.deque = collections.deque(maxlen=20)

        # зрение: верхние камеры A, B… Каждая детектит сама, слияние сводит их в общие печенья
        self.engines: dict[str, VisionEngine] = {}
        self._cv_thread: Optional[threading.Thread] = None
        self._cv_stop = threading.Event()
        self._cv_commands: queue.Queue = queue.Queue()
        self._frame_lock = threading.Lock()
        self._cam_jpeg: dict[str, bytes] = {}         # кадр для пульта (с разметкой) по камерам
        self._cam_raw: dict[str, Any] = {}            # последний сырой кадр (ndarray) по камерам
        self._cam_raw_t: dict[str, float] = {}
        self._cam_dets: dict[str, list] = {}          # детекции каждой камеры (с общими ID)
        self._cam_stat: dict[str, dict] = {}
        self._cam_note: dict[str, str] = {}           # предупреждения: переткнули, сдвинули
        self._ident_checked = False
        self._dets: list = []                         # общие печенья: их видят авто-режим и таблица
        # цель «ехать»/«захватить»: над печеньем платформа закрывает его от верхней камеры, и строка
        # пропадает — точка остаётся здесь (печенья лежат, пока их не возьмут)
        self._target: Optional[dict] = None
        self._fps = 0.0
        self._last_vision_emit = 0.0
        self.vision_cfg: dict[str, Any] = {"cams": [0, 1], "model": "medium", "conf": 0.40, "cam_h": 400.0,
                                           "device": "auto", "demo": False, "res": "1920x1080", "imgsz": 960}
        self.vision_starting = False
        self.vision_error: Optional[str] = None       # зрение не запустилось
        self.vision_stopped: Optional[str] = None     # запустилось, но остановилось само (камера отпала)
        self._cv_session = 0                          # номер запуска: старый поток после стопа ничего не публикует
        self.fuser = Fuser()
        self.cams_path = Path(__file__).resolve().parent.parent / "cameras.json"
        self.cam_roles: dict[str, dict] = {}          # роль → {index, uid, name}: какая камера где висит
        self.cam_maps: dict[str, PlaneMap] = {}       # роль → привязка «пиксель → мм робота» (файл)
        self.demo_maps: dict[str, PlaneMap] = {}      # в демо — свои, в памяти
        self.demo_world: Optional[DemoWorld] = None
        self.cam_marks: dict[str, dict] = {}          # отмеченное печенье по камерам: ждём «схват над ним»
        self.autocal: dict = {"state": "off", "i": 0, "n": 0, "note": ""}     # автопривязка по метке на платформе
        self.cam_overlay = {"grid": True, "points": True, "others": True, "cup": True}
        # «куда сядет присоска» на камере платформы: модель снимает tools/cup_guide_fit.py
        self.cup_guide = CupGuideFile(Path(__file__).resolve().parent.parent / "cup_guide.json")
        self._cup_info: dict[str, dict] = {}          # роль → {clear, seen} с последнего кадра
        self._aim_marks: dict[str, dict] = {}         # роль → мишень наведения кликом (cmd_aim) на кадре
        self._load_cams()

        # отключение моторов по простою: удержание платформы часами греет моторы
        self.idle_path = Path(__file__).resolve().parent.parent / "idle.json"
        self._load_idle()
        self._idle_last = time.monotonic()            # последнее действие (команда, ход, операция)
        self._idle_warned = False
        self._idle_blocked = ""                       # не вышло отключить — ждём действия; текст — почему
        self._idle_running = False                    # идёт парковка с отключением
        self._idle_thread: Optional[threading.Thread] = None
        self._idle_spot_cache: Optional[dict] = None  # где и докуда опустится платформа (для пульта)
        self._idle_spot_t = 0.0
        self._idle_err = ""

        # калибровка / диагностика
        self._drv_wait: Optional[str] = None
        self.drivers: dict = {}
        self._cal_pending_z: Optional[float] = None
        self.cal_quick_gear: Optional[float] = None
        self.follow = False
        # поза сама (см. «поза по измерениям»): что известно о позе — для пульта
        self.pose_state: dict = {"phase": "unknown", "msg": "", "src": "", "t": 0.0}
        self._pose_lock = threading.Lock()
        self._pose_timer: Optional[threading.Timer] = None
        self._pose_busy = False
        self._pose_reason = ""
        self._pose_again: Optional[str] = None
        self._enc_ref_ok = False                     # опора «счёт энкодера ↔ угол плеча» проверена и не ломалась
        self._synced_t = 0.0                         # когда плата последний раз сказала position_synced
        self._board_err: Optional[tuple] = None      # (код ошибки платы, время)
        self._cam_mute: Optional[tuple] = None       # здесь камера A уже спорила зря — не дёргать снова
        self._pose_fails = 0                         # плата подряд не приняла позу — дальше не повторять сам
        # уборка всех печений (кнопка на вкладке «Зрение»): авто-режим «захват» + скорость + сам заканчивает
        self.clean: dict = {"on": False, "speed": getattr(self, "_clean_speed0", "mid"), "start": 0, "msg": "",
                            "idle_since": 0.0, "inv": [], "looks": 0, "look_t": 0.0, "look_xy": None}
        self._pose_again_mon = False                 # отложенная просьба — сверка в покое (без тревог)
        self._pose_monitor_req = False
        self._pose_last_adopt = False                # последняя поза принята adopt (энкодеры не тронуты)
        self._tof_mute: Optional[tuple] = None       # (x, y, z, просвет): здесь дальномер уже спорил зря
        self._cal_session = False                    # идёт калибровка редуктора по энкодерам драйверов
        self._test_running = False                   # тест моторов: позу — после него
        self._bg_stop = threading.Event()
        self._pick_thread = threading.Thread(target=self._pick_ticker, daemon=True, name="pick-ticker")
        self._sensor_thread = threading.Thread(target=self._sensor_loop, daemon=True, name="sensors")
        self._pick_thread.start()
        self._sensor_thread.start()
        self._follow_thread = threading.Thread(target=self._follow_loop, daemon=True)
        self._follow_thread.start()
        self._idle_loop_thread = threading.Thread(target=self._idle_loop, daemon=True, name="idle")
        self._idle_loop_thread.start()
        self._pose_mon_thread = threading.Thread(target=self._pose_monitor_loop, daemon=True, name="pose-monitor")
        self._pose_mon_thread.start()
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
            self._board_err = (str(msg["error"]), time.time())
            self._log("er", f"Плата: {msg['error']}" + (f" (id {msg['id']})" if "id" in msg else ""))
            if msg["error"] == "NEED_SETPOS":
                self.toast("Плата не знает позу — координатные команды отклоняются; определяю позу", "warn")
                self._pose_request("плата без позы", 1.0)
            elif msg["error"] == "MOVE_TIMEOUT":
                self.toast("Драйверы не подтвердили ход: плата остановилась, очередь очищена; определяю позу", "crit")
                self._abort_automation("ход не подтверждён драйверами")
                self._pose_request("ход не подтверждён", 1.0)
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
            self._log("wa", f"Поза после перезагрузки не восстановлена платой: {why} — определяю по датчикам")
        if msg.get("status") == "ready":
            # опора энкодеров цела, только если плата сама восстановила позу; иначе — проверять камерой
            self._enc_ref_ok = bool(msg.get("synced"))
            if time.time() - getattr(self.link, "connected_at", 0.0) < 6.0:
                self._log("ap", f"Плата загрузилась после открытия порта (сброс: {msg.get('reset', '?')})")
            else:
                self._log("wa", f"Плата перезагрузилась (причина: {msg.get('reset', '?')}) — синхронизация потеряна, определяю позу")
                self.toast("Плата перезагрузилась — определяю позу по датчикам", "crit")
                self._abort_automation("перезагрузка платы")
            # сверка позы с дальномером в плате не знает про коробку (над крышкой — ложный tof_desync, и так по
            # кругу); её делает пульт в покое (_pose_monitor_loop) — в плате выключаем до перезагрузки, без записи
            self.link.set_tof_check(0.0)
            # при каждом запуске: поза по энкодерам, камере A и дальномеру (и проверка восстановленной платой)
            self._pose_request("запуск платы", 2.5)
        if ev == "stall":
            st = self.link.state
            how = ("на подъёме — стоп без отвода (вниз к коробке не отводит)" if msg.get("ascent")
                   else f"отводит плечи вверх на {msg.get('retract_deg', '?')}°")
            self._log("er", f"УПОР: {st.last_stall}. Плата остановила моторы, {how}; синхронизация сброшена")
            self.toast(f"Упор! {st.last_stall}. Позу восстановлю по энкодерам сам — SetPos не нажимай", "crit")
            self._abort_automation("упор")
        elif ev == "desync":
            st = self.link.state
            self._log("wa", f"Рассинхрон: {st.last_stall}")
            self.toast("Валы сдвинулись в покое (рукой или перезагрузка драйверов) — определяю позу по датчикам", "warn")
            self._abort_automation("рассинхрон")
            self._pose_request("валы сдвинулись в покое", 1.5)
        elif ev == "floor":
            st = self.link.state
            if msg.get("why") == "block":
                self._log("wa", f"Защита по просвету: {st.last_floor}")
                self.toast(f"Ход вниз отклонён: {st.last_floor}", "warn")
            else:
                self._log("er", f"ЗАЩИТА ПО ПРОСВЕТУ: {st.last_floor}. Плата остановила ход и отводит плечи вверх")
                self.toast(f"Мало места под платформой ({msg.get('mm', '?')} мм) — стоп и отвод вверх; позу восстановлю сам", "crit")
                self._abort_automation("просвет под платформой")
        elif ev == "ceil":
            st = self.link.state
            if msg.get("why") == "block":
                self._log("wa", f"Потолок: {st.last_floor}")
                self.toast(f"Подъём отклонён: {st.last_floor}", "warn")
            else:
                self._log("er", f"ПОТОЛОК: {st.last_floor}. Плата остановила подъём")
                self.toast(f"Платформа дошла до потолка ({msg.get('mm', '?')} мм) — стоп; позу восстановлю сам", "crit")
                self._abort_automation("потолок по просвету")
        elif ev == "tof_desync":
            self._log("er", f"Поза разошлась с дальномером: ждали просвет {msg.get('expect')} мм, датчик показывает {msg.get('mm')} — синхронизация сброшена")
            self.toast(f"Просвет {msg.get('mm')} вместо {msg.get('expect')} мм — проверяю позу энкодерами, камерой и дальномером", "crit")
            self._abort_automation("просвет разошёлся с позой")
            if time.time() - self._synced_t < 10.0:
                self._pose_fails += 1                # сразу после нашей же позы — не крутить круг
                if self._pose_fails >= 3:
                    self._pose_set("need_cal", "Плата раз за разом не соглашается с позой по дальномеру. " + self.POSE_CAL_HINT)
                    return self.emit("msg", msg)
            self._pose_request("дальномер разошёлся с позой", 1.0)
        elif ev == "crash_where":
            names = {1: "опрос драйверов RS485", 2: "завершение движения", 3: "отвод после упора", 4: "успокоение",
                     5: "очередь", 6: "энкодеры", 7: "дальномер", 71: "подъём дальномера", 72: "чтение дальномера",
                     8: "гироскоп", 81: "подъём гироскопа", 82: "чтение гироскопа", 9: "сверка с дальномером",
                     10: "приём команд", 11: "команда с компьютера", 0: "конец цикла"}
            c = msg.get("crumb")
            self._log("er", f"Плата висела на шаге {c} ({names.get(c, '?')}), последняя команда: «{msg.get('last_cmd') or '—'}»")
        elif ev == "tof_crashed":
            self._log("er", "Прошлый подъём дальномера уронил плату (плохой контакт) — дальномер не поднят, защита по просвету выключена. "
                            "Почини провод и нажми «переподнять датчики»")
            self.toast("Дальномер не поднят: в прошлый раз он уронил плату — проверь провода", "crit")
        elif ev == "tof_fail":
            self._log("wa", f"Дальномер не поднялся (попытка {msg.get('n')}, {msg.get('ms')} мс) — проверь провода")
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
            self._pose_request("упор", 0.5)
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
            self._cal_session = False
            self.link.setpos(0.0, 0.0, z, wait=0)
            self.toast(f"Калибровка записана в плату, SetPos на z={z:.1f}", "ok")
            self.emit("cal", self._cal_json())
        if status == "position_synced":
            self._synced_t = time.time()
            self._enc_ref_ok = True              # плата приняла позу — от неё и считаем дальше
        if status == "stopped":
            # энкодеры считают и через СТОП — поза по ним, сверка камерой и дальномером
            self._pose_request("СТОП", 1.0)
        elif status == "raw_moving" and not self._op_name:
            # сырой ход — джоги калибровки и проверка направлений: позу после них не трогаем сами
            self.toast("Синхронизация сброшена сырым ходом — «Определить позу», когда закончишь", "warn")
        if self._test_running and msg.get("event") == "done" and not self.link.state.queue:
            self._test_running = False
            self._pose_request("тест моторов", 1.0)
        if status == "verify":
            if self.link.state.synced:
                self.emit("verify", {"ok": bool(msg.get("ok"))})
            elif not self._pose_busy:
                # без позы сравнивать не с чем; углы при этом свежие — их берёт «Определить позу»
                self.toast("Энкодеры прочитаны. Сравнение с заданием — когда поза определится", "")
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
        if self.link.supports_adopt():           # 3.8: опора энкодеров не трогается
            self.link.adopt(x, y, z)
        else:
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

    # ══════════════════════════════════════════════════════ поза сама: по измерениям, без «объявленных» точек
    # Синхронизацию сбрасывают упор, СТОП, raw-ход, сдвиг рукой, перезагрузка платы. Опора «счёт энкодера ↔
    # угол плеча» при этом почти всегда цела, и поза по энкодерам верна — сверяем её с камерой A (метки
    # платформы) и дальномером и принимаем без SetPos. Ничего не сходится — мини-калибровка: платформу в кадр.
    # SetPos по полям — запасной путь: он обнуляет энкодеры в объявленной точке, и ошибка в ней ломает всё.
    POSE_CAL_HINT = ("«Поднять и найти» — робот сам поднимется (только вверх), пока камера A не увидит метки, и "
                     "определит позу. Или рукой: придержи платформу, «Отпустить моторы», поставь её над коробкой "
                     "(метки на платформе в кадре камеры A, печенья не задевать), «Включить моторы»")
    POSE_LIFT_MAX = 200.0        # мм по дальномеру: выше «Поднять и найти» сам не поднимает
    PLATFORM_MARK_MM = 28.5      # сторона меток платформы (5/6/7) по кадрам A с известной позой 2026-10-07: 27,7…29,4
    POSE_MONITOR_S = 2.0         # пока робот стоит — сверка позы с дальномером и камерой A
    POSE_STRIKES = 3             # столько расхождений подряд — поза под сомнением
    POSE_MON_TOF_TOL = 30.0      # мм: датчик в углу — у края коробки видит то пол, то крышку
    POSE_MON_CAM_TOL = 12.0      # мм: камера ±2,4 над коробкой, к краям зоны хуже
    POSE_MON_AREA = 250.0        # камеру сверяем только над рабочей зоной (|x|, |y| ≤): дальше её точность не мерили

    def _pose_set(self, phase: str, msg: str, src: str = "") -> None:
        self.pose_state = {"phase": phase, "msg": msg, "src": src, "t": round(time.time(), 1)}
        self._emit_state()

    def _pose_request(self, reason: str, delay: float = 1.0, monitor: bool = False) -> None:
        """Определить позу в фоне. Просьбы, пришедшие, пока ждём или определяем, сливаются в одну.
        monitor — просьба сверки в покое: без тревог, камеры сама не запускает."""
        if not self.link.connected:
            return
        if self._cal_session:
            # калибровка редуктора меряет энкодеры драйверов — SetPos их обнулил бы посреди замера
            self._pose_set("calibration", "Идёт калибровка редуктора — поза не трогается; после «Применить» "
                                          "или «Сбросить» определится сама")
            return
        with self._pose_lock:
            if self._pose_busy:
                if not (monitor and self._pose_again):
                    self._pose_again, self._pose_again_mon = reason, monitor
                return
            if self._pose_timer is not None:
                self._pose_timer.cancel()
                monitor = monitor and self._pose_monitor_req   # обычная просьба важнее сверки
            self._pose_reason, self._pose_monitor_req = reason, monitor
            t = threading.Timer(delay, self._pose_run)
            t.daemon = True
            self._pose_timer = t
            t.start()
        if not monitor:
            self._pose_set("checking", f"Определяю позу ({reason})…")

    def _pose_cancel(self) -> None:
        with self._pose_lock:
            if self._pose_timer is not None:
                self._pose_timer.cancel()
            self._pose_timer, self._pose_again = None, None

    def _pose_run(self) -> None:
        with self._pose_lock:
            self._pose_timer = None
            if self._pose_busy:
                return
            self._pose_busy = True
            reason, monitor = self._pose_reason, self._pose_monitor_req
        try:
            self._pose_once(reason, monitor)
        except Exception as exc:
            self._log("er", f"Поза ({reason}): {exc}")
            self._pose_set("lost", f"Позу определить не удалось: {exc}")
        finally:
            with self._pose_lock:
                self._pose_busy = False
                again, self._pose_again = self._pose_again, None
                again_mon = self._pose_again_mon
            if again and self.link.connected:
                self._pose_request(again, 1.0, monitor=again_mon)
            elif not self.link.connected:
                self._pose_set("unknown", "")

    def _pose_once(self, reason: str, monitor: bool = False) -> None:
        link, st = self.link, self.link.state
        t_end = time.time() + 30.0
        while True:                              # покой: не едет, очереди нет, ни операций, ни автоматики
            if not link.connected:
                self._pose_set("unknown", "")
                return
            if not self._idle_busy():
                break
            if time.time() > t_end:
                if not monitor:
                    self._pose_set("lost", "Робот занят (ход, авто-режим или операция) — поза не определена; "
                                           "нажми «Определить позу», когда он освободится")
                return
            time.sleep(0.3)
        if not st.motors_held:
            self._pose_set("released", "Моторы отпущены — поза определится сама, когда их включат")
            return
        try:
            self._begin_op("определение позы")
        except CommandError:
            with self._pose_lock:
                self._pose_again, self._pose_again_mon = reason, monitor   # кто-то успел занять робота — после него
            return
        try:
            if (not monitor and not self._cv_alive() and not self.vision_starting and not self._cv_stopping()
                    and not link.simulated and self.vision_cfg.get("cams") and not self.vision_cfg.get("demo")):
                try:                             # без камеры A после перезагрузки платы позу не проверить
                    self.cmd_vision_start({})
                    self._log("ap", "Зрение запущено само — камера A проверит позу по меткам платформы")
                except CommandError as exc:
                    self._log("wa", f"Зрение само не запустилось: {exc} — поза только по энкодерам и дальномеру")
                t_v = time.time() + 25.0
                while self.vision_starting and time.time() < t_v:
                    time.sleep(0.3)
            t_meas = time.time()
            m = self._pose_measure()
            dec = pose_keeper.decide(m)
            checks = "; ".join(dec.checks) or "сверять не с чем"
            if dec.pose is None:
                if monitor and st.synced:
                    # сверка в покое не подтвердила, но и заменить нечем: позу не трогаем, здесь больше не дёргаем
                    self._pose_mute(m)
                    self._pose_set("suspect", f"Поза под сомнением: {dec.why}. Робот работает дальше; "
                                              f"если промахивается — «Определить позу»")
                    self._log("wa", f"Сверка позы ({reason}): {dec.why}. {checks}")
                    return
                self._pose_set("need_cal", f"Нужна мини-калибровка: {dec.why}. {self.POSE_CAL_HINT}")
                self._log("wa", f"Поза ({reason}) не определена: {dec.why}. Сверка: {checks}")
                self.toast(f"Поза не определена: {dec.why} — нужна мини-калибровка (подсказка в пульте)", "crit")
                return
            x, y, z = dec.pose
            if dec.keep and st.synced:
                self._enc_ref_ok = True
                self._pose_fails = 0
                if dec.why or dec.tof_odd:
                    self._pose_mute(m)
                self._pose_set("ok", f"Поза подтверждена: {x:+.0f} · {y:+.0f} · {z:.0f} ({dec.src})"
                               + (f". {dec.why}" if dec.why else ""), dec.src)
                self._log("ap" if not dec.why else "wa", f"Поза ({reason}) подтверждена, без изменений. Сверка: {checks}")
                return
            res = self._pose_apply(dec.pose, dec.src, t_meas, m.enc)
            if res == "retry":                   # за замер что-то сдвинулось или занялось — меряем заново
                with self._pose_lock:
                    self._pose_again, self._pose_again_mon = reason, monitor
                return
            if res != "ok":
                self._pose_fails += 1
                if self._pose_fails >= 3:            # плечи всё время едут или плата упирается — не крутиться
                    with self._pose_lock:
                        self._pose_again = None
                    self._pose_set("need_cal", "Плата трижды не приняла позу. " + self.POSE_CAL_HINT)
                    self.toast("Плата не принимает позу — нужна мини-калибровка (подсказка в пульте)", "crit")
                    return
                self._pose_set("lost", "Плата не приняла позу — меряю заново")
                with self._pose_lock:
                    self._pose_again, self._pose_again_mon = reason, monitor
                return
            self._pose_fails = 0
            if dec.why or dec.tof_odd:
                self._pose_mute(m, (x, y, z))
            how = "adopt, энкодеры драйверов не тронуты" if self._pose_last_adopt else "SetPos в измеренной точке"
            self._pose_set("ok", f"Поза определена: {x:+.0f} · {y:+.0f} · {z:.0f} ({dec.src})"
                           + (f". {dec.why}" if dec.why else ""), dec.src)
            self._log("ap", f"Поза ({reason}): {x:+.1f} · {y:+.1f} · {z:.1f} по {dec.src} ({how}). Сверка: {checks}")
            self.toast(f"Поза восстановлена сама: {x:+.0f} · {y:+.0f} · {z:.0f} ({dec.src})", "ok")
        finally:
            self._end_op()
            self._emit_state()

    def _pose_mute(self, m, pose: Optional[tuple] = None) -> None:
        """Здесь дальномер/камера уже спорили, а поза подтвердилась (или заменить нечем) — сверка в покое
        их не трогает, пока платформа стоит тут и показания те же."""
        st = self.link.state
        p = pose or (float(st.x), float(st.y), float(st.z))
        self._tof_mute = (p[0], p[1], p[2], m.tof)
        self._cam_mute = (p[0], p[1])
    def _fresh_angles(self, timeout: float = 2.0) -> Optional[tuple]:
        """Свежие углы плеч по энкодерам (verify), None — плата не ответила."""
        st = self.link.state
        t0 = time.time()
        self.link.verify()
        while time.time() - t0 < timeout:
            if st.enc_t > t0 and st.actual_angles:
                return tuple(st.actual_angles)
            time.sleep(0.05)
        return None

    def _pose_measure(self) -> "pose_keeper.Measures":
        st = self.link.state
        box = getattr(self, "box", None)
        box_h = float(box["height"]) if box else 110.0
        fl = float(st.floor_level or 0.0)
        t_still = time.time()
        enc, prev = None, None
        for _ in range(4):                       # два одинаковых замера подряд: плечи стоят (после упора — отвод)
            ang = self._fresh_angles()
            if ang is None:
                break
            if prev is not None and max(abs(ang[i] - prev[i]) for i in range(3)) < 0.05:
                if st.actual_xyz is not None:
                    enc = tuple(round(float(v), 2) for v in st.actual_xyz)
                break
            prev = ang
            t_still = time.time()
            time.sleep(0.3)
        tof = None
        if fl > 0:
            c = self._tof_clearance(n=8, dt=0.12, need=4)
            tof = float(c) if c is not None else None
        heights = []
        if enc is not None and fl > 0:
            heights.append(fl - enc[2])
        if tof is not None:
            heights += [tof, tof + box_h]
        cam = self._cam_platform_solve(heights, after=t_still) if heights else None
        board = (float(st.x), float(st.y), float(st.z)) if st.synced else None
        # опора цела: проверяли сами — или плата сама вернула позу по счётчикам драйверов (её «ready» при
        # открытии порта часто теряется, но status/info приходят: synced и enc_ref); 3.8 сама знает, жива ли опора
        trusted = (self._enc_ref_ok or (st.synced and st.enc_ref is True)) and st.enc_ref is not False
        return pose_keeper.Measures(floor=fl, box_h=box_h, enc=enc, enc_trusted=trusted, enc_kept=st.enc_ref is True,
                                    tof=tof, cam=cam, board=board)

    def _cam_platform_solve(self, heights: list, after: Optional[float] = None, wait: float = 6.0,
                            guess: Optional[tuple] = None) -> Optional["pose_keeper.Cam"]:
        """
        Метки платформы в кадрах неподвижных камер → pose_keeper.Cam или None (меток < 2).
        Высота меток над полом неизвестна точно: решаем на каждой из heights (по энкодерам, пол и крышка
        под дальномером) — по невязкам камера сама скажет, на какой они (Cam.height_says); h_free —
        высота из самой расстановки меток (≥ 3 метки). after — кадр снят после этого момента (робот стоял).
        """
        if not self._cv_alive() or not heights:
            return None
        roles = [r for r in self.engines if self._map(r).proj]
        if not roles:
            return None
        if after is not None:
            t_end = time.time() + wait
            while time.time() < t_end and any(self._cam_raw_t.get(r, 0.0) < after + 0.15 for r in roles):
                time.sleep(0.1)
        obs0 = []
        for role in roles:
            if after is not None and self._cam_raw_t.get(role, 0.0) < after:
                continue                         # кадр старый — платформа на нём могла быть в другом месте
            pj, eng = self._map(role).proj, self.engines[role]
            fr = self.latest_raw_frame(role)
            if fr is None:
                continue
            P, k1, marks = np.array(pj["P"], float), float(pj["k1"]), pj["marks"]
            top = float(pj.get("top", 0.0))
            W, H = eng.frame_size
            for mid, ms in find_aruco(fr, every=True).items():
                if str(mid) in marks:
                    for mm in ms:
                        obs0.append((P, k1, W, H, marks[str(mid)], top, np.array([mm["cx"], mm["cy"]]),
                                     float(mm.get("side") or 0.0)))
        if not obs0:
            return None
        from scipy.optimize import least_squares
        st = self.link.state
        x0 = list(guess[:2]) if guess else [st.x if st.synced else 0.0, st.y if st.synced else 0.0]

        S = self.PLATFORM_MARK_MM

        def res_at(obs, p, h):
            # центр метки и её сторона в кадре: сторона ∝ 1/расстояние до камеры — высоту видно и по одной метке
            out = []
            for P, k1, W, H, mk, top, u, side in obs:
                cx, cy, hz = p[0] + mk[0], p[1] + mk[1], h + top
                q = np.array([(cx, cy, hz), (cx - S / 2, cy - S / 2, hz), (cx + S / 2, cy - S / 2, hz),
                              (cx + S / 2, cy + S / 2, hz), (cx - S / 2, cy + S / 2, hz)])
                pr = project(P, k1, q, W, H)
                out += list(pr[0] - u)
                if side > 0:
                    out.append(float(np.mean([np.linalg.norm(pr[1 + i] - pr[1 + (i + 1) % 4]) for i in range(4)])) - side)
            return np.array(out)
        best, by_h = None, {}
        for h in heights:
            h = round(float(h), 1)
            if h in by_h:
                continue
            obs = list(obs0)
            while True:                          # одинаковые номера бывают и на листе на полу — выкидываем несходящуюся
                sol = least_squares(lambda p: res_at(obs, p, h), x0)
                r = res_at(obs, sol.x, h)
                per = np.array([np.linalg.norm(res_at([o], sol.x, h)) for o in obs])   # невязка каждой метки
                if len(obs) <= 2 or per.max() <= max(8.0, 3.0 * float(np.median(per))):
                    break
                obs.pop(int(np.argmax(per)))
            rms = float(np.sqrt(np.mean(r ** 2))) if np.all(np.isfinite(r)) else float("inf")
            by_h[h] = (round(rms, 2), round(float(sol.x[0]), 1), round(float(sol.x[1]), 1))
            if best is None or rms < best[0]:
                best = (rms, float(sol.x[0]), float(sol.x[1]), float(h), obs)
        rms, bx, by, bh, obs = best
        h_free = None
        if obs and all(o[7] > 0 for o in obs):  # сторона метки в кадре даёт высоту (и одной метке)
            try:
                sol = least_squares(lambda q: res_at(obs, q[:2], q[2]), [bx, by, bh])
                r = res_at(obs, sol.x[:2], sol.x[2])
                if np.all(np.isfinite(r)) and float(np.sqrt(np.mean(r ** 2))) <= max(1.5 * rms, 2.0) \
                        and 50.0 < float(sol.x[2]) < 900.0:
                    h_free = round(float(sol.x[2]), 1)
            except Exception:
                h_free = None
        # меток — разных: одна и та же, найденная дважды (every=True), — одна метка, высоту она не различает
        return pose_keeper.Cam(n=len({id(o[4]) for o in obs}), by_h=by_h, h_free=h_free)

    def _pose_apply(self, pose: tuple, src: str, t_meas: float, enc: Optional[tuple]) -> str:
        """Принять позу: «ok» | «retry» (за замер что-то сдвинулось — мерить заново) | «fail».
        По энкодерам на 3.8+ — adopt (опора энкодеров не трогается, плата сама сверит), иначе setpos.
        Перед отправкой — ещё раз покой и свежие углы: setpos у платы без проверки занятости."""
        x, y, z = pose
        link, st = self.link, self.link.state
        self.auto.kinematics.update_limits(st)
        code = self.auto.kinematics.check(x, y, z)
        if code:
            raise CommandError(f"поза ({x:.0f}, {y:.0f}, {z:.0f}) вне зоны платы ({code})")
        # опоры у платы нет (NO_REF раньше) — поза по энкодерам здесь подтверждена камерой: setpos её и создаст
        use_adopt = src == "энкодеры" and link.supports_adopt() and st.enc_ref is not False
        for _ in range(2):
            if (st.moving or st.queue or self.picker.is_busy() or self.auto_cfg.mode != "off"
                    or self.hand_auto.get("on") or self.top_servo.get("on") or not st.motors_held
                    or self._synced_t > t_meas):
                return "retry"                   # поехал, включили автоматику или позу задали вручную
            if enc is not None:
                ang0 = st.actual_angles
                ang = self._fresh_angles()
                if ang is None or ang0 is None or max(abs(ang[i] - ang0[i]) for i in range(3)) > 0.05:
                    return "retry"
            t0 = time.time()
            if use_adopt:
                link.adopt(x, y, z)
            else:
                link.setpos(x, y, z, wait=0)
            while time.time() - t0 < 3.0:
                if self._synced_t > t0:
                    break
                if self._board_err and self._board_err[1] >= t0:
                    break
                time.sleep(0.05)
            err = self._board_err[0] if self._board_err and self._board_err[1] >= t0 else None
            if err == "NO_REF" and use_adopt:
                # у платы опоры нет (редуктор, направления, геометрия, перезапуск драйверов): углы энкодеров
                # ничего не значат — позу по ним не принимаем, меряем заново (решат камера и дальномер)
                self._enc_ref_ok = False
                st.enc_ref = False
                self._log("wa", "Плата: опоры энкодеров нет (NO_REF) — меряю заново, решат камера и дальномер")
                return "retry"
            if err:
                self._log("wa", f"Плата не приняла позу ({'adopt' if use_adopt else 'setpos'}): {err}")
                return "fail"                    # ADOPT_MISMATCH и т.п.
            time.sleep(0.8)                      # «валы сдвинулись» может прийти сразу после обнуления энкодеров
            if st.synced and self._synced_t > t0:
                self._pose_last_adopt = use_adopt
                self._motion_cancel.clear()
                return "ok"
            t_meas = time.time()                 # вторая попытка — от этого момента
        return "fail"

    def _pose_monitor_loop(self) -> None:
        """Пока робот стоит: поза против дальномера и камеры A. Три расхождения подряд — сверка энкодерами,
        камерой и дальномером (без тревог). Где сверка уже подтвердила позу при споре датчика — тот не дёргает."""
        strikes = {"tof": 0, "cam": 0}
        still_since = 0.0
        while not self._bg_stop.wait(self.POSE_MONITOR_S):
            try:
                link, st = self.link, self.link.state
                quiet = (link.connected and not link.simulated and st.synced and st.motors_held
                         and not self._idle_busy() and not self._cal_session
                         and not self._pose_busy and self._pose_timer is None)
                if not quiet:
                    still_since, strikes = 0.0, {"tof": 0, "cam": 0}
                    continue
                now = time.time()
                if not still_since:
                    still_since = now
                    continue
                if now - still_since < 2.0 or now - self._synced_t < 3.0:
                    continue
                box = getattr(self, "box", None)
                box_h = float(box["height"]) if box else 110.0
                fl = float(st.floor_level or 0.0)
                pos = (float(st.x), float(st.y), float(st.z))
                tof = float(st.tof_mm) if st.tof_ok and st.tof_mm and st.tof_mm > 0 else None
                tm = self._tof_mute
                if tm and (math.dist(tm[:3], pos) > 5.0 or tof is None or tm[3] is None
                           or abs(tof - tm[3]) > self.POSE_MON_TOF_TOL):
                    self._tof_mute = tm = None
                if fl > 0 and tof is not None and not tm:
                    ok = pose_keeper.tof_unders(tof, fl, pos[2], box_h, tol=self.POSE_MON_TOF_TOL)
                    strikes["tof"] = 0 if ok else strikes["tof"] + 1
                cm = self._cam_mute
                if cm and math.hypot(cm[0] - pos[0], cm[1] - pos[1]) > 30.0:
                    self._cam_mute = cm = None
                if fl > 0 and not cm and abs(pos[0]) <= self.POSE_MON_AREA and abs(pos[1]) <= self.POSE_MON_AREA:
                    hs = [fl - pos[2]] + ([tof, tof + box_h] if tof is not None else [])
                    c = self._cam_platform_solve(hs, after=still_since, wait=0.0, guess=pos[:2])
                    if c is not None and c.ok():
                        here = c.at(fl - pos[2])
                        off = (here is None or here[0] > pose_keeper.CAM_RMS_MAX
                               or math.hypot(here[1] - pos[0], here[2] - pos[1]) > self.POSE_MON_CAM_TOL
                               or c.height_says(fl - pos[2]) is False)
                        strikes["cam"] = strikes["cam"] + 1 if off else 0
                for k, why in (("tof", "дальномер не сходится с позой"), ("cam", "камера A видит платформу не там")):
                    if strikes[k] >= self.POSE_STRIKES:
                        strikes = {"tof": 0, "cam": 0}
                        still_since = 0.0
                        self._log("wa", f"Поза под сомнением: {why} — сверяю энкодерами, камерой и дальномером")
                        self._pose_request(why, 0.2, monitor=True)
                        break
            except Exception as exc:
                self._log("er", f"Сверка позы: {exc}")

    def cmd_pose_lift(self, a: dict) -> dict:
        """Мини-калибровка одной кнопкой: платформа низко и метки закрыты плечами — вверх кусками по
        дальномеру (сырой ход, синхронизация не нужна, только вверх), пока камера A не увидит хотя бы
        две метки платформы; потом поза определяется как обычно."""
        self._require_connected()
        st = self.link.state
        if st.synced:
            raise CommandError("Поза уже есть")
        if self._idle_busy() or self._pose_busy:
            raise CommandError("Робот занят — дождись")
        if not st.motors_held:
            raise CommandError("Моторы отпущены — включи их")
        if not (st.tof_ok and st.tof_mm and st.tof_mm > 0):
            raise CommandError("Дальномер не отвечает — вслепую поднимать не буду")
        self._begin_op("мини-калибровка: подъём")
        self._pose_set("checking", "Мини-калибровка: поднимаю платформу, пока камера A не увидит метки…")

        def worker():
            found, rose, why = False, 0.0, ""
            try:
                if not self._cv_alive() and not self.vision_starting and self.vision_cfg.get("cams"):
                    try:
                        self.cmd_vision_start({})
                    except CommandError as exc:
                        why = f"зрение не запустилось: {exc}"
                t_v = time.time() + 25.0
                while self.vision_starting and time.time() < t_v:
                    time.sleep(0.3)
                box = getattr(self, "box", None)
                box_h = float(box["height"]) if box else 110.0
                c_start = self._tof_clearance(3, 0.15, 1)
                t_look = time.time()
                for _ in range(10):
                    if self._cancelled() or not self.link.connected:
                        break
                    tof = self._tof_clearance(3, 0.15, 1)
                    hs = [float(tof), float(tof) + box_h] if tof is not None else [300.0]
                    c = self._cam_platform_solve(hs, after=t_look, wait=3.0)
                    # две метки — уверенно; одна (с высотой по размеру) — только когда уже поднялись: низко она
                    # бывает наполовину закрыта тягой
                    if c is not None and c.ok() and (c.n >= 2 or rose >= 120.0):
                        found = True
                        break
                    if c_start is not None and tof is not None and tof - c_start >= self.POSE_LIFT_MAX:
                        why = f"поднял на {tof - c_start:.0f} мм — дальше сам не поднимаю"
                        break
                    if tof is not None and tof >= float(self.link.state.ceil_mm or 600.0) - 40:
                        why = "дошёл до потолка по дальномеру"
                        break
                    c0, c1, chunks = self._raw_lift(rise=30.0, limit=6)
                    t_look = time.time()
                    if c1 is not None and c_start is not None:
                        rose = c1 - c_start
            except Exception as exc:
                why = str(exc)
            finally:
                self._end_op()
                self._emit_state()
            if found:
                self._log("ap", f"Мини-калибровка: камера A видит метки платформы (подъём {rose:.0f} мм) — определяю позу")
                self._pose_fails = 0
                self._pose_request("мини-калибровка", 0.3)
            else:
                msg = f"Мини-калибровка: камера A так и не увидела двух меток ({why or f'подъём {rose:.0f} мм'})"
                self._log("wa", msg)
                self._pose_set("need_cal", msg + ". Поставь платформу рукой: придержи, «Отпустить моторы», "
                                           "над коробкой в кадр камеры A, «Включить моторы»")
        try:
            threading.Thread(target=worker, daemon=True, name="pose-lift").start()
        except BaseException:
            self._end_op(); raise
        return {"started": True}

    def cmd_pose_auto(self, a: dict) -> dict:
        """Кнопка «Определить позу»: то же, что пульт делает сам после упора, СТОП и загрузки."""
        self._require_connected()
        if self.auto_cfg.mode != "off" or self.picker.is_busy():
            raise CommandError("Идёт авто-режим или захват — сначала СТОП")
        if self._cal_session:
            raise CommandError("Идёт калибровка редуктора — сначала «Применить» или «Сбросить»")
        self._pose_fails = 0
        self._pose_request("по кнопке", 0.1)
        return {}

    def _declared_bad(self, x: float, y: float, z: float) -> list:
        """Ручная поза против датчиков (дальномер, метки камеры A)."""
        st = self.link.state
        box = getattr(self, "box", None)
        box_h = float(box["height"]) if box else 110.0
        fl = float(st.floor_level or 0.0)
        tof = None
        if fl > 0 and st.tof_ok:
            c = self._tof_clearance(n=6, dt=0.1, need=3)
            tof = float(c) if c is not None else None
        hs = [fl - z] + ([tof, tof + box_h] if tof is not None else [])
        cam = self._cam_platform_solve(hs, guess=(x, y)) if fl > 0 else None
        return pose_keeper.check_declared(x, y, z, pose_keeper.Measures(floor=fl, box_h=box_h, tof=tof, cam=cam))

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
                  cycles=self.picker.cycles_done, follow=self.follow, idle=self._idle_json(),
                  pose=self.pose_state, clean=self._clean_json())
        return st

    def ports(self) -> list[dict]:
        board = find_arduino()
        return [{"device": d, "desc": desc, "board": d == board, "system": is_system_port(d)}
                for d, desc in list_serial_ports()]

    def _det_why(self, d) -> str:
        """Почему авто-режим не возьмёт это печенье (пусто = возьмёт)."""
        cfg = self.auto_cfg
        if d.x_mm is None or d.y_mm is None:
            return "камера не привязана к роботу"
        if d.spread > SPREAD_LIMIT_MM and self._fixed_xy(d) is None:   # с A цель — по A, спор с B не мешает
            return f"камеры расходятся на {d.spread:.0f} мм"
        if self._in_drop_zone(d):
            return "в зоне сброса — уже взято"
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
        g = self.cup_guide.get()
        for d in self._dets:
            if d.x_mm is None and g is not None and set(d.cams or {}) <= {g.role}:
                continue                         # только камера на платформе и без мм (не над коробкой, далеко) — строке нечего делать
            why = self._det_why(d)
            out.append({"id": d.id, "x": d.x_mm, "y": d.y_mm, "xr": d.x_raw, "yr": d.y_raw, "vx": d.vx, "vy": d.vy,
                        "speed": d.speed, "conf": round(d.conf, 2), "ok": not why, "why": why,
                        "cams": d.cams, "spread": d.spread})
        return out

    def _vision_json(self) -> dict:
        eng = self.engine
        cams = self._cams_json()
        ok_maps = [c for c in cams if c["map"]["ok"]]
        return {"on": self._cv_alive() and not self._cv_stopping(), "stopping": self._cv_stopping(),
                "starting": self.vision_starting, "error": self.vision_error, "stopped": self.vision_stopped,
                "cfg": self.vision_cfg, "demo": self._demo_on(),
                "device_label": eng.device_label if eng else "", "device_key": eng.device_key if eng else self.vision_cfg["device"],
                "infer_ms": round(eng.inference_ms, 1) if eng else 0.0, "fps": round(self._fps, 1),
                "total": self.fuser.total, "dets": self._dets_json(), "target": self._target_json(),
                "cams": cams, "agree": self.fuser.agreement(time.time()), "overlay": self.cam_overlay,
                "marks": self.cam_marks, "spread_limit": SPREAD_LIMIT_MM, "autocal": self.autocal,
                "cal": {"active": bool(ok_maps), "n": sum(c["map"]["n"] for c in cams), "pending": bool(self.cam_marks)},
                "hand": self._hand_json(),
                "top": self._top_json(),
                "devices": [dataclasses.asdict(d) for d in detect_devices()],
                "models": list(available_models())}

    # ---------- параметры захвата живут в файле, а не только в памяти
    PARAM_FIELDS = ("z_approach", "z_pick", "drop_x", "drop_y", "drop_z", "use_vacuum", "firmware_cycle", "align_before_pick",
                    "vacuum_early", "grip_dwell_s", "grip_floor_mm", "grip_slow_mm", "grip_feed")

    def _load_params(self) -> None:
        try:
            data = json.loads(self.params_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if data.get("clean_speed") in self.CLEAN_SPEEDS:
            self._clean_speed0 = data["clean_speed"]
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
        data["clean_speed"] = getattr(self, "clean", {}).get("speed", "mid")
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
            self._idle_refuse()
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
        busy = next((r for r, e in self.engines.items() if not e.cfg.demo_mode and e.cfg.camera_index == cam), None)
        cams = list(self.vision_cfg.get("cams") or [])
        if not busy and (self.vision_starting or self._cv_alive()) and not self.vision_cfg.get("demo") and cam in cams:
            busy = ROLES[cams.index(cam)] if cams.index(cam) < len(ROLES) else "?"
        if busy:
            raise CommandError(f"Камера {cam} занята верхней камерой {busy} — у камеры платформы другой индекс")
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
        args = args or {}
        if action not in self.IDLE_QUIET and not (action == "idle" and not args):
            self._idle_activity()
        return fn(args) or {}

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
            raise CommandError("Нет синхронизации. После упора или СТОП — «Принять факт как позицию» (плечи по энкодерам) "
                               "или «Поза по камерам». SetPos по полям — только если платформа точно в этой точке")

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
            return {"ok": True}                  # симулятору позу задают SetPos: камер и дальномера у него нет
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
                self._pose_set("unknown", "")
                self._pose_fails = 0
                # плата при открытии порта перезагружается и шлёт «ready» — по нему и определим позу;
                # не прислала (не сбрасывается по DTR) — всё равно определим
                self._pose_request("подключение", 4.0)
                self.link.set_tof_check(0.0)   # сверку с дальномером в покое ведёт пульт — он знает про коробку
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
        self._pose_cancel()
        self._pose_fails = 0
        self.link.disconnect()
        self._pose_set("unknown", "")
        self._emit_state()
        return {}

    # ---------- движение
    def cmd_setpos(self, a: dict) -> dict:
        """SetPos по полям — запасной путь: плата обнулит энкодеры в объявленной точке, и если платформа
        не там, сбита будет и поза, и опора энкодеров. Поэтому сначала сверка с дальномером и камерой A;
        не сходится — отказ (force — «я точно поставил платформу сюда»)."""
        self._require_connected()
        x, y, z = self._num(a, "x", 0), self._num(a, "y", 0), self._num(a, "z", self.link.state.z_home)
        self._check_point(x, y, z)
        self._idle_refuse()
        if not a.get("force"):
            bad = self._declared_bad(x, y, z)
            if bad:
                raise CommandError("SetPos не сходится с датчиками: " + "; ".join(bad)
                                   + ". Поза определяется сама — «Определить позу». Если платформа точно в этой "
                                   "точке — нажми SetPos ещё раз в течение 10 с")
        else:
            self._log("wa", f"SetPos ({x:+.1f}, {y:+.1f}, {z:.1f}) — вручную, без сверки с датчиками")
        self.link.setpos(x, y, z, wait=0)
        self._motion_cancel.clear()               # новая синхронизация — старая отмена не действует
        return {}

    def cmd_move(self, a: dict) -> dict:
        self._require_synced()
        self._require_free()
        x, y, z = self._num(a, "x"), self._num(a, "y"), self._num(a, "z")
        self._check_point(x, y, z)
        if a.get("single"):                      # одним ходом: один разгон и одно торможение, путь — по углам
            return {"id": self.link.move(x, y, z)}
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
        self._test_running = True                # поза — после теста (по его «done»), не посреди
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
        self._idle_abort.set()
        try:
            if self.auto_cfg.mode != "off":
                self.auto_cfg.mode = "off"
                self._log("ap", f"Авто-режим выключен: {why}")
            if self.clean.get("on"):
                self.clean.update(on=False, msg=f"остановлено: {why}")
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

    def _restore_cfg(self, floor0: Optional[float], feed0: Optional[float], ramp0: Optional[int], what: str) -> bool:
        """
        Вернуть защиту пола и подачу/разгон одной командой и дождаться config_ok с ними. После упора плата
        ≈1,7 с отводит плечи и на config отвечает BUSY_STALL — повторяем ≈4 с. Ждём сном, не отменой: и после СТОП.
        """
        link, st = self.link, self.link.state
        want: dict = {"type": "config"}
        if floor0 is not None:
            want["floor"] = float(floor0)
        if feed0:
            want["feed"] = round(float(feed0), 1)
        if ramp0:
            want["ramp"] = int(ramp0)
        if len(want) == 1:
            return True

        def bad() -> list:
            out = []
            if "floor" in want and abs(float(st.floor_mm) - want["floor"]) >= 0.6:
                out.append(f"защита пола осталась {float(st.floor_mm):.0f} мм")
            if "feed" in want and abs(float(st.feed) - want["feed"]) >= 0.06:
                out.append(f"подача {float(st.feed):g} мм/с")
            if "ramp" in want and int(st.ramp) != want["ramp"]:
                out.append(f"разгон {int(st.ramp)} мс")
            return out
        for _ in range(8):                       # ≈4 с
            if not link.connected:
                break
            link.send(want, with_id=False)
            t_end = time.monotonic() + 0.5
            while time.monotonic() < t_end and bad():
                time.sleep(0.05)
            if not bad():
                return True
        lost = ", ".join(bad()) or ("нет связи" if not link.connected else "настройки")
        self._log("er", f"{what}: {lost} — плата не приняла возврат, верните вручную (не сохраняйте в плату)")
        self.toast(f"{what}: {lost} — верните вручную", "crit")
        return False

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

    def _tof_clearance(self, n: int = 12, dt: float = 0.25, need: int = 5) -> Optional[int]:
        """Медиана просвета по дальномеру за n замеров; None — датчик не видит полотно."""
        vals = []
        for _ in range(n):
            if self.link.state.tof_ok and self.link.state.tof_mm > 0:
                vals.append(self.link.state.tof_mm)
            time.sleep(dt)
        return sorted(vals)[len(vals) // 2] if len(vals) >= need else None

    def cmd_setpos_tof(self, a: dict) -> dict:
        """Высота по датчику: Z = уровень пола минус реальный просвет.

        Не зависит от истории синхронизаций, поэтому работает даже когда поза
        потеряна полностью — в отличие от принятия позы по энкодерам, которое
        воспроизводит ошибку прежней привязки. Если платформа висит ниже зоны,
        которую решает модель (после включения моторов плечи почти вертикально),
        сначала сама поднимается сырым ходом до зоны — одна кнопка вместо трёх.
        """
        self._require_connected()
        self._idle_refuse()
        st = self.link.state
        if st.moving or st.queue:
            raise CommandError("Робот едет — дождись остановки")
        if self._pose_busy:
            raise CommandError("Пульт сейчас сам определяет позу — дождись")
        if not st.tof_ok:
            raise CommandError("Дальномер не отвечает")
        if st.floor_level <= 0:
            raise CommandError("Уровень пола не задан — измерь его калибровкой или введи в настройках")
        clearance = self._tof_clearance()
        if clearance is None:
            raise CommandError("Дальномер не видит полотно")
        z = round(st.floor_level - clearance, 1)
        under = 0.0                                          # что под дальномером: пол (0) или крышка коробки
        if a.get("x") not in (None, "") and a.get("y") not in (None, ""):
            x, y = self._num(a, "x"), self._num(a, "y")
        elif st.synced:
            x, y = st.x, st.y
            box = getattr(self, "box", None)                 # пол или крышка — какая гипотеза ближе к Z платы
            bh = float(box["height"]) if box else 110.0
            under = min((0.0, bh), key=lambda u: abs(st.floor_level - clearance - u - float(st.z)))
            z = round(st.floor_level - clearance - under, 1)
        else:
            # без позы X = Y = 0 было бы выдумкой: по меткам камеры A (их высота — просвет, + коробка),
            # иначе по энкодерам, если их опора цела
            box = getattr(self, "box", None)
            c = self._cam_platform_solve([float(clearance), float(clearance) + (float(box["height"]) if box else 110.0)])
            fits = [u for u in (0.0, float(box["height"]) if box else 110.0)
                    if c is not None and c.ok() and c.height_says(float(clearance) + u)]
            if len(fits) == 1:                               # метки выбрали: под датчиком пол или крышка
                under = fits[0]
                here = c.at(float(clearance) + under)
                x, y = here[1], here[2]
                z = round(st.floor_level - clearance - under, 1)
            elif self._enc_ref_ok and st.enc_ref is not False and st.actual_xyz is not None:
                x, y = round(st.actual_xyz[0], 1), round(st.actual_xyz[1], 1)
                bh = float(box["height"]) if box else 110.0
                fit = pose_keeper.tof_unders(float(clearance), st.floor_level, float(st.actual_xyz[2]), bh)
                if len(fit) != 1:
                    raise CommandError("Дальномер не сходится с Z энкодеров ни для пола, ни для крышки. " + self.POSE_CAL_HINT)
                under = fit[0]
                z = round(st.floor_level - clearance - under, 1)
            else:
                raise CommandError("X/Y неизвестны: камера A не видит меток платформы, энкодерам без проверки верить "
                                   "нельзя. " + self.POSE_CAL_HINT)
        try:
            self._check_point(x, y, z)
        except CommandError:
            reach = next((zz for zz in range(int(z), 0, -2) if self.auto.kinematics.is_reachable(x, y, zz)), None)
            if reach is None:
                raise CommandError(f"Просвет {clearance} мм → Z={z:.0f}: модель эту высоту не решает — "
                                   f"проверь уровень пола ({st.floor_level:.0f})")
            if a.get("lift") is False:
                raise CommandError(f"Просвет {clearance} мм — платформа ниже рабочей зоны (Z={z:.0f}, модель "
                                   f"доходит до Z≈{reach}). Нажми «▲ Поднять» и привяжи ещё раз")
            return self._lift_then_sync(x, y, reach, clearance, under)
        if not a.get("force"):
            bad = self._declared_bad(x, y, z)
            if bad:
                raise CommandError("Высота по датчику не сходится с камерой: " + "; ".join(bad)
                                   + ". «Определить позу» решит сама")
        return self._sync_by_tof(x, y, clearance, under)

    def _sync_by_tof(self, x: float, y: float, clearance: int, under: float = 0.0) -> dict:
        st = self.link.state
        z = round(st.floor_level - clearance - under, 1)
        self._idle_refuse()
        self.link.setpos(x, y, z, wait=0)
        self._motion_cancel.clear()
        self._log("ap", f"Привязка по дальномеру: просвет {clearance} мм"
                        f"{f' над коробкой {under:.0f}' if under else ''} при уровне пола {st.floor_level:.0f} → Z={z}")
        self.toast(f"Высота по датчику: Z={z} (просвет {clearance} мм)", "ok")
        self._emit_state()
        return {"x": x, "y": y, "z": z, "clearance": clearance}

    def _lift_then_sync(self, x: float, y: float, reach: int, clearance: int, under: float = 0.0) -> dict:
        """Платформа ниже зоны модели: поднять сырым ходом с запасом 15 мм внутрь зоны и привязать."""
        target = self.link.state.floor_level - reach + 15 - under          # просвет по дальномеру
        self._begin_op("привязка по дальномеру")

        def worker():
            try:
                c0, c, chunks = self._raw_lift(until=target, limit=40)
                if self._cancelled():
                    self.toast("Привязка по датчику отменена", "warn")
                    return
                c2 = self._tof_clearance()
                if c2 is None:
                    raise CommandError("дальномер не видит полотно после подъёма")
                try:
                    self._check_point(x, y, round(self.link.state.floor_level - c2 - under, 1))
                except CommandError:
                    raise CommandError(f"поднял на {chunks} шаг(ов), просвет {c0} → {c2} мм, "
                                       "но платформа всё ещё ниже зоны — нажми ещё раз")
                self._log("ap", f"Подъём до зоны модели: просвет {c0} → {c2} мм за {chunks} шаг(ов)")
                self._sync_by_tof(x, y, c2, under)
            except Exception as exc:
                self._log("er", f"Высота по датчику: {exc}")
                self.toast(f"Высота по датчику: {exc}", "crit")
            finally:
                self._end_op()
                self._emit_state()
        try:
            threading.Thread(target=worker, daemon=True, name="tof-sync").start()
        except BaseException:
            self._end_op(); raise
        self.toast(f"Просвет {clearance} мм — ниже зоны модели. Поднимаю до ~{target:.0f} мм и привязываю…", "")
        return {"started": True, "clearance": clearance, "target": round(target)}

    LIFT_CHUNK = 60            # импульсов за шаг (~2° плеча): около вертикали это 2–3 мм, в середине хода ~15 мм

    def _raw_lift(self, rise: Optional[float] = None, until: Optional[float] = None,
                  limit: int = 40) -> tuple[Optional[int], Optional[int], int]:
        """
        Сырой ход всеми плечами вверх кусками по LIFT_CHUNK, пока просвет не станет until
        (или не вырастет на rise). Без дальномера — вслепую, не больше limit шагов.
        Возвращает (просвет до, просвет после, шагов). Вызывать внутри _begin_op.
        """
        link = self.link
        c0 = self._tof_clearance(3, 0.15, 1)
        target = until if until is not None else (c0 + rise if c0 is not None and rise is not None else None)
        if target is None:                                     # дальномер молчит — вслепую, осторожно
            limit = min(limit, max(1, int((rise or 8) // 8)))
        ceil = float(link.state.ceil_mm or 600.0)
        chunks, c = 0, c0
        while chunks < limit and not self._cancelled() and link.connected:
            link.raw(0, -self.LIFT_CHUNK)
            chunks += 1
            t0 = time.time()
            time.sleep(0.15)
            while link.state.moving and time.time() - t0 < 6.0:
                time.sleep(0.05)
            time.sleep(0.3)                                    # дальномер успокоится
            if target is None:
                continue
            c = self._tof_clearance(3, 0.15, 1)
            if c is None or c >= target or c >= ceil - 30:
                break
        return c0, c, chunks

    def cmd_lift(self, a: dict) -> dict:
        """
        Поднять платформу на mm без синхронизации: сырой ход всеми тремя плечами вверх
        кусками, пока просвет по дальномеру не вырастет на mm. Нужен, когда после
        включения моторов платформа висит ниже рабочей зоны и SetPos не принять.
        Вниз не ездит; сторож потолка по дальномеру в прошивке работает и здесь.
        """
        self._require_connected()
        mm = float(self._num(a, "mm", 30.0))
        if not 2.0 <= mm <= 200.0:
            raise CommandError("Подъём: 2 … 200 мм")
        self._begin_op("подъём")

        def worker():
            try:
                c0, c, chunks = self._raw_lift(rise=mm)
                if c0 is not None and c is not None:
                    self._log("ap", f"Подъём: просвет {c0} → {c} мм за {chunks} шаг(ов)")
                    self.toast(f"Поднял: просвет {c0} → {c} мм", "ok")
                    self._pose_request("подъём", 1.0)
                else:
                    self._log("ap", f"Подъём вслепую: {chunks} шаг(ов) по {self.LIFT_CHUNK} имп — дальномер не отвечает")
                    self.toast("Поднял вслепую (дальномер не отвечает)", "warn")
            except Exception as exc:
                self._log("er", f"Подъём: {exc}")
                self.toast(f"Подъём: {exc}", "crit")
            finally:
                self._end_op()
                self._emit_state()
        try:
            threading.Thread(target=worker, daemon=True, name="lift").start()
        except BaseException:
            self._end_op(); raise
        return {"started": True}

    def cmd_floor_level(self, a: dict) -> dict:
        """Задать уровень пола: Z + просвет в текущей точке, либо число вручную."""
        self._require_connected()
        st = self.link.state
        mm = self._num(a, "mm") if a.get("mm") not in (None, "") else None
        if mm is None:
            if not st.synced:
                raise CommandError("Нет синхронизации — задай число вручную или сделай SetPos")
            if not st.tof_ok or st.tof_mm <= 0:
                raise CommandError("Дальномер не видит полотно")
            mm = st.z + st.tof_mm
        if not (100 <= mm <= 3000):
            raise CommandError("Уровень пола: 100 … 3000 мм")
        self.link.set_floor_level(mm)
        self._log("ap", f"Уровень пола задан: {mm:.0f} мм")
        self.toast(f"Уровень пола {mm:.0f} мм сохранён", "ok")
        return {"mm": mm}

    def cmd_sag_learn(self, a: dict) -> dict:
        """Автокоррекция высоты в текущей точке.

        Меряет просвет, считает, насколько платформа ниже (или выше) нужного,
        вписывает разницу в карту просадки и переезжает на исправленную высоту.
        Одно нажатие чинит здесь и запоминает на будущее.
        """
        self._require_synced()
        self._require_free()
        st = self.link.state
        if st.moving or st.queue:
            raise CommandError("Робот едет — дождись остановки")
        if not st.tof_ok:
            raise CommandError("Дальномер не отвечает — коррекция по нему невозможна")
        if st.floor_ref <= 0:
            raise CommandError("Уровень пола не измерен — сделай SetPos, когда дальномер видит полотно")
        if not st.sag_on or not st.sag_grid:
            raise CommandError("Карта просадки выключена или пуста")

        vals = []
        for _ in range(12):
            if self.link.state.tof_mm > 0:
                vals.append(self.link.state.tof_mm)
            time.sleep(0.25)
        if len(vals) < 5:
            raise CommandError("Дальномер не видит цель")
        vals.sort()
        measured = vals[len(vals) // 2]
        expect = st.floor_ref - st.z
        err = expect - measured                     # плюс — платформа ниже, чем должна
        if abs(err) < 2:
            self.toast(f"Высота в норме: просвет {measured} мм при ожидаемых {expect:.0f}", "ok")
            return {"err": err, "measured": measured, "expect": expect, "changed": False}
        if abs(err) > 120:
            raise CommandError(f"Расхождение {err:.0f} мм слишком велико — сначала проверь позу (SetPos)")

        grid = self._sag_add(list(st.sag_grid), st.sag_span, st.x, st.y, err)
        self.link.set_sag(grid, st.sag_span, True, save=True)
        time.sleep(0.6)
        self._move_segmented(st.x, st.y, st.z)      # переехать на исправленную высоту
        self._log("ap", f"Автокоррекция в ({st.x:.0f}, {st.y:.0f}): просвет {measured} при ожидаемых "
                        f"{expect:.0f}, поправка {err:+.0f} мм внесена в карту")
        self.toast(f"Поправка {err:+.0f} мм записана в карту и применена", "ok")
        return {"err": err, "measured": measured, "expect": expect, "changed": True}

    @staticmethod
    def _sag_add(grid: list, span: float, x: float, y: float, err: float) -> list:
        """Добавить поправку err в узлы сетки так, чтобы значение в точке (x, y) выросло ровно на err."""
        n = int(round(len(grid) ** 0.5))
        step = 2.0 * span / (n - 1)
        fx = min(max((x + span) / step, 0.0), n - 1.0)
        fy = min(max((y + span) / step, 0.0), n - 1.0)
        i0, j0 = min(int(fx), n - 2), min(int(fy), n - 2)
        tx, ty = fx - i0, fy - j0
        w = {(i0, j0): (1 - tx) * (1 - ty), (i0 + 1, j0): tx * (1 - ty),
             (i0, j0 + 1): (1 - tx) * ty, (i0 + 1, j0 + 1): tx * ty}
        norm = sum(v * v for v in w.values()) or 1.0
        out = list(grid)
        for (i, j), weight in w.items():
            out[j * n + i] = max(-80.0, min(200.0, out[j * n + i] + err * weight / norm))
        return [round(float(v), 1) for v in out]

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
        if "gear" in kw or "motor_dir" in kw:
            self._enc_ref_ok = False
            self.link.state.enc_ref = False
        return {}

    def cmd_limits_max(self, a: dict) -> dict:
        self._require_connected()
        self.link.set_limits(save=True, **MAX_LIMITS)
        return {}

    def cmd_limits_reset(self, a: dict) -> dict:
        self._require_connected()
        self.link.reset_limits()
        self._enc_ref_ok = False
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
        self._enc_ref_ok = False                 # новый редуктор — те же счёты энкодера значат другие углы
        return {}

    def _geo_now(self) -> list:
        """Геометрия платы: [base_r, eff_r, upper, lower] — для отметки в файлах объезда."""
        st = self.link.state
        return [round(st.base_r, 1), round(st.eff_r, 1), round(st.upper_arm, 1), round(st.lower_arm, 1)]

    def cmd_geometry(self, a: dict) -> dict:
        """Геометрия плеч в плате (3.7+): любые из base_r / eff_r / upper / lower, мм."""
        self._require_connected()
        kw = {}
        for key, lo, hi, name in (("base_r", 0, 600, "Радиус основания"), ("eff_r", 0, 300, "Радиус платформы"),
                                  ("upper", 50, 1000, "Плечо"), ("lower", 100, 2000, "Тяга")):
            if a.get(key) in (None, ""):
                continue
            v = self._num(a, key)
            if not (lo <= v <= hi):
                raise CommandError(f"{name}: {lo} … {hi} мм")
            kw[key] = v
        if not kw:
            raise CommandError("Нечего применять")
        self.link.set_geometry(save=bool(a.get("save")), **kw)
        self._enc_ref_ok = False                 # другая геометрия — поза по энкодерам только с проверкой камерой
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
        on = bool(a.get("on", True))
        self.link.enable_motors(on)
        self.link.state.synced = False
        if on:                                   # плечи могли сдвинуть рукой — энкодеры это видели
            self._pose_fails = 0
            self._pose_request("моторы включены", 1.0)
        else:
            self._pose_set("released", "Моторы отпущены — поза определится сама, когда их включат")
        self._emit_state()
        return {}

    # ---------- отключение моторов по простою: удержание платформы часами греет моторы
    IDLE_DEFAULTS = {"on": True, "minutes": 10.0, "park": [-150.0, 100.0]}
    # опрос, а не действие человека: таймер простоя не сбрасывают (idle без полей — тоже)
    IDLE_QUIET = frozenset({"ports", "info", "status", "drv", "verify", "cameras", "pixel_to_mm",
                            "hand_snapshot", "cal_compute"})
    IDLE_OP = "отключение по простою"
    IDLE_WARN_S = 60.0           # предупреждение — за столько секунд
    IDLE_TRAVEL = 320.0          # высота переезда над полом, мм — как у демо и наведения
    IDLE_CUP = 70.0              # от окошка дальномера до кончика присоски
    IDLE_TOF_GOAL = 110.0        # спуск до такого просвета: кончик ≈ 40 мм над полом
    IDLE_MIN_TIP = 30.0          # по модели кончик не ниже этого над полом
    IDLE_GUARD = 95.0            # защита пола в плате на время спуска
    IDLE_FLOOR_TOL = 30.0        # на стоянке дальномер должен видеть пол с этим допуском
    IDLE_TOF_MAX = 160.0         # выше этого просвета не отключаем: отпущенная платформа падает и качается к центру
    IDLE_MAX_ARM = 75.0          # плечи не круче, как в демо с коробки
    IDLE_PARK_STEPS = (1.0, 0.85, 0.7, 0.55, 0.4)   # стоянка недостижима — точки ближе к центру по той же прямой
    IDLE_PAUSE = 1.0             # множитель пауз в потоке (проверка без робота ставит 0)

    def _idle_parse(self, a: dict) -> dict:
        """Проверить поля настроек простоя; вернуть только заданные."""
        out: dict = {}
        if "on" in a:
            v = a["on"]
            out["on"] = v.strip().lower() in ("1", "true", "on", "да") if isinstance(v, str) else bool(v)
        if a.get("minutes") not in (None, ""):
            m = self._num(a, "minutes")
            if not 2 <= m <= 120:
                raise CommandError("Простой до отключения: 2 … 120 мин")
            out["minutes"] = round(m, 1)
        if a.get("park") is not None:
            p = a["park"]
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                raise CommandError("Стоянка: нужна пара [x, y]")
            try:
                x, y = (float(str(v).replace(",", ".")) for v in p)
            except ValueError:
                raise CommandError(f"Стоянка: некорректные числа {p}")
            if not (abs(x) <= 400 and abs(y) <= 400):
                raise CommandError("Стоянка: X и Y в пределах ±400 мм")
            out["park"] = [round(x, 1), round(y, 1)]
        return out

    def _load_idle(self) -> None:
        """idle.json; нет файла или поле битое — значение по умолчанию."""
        self.idle_cfg = json.loads(json.dumps(self.IDLE_DEFAULTS))
        try:
            data = json.loads(self.idle_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        for k in ("on", "minutes", "park"):
            if k in data:
                try:
                    self.idle_cfg.update(self._idle_parse({k: data[k]}))
                except Exception:
                    pass

    def _save_idle(self) -> None:
        try:
            tmp = self.idle_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.idle_cfg, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.idle_path)
        except Exception as exc:
            self._log("wa", f"Настройки простоя не сохранились: {exc}")

    def cmd_idle(self, a: dict) -> dict:
        """Отключение моторов по простою: on, minutes (2…120), park [x, y]. Без полей — прочитать,
        snooze — «я здесь» (сбрасывает отсчёт, как любое действие)."""
        upd = self._idle_parse(a)
        if upd:
            new = dict(self.idle_cfg, **upd)
            spot = self._idle_spot(new["park"]) if "park" in upd else None
            if "park" in upd and spot is None and self.link.state.floor_level > 0:
                raise CommandError(f"Стоянка ({new['park'][0]:+.0f}, {new['park'][1]:+.0f}) и точки ближе к центру "
                                   f"недостижимы на высоте переезда (плечи ≤ {self.IDLE_MAX_ARM:.0f}°)")
            self.idle_cfg = new
            self._save_idle()
            self._idle_spot_cache, self._idle_spot_t = self._idle_spot(), time.monotonic()
            c = self.idle_cfg
            self._log("ap", f"Простой: {'отключать' if c['on'] else 'не отключать'} моторы, {c['minutes']:g} мин, "
                            f"стоянка ({c['park'][0]:+.0f}, {c['park'][1]:+.0f})")
            sp = self._idle_spot_cache
            if c["on"] and sp and not sp["ok"]:
                self.toast(f"На стоянке ({sp['x']:+.0f}, {sp['y']:+.0f}) платформу не опустить ниже ≈{sp['h']} мм над полом "
                           f"(плечи ≤ {self.IDLE_MAX_ARM:.0f}°) — моторы по простою отключаться не будут: "
                           f"отпущенная платформа упадёт и качнётся к центру", "warn")
        self._emit_state()
        return self._idle_json()

    def _idle_spot(self, park=None) -> Optional[dict]:
        """
        Где парковаться перед отключением: стоянка или точки ближе к центру по той же прямой, досягаемые
        на высоте переезда. Для каждой — докуда модель пускает вниз (плечи ≤ IDLE_MAX_ARM, кончик не ниже
        IDLE_MIN_TIP над полом). Первая, где окошко дальномера опустится до IDLE_TOF_MAX над полом (ok);
        иначе — первая досягаемая (с ней отключение откажет). None — пол не задан или не достать.
        """
        fl = float(self.link.state.floor_level or 0.0)
        if fl <= 0:
            return None
        px, py = park or self.idle_cfg["park"]
        z_travel, z_cap = fl - self.IDLE_TRAVEL, fl - (self.IDLE_CUP + self.IDLE_MIN_TIP)
        first = None
        for f in self.IDLE_PARK_STEPS:
            x, y = round(px * f, 1), round(py * f, 1)
            if not self._arm_ok(x, y, z_travel, self.IDLE_MAX_ARM):
                continue
            z = z_travel
            while z + 5.0 <= z_cap and self._arm_ok(x, y, z + 5.0, self.IDLE_MAX_ARM):
                z += 5.0
            spot = {"x": x, "y": y, "z": z, "h": round(fl - z), "ok": fl - z <= self.IDLE_TOF_MAX}
            if spot["ok"]:
                return spot
            first = first or spot
        return first

    def _idle_touch(self, now: Optional[float] = None) -> None:
        self._idle_last = time.monotonic() if now is None else now
        self._idle_warned = False
        self._idle_blocked = ""

    def _idle_activity(self) -> None:
        """Команда из пульта: человек рядом — отсчёт заново, начатое отключение — отменить."""
        self._idle_touch()
        if self._idle_running:
            self._idle_abort.set()
            self._motion_cancel.set()

    def _idle_refuse(self) -> None:
        """Команды, снимающие отмену (_motion_cancel.clear), во время парковки не пускаем: отключение не отменилось бы."""
        if self._idle_running:
            raise CommandError("Идёт отключение по простою — оно отменено, подожди пару секунд")

    def _idle_busy(self) -> bool:
        """Робот в деле: ход, очередь, операция, цикл захвата, авто-режим, доводка — отсчёт стоит на нуле."""
        st = self.link.state
        return bool(st.moving or st.queue > 0 or self._op_name or self.picker.is_busy() or self.hand.busy
                    or self.hand_auto.get("on") or self.top_servo.get("on") or self.auto_cfg.mode != "off")

    def _idle_status(self, now: Optional[float] = None) -> tuple:
        """(phase, left_s, note): idle — идёт отсчёт, warned — меньше минуты, sleeping — паркую, off — не считает."""
        if self._idle_running:
            return "sleeping", None, "паркую платформу и отключаю моторы"
        c, st = self.idle_cfg, self.link.state
        if not c["on"]:
            return "off", None, "выключено"
        if not self.link.connected:
            return "off", None, "нет связи"
        if not st.motors_held:
            return "off", None, "моторы отпущены"
        if self._idle_blocked:
            return "off", None, f"не отключил: {self._idle_blocked} — ждёт любого действия"
        now = time.monotonic() if now is None else now
        left = max(0.0, float(c["minutes"]) * 60.0 - (now - self._idle_last))
        return ("warned" if left <= self.IDLE_WARN_S else "idle"), round(left), ""

    def _idle_json(self) -> dict:
        c = self.idle_cfg
        phase, left, note = self._idle_status()
        return {"on": c["on"], "minutes": c["minutes"], "park": c["park"], "left_s": left, "phase": phase,
                "note": note, "spot": self._idle_spot_cache, "tof_max": self.IDLE_TOF_MAX}

    def _idle_tick(self, now: Optional[float] = None) -> None:
        """Раз в секунду: отсчёт, предупреждение за минуту, по нулю — парковка и отключение."""
        if self._idle_running:
            return
        now = time.monotonic() if now is None else now
        if self._idle_busy():
            self._idle_touch(now)
        phase, left, _ = self._idle_status(now)
        if phase == "off":
            self._idle_last, self._idle_warned = now, False      # не считаем; после включения — полный срок
            return
        if left <= self.IDLE_WARN_S and not self._idle_warned:
            self._idle_warned = True
            # опоздали с предупреждением (поток стоял) — минута после него всё равно будет
            total = float(self.idle_cfg["minutes"]) * 60.0
            self._idle_last = max(self._idle_last, now - (total - self.IDLE_WARN_S))
            self._log("wa", "Простой: через минуту моторы отключатся — любое действие отменит")
            self.toast("Через минуту моторы отключатся по простою — любое действие отменит", "warn")
            return
        if left <= 0:
            self._idle_fire()

    def _idle_fire(self) -> None:
        try:
            self._begin_op(self.IDLE_OP)
        except CommandError:
            self._idle_touch()                   # робот заняли в ту же секунду — значит, не простой
            return
        self._idle_abort.clear()                 # единственное место, где отмена парковки снимается
        self._idle_running = True
        self._log("ap", f"Простой {self.idle_cfg['minutes']:g} мин: паркую платформу и отключаю моторы")
        t = threading.Thread(target=self._idle_worker, daemon=True, name="idle-off")
        self._idle_thread = t
        try:
            t.start()
        except BaseException:
            self._idle_running = False
            self._end_op(); raise
        self._emit_state()

    def _idle_wait(self, s: float) -> None:
        self._idle_abort.wait(s * self.IDLE_PAUSE)

    def _idle_tof(self, n: int = 7) -> int:
        """Медиана дальномера за n замеров; −1 — не видит."""
        v = []
        for _ in range(n):
            if self.link.state.tof_ok and self.link.state.tof_mm > 0:
                v.append(int(self.link.state.tof_mm))
            self._idle_wait(0.07)
        return sorted(v)[len(v) // 2] if v else -1

    def _idle_worker(self) -> None:
        """
        Парковка перед отключением: строго вверх до высоты переезда → на стоянку → дальномер видит там пол →
        вниз по дальномеру до ≈ IDLE_TOF_GOAL (защита пола в плате — IDLE_GUARD, проверка на упор) →
        плата сбрасывает синхронизацию (stop) → моторы отпущены. Любое сомнение — моторы не отключаем.
        """
        link = self.link
        st = link.state
        lim = self.IDLE_MAX_ARM
        floor0, feed0, ramp0 = float(st.floor_mm or 0.0), float(st.feed or 0.0), int(st.ramp or 0)
        stalls0, floor_ev0 = int(st.stalls or 0), st.last_floor
        guard_set = speed_set = off = False
        why = ""

        def ok_at(x, y, z):
            return self._arm_ok(x, y, z, lim)

        def check():
            if self._idle_abort.is_set() or self._cancelled():
                raise CommandError("прервано")

        def restore():
            nonlocal guard_set, speed_set
            if guard_set or speed_set:
                g, s = guard_set, speed_set
                guard_set = speed_set = False
                self._restore_cfg(floor0 if g else None, feed0 if s else None, ramp0 if s else None, "Простой")
        try:
            no = ("нет связи" if not link.connected else "нет позы" if not st.synced else
                  "нет дальномера" if not st.tof_ok else "не задан уровень пола" if st.floor_level <= 0 else "")
            if no:
                raise CommandError(f"{no} — моторы не отключены, отключите сами, отведя платформу с коробки")
            fl = float(st.floor_level)
            z_travel = fl - self.IDLE_TRAVEL
            z_cap = fl - (self.IDLE_CUP + self.IDLE_MIN_TIP)          # ниже модель не пускает: кончик ≥ 30 мм над полом
            spot = self._idle_spot()
            self._idle_spot_cache = spot
            px, py = self.idle_cfg["park"]
            if spot is None:
                raise CommandError(f"стоянка ({px:+.0f}, {py:+.0f}) и точки ближе к центру недостижимы на высоте переезда")
            x, y = spot["x"], spot["y"]
            if not spot["ok"]:
                raise CommandError(f"на стоянке ({x:+.0f}, {y:+.0f}) платформу не опустить ниже ≈{spot['h']} мм над полом "
                                   f"(плечи ≤ {lim:.0f}°): отпущенная, она упадёт и качнётся к центру")
            link.speed(None, max(feed0, 30.0), ramp=600)               # медленнее 30 мм/с драйверы теряют ход
            speed_set = True
            self._lift_to(z_travel, ok_at, "Подъём перед стоянкой")
            check()
            self._go_flat(x, y, z_travel, "Переезд на стоянку", ok_at=ok_at)
            self._idle_wait(0.5)
            check()
            t = self._idle_tof(7)
            expect = fl - link.state.z
            if t < 0 or abs(t - expect) > self.IDLE_FLOOR_TOL:
                raise CommandError(f"под стоянкой ({x:+.0f}, {y:+.0f}) не пол: дальномер {t if t >= 0 else 'не видит'}, "
                                   f"ждал ≈{expect:.0f} мм (коробка?) — платформа осталась на высоте переезда")
            link.send({"type": "config", "floor": self.IDLE_GUARD}, with_id=False)
            guard_set = True
            self._idle_wait(0.3)
            link.speed(None, 30.0, ramp=600)                           # под защитой медленно: плата видит пол с опозданием
            z = link.state.z
            for margin in (15.0, 3.0):
                check()
                want = min(z + max(0.0, t - self.IDLE_TOF_GOAL - margin), z_cap)
                while want > z + 2 and not ok_at(x, y, want):
                    want -= 5.0
                if want <= z + 2:
                    break
                t_before, dz = t, want - z
                self._go_flat(x, y, want, "Спуск к полу", ok_at=ok_at)
                z = want
                self._idle_wait(0.4)
                t = self._idle_tof(9)
                if t < 0:
                    self._go_flat(x, y, z_travel, "Вверх: дальномер пропал")
                    raise CommandError("на спуске пропал дальномер — вернул на высоту переезда")
                if dz > 5 and (t_before - t) < 0.5 * dz:
                    self._go_flat(x, y, z_travel, "Вверх после упора")
                    raise CommandError(f"упор на спуске: ход {dz:.0f} мм, дальномер {t_before}→{t} — вернул на высоту переезда")
            if t > self.IDLE_TOF_MAX:
                raise CommandError(f"опустил только до {t} мм над полом (отключаю не выше {self.IDLE_TOF_MAX:.0f}): "
                                   f"отпущенная платформа упадёт")
            restore()
            check()
            st2 = link.state                     # последняя проверка: робот не заняли, пока парковались
            if (self._idle_abort.is_set() or self.picker.is_busy() or self.auto_cfg.mode != "off"
                    or self.hand_auto.get("on") or self.hand.busy or self.top_servo.get("on")
                    or st2.moving or st2.queue > 0):
                self._idle_abort.set()
                raise CommandError("прервано")
            link.stop()              # плата сама сбросит синхронизацию: иначе её сверка с дальномером поднимет тревогу, когда платформа осядет
            self._idle_wait(0.3)
            link.enable_motors(False)
            st.synced = False
            off = True
            msg = ("Моторы отключены по простою (платформа опущена к полу в парковке). "
                   "Чтобы продолжить: «Включить моторы» → «Поза по камерам»")
            self._log("ap", msg + f" · стоянка ({x:+.0f}, {y:+.0f}), дальномер {t} мм")
            self.toast(msg, "warn")
        except Exception as exc:
            text = str(exc)
            stalled = int(st.stalls or 0) > stalls0 or link.last_error in ("STALL", "TOF_DESYNC")
            if stalled or st.last_floor != floor_ev0:      # раньше отмены: упор сам ставит отмену
                why = (f"упор при парковке ({st.last_stall or st.last_floor})" if stalled
                       else f"защита по просвету при парковке ({st.last_floor})").replace(" — ", ", ")
                why += " — моторы не отключены" + ("" if st.synced else ", нужен SetPos")
                self._log("wa", f"Отключение по простою: {why}")
                self.toast(f"Отключение по простою: {why}", "crit")
            elif self._idle_abort.is_set() or self._cancelled():
                why = ""
                self._log("wa", f"Отключение по простою отменено ({text}) — моторы включены")
                self.toast("Отключение по простою отменено — моторы включены", "warn")
            else:
                why = text if "моторы не отключены" in text else text + " — моторы не отключены"
                self._log("wa", f"Отключение по простою: {why}")
                self.toast(f"Отключение по простою: {why}", "warn")
        finally:
            try:
                restore()
            except Exception:
                pass
            self._idle_touch()                   # отключил (считать нечего) или отменили — отсчёт заново
            if why and not off:
                self._idle_blocked = why.split(" — ")[0]   # не вышло — до следующего действия не пытаемся снова
            self._end_op()
            self._idle_running = False           # последним: до этого тик не запустит отключение второй раз
            self._emit_state()

    def _idle_loop(self) -> None:
        while not self._bg_stop.wait(1.0):
            try:
                ph0 = self._idle_status()[0]
                self._idle_tick()
                if time.monotonic() - self._idle_spot_t > 5.0:
                    self._idle_spot_cache, self._idle_spot_t = self._idle_spot(), time.monotonic()
                ph, left, _ = self._idle_status()
                if ph != ph0 or (left is not None and left <= 125):
                    self._emit_state()
                self._idle_err = ""
            except Exception as exc:
                if str(exc) != self._idle_err:
                    self._idle_err = str(exc)
                    self._log("er", f"Простой: {exc}")

    # ---------- калибровка
    def cmd_cal_jog(self, a: dict) -> dict:
        """Джог импульсами мимо кинематики: motor 0 = все три (чистый Z), 1..3 — одно плечо."""
        self._require_connected()
        steps = int(self._num(a, "steps"))
        motor = int(self._num(a, "motor", 0))
        if motor not in (0, 1, 2, 3):
            raise CommandError("Мотор: 0 (все), 1, 2 или 3")
        self._cal_session = True                 # калибровка по энкодерам драйверов: позу сами не трогаем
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
        self._cal_session = True
        self.link.request_drivers()
        return {"pending": True}

    def cmd_cal_reset(self, a: dict) -> dict:
        self.cal.reset()
        if self._cal_session:
            self._cal_session = False
            self._pose_request("калибровка сброшена", 1.0)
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
        self._enc_ref_ok = False                 # новый редуктор и зона; SetPos после записи создаст опору заново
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
            self._enc_ref_ok = False             # тот же счёт энкодера теперь — другой угол: позу решат камера и дальномер
            self.link.state.enc_ref = False
            self._emit_state()
            self._pose_request("редуктор изменён", 2.0)
        return {"gear": self.cal_quick_gear, "gear_now": gear_now}

    def cmd_cal_dir_test(self, a: dict) -> dict:
        self._require_connected()
        motor = int(self._num(a, "motor"))
        if motor not in (1, 2, 3):
            raise CommandError("Мотор 1, 2 или 3")
        self._cal_session = True
        self.link.send({"type": "raw", "motor": motor, "steps": 80, "rel": True}, with_id=False)
        self.link.state.synced = False
        return {}

    def cmd_dirs(self, a: dict) -> dict:
        self._require_connected()
        dirs = a.get("dirs")
        if not (isinstance(dirs, list) and len(dirs) == 3):
            raise CommandError("dirs: три знака ±1")
        self.link.set_limits(motor_dir=[1 if int(v) >= 0 else -1 for v in dirs], save=bool(a.get("save")))
        self._enc_ref_ok = False                 # другой знак мотора — те же счёты энкодера, другие углы
        self.link.state.enc_ref = False
        return {}

    # ---------- зрение: одна или несколько верхних камер (роли A, B…) и слияние их детекций
    RES_CHOICES = {"640x480": (640, 480), "1280x720": (1280, 720), "1920x1080": (1920, 1080)}
    IMGSZ_CHOICES = (416, 640, 960, 1280)

    @property
    def engine(self) -> Optional[VisionEngine]:
        """Главная камера (первая роль, обычно A): замеры, наведение по метке, параллакс."""
        return next(iter(self.engines.values()), None)

    def _cv_alive(self) -> bool:
        return bool(self._cv_thread and self._cv_thread.is_alive())

    def _demo_on(self) -> bool:
        return self.demo_world is not None

    def _map(self, role: str) -> PlaneMap:
        """Привязка камеры role. В демо — свои привязки в памяти, файл не трогаем."""
        maps = self.demo_maps if self._demo_on() else self.cam_maps
        pm = maps.get(role)
        if pm is None:
            pm = maps[role] = PlaneMap()
            e = self.engines.get(role)
            if e is not None:
                pm.set_frame(*e.frame_size)
        return pm

    def _role_arg(self, a: dict, default: str = "A") -> str:
        role = str(a.get("cam") or default).upper()
        if role not in ROLES:
            raise CommandError(f"Камера «{role}»? Роли: {', '.join(ROLES)}")
        return role

    def _roles(self) -> list[str]:
        """Роли в работе, а если зрение выключено — из настроек."""
        if self.engines:
            return list(self.engines)
        return [r for r, _ in zip(ROLES, self.vision_cfg.get("cams") or [0])]

    @staticmethod
    def _parse_cams(v) -> list[int]:
        if isinstance(v, str):
            v = [x for x in v.replace(";", ",").replace(" ", ",").split(",") if x.strip()]
        elif isinstance(v, (int, float)):
            v = [v]
        try:
            cams = [int(float(x)) for x in (v or [])]
        except (TypeError, ValueError):
            raise CommandError("Камеры — индексы через запятую, например 0,1")
        if not cams:
            raise CommandError("Укажи хотя бы одну камеру")
        if len(cams) > len(ROLES):
            raise CommandError(f"Камер не больше {len(ROLES)}")
        if len(set(cams)) != len(cams):
            raise CommandError("Одна и та же камера указана дважды")
        if any(c < 0 or c > 31 for c in cams):
            raise CommandError("Индекс камеры: 0 … 31")
        return cams

    # ---------- настройки камер и привязки — в cameras.json рядом с проектом
    def _load_cams(self) -> None:
        try:
            data = json.loads(self.cams_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except Exception as exc:
            self._log("wa", f"cameras.json не прочитан: {exc}")
            return
        if not isinstance(data, dict):
            self._log("wa", "cameras.json: не объект — беру настройки по умолчанию")
            return
        # каждая часть читается сама по себе: кривая запись не должна ронять запуск пульта
        v = data.get("vision") if isinstance(data.get("vision"), dict) else {}
        defaults = dict(self.vision_cfg)
        for k in ("cams", "model", "conf", "device", "res", "imgsz", "cam_h", "imgsz_roles"):
            if k in v:
                self.vision_cfg[k] = v[k]
        try:
            self.vision_cfg["cams"] = self._parse_cams(self.vision_cfg.get("cams"))
        except CommandError:
            self.vision_cfg["cams"] = defaults.get("cams") or [0, 1]
        fallback = {"conf": 0.40, "cam_h": 400.0, "imgsz": 960, "model": "medium", "device": "auto"}
        for k, conv in (("conf", float), ("cam_h", float), ("imgsz", int)):
            try:
                self.vision_cfg[k] = conv(float(self.vision_cfg.get(k)))
            except (TypeError, ValueError):
                self.vision_cfg[k] = defaults.get(k, fallback[k])
        if self.vision_cfg.get("imgsz") not in self.IMGSZ_CHOICES:
            self.vision_cfg["imgsz"] = fallback["imgsz"]
        # свой размер кадра для сети у отдельной камеры: B на платформе видит печенье вблизи и
        # крупно — при 1280 крупное теряется, при 640 находится (замер 2026-10-07)
        roles = self.vision_cfg.get("imgsz_roles")
        self.vision_cfg["imgsz_roles"] = ({str(r): int(x) for r, x in roles.items()
                                           if str(r) in ROLES and int(x) in self.IMGSZ_CHOICES}
                                          if isinstance(roles, dict) else {})
        if self.vision_cfg.get("res") not in self.RES_CHOICES:
            self.vision_cfg["res"] = "1920x1080"
        for k in ("model", "device"):
            if not isinstance(self.vision_cfg.get(k), str):
                self.vision_cfg[k] = defaults.get(k) if isinstance(defaults.get(k), str) else fallback[k]
        roles = data.get("roles") if isinstance(data.get("roles"), dict) else {}
        self.cam_roles = {r: {"index": x.get("index"), "uid": str(x.get("uid") or ""),
                              "name": str(x.get("name") or ""), "port": str(x.get("port") or "")}
                          for r, x in roles.items() if r in ROLES and isinstance(x, dict)}
        maps = data.get("maps") if isinstance(data.get("maps"), dict) else {}
        for r, m in maps.items():
            if r not in ROLES:
                continue
            try:
                self.cam_maps[r] = PlaneMap.from_dict(m)
            except Exception as exc:
                self._log("wa", f"Привязка камеры {r} из cameras.json не прочитана: {exc}")
        ov = data.get("overlay") if isinstance(data.get("overlay"), dict) else {}
        for k, val in ov.items():
            if k in self.cam_overlay:
                self.cam_overlay[k] = bool(val)

    def _save_cams(self) -> None:
        data = {"vision": {k: self.vision_cfg.get(k) for k in ("cams", "model", "conf", "device", "res", "imgsz", "cam_h",
                                                                "imgsz_roles")},
                "roles": self.cam_roles,
                "maps": {r: m.to_dict() for r, m in sorted(self.cam_maps.items()) if m.points or m.thumb},
                "overlay": self.cam_overlay}
        try:
            tmp = self.cams_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.cams_path)
        except Exception as exc:
            self._log("wa", f"Настройки камер не сохранились: {exc}")

    # ---------- запуск и остановка
    def cmd_vision_start(self, a: dict) -> dict:
        if self._cv_stopping():
            raise CommandError("Зрение ещё останавливается (дорабатывает кадр или замер) — подожди пару секунд")
        if self._cv_alive() or self.vision_starting:
            raise CommandError("Зрение уже запущено")
        cfg = dict(self.vision_cfg)
        for key in ("model", "conf", "device", "demo", "res", "imgsz", "cam_h"):
            if key in a and a[key] not in (None, ""):
                cfg[key] = a[key]
        if a.get("cams") not in (None, "", []):
            cfg["cams"] = a["cams"]
        elif a.get("camera") not in (None, ""):             # старый пульт: одна камера
            cfg["cams"] = [a["camera"]]
        cfg["cams"] = self._parse_cams(cfg.get("cams"))
        try:
            cfg["conf"] = float(cfg["conf"]); cfg["cam_h"] = float(cfg["cam_h"]); cfg["imgsz"] = int(float(cfg["imgsz"]))
        except (TypeError, ValueError):
            raise CommandError("conf, imgsz и H камеры — числа")
        if cfg["imgsz"] not in self.IMGSZ_CHOICES:
            raise CommandError(f"Размер для сети: {', '.join(map(str, self.IMGSZ_CHOICES))}")
        if str(cfg.get("res")) not in self.RES_CHOICES:
            raise CommandError(f"Разрешение: {', '.join(self.RES_CHOICES)}")
        cfg["demo"] = bool(cfg.get("demo"))
        if not cfg["demo"] and self.hand.on and self.hand.index in cfg["cams"]:
            raise CommandError(f"Камера {self.hand.index} уже открыта как камера платформы — выбери другой индекс")
        self.vision_cfg = cfg
        if not cfg["demo"]:
            self._save_cams()
        picked = bool(a.get("picked"))                   # человек сам выбрал индексы в пульте
        self.vision_starting = True
        self.vision_error = None
        self.vision_stopped = None
        self._cv_stop.clear()
        self.emit("vision", self._vision_json())

        def worker():
            engines: dict[str, VisionEngine] = {}
            roles: dict[str, dict] = {}
            world = DemoWorld() if cfg["demo"] else None
            w, h = self.RES_CHOICES[str(cfg["res"])]
            try:
                listing = [] if world else list_cameras()
                if listing and not picked:
                    self._follow_ports(cfg, listing)
                for role, idx in zip(ROLES, cfg["cams"]):
                    info = next((c for c in listing if c["index"] == idx), {})
                    roles[role] = {"index": idx, "uid": info.get("uid", ""), "name": info.get("name", ""),
                                   "port": info.get("port", "")}
                    eng = VisionEngine(VisionConfig(
                        camera_index=idx, model_size=cfg["model"], conf=cfg["conf"],
                        camera_height_mm=cfg["cam_h"], demo_mode=cfg["demo"], device=cfg["device"],
                        frame_width=w, frame_height=h, imgsz=int((cfg.get("imgsz_roles") or {}).get(role, cfg["imgsz"])),
                        iou=0.5, tracker="bytetrack.yaml", name=role,
                        threaded=True, preview_width=PREVIEW_W, show_tracker_panel=False, draw_hud=False,
                        demo_source=(lambda W, H, r=role: world.frame(r, W, H)) if world else None))
                    engines[role] = eng
                    eng.open()
                    if self._cv_stop.is_set():
                        break
            except Exception as exc:
                for e in engines.values():
                    try: e.close()
                    except Exception: pass
                bad = next(reversed(engines), "")
                self.vision_starting = False
                self.vision_error = (f"камера {bad}: " if bad and len(cfg["cams"]) > 1 else "") + str(exc)
                self._log("er", "Зрение: " + self.vision_error.replace("\n", " "))
                self.toast("Зрение не запустилось: " + self.vision_error.split("\n")[0], "crit")
                self.emit("vision", self._vision_json())
                return
            clash = (not world and self.hand.on and self.hand.index in cfg["cams"])
            if self._cv_stop.is_set() or clash:           # пока грузили модель, нажали «стоп» / открыли камеру платформы
                for e in engines.values():
                    try: e.close()
                    except Exception: pass
                self.vision_starting = False
                if clash:
                    self.vision_error = f"камеру {self.hand.index} за время запуска открыла камера платформы"
                    self.toast("Зрение не запустилось: " + self.vision_error, "crit")
                else:
                    self._log("ap", "Зрение: запуск отменён")
                self.emit("vision", self._vision_json())
                return
            self.demo_world = world
            if world:
                self.demo_maps = {"A": world.demo_map("A", w, h)}        # B — не привязана: пробуй «B по A»
            else:
                self.cam_roles.update(roles)
                self._save_cams()
            self._cam_note = {}
            for role, r in roles.items():
                pm = self._map(role)
                if not world and pm.points and pm.uid and r["uid"] and pm.uid != r["uid"]:
                    owner = next((o for o, m in self.cam_maps.items() if o != role and m.uid == r["uid"]), None)
                    self._cam_note[role] = (f"привязка {role} снята камерой {port_label(pm.uid)}, а сейчас тут "
                                            f"{port_label(r['uid'])}" + (f" — её привязка у роли {owner}: нажми «поменять A↔B»" if owner else ""))
            with self._frame_lock:
                self._clear_vision_state()
                self._ident_checked = False
                self.engines = engines
            self._apply_maps()
            self.vision_starting = False
            self._cv_thread = threading.Thread(target=self._cv_loop, daemon=True, name="vision")
            self._cv_thread.start()
            for e in engines.values():
                if e.device_warning:
                    self.toast(e.device_warning, "warn")
                    break
            names = ", ".join(f"{r}={e.cfg.camera_index} ({e.frame_size[0]}×{e.frame_size[1]})" for r, e in engines.items())
            self._log("ap", f"Зрение запущено: {'демо' if world else cfg['model']}, {self.engine.device_label}; камеры {names}")
            for role, note in self._cam_note.items():
                self._log("wa", f"Камера {role}: {note}")
            self.emit("vision", self._vision_json())
        threading.Thread(target=worker, daemon=True).start()
        return {"pending": True}

    def _follow_ports(self, cfg: dict, listing: list) -> None:
        """
        Индексы OpenCV сдвигаются, когда подключают ещё одну камеру (например, камеру
        платформы): её uniqueID может встать в сортировке раньше Brio. Роль A должна
        открыть ту же камеру (тот же USB-порт), что и в прошлый раз, а не «индекс 0».
        """
        by_uid = {c["uid"]: c["index"] for c in listing if c.get("uid")}
        cams = list(cfg["cams"])
        want = []
        for role, idx in zip(ROLES, cams):
            uid = self.cam_roles.get(role, {}).get("uid", "")
            want.append(by_uid.get(uid, idx) if uid else idx)
        if want != cams and len(set(want)) == len(want):
            moved = ", ".join(f"{r}: {o}→{n}" for r, o, n in zip(ROLES, cams, want) if o != n)
            self._log("wa", f"Индексы камер сдвинулись (подключили или переткнули камеру) — роли идут за портом: {moved}")
            cfg["cams"] = want
            self.vision_cfg["cams"] = want

    def cmd_cameras(self, a: dict) -> dict:
        """Камеры в порядке индексов OpenCV (на macOS — по uniqueID, как их нумерует AVFoundation)."""
        import sys as _sys
        if _sys.platform != "darwin":
            return {"cameras": [], "note": "список имён есть только на macOS; пробуй индексы 0, 1, 2"}
        cams = list_cameras()
        used = {e.cfg.camera_index: r for r, e in self.engines.items() if not e.cfg.demo_mode}
        for c in cams:
            c["role"] = used.get(c["index"]) or next((r for r, x in self.cam_roles.items() if x.get("uid") and x.get("uid") == c["uid"]), "")
            if self.hand.on and self.hand.index == c["index"]:
                c["role"] = "платформа"
        return {"cameras": cams}

    def cmd_vision_stop(self, a: dict) -> dict:
        self._stop_vision_auto()
        return {}

    def _stop_vision_auto(self) -> None:
        self.auto_cfg.mode = "off"
        self._top_servo_stop.set()
        self._cv_stop.set()
        th = self._cv_thread
        if th and th.is_alive():
            th.join(timeout=3.0)
        with self._frame_lock:
            self._cv_session += 1                     # поток, не успевший выйти, больше ничего не опубликует
            engines, self.engines = self.engines, {}
            self._clear_vision_state()
        if not (th and th.is_alive()):
            self._cv_thread = None
            for e in engines.values():                # поток жив — закроет сам в finally _cv_loop
                try: e.close()
                except Exception: pass
        self.demo_world = None
        for pm in list(self.cam_maps.values()) + list(self.demo_maps.values()):
            pm.set_frame(pm.w, pm.h)                  # масштаб последнего кадра больше не действует
        self.emit("vision", self._vision_json())
        self._emit_state()

    def _clear_vision_state(self) -> None:
        """Кадры, детекции и отметки прошлого запуска — вон (вызывать под _frame_lock)."""
        for d in (self._cam_jpeg, self._cam_raw, self._cam_raw_t, self._cam_dets, self._cam_stat):
            d.clear()
        self._dets = []
        self.cam_marks = {}
        self.fuser.reset()

    def _cv_stopping(self) -> bool:
        """Стоп нажат, но поток ещё дорабатывает кадр или замер."""
        th = self._cv_thread
        return bool(th and th.is_alive() and self._cv_stop.is_set())

    def cmd_vision_device(self, a: dict) -> dict:
        key = str(a.get("key", "auto"))
        self.vision_cfg["device"] = key
        if self.engines:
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
        for e in list(self.engines.values()):
            e.cfg.conf = self.vision_cfg["conf"]
            e.cfg.camera_height_mm = self.vision_cfg["cam_h"]
        if not self._demo_on():
            self._save_cams()
        return {}

    # ---------- цикл: кадр с каждой камеры → детекции → слияние → авто-режим → пульт
    def _cv_loop(self) -> None:
        engines = dict(self.engines)
        session = self._cv_session
        try:
            self._cv_loop_body(engines, session)
        except Exception as exc:                          # поток зрения не должен падать молча
            self._log("er", f"Зрение остановилось: {exc}")
            self.vision_stopped = str(exc)
        finally:
            with self._frame_lock:
                owned = session == self._cv_session      # не стоп и не новый запуск — ушли сами (камера отпала)
                if owned:
                    self._cv_session += 1
                    for role, e in engines.items():
                        if self.engines.get(role) is e:
                            self.engines.pop(role, None)
                    self._clear_vision_state()
            for e in engines.values():
                try: e.close()
                except Exception: pass
            if owned:
                self.auto_cfg.mode = "off"               # авто-режим без глаз не оставляем
                self._top_servo_stop.set()
                self.demo_world = None
            if self._cv_thread is threading.current_thread():
                self._cv_thread = None
            self.emit("vision", self._vision_json())
            self._emit_state()

    def _cv_current(self, engines: dict, session: int) -> bool:
        return (not self._cv_stop.is_set() and session == self._cv_session
                and all(self.engines.get(r) is e for r, e in engines.items()))

    def _cv_loop_body(self, engines: dict, session: int) -> None:
        if not engines:
            return
        misses = {r: 0 for r in engines}
        mode_text = {"off": "VIEW ONLY", "move": "MOVE-ONLY", "pick": "PICK-AND-PLACE"}
        while self._cv_current(engines, session):
            self._drain_cv_commands()
            frames = {}
            for role, eng in engines.items():
                hud = HudInfo(serial_online=self.link.connected, ready=self.link.ready.is_set(),
                              state_text="READY" if self.link.ready.is_set() else self.picker.state,
                              mode_text=mode_text[self.auto_cfg.mode], cam_text=role)
                vf = eng.read(hud, render=False)
                if vf is None:
                    misses[role] += 1
                    dead = eng.grabber is not None and not eng.grabber.alive
                    if dead or misses[role] > 20:
                        self._log("er", f"Камера {role} (индекс {eng.cfg.camera_index}) перестала отдавать кадры")
                        self.vision_stopped = f"камера {role} перестала отдавать кадры"
                        self.toast(f"Камера {role} отвалилась — зрение и авто-режим остановлены", "crit")
                        return
                    continue
                misses[role] = 0
                frames[role] = (vf, hud)
            if not frames:
                time.sleep(0.02)
                continue

            # слияние: у одного печенья — один ID, как бы камеры его ни видели. Время —
            # по самому свежему кадру пачки, а не по часам после инференса обеих камер
            now = max(vf.t_capture for vf, _ in frames.values())
            obs = {role: [CamObs(cam=role, tid=d.id, px=(d.bbox[0] + d.bbox[2]) / 2, py=(d.bbox[1] + d.bbox[3]) / 2,
                                 bbox=d.bbox, conf=d.conf, t=d.t, x=d.x_mm, y=d.y_mm, edge=d.edge)
                          for d in vf.detections]
                   for role, (vf, _) in frames.items()}
            tracks = self.fuser.update(obs, now)
            fused = [self._track_det(tr) for tr in tracks]
            for role, (vf, _) in frames.items():
                for d in vf.detections:
                    d.gid = self.fuser.gid_of(role, d.id)
                    if d.gid is not None:
                        d.color = id_color(d.gid)

            # кадры для пульта: боксы с общими ID, сетка привязки, оценки другой камеры
            out = {}
            for role, (vf, hud) in frames.items():
                eng = engines[role]
                others = [(m["x"], m["y"], cam) for d in fused for cam, m in d.cams.items()
                          if cam != role and m.get("x") is not None]
                img = eng.render(vf.raw.copy(), vf.detections, vf.fps, hud,
                                 overlay=lambda im, s, r=role, o=others: self._draw_cam_overlay(r, im, s, o))
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                out[role] = (buf.tobytes() if ok else None, vf, img.shape, eng.frame_size)
            with self._frame_lock:
                if not self._cv_current(engines, session):
                    return                            # остановили, пока считали: ничего не публикуем
                for role, (jpeg, vf, shape, fsize) in out.items():
                    if jpeg is not None:
                        self._cam_jpeg[role] = jpeg
                    self._cam_raw[role] = vf.raw
                    self._cam_raw_t[role] = vf.t_capture
                    self._cam_dets[role] = vf.detections
                    self._cam_stat[role] = {"fps": vf.fps, "frame": list(fsize),
                                            "preview": [int(shape[1]), int(shape[0])], "n": len(vf.detections)}
                self._dets = fused
                self._fps = sum(vf.fps for vf, _ in frames.values()) / len(frames)

            if not self._ident_checked and len(engines) >= 2 and len(frames) == len(engines):
                self._ident_checked = True
                self._check_identity()

            try:
                pickable = [d for d in fused if self._auto_ok(d)]
                message = self.auto.process(pickable)
                self._clean_tick(pickable, now)
            except Exception as exc:
                message = f"Ошибка авто-режима: {exc}"
                self.auto_cfg.mode = "off"
            if message:
                self._log("ap", message)
            if now - self._last_vision_emit >= VISION_EVENT_PERIOD:
                self._last_vision_emit = now
                self.emit("vision", self._vision_json())

    def _track_det(self, tr) -> Detection:
        """Общее печенье → Detection, как её ждут авто-режим, таблица и захват."""
        prim = tr.members.get(next((r for r in ROLES if r in tr.members), None)) or next(iter(tr.members.values()))
        cams = {cam: {"px": round(o.px, 1), "py": round(o.py, 1),
                      "x": None if o.x is None else round(o.x, 1), "y": None if o.y is None else round(o.y, 1),
                      "conf": round(o.conf, 2), "edge": o.edge, "tid": o.tid}
                for cam, o in sorted(tr.members.items())}
        pos = tr.x is not None and tr.y is not None
        return Detection(
            id=tr.gid, x_px=int(prim.px), y_px=int(prim.py), bbox=tuple(int(v) for v in prim.bbox),
            x_mm=round(tr.x, 1) if pos else None, y_mm=round(tr.y, 1) if pos else None,
            x_raw=round(prim.px, 1), y_raw=round(prim.py, 1),
            vx=round(tr.vx, 1), vy=round(tr.vy, 1), speed=round(math.hypot(tr.vx, tr.vy), 1),
            conf=tr.conf, color=id_color(tr.gid), gid=tr.gid, cam=prim.cam, t=tr.t, edge=prim.edge,
            cams=cams, spread=max(tr.spread, tr.conflict))

    DROP_ZONE_MM = 90.0          # печенья на полу у точки сброса — уже взятые (камера видит их «на высоте коробки»)

    def _in_drop_zone(self, d) -> bool:
        if d.x_mm is None or d.y_mm is None:
            return False
        cfg = self.pick_cfg
        return math.hypot(float(d.x_mm) - cfg.drop_x, float(d.y_mm) - cfg.drop_y) <= self.DROP_ZONE_MM

    def _auto_ok(self, d) -> bool:
        # spread — и расхождение внутри печенья, и конфликт с печеньем другой камеры рядом:
        # одно печенье, которое камеры видят в разных местах, брать нельзя ни по одной из них
        # с A — без этой проверки: общая точка почти целиком по A (у B вес в ~40 раз меньше), см. _fixed_xy
        return (d.x_mm is not None and d.y_mm is not None and not self._in_drop_zone(d)
                and (d.spread <= SPREAD_LIMIT_MM or self._fixed_xy(d) is not None))

    def _apply_maps(self) -> None:
        """Привязки → движкам (пиксель → мм) и веса камер → слиянию."""
        g = self.cup_guide.get()
        for role, e in list(self.engines.items()):
            pm = self._map(role)
            pm.set_frame(*e.frame_size)
            if g is not None and role == g.role and not pm.ok:
                # камера на платформе: постоянной привязки нет — мм по модели присоски от текущей позы и дальномера
                e.mapper = (lambda px, py, r=role, w=e.frame_size: self._platform_mm(r, px, py, w))
                self.fuser.set_sigma(role, self.PLATFORM_SIGMA_MM)
                self.fuser.set_footprint(role, [])
                continue
            e.mapper = pm.to_robot
            self.fuser.set_sigma(role, pm.sigma())
            self.fuser.set_footprint(role, pm.footprint(*e.frame_size) if pm.ok else [])

    # камера на платформе: модель присоски ±4 мм по своим кадрам, но наклон платформы зависит от позы —
    # над печеньями 2026-10-07 от A расходилась на 3…15 мм; вес маленький, чтобы не тянула точку A
    PLATFORM_SIGMA_MM = 15.0

    def _platform_mm(self, role: str, px: float, py: float, size) -> Optional[tuple]:
        """Пиксель кадра камеры на платформе → мм робота (как клик-наведение). Нет позы, едем, нет дальномера,
        ближе снятого диапазона — None: на ходу поза в состоянии — цель, а не факт."""
        st = self.link.state
        if not st.synced or st.moving or st.queue:
            return None
        # печенья лежат на коробке: дальномер видит пол — модель кладёт их на пол, ошибка в разы больше печенья
        box = getattr(self, "box", None)
        lid = float(st.floor_level) - float(st.z) - (float(box["height"]) if box else 110.0)
        if not (st.tof_ok and st.tof_mm and st.floor_level > 0 and abs(float(st.tof_mm) - lid) < 15):
            return None
        try:
            W, H = size
            q = self._aim_point(role, px / float(W), py / float(H), {})
        except Exception:
            return None
        if math.hypot(q["sx"] - st.x, q["sy"] - st.y) > self.PLATFORM_NEAR_MM:
            return None                          # издалека наискосок — десятки мм ошибки
        return (round(q["sx"], 1), round(q["sy"], 1))

    PLATFORM_NEAR_MM = 120.0     # дальше от оси присоски B ошибалась на 10…30 мм (замер 2026-10-07)

    def _draw_cam_overlay(self, role: str, img, s: float, others: list) -> None:
        ov = self.cam_overlay
        draw_overlay(img, s, self._map(role), grid=ov["grid"], points=ov["points"],
                     others=others if ov["others"] else None)
        m = self.cam_marks.get(role)
        if m:
            c = (int(m["px"] * s), int(m["py"] * s))
            cv2.circle(img, c, 18, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.circle(img, c, 18, (0, 240, 255), 2, cv2.LINE_AA)
            cv2.putText(img, "MARK", (c[0] + 20, c[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 240, 255), 1, cv2.LINE_AA)
        # камера на платформе: ось присоски и куда она сядет (модель — cup_guide.json)
        g = self.cup_guide.get() if ov.get("cup", True) else None
        if g is not None and role == g.role:
            st = self.link.state
            tof = float(st.tof_mm) if st.tof_ok and st.tof_mm and st.tof_mm > 0 else None
            self._cup_info[role] = draw_cup_guide(img, g, tof)
        else:
            self._cup_info.pop(role, None)
        try:
            self._draw_aim(role, img, s)
        except Exception:
            pass                                     # мишень — подсказка, кадр важнее

    def _draw_aim(self, role: str, img, s: float) -> None:
        """
        Мишень наведения кликом (cmd_aim): малиновые круг и крест там, куда показали, — пока идёт ход
        и AIM_MARK_S с после. На камере платформы та же точка поверхности пересчитывается по ходу
        платформы (модель cup_guide): мишень остаётся на месте в мире, а не в кадре.
        """
        m = self._aim_marks.get(role)
        if not m:
            return
        if m["until"] is not None and time.monotonic() > m["until"]:
            if self._aim_marks.get(role) is m:
                self._aim_marks.pop(role, None)
            return
        H, W = img.shape[:2]
        p = (m["px"] * s, m["py"] * s)
        if m.get("w") is not None:
            g = self.cup_guide.get()
            if g is None or g.role != role:
                return
            st = self.link.state
            wx, wy, wz = m["w"]
            q, ok, _ = g.project([[wx - st.x, wy - st.y, st.z - wz]])    # поверхность: Z = −(wz − z)
            if not ok[0]:
                return
            p = (q[0, 0] * W / g.w, q[0, 1] * H / g.h)
        if not (math.isfinite(p[0]) and math.isfinite(p[1]) and 0 <= p[0] < W and 0 <= p[1] < H):
            return
        c = (int(round(p[0])), int(round(p[1])))
        u = W / 960.0
        r = max(6, int(round(12 * u)))
        L = int(round(1.7 * r))
        t = max(1, int(round(2 * u)))
        for col, tt in (((0, 0, 0), t + 2), ((255, 0, 255), t)):
            cv2.circle(img, c, r, col, tt, cv2.LINE_AA)
            cv2.line(img, (c[0] - L, c[1]), (c[0] + L, c[1]), col, tt, cv2.LINE_AA)
            cv2.line(img, (c[0], c[1] - L), (c[0], c[1] + L), col, tt, cv2.LINE_AA)

    def _check_identity(self) -> None:
        """Не переткнули ли камеры: сравниваем вид каждой с отпечатком, снятым при её привязке."""
        roles = list(self.engines)[:2]
        if len(roles) < 2 or self._demo_on():
            return
        a, b = roles
        ta, tb = thumb_decode(self._map(a).thumb), thumb_decode(self._map(b).thumb)
        with self._frame_lock:
            fa, fb = self._cam_raw.get(a), self._cam_raw.get(b)
        if fa is None or fb is None:
            return
        ca, cb = make_thumb(fa), make_thumb(fb)
        s_aa, s_bb = thumb_score(ca, ta), thumb_score(cb, tb)
        s_ab, s_ba = thumb_score(ca, tb), thumb_score(cb, ta)
        if None not in (s_aa, s_bb, s_ab, s_ba):
            straight, swapped = (s_aa + s_bb) / 2, (s_ab + s_ba) / 2
            self._log("ap", f"Камеры: сходство с видом при привязке {straight:.2f}, накрест {swapped:.2f}")
            if swapped > straight + 0.2:
                text = f"похоже, камеры {a} и {b} поменялись местами (переткнули USB?) — нажми «поменять A↔B»"
                self._cam_note[a] = self._cam_note[b] = text
                self._log("wa", "Камеры: " + text)
                self.toast("Камеры " + text, "warn")
                return
        for role, sc in ((a, s_aa), (b, s_bb)):
            if sc is not None and sc < 0.25:
                self._cam_note[role] = "вид сильно отличается от того, что был при привязке — камеру сдвинули? проверь по сетке"
                self._log("wa", f"Камера {role}: {self._cam_note[role]} (сходство {sc:.2f})")

    def _drain_cv_commands(self) -> None:
        while True:
            try:
                kind, payload = self._cv_commands.get_nowait()
            except queue.Empty:
                return
            if self.engine is None:
                continue
            if kind == "device":
                warning = None
                for e in list(self.engines.values()):
                    warning = e.set_device(payload) or warning
                self.toast(warning if warning else f"Вычислитель: {self.engine.device_label}",
                           "warn" if warning else "ok")
                self.emit("vision", self._vision_json())
            elif kind == "bench":
                eng = self.engine
                original = eng.device_key
                results = []
                for info in detect_devices():
                    if not info.available or info.key == "auto":
                        continue
                    eng.set_device(info.key)
                    for _ in range(16):
                        if self._cv_stop.is_set():
                            break
                        eng.read(render=False)
                    if self._cv_stop.is_set():
                        break
                    results.append(f"{info.label}: {eng.inference_ms:.0f} мс")
                eng.set_device(original)
                text = "Замер: " + "  |  ".join(results)
                self._log("ap", text)
                self.toast(text, "ok")
                self.emit("vision", self._vision_json())

    def _first_role(self, role: Optional[str]) -> Optional[str]:
        if role:
            return role.upper()
        return next(iter(self.engines), None) or next(iter(self._cam_jpeg), None)

    def latest_jpeg(self, role: Optional[str] = None) -> Optional[bytes]:
        with self._frame_lock:
            return self._cam_jpeg.get(self._first_role(role) or "")

    def latest_raw_jpeg(self, role: Optional[str] = None) -> Optional[bytes]:
        """Кадр камеры без разметки. Кодируется по запросу: 1080p в JPEG — заметная работа."""
        fr = self.latest_raw_frame(role)
        if fr is None:
            return None
        ok, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return buf.tobytes() if ok else None

    def latest_raw_frame(self, role: Optional[str] = None):
        with self._frame_lock:
            return self._cam_raw.get(self._first_role(role) or "")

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
        # метку ищем в кадре главной камеры; шаг «пиксели → мм робота» — по якобиану её привязки
        role = next(iter(self.engines), "A")
        pm = self._map(role)
        if not pm.ok:
            raise CommandError(f"камера {role} не привязана к роботу — наведению не из чего считать шаг")
        x, y = st.x, st.y
        near = None; best = None
        for it in range(max_iter + 1):
            if self._top_servo_stop.is_set() or self._cancelled():
                return best
            time.sleep(1.2 if it else 0.6)
            det = next((d for d in self._dets if d.id == det_id), None)
            if det is None:
                self._log("wa", f"Наведение: печенье ID {det_id} пропало из кадра"); return best
            seen = det.cams.get(role)
            if seen is None:
                self._log("wa", f"Наведение: печенье ID {det_id} не видно камере {role}"); return best
            mark = self._mark_px(near=near)
            if mark is None:
                self._log("wa", "Наведение: метка платформы не видна"); return best
            near = mark; self.top_servo["mark"] = [round(mark[0], 1), round(mark[1], 1)]
            # где должна быть метка, когда платформа над печеньем: печенье минус параллакс на разницу высот
            exp = (seen["px"] - v[0] * (z_floor - z), seen["py"] - v[1] * (z_floor - z))
            err = (exp[0] - mark[0], exp[1] - mark[1]); e = (err[0] ** 2 + err[1] ** 2) ** 0.5
            if best is None or e < best[2]:
                best = (x, y, e)
            self._log("ap", f"Наведение {it}: метка ({mark[0]:.0f},{mark[1]:.0f}), цель ({exp[0]:.0f},{exp[1]:.0f}), промах {err[0]:+.0f}/{err[1]:+.0f} px")
            self.top_servo["note"] = f"ID {det_id}: промах {e:.0f} px"
            self.emit("vision", self._vision_json())
            if e <= tol_px or it == max_iter:
                return best
            J = pm.jacobian(mark[0], mark[1])                                 # мм робота на пиксель
            if J is None:
                return best
            dx = float(J[0, 0] * err[0] + J[0, 1] * err[1])
            dy = float(J[1, 0] * err[0] + J[1, 1] * err[1])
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

    def _path_dev(self, p0, p1, n: int = 8) -> float:
        """
        Насколько ход одним махом уходит от прямой p0→p1, мм. Плата ведёт такой ход по углам плеч,
        а не по прямой: длинный переезд на одной высоте провисает в середине (375 мм у края — на 38 мм).
        """
        kin, sag = self.auto.kinematics, self.link._sag_at
        a0 = kin.angles_raw(p0[0], p0[1], p0[2] - sag(p0[0], p0[1]))
        a1 = kin.angles_raw(p1[0], p1[1], p1[2] - sag(p1[0], p1[1]))
        if not a0 or not a1:
            return float("inf")
        d = np.subtract(p1, p0)
        dd = float(np.dot(d, d))
        worst, g = 0.0, (p0[0], p0[1], p0[2] - sag(p0[0], p0[1]))
        for i in range(1, n):
            t = i / n
            q = kin.forward(tuple(a0[j] + (a1[j] - a0[j]) * t for j in range(3)), guess=g)
            if q is None:
                return float("inf")
            g = q
            v = np.array([q[0], q[1], q[2] + sag(q[0], q[1])]) - p0
            u = min(1.0, max(0.0, float(np.dot(v, d)) / dd)) if dd > 1e-9 else 0.0
            worst = max(worst, float(np.linalg.norm(v - u * d)))
        return worst

    def _flat_path(self, p0, p1, tol: float = 5.0, depth: int = 0) -> list:
        """Точки пути p0→p1: ход делится пополам, пока каждый кусок отходит от прямой не больше tol мм."""
        p0, p1 = tuple(float(v) for v in p0), tuple(float(v) for v in p1)
        if depth >= 5 or self._path_dev(p0, p1) <= tol:
            return [p1]
        m = tuple((p0[j] + p1[j]) / 2.0 for j in range(3))
        return self._flat_path(p0, m, tol, depth + 1) + self._flat_path(m, p1, tol, depth + 1)

    def _go_flat(self, x: float, y: float, z: float, what: str, tol: float = 5.0,
                 ok_at: Optional[Callable] = None) -> None:
        """
        Ход к точке почти по прямой (см. _flat_path); каждый кусок — отдельный ход с ожиданием.
        ok_at(x, y, z) — проверить все точки пути заранее: хоть одна мимо — отказ, ничего не тронув.
        """
        link = self.link
        st = link.state
        pts = self._flat_path((st.x, st.y, st.z), (x, y, z), tol)
        if ok_at is not None and not all(ok_at(*q) for q in pts):
            raise CommandError(f"{what}: путь выходит из досягаемого")
        for wx, wy, wz in pts:
            if self._cancelled() or not link.connected or not link.state.synced:
                raise CommandError("прервано")
            if not link.wait_done(link.move(round(wx, 1), round(wy, 1), round(wz, 1)), timeout=60.0):
                raise CommandError(f"{what}: не доехал ({link.last_error or 'нет ответа'})")

    def _lift_to(self, z_travel: float, ok_at, what: str = "Подъём на высоту переезда") -> None:
        """Платформа ниже высоты переезда (z растёт вниз) — сначала строго вверх на месте: косой ход снизу заденет коробку."""
        s = self.link.state
        if s.z > z_travel + 1:
            if not ok_at(s.x, s.y, z_travel):
                raise CommandError(f"Из ({s.x:+.0f}, {s.y:+.0f}) не подняться на высоту переезда — подними платформу вручную")
            self._go_flat(s.x, s.y, z_travel, what)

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
        # касание: последние grip_slow_mm спуска — медленно и с пониженной защитой пола
        for key, lo, hi, name in (("grip_feed", 3.0, 60.0, "Скорость касания, мм/с"),
                                  ("grip_dwell_s", 0.0, 5.0, "Выдержка внизу, с"),
                                  ("grip_floor_mm", 60.0, 100.0, "Защита на касании, мм")):
            if a.get(key) not in (None, ""):
                v = self._num(a, key)
                if not lo <= v <= hi:
                    raise CommandError(f"{name}: {lo:g} … {hi:g}")
                setattr(new, key, v)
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

    # ---------- уборка всех печений: одна кнопка, скорость, стоп
    CLEAN_SPEEDS = {                                # (подача мм/с, разгон мс, подпись) — как пресеты в настройках
        "slow": (40.0, 500, "медленно"), "mid": (80.0, 300, "средне"),
        "fast": (150.0, 150, "быстро"), "max": (250.0, 100, "очень быстро")}
    CLEAN_DONE_S = 6.0               # столько секунд у сброса не видно ни одного печенья — уборка закончена

    def _clean_left(self) -> int:
        """Сколько печений авто-режим ещё возьмёт (без взятых, без зоны сброса, без «не берущихся» мест)."""
        n = 0
        for d in self._dets:
            if not self._auto_ok(d) or self._det_why(d):
                continue
            if self.auto.tries_at(d.x_mm, d.y_mm) >= self.auto_cfg.max_tries:
                continue
            n += 1
        return n

    def _clean_json(self) -> dict:
        c = self.clean
        hidden = sum(1 for it in c["inv"] if it["state"] == "wait" and time.time() - it["seen"] > 2.0) if c["on"] else 0
        return {"on": bool(c["on"]), "speed": c["speed"], "picked": max(0, self.picker.cycles_done - int(c["start"])),
                "left": self._clean_left() if self._cv_alive() else None, "hidden": hidden, "msg": c["msg"],
                "looking": bool(c["on"] and c["look_t"]),
                "speeds": {k: [v[0], v[2]] for k, v in self.CLEAN_SPEEDS.items()}}

    # ---------- инвентаризация уборки: что лежало в начале, что добавилось, что взято. Под платформой и плечами
    # печенье камере не видно — «брать нечего» ещё не значит «всё убрано» (2026-10-08 последнее осталось)
    CLEAN_MATCH_MM = 25.0            # то же печенье в списке (A ±3 мм, плюс смещение при неудачном захвате)
    CLEAN_LOOKS = 3                  # столько раз отъехать и посмотреть на скрытые места, прежде чем сдаться
    CLEAN_LOOK_WAIT_S = 2.0          # после отъезда — столько смотреть

    def _clean_inv_update(self, pickable: list, now: float) -> None:
        c = self.clean
        for d in pickable:
            if d.x_mm is None or d.conf < self.auto_cfg.min_conf:
                continue
            it = next((it for it in c["inv"]
                       if math.hypot(it["x"] - d.x_mm, it["y"] - d.y_mm) <= self.CLEAN_MATCH_MM), None)
            if it is None:
                c["inv"].append({"x": float(d.x_mm), "y": float(d.y_mm), "state": "wait", "seen": now,
                                 "added": bool(c.get("inv_ready"))})
                if c.get("inv_ready"):
                    self._log("ap", f"Уборка: добавилось печенье ({d.x_mm:+.0f}, {d.y_mm:+.0f})")
            else:
                it["seen"] = now
                if it["state"] in ("picked", "gone"):
                    it["state"] = "wait"             # «взятое» лежит на месте — присоска не удержала
                it["x"], it["y"] = float(d.x_mm), float(d.y_mm)

    def _clean_mark_picked(self, xy: Optional[tuple]) -> None:
        if not xy or not self.clean["on"]:
            return
        it = min(self.clean["inv"], key=lambda it: math.hypot(it["x"] - xy[0], it["y"] - xy[1]), default=None)
        if it is not None and math.hypot(it["x"] - xy[0], it["y"] - xy[1]) <= self.CLEAN_MATCH_MM:
            it["state"], it["seen"] = "picked", 0.0

    def _clean_look_pose(self, hidden: list) -> Optional[tuple]:
        """Куда отъехать, чтобы не загораживать скрытые места: на высоте подлёта, плечи не круче 75°,
        как можно дальше от этих мест (платформа и плечи закрывают то, что рядом с ними и под ними)."""
        z = self.pick_cfg.z_approach
        cands = [(self.pick_cfg.drop_x, self.pick_cfg.drop_y)]
        for r in (230.0, 180.0, 130.0):
            for k in range(12):
                a = math.radians(30.0 * k)
                cands.append((round(r * math.cos(a), 1), round(r * math.sin(a), 1)))
        best = None
        for x, y in cands:
            if self.clean["look_xy"] and math.hypot(x - self.clean["look_xy"][0], y - self.clean["look_xy"][1]) < 60:
                continue                             # с этого места уже смотрели
            if not self._arm_ok(x, y, z, 75.0):
                continue
            score = min(math.hypot(x - it["x"], y - it["y"]) for it in hidden)
            if best is None or score > best[0]:
                best = (score, x, y)
        return (best[1], best[2]) if best else None

    def _clean_apply_speed(self, key: str) -> None:
        feed, ramp, name = self.CLEAN_SPEEDS[key]
        self.link.speed(None, feed, ramp=ramp)     # без записи в плату: у платы остаётся своя скорость по умолчанию
        self.clean["speed"] = key
        self._log("ap", f"Уборка: скорость «{name}» — {feed:.0f} мм/с, разгон {ramp} мс")

    def cmd_clean_speed(self, a: dict) -> dict:
        key = str(a.get("speed", ""))
        if key not in self.CLEAN_SPEEDS:
            raise CommandError("Скорость: slow | mid | fast | max")
        self.clean["speed"] = key
        self._save_params()
        if self.link.connected:
            self._clean_apply_speed(key)           # во время уборки — со следующего хода
        self._emit_state()
        return self._clean_json()

    def cmd_clean(self, a: dict) -> dict:
        """«Убрать все печенья»: авто-режим «захват» с выбранной скоростью — по одному, ближайшее первым,
        сброс за коробкой; заканчивает сам, когда у коробки печений не осталось."""
        if a.get("speed") in self.CLEAN_SPEEDS:
            self.clean["speed"] = str(a["speed"])
        if self.pick_cfg.firmware_cycle:
            # медленное касание и пониженная защита пола есть только в цикле пульта
            self.pick_cfg.firmware_cycle = False
            self._save_params()
            self._log("ap", "Уборка: цикл захвата — на стороне пульта (медленное касание)")
        if self.link.connected:
            self._clean_apply_speed(self.clean["speed"])
        self.cmd_auto_mode({"mode": "pick"})       # проверки: поза, зрение, привязка, параметры захвата
        self.clean.update(on=True, start=self.picker.cycles_done, msg="", idle_since=0.0, inv=[], looks=0,
                          look_t=0.0, look_xy=None, inv_ready=False)
        left = self._clean_left()
        self._log("ap", f"Уборка запущена: печений {left}, скорость «{self.CLEAN_SPEEDS[self.clean['speed']][2]}»")
        self._emit_state()
        return self._clean_json()

    def _clean_tick(self, pickable: list, now: float) -> None:
        """Уборка: список печений ведём по ходу; «брать нечего» CLEAN_DONE_S секунд — сверка со списком:
        есть неубранные и невидимые (под платформой или плечом) — отъехать и посмотреть, иначе — готово."""
        c = self.clean
        if not c["on"]:
            return
        if self.auto_cfg.mode != "pick":
            c.update(on=False, msg=c["msg"] or "остановлено")
            return
        st = self.link.state
        busy = self.picker.is_busy() or st.moving or st.queue
        if not busy:
            self._clean_inv_update(pickable, now)    # только с места: на ходу метки и детекции смазаны
            c["inv_ready"] = True
        if busy and c["look_t"]:
            c["look_t"] = now                        # отъезд ещё идёт — смотреть начнём с его конца
        if busy or self.auto.choose(pickable) is not None:
            c["idle_since"] = 0.0
            if not busy:
                c["look_t"] = 0.0                    # после отъезда нашлось — уборка продолжается
            return
        if c["look_t"]:                              # отъехали посмотреть — дать камере разглядеть
            if now - c["look_t"] < self.CLEAN_LOOK_WAIT_S:
                return
            c["look_t"] = 0.0
            c["idle_since"] = now - (self.CLEAN_DONE_S - 1.0)   # посмотрели — решаем через секунду
        if not c["idle_since"]:
            c["idle_since"] = now
            return
        if now - c["idle_since"] < self.CLEAN_DONE_S:
            return
        tries_out = lambda it: self.auto.tries_at(it["x"], it["y"]) >= self.auto_cfg.max_tries
        hidden = [it for it in c["inv"] if it["state"] == "wait" and now - it["seen"] > self.CLEAN_DONE_S - 1
                  and not tries_out(it)]
        if hidden and c["looks"] < self.CLEAN_LOOKS:
            pose = self._clean_look_pose(hidden)
            if pose is not None:
                c["looks"] += 1
                c["look_xy"] = pose
                c["look_t"] = now                    # пока едет — сдвигается; по концу хода — CLEAN_LOOK_WAIT_S смотреть
                self._log("ap", f"Уборка: не видно {len(hidden)} печ. из списка (" + ", ".join(
                    f"{it['x']:+.0f} {it['y']:+.0f}" for it in hidden) + f") — отъезжаю посмотреть в ({pose[0]:+.0f}, {pose[1]:+.0f})")
                try:
                    self._move_segmented(pose[0], pose[1], self.pick_cfg.z_approach)
                except Exception as exc:
                    self._log("wa", f"Уборка: отъехать посмотреть не вышло — {exc}")
                    c["look_t"] = 0.0
                return
        for it in hidden:
            it["state"] = "gone"
        self.auto_cfg.mode = "off"
        n = max(0, self.picker.cycles_done - int(c["start"]))
        skipped = sum(1 for tx, ty, k in self.auto.tried if k >= self.auto_cfg.max_tries)
        lost = len(hidden)
        tail = (f", не взялось {skipped}" if skipped else "") + (f", не нашёл {lost} (смотрел с {c['looks']} мест)" if lost else "")
        c.update(on=False, msg=f"готово: убрано {n}{tail}")
        self._log("ap", f"Уборка закончена: циклов {n}{tail}")
        self.toast(f"Уборка закончена: убрано {n}{tail}", "ok" if not lost else "warn")
        self._emit_state()

    def cmd_auto_mode(self, a: dict) -> dict:
        mode = str(a.get("mode", "off"))
        if mode not in ("off", "move", "pick"):
            raise CommandError("mode: off | move | pick")
        if mode != "off":
            self._require_synced()
            if not self._cv_alive():
                raise CommandError("Сначала запусти зрение")
            if not any(self._map(r).ok for r in self.engines):
                raise CommandError("Ни одна камера не привязана к роботу — сначала привязка (вкладка «Зрение»)")
            problem = self.pick_cfg.validate(*self._zrange())
            if problem:
                raise CommandError(problem)
        if mode != "off":
            self._idle_refuse()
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
        if not self._cv_alive() or self._cv_stopping():
            raise CommandError("Зрение не работает — координаты печенья устарели")
        with self._frame_lock:
            dets = list(self._dets)
        for d in dets:
            if d.id == det_id:
                return d
        t = self._target
        if t and t["id"] == det_id and time.time() - t["t"] < self.TARGET_KEEP_S:
            # над печеньем платформа закрыла его от верхней камеры — берём запомненную точку
            return types.SimpleNamespace(id=det_id, x_mm=t["x"], y_mm=t["y"], conf=t["conf"], spread=0.0,
                                         cams={t["src"]: {"x": t["x"], "y": t["y"], "conf": t["conf"]}}, kept=True)
        raise CommandError("Это печенье уже вышло из кадра")

    TARGET_KEEP_S = 600.0        # запомненная цель живёт столько; печенья сами не ползают
    TARGET_SHADOW_MM = 160.0     # платформа ближе — верхняя камера видит печенье не целиком

    def _fixed_xy(self, d) -> Optional[tuple]:
        """Координаты печенья по неподвижной камере (A), если она его видит: (x, y, роль).
        Камера на платформе смотрит наискосок, наклон платформы зависит от позы — замер 2026-10-07 по пяти
        печеньям: от A расходится на 3…15 мм, а поза платформы по меткам в кадре A — в пределах 1…3 мм.
        Поэтому цель — по A, а B только держит печенье в списке, когда A его не видит."""
        g = self.cup_guide.get()
        for role, m in (getattr(d, "cams", None) or {}).items():
            if g is not None and role == g.role:
                continue
            if m.get("x") is not None and m.get("y") is not None and self._map(role).ok:
                return float(m["x"]), float(m["y"]), role
        return None

    def _det_target(self, a: dict):
        """Печенье для движения: точка по неподвижной камере, иначе по общей оценке без спора камер.
        Запоминается как цель — строка пропадёт, когда платформа закроет печенье."""
        d = self._det_by_id(a)
        fx = self._fixed_xy(d)
        old, st = self._target, self.link.state
        if (fx is not None and old and old["id"] == d.id and old.get("fixed")
                and math.hypot(st.x - old["x"], st.y - old["y"]) < self.TARGET_SHADOW_MM):
            # платформа рядом с печеньем закрывает его от A частично — рамка уже, центр съезжает
            # (2026-10-07: на 18 мм); точка, снятая до подлёта, вернее
            fx = (old["x"], old["y"], old["src"])
        if fx is not None:
            x, y, src = fx
        else:
            if d.x_mm is None or d.y_mm is None:
                raise CommandError(f"ID {d.id}: камера, которая его видит, не привязана к роботу")
            if d.spread > SPREAD_LIMIT_MM:
                raise CommandError(f"ID {d.id}: камеры расходятся на {d.spread:.0f} мм — проверь привязку")
            x, y = float(d.x_mm), float(d.y_mm)
            src = next(iter(getattr(d, "cams", None) or {"?": 0}))
        t = types.SimpleNamespace(id=d.id, x_mm=round(x, 1), y_mm=round(y, 1), conf=float(d.conf), src=src,
                                  fixed=fx is not None)
        self._target = {"id": t.id, "x": t.x_mm, "y": t.y_mm, "conf": round(t.conf, 2), "src": src,
                        "fixed": t.fixed, "t": time.time()}
        return t

    def cmd_target_clear(self, a: dict) -> dict:
        self._target = None
        self.emit("vision", self._vision_json())
        return {}

    def _target_json(self) -> Optional[dict]:
        t = self._target
        if not t or time.time() - t["t"] >= self.TARGET_KEEP_S:
            return None
        return {k: t[k] for k in ("id", "x", "y", "conf", "src", "fixed")}

    # ---------- привязка камер к роботу (у каждой камеры своя: пиксель → мм робота)
    def _maps_changed(self) -> None:
        if not self._demo_on():
            self._save_cams()
        self._apply_maps()
        self.emit("vision", self._vision_json())

    def _stamp(self, role: str) -> None:
        """К привязке — отпечаток кадра и uid камеры: так видно, если камеры переткнут или сдвинут."""
        pm = self._map(role)
        fr = self.latest_raw_frame(role)
        if fr is not None:
            pm.thumb = thumb_encode(make_thumb(fr))
        uid = self.cam_roles.get(role, {}).get("uid", "")
        if uid and not self._demo_on():
            pm.uid = uid
        self._cam_note.pop(role, None)

    def _map_summary(self, role: str) -> str:
        pm = self._map(role)
        d = pm.describe()
        if not pm.ok:
            return f"{role}: {d['n']} т. — {d['note']}"
        acc = (f"автопривязка, ошибка ±{d['loo_rms']} мм" if d.get("auto") else
               f"ошибка ±{d['loo_rms']} мм" if d["loo_rms"] is not None else
               "проверить нечем" if d["kind"] == "homography" else "аффинная, грубо")
        return f"{role}: {d['used']} т., {acc}"

    def _cams_json(self) -> list[dict]:
        out = []
        cfg_cams = list(self.vision_cfg.get("cams") or [])
        for i, role in enumerate(self._roles()):
            e = self.engines.get(role)
            setup = self.cam_roles.get(role, {})
            st = self._cam_stat.get(role, {})
            pm = self._map(role)
            out.append({
                "role": role, "on": e is not None,
                "index": e.cfg.camera_index if e else (cfg_cams[i] if i < len(cfg_cams) else None),
                "name": setup.get("name", ""), "uid": setup.get("uid", ""), "port": port_label(setup.get("uid", "")),
                "fps": round(st.get("fps", 0.0), 1), "infer_ms": round(e.inference_ms, 1) if e else 0.0,
                "frame": st.get("frame") or (list(e.frame_size) if e else None), "preview": st.get("preview"),
                "n": st.get("n", 0), "map": pm.describe(), "handed": handedness(pm),
                "foot": pm.footprint(*(e.frame_size if e else (pm.w, pm.h))) if pm.ok else [],
                "mark": self.cam_marks.get(role), "note": self._cam_note.get(role, ""),
                # подпись «нет привязки» — одна в подписи кадра, а не у каждого печенья на картинке
                "nomap": bool(e is not None and not pm.ok
                              and not (self.cup_guide.get() is not None and role == self.cup_guide.get().role)),
                # присоска: запас кончика над поверхностью (мм) и видна ли мишень — для подписи кадра
                "cup": self._cup_info.get(role) if e is not None else None,
            })
        return out

    def cmd_cam_mark(self, a: dict) -> dict:
        """
        Отметить печенье для привязки:
          {id}          — общее печенье из таблицы: отмечается во всех камерах, которые его видят;
          {cam, fx, fy} — клик по кадру камеры (доли ширины и высоты кадра);
          {cam, px, py} — то же в пикселях кадра камеры. {free: true} — можно и не печенье.
        """
        marks: dict[str, dict] = {}
        by_id = a.get("id") not in (None, "")
        if by_id:
            d = self._det_by_id(a)
            if d.spread > SPREAD_LIMIT_MM:
                raise CommandError(f"ID {d.id}: камеры расходятся на {d.spread:.0f} мм — одно ли это печенье? "
                                   "Отметь его кликом в каждом кадре")
            for cam, m in d.cams.items():
                if not m.get("edge"):
                    marks[cam] = {"px": m["px"], "py": m["py"], "gid": d.id, "fused": m.get("x") is not None}
            if not marks:
                raise CommandError("Печенье упирается в край кадра — его центр неточный, возьми другое")
        else:
            role = self._role_arg(a)
            eng = self.engines.get(role)
            if eng is None:
                raise CommandError(f"Камера {role} не запущена")
            W, H = eng.frame_size
            if a.get("fx") not in (None, ""):
                px, py = self._num(a, "fx") * W, self._num(a, "fy") * H
            else:
                px, py = self._num(a, "px"), self._num(a, "py")
            if not (0 <= px <= W and 0 <= py <= H):
                raise CommandError("Точка вне кадра")
            with self._frame_lock:
                dets = list(self._cam_dets.get(role, []))
            inside = [d for d in dets if d.bbox[0] <= px <= d.bbox[2] and d.bbox[1] <= py <= d.bbox[3]]
            near = inside or [d for d in dets if math.hypot(d.x_px - px, d.y_px - py) < 0.04 * W]
            if near:
                d = min(near, key=lambda d: math.hypot(d.x_px - px, d.y_px - py))
                if d.edge:
                    raise CommandError("Печенье упирается в край кадра — его центр неточный, возьми другое")
                marks[role] = {"px": (d.bbox[0] + d.bbox[2]) / 2, "py": (d.bbox[1] + d.bbox[3]) / 2, "gid": d.gid,
                               "fused": d.x_mm is not None}
            elif a.get("free"):
                marks[role] = {"px": px, "py": py, "gid": None, "fused": False}
            else:
                raise CommandError(f"Под курсором в камере {role} нет печенья — кликни по самому печенью")
        if by_id:
            self.cam_marks = {}                          # «точка» в таблице — выбор одного печенья заново
        warn = ""
        for r, m in marks.items():
            # клик по второй камере дополняет отметку первой; если там отмечено другое
            # привязанное печенье — скажем об этом, «схват над ним» иначе запишет чужую точку
            if not by_id and m.get("fused") and m.get("gid") is not None:
                other = [o for o, om in self.cam_marks.items()
                         if o != r and om.get("fused") and om.get("gid") is not None and om["gid"] != m["gid"]]
                if other:
                    warn = (f" В камере {other[0]} отмечено другое печенье (ID {self.cam_marks[other[0]]['gid']}) — "
                            "«снять отметку», если это ошибка.")
            self.cam_marks[r] = {"px": round(float(m["px"]), 1), "py": round(float(m["py"]), 1),
                                 "gid": m.get("gid"), "fused": bool(m.get("fused"))}
        self.toast(f"Отмечено в {'камерах' if len(self.cam_marks) > 1 else 'камере'} {', '.join(sorted(self.cam_marks))}. "
                   "Подведи схват ровно над этим печеньем и нажми «схват над ним»." + warn, "warn" if warn else "ok")
        self.emit("vision", self._vision_json())
        return {"marks": self.cam_marks}

    def cmd_cam_mark_clear(self, a: dict) -> dict:
        if a.get("cam"):
            self.cam_marks.pop(self._role_arg(a), None)
        else:
            self.cam_marks = {}
        self.emit("vision", self._vision_json())
        return {}

    def cmd_cam_here(self, a: dict) -> dict:
        """Схват стоит над отмеченным печеньем: каждой отметившей камере — точка «пиксель ↔ X/Y робота»."""
        self._require_synced()
        if not self.cam_marks:
            raise CommandError("Сначала отметь печенье: клик по нему в кадре камеры или «точка» в таблице")
        if self.link.state.moving:
            raise CommandError("Робот ещё едет — дождись остановки")
        st = self.link.state
        now = round(time.time(), 1)
        roles = sorted(self.cam_marks)
        for role in roles:
            m = self.cam_marks[role]
            pm = self._map(role)
            e = self.engines.get(role)
            if e is not None:
                pm.set_frame(*e.frame_size)
            pm.add(CamPoint(px=float(m["px"]), py=float(m["py"]), rx=round(st.x, 1), ry=round(st.y, 1),
                            src="touch", t=now))
            self._stamp(role)
            self._log("ap", f"Привязка камеры {role}: точка {len(pm.points)}: пиксель ({m['px']:.0f}, {m['py']:.0f}) "
                            f"→ робот ({st.x:+.1f}, {st.y:+.1f})")
        self.cam_marks = {}
        self._maps_changed()
        self.toast("Точка записана — " + "; ".join(self._map_summary(r) for r in roles), "ok")
        return {"cams": self._cams_json()}

    def cmd_cam_cross(self, a: dict) -> dict:
        """Привязать камеру cam по печеньям уже привязанной камеры ref — робот не нужен."""
        role = self._role_arg(a, "B")
        if role not in self.engines:
            raise CommandError(f"Камера {role} не запущена")
        ref = str(a.get("ref") or next((r for r in self.engines if r != role and self._map(r).ok), "")).upper()
        if not ref or ref == role or ref not in self.engines:
            raise CommandError("Нужна вторая камера, уже привязанная к роботу")
        ref_map = self._map(ref)
        if not ref_map.ok:
            raise CommandError(f"Камера {ref} ещё не привязана — сначала её, касанием схвата")
        floor = max(0.3, float(self.vision_cfg.get("conf") or 0.4))     # тот же порог, что у детекций в пульте
        with self._frame_lock:
            dr = [d for d in self._cam_dets.get(ref, []) if d.x_mm is not None and d.conf >= floor and not d.edge]
            dt = [d for d in self._cam_dets.get(role, []) if d.conf >= floor and not d.edge]
        if any(d.speed > 15.0 for d in dr):
            raise CommandError("Печенья движутся — для привязки по печеньям они должны лежать")
        dr = sorted(dr, key=lambda d: -d.conf)[:10]
        dt = sorted(dt, key=lambda d: -d.conf)[:10]
        tgt = [((d.bbox[0] + d.bbox[2]) / 2, (d.bbox[1] + d.bbox[3]) / 2) for d in dt]
        pm = self._map(role)
        eng = self.engines[role]
        pm.set_frame(*eng.frame_size)
        res = match_layouts([(d.x_mm, d.y_mm) for d in dr], tgt, guess=pm if pm.ok else None,
                            frame_wh=eng.frame_size, handed=handedness(ref_map))
        if not res.get("ok"):
            raise CommandError(f"Камера {role} по {ref}: {res.get('reason')}")
        # пробная привязка только по найденным парам: соответствие должно давать нормальную
        # гомографию с ошибкой «без точки» того же порядка, что у эталонной камеры
        trial = PlaneMap(pm.w, pm.h, [CamPoint(*pm.frame_to_cal(*tgt[j]), float(dr[i].x_mm), float(dr[i].y_mm), "trial")
                                      for i, j in res["pairs"]])
        lim = 2.5 * max(ref_map.sigma(), 3.0)
        if trial.kind != "homography" or trial.excluded or trial.loo_rms is None or trial.loo_rms > lim:
            raise CommandError(f"Камера {role} по {ref}: соответствие не прошло проверку (ошибка без точки "
                               f"{trial.loo_rms} мм при допуске {lim:.0f}) — переложи печенья и повтори")
        now = round(time.time(), 1)
        pm.add_many([CamPoint(px=float(tgt[j][0]), py=float(tgt[j][1]), rx=float(dr[i].x_mm), ry=float(dr[i].y_mm),
                              src=f"cam:{ref}", t=now) for i, j in res["pairs"]], dedup_px=25.0)
        self._stamp(role)
        self._maps_changed()
        msg = (f"Камера {role} привязана по {res['n']} печеньям камеры {ref} (совпадение ±{res['rms']} мм). "
               + self._map_summary(role))
        self._log("ap", msg)
        self.toast(msg, "ok")
        return {"match": res, "cams": self._cams_json()}

    # ---------- автопривязка: печенье-метка на платформе, робот объезжает точки сам
    # (просвет под платформой, мм; кольца: (радиус, точек, сдвиг угла°)). Три высоты нужны,
    # чтобы восстановить проекцию камеры целиком, а не одну плоскость; ниже — меньше радиус,
    # потому что там модель достаёт только ближе к центру.
    AUTOCAL_PLAN = ((230, ((0, 1, 0), (220, 8, 0), (120, 4, 45))),
                    (170, ((0, 1, 0), (180, 6, 30))),
                    (145, ((0, 1, 0), (110, 4, 0), (60, 3, 60))))
    AUTOCAL_FEED = 15.0          # мм/с: метка лежит на платформе свободно — едем плавно
    # кольца по краю зоны (просвет, точек, сдвиг угла°): радиус — докуда пускают плечи ≤ AUTOCAL_EDGE_ARM;
    # без них камеры знают только центр, а дальние печенья достраивают и кладут за край зоны
    AUTOCAL_EDGE = ((230, 8, 0.0), (180, 8, 22.5))
    AUTOCAL_EDGE_ARM = 80.0
    AUTOCAL_MAX_ARM = 72.0       # ° плеча вниз: круче мотору не хватает момента (упор на 76° в точке 18)
    AUTOCAL_RAMP = 1200          # мс разгона и торможения
    AUTOCAL_TOF_HEIGHT = True    # высоты точек — по дальномеру, а не по плану
    AUTOCAL_MAX_MM = 25.0        # допуск ошибки «без точки» в мм команды (больше 6 — привязка грубая)
    AUTOCAL_ARUCO_ID = 0         # главная метка ArUco на платформе (лист markers/aruco_markers_A4.pdf)
    AUTOCAL_PLATFORM_IDS = (0, 5, 6, 7)    # метки по «ушам» платформы (markers/aruco_platform_30mm_A4.pdf)

    def _arm_ok(self, x: float, y: float, z: float, lim: float) -> bool:
        try:
            self._check_point(x, y, z)
        except CommandError:
            return False
        ang = self.auto.kinematics.angles_raw(x, y, z - self.link._sag_at(x, y))   # плата вычитает просадку
        return bool(ang) and max(ang) <= lim

    def _edge_radius(self, ang_deg: float, z: float, lim: float, r_max: float = 450.0) -> float:
        """Докуда по лучу ang_deg робот достаёт на высоте z при плечах ≤ lim (бинарный поиск)."""
        c, s_ = math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))
        lo, hi = 0.0, r_max
        if not self._arm_ok(0.0, 0.0, z, lim):
            return 0.0
        for _ in range(16):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self._arm_ok(mid * c, mid * s_, z, lim) else (lo, mid)
        return lo

    def _autocal_rings(self, rings, lim: float) -> list[tuple[float, float, float]]:
        """Только кольца по краю зоны: [[просвет, точек, сдвиг°], …] — радиус докуда пускают плечи ≤ lim."""
        floor = self.link.state.floor_level
        plan = []
        for ring in rings:
            # [просвет, точек, сдвиг°] — по краю зоны; [просвет, радиус, точек, сдвиг°] — постоянный радиус
            fixed_r = float(ring[1]) if len(ring) >= 4 else None
            if fixed_r is not None:
                clear, n, off = float(ring[0]), int(ring[2]), float(ring[3])
            else:
                clear, n, off = float(ring[0]), int(ring[1]), float(ring[2]) if len(ring) > 2 else 0.0
            if not (100 <= clear <= 400 and 1 <= n <= 36):
                raise CommandError("Кольцо: просвет 100…400 мм, точек 1…36")
            z = round(floor - clear, 1)
            for k in range(n):
                a = off + 360.0 * k / n
                r = fixed_r if fixed_r is not None else 0.96 * self._edge_radius(a, z, lim)
                x, y = round(r * math.cos(math.radians(a)), 1), round(r * math.sin(math.radians(a)), 1)
                if (r >= 60 or fixed_r is not None) and self._arm_ok(x, y, z, lim) and (x, y, z) not in plan:
                    plan.append((x, y, z))
        plan.sort(key=lambda p: p[2])
        return plan

    def _autocal_plan(self, wide: bool = False, edge_arm: Optional[float] = None) -> list[tuple[float, float, float]]:
        floor = self.link.state.floor_level
        plan = []
        for clear, rings in self.AUTOCAL_PLAN:
            z = round(floor - clear, 1)
            for r, n, off in rings:
                for k in range(n):
                    a = math.radians(off + 360.0 * k / n)
                    for f in (1.0, 0.85, 0.7, 0.55):             # недостижимо или круто — ближе к центру
                        x, y = round(r * f * math.cos(a), 1), round(r * f * math.sin(a), 1)
                        try:
                            self._check_point(x, y, z)
                        except CommandError:
                            continue
                        # углы, которые поставит плата: она вычитает из Z карту просадки
                        ang = self.auto.kinematics.angles_raw(x, y, z - self.link._sag_at(x, y))
                        if not ang or max(ang) > self.AUTOCAL_MAX_ARM:
                            continue
                        if (x, y, z) not in plan:
                            plan.append((x, y, z))
                        break
        if wide:
            for clear, n, off in self.AUTOCAL_EDGE:
                z = round(floor - clear, 1)
                for k in range(n):
                    a = off + 360.0 * k / n
                    lim = edge_arm or self.AUTOCAL_EDGE_ARM
                    r = 0.96 * self._edge_radius(a, z, lim)
                    if r < 60:
                        continue
                    x, y = round(r * math.cos(math.radians(a)), 1), round(r * math.sin(math.radians(a)), 1)
                    if self._arm_ok(x, y, z, lim) and (x, y, z) not in plan:
                        plan.append((x, y, z))
            # от высоких к низким: меньше лишних подъёмов между кольцами
            plan.sort(key=lambda p: p[2])
        return plan

    def _autocal_sample(self, trackers: dict, n: int = 3, dt: float = 0.2, save: Optional[str] = None,
                        aruco: Optional[dict] = None) -> dict:
        """
        Метка в каждой камере по n кадрам. trackers[r] — "aruco" или MarkerTracker (шаблон).
        Для шаблона — кандидаты [(px, py, похожесть)]. Для ArUco в aruco[r] складываются все
        метки платформы: {id: [{"c": [px, py], "side", "corners"}]} — одинаковых номеров может
        быть несколько (лист на полу), какая из них на платформе, решает объезд.
        """
        snaps: dict[str, list] = {r: [] for r in trackers}
        last: dict = {}
        for _ in range(n):
            for r, tr in trackers.items():
                fr = self.latest_raw_frame(r)
                if fr is None:
                    continue
                last[r] = fr
                if tr == "aruco":
                    found = find_aruco(fr, every=True)
                    snaps[r].append([(m["cx"], m["cy"], k, m["side"], m["corners"])
                                     for k in self.AUTOCAL_PLATFORM_IDS for m in found.get(k, [])])
                else:
                    snaps[r].append(tr.find(fr))
            time.sleep(dt)
        out: dict = {}
        for r, fr in last.items():                      # кадр точки — разобрать, если привязка не сложится
            if save:
                cv2.imwrite(f"{save}_{r}.jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        for r, ss in snaps.items():
            need = max(1, (len(ss) + 1) // 2)
            clusters: list[list] = []
            for p in (p for fr in ss for p in fr):
                for cl in clusters:
                    if (trackers[r] != "aruco" or cl[0][2] == p[2]) and math.hypot(p[0] - cl[0][0], p[1] - cl[0][1]) < 8:
                        cl.append(p); break
                else:
                    clusters.append([p])
            keep = [cl for cl in clusters if len(cl) >= need]
            med = lambda cl, j: round(float(np.median([p[j] for p in cl])), 2)
            if trackers[r] == "aruco":
                per: dict = {}
                for cl in keep:
                    per.setdefault(str(cl[0][2]), []).append({"c": [med(cl, 0), med(cl, 1)], "side": med(cl, 3),
                                                             "corners": cl[len(cl) // 2][4]})
                if aruco is not None:
                    aruco[r] = per
                out[r] = [tuple(m["c"]) + (1.0,) for m in per.get(str(self.AUTOCAL_ARUCO_ID), [])]
            else:
                out[r] = [(med(cl, 0), med(cl, 1), round(max(p[2] for p in cl), 3)) for cl in keep]
                best = max((p for f in ss for p in f), key=lambda p: p[2], default=None)
                if best is not None and r in last:
                    trackers[r].learn(last[r], best)
        return out

    @staticmethod
    def _marker_cands(row: dict, role: str, mid: int) -> list:
        """Кандидаты метки mid на точке: [{"c", "side", "corners"}] (старый формат — только ID 0)."""
        ar = (row.get("aruco") or {}).get(role)
        if ar is not None:
            return list(ar.get(str(mid), []))
        if mid != 0:
            return []
        dets = (row.get("dets") or {}).get(role) or []
        sd = (row.get("side") or {}).get(role)
        cr = (row.get("corners") or {}).get(role)
        if sd is None or cr is None:
            return [{"c": [d[0], d[1]], "side": None, "corners": None} for d in dets]
        if not isinstance(sd, list):
            sd = [sd]
        if cr and isinstance(cr[0][0], (int, float)):
            cr = [cr]
        return [{"c": [d[0], d[1]], "side": sd[k] if k < len(sd) else None, "corners": cr[k] if k < len(cr) else None}
                for k, d in enumerate(dets)]

    @staticmethod
    def _marker_offset(P, k1, W, H, picks: dict, xyz, off_mm: float, marker_mm: float,
                       side: str = "down") -> Optional[tuple]:
        """
        Одна метка на краю платформы: где она относительно оси присоски, в мм КОМАНДЫ робота.
        side — какая сторона метки смотрит на присоску (по напечатанной: подпись — «down»).
        Сторона метки — известные marker_mm настоящих мм; через проекцию P видно, сколько это
        командных мм и в каком направлении, поэтому ошибка масштаба модели сюда не входит.
        """
        if not off_mm:
            return (0.0, 0.0)
        vs = []
        for i, pk in picks.items():
            if not pk.get("corners"):
                continue
            q = np.array(pk["corners"], float)
            down = (q[3] + q[2]) / 2 - (q[0] + q[1]) / 2
            right = (q[1] + q[2]) / 2 - (q[0] + q[3]) / 2
            vec = {"down": down, "up": -down, "right": right, "left": -right}.get(side, down)
            x, y, h = xyz[i]
            p0, px_, py_ = project(P, k1, np.array([(x, y, h), (x + 1, y, h), (x, y + 1, h)]), W, H)
            J = np.c_[px_ - p0, py_ - p0]                          # пиксели на 1 командный мм по X и Y
            try:
                vs.append(np.linalg.solve(J, vec))                 # сторона метки в командных мм
            except np.linalg.LinAlgError:
                continue
        if len(vs) < 3:
            return None
        v = np.median(np.array(vs), axis=0)
        o = -off_mm / marker_mm * v                                # метка = ось присоски + o
        return (round(float(o[0]), 1), round(float(o[1]), 1))

    @staticmethod
    def _xy_scale(rows: list, picks: dict, marker_mm: float) -> Optional[float]:
        """
        Сколько робот реально проходит по X/Y от команды — по сдвигу метки ArUco в кадре,
        переведённому в мм её же размером. Грубо (±15 %: перспектива), но двукратную ошибку
        модели видно сразу. picks: точка → {"c", "side"}.
        """
        ratios = []
        ks = sorted(i for i in picks if picks[i].get("side"))
        for a_i in range(len(ks)):
            for b_i in range(a_i + 1, len(ks)):
                i, j = ks[a_i], ks[b_i]
                if abs(rows[i]["z"] - rows[j]["z"]) > 0.5:
                    continue
                cmd = math.hypot(rows[i]["x"] - rows[j]["x"], rows[i]["y"] - rows[j]["y"])
                if cmd < 80:
                    continue
                pa, pb = picks[i], picks[j]
                px = math.hypot(pa["c"][0] - pb["c"][0], pa["c"][1] - pb["c"][1])
                ratios.append(px * marker_mm / ((pa["side"] + pb["side"]) / 2) / cmd)
        return round(float(np.median(ratios)), 3) if len(ratios) >= 3 else None

    def _autocal_solve(self, rows: list, roles: list, top: float, cookie: float, off_mm: float = 0.0,
                       marker_mm: float = 40.0, off_side: str = "down", prev_marks: Optional[dict] = None) -> dict:
        """
        По объезду — проекция каждой камеры и привязка на плоскости верха печенья.
          1. в каждой камере для каждой метки платформы — какая детекция на точке и есть метка;
          2. как метки стоят друг относительно друга (по камере, где их видно больше всего);
             три и больше меток по «ушам» платформы — их общий центр и есть ось присоски,
             одна-две — смещение до присоски по рулетке (off_mm, off_side);
          3. проекция каждой камеры по ВСЕМ меткам с их сдвигами → привязка на полотне.
        """
        floor = self.link.state.floor_level
        reach = max(math.hypot(r["x"], r["y"]) for r in rows) + 60.0
        # высота метки над полотном: по дальномеру на этой точке (реальная), иначе — плановая.
        # Без карты просадки края ниже плана на 2–3 см, и плановая высота даёт ошибку параллакса
        xyz = [(r["x"], r["y"], (r["tof"] if (self.AUTOCAL_TOF_HEIGHT and r.get("tof")) else floor - r["z"]) + top)
               for r in rows]
        m = len(rows)
        sizes = {r: self.engines[r].frame_size for r in roles if r in self.engines}
        picks: dict = {}                                    # камера → метка → точка → {"c", "side", "corners"}
        for role, (W, H) in sizes.items():
            picks[role] = {}
            for mid in self.AUTOCAL_PLATFORM_IDS:
                cands = [self._marker_cands(r, role, mid) for r in rows]
                if sum(1 for c in cands if c) < 6:
                    continue
                dets = [[(c["c"][0], c["c"][1], 1.0) for c in cc] for cc in cands]
                fit, idx = track_marker(dets, xyz, W, H)
                if not fit["ok"]:
                    continue
                pr = project(fit["P"], fit["k1"], np.array(xyz, float), W, H)
                got = {}
                for i in idx:
                    if cands[i] and np.all(np.isfinite(pr[i])):
                        got[i] = min(cands[i], key=lambda c: math.hypot(c["c"][0] - pr[i][0], c["c"][1] - pr[i][1]))
                if len(got) >= 6:
                    picks[role][mid] = got
        # 2. сдвиги меток между собой: по каждой камере, где видно две и больше, — затем
        #    сшивка через общие метки (A видит 5 и 6, B — 6 и 7 → известны все три)
        rig, rig_role = None, None
        order = sorted(picks, key=lambda r: (len(picks[r]), sum(len(v) for v in picks[r].values())), reverse=True)
        rigs = []
        for role in order:
            if len(picks[role]) >= 2:
                W, H = sizes[role]
                rg = rig_offsets({mid: {i: tuple(pk["c"]) for i, pk in got.items()} for mid, got in picks[role].items()},
                                 xyz, W, H)
                if rg:
                    rigs.append((role, rg))
        if rigs:
            merged = {k: np.array(v, float) for k, v in rigs[0][1]["d"].items()}
            used_roles = [rigs[0][0]]
            rms = [rigs[0][1]["rms_px"]]
            pending = rigs[1:]
            for _ in range(len(pending)):
                for item in list(pending):
                    role, rg = item
                    common = [k for k in rg["d"] if k in merged]
                    if not common:
                        continue
                    shift = np.mean([merged[k] - np.array(rg["d"][k], float) for k in common], axis=0)
                    for k, v in rg["d"].items():
                        if k not in merged:
                            merged[k] = np.array(v, float) + shift
                    used_roles.append(role)
                    rms.append(rg["rms_px"])
                    pending.remove(item)
            first = rigs[0][1]["primary"]
            rig = {"primary": first, "d": {k: (float(v[0]), float(v[1])) for k, v in merged.items()},
                   "rms_px": round(max(rms), 2)}
            rig_role = "+".join(used_roles)
        e: dict = {}                                        # метка → её сдвиг от оси присоски (мм команды)
        how = ""
        if rig and len(rig["d"]) >= 3:
            c = np.mean(np.array(list(rig["d"].values())), axis=0)
            e = {mid: (d[0] - c[0], d[1] - c[1]) for mid, d in rig["d"].items()}
            how = f"ось — центр {len(e)} меток (по камере {rig_role}, согласие ±{rig['rms_px']} px)"
        else:
            # одна-две метки: главная — по рулетке, остальные — по сдвигу от неё
            main_role = order[0] if order else None
            primary = rig["primary"] if rig else (max(picks[main_role], key=lambda k: len(picks[main_role][k]))
                                                  if main_role and picks[main_role] else None)
            if primary is not None:
                W, H = sizes[main_role]
                got = picks[main_role][primary]
                fit0 = fit_projection([xyz[i] for i in got], [got[i]["c"] for i in got], W, H)
                o = self._marker_offset(fit0["P"], fit0["k1"], W, H, got, xyz, off_mm, marker_mm, off_side) \
                    if fit0["ok"] else None
                if o is not None:
                    e[primary] = o
                    for mid, d in (rig["d"].items() if rig else []):
                        if mid != primary:
                            e[mid] = (o[0] + d[0], o[1] + d[1])
                    how = (f"метка ID {primary}: {off_mm:g} мм до присоски ({off_side})" if off_mm
                           else f"метка ID {primary} считается над присоской — смещение не задано")
                    if not off_mm and rig and len(rig["d"]) == 2:
                        known = {int(k): v for k, v in (prev_marks or {}).items()}
                        if all(k in known for k in rig["d"]):
                            # сдвиги этих меток от оси уже известны из прошлой привязки по трём меткам
                            e = {k: (float(known[k][0]), float(known[k][1])) for k in rig["d"]}
                            how = ("ось — по сдвигам меток " + ", ".join(f"ID {k}" for k in rig["d"]) +
                                   " из прошлой привязки")
                        else:
                            e = {}                  # две метки по «ушам»: ось между ними не определить
                            how = ("найдены только метки " + ", ".join(f"ID {k}" for k in rig["d"]) +
                                   " — ось присоски по двум не определить: нужна третья метка или смещение")
        res: dict[str, dict] = {}
        now = round(time.time(), 1)
        changed = False
        for role, (W, H) in sizes.items():
            got = {mid: v for mid, v in picks.get(role, {}).items() if mid in e}
            X = [(xyz[i][0] + e[mid][0], xyz[i][1] + e[mid][1], xyz[i][2]) for mid, v in got.items() for i in v]
            U = [v[i]["c"] for mid, v in got.items() for i in v]
            fit = fit_projection(X, U, W, H)
            prim = max(got, key=lambda k: len(got[k])) if got else None
            out = {"stations": m, "markers": {str(k): len(v) for k, v in picks.get(role, {}).items()},
                   "n": len(fit["used"]), "dropped": len(fit["dropped"]), "rms_px": fit["rms_px"],
                   "loo_px": fit["loo_px"], "k1": fit["k1"], "ok": False, "reason": fit["reason"] or
                   ("метки платформы не найдены" if not got else ""), "axis": how,
                   "offsets": {str(k): [round(v[0], 1), round(v[1], 1)] for k, v in e.items()},
                   "xy_scale": self._xy_scale(rows, got[prim], marker_mm) if prim is not None else None}
            if fit["ok"]:
                mpp = mm_per_px(fit["P"], fit["k1"], W, H, cookie, 0.0, 0.0) or 1.0
                out["mm_per_px"] = round(mpp, 3)
                out["loo_mm"] = round(fit["loo_px"] * mpp, 1)
                pairs = plane_pairs(fit["P"], fit["k1"], W, H, cookie, reach)
                out["pairs"] = len(pairs)
                if out["n"] < 12:
                    out["reason"] = (f"метки видны только в {out['n']} наблюдениях — мало для точной проекции "
                                     "(закрывают плечи или край кадра)")
                elif out["loo_mm"] > self.AUTOCAL_MAX_MM:
                    out["reason"] = (f"ошибка без точки {out['loo_mm']} мм при допуске {self.AUTOCAL_MAX_MM:.0f} — "
                                     "метки съезжали, или робот едет не туда, куда думает модель")
                elif len(pairs) < 8:
                    out["reason"] = f"в кадр попало только {len(pairs)} точек плоскости печенья"
                else:
                    pm = self._map(role)
                    pm.set_frame(W, H)
                    pm.points = [q for q in pm.points if q.src != "auto"]
                    pm.acc_mm = out["loo_mm"]
                    pm.proj = {"P": np.asarray(fit["P"], float).tolist(), "k1": float(fit["k1"]), "top": float(top),
                               "marks": {str(k): [round(v[0], 2), round(v[1], 2)] for k, v in e.items()}}
                    pm.add_many([CamPoint(px=px, py=py, rx=round(x, 1), ry=round(y, 1), src="auto", t=now)
                                 for px, py, x, y in pairs])
                    if pm.ok:
                        self._stamp(role)
                        changed = True
                        out["ok"] = True
                        out["map"] = self._map_summary(role)
                    else:
                        out["reason"] = pm.describe()["note"] or "привязка по сетке не сложилась"
            res[role] = out
        if changed:
            self._maps_changed()
        return res

    def cmd_cam_autocal(self, a: dict) -> dict:
        """
        Автопривязка камер без наведения руками. На верх платформы кладут печенье (метку),
        робот сам объезжает ~25 точек на трёх высотах, каждая камера находит метку, и по парам
        «мм робота (x, y, высота над полотном) ↔ пиксель» считается полная проекция камеры —
        из неё привязка на плоскости верха печенья, для всех камер за один объезд.
          top    — от окошка дальномера (низ платформы) до верха метки, мм;
          cookie — толщина печенья на полотне, мм (8);
          seed   — где метка в кадре каждой камеры сейчас {A: [px, py], …}; без него —
                   отметки кликом по метке в кадрах (как для касания).
        """
        self._require_synced()
        st = self.link.state
        if st.floor_level <= 0:
            raise CommandError("Уровень пола не задан — нужна «Высота по датчику» с измеренным уровнем пола")
        roles = [r for r in self._roles() if r in self.engines]
        if not roles or not self._cv_alive():
            raise CommandError("Камеры не запущены")
        if a.get("top") in (None, ""):
            raise CommandError("Впиши, сколько мм от низа платформы до верха печенья-метки")
        top = self._num(a, "top")
        cookie = self._num(a, "cookie", 8.0)
        if not 0 <= top <= 250:
            raise CommandError("Метка над дальномером: 0 … 250 мм")
        if not 0 <= cookie <= 40:
            raise CommandError("Толщина печенья: 0 … 40 мм")
        seeds = dict(a.get("seed") or {})
        for r, mk in self.cam_marks.items():
            seeds.setdefault(r, [mk["px"], mk["py"]])
        trackers: dict = {}
        seen0 = []
        for r in roles:
            fr = self.latest_raw_frame(r)
            if fr is None:
                continue
            if any(k in find_aruco(fr) for k in self.AUTOCAL_PLATFORM_IDS):
                trackers[r] = "aruco"
                seen0.append(r)
            elif seeds.get(r) is not None:
                sd = seeds[r]
                trackers[r] = MarkerTracker(fr, (float(sd[0]), float(sd[1])))
        if seen0:                   # метка ArUco есть — её ищут все камеры: закрытая сейчас откроется на других точках
            for r in roles:
                trackers.setdefault(r, "aruco")
        if not trackers:
            raise CommandError("Ни одна камера не видит метки ArUco на платформе (ID 0, 5, 6, 7) — "
                               "наклей её плашмя (лист markers/aruco_markers_A4.pdf) или кликни по метке-печенью")
        marker_mm = self._num(a, "marker_mm", 40.0)
        off_mm = self._num(a, "off_mm", 0.0)
        off_side = str(a.get("off_side") or "down")
        if not 5 <= marker_mm <= 200 or not 0 <= off_mm <= 200:
            raise CommandError("Сторона метки 5…200 мм, смещение от присоски 0…200 мм")
        edge_arm = self._num(a, "edge_arm") if a.get("edge_arm") not in (None, "") else None
        rings = a.get("rings") if isinstance(a.get("rings"), list) else []
        plan = [] if rings and not a.get("wide") else self._autocal_plan(wide=bool(a.get("wide")), edge_arm=edge_arm)
        if rings:                                           # кольца по краю — к плану или вместо него
            plan = sorted(plan + [p for p in self._autocal_rings(rings, edge_arm or self.AUTOCAL_EDGE_ARM)
                                  if p not in plan], key=lambda p: p[2])
        feed_ac = self._num(a, "feed", self.AUTOCAL_FEED)
        self.AUTOCAL_TOF_HEIGHT = bool(a.get("tof_height", True))
        if not 5 <= feed_ac <= 60:
            raise CommandError("Скорость объезда: 5 … 60 мм/с")
        # дописать к прошлому объезду (та же модель робота: уровень пола и редуктор) — не переснимать всё
        prev_rows: list = []
        if a.get("append"):
            try:
                with open(self.cams_path.parent / "autocal_last.json", encoding="utf-8") as f:
                    last = json.load(f)
            except (OSError, ValueError):
                raise CommandError("Дописывать не к чему — прошлого объезда нет")
            geo_last = last.get("geo") or list(GEOMETRY_DEFAULTS.values())   # до 3.7 геометрия была заводской
            if abs(float(last.get("floor", 0)) - st.floor_level) > 0.5 or abs(float(last.get("gear", st.gear)) - st.gear) > 1e-3 \
                    or any(abs(float(u) - v) > 0.05 for u, v in zip(geo_last, self._geo_now())):
                raise CommandError("Прошлый объезд снят при другой модели робота (уровень пола, редуктор или геометрия) — дописывать нельзя")
            prev_rows = list(last.get("rows") or [])
        if len(plan) < (4 if prev_rows else 12):
            raise CommandError(f"Достижимо только {len(plan)} точек объезда — проверь уровень пола и пределы")
        self._begin_op("автопривязка камер")
        self.autocal = {"state": "run", "i": 0, "n": len(plan), "note": "еду по точкам"}
        link = self.link
        feed0, ramp0 = float(st.feed or 0), int(st.ramp or 0)

        def note(txt, state="run"):
            self.autocal.update(state=state, note=txt)
            self.emit("vision", self._vision_json())

        shots = self.cams_path.parent / "autocal_frames"
        try:
            shots.mkdir(exist_ok=True)
            for old in ([] if prev_rows else shots.glob("*.jpg")):     # дописываем — старые кадры нужны
                old.unlink()
        except OSError:
            pass

        def worker():
            rows = list(prev_rows)
            try:
                link.speed(None, feed_ac, ramp=self.AUTOCAL_RAMP)
                for i, (x, y, z) in enumerate(plan):
                    if self._cancelled() or not link.connected:
                        raise CommandError("прервано")
                    if not link.state.synced:
                        raise CommandError("робот потерял синхронизацию — нужна «Высота по датчику»")
                    self.autocal["i"] = i + 1
                    note(f"точка {i + 1}/{len(plan)}: ({x:+.0f}, {y:+.0f}), просвет {link.state.floor_level - z:.0f}")
                    # одним ходом, без нарезки: у каждого отрезка свой разгон и торможение — рывки,
                    # а форма пути между точками калибровке не важна (провис на ходу ≤ 12 мм)
                    cid = link.move(x, y, z)
                    if not link.wait_done(cid, timeout=60.0):
                        raise CommandError(f"точка {i + 1}: робот не доехал ({link.last_error or 'нет ответа'})")
                    time.sleep(1.0)                                   # тряска после остановки
                    t_calm = time.time()
                    while link.state.imu_ok and link.state.imu_vib > 0.02 and time.time() - t_calm < 3.0:
                        time.sleep(0.1)
                    aruco: dict = {}
                    dets = self._autocal_sample(trackers, save=str(shots / f"{len(prev_rows) + i + 1:02d}"), aruco=aruco)
                    tof = self._tof_clearance(4, 0.08, 2)
                    rows.append({"x": x, "y": y, "z": z, "tof": tof, "dets": dets, "aruco": aruco})
                z0 = plan[0][2]
                cid = link.move(0.0, 0.0, z0)                           # к центру на верхней высоте
                link.wait_done(cid, timeout=60.0)
                note("считаю проекцию камер")
                res = self._autocal_solve(rows, list(trackers), top, cookie, off_mm, marker_mm, off_side)
                scale = {r: o["xy_scale"] for r, o in res.items() if o.get("xy_scale")}
                tofd = [r["tof"] - (link.state.floor_level - r["z"]) for r in rows if r["tof"]]
                tof_bias = round(float(np.median(tofd)), 1) if tofd else None
                try:
                    with open(self.cams_path.parent / "autocal_last.json", "w", encoding="utf-8") as f:
                        json.dump({"t": time.time(), "top": top, "cookie": cookie, "floor": link.state.floor_level,
                               "gear": link.state.gear, "geo": self._geo_now(),
                               "roles": list(trackers), "rows": rows, "result": res, "tof_bias": tof_bias,
                               "marker_mm": marker_mm, "off_mm": off_mm, "off_side": off_side, "xy_scale": scale,
                               "mode": {r: ("aruco" if t == "aruco" else "template") for r, t in trackers.items()}},
                              f, ensure_ascii=False, indent=1)
                except OSError:
                    pass
                good = [r for r, o in res.items() if o["ok"]]
                parts = [f"{r}: " + (o.get("map") or "") + f" ({o['n']} наблюдений меток, ±{o.get('loo_mm')} мм"
                         + (", грубо" if (o.get("loo_mm") or 0) > 6 else "") + ")"
                         if o["ok"] else f"{r}: не привязана — {o['reason']}" for r, o in res.items()]
                axis = next((o["axis"] for o in res.values() if o.get("axis")), "")
                if axis:
                    parts.append(axis)
                if scale:
                    parts.append("по размеру метки робот проходит по X/Y " + ", ".join(
                        f"{r} {v:.0%}" for r, v in scale.items()) + " от команды")
                if tof_bias is not None and abs(tof_bias) > 15:
                    parts.append(f"дальномер расходится с моделью на {tof_bias:+.0f} мм — проверь уровень пола")
                msg = "Автопривязка: " + "; ".join(parts)
                self._log("ap", msg)
                self.toast(msg + (" Сними метку с платформы." if good else ""), "ok" if len(good) == len(res) else "warn")
                note("; ".join(parts), "done" if good else "fail")
            except Exception as exc:
                self._log("er", f"Автопривязка: {exc}")
                self.toast(f"Автопривязка: {exc}", "crit")
                note(str(exc), "fail")
                if rows:                        # снятые точки не теряем: пересчёт — «autocal_solve»
                    try:
                        with open(self.cams_path.parent / "autocal_last.json", "w", encoding="utf-8") as f:
                            json.dump({"t": time.time(), "top": top, "cookie": cookie, "floor": link.state.floor_level,
                                       "gear": link.state.gear, "geo": self._geo_now(),
                                       "roles": list(trackers), "rows": rows, "result": {}, "marker_mm": marker_mm,
                                       "off_mm": off_mm, "off_side": off_side, "partial": True,
                                       "why": str(exc)}, f, ensure_ascii=False, indent=1)
                    except OSError:
                        pass
            finally:
                try:
                    link.speed(None, feed0 or None, ramp=ramp0 or None)
                except Exception:
                    pass
                self._end_op()
                self._emit_state()
        try:
            threading.Thread(target=worker, daemon=True, name="autocal").start()
        except BaseException:
            self._end_op(); raise
        return {"started": True, "stations": len(plan)}

    def cmd_cam_autocal_solve(self, a: dict) -> dict:
        """Пересчитать автопривязку по последнему объезду с другой высотой метки — робот не едет."""
        try:
            with open(self.cams_path.parent / "autocal_last.json", encoding="utf-8") as f:
                last = json.load(f)
        except (OSError, ValueError):
            raise CommandError("Сохранённого объезда нет — сначала автопривязка")
        if abs(float(last.get("floor", 0)) - self.link.state.floor_level) > 0.5:
            raise CommandError("Уровень пола изменился после объезда — пересчёт был бы неверным, нужен новый объезд")
        if any(abs(float(u) - v) > 0.05 for u, v in zip(last.get("geo") or list(GEOMETRY_DEFAULTS.values()), self._geo_now())):
            raise CommandError("Геометрия плеч изменилась после объезда — координаты точек уже другие, нужен новый объезд")
        top = self._num(a, "top", float(last.get("top", 0)))
        cookie = self._num(a, "cookie", float(last.get("cookie", 8.0)))
        if "tof_height" in a:
            self.AUTOCAL_TOF_HEIGHT = bool(a["tof_height"])
        off_mm = self._num(a, "off_mm", float(last.get("off_mm", 0.0)))
        marker_mm = self._num(a, "marker_mm", float(last.get("marker_mm", 40.0)))
        off_side = str(a.get("off_side") or last.get("off_side") or "down")
        roles = [r for r in last.get("roles", []) if r in self.engines]
        if not roles:
            raise CommandError("Камеры объезда не запущены")
        prev = None
        if a.get("prev_marks"):
            for r in self._roles():
                pj = self._map(r).proj
                if pj and pj.get("marks"):
                    prev = pj["marks"]
                    break
        res = self._autocal_solve(last["rows"], roles, top, cookie, off_mm, marker_mm, off_side, prev)
        try:
            last.update(top=top, cookie=cookie, off_mm=off_mm, marker_mm=marker_mm, off_side=off_side, result=res)
            with open(self.cams_path.parent / "autocal_last.json", "w", encoding="utf-8") as f:
                json.dump(last, f, ensure_ascii=False, indent=1)
        except OSError:
            pass
        msg = f"Пересчёт автопривязки (метка {top:g} мм над дальномером, {off_mm:g} мм от присоски): " + "; ".join(
            f"{r}: ±{o.get('loo_mm')} мм, наблюдений {o['n']}" if o["ok"] else f"{r}: {o['reason']}" for r, o in res.items())
        self._log("ap", msg)
        self.toast(msg, "ok" if all(o["ok"] for o in res.values()) else "warn")
        return {"result": res}

    # ---------- облёт печений: зависнуть над каждым, медленно и одним ходом между ними
    HOVER_TRAVEL = 180.0          # мм просвета: между печеньями — на этой высоте, над целью — вниз
    HOVER_MAX_ARM = 78.0          # ° плеча над целью (при 76° мотор 3 однажды упёрся, 79–81° проходили)

    def cmd_hover_tour(self, a: dict) -> dict:
        """
        Облёт печений: к каждому — на высоте переезда, над ним — вниз до clear мм просвета
        (или так низко, как позволяют плечи: не круче max_arm°), пауза dwell с, вверх.
        ids — какие (по умолчанию все привязанные в объезженном круге max_r). Каждый ход —
        одной командой с плавным разгоном (без нарезки на отрезки: у каждого свой разгон).
        """
        self._require_synced()
        st = self.link.state
        clear = self._num(a, "clear", 130.0)
        dwell = self._num(a, "dwell", 3.0)
        feed = self._num(a, "feed", 15.0)
        max_r = self._num(a, "max_r", 230.0)                # за объезженным кругом привязка — экстраполяция
        max_arm = self._num(a, "max_arm", self.HOVER_MAX_ARM)
        travel = max(self._num(a, "travel", self.HOVER_TRAVEL), clear)
        max_clear = self._num(a, "max_clear", 400.0)        # выше не зависать: «на этой высоте или ниже»
        # approach: недостижимое печенье — ехать к нему по прямой до края того, что пускает модель
        approach = bool(a.get("approach"))
        spread_lim = self._num(a, "spread", SPREAD_LIMIT_MM)
        if not 100 <= clear <= 400:
            raise CommandError("Высота зависания: 100 … 400 мм просвета")
        if not 1 <= feed <= 60:
            raise CommandError("Скорость облёта: 1 … 60 мм/с")
        if not 45 <= max_arm <= 85:
            raise CommandError("Предел плеча: 45 … 85°")
        if st.floor_level <= 0:
            raise CommandError("Уровень пола не задан")
        with self._frame_lock:
            dets = list(self._dets)
        want = {int(i) for i in (a.get("ids") or [])}
        fl = st.floor_level

        def ok_at(x, y, c, lim):
            z = round(fl - c, 1)
            try:
                self._check_point(x, y, z)
            except CommandError:
                return False
            ang = self.auto.kinematics.angles_raw(x, y, z - self.link._sag_at(x, y))
            return bool(ang) and max(ang) <= lim

        targets, skipped = [], []
        for d in dets:
            if want and d.id not in want:
                continue
            if d.x_mm is None or d.y_mm is None:
                skipped.append(f"ID {d.id}: камера не привязана"); continue
            if d.spread > spread_lim:
                skipped.append(f"ID {d.id}: камеры расходятся на {d.spread:.0f} мм"); continue
            x, y = round(float(d.x_mm), 1), round(float(d.y_mm), 1)
            if approach:                                     # к краю досягаемого по прямой на печенье
                def reach(f):
                    return next((c for c in range(int(math.ceil(clear)), int(max_clear) + 1, 5)
                                 if ok_at(f * x, f * y, c, max_arm)), None)
                if reach(1.0) is None:
                    lo_f, hi_f = 0.0, 1.0
                    if reach(0.0) is None:
                        skipped.append(f"ID {d.id}: даже центр недостижим"); continue
                    for _ in range(14):
                        mid = (lo_f + hi_f) / 2
                        lo_f, hi_f = (mid, hi_f) if reach(mid) is not None else (lo_f, mid)
                    short = math.hypot(x, y) * (1 - lo_f)
                    x, y = round(lo_f * x, 1), round(lo_f * y, 1)
                    skipped.append(f"ID {d.id}: до края зоны, не хватило {short:.0f} мм по модели")
            elif math.hypot(x, y) > max_r:
                skipped.append(f"ID {d.id}: дальше {max_r:.0f} мм — там привязка не проверена"); continue
            low = next((c for c in range(int(math.ceil(clear)), int(max_clear) + 1, 5) if ok_at(x, y, c, max_arm)), None)
            if low is None:
                skipped.append(f"ID {d.id} ({x:+.0f}, {y:+.0f}): модель не достаёт на {clear:.0f}…{max_clear:.0f} мм"); continue
            # переезд — на высоте travel, а если там плечам круто — на самой высокой допустимой
            hi = max(travel, low)
            if not ok_at(x, y, hi, max_arm):
                hi = next((c for c in range(int(hi), int(low) - 1, -5) if ok_at(x, y, c, max_arm)), low)
            targets.append((d.id, x, y, float(low), float(hi)))
        if not targets:
            raise CommandError("Облетать нечего: " + ("; ".join(skipped) if skipped else "печений не видно"))
        order, cur = [], (st.x, st.y)                       # ближайший следующий — короче путь
        rest = list(targets)
        while rest:
            nxt = min(rest, key=lambda t: math.hypot(t[1] - cur[0], t[2] - cur[1]))  # (id, x, y, низ, переезд)
            order.append(nxt); rest.remove(nxt); cur = (nxt[1], nxt[2])
        self._begin_op("облёт печений")
        link = self.link
        feed0, ramp0 = float(st.feed or 0), int(st.ramp or 0)

        def go(x, y, c, what):
            if self._cancelled() or not link.connected or not link.state.synced:
                raise CommandError("прервано")
            if not link.wait_done(link.move(x, y, round(fl - c, 1)), timeout=90.0):
                raise CommandError(f"{what}: не доехал ({link.last_error or 'нет ответа'})")

        def worker():
            done, report = 0, []
            try:
                link.speed(None, feed, ramp=self.AUTOCAL_RAMP)
                for cid, x, y, low, hi in order:
                    self.toast(f"Облёт: к ID {cid} ({x:+.0f}, {y:+.0f})", "")
                    go(x, y, hi, f"к ID {cid}")
                    go(x, y, low, f"вниз над ID {cid}")
                    got = link.state.tof_mm
                    self._log("ap", f"Облёт: над ID {cid} ({x:+.1f}, {y:+.1f}) на {low:.0f} мм, дальномер {got} мм")
                    report.append(f"ID {cid} — {low:.0f}")
                    done += 1
                    t0 = time.time()
                    while time.time() - t0 < dwell and not self._cancelled():
                        time.sleep(0.1)
                    go(x, y, hi, f"вверх над ID {cid}")
                go(0.0, 0.0, travel, "в центр")
                msg = (f"Облёт закончен: {done} из {len(order)} (просвет над печеньем, мм: " + ", ".join(report) + ")"
                       + (f" · ниже {clear:.0f} не пустили плечи" if any(t[3] > clear for t in order) else ""))
                if skipped:
                    msg += " · пропущены: " + "; ".join(skipped[:3])
                self._log("ap", msg)
                self.toast(msg, "ok")
            except Exception as exc:
                self._log("er", f"Облёт: {exc}")
                self.toast(f"Облёт: {exc}", "crit")
            finally:
                try:
                    link.speed(None, feed0 or None, ramp=ramp0 or None)
                except Exception:
                    pass
                self._end_op()
                self._emit_state()
        try:
            threading.Thread(target=worker, daemon=True, name="hover").start()
        except BaseException:
            self._end_op(); raise
        return {"started": True, "targets": [{"id": i, "x": x, "y": y, "clear": c} for i, x, y, c, _ in order],
                "skipped": skipped}

    def cmd_cam_sync(self, a: dict) -> dict:
        """
        Поза робота по камерам: метки платформы в кадре + проекции из автопривязки дают X/Y,
        высота — по дальномеру. Нужна после перезагрузки платы, когда поза потеряна, а платформа
        не в центре (привязка по дальномеру приняла бы X = Y = 0).
        """
        self._require_connected()
        st = self.link.state
        if st.moving or st.queue:
            raise CommandError("Робот едет — дождись остановки")
        if st.floor_level <= 0:
            raise CommandError("Уровень пола не задан")
        if not self._cv_alive():
            raise CommandError("Зрение не запущено — камере не по чему искать метки")
        clearance = self._tof_clearance()
        if clearance is None:
            raise CommandError("Дальномер не видит полотно — высоту не взять")
        # что под дальномером: пол или крышка коробки. Не сказали — пробуем оба, метки выберут
        # (высота меток меняет их расстановку в кадре); кнопка в пульте не знает, где платформа
        box = getattr(self, "box", None)
        unders = ([self._num(a, "under")] if a.get("under") not in (None, "")
                  else [0.0, float(box["height"]) if box else 110.0])
        c = self._cam_platform_solve([clearance + u for u in unders])
        if c is None:
            raise CommandError("Камеры не видят метки платформы (нужна автопривязка и хотя бы две метки в кадрах)")
        h, rms, x, y = c.best
        n = c.n
        if len(unders) > 1 and c.height_says(h) is not True:
            raise CommandError("По меткам не понять, пол или крышка коробки под дальномером — "
                               "сдвинь платформу так, чтобы датчик был явно над коробкой или над полом")
        if not math.isfinite(rms) or rms > 12.0:
            raise CommandError(f"Метки не сошлись (невязка {rms:.0f} px) — поза по камерам ненадёжна")
        under = h - clearance
        z = round(st.floor_level - h, 1)
        self._check_point(x, y, z)
        self._idle_refuse()
        self.link.setpos(x, y, z, wait=0)
        self._motion_cancel.clear()
        self._log("ap", f"Поза по камерам: ({x:+.1f}, {y:+.1f}), Z={z} по дальномеру {clearance:.0f} мм"
                        f"{f' + коробка {under:.0f}' if under else ' (под ним пол)'}, меток {n}, невязка {rms:.1f} px")
        self.toast(f"Поза по камерам: X {x:+.0f}, Y {y:+.0f}, Z {z:.0f}", "ok")
        self._emit_state()
        return {"x": x, "y": y, "z": z, "marks": n, "rms_px": round(rms, 1)}

    # ---------- карта просадки заново: объезд сеткой, только дальномер
    @staticmethod
    def _sag_basis(x: float, y: float, span: float, n: int = 7) -> np.ndarray:
        """Вес каждого узла сетки в поправке точки (x, y) — та же билинейная схема, что в прошивке."""
        step = 2.0 * span / (n - 1)
        fx, fy = (x + span) / step, (y + span) / step
        i0 = min(max(int(math.floor(fx)), 0), n - 2)
        j0 = min(max(int(math.floor(fy)), 0), n - 2)
        tx, ty = min(max(fx - i0, -2.0), 3.0), min(max(fy - j0, -2.0), 3.0)
        b = np.zeros(n * n)
        b[j0 * n + i0] += (1 - tx) * (1 - ty); b[j0 * n + i0 + 1] += tx * (1 - ty)
        b[(j0 + 1) * n + i0] += (1 - tx) * ty; b[(j0 + 1) * n + i0 + 1] += tx * ty
        return b

    @classmethod
    def _sag_fit(cls, pts: list, span: float, lam: float = 1.5, n: int = 7) -> np.ndarray:
        """Сетка поправок по замерам [(x, y, ошибка мм)]: МНК + гладкость там, где замеров нет."""
        A = np.array([cls._sag_basis(x, y, span, n) for x, y, _ in pts])
        E = np.array([e for _, _, e in pts], float)
        L = []
        for j in range(n):
            for i in range(n):
                for di, dj in ((1, 0), (0, 1)):
                    if i + 2 * di < n and j + 2 * dj < n:
                        r = np.zeros(n * n)
                        r[j * n + i], r[(j + dj) * n + i + di], r[(j + 2 * dj) * n + i + 2 * di] = 1, -2, 1
                        L.append(r)
        g, *_ = np.linalg.lstsq(np.vstack([A, lam * np.array(L)]), np.concatenate([E, np.zeros(len(L))]), rcond=None)
        return np.clip(g, -200.0, 200.0)

    def cmd_sag_survey(self, a: dict) -> dict:
        """
        Карта просадки заново: робот обходит сетку на высоте clear (мм просвета) с выключенной
        картой, в каждой точке меряет просвет; разница с планом → сетка 7×7 (как в прошивке),
        загружается в плату БЕЗ записи в память и проверяется повторным замером на части точек.
        Печенья с полотна убрать: дальномер меряет до того, что под ним.
        """
        self._require_synced()
        st = self.link.state
        if not st.tof_ok:
            raise CommandError("Дальномер не отвечает")
        if st.floor_level <= 0:
            raise CommandError("Уровень пола не задан")
        clear = self._num(a, "clear", 170.0)
        stepmm = self._num(a, "step", 75.0)
        max_arm = self._num(a, "max_arm", 70.0)
        feed = self._num(a, "feed", 30.0)
        lam = self._num(a, "lam", 1.5)
        check_back = self._num(a, "tof_check", 45.0)
        span = float(st.sag_span or 300.0)
        if not 100 <= clear <= 400 or not 30 <= stepmm <= 200:
            raise CommandError("Высота 100…400 мм, шаг сетки 30…200 мм")
        # второй уровень: выше, где радиус больше, — только точки, недостижимые на основном
        outer = a.get("outer")
        levels = [(clear, 0.0)]
        if isinstance(outer, (list, tuple)) and len(outer) >= 1:
            levels.append((float(outer[0]), -1.0))
        ext = max(span, 400.0)
        ks = np.arange(-math.floor(ext / stepmm) * stepmm, ext + 0.1, stepmm)
        plan = []                                           # (x, y, просвет)
        for clear_l, _ in levels:
            z_l = round(st.floor_level - clear_l, 1)
            for row, y in enumerate(ks):                    # змейкой — короче путь
                xs = ks if row % 2 == 0 else ks[::-1]
                for x in xs:
                    x, y_ = round(float(x), 1), round(float(y), 1)
                    if any(p[0] == x and p[1] == y_ for p in plan):
                        continue                            # уже есть на основном уровне
                    try:
                        self._check_point(x, y_, z_l)
                    except CommandError:
                        continue
                    ang = self.auto.kinematics.angles_raw(x, y_, z_l)
                    if ang and max(ang) <= max_arm:
                        plan.append((x, y_, clear_l))
        if len(plan) < 9:
            raise CommandError(f"Достижимо только {len(plan)} точек сетки")
        self._begin_op("карта просадки")
        link = self.link
        feed0, ramp0 = float(st.feed or 0), int(st.ramp or 0)
        old_grid, old_on = list(st.sag_grid or []), bool(st.sag_on)

        def measure():
            time.sleep(0.8)
            t0 = time.time()
            while link.state.imu_ok and link.state.imu_vib > 0.02 and time.time() - t0 < 3.0:
                time.sleep(0.1)
            return self._tof_clearance(12, 0.15, 6)

        def go(x, y, c):
            if self._cancelled() or not link.connected or not link.state.synced:
                raise CommandError("прервано")
            if not link.wait_done(link.move(x, y, round(link.state.floor_level - c, 1)), timeout=90.0):
                raise CommandError(f"не доехал до ({x:+.0f}, {y:+.0f}) ({link.last_error or 'нет ответа'})")

        def worker():
            pts, verify = [], []
            try:
                link.set_tof_check(0.0)                    # без карты края ниже плана — сверка бы сбрасывала позу
                link.set_sag(None, None, False)
                link.speed(None, feed, ramp=self.AUTOCAL_RAMP)
                time.sleep(0.5)
                for k, (x, y, cl) in enumerate(plan):
                    self.toast(f"Карта просадки: точка {k + 1}/{len(plan)} на {cl:.0f} мм", "")
                    go(x, y, cl)
                    c = measure()
                    if c is not None:
                        pts.append((x, y, cl - c))              # плюс — платформа ниже плана
                if len(pts) < 9:
                    raise CommandError("дальномер ответил меньше чем в 9 точках")
                grid = self._sag_fit(pts, span, lam)
                link.set_sag(list(grid), span, True)            # в плату, без записи в память
                time.sleep(0.6)
                for x, y, cl in plan[::max(1, len(plan) // 8)][:8]:  # проверка с новой картой
                    go(x, y, cl)
                    c = measure()
                    if c is not None:
                        verify.append(round(cl - c, 1))
                go(0.0, 0.0, clear)
                before = float(np.sqrt(np.mean([e * e for _, _, e in pts])))
                after = float(np.sqrt(np.mean(np.square(verify)))) if verify else None
                try:
                    with open(self.cams_path.parent / "sag_survey_last.json", "w", encoding="utf-8") as f:
                        json.dump({"t": time.time(), "clear": clear, "span": span, "gear": link.state.gear,
                                   "geo": self._geo_now(), "floor": link.state.floor_level, "points": pts, "grid": [round(float(v), 1) for v in grid],
                                   "verify": verify, "old_grid": old_grid, "old_on": old_on}, f, ensure_ascii=False, indent=1)
                except OSError:
                    pass
                msg = (f"Карта просадки по {len(pts)} точкам на {clear:.0f} мм: без карты ошибка ±{before:.0f} мм, "
                       f"с новой картой ±{after:.0f} мм" if after is not None else "") + \
                      f" · поправки {float(np.min(grid)):+.0f}…{float(np.max(grid)):+.0f} мм · в память НЕ записано"
                self._log("ap", msg)
                self.toast(msg, "ok")
            except Exception as exc:
                self._log("er", f"Карта просадки: {exc}")
                self.toast(f"Карта просадки: {exc} — возвращаю прежнюю карту", "crit")
                try:
                    link.set_sag(old_grid or None, span, old_on)
                except Exception:
                    pass
            finally:
                try:
                    link.set_tof_check(check_back)
                    link.speed(None, feed0 or None, ramp=ramp0 or None)
                except Exception:
                    pass
                self._end_op()
                self._emit_state()
        try:
            threading.Thread(target=worker, daemon=True, name="sag-survey").start()
        except BaseException:
            self._end_op(); raise
        return {"started": True, "points": len(plan), "clear": clear,
                "levels": {f"{c:.0f}": sum(1 for p in plan if p[2] == c) for c, _ in levels},
                "max_r": round(max(math.hypot(p[0], p[1]) for p in plan))}

    # ---------- рабочая поверхность выше полотна (коробка): привязка камер и её края
    def cmd_cam_plane(self, a: dict) -> dict:
        """
        Пересчитать привязку камер на плоскость «height мм над полотном» по проекциям
        автопривязки — без объезда. Нужна, когда печенья лежат не на полотне, а на коробке:
        height = высота коробки + толщина печенья.
        """
        h = self._num(a, "height", 8.0)
        if not 0 <= h <= 400:
            raise CommandError("Высота плоскости: 0 … 400 мм")
        out, now = {}, round(time.time(), 1)
        for role, eng in self.engines.items():
            pm = self._map(role)
            if not pm.proj:
                out[role] = "нет проекции — нужна автопривязка"
                continue
            P, k1 = np.array(pm.proj["P"], float), float(pm.proj["k1"])
            W, H = eng.frame_size
            reach = 450.0
            pairs = plane_pairs(P, k1, W, H, h, reach)
            if len(pairs) < 8:
                out[role] = f"в кадр попало только {len(pairs)} точек"
                continue
            pm.points = [q for q in pm.points if q.src != "auto"]
            pm.add_many([CamPoint(px=px, py=py, rx=round(x, 1), ry=round(y, 1), src="auto", t=now) for px, py, x, y in pairs])
            pm.plane_h = h
            out[role] = self._map_summary(role)
        self._maps_changed()
        self._log("ap", f"Привязка камер пересчитана на высоту {h:.0f} мм над полотном: {out}")
        self.toast(f"Камеры смотрят на плоскость {h:.0f} мм над полотном", "ok")
        return {"height": h, "cams": out}

    def cmd_box_find(self, a: dict) -> dict:
        """Углы коробки по меткам ArUco (ids) на её верхней грани высотой height мм — в мм робота."""
        h = self._num(a, "height", 110.0)
        ids = [int(i) for i in (a.get("ids") or [1, 2, 3, 4])]
        from scipy.optimize import least_squares
        found: dict = {}
        for role, eng in self.engines.items():
            pm = self._map(role)
            fr = self.latest_raw_frame(role)
            if not pm.proj or fr is None:
                continue
            P, k1 = np.array(pm.proj["P"], float), float(pm.proj["k1"])
            W, H = eng.frame_size
            for mid, ms in find_aruco(fr, every=True).items():
                if mid not in ids or not ms:
                    continue
                c0 = np.array([ms[0]["cx"], ms[0]["cy"]])
                if any(np.hypot(m["cx"] - c0[0], m["cy"] - c0[1]) > 10 for m in ms):
                    continue                                # одинаковые номера в разных местах — неоднозначно
                u = np.mean([[m["cx"], m["cy"]] for m in ms], axis=0)   # двойное срабатывание на одной метке
                sol = least_squares(lambda p: project(P, k1, np.array([(p[0], p[1], h)]), W, H)[0] - u, [0.0, 0.0])
                if float(np.hypot(*sol.fun)) < 2.0:
                    found.setdefault(mid, []).append((role, float(sol.x[0]), float(sol.x[1])))
        corners = {str(m): [round(float(np.mean([v[1] for v in vs])), 1), round(float(np.mean([v[2] for v in vs])), 1),
                            "+".join(v[0] for v in vs)] for m, vs in found.items()}
        if len(corners) >= 2:
            xs = [c[0] for c in corners.values()]; ys = [c[1] for c in corners.values()]
            self.box = {"height": h, "corners": corners, "x": [min(xs), max(xs)], "y": [min(ys), max(ys)]}
        return {"height": h, "corners": corners, "box": getattr(self, "box", None)}

    # ---------- наведение кликом по кадру: присоску — над точкой, на которую показали
    AIM_TRAVEL_MM = 320.0        # высота переезда над полом — как у демо с коробки
    AIM_NEAR_MM = 40.0           # ход не дальше этого — на той же высоте, если ещё и …
    AIM_CLEAR_MM = 40.0          # … кончику присоски до поверхности и до верха коробки не меньше этого
    AIM_MAX_ARM = 75.0           # плечи не круче, как в демо с коробки
    AIM_MARK_S = 3.0             # мишень на кадре — столько секунд после хода
    AIM_COOKIE_MM = 8.0          # верх печенья над крышкой — как в _aim_plane_h

    @staticmethod
    def _plane_xy(P: np.ndarray, k1: float, W: int, H: int, px: float, py: float,
                  h: float) -> Optional[tuple[float, float]]:
        """
        Пиксель камеры с проекцией P (автопривязка) → (x, y) мм робота на высоте h над полотном.
        То же, что least_squares по project() в cmd_box_find, но в замкнутом виде: снять дисторсию
        и обратить гомографию плоскости z = h. None — точка по другую сторону камеры, чем середина
        рабочей зоны, или обратная проекция не сошлась.
        """
        u = _undistort(np.array([[px, py]], float), k1, W, H)[0]
        M = P[:, [0, 1, 3]].copy()
        M[:, 2] += h * P[:, 2]
        try:
            q = np.linalg.solve(M, np.array([u[0], u[1], 1.0]))
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(q)) or abs(q[2]) < 1e-12:
            return None
        x, y = float(q[0] / q[2]), float(q[1] / q[2])
        X = np.array([(x, y, h), (0.0, 0.0, h)])
        dep = np.c_[X, np.ones(2)] @ P[2]
        if dep[0] * dep[1] <= 0:
            return None
        back = project(P, k1, X[:1], W, H)[0]
        if not np.all(np.isfinite(back)) or math.hypot(back[0] - px, back[1] - py) > 1.0:
            return None
        return x, y

    def _aim_plane_h(self, a: dict, pm: PlaneMap) -> float:
        """Высота верха печенья для неподвижной камеры: явная → плоскость привязки → коробка + 8 мм."""
        if a.get("height") not in (None, ""):
            h = self._num(a, "height")
        elif abs(pm.plane_h - 8.0) > 0.5:                # привязку пересчитали на другую плоскость (cmd_cam_plane)
            h = float(pm.plane_h)
        else:
            box = getattr(self, "box", None)
            h = (float(box["height"]) if box else 110.0) + 8.0
        if not 0 <= h <= 400:
            raise CommandError("Высота плоскости: 0 … 400 мм")
        return h

    def _aim_point(self, role: str, fx: float, fy: float, a: dict) -> dict:
        """
        Клик по кадру камеры role (fx, fy — доли кадра) → точка поверхности в мм робота:
        {sx, sy, px, py (пиксель кадра камеры), w (x, y, z поверхности — для камеры на платформе), h, notes}.
        Камера на платформе: плоскость клика — верх печенья на найденной коробке, если луч попал на неё, иначе
        по дальномеру (на крышке — верх печенья, на полу — пол); ближе tof_lo — отказ.
        """
        st = self.link.state
        g = self.cup_guide.get()
        if role == (g.role if g is not None else "B"):
            # камера на платформе: луч пикселя до поверхности под платформой (Z = −дальномер)
            if g is None:
                raise CommandError(f"Нет модели камеры {role} на платформе (cup_guide.json){': ' + self.cup_guide.error if self.cup_guide.error else ''}")
            tof = float(st.tof_mm) if st.tof_ok and st.tof_mm and st.tof_mm > 0 else None
            if tof is None:
                raise CommandError(f"Дальномер не отвечает — без высоты поверхности точку по камере {role} не найти")
            lo, hi = g.tof_lo, g.tof_hi
            if lo and tof < lo:
                # ближе tof_lo модель не подгонялась: у присоски промах ~230 px, мишень посадки на кадре — смесь
                # (_draw_near), клик по ней по чистой модели дал бы ход до десятков мм
                raise CommandError(f"Дальномер {tof:.0f} мм — ближе {lo:.0f} мм модель камеры {role} не проверена: "
                                   f"подними до ≥ {lo:.0f} мм по дальномеру и покажи снова")
            px, py = fx * g.w, fy * g.h
            # плоскость клика: дальномер видит только точку под собой, а показать могли на верх печенья на коробке
            fl, z0 = float(st.floor_level), float(st.z)
            box = getattr(self, "box", None)
            bx, by = (box.get("x"), box.get("y")) if box else (None, None)
            box_h = self._num(a, "box", float(box["height"]) if box else 110.0)
            lid = fl - z0 - box_h if fl > 0 else None                # крышка под окном дальномера по модели, мм
            ck = self.AIM_COOKIE_MM
            notes, depth, xy = [], None, None
            if a.get("above") not in (None, ""):                     # явно: столько мм над поверхностью под дальномером
                depth = tof - self._num(a, "above")
            elif bx and by and lid is not None:                      # коробка найдена: клик по ней — верх печенья
                q = pixel_to_plane(g, px, py, -(lid - ck))
                m = 10.0                                             # x/y коробки — центры меток, крышка чуть шире
                if q is not None and bx[0] - m <= st.x + q[0] <= bx[1] + m and by[0] - m <= st.y + q[1] <= by[1] + m:
                    depth, xy = lid - ck, q
                else:                                                # мимо коробки — пол: по дальномеру, если он не на крышке
                    depth = tof if abs(tof - lid) >= 15 else fl - z0
            if depth is None:
                if lid is not None and abs(tof - lid) < 15:          # дальномер видит крышку (или печенье на ней)
                    depth = tof - ck if tof > lid - ck / 2 else tof
                else:
                    depth = tof                                      # пол / неизвестно — плоскость под дальномером
                    if lid is not None and tof > lid + 15:
                        notes.append("коробка не найдена, дальномер видит пол — точка по полу; "
                                     "клик по коробке промахнётся до 10+ см (найди коробку)")
            if xy is None:
                xy = pixel_to_plane(g, px, py, -depth)
            if xy is None:
                raise CommandError(f"Луч из камеры {role} не попадает на поверхность под платформой — покажи ниже по кадру")
            if hi and tof > hi:
                notes.append(f"дальномер {tof:.0f} мм дальше снятого при калибровке ({lo or 0:.0f}…{hi:.0f}) — "
                             f"точность хуже ±4 мм")
            sx, sy = float(st.x) + float(xy[0]), float(st.y) + float(xy[1])
            return {"sx": sx, "sy": sy, "px": px, "py": py, "w": (sx, sy, z0 + depth), "h": None, "notes": notes}
        # неподвижная камера: пиксель → плоскость верха печенья
        pm = self._map(role)
        e = self.engines.get(role)
        W, H = e.frame_size if e is not None else (pm.w, pm.h)
        px, py = fx * W, fy * H
        h = self._aim_plane_h(a, pm)
        notes = []
        if pm.proj:
            xy = self._plane_xy(np.array(pm.proj["P"], float), float(pm.proj["k1"]), W, H, px, py, h)
        elif pm.ok:
            xy, h = pm.to_robot(px, py), float(pm.plane_h)
            notes.append(f"у камеры {role} нет проекции — точка на плоскости привязки ({h:.0f} мм)")
        else:
            raise CommandError(f"Камера {role} не привязана")
        if xy is None:
            raise CommandError(f"Точку кадра {role} на высоте {h:.0f} мм не решить — покажи ближе к рабочей зоне")
        return {"sx": float(xy[0]), "sy": float(xy[1]), "px": px, "py": py, "w": None, "h": h, "notes": notes}

    def cmd_aim(self, a: dict) -> dict:
        """
        Наведение кликом: ось присоски — над точкой кадра камеры cam (A — сверху, B — на платформе);
        fx, fy — доли кадра. Рядом (≤ AIM_NEAR_MM) и высоко (кончику до поверхности и до верха коробки
        ≥ AIM_CLEAR_MM) — на той же высоте; иначе сначала строго вверх до высоты переезда (если ниже),
        там — к точке, и на ней остаёмся: опускает человек (PageDown). Вниз команда не ходит никогда;
        каждая точка пути — в зоне и с плечами ≤ AIM_MAX_ARM. Верх коробки — box (по умолчанию
        найденная cmd_box_find или 110 мм): кончик сбоку от неё ниже верха — тоже через подъём.
        Необязательно: height — плоскость клика для неподвижной камеры (см. _aim_plane_h); above — для камеры
        на платформе: клик столько мм над поверхностью под дальномером (без него — по коробке и дальномеру).
        """
        self._require_synced()
        self._require_free()
        role = self._role_arg(a)
        fx, fy = self._num(a, "fx"), self._num(a, "fy")
        if not (0 <= fx <= 1 and 0 <= fy <= 1):
            raise CommandError("fx, fy — доли кадра 0…1")
        st = self.link.state
        if st.moving or st.queue:
            raise CommandError("Робот едет — дождись остановки")
        fl = float(st.floor_level)
        if fl <= 0:
            raise CommandError("Уровень пола не задан — без него высоту переезда не задать")
        x0, y0, z0 = float(st.x), float(st.y), float(st.z)
        tp = self._aim_point(role, fx, fy, a)
        g = self.cup_guide.get()
        dx, dy, cup = (g.dx, g.dy, -g.tip) if g is not None else (0.0, 0.0, 70.0)
        tx, ty = round(tp["sx"] - dx, 1), round(tp["sy"] - dy, 1)       # ось присоски — в точку
        dist = math.hypot(tx - x0, ty - y0)
        box = getattr(self, "box", None)
        box_h = self._num(a, "box", float(box["height"]) if box else 110.0)
        lim = self.AIM_MAX_ARM

        def ok_at(x, y, z):
            return self._arm_ok(x, y, z, lim)

        def path_ok(p0, p1):
            return ok_at(*p0) and all(ok_at(*q) for q in self._flat_path(p0, p1))

        tof = float(st.tof_mm) if st.tof_ok and st.tof_mm and st.tof_mm > 0 else None
        tip_h = fl - z0 - cup                                            # кончик над полом по модели
        why = []
        if tof is None:
            why.append("нет дальномера")
        elif tof - cup < self.AIM_CLEAR_MM:
            why.append(f"кончику до поверхности {tof - cup:.0f} мм")
        if tip_h - box_h < self.AIM_CLEAR_MM:
            why.append(f"кончик {tip_h - box_h:+.0f} мм к верху коробки")
        if dist > self.AIM_NEAR_MM:
            why.append(f"далеко: {dist:.0f} мм")
        if not why and not path_ok((x0, y0, z0), (tx, ty, z0)):
            why.append("на этой высоте не достать")
        z_travel = fl - self.AIM_TRAVEL_MM
        lift = False
        if not why:
            mode, z_move = "same_height", z0
        else:
            mode, z_move = "via_travel", min(z0, z_travel)               # выше переезда — там и остаёмся
            lift = z0 > z_travel + 1
            if lift and not path_ok((x0, y0, z0), (x0, y0, z_travel)):
                raise CommandError(f"Из ({x0:+.0f}, {y0:+.0f}) строго вверх до высоты переезда не подняться — "
                                   f"подними платформу вручную")
            if not ok_at(tx, ty, z_move):
                raise CommandError(f"Точка ({tx:+.0f}, {ty:+.0f}) недостижима на высоте {fl - z_move:.0f} мм над полом "
                                   f"(зона и плечи ≤ {lim:.0f}°)")
            if not path_ok((x0, y0, z_move), (tx, ty, z_move)):
                raise CommandError(f"Путь к ({tx:+.0f}, {ty:+.0f}) на высоте {fl - z_move:.0f} мм выходит из досягаемого")
        notes = tp["notes"]
        mark = {"px": tp["px"], "py": tp["py"], "w": tp["w"], "until": None}
        self._begin_op("наведение")
        self._aim_marks[role] = mark
        where = "на той же высоте" if mode == "same_height" else \
            f"через высоту {fl - z_move:.0f} мм над полом ({', '.join(why)})"
        self._log("ap", f"Наведение по {role}: ({tx:+.1f}, {ty:+.1f}), {dist:.0f} мм, {where}"
                        + (f" · {'; '.join(notes)}" if notes else ""))
        if notes:
            self.toast("Наведение: " + "; ".join(notes), "warn")

        def worker():
            try:
                if lift:
                    self._go_flat(x0, y0, z_travel, "Подъём на высоту переезда", ok_at=ok_at)
                if dist >= 0.5:
                    self._go_flat(tx, ty, z_move, "Наведение", ok_at=ok_at)
                msg = f"Наведено по {role}: ({tx:+.0f}, {ty:+.0f})" + (
                    "" if mode == "same_height" else f" на высоте {fl - z_move:.0f} мм над полом — дальше вниз вручную")
                self._log("ap", msg)
                self.toast(msg, "ok")
            except Exception as exc:
                self._log("er", f"Наведение: {exc}")
                self.toast(f"Наведение: {exc}", "warn" if self._cancelled() else "crit")
            finally:
                mark["until"] = time.monotonic() + self.AIM_MARK_S
                self._end_op()
                self._emit_state()
        try:
            threading.Thread(target=worker, daemon=True, name="aim").start()
        except BaseException:
            mark["until"] = time.monotonic()
            self._end_op(); raise
        return {"started": True, "target": {"x": tx, "y": ty}, "mode": mode, "z": round(z_move, 1),
                "dist": round(dist, 1), "why": why, "notes": notes,
                "surface": {"x": round(tp["sx"], 1), "y": round(tp["sy"], 1), "h": tp["h"]}}

    # ---------- демо с коробки: навести на печенье, опуститься по дальномеру, отвезти за край
    def cmd_box_demo(self, a: dict) -> dict:
        """
        Печенья лежат на коробке (box мм); для каждого: переезд высоко (travel мм над полом) →
        над печеньем вниз ступенями по 10 мм, пока по дальномеру присоска не окажется в gap мм
        над печеньем (или пока пускают модель и плечи) → [вакуум] → вверх → по лучу drop_dir°
        от центра наружу, пока дальномер не увидит пол → [сброс] прямо в воздухе, на высоте
        переезда: ниже уровня коробки платформа не опускается нигде. Защита пола на спуске — guard мм,
        на переездах — прежняя. Касаться не должен: решает дальномер, а модель ограничивает снизу.
        """
        self._require_synced()
        st = self.link.state
        if not st.tof_ok:
            raise CommandError("Дальномер не отвечает — без него спускаться к печенью нельзя")
        if not self._cv_alive():
            raise CommandError("Зрение не запущено")
        # cup — от окошка дальномера до кончика присоски: по касанию 2026-10-06 это ~70 мм (не 35)
        box, cookie, cup = self._num(a, "box", 110.0), self._num(a, "cookie", 8.0), self._num(a, "cup", 70.0)
        gap = self._num(a, "gap", 25.0)
        travel = self._num(a, "travel", 320.0)
        drop_h = self._num(a, "drop", travel)                # сброс в воздухе: по умолчанию не опускаясь
        drop_dir = self._num(a, "drop_dir", 157.0)
        dwell = self._num(a, "dwell", 2.0)
        guard = self._num(a, "guard", cup + 20.0)            # плата сама встанет, если кончику до поверхности < 20 мм
        max_arm = self._num(a, "max_arm", 75.0)
        vac = bool(a.get("vacuum"))
        if not (0 <= box <= 300 and 0 <= cup <= 150 and 10 <= gap <= 100):
            raise CommandError("Коробка 0…300 мм, присоска 0…150 мм, зазор 10…100 мм")
        if travel < box + cup + 120:
            raise CommandError(f"Высота переезда должна быть не ниже {box + cup + 120:.0f} мм над полом")
        if guard < cup + cookie + 5 or guard >= gap + cup:
            raise CommandError(f"Защита на спуске — от {cup + cookie + 5:.0f} мм (кончик выше печенья) до {gap + cup:.0f} мм (присоска плюс зазор)")
        fl = st.floor_level
        # камеры — на плоскость верха печенья на коробке
        plane = box + cookie
        if any(abs(getattr(self._map(r), "plane_h", 8.0) - plane) > 0.5 for r in self.engines):
            self.cmd_cam_plane({"height": plane})
        z_travel, z_low = fl - travel, fl - (box + cookie + cup + gap - 5)
        z_drop = max(fl - max(drop_h, box + cup + 40.0), z_travel)   # не выше переезда, кончик не ниже коробки + 40
        stop_tof = cup + cookie + gap

        def ok_at(x, y, z):
            try:
                self._check_point(x, y, z)
            except CommandError:
                return False
            ang = self.auto.kinematics.angles_raw(x, y, z - self.link._sag_at(x, y))
            return bool(ang) and max(ang) <= max_arm

        if st.z > z_travel + 1 and not ok_at(st.x, st.y, z_travel):
            raise CommandError("Платформа ниже высоты переезда, и строго вверх отсюда не подняться — подними вручную")
        park = a.get("park")
        min_conf = self._num(a, "min_conf", 0.5)
        self._begin_op("демо с коробки")                  # до отвода: ход не вклинится в чужую очередь
        try:
            if isinstance(park, (list, tuple)) and len(park) == 2:
                # отвести платформу за край коробки: над коробкой она закрывает печенья от верхней камеры
                px_, py_ = float(park[0]), float(park[1])
                if not ok_at(px_, py_, z_travel):
                    raise CommandError(f"Точка отвода ({px_:.0f}, {py_:.0f}) недостижима на высоте переезда")
                self._lift_to(z_travel, ok_at)
                self._go_flat(px_, py_, z_travel, "Отвод платформы")
                time.sleep(2.5)                              # трекер успевает разглядеть печенья
            with self._frame_lock:
                dets = list(self._dets)
            want = {int(i) for i in (a.get("ids") or [])}
            targets = [(d.id, round(float(d.x_mm), 1), round(float(d.y_mm), 1)) for d in dets
                       if d.x_mm is not None and d.conf >= min_conf and (not want or d.id in want)
                       and ok_at(float(d.x_mm), float(d.y_mm), z_travel)]
            if not targets:
                raise CommandError(f"Печений в досягаемости не видно (уверенность ≥ {min_conf})")
        except BaseException:
            self._end_op(); raise
        link = self.link
        feed0, ramp0, floor0 = float(st.feed or 0), int(st.ramp or 0), float(st.floor_mm or 100.0)

        def go(x, y, z, what):
            self._go_flat(x, y, z, what)                # переезды не провисают к коробке
            time.sleep(0.25)

        def tof(n=5):
            v = []
            for _ in range(n):
                if link.state.tof_ok and link.state.tof_mm > 0:
                    v.append(link.state.tof_mm)
                time.sleep(0.07)
            return sorted(v)[len(v) // 2] if v else -1

        def set_floor(mm):
            link.send({"type": "config", "floor": float(mm)}, with_id=False)
            time.sleep(0.3)

        def worker():
            done, report = 0, []
            try:
                if box > 0:
                    link.set_tof_check(0.0)                    # над коробкой дальномер видит её, а не пол — сверка ложная
                link.speed(None, max(feed0, 30.0), ramp=600)   # медленнее 30 мм/с драйверы теряют ход (целые обороты)
                self._lift_to(z_travel, ok_at)
                go(0, 0, z_travel, "в центр")
                for cid, x, y in targets:
                    self.toast(f"Демо: к печенью ID {cid}", "")
                    go(x, y, z_travel, f"к ID {cid}")
                    t = tof()
                    if t < 0 or abs(t - (travel - box)) > 25:
                        # у края датчик в углу видит половину коробки и половину пола — показания врут
                        report.append(f"ID {cid}: под датчиком не ровно коробка (дальномер {t}, ждал ≈{travel - box:.0f}) — пропуск")
                        continue
                    set_floor(guard)
                    link.speed(None, 30.0, ramp=600)             # под защитой медленно: плата видит пол с опозданием ~0,3 с
                    # вниз одним ходом: дальномер уже знает, сколько до поверхности; запас 10 мм,
                    # потом одна сверка. Мелкие шаги подряд драйвер иногда не принимает («run fail»)
                    z, why = z_travel, "нижний предел"
                    for margin in (10.0, 3.0):
                        want = min(z + max(0.0, t - stop_tof - margin), z_low)
                        if want <= z + 2:
                            break
                        while want > z + 2 and not ok_at(x, y, want):
                            want -= 5.0
                            why = "плечам круто"
                        if want <= z + 2:
                            break
                        t_before, dz = t, want - z
                        z = want
                        go(x, y, z, f"вниз над ID {cid}")
                        time.sleep(0.3)
                        t = tof(7)
                        if t < 0:
                            go(x, y, z_travel, "вверх: дальномер пропал")
                            raise CommandError(f"над ID {cid} пропал дальномер — дальше вниз вслепую нельзя")
                        if dz > 5 and (t_before - t) < 0.5 * dz:
                            # дальномер почти не изменился — платформа во что-то упёрлась: сразу вверх
                            go(x, y, z_travel, "вверх после упора")
                            raise CommandError(f"упор над ID {cid}: ход вниз {dz:.0f} мм, дальномер {t_before}→{t}")
                    if t <= stop_tof + 5:
                        why = f"дальномер {t}"
                    if vac:
                        link.vacuum(True)
                    shots = self.cams_path.parent / "demo_frames"
                    try:                                         # кадр каждой камеры в нижней точке — зазор сбоку
                        shots.mkdir(exist_ok=True)
                        for role in self.engines:
                            fr = self.latest_raw_frame(role)
                            if fr is not None:
                                cv2.imwrite(str(shots / f"{cid}_low_{role}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    except OSError:
                        pass
                    self._log("ap", f"Демо: над ID {cid} ({x:+.0f}, {y:+.0f}), присоска ≈ {t - cup:.0f} мм над поверхностью ({why})")
                    time.sleep(dwell)
                    go(x, y, z_travel, f"вверх над ID {cid}")
                    set_floor(floor0)
                    link.speed(None, max(feed0, 30.0), ramp=600)
                    # за край коробки: по лучу, пока дальномер не увидит пол
                    ang = math.radians(drop_dir)
                    r, found = 150.0, False
                    while r <= 400:
                        dx, dy = r * math.cos(ang), r * math.sin(ang)
                        if not ok_at(dx, dy, z_travel):
                            break
                        go(dx, dy, z_travel, "к краю")
                        if tof() >= travel - 60:
                            found = True
                            break
                        r += 20
                    if not found:
                        report.append(f"ID {cid}: за край не выехал — сброс отменён")
                        if vac:
                            link.vacuum(False)
                        go(0, 0, z_travel, "в центр")
                        continue
                    if z_drop > z_travel + 2 and ok_at(dx, dy, z_drop):
                        go(dx, dy, z_drop, "чуть ниже для сброса")
                    if vac:
                        link.vacuum(False)
                    self._log("ap", f"Демо: ID {cid} — сброс в ({dx:+.0f}, {dy:+.0f}), дальномер {tof()} мм")
                    time.sleep(dwell)
                    go(dx, dy, z_travel, "вверх")
                    done += 1
                    report.append(f"ID {cid}: навёл и сбросил")
                go(0, 0, z_travel, "в центр")
                msg = f"Демо: {done} из {len(targets)} · " + "; ".join(report)
                self._log("ap", msg)
                self.toast(msg, "ok" if done else "warn")
            except Exception as exc:
                self._log("er", f"Демо: {exc}")
                self.toast(f"Демо: {exc}", "crit")
                time.sleep(3.0)                         # плата отводит плечи после упора и не принимает настройки
                try:                                    # не оставлять присоску низко над печеньем
                    if link.connected and link.state.synced and not self._cancelled():
                        self._lift_to(z_travel, ok_at)
                except Exception:
                    pass
            finally:
                try:
                    if vac:
                        link.vacuum(False)
                    self._restore_cfg(floor0, feed0, ramp0, "Демо")
                except Exception:
                    pass
                self._end_op()
                self._emit_state()
        try:
            threading.Thread(target=worker, daemon=True, name="box-demo").start()
        except BaseException:
            self._end_op(); raise
        return {"started": True, "targets": [{"id": i, "x": x, "y": y} for i, x, y in targets]}

    # ---------- калибровка камеры на рабочей высоте над коробкой (высоту ведёт дальномер)
    def cmd_box_cal(self, a: dict) -> dict:
        """
        Объезд сетки над коробкой: в каждой точке робот подходит высоко, опускается по дальномеру
        до кончика присоски в gaps мм над коробкой (по умолчанию 130 и 60), камеры снимают метки
        платформы. Высота меток — по дальномеру (+ высота коробки). Сдвиги меток от оси — из прошлой
        привязки. Дальномер стоит в углу платформы, у края коробки он видит половину пола и врёт,
        поэтому: точка пропускается, если на высоте переезда дальномер не показывает ровно коробку;
        спуск ограничен снизу и моделью (кончик не ниже min_clear мм над коробкой), и защитой пола
        guard мм; проверка на упор.
        """
        self._require_synced()
        st = self.link.state
        if not st.tof_ok:
            raise CommandError("Дальномер не отвечает")
        box, cup = self._num(a, "box", 110.0), self._num(a, "cup", 70.0)
        gaps = sorted([float(g) for g in (a.get("gaps") or [130, 60])], reverse=True)
        if min(gaps) < 40:
            raise CommandError("Зазор кончика присоски над коробкой — не меньше 40 мм")
        min_clear = self._num(a, "min_clear", min(gaps) - 5.0)
        guard = self._num(a, "guard", cup + min(gaps) - 15.0)
        if min_clear < 30 or guard < cup + 10 or guard >= cup + min(gaps) - 5:
            raise CommandError("Нижний предел — не меньше 30 мм над коробкой; защита — от присоски + 10 мм до нижнего уровня")
        travel = self._num(a, "travel", 320.0)
        if not (0 <= box <= 300 and 0 <= cup <= 150):
            raise CommandError("Коробка 0…300 мм, присоска 0…150 мм")
        need = box + cup + max(120.0, min_clear + 10.0)          # переезды — выше нижнего предела и с запасом над коробкой
        if travel < need:
            raise CommandError(f"Высота переезда должна быть не ниже {need:.0f} мм над полом")
        step = self._num(a, "step", 75.0)
        max_arm = self._num(a, "max_arm", 75.0)
        prev = None
        for r in self._roles():
            pj = self._map(r).proj
            if pj and pj.get("marks"):
                prev = pj["marks"]; break
        if not prev:
            raise CommandError("Нет сдвигов меток из прошлой привязки")
        trackers = {r: "aruco" for r in self.engines if r in ("A",) or self._map(r).proj}
        fl = st.floor_level
        z_travel = fl - travel
        z_cap = fl - (box + cup + min_clear)                     # ниже этого платформу не пускаем ни при каком дальномере

        def ok_at(x, y, z):
            try:
                self._check_point(x, y, z)
            except CommandError:
                return False
            ang = self.auto.kinematics.angles_raw(x, y, z - self.link._sag_at(x, y))
            return bool(ang) and max(ang) <= max_arm
        xs = np.arange(-150.0, 250.1, step)
        ys = np.arange(-250.0, 200.1, step)
        plan = []
        for j, y in enumerate(ys):
            for x in (xs if j % 2 == 0 else xs[::-1]):
                x, y_ = round(float(x), 1), round(float(y), 1)
                if ok_at(x, y_, z_travel) and ok_at(x, y_, z_cap):
                    plan.append((x, y_))
        if len(plan) < 6:
            raise CommandError(f"Достижимо только {len(plan)} точек сетки")
        if st.z > z_travel + 1 and not ok_at(st.x, st.y, z_travel):
            raise CommandError("Платформа ниже высоты переезда, и строго вверх отсюда не подняться — подними вручную")
        self._begin_op("калибровка над коробкой")
        link = self.link
        feed0, ramp0, floor0 = float(st.feed or 0), int(st.ramp or 0), float(st.floor_mm or 100.0)
        self.autocal = {"state": "run", "i": 0, "n": len(plan), "note": "калибровка над коробкой"}

        def go(x, y, z, what):
            self._go_flat(x, y, z, what)                # переезды не провисают к коробке
            time.sleep(0.3)

        def tof(n=7):
            v = []
            for _ in range(n):
                if link.state.tof_ok and link.state.tof_mm > 0:
                    v.append(link.state.tof_mm)
                time.sleep(0.07)
            return sorted(v)[len(v) // 2] if v else -1

        def set_floor(mm):
            link.send({"type": "config", "floor": float(mm)}, with_id=False)
            time.sleep(0.3)

        def finish(rows, skipped, partial=""):
            self.AUTOCAL_TOF_HEIGHT = True                       # tof уже = высота над полом
            res = self._autocal_solve(rows, list(trackers), 0.0, 8.0, 0.0, 25.0, "down", prev)
            try:
                with open(self.cams_path.parent / "autocal_last.json", "w", encoding="utf-8") as f:
                    json.dump({"t": time.time(), "top": 0.0, "cookie": 8.0, "floor": fl, "gear": link.state.gear,
                               "geo": self._geo_now(), "roles": list(trackers), "rows": rows, "result": res, "box_cal": True,
                               "box": box, "cup": cup, "partial": partial}, f, ensure_ascii=False, indent=1)
            except OSError:
                pass
            parts = [f"{r}: ±{o.get('loo_mm')} мм ({o['n']} набл.)" if o["ok"] else f"{r}: {o['reason']}"
                     for r, o in res.items()]
            msg = (f"Калибровка над коробкой{' (по снятому до обрыва)' if partial else ''}: {len(rows)} положений, "
                   f"пропущено {skipped} (не коробка или край) · " + "; ".join(parts))
            self._log("ap", msg)
            self.toast(msg, "ok" if any(o["ok"] for o in res.values()) else "warn")
            return msg

        def worker():
            rows, skipped = [], 0
            try:
                link.set_tof_check(0.0)
                link.speed(None, max(feed0, 40.0), ramp=600)
                self._lift_to(z_travel, ok_at)
                for i, (x, y) in enumerate(plan):
                    self.autocal.update(i=i + 1, note=f"точка {i + 1}/{len(plan)}: ({x:+.0f}, {y:+.0f})")
                    self.emit("vision", self._vision_json())
                    go(x, y, z_travel, "переезд")
                    t = tof()
                    if t < 0 or abs(t - (travel - box)) > 25:
                        skipped += 1                             # под датчиком пол или край коробки
                        self._log("ap", f"Калибровка над коробкой: ({x:+.0f}, {y:+.0f}) дальномер {t}, ждал ≈{travel - box:.0f} — пропуск")
                        continue
                    z = z_travel
                    set_floor(guard)
                    link.speed(None, 40.0, ramp=600)             # под защитой не быстрее 40 мм/с
                    edge = False
                    for g in gaps:
                        if edge:
                            break
                        target = cup + g                         # дальномер до коробки, когда кончик в g мм над ней
                        for margin in (8.0, 2.0):
                            want = min(z + max(0.0, t - target - margin), z_cap)
                            while want > z + 2 and not ok_at(x, y, want):
                                want -= 5.0
                            if want <= z + 2:
                                break
                            t_before, dz = t, want - z
                            z = want
                            go(x, y, z, "вниз")
                            time.sleep(0.4)
                            t = tof(9)
                            if t < 0:
                                go(x, y, z_travel, "вверх: дальномер пропал")
                                raise CommandError(f"дальномер пропал после спуска в ({x:+.0f}, {y:+.0f}) — высота метки неизвестна")
                            if dz > 5 and t > t_before + 3:
                                # вниз пошли, а дальномер вырос: пятно луча съехало за край коробки на пол — точку пропускаем
                                edge = True
                                skipped += 1
                                self._log("ap", f"Калибровка над коробкой: ({x:+.0f}, {y:+.0f}) край коробки, дальномер {t_before}→{t} — пропуск")
                                break
                            if dz > 5 and (t_before - t) < 0.5 * dz:
                                go(x, y, z_travel, "вверх после упора")
                                raise CommandError(f"упор в ({x:+.0f}, {y:+.0f}): ход {dz:.0f} мм, дальномер {t_before}→{t}")
                        if edge:
                            break
                        time.sleep(0.6)
                        aruco: dict = {}
                        dets = self._autocal_sample(trackers, aruco=aruco)
                        rows.append({"x": x, "y": y, "z": z, "tof": float(t + box), "dets": dets, "aruco": aruco})
                    go(x, y, z_travel, "вверх")
                    set_floor(floor0)
                    link.speed(None, max(feed0, 40.0), ramp=600)
                go(0.0, 0.0, z_travel, "в центр")
                if len(rows) < 8:
                    raise CommandError(f"снято только {len(rows)} положений")
                self.autocal.update(state="done", note=finish(rows, skipped))
            except Exception as exc:
                self._log("er", f"Калибровка над коробкой: {exc}")
                self.toast(f"Калибровка над коробкой: {exc}", "crit")
                self.autocal.update(state="fail", note=str(exc))
                time.sleep(3.0)
                try:
                    if link.connected and link.state.synced and not self._cancelled():
                        self._lift_to(z_travel, ok_at)
                except Exception:
                    pass
                if len(rows) >= 8:                               # снятое до обрыва не выбрасываем: решение без движения
                    try:
                        self.autocal.update(state="fail", note=f"{exc} · " + finish(rows, skipped, partial=str(exc)))
                    except Exception as e2:
                        self._log("er", f"Калибровка над коробкой: расчёт по снятому не удался: {e2}")
            finally:
                try:
                    self._restore_cfg(floor0, feed0, ramp0, "Калибровка над коробкой")
                except Exception:
                    pass
                self._end_op()
                self._emit_state()
                self.emit("vision", self._vision_json())
        try:
            threading.Thread(target=worker, daemon=True, name="box-cal").start()
        except BaseException:
            self._end_op(); raise
        return {"started": True, "points": len(plan)}

    def cmd_cam_point_del(self, a: dict) -> dict:
        role = self._role_arg(a)
        pm = self._map(role)
        i = int(self._num(a, "i"))
        if not 0 <= i < len(pm.points):
            raise CommandError("Нет такой точки")
        p = pm.points[i]
        # пульт присылает и координаты точки: двойной клик или устаревшая таблица не удалят соседнюю
        if a.get("px") not in (None, "") and (abs(p.px - self._num(a, "px")) > 0.6 or abs(p.py - self._num(a, "py")) > 0.6):
            raise CommandError("Точка уже удалена или список изменился — посмотри таблицу ещё раз")
        pm.remove(i)
        self._log("ap", f"Привязка камеры {role}: удалена точка {i + 1} ({p.src}: пиксель {p.px:.0f},{p.py:.0f} → {p.rx:+.0f},{p.ry:+.0f})")
        self._maps_changed()
        return {"cams": self._cams_json()}

    def cmd_cam_reset(self, a: dict) -> dict:
        """Сбросить привязку камеры (cam) или всех; src="cam" — только точки, взятые у другой камеры."""
        roles = [self._role_arg(a)] if a.get("cam") else self._roles()
        src = a.get("src")
        for r in roles:
            pm = self._map(r)
            if src == "cam":
                pm.points = [p for p in pm.points if not p.src.startswith("cam:")]
                pm.fit()
            elif src:
                pm.clear(str(src))
            else:
                pm.clear()
                pm.proj, pm.acc_mm = None, None      # и проекцию: иначе пересчёт плоскости вернёт старую привязку
            self.cam_marks.pop(r, None)
        self._maps_changed()
        self.toast(f"Привязка {'камеры ' + roles[0] if len(roles) == 1 else 'камер ' + ', '.join(roles)} сброшена", "warn")
        return {"cams": self._cams_json()}

    def cmd_cam_overlay(self, a: dict) -> dict:
        for k in self.cam_overlay:
            if k in a:
                self.cam_overlay[k] = bool(a[k])
        if not self._demo_on():
            self._save_cams()
        self.emit("vision", self._vision_json())
        return {"overlay": self.cam_overlay}

    def cmd_cam_swap(self, a: dict) -> dict:
        """Камеры переткнули в другие порты: вернуть каждой роли её физическую камеру (и её привязку)."""
        cams = list(self.vision_cfg.get("cams") or [])
        if len(cams) < 2:
            raise CommandError("Нужны две камеры")
        running = self._cv_alive() or bool(self.engines)
        if self.vision_starting:
            raise CommandError("Зрение запускается — подожди")
        cams[0], cams[1] = cams[1], cams[0]
        if running:
            self._stop_vision_auto()
            if self._cv_stopping():
                raise CommandError("Зрение ещё останавливается — нажми «поменять» ещё раз через пару секунд")
        self.vision_cfg["cams"] = cams
        self._cam_note = {}
        if not self.vision_cfg.get("demo"):
            # порты ролей меняются местами, и каждая привязка теперь принадлежит порту своей роли
            ra, rb = self.cam_roles.get("A", {}), self.cam_roles.get("B", {})
            self.cam_roles["A"], self.cam_roles["B"] = dict(rb), dict(ra)
            for r in ("A", "B"):
                pm = self.cam_maps.get(r)
                nu = self.cam_roles[r].get("uid", "")
                if pm is not None and pm.uid and nu:
                    pm.uid = nu
            self._save_cams()
        self._log("ap", f"Камеры поменяны местами: A = индекс {cams[0]}, B = индекс {cams[1]}")
        if running:
            self.cmd_vision_start({"cams": cams, "picked": True})
        else:
            self.emit("vision", self._vision_json())
        return {"cams": cams}

    def cmd_pixel_to_mm(self, a: dict) -> dict:
        """Пиксель кадра камеры (cam, по умолчанию A) → мм робота по её привязке."""
        role = self._role_arg(a)
        xy = self._map(role).to_robot(self._num(a, "px"), self._num(a, "py"))
        if xy is None:
            raise CommandError(f"Камера {role} не привязана к роботу")
        return {"x": xy[0], "y": xy[1], "vx": xy[0], "vy": xy[1]}

    # старые имена команд (скрипты и прежний пульт)
    def cmd_cam_cal_mark(self, a: dict) -> dict:
        return self.cmd_cam_mark({"id": a.get("id")})

    def cmd_cam_cal_here(self, a: dict) -> dict:
        return self.cmd_cam_here(a)

    def cmd_cam_cal_reset(self, a: dict) -> dict:
        return self.cmd_cam_reset({})

    def cmd_cam_cal_mirror(self, a: dict) -> dict:
        return {}                                  # зеркало определяется само, начиная с 3 точек

    def cmd_cam_cal_add(self, a: dict) -> dict:
        """Точка по готовым числам: пиксель (px, py) камеры cam → робот (rx, ry)."""
        role = self._role_arg(a)
        px = self._num(a, "px") if a.get("px") not in (None, "") else self._num(a, "vx")
        py = self._num(a, "py") if a.get("py") not in (None, "") else self._num(a, "vy")
        rx, ry = self._num(a, "rx"), self._num(a, "ry")
        if not all(math.isfinite(v) for v in (px, py, rx, ry)):
            raise CommandError("Координаты точки — конечные числа")
        pm = self._map(role)
        e = self.engines.get(role)
        if e is not None:
            W, H = e.frame_size
            if not (0 <= px <= W and 0 <= py <= H):
                raise CommandError(f"Пиксель вне кадра {W}×{H}")
            pm.set_frame(W, H)
        pm.add(CamPoint(px=px, py=py, rx=rx, ry=ry, src="manual",
                        t=round(time.time(), 1)))
        self._maps_changed()
        return {"cams": self._cams_json()}

    def cmd_det_move(self, a: dict) -> dict:
        self._require_synced()
        self._require_free()
        d = self._det_target(a)
        if not self.auto.in_workspace(d.x_mm, d.y_mm):
            raise CommandError(f"({d.x_mm:+.1f}, {d.y_mm:+.1f}) мм вне предела ±{self.auto_cfg.xy_limit_mm:.0f}")
        st = self.link.state
        if st.z > self.pick_cfg.z_approach + 2:          # низко (присоска у печенья) — сначала строго вверх
            self._move_segmented(st.x, st.y, self.pick_cfg.z_approach)
        self._move_segmented(d.x_mm, d.y_mm, self.pick_cfg.z_approach)
        self._log("ap", f"[MOVE] ID={d.id} → ({d.x_mm:+.1f}, {d.y_mm:+.1f}) по камере {d.src}"
                        + ("" if d.fixed else " — её точность ±15 мм; «захватить» сначала посмотрит верхней камерой"))
        self.emit("vision", self._vision_json())
        return {}

    def cmd_det_pick(self, a: dict) -> dict:
        self._require_synced()
        self._require_free()
        d = self._det_target(a)
        problem = self.pick_cfg.validate(*self._zrange())
        if problem:
            raise CommandError(problem)
        if self.picker.is_busy():
            raise CommandError("Предыдущий цикл захвата ещё не завершён")
        self._idle_refuse()
        if not d.fixed:
            return self._pick_after_look(d)
        self._pick_start(d)
        return {}

    def _pick_start(self, d) -> None:
        self._motion_cancel.clear()
        if not self.picker.start(d.x_mm, d.y_mm, d.id):
            raise CommandError("Команда захвата не ушла")
        self.auto.picked_ids.add(d.id)
        self._log("ap", f"[PICK] ID={d.id} → ({d.x_mm:+.1f}, {d.y_mm:+.1f}) по камере {d.src}")

    LOOK_GATE_MM = 30.0          # B ошибается до ~15 мм; дальше 30 — уже другое печенье

    def _pick_after_look(self, d) -> dict:
        """
        Печенье видит только камера на платформе (±15 мм — мимо присоски). Платформу — к точке сброса
        за коробкой на высоте подлёта: оттуда верхняя камера видит всю коробку; брать по её точке.
        """
        self._require_free()
        cfg = self.pick_cfg
        px, py, z = float(cfg.drop_x), float(cfg.drop_y), float(cfg.z_approach)
        self._check_point(px, py, z)
        self._begin_op("захват: смотрю верхней камерой")

        def find():
            with self._frame_lock:
                dets = list(self._dets)
            best = None
            for e in dets:
                fx = self._fixed_xy(e)
                if fx is None:
                    continue
                dist = math.hypot(fx[0] - d.x_mm, fx[1] - d.y_mm)
                if dist <= self.LOOK_GATE_MM and (best is None or dist < best[0]):
                    best = (dist, e)
            return best

        def worker():
            found, failed = None, ""
            try:
                self._go_flat(px, py, z, "Отвод платформы за коробку")
                time.sleep(1.5)                          # трекер успевает разглядеть открывшиеся печенья
                t_end = time.time() + 3.0
                while (found := find()) is None and time.time() < t_end and not self._cancelled():
                    time.sleep(0.3)
            except Exception as exc:
                failed = str(exc)
            finally:
                self._end_op()
                self._emit_state()
            try:
                if failed:
                    raise CommandError(failed)
                if self._cancelled():
                    return
                if found is None:
                    raise CommandError(f"верхняя камера не видит печенья в {self.LOOK_GATE_MM:.0f} мм от точки камеры B "
                                       f"({d.x_mm:+.0f}, {d.y_mm:+.0f}) — не беру")
                dist, e = found
                t = self._det_target({"id": e.id})
                if self.picker.is_busy():
                    raise CommandError("цикл захвата уже идёт")
                self._log("ap", f"[PICK] ID={d.id}: верхняя камера видит его как ID {e.id}, поправка {dist:.0f} мм")
                self._pick_start(t)
            except CommandError as exc:
                self._log("er", f"[PICK] ID={d.id}: {exc}")
                self.toast(f"Захват ID {d.id}: {exc}", "crit")

        try:
            threading.Thread(target=worker, daemon=True, name="pick-look").start()
        except BaseException:
            self._end_op(); raise
        self._log("ap", f"[PICK] ID={d.id} видит только камера {d.src} — отвожу платформу за коробку, "
                        f"чтобы взять по верхней камере")
        return {"look": True}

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

    def _pick_guard(self, low: bool) -> None:
        """Медленный участок захвата: защита пола и подача — на время, потом прежние (без записи в плату).
        Плата обрабатывает команды по порядку: config уходит раньше хода, под которым она нужна."""
        st, cfg = self.link.state, self.pick_cfg
        if low:
            self._pick_guard_saved = (float(st.floor_mm or 100.0), float(st.feed or 0.0), int(st.ramp or 0))
            self.link.send({"type": "config", "floor": float(cfg.grip_floor_mm), "feed": float(cfg.grip_feed)}, with_id=False)
            self._log("ap", f"Захват: последние {cfg.grip_slow_mm:.0f} мм — {cfg.grip_feed:.0f} мм/с, защита пола "
                            f"{cfg.grip_floor_mm:.0f} мм (была {self._pick_guard_saved[0]:.0f})")
            return
        saved, self._pick_guard_saved = self._pick_guard_saved, None
        if saved is None:
            return
        floor0, feed0, ramp0 = saved
        if st.synced and not st.moving:
            self.link.send({"type": "config", "floor": floor0, **({"feed": feed0} if feed0 else {})}, with_id=False)
            self._log("ap", f"Захват: защита пола снова {floor0:.0f} мм, подача {feed0:.0f} мм/с")
        else:
            # упор: плата ≈2 с отводит плечи и отвечает BUSY_STALL — возвращаем с повторами в фоне
            threading.Thread(target=self._restore_cfg, args=(floor0, feed0 or None, ramp0 or None, "Захват"),
                             daemon=True, name="pick-guard").start()

    def _on_pick_finish(self, cookie_id, ok: bool, error: str) -> None:
        """Результат цикла: в «взятые» попадают только подтверждённые."""
        self.auto.in_flight_id = None
        if self._target and self._target["id"] == cookie_id:
            self._target = None                      # платформа у сброса — верхняя камера снова видит всё сама
        if ok and cookie_id is not None:
            self.auto.picked_ids.add(cookie_id)
            self._clean_mark_picked(self.picker.last_target)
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
