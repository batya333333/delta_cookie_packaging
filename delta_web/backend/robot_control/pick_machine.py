"""
pick_machine.py — логика «печенье в кадре → движение робота».

Здесь живёт всё, что связывает координаты от зрения с командами робота,
чтобы GUI и консольный скрипт вели себя ОДИНАКОВО:

    PickMachine     — цикл захвата pick-and-place
                      (firmware  = один JSON-пакет, всё делает прошивка;
                       host      = пошагово из Python, для отладки)
    AutoController  — политика «какое печенье брать и когда отправлять»

Z-соглашение прошивки: МЕНЬШЕ Z = ВЫШЕ, БОЛЬШЕ Z = НИЖЕ.
Поэтому Z_PICK (высота захвата) всегда БОЛЬШЕ, чем Z_APPROACH.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from .delta_kinematics import DeltaKinematics
from .delta_link import DeltaLink


# Значения по умолчанию — совпадают с прошивкой и с CV_to_ARDUINO.md
Z_HOME_DEFAULT = 700.0
Z_APPROACH_DEFAULT = 620.0     # выше конвейера, безопасно для XY-перемещений
Z_PICK_DEFAULT = 690.0         # ниже: касание печенья (калибровать!)
DROP_X_DEFAULT = 0.0
DROP_Y_DEFAULT = 100.0


@dataclass
class PickConfig:
    z_approach: float = Z_APPROACH_DEFAULT
    z_pick: float = Z_PICK_DEFAULT
    drop_x: float = DROP_X_DEFAULT
    drop_y: float = DROP_Y_DEFAULT
    drop_z: Optional[float] = None
    use_vacuum: bool = False
    firmware_cycle: bool = True    # True = команда pick, False = шаги из Python
    align_before_pick: bool = False  # доводка по камере на платформе перед спуском
    cycle_timeout_s: float = 60.0  # страховка: цикл не должен висеть вечно
    # вакуум: эжектор тянет воздух ещё на спуске — к касанию присоска уже сосёт; внизу выдержка,
    # пока разрежение наберётся (0,4 с хватало клешне, присоске мало)
    vacuum_early: bool = True
    grip_dwell_s: float = 0.8
    # последние grip_slow_mm спуска — медленно (grip_feed мм/с) и с защитой пола grip_floor_mm: на Z захвата дальномер
    # в углу над крышкой видит ~90 мм, а обычный порог платы 100 — она останавливала захват на касании (2026-10-08).
    # 80 всё ещё остановит присоску, упёршуюся в голую крышку. None — порог платы не трогать
    grip_floor_mm: Optional[float] = 80.0
    grip_slow_mm: float = 30.0
    grip_feed: float = 15.0

    def validate(self, z_min: float, z_max: float) -> Optional[str]:
        """Проверка настроек до отправки на робота. None = всё в порядке."""
        for name, value in (("Z подлёта", self.z_approach), ("Z захвата", self.z_pick)):
            if not (z_min <= value <= z_max):
                return f"{name} = {value:.0f} вне рабочей зоны Z [{z_min:.0f}, {z_max:.0f}]"
        if self.z_pick < self.z_approach:
            return (f"Z захвата ({self.z_pick:.0f}) выше Z подлёта ({self.z_approach:.0f}). "
                    "В этой прошивке больше Z = ниже, поэтому Z захвата должен быть больше.")
        return None


class PickMachine:
    """
    Цикл захвата: подлёт → опускание → захват → подъём → перенос → сброс.

    firmware_cycle=True  — вся последовательность уходит одной командой pick,
                           прошивка держит её в своей очереди шагов.
    firmware_cycle=False — те же шаги отправляются из Python по одному,
                           каждый следующий после {"event":"done"}.
    """

    IDLE = "idle"
    WAIT_FIRMWARE = "wait_firmware"
    WAIT_APPROACH = "wait_approach"
    WAIT_LOWER = "wait_lower"
    WAIT_GRIP = "wait_grip"
    WAIT_LIFT = "wait_lift"
    WAIT_DROP = "wait_drop"
    WAIT_RELEASE = "wait_release"
    WAIT_APPROACH_ALIGN = "wait_approach_align"   # подлетели, ждём остановки перед доводкой
    ALIGNING = "aligning"                         # камера платформы двигает робота
    WAIT_DROP_DOWN = "wait_drop_down"             # опускание в точке сброса (drop_z)
    WAIT_DROP_UP = "wait_drop_up"                 # подъём после сброса
    WAIT_PRELOWER = "wait_prelower"               # спустились до начала медленного участка
    WAIT_RISE = "wait_rise"                       # подъём на высоту переезда перед ходом вбок
    WAIT_UNLOWER = "wait_unlower"                 # поднялись над медленным участком — вернуть защиту и подачу
    GRIP_DWELL_S = 0.4                            # как в прошивке: GRIP_DWELL_MS / VACUUM_DWELL_MS

    def __init__(self, link: DeltaLink, config: Optional[PickConfig] = None):
        self.link = link
        self.cfg = config or PickConfig()
        self.state = self.IDLE
        # aligner(x, y, done): запускает доводку в фоне и зовёт done((x', y') | None)
        self.aligner = None
        self._align_result = None
        self.target: Optional[tuple[float, float]] = None
        self.target_id: Optional[int] = None
        self.cycles_done = 0
        self.cycles_failed = 0
        self.last_result: Optional[str] = None        # '' — успех, иначе текст ошибки последнего цикла
        self.on_finish = None                         # callback(cookie_id, ok: bool, error: str)
        self._cmd_id: Optional[int] = None
        self._last_change = 0.0
        self._dwell_until = 0.0
        self._lock = threading.RLock()                # tick()/start()/abort() зовут из нескольких потоков
        self._step_cmd_id: Optional[int] = None       # id последнего хода Python-цикла — проверяем его результат
        self.mover = None                             # mover(x, y, z) → id: ход с нарезкой (ставит приложение)
        self.guard = None                             # guard(low: bool): защита пола и подача на медленном участке (приложение)
        self.last_target: Optional[tuple[float, float]] = None
        self.guard_low = False

    def is_busy(self) -> bool:
        return self.state != self.IDLE

    def _move(self, x: float, y: float, z: float) -> Optional[int]:
        cid = self.mover(x, y, z) if self.mover else self.link.move(x, y, z)
        self._step_cmd_id = cid
        return cid

    def start(self, x_mm: float, y_mm: float, cookie_id: Optional[int] = None,
              skip_align: bool = False) -> bool:
        with self._lock:
            return self._start_locked(x_mm, y_mm, cookie_id, skip_align)

    def _start_locked(self, x_mm: float, y_mm: float, cookie_id: Optional[int] = None,
                      skip_align: bool = False) -> bool:
        if self.is_busy():
            return False
        self._step_cmd_id = None
        self.last_result = None
        self.target = (x_mm, y_mm)
        self.last_target = (x_mm, y_mm)              # остаётся и после конца цикла — кто что брал
        self.target_id = cookie_id
        self._last_change = time.time()

        if self.cfg.align_before_pick and self.aligner is not None and not skip_align:
            # сначала подлёт, потом камера платформы поправит XY, и только тогда цикл
            self._move(x_mm, y_mm, self.cfg.z_approach)
            self._align_result = None
            self._go(self.WAIT_APPROACH_ALIGN)
            return True

        return self._launch_cycle(x_mm, y_mm)

    def _launch_cycle(self, x_mm: float, y_mm: float) -> bool:
        if self.cfg.firmware_cycle:
            self._cmd_id = self.link.pick(
                x=x_mm, y=y_mm,
                z_pick=self.cfg.z_pick, z_safe=self.cfg.z_approach,
                drop_x=self.cfg.drop_x, drop_y=self.cfg.drop_y,
                drop_z=self.cfg.drop_z, use_vacuum=self.cfg.use_vacuum,
            )
            if self._cmd_id is None:
                self.state = self.IDLE
                return False
            self._go(self.WAIT_FIRMWARE)
            return True

        st = self.link.state
        if st.synced and st.z > self.cfg.z_approach + 2:
            # платформа ниже высоты переезда (присоска у печенья) — сначала строго вверх, вбок — только наверху
            self._move(st.x, st.y, self.cfg.z_approach)
            self._go(self.WAIT_RISE)
            return True
        self._move(x_mm, y_mm, self.cfg.z_approach)
        self._go(self.WAIT_APPROACH)
        return True

    def _grab(self, close: bool) -> None:
        if self.cfg.use_vacuum:
            self.link.vacuum(close)
        else:
            self.link.grip(close=close)

    def _go(self, state: str) -> None:
        self.state = state
        self._last_change = time.time()

    def tick(self) -> Optional[str]:
        """
        Двигает автомат вперёд, когда робот свободен. Зовётся из фонового тикера
        приложения (всегда, пока цикл идёт) и из авто-режима. Потокобезопасно.
        Возвращает текст для лога, если цикл прервался.
        """
        if self.state == self.IDLE:
            return None
        with self._lock:
            return self._tick_locked()

    def _tick_locked(self) -> Optional[str]:
        if self.state == self.IDLE:
            return None

        # Страховка от зависания: ответ мог потеряться, плату могло сбросить,
        # а старая прошивка v2.0 вообще не знает команды pick.
        if time.time() - self._last_change > self.cfg.cycle_timeout_s:
            stuck = self.state
            self._fail(f"таймаут на шаге {stuck}")
            return (f"[PICK] Таймаут {self.cfg.cycle_timeout_s:.0f} с на шаге "
                    f"{stuck} — цикл прерван. Если прошивка старая (v2.0), "
                    f"она не знает команду pick: прошей v3.0 или сними галочку "
                    f"«Цикл захвата на стороне Arduino».")

        if self.state == self.WAIT_FIRMWARE:
            # прошивка сама отрабатывает цикл; ждём done по id — или ошибку по нему
            if not self.link.is_pending(self._cmd_id):
                res = self.link.result(self._cmd_id)
                if res:                                  # ошибка платы (PICK_UNREACHABLE, упор, перезагрузка…)
                    cid = self.target_id
                    self._fail(res)
                    return f"[PICK] ID={cid}: плата отвергла цикл — {res}"
                self._finish()
            return None

        if self.state == self.ALIGNING:
            if self._align_result is None:
                return None
            res = self._align_result
            self._align_result = None
            if res is False:                     # печенья не видно — берём как есть
                msg = "[PICK] Доводка не удалась, захват из расчётной точки"
            else:
                self.target = (res[0], res[1])
                msg = None
            x, y = self.target
            if not self._launch_cycle(x, y):
                self.abort()
                return "[PICK] Команда цикла не ушла после доводки"
            return msg

        if not self.link.ready.is_set():
            return None
        # «ready» взводит любой ответ платы, и config_ok на смену защиты пола тоже — цикл решал, что спуск
        # закончен, и слал следующие ходы в очередь: подъём начинался сразу по касании, без выдержки (2026-10-08).
        # Шаг закончен, только когда завершился его собственный ход
        if self._step_cmd_id is not None and self.link.is_pending(self._step_cmd_id):
            return None
        if self._dwell_until and time.time() < self._dwell_until:
            return None                              # выдержка после захвата/отпускания
        self._dwell_until = 0.0
        if self._step_cmd_id is not None:
            res = self.link.result(self._step_cmd_id)
            if res:                                      # плата отвергла ход / упор / перезагрузка / обрыв
                cid = self.target_id
                self._fail(res)
                return f"[PICK] ID={cid}: цикл прерван — {res}"
        if not self.link.state.synced:
            cid = self.target_id
            self._fail("синхронизация потеряна")
            return f"[PICK] ID={cid}: цикл прерван — синхронизация потеряна"

        x, y = self.target or (0.0, 0.0)
        cfg = self.cfg

        if self.state == self.WAIT_APPROACH_ALIGN:
            self._go(self.ALIGNING)
            def done(result):
                self._align_result = result if result else False
            self.aligner(x, y, done)
        elif self.state == self.WAIT_APPROACH:
            if cfg.use_vacuum and cfg.vacuum_early:
                self._grab(True)                     # сосёт уже на спуске
            z_slow = cfg.z_pick - cfg.grip_slow_mm
            if self.guard is not None and cfg.grip_floor_mm is not None and z_slow > cfg.z_approach + 1:
                self._move(x, y, z_slow)             # быстро — до начала медленного участка, защита обычная
                self._go(self.WAIT_PRELOWER)
            else:
                self._move(x, y, cfg.z_pick)
                self._go(self.WAIT_LOWER)
        elif self.state == self.WAIT_RISE:
            self._move(x, y, cfg.z_approach)
            self._go(self.WAIT_APPROACH)
        elif self.state == self.WAIT_PRELOWER:
            self._set_guard(True)                    # медленно и с низкой защитой — последние мм до печенья
            self._move(x, y, cfg.z_pick)
            self._go(self.WAIT_LOWER)
        elif self.state == self.WAIT_LOWER:
            if not (cfg.use_vacuum and cfg.vacuum_early):
                self._grab(True)
            dwell = cfg.grip_dwell_s if cfg.use_vacuum else self.GRIP_DWELL_S
            self._dwell_until = time.time() + dwell  # дать захвату сомкнуться / вакууму набраться
            self._go(self.WAIT_GRIP)
        elif self.state == self.WAIT_GRIP:
            if self.guard_low:
                self._move(x, y, cfg.z_pick - cfg.grip_slow_mm)   # медленно отрываем печенье
                self._go(self.WAIT_UNLOWER)
            else:
                self._move(x, y, cfg.z_approach)
                self._go(self.WAIT_LIFT)
        elif self.state == self.WAIT_UNLOWER:
            self._set_guard(False)
            self._move(x, y, cfg.z_approach)
            self._go(self.WAIT_LIFT)
        elif self.state == self.WAIT_LIFT:
            self._move(cfg.drop_x, cfg.drop_y, cfg.z_approach)
            self._go(self.WAIT_DROP_DOWN if cfg.drop_z is not None else self.WAIT_DROP)
        elif self.state == self.WAIT_DROP_DOWN:
            self._move(cfg.drop_x, cfg.drop_y, float(cfg.drop_z))       # как в прошивке: опуститься в точке сброса
            self._go(self.WAIT_DROP)
        elif self.state == self.WAIT_DROP:
            self._grab(False)
            self._dwell_until = time.time() + self.GRIP_DWELL_S
            self._go(self.WAIT_DROP_UP if cfg.drop_z is not None else self.WAIT_RELEASE)
        elif self.state == self.WAIT_DROP_UP:
            self._move(cfg.drop_x, cfg.drop_y, cfg.z_approach)
            self._go(self.WAIT_RELEASE)
        elif self.state == self.WAIT_RELEASE:
            self._finish()
        return None

    def _set_guard(self, low: bool) -> None:
        if low == self.guard_low or self.guard is None:
            return
        self.guard_low = low
        try:
            self.guard(low)
        except Exception:
            pass

    def _finish(self) -> None:
        self._set_guard(False)
        cid = self.target_id
        self.state = self.IDLE
        self.target = None
        self.target_id = None
        self._cmd_id = None
        self._dwell_until = 0.0
        self.cycles_done += 1
        self.last_result = ""
        if self.on_finish:
            try: self.on_finish(cid, True, "")
            except Exception: pass

    def _fail(self, error: str) -> None:
        self._set_guard(False)                        # упор/обрыв на медленном участке — защиту вернуть
        cid = self.target_id
        self.state = self.IDLE
        self.target = None
        self.target_id = None
        self._cmd_id = None
        self._dwell_until = 0.0
        self.cycles_failed += 1
        self.last_result = error
        if self.on_finish:
            try: self.on_finish(cid, False, error)
            except Exception: pass

    def abort(self, why: str = "прервано") -> None:
        with self._lock:
            if self.state == self.IDLE:
                return
            self._set_guard(False)
            cid = self.target_id
            self.state = self.IDLE
            self.target = None
            self.target_id = None
            self._cmd_id = None
            self._step_cmd_id = None
            self._dwell_until = 0.0
            self.last_result = why
            if self.on_finish:
                try: self.on_finish(cid, False, why)
                except Exception: pass


@dataclass
class AutoConfig:
    """Политика автоматического режима."""
    mode: str = "off"              # off | move | pick
    xy_limit_mm: float = 300.0     # мягкий предел для авто-режима (коробка прошивки: ±350)
    min_conf: float = 0.50
    cooldown_s: float = 0.4        # пауза между командами в режиме move
    skip_picked: bool = True       # не хватать одно и то же печенье дважды
    max_speed_mm_s: float = 0.0    # 0 = не фильтровать по скорости
    check_kinematics: bool = True  # отсеивать точки, недостижимые по IK
    max_tries: int = 2             # столько попыток на одно место — дальше авто-режим его пропускает


class AutoController:
    """
    Решает, какое печенье отдать роботу и какой командой.

    Один и тот же объект используют и GUI, и camera_to_arduino.py,
    поэтому «автомат» в обоих местах ведёт себя одинаково.
    """

    def __init__(self, link: DeltaLink, picker: PickMachine,
                 config: Optional[AutoConfig] = None):
        self.link = link
        self.picker = picker
        self.cfg = config or AutoConfig()
        # Та же кинематика, что в прошивке: позволяет отсеять недостижимую
        # точку ещё до отправки, вместо ошибки ANGLE_OUT_OF_RANGE от Arduino.
        self.kinematics = DeltaKinematics()
        self.picked_ids: set[int] = set()
        self.sent_count = 0
        self._last_sent = 0.0
        self.in_flight_id: Optional[int] = None
        self.last_message: str = ""
        self.hold = None                             # hold() → True: робот занят операцией — новых ходов не начинать
        # места, куда уже ездили брать: [(x, y, попыток)] — печенье, что не берётся, не мучаем больше max_tries раз
        self.tried: list = []

    def reset(self) -> None:
        self.picked_ids.clear()
        self.sent_count = 0
        self.in_flight_id = None
        self.tried = []

    TRY_RADIUS_MM = 20.0                             # то же место: печенье с прошлой попытки (A ±3 мм)

    def tries_at(self, x: float, y: float) -> int:
        return sum(n for tx, ty, n in self.tried if (tx - x) ** 2 + (ty - y) ** 2 <= self.TRY_RADIUS_MM ** 2)

    def note_try(self, x: float, y: float) -> None:
        for i, (tx, ty, n) in enumerate(self.tried):
            if (tx - x) ** 2 + (ty - y) ** 2 <= self.TRY_RADIUS_MM ** 2:
                self.tried[i] = (x, y, n + 1)
                return
        self.tried.append((x, y, 1))

    def in_workspace(self, x_mm: float, y_mm: float, z_mm: Optional[float] = None) -> bool:
        self.kinematics.update_limits(self.link.state)   # лимиты могли поменять на ходу
        lim = self.cfg.xy_limit_mm
        if abs(x_mm) > lim or abs(y_mm) > lim:
            return False
        if not self.cfg.check_kinematics:
            return True
        z = self.picker.cfg.z_approach if z_mm is None else z_mm
        if not self.kinematics.is_reachable(x_mm, y_mm, z):
            return False
        if self.cfg.mode == "pick":
            return self.kinematics.is_reachable(x_mm, y_mm, self.picker.cfg.z_pick)
        return True

    def choose(self, detections) -> Optional[object]:
        """Ближайшее к платформе печенье в рабочей зоне (уверенность — порогом): меньше переездов.
        Место, где печенье не взялось max_tries раз, пропускаем — авто-режим не крутится на одном."""
        candidates = []
        for d in detections:
            if d.conf < self.cfg.min_conf:
                continue
            if not self.in_workspace(d.x_mm, d.y_mm):
                continue
            if self.cfg.max_speed_mm_s and d.speed > self.cfg.max_speed_mm_s:
                continue
            if self.cfg.mode == "pick" and self.cfg.skip_picked and d.id in self.picked_ids:
                continue
            if d.id == getattr(self, "in_flight_id", None):
                continue
            if self.cfg.mode == "pick" and self.tries_at(d.x_mm, d.y_mm) >= self.cfg.max_tries:
                continue
            candidates.append(d)
        if not candidates:
            return None
        st = self.link.state
        return min(candidates, key=lambda d: (d.x_mm - st.x) ** 2 + (d.y_mm - st.y) ** 2)

    def process(self, detections) -> Optional[str]:
        """
        Один шаг автомата. Возвращает строку для лога, если что-то отправлено.
        """
        problem = self.picker.tick()                 # активный цикл обслуживаем всегда, не только в авто-режиме
        if problem:
            self.last_message = problem
            return problem

        if self.cfg.mode == "off" or not self.link.connected:
            return None
        if not self.link.state.synced:
            return None
        if self.hold is not None and self.hold():
            return None
        if not detections:
            return None

        if self.cfg.mode == "pick":
            if self.picker.is_busy() or not self.link.ready.is_set():
                return None
            target = self.choose(detections)
            if target is None:
                return None
            if not self.picker.start(target.x_mm, target.y_mm, target.id):
                return None
            self.note_try(target.x_mm, target.y_mm)
            self.in_flight_id = target.id               # в picked_ids попадёт по подтверждённому результату (on_finish)
            self.sent_count += 1
            msg = (f"[PICK] ID={target.id}  ({target.x_mm:+.1f}, {target.y_mm:+.1f}) мм  "
                   f"conf={target.conf:.2f}")
            self.last_message = msg
            return msg

        # режим move: едем к лучшей детекции, но не чаще cooldown
        if not self.link.ready.is_set():
            return None
        now = time.time()
        if now - self._last_sent < self.cfg.cooldown_s:
            return None
        target = self.choose(detections)
        if target is None:
            return None
        if self.picker.mover:
            self.picker.mover(target.x_mm, target.y_mm, self.picker.cfg.z_approach)
        else:
            self.link.move(target.x_mm, target.y_mm, self.picker.cfg.z_approach)
        self._last_sent = now
        self.sent_count += 1
        msg = (f"[MOVE] → ({target.x_mm:+.1f}, {target.y_mm:+.1f}, "
               f"{self.picker.cfg.z_approach:.0f}) мм  ID={target.id}  conf={target.conf:.2f}")
        self.last_message = msg
        return msg
