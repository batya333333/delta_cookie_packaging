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
        self._cmd_id: Optional[int] = None
        self._last_change = 0.0

    def is_busy(self) -> bool:
        return self.state != self.IDLE

    def start(self, x_mm: float, y_mm: float, cookie_id: Optional[int] = None,
              skip_align: bool = False) -> bool:
        if self.is_busy():
            return False
        self.target = (x_mm, y_mm)
        self.target_id = cookie_id
        self._last_change = time.time()

        if self.cfg.align_before_pick and self.aligner is not None and not skip_align:
            # сначала подлёт, потом камера платформы поправит XY, и только тогда цикл
            self.link.move(x_mm, y_mm, self.cfg.z_approach)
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

        self.link.move(x_mm, y_mm, self.cfg.z_approach)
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
        Вызывается каждый кадр; двигает автомат вперёд, когда робот свободен.
        Возвращает текст для лога, если цикл прервался по таймауту.
        """
        if self.state == self.IDLE:
            return None

        # Страховка от зависания: ответ мог потеряться, плату могло сбросить,
        # а старая прошивка v2.0 вообще не знает команды pick.
        if time.time() - self._last_change > self.cfg.cycle_timeout_s:
            stuck = self.state
            self.abort()
            return (f"[PICK] Таймаут {self.cfg.cycle_timeout_s:.0f} с на шаге "
                    f"{stuck} — цикл прерван. Если прошивка старая (v2.0), "
                    f"она не знает команду pick: прошей v3.0 или сними галочку "
                    f"«Цикл захвата на стороне Arduino».")

        if self.state == self.WAIT_FIRMWARE:
            # прошивка сама отрабатывает цикл; ждём done по id
            if not self.link.is_pending(self._cmd_id):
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

        x, y = self.target or (0.0, 0.0)
        cfg = self.cfg

        if self.state == self.WAIT_APPROACH_ALIGN:
            self._go(self.ALIGNING)
            def done(result):
                self._align_result = result if result else False
            self.aligner(x, y, done)
        elif self.state == self.WAIT_APPROACH:
            self.link.move(x, y, cfg.z_pick)
            self._go(self.WAIT_LOWER)
        elif self.state == self.WAIT_LOWER:
            self._grab(True)
            self._go(self.WAIT_GRIP)
        elif self.state == self.WAIT_GRIP:
            self.link.move(x, y, cfg.z_approach)
            self._go(self.WAIT_LIFT)
        elif self.state == self.WAIT_LIFT:
            self.link.move(cfg.drop_x, cfg.drop_y, cfg.z_approach)
            self._go(self.WAIT_DROP)
        elif self.state == self.WAIT_DROP:
            self._grab(False)
            self._go(self.WAIT_RELEASE)
        elif self.state == self.WAIT_RELEASE:
            self._finish()
        return None

    def _finish(self) -> None:
        self.state = self.IDLE
        self.target = None
        self.target_id = None
        self._cmd_id = None
        self.cycles_done += 1

    def abort(self) -> None:
        self.state = self.IDLE
        self.target = None
        self._cmd_id = None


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
        self.last_message: str = ""

    def reset(self) -> None:
        self.picked_ids.clear()
        self.sent_count = 0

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
        """Лучшая по уверенности детекция внутри рабочей зоны."""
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
            candidates.append(d)
        if not candidates:
            return None
        return max(candidates, key=lambda d: d.conf)

    def process(self, detections) -> Optional[str]:
        """
        Один шаг автомата. Возвращает строку для лога, если что-то отправлено.
        """
        if self.cfg.mode == "pick":
            problem = self.picker.tick()
            if problem:
                self.last_message = problem
                return problem

        if self.cfg.mode == "off" or not self.link.connected:
            return None
        if not self.link.state.synced:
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
            self.picked_ids.add(target.id)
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
        self.link.move(target.x_mm, target.y_mm, self.picker.cfg.z_approach)
        self._last_sent = now
        self.sent_count += 1
        msg = (f"[MOVE] → ({target.x_mm:+.1f}, {target.y_mm:+.1f}, "
               f"{self.picker.cfg.z_approach:.0f}) мм  ID={target.id}  conf={target.conf:.2f}")
        self.last_message = msg
        return msg
