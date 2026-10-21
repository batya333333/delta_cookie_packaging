"""
pose_keeper.py — где робот на самом деле. Решение по измерениям, без «объявленных» точек.

Три независимых источника:
    энкодеры  — углы плеч → прямая задача. Точнее всех (доли мм), но верны, только пока цела
                опора «счёт энкодера ↔ угол плеча»: её переживают упор, СТОП, raw-ход, сдвиг рукой;
                ломают неверный SetPos (он обнуляет энкодеры в объявленной точке), перезапуск драйверов
                и смена геометрии/редуктора;
    камера A  — метки платформы → X/Y (±2–3 мм над коробкой, по краям хуже). Высоту меток камера
                чувствует по их расстановке в кадре: метки решаются на нескольких высотах (по энкодерам,
                пол и крышка под дальномером), и где невязка заметно меньше — там они и есть;
    дальномер — просвет под углом платформы → Z. Под ним пол или крышка коробки, у края — смесь,
                а над лотком у точки сброса — ни то ни другое.

Энкодеры заменяем камерой с дальномером, только когда ОБА против энкодеров. Остальные расхождения —
позу не трогаем (или просим мини-калибровку: платформу в кадр камеры A).
Здесь только арифметика решения: потоки, связь с платой и камеры — в app.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

TOL_XY = 10.0        # камера A против энкодеров, мм: камера ±2,4 над коробкой + платформа ±2 по меткам
TOL_Z = 20.0         # дальномер против позы, мм
TOL_XY_KEPT = 25.0   # камера против опоры из памяти платы (+ дальномер за неё), мм: низко над коробкой и у краёв
                     # метки платформы решаются вне высот калибровки — 12 мм ошибки (2026-10-08), а сбитая
                     # опора даёт десятки и сотни мм
CAM_RMS_MAX = 6.0    # невязка меток, px (0,8 мм/px): больше — меткам не верим
CAM_H_TOL = 30.0     # высота меток из их расстановки (≥ 3 метки) против проверяемой, мм
CAM_H_GAP = 1.5      # px: на «чужой» высоте невязка больше хотя бы на столько — камера высоту различает
CAM_H_DISTINCT = 15.0  # мм: высоты-кандидаты ближе этого камера не различает — это одна гипотеза


@dataclass
class Cam:
    """Метки камеры A. by_h: высота меток над полом → (невязка px, x, y); h_free — высота из самих меток
    (их размера и расстановки в кадре), None — не определилась."""
    n: int
    by_h: dict
    h_free: Optional[float] = None

    @property
    def best(self) -> tuple:                   # (h, rms, x, y) с наименьшей невязкой
        h = min(self.by_h, key=lambda k: self.by_h[k][0])
        r, x, y = self.by_h[h]
        return h, r, x, y

    def ok(self) -> bool:
        # одна метка годится, если её сторона в кадре дала высоту (h_free): X/Y по центру, высота по размеру
        return (self.n >= 2 or self.h_free is not None) and self.best[1] <= CAM_RMS_MAX

    def at(self, h: float) -> Optional[tuple]:
        """(rms, x, y) на высоте-кандидате h (±1 мм), None — на ней не решали."""
        for k, v in self.by_h.items():
            if abs(k - h) < 1.0:
                return v
        return None

    def height_says(self, h: float) -> Optional[bool]:
        """Метки на высоте h? True/False — камера уверена, None — не различает (или не решали)."""
        if self.h_free is not None:
            return abs(self.h_free - h) <= CAM_H_TOL
        mine = self.at(h)
        if mine is None:
            return None
        others = [v[0] for k, v in self.by_h.items() if abs(k - h) > CAM_H_DISTINCT]
        if not others:
            return None
        if any(o <= mine[0] - CAM_H_GAP for o in others):
            return False                           # на другой высоте метки сходятся заметно лучше
        if mine[0] <= CAM_RMS_MAX and all(o >= mine[0] + CAM_H_GAP for o in others):
            return True
        return None


@dataclass
class Measures:
    floor: float                               # уровень пола (Z пола в системе платы)
    box_h: float                               # высота коробки под роботом
    enc: Optional[tuple] = None                # (x, y, z) по энкодерам
    enc_trusted: bool = False                  # опора энкодеров не ломалась с последней проверенной позы
    enc_kept: bool = False                     # 3.8: плата при загрузке сохранила опору ("ref":"kept"), не проверено
    tof: Optional[float] = None                # просвет по дальномеру, мм
    cam: Optional[Cam] = None                  # метки камеры A
    board: Optional[tuple] = None              # (x, y, z), где плата думает, что она (если синхронизирована)


@dataclass
class Decision:
    pose: Optional[tuple]                      # (x, y, z) или None — просить мини-калибровку
    src: str                                   # "энкодеры" | "камера A + дальномер" | ""
    checks: list = field(default_factory=list) # что с чем сверили — в журнал
    why: str = ""                              # почему не приняли / что насторожило
    keep: bool = False                         # поза платы и так верна — ничего не трогать
    tof_odd: bool = False                      # поза принята, хотя дальномер с ней не сходится


def tof_unders(tof: Optional[float], floor: float, z: float, box_h: float, tol: float = TOL_Z) -> list:
    """Что может быть под дальномером при позе z: [0] — пол, [box_h] — крышка; пусто — не сходится."""
    if tof is None:
        return []
    return [u for u in (0.0, box_h) if abs((floor - z - u) - tof) <= tol]


def decide(m: Measures) -> Decision:
    d = Decision(None, "")
    cam_ok = m.cam is not None and m.cam.ok()
    if m.cam is not None and not cam_ok:
        d.checks.append(f"метки камеры A ненадёжны (меток {m.cam.n}, невязка {m.cam.best[1]:.1f} px)")

    if m.enc is not None:
        ex, ey, ez = m.enc
        h_enc = m.floor - ez
        tof_fit = tof_unders(m.tof, m.floor, ez, m.box_h)
        tof_says = None if m.tof is None else bool(tof_fit)
        if m.tof is not None:
            d.checks.append(f"дальномер {m.tof:.0f} мм: {'сходится' if tof_fit else 'НЕ сходится'} с Z энкодеров {ez:.0f}"
                            + (f" ({'крышка' if tof_fit[0] else 'пол'})" if tof_fit else ""))
        cam_says = cam_h_says = None
        dxy = None
        if cam_ok:
            here = m.cam.at(h_enc)
            cx, cy = (here[1], here[2]) if here and here[0] <= CAM_RMS_MAX else m.cam.best[2:]
            dxy = math.hypot(cx - ex, cy - ey)
            cam_says = dxy <= TOL_XY
            cam_h_says = m.cam.height_says(h_enc)
            d.checks.append(f"камера A ({cx:+.0f}, {cy:+.0f}) от энкодеров {dxy:.1f} мм "
                            f"({'сходится' if cam_says else 'НЕ сходится'}); высота меток: "
                            + {True: "та же", False: "ДРУГАЯ", None: "не различить"}[cam_h_says])
        pose = (ex, ey, ez)
        if cam_says and cam_h_says is not False and tof_says is not False:
            d.pose, d.src = pose, "энкодеры"
        elif cam_says and cam_h_says and tof_says is False:
            # XY и высоту меток подтвердила камера, дальномер нет: у края коробки он видит то пол, то крышку,
            # над лотком у сброса — лоток
            d.pose, d.src, d.tof_odd = pose, "энкодеры", True
            d.why = "дальномер не сходится (край коробки или что-то под датчиком) — высоту подтвердили метки"
        elif cam_says and cam_h_says is None and tof_says is False and m.enc_trusted:
            # XY подтвердила камера, высоту она не различает, дальномер против: опора энкодеров не ломалась —
            # сдвиг одной только высоты на все три плеча разом без сбоя опоры не бывает; дальномер, видимо, у края
            d.pose, d.src, d.tof_odd = pose, "энкодеры", True
            d.why = "дальномер не сходится (край коробки или что-то под датчиком), камера XY подтвердила — позу не меняю"
        elif tof_says and m.enc_kept and not m.enc_trusted and (not cam_ok or m.cam.n == 1 or dxy <= TOL_XY_KEPT):
            # опору плата сохранила, дальномер за энкодеры, а камера видит одну метку (низко над коробкой её
            # наполовину закрывает тяга) — одна метка такие энкодеры не перебивает; сверка в покое перепроверит,
            # когда платформа окажется там, где меток видно больше
            d.pose, d.src = pose, "энкодеры"
            d.why = ("опора энкодеров из памяти платы подтверждена дальномером"
                     + (f"; камера A расходится на {dxy:.0f} мм — здесь она точна хуже" if cam_ok and cam_says is False else ""))
        elif tof_says and m.enc_trusted:
            # опора не ломалась, дальномер за энкодеры: камера — самое слабое звено (низко над коробкой видна одна
            # метка, наполовину закрытая тягой, — и X/Y, и высота по ней уезжают; 2026-10-08: 12,7 мм)
            d.pose, d.src = pose, "энкодеры"
            if cam_ok:
                d.why = ("камера A не сходится с энкодерами (метки закрыты или камера сдвинута), а дальномер "
                         "сходится и опора энкодеров цела — позу не меняю")
            else:
                d.checks.append("метки не видны — XY по энкодерам (опора цела), Z подтвердил дальномер")
        elif cam_says is None and tof_says is None and m.enc_trusted:
            d.pose, d.src = pose, "энкодеры"
            d.checks.append("ни камеры, ни дальномера — поза только по энкодерам (опора цела)")
        if d.pose is not None:
            if m.board is not None and math.dist(m.board, d.pose) < 1.5:
                d.keep = True
            return d
        # энкодеры заменяем, только когда против них и камера, и дальномер
        cam_against = cam_ok and (cam_says is False or cam_h_says is False)
        if not (cam_against and tof_says is False):
            if cam_says is False and not m.enc_trusted:
                d.why = "камера A не сходится с энкодерами, а опора энкодеров не проверена"
            elif tof_says is False and not cam_ok:
                d.why = "энкодеры не сходятся с дальномером, а камера A не видит меток"
            elif tof_says is False:
                d.why = "энкодеры не сходятся с дальномером, а камера не различает высоту"
            elif not cam_ok:
                d.why = "камера A не видит меток платформы, а энкодерам без проверки верить нельзя"
            else:
                d.why = "датчики не сходятся между собой"
            return d

    # энкодеры молчат или против них и камера, и дальномер — камера + дальномер
    if cam_ok and m.tof is not None:
        fits = [u for u in (0.0, m.box_h) if m.cam.height_says(m.tof + u)]
        if len(fits) == 1:
            u = fits[0]
            h = m.tof + u
            here = m.cam.at(h)
            cx, cy = (here[1], here[2]) if here else m.cam.best[2:]
            z = m.floor - h
            d.pose, d.src = (cx, cy, z), "камера A + дальномер"
            d.checks.append(f"камера A ({cx:+.0f}, {cy:+.0f}), Z={z:.0f} по дальномеру "
                            f"({'крышка' if u else 'пол'} под датчиком — выбрали метки)")
            if m.enc is not None:
                d.checks.append(f"энкодеры ({m.enc[0]:+.0f}, {m.enc[1]:+.0f}, {m.enc[2]:.0f}) не подтвердились — их опора сбита")
            return d
        d.checks.append(f"метки не выбрали между полом и крышкой под дальномером ({m.tof:.0f} мм)")
    if not d.why:
        if not cam_ok and m.enc is None:
            d.why = "энкодеры не отвечают и камера A не видит меток платформы"
        elif not cam_ok:
            d.why = "камера A не видит меток платформы"
        elif m.tof is None:
            d.why = "дальномер не отвечает — высоту не взять"
        else:
            d.why = "камера не различает, пол или крышка под дальномером"
    return d


def check_declared(x: float, y: float, z: float, m: Measures, tol_xy: float = 15.0) -> list:
    """Ручной SetPos (x, y, z) против датчиков: список расхождений (пусто — можно).
    Камеру нужно решить на высотах [пол − z, просвет, просвет + коробка]: так видно и ошибку на высоту коробки."""
    bad = []
    if m.tof is not None and not tof_unders(m.tof, m.floor, z, m.box_h, tol=25.0):
        zz = [round(m.floor - m.tof - u) for u in (0.0, m.box_h)]
        bad.append(f"дальномер {m.tof:.0f} мм: Z должен быть ≈{zz[0]} (пол) или ≈{zz[1]} (крышка), а не {z:.0f}")
    if m.cam is not None and m.cam.n >= 2:
        h = m.floor - z
        if m.cam.height_says(h) is False:
            bh = m.cam.h_free if m.cam.h_free is not None else m.cam.best[0]
            bad.append(f"метки платформы на высоте ≈{bh:.0f} мм над полом (Z≈{m.floor - bh:.0f}), а не {h:.0f}")
        here = m.cam.at(h)
        if here and here[0] <= CAM_RMS_MAX:
            dxy = math.hypot(here[1] - x, here[2] - y)
            if dxy > tol_xy:
                bad.append(f"камера A видит платформу в ({here[1]:+.0f}, {here[2]:+.0f}) — {dxy:.0f} мм от ({x:+.0f}, {y:+.0f})")
    return bad
