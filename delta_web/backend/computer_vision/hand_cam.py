"""
hand_cam.py — вторая камера на платформе робота: доводка перед спуском.

Верхняя камера находит печенье и приводит платформу примерно над ним, но
люфт тяг и погрешность привязки дают несколько мм. Камера на платформе
смотрит прямо вниз: смещение печенья от точки инструмента в кадре — это и
есть остаток промаха. Пересчитываем его в мм и подвигаем платформу.

Печенье здесь не ищется нейросетью (вблизи оно занимает полкадра, модель
на такое не училась) — берётся цветом: печенье рыжее, фон светлый.

Калибровка мм/px делается автоматически: робот сдвигается на известные
±D мм по X и по Y, печенье в кадре уезжает — из этого получаем матрицу
«px → мм робота» (масштаб, поворот и зеркало сразу). Масштаб зависит от
высоты, поэтому запоминаем и Z, на которой калибровались.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class HandCal:
    mm_per_px: list[list[float]] = field(default_factory=lambda: [[0.0, 0.0], [0.0, 0.0]])
    tool_px: list[float] = field(default_factory=lambda: [0.0, 0.0])   # точка инструмента в кадре
    z_cal: float = 0.0
    ok: bool = False

    def offset_mm(self, cx: float, cy: float) -> tuple[float, float]:
        m = self.mm_per_px
        dx_px, dy_px = cx - self.tool_px[0], cy - self.tool_px[1]
        return (m[0][0] * dx_px + m[0][1] * dy_px,
                m[1][0] * dx_px + m[1][1] * dy_px)

    def describe(self) -> dict:
        m = self.mm_per_px
        det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
        scale = math.sqrt(abs(det)) if self.ok else 0.0
        return {"ok": self.ok, "z_cal": round(self.z_cal, 1),
                "mm_per_px": round(scale, 4), "px_per_mm": round(1 / scale, 2) if scale else 0.0,
                "angle_deg": round(math.degrees(math.atan2(m[1][0], m[0][0])), 1) if self.ok else 0.0,
                "mirrored": det < 0, "tool_px": [round(v, 1) for v in self.tool_px]}

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.__dict__, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "HandCal":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(**{k: data[k] for k in ("mm_per_px", "tool_px", "z_cal", "ok") if k in data})
        except Exception:
            return cls()


class HandCam:
    """Камера на платформе. Открывается по требованию, кадры — по запросу."""

    # Печенье ищется относительно фона, а не по абсолютному цвету: баланс белого
    # у камеры плавает (кадр бывает жёлтым или синим), поэтому берём медиану
    # кадра как «фон» и ищем плотное пятно, которое темнее фона и отличается
    # от него по цветности (Lab). Щётка и тени отсекаются яркостью и формой.
    DIFF_MIN = 28                 # расстояние от фона в Lab (L, 2a, 2b)
    DARKER_MIN = 15               # печенье темнее фона хотя бы на столько (L)
    L_FLOOR = 55                  # чернее — щётка, тень, кабель
    MIN_AREA_FRAC = 0.015         # меньше 1.5 % кадра — мусор
    MIN_SOLIDITY = 0.75           # щётка/тени рваные, печенье — плотный прямоугольник
    ASPECT = (0.45, 2.2)          # стороны прямоугольника печенья
    EDGE_PX = 3
    YOLO_IMGSZ = 640              # cookie_all на камере платформы: при 320 находит ~65 %, при 640 ~95 %

    def __init__(self, cal_path: Path):
        self.cal_path = cal_path
        self.cal = HandCal.load(cal_path)
        self.index: Optional[int] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.lock = threading.Lock()
        self.error: Optional[str] = None
        self.last: Optional[dict] = None        # последний разбор кадра
        self._last_jpeg: Optional[bytes] = None
        self._last_grab = 0.0
        self.busy: Optional[str] = None         # "cal" | "align" | None
        self.frame_w = 0
        self.frame_h = 0
        # детектор: "color" — пятно по цвету (OpenCV); "yolo" — нейросеть из models/;
        # "auto" — сначала YOLO, если она ничего не нашла, то цвет
        self.detector = "color"
        self.yolo = None
        self.yolo_name: Optional[str] = None
        self.yolo_path: Optional[str] = None
        self.yolo_conf = 0.25
        self.yolo_device = "cpu"
        self.yolo_error: Optional[str] = None
        self._yolo_lock = threading.Lock()

    # ------------------------------------------------------------ камера
    def start(self, index: int) -> None:
        with self.lock:
            self._close()
            cap = cv2.VideoCapture(int(index))
            if not cap.isOpened():
                cap.release()
                self.error = f"камера {index} не открылась"
                raise RuntimeError(self.error)
            for _ in range(5):                  # прогрев автоэкспозиции
                cap.read()
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                self.error = f"камера {index} не отдаёт кадры"
                raise RuntimeError(self.error)
            self.cap = cap
            self.index = int(index)
            self.frame_h, self.frame_w = frame.shape[:2]
            if not self.cal.tool_px or self.cal.tool_px == [0.0, 0.0]:
                self.cal.tool_px = [self.frame_w / 2, self.frame_h / 2]
            self.error = None
        # живой поток для пульта: кадр + разбор ~8 раз в секунду
        self._live_stop = threading.Event()
        self._live = threading.Thread(target=self._live_loop, daemon=True, name="hand-live")
        self._live.start()

    LIVE_PERIOD = 0.12

    def _live_loop(self) -> None:
        stop = self._live_stop
        while not stop.is_set() and self.cap is not None:
            t0 = time.time()
            if self.busy is None:               # во время калибровки/доводки кадры берёт сама процедура
                try:
                    self.analyze()
                except Exception as exc:
                    self.error = str(exc)
            dt = self.LIVE_PERIOD - (time.time() - t0)
            if dt > 0:
                stop.wait(dt)

    def _close(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = None
        self.index = None

    def stop(self) -> None:
        live = getattr(self, "_live_stop", None)
        if live is not None:
            live.set()
        with self.lock:
            self._close()
            self.last = None
            self._last_jpeg = None

    @property
    def on(self) -> bool:
        return self.cap is not None

    def grab(self, flush: int = 3) -> Optional[np.ndarray]:
        """Свежий кадр: сбрасываем буфер драйвера, чтобы не получить старый."""
        with self.lock:
            if self.cap is None:
                return None
            frame = None
            for _ in range(max(1, flush)):
                ok, f = self.cap.read()
                if ok and f is not None:
                    frame = f
            return frame

    # ------------------------------------------------------------ детектор
    def set_detector(self, mode: str, model_name: Optional[str] = None, model_path: Optional[str] = None,
                     conf: Optional[float] = None, device: str = "auto") -> None:
        if mode not in ("color", "yolo", "auto"):
            raise ValueError("детектор: color | yolo | auto")
        if conf is not None:
            self.yolo_conf = max(0.01, min(0.95, float(conf)))
        if mode in ("yolo", "auto") and model_path and model_path != self.yolo_path:
            with self._yolo_lock:
                try:
                    from ultralytics import YOLO
                    from .compute_device import resolve, INFER_LOCK
                    dev, _label, _warn = resolve(device)
                    with INFER_LOCK:
                        model = YOLO(model_path)
                        model.predict(np.zeros((self.YOLO_IMGSZ, self.YOLO_IMGSZ, 3), np.uint8), imgsz=self.YOLO_IMGSZ,
                                      verbose=False, device=dev)   # прогрев здесь, под замком
                    self.yolo, self.yolo_name, self.yolo_path, self.yolo_device = model, model_name, model_path, dev
                    self.yolo_error = None
                except Exception as exc:
                    self.yolo = None; self.yolo_name = None; self.yolo_path = None
                    self.yolo_error = str(exc)
                    raise
        self.detector = mode

    def _find_yolo(self, frame: np.ndarray) -> Optional[dict]:
        """Нейросеть: берём бокс с наибольшей уверенностью."""
        if self.yolo is None:
            return None
        h, w = frame.shape[:2]
        from .compute_device import INFER_LOCK
        with self._yolo_lock, INFER_LOCK:
            res = self.yolo.predict(frame, imgsz=self.YOLO_IMGSZ, conf=self.yolo_conf, verbose=False, device=self.yolo_device)[0]
        best = None
        for b in res.boxes:
            c = float(b.conf[0])
            if best is None or c > best[0]:
                best = (c, [float(v) for v in b.xyxy[0].tolist()])
        if best is None:
            return None
        c, (x1, y1, x2, y2) = best
        x, y, bw, bh = int(x1), int(y1), int(x2 - x1), int(y2 - y1)
        cut = x <= self.EDGE_PX or y <= self.EDGE_PX or x + bw >= w - self.EDGE_PX or y + bh >= h - self.EDGE_PX
        return {"cx": round((x1 + x2) / 2, 1), "cy": round((y1 + y2) / 2, 1), "area_frac": round(bw * bh / (w * h), 3),
                "bbox": [x, y, bw, bh], "cut": bool(cut), "conf": round(c, 2), "det": "yolo"}

    # ------------------------------------------------------------ печенье
    def find_cookie(self, frame: np.ndarray) -> Optional[dict]:
        if self.detector in ("yolo", "auto"):
            info = self._find_yolo(frame)
            if info is not None or self.detector == "yolo":
                return info
        info = self._find_color(frame)
        if info is not None:
            info["det"] = "color"
        return info

    def _find_color(self, frame: np.ndarray) -> Optional[dict]:
        h, w = frame.shape[:2]
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.int32)
        L, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
        Lbg, abg, bbg = (int(np.median(L)), int(np.median(a)), int(np.median(b)))
        diff = np.sqrt((L - Lbg) ** 2 + (2 * (a - abg)) ** 2 + (2 * (b - bbg)) ** 2)
        mask = ((diff > self.DIFF_MIN) & (L < Lbg - self.DARKER_MIN) & (L > self.L_FLOOR)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in cnts:
            area = cv2.contourArea(c)
            if area < self.MIN_AREA_FRAC * w * h:
                continue
            hull = cv2.contourArea(cv2.convexHull(c))
            if hull <= 0 or area / hull < self.MIN_SOLIDITY:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            x, y, bw, bh = cv2.boundingRect(c)
            cut = x <= self.EDGE_PX or y <= self.EDGE_PX or x + bw >= w - self.EDGE_PX or y + bh >= h - self.EDGE_PX
            if rw > 0 and rh > 0 and not cut:          # обрезанное краем может быть любой формы
                asp = max(rw, rh) / min(rw, rh)
                if not (1 / self.ASPECT[1] <= asp <= self.ASPECT[1]):
                    continue
            if best is None or area > best[0]:
                best = (area, c, (x, y, bw, bh), cut)
        if best is None:
            return None
        area, c, (x, y, bw, bh), cut = best
        m = cv2.moments(c)
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        return {"cx": round(cx, 1), "cy": round(cy, 1), "area_frac": round(area / (w * h), 3),
                "bbox": [x, y, bw, bh], "cut": bool(cut), "bg_L": Lbg}

    def analyze(self, frame: Optional[np.ndarray] = None) -> Optional[dict]:
        """Кадр → где печенье, и на сколько мм его центр ушёл от инструмента."""
        if frame is None:
            frame = self.grab()
        if frame is None:
            return None
        info = self.find_cookie(frame)
        out = {"t": time.time(), "found": info is not None}
        if info:
            out.update(info)
            if self.cal.ok:
                dx, dy = self.cal.offset_mm(info["cx"], info["cy"])
                out["dx_mm"], out["dy_mm"] = round(dx, 1), round(dy, 1)
        self.last = out
        self._last_jpeg = self._annotate(frame, out)
        self._last_grab = time.time()
        return out

    def analyze_retry(self, tries: int = 3, pause: float = 0.15) -> Optional[dict]:
        """Разбор с повторами: один кадр может быть смазан или снят на ходу."""
        out = None
        for _ in range(max(1, tries)):
            out = self.analyze()
            if out and out.get("found"):
                return out
            time.sleep(pause)
        return out

    def analyze_stable(self, settle: float = 1.2, tol_px: float = 4.0, max_frames: int = 10) -> Optional[dict]:
        """
        Разбор после движения: платформа на люфтах ещё качается, а кадр бывает
        смазан. Ждём settle, затем берём кадры, пока два подряд не дадут один
        и тот же центр (в пределах tol_px).
        """
        time.sleep(settle)
        prev = None; last = None
        for _ in range(max_frames):
            out = self.analyze(); last = out
            if out and out.get("found"):
                if prev and abs(out["cx"] - prev["cx"]) <= tol_px and abs(out["cy"] - prev["cy"]) <= tol_px:
                    return out
                prev = out
            else:
                prev = None
            time.sleep(0.15)
        return last

    def _annotate(self, frame: np.ndarray, info: dict) -> bytes:
        img = frame.copy()
        tx, ty = int(self.cal.tool_px[0]), int(self.cal.tool_px[1])
        cv2.drawMarker(img, (tx, ty), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)
        if info.get("found"):
            x, y, w, h = info["bbox"]
            color = (0, 200, 255) if info.get("cut") else (0, 220, 120)
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            cv2.circle(img, (int(info["cx"]), int(info["cy"])), 6, color, -1)
            cv2.line(img, (tx, ty), (int(info["cx"]), int(info["cy"])), color, 1)
            label = (f"{info['dx_mm']:+.1f} / {info['dy_mm']:+.1f} mm" if "dx_mm" in info
                     else "no calibration")
            label = (f"[{info.get('det', 'color')}" + (f" {info['conf']:.2f}" if info.get("conf") else "") + "] ") + label
            if info.get("cut"):
                label += "  (cut by frame edge)"
            cv2.putText(img, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        else:
            cv2.putText(img, "cookie not found", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 80, 255), 2, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else b""

    def latest_jpeg(self) -> Optional[bytes]:
        """Последний размеченный кадр для пульта (обновляет фоновый поток)."""
        if self.cap is None:
            return None
        if self._last_jpeg is None:
            try:
                self.analyze()
            except Exception:
                return None
        return self._last_jpeg

    # ------------------------------------------------------------ калибровка
    def calibrate(self, move_rel, step_mm: float, z_now: float) -> dict:
        """
        Робот сдвигается на ±step по X и по Y (move_rel(dx, dy) ждёт остановку),
        печенье в кадре уезжает в обратную сторону. Отсюда матрица px→мм.
        """
        base = self.analyze_stable(settle=0.3)
        if not base or not base["found"]:
            raise RuntimeError("Печенье не видно в кадре камеры платформы")
        shifts = {}
        for axis, (dx, dy) in (("x", (step_mm, 0.0)), ("y", (0.0, step_mm))):
            move_rel(dx, dy)
            a = self.analyze_stable()
            move_rel(-dx, -dy)
            b = self.analyze_stable()
            if not a or not a["found"] or not b or not b["found"]:
                raise RuntimeError(f"Печенье пропало из кадра при сдвиге по {axis.upper()}")
            # px-сдвиг печенья при движении робота на +step (среднее «туда» и «обратно»)
            shifts[axis] = ((a["cx"] - base["cx"]) - (b["cx"] - a["cx"])) / 2, \
                           ((a["cy"] - base["cy"]) - (b["cy"] - a["cy"])) / 2
            base = b
        # A: мм робота → px печенья (печенье уезжает в минус, когда робот едет в плюс)
        A = np.array([[shifts["x"][0], shifts["y"][0]],
                      [shifts["x"][1], shifts["y"][1]]], float) / step_mm
        if abs(np.linalg.det(A)) < 1e-6:
            raise RuntimeError("Сдвиги в кадре слишком малы — увеличь шаг калибровки")
        # смещение печенья от инструмента в px → на сколько мм подвинуть робота = −A⁻¹·px
        mm_per_px = -np.linalg.inv(A)
        self.cal.mm_per_px = mm_per_px.round(6).tolist()
        self.cal.z_cal = float(z_now)
        self.cal.ok = True
        try:
            self.cal.save(self.cal_path)
        except Exception:
            pass
        return self.cal.describe()

    def set_tool_px(self, x: float, y: float) -> None:
        self.cal.tool_px = [float(x), float(y)]
        try:
            self.cal.save(self.cal_path)
        except Exception:
            pass
