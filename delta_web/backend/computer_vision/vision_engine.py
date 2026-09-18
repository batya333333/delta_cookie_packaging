"""
vision_engine.py — компьютерное зрение как переиспользуемый движок.

Раньше вся логика (камера, YOLO, трекинг, px→мм, отрисовка) жила внутри
main() скрипта camera_to_arduino.py и была доступна только ему.
Теперь это класс VisionEngine: тот же самый кадр с тем же оформлением
получает и консольный скрипт, и GUI (окно "Cookie Conveyor" переехало
во вкладку «Зрение»).

Использование:
    engine = VisionEngine(VisionConfig(camera_index=0))
    engine.open()
    while True:
        vf = engine.read(hud=HudInfo(...))
        cv2.imshow("Cookie Conveyor", vf.image)
    engine.close()
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:      # ultralytics ставится отдельно: pip install ultralytics
    YOLO = None

from .compute_device import resolve as resolve_device


_THIS_DIR = Path(__file__).parent
MODELS_DIR = _THIS_DIR / "models"
DEFAULT_CALIBRATION = _THIS_DIR / "calibration.npz"

HISTORY_LENGTH = 30
MIN_POINTS_FOR_VELOCITY = 3
TRACKER_PANEL_W = 240


# ═══════════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ И ДАННЫЕ
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class VisionConfig:
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    model_size: str = "medium"          # nano | small | medium
    model_path: Optional[str] = None    # переопределяет model_size
    conf: float = 0.40
    imgsz: int = 416
    camera_height_mm: float = 400.0     # высота камеры над конвейером
    calibration_file: str = str(DEFAULT_CALIBRATION)
    device: str = "auto"                # auto | cpu | mps | cuda | mlx
    demo_mode: bool = False             # синтетический кадр без камеры и YOLO
    show_tracker_panel: bool = True


@dataclass
class Detection:
    """Одно печенье в кадре: пиксели, миллиметры робота и скорость."""
    id: int
    x_px: int
    y_px: int
    bbox: tuple[int, int, int, int]
    x_mm: float                 # мм робота (после привязки камеры)
    y_mm: float
    x_raw: float = 0.0          # мм камеры (до привязки) — для самой привязки
    y_raw: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    speed: float = 0.0
    conf: float = 0.0
    color: tuple[int, int, int] = (0, 220, 255)


@dataclass
class HudInfo:
    """Что движок рисует в правом верхнем углу — состояние робота."""
    serial_online: bool = False
    ready: bool = True
    state_text: str = "READY"
    mode_text: str = "MOVE-ONLY (test)"
    device_text: str = ""          # подставляется движком: где считается сеть
    inference_ms: float = 0.0      # сколько заняла детекция


@dataclass
class VisionFrame:
    image: np.ndarray                      # готовый кадр (с панелью трекера)
    detections: list[Detection] = field(default_factory=list)
    fps: float = 0.0
    total: int = 0
    timestamp: str = ""
    inference_ms: float = 0.0              # время работы сети на этом кадре
    device_label: str = ""                 # на чём считали
    raw: Optional[np.ndarray] = None       # кадр камеры без разметки (для внешней обработки)


# ═══════════════════════════════════════════════════════════════════════
# МОДЕЛИ
# ═══════════════════════════════════════════════════════════════════════

def available_models() -> dict[str, str]:
    """{'nano': '/.../nano/best.pt', ...} — только реально существующие веса."""
    found: dict[str, str] = {}
    if not MODELS_DIR.exists():
        return found
    for sub in sorted(MODELS_DIR.iterdir()):
        if not sub.is_dir():
            continue
        weights = sub / "best.pt"
        if not weights.exists():
            weights = sub / "last.pt"
        if weights.exists():
            found[sub.name] = str(weights)
    return found


def resolve_model_path(cfg: VisionConfig) -> Optional[str]:
    if cfg.model_path:
        return cfg.model_path
    models = available_models()
    if cfg.model_size in models:
        return models[cfg.model_size]
    return next(iter(models.values()), None)


# ═══════════════════════════════════════════════════════════════════════
# ТРЕКИНГ
# ═══════════════════════════════════════════════════════════════════════

class Tracker:
    """История координат по ID трека + оценка скорости методом МНК."""

    def __init__(self):
        self.history = defaultdict(lambda: deque(maxlen=HISTORY_LENGTH))
        self.counted: set[int] = set()
        self.total = 0

    def update(self, tid: int, x_mm: float, y_mm: float, t: float) -> None:
        self.history[tid].append((t, x_mm, y_mm))
        if tid not in self.counted:
            self.counted.add(tid)
            self.total += 1

    def velocity(self, tid: int) -> tuple[float, float, float]:
        pts = self.history[tid]
        if len(pts) < MIN_POINTS_FOR_VELOCITY:
            return 0.0, 0.0, 0.0
        ts = np.array([p[0] for p in pts])
        xs = np.array([p[1] for p in pts])
        ys = np.array([p[2] for p in pts])
        dt = ts - ts[0]
        if dt[-1] < 0.02:
            return 0.0, 0.0, 0.0
        A = np.vstack([dt, np.ones(len(dt))]).T
        vx = float(np.linalg.lstsq(A, xs, rcond=None)[0][0])
        vy = float(np.linalg.lstsq(A, ys, rcond=None)[0][0])
        return round(vx, 1), round(vy, 1), round(float(np.hypot(vx, vy)), 1)

    def cleanup(self, active: list[int]) -> None:
        for tid in set(self.history) - set(active):
            del self.history[tid]

    def reset(self) -> None:
        self.history.clear()
        self.counted.clear()
        self.total = 0


# ═══════════════════════════════════════════════════════════════════════
# ОТРИСОВКА  (визуал 1-в-1 как в исходном окне Cookie Conveyor)
# ═══════════════════════════════════════════════════════════════════════

def id_color(tid: int) -> tuple[int, int, int]:
    hue = int((tid * 53 + 80) % 180)
    bgr = cv2.cvtColor(np.uint8([[[hue, 210, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def draw_corners(img, x1, y1, x2, y2, color, t=2):
    L = max(10, min(24, (x2 - x1) // 4, (y2 - y1) // 4))
    dim = tuple(c // 4 for c in color)
    for px, py, sx, sy in [(x1, y1, 1, 1), (x2, y1, -1, 1),
                           (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (px, py), (px + sx * L, py), dim, t + 4, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + sy * L), dim, t + 4, cv2.LINE_AA)
        cv2.line(img, (px, py), (px + sx * L, py), color, t, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + sy * L), color, t, cv2.LINE_AA)


def draw_crosshair(img, cx, cy, color):
    dim = tuple(c // 3 for c in color)
    cv2.circle(img, (cx, cy), 11, dim, 1, cv2.LINE_AA)
    cv2.line(img, (cx - 14, cy), (cx - 4, cy), color, 1, cv2.LINE_AA)
    cv2.line(img, (cx + 4, cy), (cx + 14, cy), color, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - 14), (cx, cy - 4), color, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy + 4), (cx, cy + 14), color, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 3, color, -1, cv2.LINE_AA)


def draw_panel(img, x, y, w, h, alpha=0.62, border=None):
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (8, 10, 22), -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x, y), (x + w, y + h),
                  border or (45, 75, 115), 1, cv2.LINE_AA)


def draw_detection_label(img, det: Detection):
    x1, y1, x2, y2 = det.bbox
    fh = img.shape[0]
    cv2.putText(img, f"ID:{det.id}", (x1, max(y1 - 8, 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, det.color, 2, cv2.LINE_AA)
    base_y = y2 + 18 if y2 + 38 < fh - 30 else y1 - 38
    cv2.putText(img, f"({det.x_mm:+.0f}, {det.y_mm:+.0f}) mm",
                (x1, base_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (200, 200, 200), 1, cv2.LINE_AA)
    if det.speed > 1:
        cv2.putText(img, f"v={det.speed:.0f} mm/s", (x1, base_y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        spd = max(det.speed, 1)
        ex = int(cx + (det.vx / spd) * min(det.speed / 8, 40))
        ey = int(cy + (det.vy / spd) * min(det.speed / 8, 40))
        cv2.arrowedLine(img, (cx, cy), (ex, ey), (0, 255, 255), 2, tipLength=0.3)


def build_tracker_panel(dets: list[Detection], fh: int) -> np.ndarray:
    pw, ih, hh, pad = TRACKER_PANEL_W, 70, 36, 6
    canvas = np.full((fh, pw, 3), (12, 14, 25), dtype=np.uint8)
    cv2.putText(canvas, f"TRACKER  [{len(dets)}]", (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.line(canvas, (4, hh), (pw - 4, hh), (45, 70, 110), 1)
    max_vis = max(1, (fh - hh - pad - 20) // ih)
    visible = sorted(dets, key=lambda d: d.id)[:max_vis]   # по id, чтобы панель не прыгала
    for i, d in enumerate(visible):
        yo = hh + pad + i * ih
        if i % 2 == 0:
            cv2.rectangle(canvas, (0, yo), (pw, yo + ih - 2), (16, 18, 32), -1)
        cv2.rectangle(canvas, (0, yo), (3, yo + ih - 3), d.color, -1)
        cv2.putText(canvas, f"ID {d.id:03d}", (10, yo + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, d.color, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{d.conf:.0%}", (pw - 44, yo + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 115, 140), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"x:{d.x_mm:+.0f}  y:{d.y_mm:+.0f}", (10, yo + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 210, 230), 1, cv2.LINE_AA)
        spd_c = (0, 160, 255) if d.speed > 20 else (160, 175, 195)
        cv2.putText(canvas, f"v:{d.speed:.0f} mm/s", (10, yo + 51),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, spd_c, 1, cv2.LINE_AA)
        if i < len(visible) - 1:
            cv2.line(canvas, (6, yo + ih - 2), (pw - 6, yo + ih - 2), (35, 45, 65), 1)
    if len(dets) > max_vis:
        cv2.putText(canvas, f"+{len(dets) - max_vis} more...",
                    (10, hh + pad + max_vis * ih + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (70, 85, 110), 1, cv2.LINE_AA)
    cv2.line(canvas, (0, 0), (0, fh - 1), (45, 70, 110), 2)
    return canvas


def draw_hud(img, fps: float, total: int, in_frame: int, timestamp: str,
             hud: HudInfo, fw: int, fh: int) -> None:
    draw_panel(img, 8, 8, 210, 118)
    fps_c = (0, 255, 80) if fps > 20 else (0, 200, 255) if fps > 10 else (50, 50, 255)
    cv2.putText(img, f"FPS   {fps:5.1f}", (16, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, fps_c, 2, cv2.LINE_AA)
    cv2.putText(img, f"TOTAL {total:05d}", (16, 63),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"IN FRAME  {in_frame}", (16, 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 200, 0), 1, cv2.LINE_AA)
    if hud.device_text:
        dev_c = (0, 210, 160) if "cpu" not in hud.device_text.lower() else (150, 165, 190)
        ms = f"  {hud.inference_ms:.0f} ms" if hud.inference_ms else ""
        cv2.putText(img, f"{hud.device_text.upper()}{ms}", (16, 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, dev_c, 1, cv2.LINE_AA)

    rw, rx = 215, fw - 215 - 8
    draw_panel(img, rx, 8, rw, 80)
    cv2.putText(img, timestamp, (rx + 8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 145, 175), 1, cv2.LINE_AA)
    sc = (0, 255, 100) if hud.serial_online else (50, 50, 230)
    stxt = "SERIAL  ONLINE" if hud.serial_online else "SERIAL  OFFLINE"
    cv2.circle(img, (rx + 12, 46), 5, sc, -1, cv2.LINE_AA)
    cv2.putText(img, stxt, (rx + 24, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, sc, 1, cv2.LINE_AA)
    rc = (0, 255, 100) if hud.ready else (0, 160, 255)
    cv2.circle(img, (rx + 12, 68), 5, rc, -1, cv2.LINE_AA)
    cv2.putText(img, hud.state_text.upper().replace("_", " ")[:22], (rx + 24, 72),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, rc, 1, cv2.LINE_AA)

    draw_panel(img, 0, fh - 26, fw, 26, alpha=0.55)
    cv2.putText(img, f"COOKIE CONVEYOR  |  YOLO  |  {hud.mode_text}",
                (10, fh - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (70, 95, 140), 1, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════
# ДВИЖОК
# ═══════════════════════════════════════════════════════════════════════

_TRANSLIT = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ",
                     ["a","b","v","g","d","e","yo","zh","z","i","y","k","l","m","n","o","p","r","s","t","u","f","kh","ts","ch","sh","sch","","y","","e","yu","ya",
                      "A","B","V","G","D","E","Yo","Zh","Z","I","Y","K","L","M","N","O","P","R","S","T","U","F","Kh","Ts","Ch","Sh","Sch","","Y","","E","Yu","Ya"]))

def _hud_ascii(text: str) -> str:
    """cv2.putText рисует только ASCII: кириллицу транслитерируем, стрелку меняем."""
    out = []
    for ch in str(text).replace("→", "->").replace("—", "-"):
        out.append(_TRANSLIT.get(ch, ch if ord(ch) < 128 else "?"))
    return "".join(out)


class VisionEngine:
    """Камера + YOLO + трекинг + пересчёт в миллиметры + отрисовка."""

    def __init__(self, config: Optional[VisionConfig] = None):
        self.cfg = config or VisionConfig()
        self.model = None
        self.model_path: Optional[str] = None
        self.cap: Optional[cv2.VideoCapture] = None
        # привязка камеры к роботу: [[a,b,tx],[c,d,ty]], по умолчанию — как есть
        self.robot_map: list[list[float]] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        self.cam_mtx = None
        self.dist = None
        self.tracker = Tracker()
        self._prev_time = time.time()
        self._demo_phase = 0.0
        self.last_error: Optional[str] = None

        # На чём считается сеть
        self.device_key = self.cfg.device
        self.torch_device = "cpu"
        self.device_label = "—"
        self.device_warning: Optional[str] = None
        self.inference_ms = 0.0        # медиана времени инференса, мс
        self._infer_samples: deque = deque(maxlen=15)

    # -------------------------------------------------- жизненный цикл
    @property
    def is_open(self) -> bool:
        return self.cfg.demo_mode or (self.cap is not None and self.cap.isOpened())

    def open(self) -> None:
        """Готовит камеру и модель. Кидает RuntimeError с понятным текстом."""
        self.load_calibration()
        self.set_device(self.cfg.device)     # подпись устройства нужна и в демо
        if self.cfg.demo_mode:
            self._prev_time = time.time()
            return

        if YOLO is None:
            raise RuntimeError(
                "ultralytics не установлен.\n"
                "Установи:  pip install ultralytics\n"
                "или включи «Демо-режим» — он работает без YOLO и без камеры."
            )

        self.model_path = resolve_model_path(self.cfg)
        if not self.model_path or not Path(self.model_path).exists():
            raise RuntimeError(
                f"Веса модели не найдены: {self.model_path or MODELS_DIR}\n"
                f"Ожидались файлы вида {MODELS_DIR}/<nano|small|medium>/best.pt"
            )
        self.model = YOLO(self.model_path)
        self.set_device(self.cfg.device)     # теперь переносим и саму модель

        cap = cv2.VideoCapture(self.cfg.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.frame_height)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Камера index={self.cfg.camera_index} не открылась. "
                "Индексы идут в порядке списка «Камеры» (кнопка рядом с полем). "
                "Доступ к камере macOS даёт программе, из которой запущен сервер "
                "(Terminal, Claude): Системные настройки → Конфиденциальность → Камера."
            )
        self.cap = cap
        self._prev_time = time.time()

    def close(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = None
        self.model = None

    def set_device(self, key: str) -> Optional[str]:
        """
        Переключает вычислитель на лету (CPU / GPU Apple / GPU NVIDIA).
        Возвращает предупреждение, если запрошенное устройство недоступно
        и пришлось взять другое, иначе None.
        """
        torch_device, label, warning = resolve_device(key)
        self.device_key = key
        self.torch_device = torch_device
        self.device_label = label
        self.device_warning = warning
        self.cfg.device = key
        # первый кадр на новом устройстве всегда долгий (прогрев Metal/CUDA),
        # поэтому копим выборку и берём медиану, а не среднее
        self.inference_ms = 0.0
        self._infer_samples.clear()

        if self.model is not None:
            try:
                self.model.to(torch_device)
            except Exception as exc:
                self.device_warning = f"Не удалось перенести модель на {label}: {exc}"
                self.torch_device = "cpu"
                self.device_label = "CPU"
            # у трекера своё состояние на устройстве — начинаем с чистого листа
            self.tracker.reset()
        return self.device_warning

    def load_calibration(self) -> bool:
        try:
            data = np.load(self.cfg.calibration_file)
            self.cam_mtx = data["camera_matrix"]
            self.dist = data["dist_coeffs"]
            return True
        except Exception:
            self.cam_mtx = None
            self.dist = None
            return False

    # -------------------------------------------------- координаты
    def set_robot_map(self, matrix) -> None:
        """Аффинная привязка «мм камеры → мм робота» (см. robot_control/cam_calib.py)."""
        self.robot_map = [[float(v) for v in row] for row in matrix]

    def cam_to_robot(self, x: float, y: float) -> tuple[float, float]:
        m = self.robot_map
        rx = m[0][0] * x + m[0][1] * y + m[0][2]
        ry = m[1][0] * x + m[1][1] * y + m[1][2]
        if len(m) == 3:                                    # проективная привязка (3×3)
            w = m[2][0] * x + m[2][1] * y + m[2][2]
            if abs(w) > 1e-9:
                rx, ry = rx / w, ry / w
        return (round(rx, 1), round(ry, 1))

    def pixel_to_robot_mm(self, cx_px: float, cy_px: float) -> tuple[float, float]:
        """
        Центр бокса в пикселях → координаты робота в мм.

        (0, 0) = центр кадра = центр рабочей зоны робота.
        Z здесь не считается: высота задаётся Z_APPROACH / Z_PICK.
        """
        if self.cam_mtx is not None:
            pts = np.array([[[cx_px, cy_px]]], dtype=np.float32)
            u = cv2.undistortPoints(pts, self.cam_mtx, self.dist, P=self.cam_mtx)[0][0]
            x_mm = (u[0] - self.cam_mtx[0, 2]) * self.cfg.camera_height_mm / self.cam_mtx[0, 0]
            y_mm = (u[1] - self.cam_mtx[1, 2]) * self.cfg.camera_height_mm / self.cam_mtx[1, 1]
        else:
            scale = (self.cfg.camera_height_mm * 1.2) / self.cfg.frame_width
            x_mm = (cx_px - self.cfg.frame_width / 2) * scale
            y_mm = (cy_px - self.cfg.frame_height / 2) * scale
        return round(float(x_mm), 1), round(float(y_mm), 1)

    # -------------------------------------------------- кадр
    def read(self, hud: Optional[HudInfo] = None) -> Optional[VisionFrame]:
        """Читает кадр, детектит, рисует. None = кадр не получен."""
        t_infer = 0.0
        if self.cfg.demo_mode:
            frame, raw_dets = self._demo_frame()
        else:
            if self.cap is None:
                return None
            ok, frame = self.cap.read()
            if not ok or frame is None:
                return None
            t0 = time.perf_counter()
            raw_dets = self._detect(frame)
            t_infer = (time.perf_counter() - t0) * 1000.0
            self._infer_samples.append(t_infer)
            ordered = sorted(self._infer_samples)
            self.inference_ms = ordered[len(ordered) // 2]      # медиана

        now = time.time()
        fps = 1.0 / max(now - self._prev_time, 1e-4)
        self._prev_time = now

        detections: list[Detection] = []
        active: list[int] = []
        for tid, x1, y1, x2, y2, conf in raw_dets:
            cx_px = (x1 + x2) / 2
            cy_px = (y1 + y2) / 2
            x_raw, y_raw = self.pixel_to_robot_mm(cx_px, cy_px)
            x_mm, y_mm = self.cam_to_robot(x_raw, y_raw)
            self.tracker.update(tid, x_mm, y_mm, now)
            active.append(tid)
            vx, vy, speed = self.tracker.velocity(tid)
            detections.append(Detection(
                id=tid, x_px=int(cx_px), y_px=int(cy_px),
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                x_mm=x_mm, y_mm=y_mm, x_raw=x_raw, y_raw=y_raw, vx=vx, vy=vy, speed=speed,
                conf=conf, color=id_color(tid),
            ))
        self.tracker.cleanup(active)

        hud = hud or HudInfo()
        hud.device_text = "DEMO" if self.cfg.demo_mode else _hud_ascii(self.device_label)
        hud.inference_ms = self.inference_ms

        raw = frame.copy()                      # render рисует прямо в кадре
        image = self.render(frame, detections, fps, hud)
        return VisionFrame(
            image=image,
            detections=detections,
            fps=fps,
            total=self.tracker.total,
            timestamp=datetime.now().strftime("%H:%M:%S.%f")[:-3],
            inference_ms=self.inference_ms,
            device_label=hud.device_text,
            raw=raw,
        )

    TRACK_CONF_FLOOR = 0.15       # трекеру отдаём и слабые боксы, чтобы он не терял id
    SHOW_HYSTERESIS = 0.7         # уже показанное печенье держим, пока conf ≥ 0.7·порога

    def _detect(self, frame) -> list[tuple[int, float, float, float, float, float]]:
        """
        Детекция + трекинг. Порог conf из настроек применяется ПОСЛЕ трекера и с
        гистерезисом: раньше бокс, у которого уверенность колебалась около порога,
        то пропадал, то появлялся с новым id, и таблица в пульте дёргалась.
        """
        out = []
        from .compute_device import INFER_LOCK
        with INFER_LOCK:
            results = self.model.track(frame, imgsz=self.cfg.imgsz, persist=True,
                                       conf=min(self.cfg.conf, self.TRACK_CONF_FLOOR), verbose=False,
                                       device=self.torch_device)
        shown = getattr(self, "_shown_ids", set())
        now_shown = set()
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                if box.id is None:
                    continue
                tid = int(box.id[0]); conf = float(box.conf[0])
                limit = self.cfg.conf * (self.SHOW_HYSTERESIS if tid in shown else 1.0)
                if conf < limit:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                out.append((tid, x1, y1, x2, y2, conf))
                now_shown.add(tid)
        self._shown_ids = now_shown
        out.sort(key=lambda t: t[0])             # стабильный порядок: по id
        return out

    def _demo_frame(self):
        """Синтетический кадр: две «печеньки» едут по конвейеру. Без камеры и YOLO."""
        w, h = self.cfg.frame_width, self.cfg.frame_height
        frame = np.full((h, w, 3), (28, 30, 38), dtype=np.uint8)
        cv2.rectangle(frame, (0, h // 2 - 90), (w, h // 2 + 90), (52, 56, 68), -1)
        for gx in range(0, w, 60):
            off = int((self._demo_phase * 60) % 60)
            cv2.line(frame, (gx + off, h // 2 - 90), (gx + off, h // 2 + 90), (70, 74, 88), 1)

        self._demo_phase += 0.02
        dets = []
        for k in range(2):
            t = (self._demo_phase + k * 0.5) % 1.0
            cx = int(60 + t * (w - 120))
            cy = int(h / 2 + (40 if k else -30))
            r = 34
            cv2.circle(frame, (cx, cy), r, (96, 148, 196), -1)
            cv2.circle(frame, (cx, cy), r, (60, 100, 150), 2)
            for dot in range(6):
                a = dot * 1.05 + t * 3
                cv2.circle(frame, (int(cx + 16 * np.cos(a)), int(cy + 16 * np.sin(a))),
                           3, (48, 64, 92), -1)
            dets.append((k + 1, cx - r, cy - r, cx + r, cy + r, 0.93 - 0.1 * k))
        return frame, dets

    def render(self, frame, detections: list[Detection],
               fps: float, hud: HudInfo) -> np.ndarray:
        """Рисует боксы, подписи, HUD и правую панель трекера."""
        for d in detections:
            x1, y1, x2, y2 = d.bbox
            draw_corners(frame, x1, y1, x2, y2, d.color)
            draw_crosshair(frame, d.x_px, d.y_px, d.color)
            draw_detection_label(frame, d)

        fh, fw = frame.shape[:2]
        draw_hud(frame, fps, self.tracker.total, len(detections),
                 datetime.now().strftime("%H:%M:%S.%f")[:-3], hud, fw, fh)

        if not self.cfg.show_tracker_panel:
            return frame
        panel = build_tracker_panel(detections, fh)
        return np.hstack([frame, panel])
