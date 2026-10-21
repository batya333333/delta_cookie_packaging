"""
camera_to_arduino.py — YOLO детекция + управление дельта-роботом через Serial.

Запуск (из корня проекта):
    python src/computer_vision/camera_to_arduino.py

Прошивка Arduino: Arduino_test_yprav_2_0_Worked.ino
Протокол: JSON over UART 115200

Режимы (PICK_MODE):
    False — только движение к печенью (тест CV→Arduino)
    True  — полный цикл pick-and-place
"""

import cv2
import json
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import numpy as np
import serial
import serial.tools.list_ports
from ultralytics import YOLO

# ═══════════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ
# ═══════════════════════════════════════════════════════════════════════
_THIS_DIR        = Path(__file__).parent
MODEL_PATH       = str(_THIS_DIR / "models" / "medium" / "best.pt")
CALIBRATION_FILE = str(_THIS_DIR / "calibration.npz")

CAMERA_INDEX     = 0
FRAME_WIDTH      = 640
FRAME_HEIGHT     = 480
YOLO_IMGSZ       = 416
YOLO_CONF        = 0.40

CAMERA_HEIGHT_MM = 400.0        # высота камеры над конвейером, мм

SERIAL_PORT      = None         # None = автопоиск, или "/dev/tty.usbmodem..." / "COM3"
SERIAL_BAUD      = 115200

# ── Рабочая зона Arduino (из прошивки Arduino_test_yprav_2_0_Worked.ino) ──────
# X/Y: ±180 мм (центр = 0),  Z: 500–900 мм (больше Z = выше)
XY_LIMIT_MM  = 160.0   # мягкий предел с запасом (прошивка: ±180)
Z_HOME       = 700.0   # стартовая позиция (передаётся в setpos)
Z_APPROACH   = 620.0   # безопасная высота для XY-перемещений
Z_PICK       = 560.0   # высота захвата (откалибровать под реальный стенд!)
DROP_X       = 0.0     # зона сброса X, мм
DROP_Y       = 100.0   # зона сброса Y, мм

PICK_MODE    = False   # False = только move к печенью (тест)
                       # True  = полный pick-and-place

HISTORY_LENGTH          = 30
MIN_POINTS_FOR_VELOCITY = 3


# ═══════════════════════════════════════════════════════════════════════
# ARDUINO LINK — асинхронный Serial-интерфейс
# ═══════════════════════════════════════════════════════════════════════

def _find_arduino() -> str | None:
    ports = serial.tools.list_ports.comports()
    for p in ports:
        desc = (p.description or "").lower()
        hwid = (p.hwid or "").lower()
        if any(k in desc for k in ["arduino", "ch340", "cp210", "usb serial", "ftdi"]):
            return p.device
        if any(k in hwid for k in ["2341", "1a86", "10c4", "0403"]):  # Arduino / CH340 / CP210x / FTDI VID
            return p.device
    return None  # не возвращаем системные порты (debug-console и т.п.)


class ArduinoLink:
    """
    Асинхронный Serial-интерфейс к Arduino дельта-роботу.

    Протокол (Arduino_test_yprav_2_0_Worked.ino):
      TX → {"type":"setpos","x":0,"y":0,"z":700}   — sync position
      TX → {"type":"move","x":x,"y":y,"z":z}       — move to XYZ
      TX → {"type":"grip","close":true/false}       — gripper
      TX → {"type":"stop"}                          — emergency stop
      RX ← {"status":"position_synced","z":700.0}  — setpos done
      RX ← {"status":"moving","z":620.0}            — move started
      RX ← {"event":"done"}                         — move complete
      RX ← {"status":"grip_ok"}                     — gripper done
      RX ← {"error":"..."}                          — error
    """

    def __init__(self):
        self.ser       = None
        self._lock     = threading.Lock()
        self._stop_evt = threading.Event()
        self.ready     = threading.Event()
        self.ready.set()          # до соединения считаем готовым
        self.connected = False
        self.last_rx   = ""
        self._thread: threading.Thread | None = None

    def connect(self, port: str | None = None) -> bool:
        port = port or _find_arduino()
        if not port:
            print("[!] Arduino не найден — работаем без Serial")
            return False
        try:
            self.ser = serial.Serial(port, SERIAL_BAUD, timeout=0.05)
            time.sleep(2.0)           # ждём перезагрузку Arduino
            self.ser.reset_input_buffer()
            self.connected = True
            self._thread = threading.Thread(target=self._reader, daemon=True)
            self._thread.start()
            print(f"[OK] Arduino: {port} @ {SERIAL_BAUD}")
            return True
        except Exception as exc:
            print(f"[!] Serial connect failed: {exc}")
            return False

    def _reader(self):
        while not self._stop_evt.is_set():
            try:
                if self.ser and self.ser.in_waiting:
                    raw  = self.ser.readline()
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if line:
                        self.last_rx = line
                        self._on_rx(line)
            except Exception:
                pass
            time.sleep(0.001)

    def _on_rx(self, line: str):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            return
        status = d.get("status", "")
        event  = d.get("event", "")
        # Эти события означают что Arduino готов принять следующую команду
        if event == "done" or status in ("position_synced", "grip_ok", "stopped", "config_ok"):
            self.ready.set()
        elif status == "moving":
            self.ready.clear()
        if "error" in d:
            print(f"[Arduino ERR] {line}")
            self.ready.set()    # не зависаем при ошибке

    def send(self, payload: dict) -> bool:
        """Отправляет JSON-команду. Формат строго совместим с прошивкой."""
        if not self.ser or not self.ser.is_open:
            return False
        msg = json.dumps(payload, separators=(",", ":")) + "\n"
        with self._lock:
            self.ser.write(msg.encode("utf-8"))
        return True

    def setpos(self, x: float = 0.0, y: float = 0.0, z: float = Z_HOME):
        """Синхронизирует физическую позицию. Блокирует до подтверждения."""
        self.ready.clear()
        self.send({"type": "setpos", "x": round(x, 1), "y": round(y, 1), "z": round(z, 1)})
        self.ready.wait(timeout=5.0)

    def move(self, x: float, y: float, z: float):
        """Отправляет команду перемещения. Сбрасывает ready до получения done."""
        self.ready.clear()
        self.send({"type": "move", "x": round(x, 1), "y": round(y, 1), "z": round(z, 1)})

    def grip(self, close: bool):
        """Управляет захватом. close=True → зажать, False → разжать."""
        self.ready.clear()
        self.send({"type": "grip", "close": close})
        self.ready.wait(timeout=3.0)

    def stop(self):
        self.send({"type": "stop"})
        self.ready.set()

    def close(self):
        self._stop_evt.set()
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass


# ═══════════════════════════════════════════════════════════════════════
# PICK STATE MACHINE — автомат pick-and-place
# ═══════════════════════════════════════════════════════════════════════

class PickMachine:
    """
    Конечный автомат pick-and-place.

    Последовательность при PICK_MODE=True:
      start(x, y) → WAIT_APPROACH → WAIT_LOWER → WAIT_GRIP
                  → WAIT_LIFT    → WAIT_DROP   → WAIT_RELEASE → IDLE

    Каждый WAIT-state продвигается вперёд только когда arduino.ready=True
    (т.е. Arduino прислал {"event":"done"} или {"status":"grip_ok"}).
    """
    IDLE          = "idle"
    WAIT_APPROACH = "wait_approach"
    WAIT_LOWER    = "wait_lower"
    WAIT_GRIP     = "wait_grip"
    WAIT_LIFT     = "wait_lift"
    WAIT_DROP     = "wait_drop"
    WAIT_RELEASE  = "wait_release"

    def __init__(self, arduino: ArduinoLink):
        self.arduino = arduino
        self.state   = self.IDLE
        self._target: tuple[float, float] | None = None

    def is_busy(self) -> bool:
        return self.state != self.IDLE

    def start(self, x_mm: float, y_mm: float):
        """Запустить цикл захвата для печенья на (x_mm, y_mm)."""
        self._target = (x_mm, y_mm)
        self.arduino.move(x_mm, y_mm, Z_APPROACH)
        self.state = self.WAIT_APPROACH

    def tick(self):
        """Вызывается каждый кадр. Двигает автомат вперёд при ready=True."""
        if self.state == self.IDLE or not self.arduino.ready.is_set():
            return
        x, y = self._target
        if self.state == self.WAIT_APPROACH:
            self.arduino.move(x, y, Z_PICK)
            self.state = self.WAIT_LOWER
        elif self.state == self.WAIT_LOWER:
            self.arduino.grip(close=True)
            self.state = self.WAIT_GRIP
        elif self.state == self.WAIT_GRIP:
            self.arduino.move(x, y, Z_APPROACH)
            self.state = self.WAIT_LIFT
        elif self.state == self.WAIT_LIFT:
            self.arduino.move(DROP_X, DROP_Y, Z_APPROACH)
            self.state = self.WAIT_DROP
        elif self.state == self.WAIT_DROP:
            self.arduino.grip(close=False)
            self.state = self.WAIT_RELEASE
        elif self.state == self.WAIT_RELEASE:
            self.state  = self.IDLE
            self._target = None
            print("[PICK] ✓ Цикл pick-and-place завершён")


# ═══════════════════════════════════════════════════════════════════════
# КАЛИБРОВКА + КОНВЕРТАЦИЯ КООРДИНАТ
# ═══════════════════════════════════════════════════════════════════════

def load_calibration():
    try:
        data = np.load(CALIBRATION_FILE)
        print(f"[OK] Калибровка: ошибка {float(data['mean_error']):.4f} px")
        return data["camera_matrix"], data["dist_coeffs"]
    except FileNotFoundError:
        print(f"[INFO] {CALIBRATION_FILE} не найден — грубый px→мм")
        return None, None


def pixel_to_robot_mm(cx_px: float, cy_px: float,
                      cam_mtx, dist) -> tuple[float, float]:
    """
    Пиксельный центр бокса → координаты робота (мм).

    Система координат совпадает с Arduino:
      (0, 0) = центр кадра = нейтральная позиция конвейера
      X+ = вправо,  Y+ = вперёд по конвейеру

    Z для команд робота фиксирован (Z_APPROACH / Z_PICK), не вычисляется здесь.
    """
    if cam_mtx is not None:
        pts  = np.array([[[cx_px, cy_px]]], dtype=np.float32)
        u    = cv2.undistortPoints(pts, cam_mtx, dist, P=cam_mtx)[0][0]
        x_mm = (u[0] - cam_mtx[0, 2]) * CAMERA_HEIGHT_MM / cam_mtx[0, 0]
        y_mm = (u[1] - cam_mtx[1, 2]) * CAMERA_HEIGHT_MM / cam_mtx[1, 1]
    else:
        scale = (CAMERA_HEIGHT_MM * 1.2) / FRAME_WIDTH
        x_mm  = (cx_px - FRAME_WIDTH  / 2) * scale
        y_mm  = (cy_px - FRAME_HEIGHT / 2) * scale
    return round(x_mm, 1), round(y_mm, 1)


# ═══════════════════════════════════════════════════════════════════════
# TRACKER
# ═══════════════════════════════════════════════════════════════════════

class Tracker:
    def __init__(self):
        self.history    = defaultdict(lambda: deque(maxlen=HISTORY_LENGTH))
        self.px_history = defaultdict(lambda: deque(maxlen=HISTORY_LENGTH))
        self.counted    = set()
        self.total      = 0

    def update(self, tid: int, x: float, y: float, t: float, px: int, py: int):
        self.history[tid].append((t, x, y))
        self.px_history[tid].append((px, py))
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
        A  = np.vstack([dt, np.ones(len(dt))]).T
        vx = float(np.linalg.lstsq(A, xs, rcond=None)[0][0])
        vy = float(np.linalg.lstsq(A, ys, rcond=None)[0][0])
        return round(vx, 1), round(vy, 1), round(float(np.hypot(vx, vy)), 1)

    def cleanup(self, active: list):
        for tid in set(self.history) - set(active):
            del self.history[tid]
            self.px_history.pop(tid, None)


# ═══════════════════════════════════════════════════════════════════════
# ВИЗУАЛИЗАЦИЯ
# ═══════════════════════════════════════════════════════════════════════

def id_color(tid: int) -> tuple[int, int, int]:
    hue = int((tid * 53 + 80) % 180)
    bgr = cv2.cvtColor(np.uint8([[[hue, 210, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def draw_corners(img, x1, y1, x2, y2, color, t=2):
    L   = max(10, min(24, (x2 - x1) // 4, (y2 - y1) // 4))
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
    cv2.line(img, (cx + 4,  cy), (cx + 14, cy), color, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - 14), (cx, cy - 4),  color, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy + 4),  (cx, cy + 14), color, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 3, color, -1, cv2.LINE_AA)


def draw_panel(img, x, y, w, h, alpha=0.62, border=None):
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (8, 10, 22), -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x, y), (x + w, y + h),
                  border or (45, 75, 115), 1, cv2.LINE_AA)


def draw_cookie_label(img, x1, y1, x2, y2,
                      tid, x_mm, y_mm, vx, vy, speed, conf, color):
    fh = img.shape[0]
    cv2.putText(img, f"ID:{tid}", (x1, max(y1 - 8, 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    base_y = y2 + 18 if y2 + 38 < fh - 30 else y1 - 38
    cv2.putText(img, f"({x_mm:+.0f}, {y_mm:+.0f}) mm",
                (x1, base_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
    if speed > 1:
        cv2.putText(img, f"v={speed:.0f} mm/s",
                    (x1, base_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        spd = max(speed, 1)
        ex  = int(cx + (vx / spd) * min(speed / 8, 40))
        ey  = int(cy + (vy / spd) * min(speed / 8, 40))
        cv2.arrowedLine(img, (cx, cy), (ex, ey), (0, 255, 255), 2, tipLength=0.3)


TRACKER_W = 240

def build_tracker_panel(cookies_data: list, fh: int):
    pw, ih, hh, pad = TRACKER_W, 70, 36, 6
    canvas = np.full((fh, pw, 3), (12, 14, 25), dtype=np.uint8)
    cv2.putText(canvas, f"TRACKER  [{len(cookies_data)}]",
                (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.line(canvas, (4, hh), (pw - 4, hh), (45, 70, 110), 1)
    max_vis = max(1, (fh - hh - pad - 20) // ih)
    visible = cookies_data[:max_vis]
    for i, c in enumerate(visible):
        yo    = hh + pad + i * ih
        color = c["color"]
        if i % 2 == 0:
            cv2.rectangle(canvas, (0, yo), (pw, yo + ih - 2), (16, 18, 32), -1)
        cv2.rectangle(canvas, (0, yo), (3, yo + ih - 3), color, -1)
        cv2.putText(canvas, f"ID {c['id']:03d}",
                    (10, yo + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{c['conf']:.0%}",
                    (pw - 44, yo + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 115, 140), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"x:{c['x_mm']:+.0f}  y:{c['y_mm']:+.0f}",
                    (10, yo + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 210, 230), 1, cv2.LINE_AA)
        spd_c = (0, 160, 255) if c["speed"] > 20 else (160, 175, 195)
        cv2.putText(canvas, f"v:{c['speed']:.0f} mm/s",
                    (10, yo + 51), cv2.FONT_HERSHEY_SIMPLEX, 0.38, spd_c, 1, cv2.LINE_AA)
        if i < len(visible) - 1:
            cv2.line(canvas, (6, yo + ih - 2), (pw - 6, yo + ih - 2), (35, 45, 65), 1)
    if len(cookies_data) > max_vis:
        cv2.putText(canvas, f"+{len(cookies_data) - max_vis} more...",
                    (10, hh + pad + max_vis * ih + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (70, 85, 110), 1, cv2.LINE_AA)
    cv2.line(canvas, (0, 0), (0, fh - 1), (45, 70, 110), 2)
    return canvas


def draw_hud(img, fps: float, total: int, in_frame: int, timestamp: str,
             arduino: ArduinoLink, pick_state: str, fw: int, fh: int):
    draw_panel(img, 8, 8, 210, 95)
    fps_c = (0, 255, 80) if fps > 20 else (0, 200, 255) if fps > 10 else (50, 50, 255)
    cv2.putText(img, f"FPS   {fps:5.1f}", (16, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, fps_c, 2, cv2.LINE_AA)
    cv2.putText(img, f"TOTAL {total:05d}", (16, 63),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"IN FRAME  {in_frame}", (16, 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 200, 0), 1, cv2.LINE_AA)

    rw, rx = 215, fw - 215 - 8
    draw_panel(img, rx, 8, rw, 80)
    cv2.putText(img, timestamp, (rx + 8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 145, 175), 1, cv2.LINE_AA)
    sc   = (0, 255, 100) if arduino.connected else (50, 50, 230)
    stxt = "SERIAL  ONLINE" if arduino.connected else "SERIAL  OFFLINE"
    cv2.circle(img, (rx + 12, 46), 5, sc, -1, cv2.LINE_AA)
    cv2.putText(img, stxt, (rx + 24, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, sc, 1, cv2.LINE_AA)
    rc   = (0, 255, 100) if arduino.ready.is_set() else (0, 160, 255)
    rtxt = "READY" if arduino.ready.is_set() else pick_state.upper().replace("_", " ")
    cv2.circle(img, (rx + 12, 68), 5, rc, -1, cv2.LINE_AA)
    cv2.putText(img, rtxt, (rx + 24, 72),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, rc, 1, cv2.LINE_AA)

    draw_panel(img, 0, fh - 26, fw, 26, alpha=0.55)
    mode_txt = "PICK-PLACE" if PICK_MODE else "MOVE-ONLY (test)"
    cv2.putText(img, f"COOKIE CONVEYOR  |  YOLO  |  {mode_txt}  |  ESC — выход",
                (10, fh - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (70, 95, 140), 1, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  COOKIE CONVEYOR  —  YOLO → Arduino Delta Robot")
    print("=" * 60)
    print(f"  Модель:      {MODEL_PATH}")
    print(f"  Камера:      index={CAMERA_INDEX}  {FRAME_WIDTH}×{FRAME_HEIGHT}")
    print(f"  Режим:       {'PICK-AND-PLACE' if PICK_MODE else 'MOVE-ONLY (тест)'}")
    print(f"  Z_HOME={Z_HOME}  Z_APPROACH={Z_APPROACH}  Z_PICK={Z_PICK}  (мм)\n")

    model         = YOLO(MODEL_PATH)
    cam_mtx, dist = load_calibration()
    arduino       = ArduinoLink()
    ser_ok        = arduino.connect(SERIAL_PORT)

    if ser_ok:
        print("[INFO] Синхронизация позиции Arduino...")
        arduino.setpos(0.0, 0.0, Z_HOME)
        print("[OK] Arduino готов к работе\n")

    picker = PickMachine(arduino)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    if not cap.isOpened():
        print("[ОШИБКА] Камера не открылась!")
        arduino.close()
        return
    print("[OK] Камера открыта. ESC — выход\n")

    tracker   = Tracker()
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] Потеря кадра, переподключение камеры...")
            cap.release()
            time.sleep(0.5)
            cap = cv2.VideoCapture(CAMERA_INDEX)
            continue

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-4)
        prev_time = now
        ts  = datetime.now().strftime("%H:%M:%S.%f")[:-3]

        results = model.track(frame, imgsz=YOLO_IMGSZ, persist=True,
                              conf=YOLO_CONF, verbose=False)

        active_ids   = []
        cookies_data = []

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                if box.id is None:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf   = float(box.conf[0])
                tid    = int(box.id[0])
                cx_px  = (x1 + x2) / 2
                cy_px  = (y1 + y2) / 2
                x_mm, y_mm = pixel_to_robot_mm(cx_px, cy_px, cam_mtx, dist)

                tracker.update(tid, x_mm, y_mm, now, int(cx_px), int(cy_px))
                active_ids.append(tid)

                vx, vy, speed = tracker.velocity(tid)
                cookies_data.append({
                    "id": tid,
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "cx": int(cx_px), "cy": int(cy_px),
                    "x_mm": x_mm, "y_mm": y_mm,
                    "vx": vx, "vy": vy, "speed": speed,
                    "conf": conf, "color": id_color(tid),
                })

        tracker.cleanup(active_ids)

        # ── Управление роботом ──────────────────────────────────────────
        if ser_ok and cookies_data:
            if PICK_MODE:
                picker.tick()
                if not picker.is_busy() and arduino.ready.is_set():
                    best = max(cookies_data, key=lambda c: c["conf"])
                    x, y = best["x_mm"], best["y_mm"]
                    if abs(x) <= XY_LIMIT_MM and abs(y) <= XY_LIMIT_MM:
                        print(f"[PICK] Старт: ID={best['id']}  ({x:+.1f}, {y:+.1f}) мм")
                        picker.start(x, y)
            else:
                # Тест-режим: двигаться к лучшей детекции при каждом done
                if arduino.ready.is_set():
                    best = max(cookies_data, key=lambda c: c["conf"])
                    x, y = best["x_mm"], best["y_mm"]
                    if abs(x) <= XY_LIMIT_MM and abs(y) <= XY_LIMIT_MM:
                        arduino.move(x, y, Z_APPROACH)
                        print(f"[MOVE] → ({x:+.1f}, {y:+.1f}, {Z_APPROACH}) мм  "
                              f"ID={best['id']}  conf={best['conf']:.2f}")

        # ── Отрисовка ────────────────────────────────────────────────────
        for c in cookies_data:
            ix1, iy1, ix2, iy2 = c["bbox"]
            draw_corners(frame, ix1, iy1, ix2, iy2, c["color"])
            draw_crosshair(frame, c["cx"], c["cy"], c["color"])
            draw_cookie_label(frame, ix1, iy1, ix2, iy2,
                              c["id"], c["x_mm"], c["y_mm"],
                              c["vx"], c["vy"], c["speed"],
                              c["conf"], c["color"])

        fh, fw = frame.shape[:2]
        draw_hud(frame, fps, tracker.total, len(cookies_data), ts,
                 arduino, picker.state, fw, fh)

        panel    = build_tracker_panel(cookies_data, fh)
        combined = np.hstack([frame, panel])
        cv2.imshow("Cookie Conveyor", combined)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    if ser_ok:
        arduino.stop()
    arduino.close()
    print(f"\nВсего печенек: {tracker.total}")


if __name__ == "__main__":
    main()
