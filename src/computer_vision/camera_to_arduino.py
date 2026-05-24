import cv2
import numpy as np
import json
import time
import serial
import serial.tools.list_ports
from datetime import datetime
from collections import defaultdict, deque
from ultralytics import YOLO



MODEL_PATH          = "runs/detect/train6/weights/best.pt"
CAMERA_INDEX        = 0
FRAME_WIDTH         = 640
FRAME_HEIGHT        = 480
YOLO_IMGSZ          = 416
YOLO_CONF           = 0.4
CAMERA_HEIGHT_MM    = 400.0
COOKIE_THICKNESS_MM = 8.0
SERIAL_PORT         = None          # None = автопоиск, или "COM3"
SERIAL_BAUD         = 115200
CALIBRATION_FILE    = "calibration.npz"
HISTORY_LENGTH      = 30
MIN_POINTS_FOR_VELOCITY = 3



def id_color(tid: int):

    hue = int((tid * 53 + 80) % 180)
    bgr = cv2.cvtColor(np.uint8([[[hue, 210, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def draw_corners(img, x1, y1, x2, y2, color, t=2):
    L = max(10, min(24, (x2 - x1) // 4, (y2 - y1) // 4))
    dim = tuple(c // 4 for c in color)
    for px, py, sx, sy in [(x1, y1, 1, 1), (x2, y1, -1, 1),
                            (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        # glow широкая тёмная тень
        cv2.line(img, (px, py), (px + sx * L, py), dim, t + 4, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + sy * L), dim, t + 4, cv2.LINE_AA)
        # чёткая линия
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


def draw_trail(img, px_pts, color):
    """Затухающий след из истории пиксельных позиций."""
    n = len(px_pts)
    for i in range(1, n):
        alpha = (i / n) ** 1.8
        c = tuple(int(ch * alpha) for ch in color)
        cv2.line(img, px_pts[i - 1], px_pts[i], c, 2, cv2.LINE_AA)


def draw_panel(img, x, y, w, h, alpha=0.62, border=None):
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (8, 10, 22), -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    bc = border or (45, 75, 115)
    cv2.rectangle(img, (x, y), (x + w, y + h), bc, 1, cv2.LINE_AA)


def draw_conf_bar(img, x, y, w, conf, color):
    cv2.rectangle(img, (x, y), (x + w, y + 3), (28, 30, 48), -1)
    cv2.rectangle(img, (x, y), (x + int(w * conf), y + 3), color, -1)


def draw_cookie_label(img, x1, y1, x2, y2, tid, x_mm, y_mm, z_mm,
                      vx, vy, speed, conf, color):
    fh, fw = img.shape[:2]

    # ID над боксом
    cv2.putText(img, f"ID:{tid}",
                (x1, max(y1 - 8, 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    # Координаты под боксом
    base_y = y2 + 18
    if base_y + 20 > fh - 30:
        base_y = y1 - 38
    cv2.putText(img, f"({x_mm}, {y_mm}, {z_mm}) mm",
                (x1, base_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

    # Скорость + стрелка
    if speed > 1:
        cv2.putText(img, f"v={speed:.0f} mm/s",
                    (x1, base_y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        arrow_len = min(speed / 8, 40)
        spd = max(speed, 1)
        ex = int(cx + (vx / spd) * arrow_len)
        ey = int(cy + (vy / spd) * arrow_len)
        cv2.arrowedLine(img, (cx, cy), (ex, ey), (0, 255, 255), 2, tipLength=0.3)


TRACKER_W = 240  # ширина боковой панели вне видео

def build_tracker_panel(cookies_data, fh):
    pw  = TRACKER_W
    ih  = 70    # высота одной строки
    hh  = 36    # высота заголовка
    pad = 6

    canvas = np.full((fh, pw, 3), (12, 14, 25), dtype=np.uint8)


    cv2.putText(canvas, f"TRACKER  [{len(cookies_data)}]",
                (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.line(canvas, (4, hh), (pw - 4, hh), (45, 70, 110), 1)

    max_vis = max(1, (fh - hh - pad - 20) // ih)
    visible = cookies_data[:max_vis]

    for i, c in enumerate(visible):
        yo    = hh + pad + i * ih
        color = c["color"]

        # Чередующийся фон строки
        if i % 2 == 0:
            cv2.rectangle(canvas, (0, yo), (pw, yo + ih - 2), (16, 18, 32), -1)

        # Цветная полоска слева
        cv2.rectangle(canvas, (0, yo), (3, yo + ih - 3), color, -1)

        # ID + conf
        cv2.putText(canvas, f"ID {c['id']:03d}",
                    (10, yo + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{c['conf']:.0%}",
                    (pw - 44, yo + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 115, 140), 1, cv2.LINE_AA)

        # Координаты
        cv2.putText(canvas, f"x:{c['x_mm']:+.0f}  y:{c['y_mm']:+.0f}",
                    (10, yo + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 210, 230), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"z:{c['z_mm']:.0f} mm",
                    (10, yo + 51), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 210, 230), 1, cv2.LINE_AA)

        # Скорость
        spd_c = (0, 160, 255) if c["speed"] > 20 else (160, 175, 195)
        cv2.putText(canvas, f"v:{c['speed']:.0f} mm/s",
                    (108, yo + 51), cv2.FONT_HERSHEY_SIMPLEX, 0.38, spd_c, 1, cv2.LINE_AA)

        # Разделитель
        if i < len(visible) - 1:
            cv2.line(canvas, (6, yo + ih - 2), (pw - 6, yo + ih - 2), (35, 45, 65), 1)

    # "+N more"
    if len(cookies_data) > max_vis:
        y_more = hh + pad + max_vis * ih + 12
        cv2.putText(canvas, f"+{len(cookies_data) - max_vis} more...",
                    (10, y_more), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (70, 85, 110), 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 0), (0, fh - 1), (45, 70, 110), 2)

    return canvas


def draw_hud(img, fps, total, in_frame, timestamp, ser, fw, fh):
    draw_panel(img, 8, 8, 210, 95)
    fps_c = ((0, 255, 80) if fps > 20 else
             (0, 200, 255) if fps > 10 else (50, 50, 255))
    cv2.putText(img, f"FPS   {fps:5.1f}", (16, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, fps_c, 2, cv2.LINE_AA)
    cv2.putText(img, f"TOTAL {total:05d}", (16, 63),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"IN FRAME  {in_frame}", (16, 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 200, 0), 1, cv2.LINE_AA)

    rw = 215
    rx = fw - rw - 8
    draw_panel(img, rx, 8, rw, 58)
    cv2.putText(img, timestamp, (rx + 8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 145, 175), 1, cv2.LINE_AA)
    sc = (0, 255, 100) if ser else (50, 50, 230)
    cv2.circle(img, (rx + 12, 46), 5, sc, -1, cv2.LINE_AA)
    stxt = "SERIAL  ONLINE" if ser else "SERIAL  OFFLINE"
    cv2.putText(img, stxt, (rx + 24, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, sc, 1, cv2.LINE_AA)

    # ── Нижняя строка ──
    draw_panel(img, 0, fh - 26, fw, 26, alpha=0.55)
    cv2.putText(img, "COOKIE CONVEYOR  |  YOLO  |  ESC — выход",
                (10, fh - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (70, 95, 140), 1, cv2.LINE_AA)



def find_arduino():
    ports = serial.tools.list_ports.comports()
    for p in ports:
        desc = (p.description or "").lower()
        if any(k in desc for k in ["arduino", "ch340", "cp210", "usb serial", "ftdi"]):
            return p.device
    return ports[0].device if ports else None


def connect_serial():
    port = SERIAL_PORT or find_arduino()
    if not port:
        print("[!] Arduino не найден — данные только в консоль.")
        return None
    try:
        ser = serial.Serial(port, SERIAL_BAUD, timeout=0.1)
        time.sleep(2)
        print(f"[OK] Arduino: {port} @ {SERIAL_BAUD}")
        if ser.in_waiting:
            print(f"     Arduino: {ser.readline().decode('utf-8', errors='ignore').strip()}")
        return ser
    except Exception as e:
        print(f"[!] Не удалось открыть {port}: {e}")
        return None


def load_calibration():
    try:
        data = np.load(CALIBRATION_FILE)
        print(f"[OK] Калибровка: ошибка {float(data['mean_error']):.4f} px")
        return data["camera_matrix"], data["dist_coeffs"]
    except FileNotFoundError:
        print(f"[INFO] {CALIBRATION_FILE} не найден — грубый px→мм")
        return None, None


def pixel_to_mm(cx_px, cy_px, cam_mtx, dist):
    z_mm = COOKIE_THICKNESS_MM
    d = CAMERA_HEIGHT_MM - z_mm
    if cam_mtx is not None:
        pts = np.array([[[cx_px, cy_px]]], dtype=np.float32)
        u = cv2.undistortPoints(pts, cam_mtx, dist, P=cam_mtx)[0][0]
        x_mm = (u[0] - cam_mtx[0, 2]) * d / cam_mtx[0, 0]
        y_mm = (u[1] - cam_mtx[1, 2]) * d / cam_mtx[1, 1]
    else:
        scale = (CAMERA_HEIGHT_MM * 1.2) / FRAME_WIDTH
        x_mm = (cx_px - FRAME_WIDTH / 2) * scale
        y_mm = (cy_px - FRAME_HEIGHT / 2) * scale
    return round(x_mm, 1), round(y_mm, 1), round(z_mm, 1)


class Tracker:
    def __init__(self):
        self.history    = defaultdict(lambda: deque(maxlen=HISTORY_LENGTH))
        self.px_history = defaultdict(lambda: deque(maxlen=HISTORY_LENGTH))
        self.counted    = set()
        self.total      = 0

    def update(self, tid, x, y, z, t, px, py):
        self.history[tid].append((t, x, y, z))
        self.px_history[tid].append((px, py))
        if tid not in self.counted:
            self.counted.add(tid)
            self.total += 1

    def velocity(self, tid):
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
        return round(vx, 1), round(vy, 1), round(np.hypot(vx, vy), 1)

    def cleanup(self, active):
        for tid in set(self.history) - set(active):
            del self.history[tid]
            self.px_history.pop(tid, None)



def main():
    print("=" * 55)
    print("  COOKIE CONVEYOR  —  Камера to YOLO to Arduino")
    print("=" * 55)

    model       = YOLO(MODEL_PATH)
    cam_mtx, dist = load_calibration()
    ser         = connect_serial()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    if not cap.isOpened():
        print("[ОШИБКА] Камера не открылась!")
        return
    print(f"[OK] Камера {CAMERA_INDEX} ({FRAME_WIDTH}×{FRAME_HEIGHT})")
    print("  ESC — выход\n")

    tracker      = Tracker()
    prev_time    = time.time()
    serial_errs  = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] Камера потеряна, переподключение...")
            cap.release(); time.sleep(1)
            cap = cv2.VideoCapture(CAMERA_INDEX)
            continue

        now   = time.time()
        fps   = 1.0 / max(now - prev_time, 1e-4)
        prev_time = now
        ts    = datetime.now().strftime("%H:%M:%S.%f")[:-3]

        # детекция
        results = model.track(frame, imgsz=YOLO_IMGSZ, persist=True,
                               conf=YOLO_CONF, verbose=False)

        active_ids     = []
        in_frame_count = 0
        cookies_data   = []          # собираем все объекты кадра

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                if box.id is None:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf  = float(box.conf[0])
                tid   = int(box.id[0])
                cx_px = (x1 + x2) / 2
                cy_px = (y1 + y2) / 2

                x_mm, y_mm, z_mm = pixel_to_mm(cx_px, cy_px, cam_mtx, dist)
                tracker.update(tid, x_mm, y_mm, z_mm, now,
                               int(cx_px), int(cy_px))
                active_ids.append(tid)
                in_frame_count += 1

                vx, vy, speed = tracker.velocity(tid)
                color = id_color(tid)
              
                packet = {
                    "id": tid, "x": x_mm, "y": y_mm, "z": z_mm,
                    "vx": vx, "vy": vy, "speed": speed,
                    "conf": round(conf, 2),
                    "count": tracker.total, "in_frame": in_frame_count,
                    "ts": ts,
                }
                if ser:
                    try:
                        ser.write((json.dumps(packet) + "\n").encode("utf-8"))
                        serial_errs = 0
                    except Exception as e:
                        serial_errs += 1
                        if serial_errs <= 3:
                            print(f"[!] Serial: {e}")
                        if serial_errs >= 10:
                            print("[!] Переподключение Serial...")
                            ser.close(); ser = connect_serial()
                            serial_errs = 0

                print(f"ID={tid:3d} | ({x_mm:7.1f},{y_mm:7.1f},{z_mm:4.1f})мм"
                      f" | v={speed:5.1f}мм/с | conf={conf:.2f}"
                      f" | total={tracker.total}")

                cookies_data.append({
                    "id": tid,
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "cx": int(cx_px), "cy": int(cy_px),
                    "x_mm": x_mm, "y_mm": y_mm, "z_mm": z_mm,
                    "vx": vx, "vy": vy, "speed": speed,
                    "conf": conf, "color": color,
                })

        tracker.cleanup(active_ids)

        for c in cookies_data:
            ix1, iy1, ix2, iy2 = c["bbox"]
            draw_corners(frame, ix1, iy1, ix2, iy2, c["color"])
            draw_crosshair(frame, c["cx"], c["cy"], c["color"])
            draw_cookie_label(frame, ix1, iy1, ix2, iy2,
                              c["id"], c["x_mm"], c["y_mm"], c["z_mm"],
                              c["vx"], c["vy"], c["speed"], c["conf"], c["color"])

        draw_hud(frame, fps, tracker.total, in_frame_count,
                 ts, ser, FRAME_WIDTH, FRAME_HEIGHT)

        panel    = build_tracker_panel(cookies_data, FRAME_HEIGHT)
        combined = np.hstack([frame, panel])
        cv2.imshow("Cookie Conveyor", combined)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    if ser:
        ser.close()
    print(f"\nВсего печенек: {tracker.total}")


if __name__ == "__main__":
    main()
