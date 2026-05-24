import cv2
import numpy as np
import json
import time
import os
import glob
from datetime import datetime
from collections import defaultdict, deque
from ultralytics import YOLO

###Код для теста модели на статических изображениях или видео.

# Путь к модели YOLO
MODEL_PATH = "runs/detect/train6/weights/best.pt"


VIDEO_PATH = "videos/test5.MOV"  # .mp4, .avi, .mov

# Вариант 2: папка с фотографиями
PHOTO_DIR = "test_images"           # папка с .jpg / .png

# выбор для теста
MODE = "video"

#  Параметры детекции
YOLO_IMGSZ = 416
YOLO_CONF = 0.4

#коордлинатты
CAMERA_HEIGHT_MM = 400.0    # высота камеры над конвейером (мм)
COOKIE_THICKNESS_MM = 8.0   # толщина печенья (мм) это Z координата

# Калибровка (если есть файл — подгрузит, если нет то жопа, но без него тоже заработает)
CALIBRATION_FILE = "calibration.npz"

# Скорость
HISTORY_LENGTH = 20
MIN_POINTS_FOR_VELOCITY = 3

# Папка для сохранённых кадров,создается сама
OUTPUT_DIR = "output"


#дальше ничего не меняется

def load_calibration(path):
    try:
        data = np.load(path)
        print(f"[OK] Калибровка загружена: ошибка {float(data['mean_error']):.4f} px")
        return data["camera_matrix"], data["dist_coeffs"]
    except FileNotFoundError:
        print(f"[INFO] Калибровки нет ({path}) — используем грубый пересчёт")
        return None, None


def pixel_to_world(cx_px, cy_px, frame_w, frame_h,
                   camera_matrix, dist_coeffs,
                   camera_height_mm, cookie_thickness_mm):
    z_mm = cookie_thickness_mm
    dist_to_cookie = camera_height_mm - z_mm

    if camera_matrix is not None:
        pts = np.array([[[cx_px, cy_px]]], dtype=np.float32)
        undist = cv2.undistortPoints(pts, camera_matrix, dist_coeffs,
                                     P=camera_matrix)
        ux, uy = undist[0][0]
        fx = camera_matrix[0, 0]
        fy = camera_matrix[1, 1]
        cx_cam = camera_matrix[0, 2]
        cy_cam = camera_matrix[1, 2]
        x_mm = (ux - cx_cam) * dist_to_cookie / fx
        y_mm = (uy - cy_cam) * dist_to_cookie / fy
    else:
        fov_width_mm = camera_height_mm * 1.2
        scale = fov_width_mm / frame_w
        x_mm = (cx_px - frame_w / 2) * scale
        y_mm = (cy_px - frame_h / 2) * scale

    return round(x_mm, 1), round(y_mm, 1), round(z_mm, 1)


class CookieTracker:
    def __init__(self):
        self.history = defaultdict(lambda: deque(maxlen=HISTORY_LENGTH))
        self.counted_ids = set()
        self.total_count = 0

    def update(self, tid, x, y, z, t):
        self.history[tid].append((t, x, y, z))
        if tid not in self.counted_ids:
            self.counted_ids.add(tid)
            self.total_count += 1

    def get_velocity(self, tid):
        pts = self.history[tid]
        if len(pts) < MIN_POINTS_FOR_VELOCITY:
            return 0.0, 0.0, 0.0
        times = np.array([p[0] for p in pts])
        xs = np.array([p[1] for p in pts])
        ys = np.array([p[2] for p in pts])
        dt = times - times[0]
        if dt[-1] < 0.02:
            return 0.0, 0.0, 0.0
        A = np.vstack([dt, np.ones(len(dt))]).T
        vx = float(np.linalg.lstsq(A, xs, rcond=None)[0][0])
        vy = float(np.linalg.lstsq(A, ys, rcond=None)[0][0])
        speed = float(np.sqrt(vx ** 2 + vy ** 2))
        return round(vx, 1), round(vy, 1), round(speed, 1)

    def cleanup(self, active_ids):
        gone = set(self.history.keys()) - set(active_ids)
        for tid in gone:
            del self.history[tid]


def _id_color(tid: int):
    hue = int((tid * 53 + 80) % 180)
    bgr = cv2.cvtColor(np.uint8([[[hue, 210, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def _draw_panel(img, x, y, w, h, alpha=0.65):
    ov = img.copy()
    cv2.rectangle(ov, (x, y), (x + w, y + h), (8, 10, 22), -1)
    cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x, y), (x + w, y + h), (45, 70, 110), 1, cv2.LINE_AA)


TRACKER_W = 240  # ширина боковой панели вне видео

def build_tracker_panel(cookies_data, fh):
    pw  = TRACKER_W
    ih  = 70
    hh  = 36
    pad = 6

    canvas = np.full((fh, pw, 3), (12, 14, 25), dtype=np.uint8)

    # ── Заголовок ──
    cv2.putText(canvas, f"TRACKER  [{len(cookies_data)}]",
                (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.line(canvas, (4, hh), (pw - 4, hh), (45, 70, 110), 1)

    max_vis = max(1, (fh - hh - pad - 20) // ih)
    visible = cookies_data[:max_vis]

    for i, c in enumerate(visible):
        yo    = hh + pad + i * ih
        color = _id_color(c["id"])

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

    # Граница-разделитель слева (стык с видео)
    cv2.line(canvas, (0, 0), (0, fh - 1), (45, 70, 110), 2)

    return canvas


def draw_overlay(frame, cookies_data, fps, total_count, timestamp):
    """Рисует всю информацию поверх кадра."""
    h, w = frame.shape[:2]

    # Полупрозрачная панель сверху
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 110), (20, 20, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Метрики
    cv2.putText(frame, f"FPS: {fps:.1f}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)
    cv2.putText(frame, f"Total: {total_count}", (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    cv2.putText(frame, f"In frame: {len(cookies_data)}", (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 0), 2)
    cv2.putText(frame, timestamp, (w - 200, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
    cv2.putText(frame, "SPACE=pause ESC=exit S=save", (w - 340, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)

    # Данные по каждой печеньке
    for c in cookies_data:
        x1, y1, x2, y2 = c["bbox"]
        cx_px, cy_px = c["cx_px"], c["cy_px"]

        # Рамка
        color = (0, 255, 0) if c["conf"] > 0.7 else (0, 200, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Центр
        cv2.circle(frame, (cx_px, cy_px), 5, (0, 0, 255), -1)

        # ID
        cv2.putText(frame, f"ID:{c['id']}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Координаты
        coord_text = f"({c['x_mm']}, {c['y_mm']}, {c['z_mm']}) mm"
        cv2.putText(frame, coord_text, (x1, y2 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # Скорость
        if c["speed"] > 1:
            speed_text = f"v={c['speed']:.0f} mm/s"
            cv2.putText(frame, speed_text, (x1, y2 + 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

            # Стрелка направления
            arrow_scale = min(c["speed"] / 8, 40)
            end_x = int(cx_px + (c["vx"] / max(c["speed"], 1)) * arrow_scale)
            end_y = int(cy_px + (c["vy"] / max(c["speed"], 1)) * arrow_scale)
            cv2.arrowedLine(frame, (cx_px, cy_px), (end_x, end_y),
                            (0, 255, 255), 2, tipLength=0.3)

    return frame


def run_on_video(model, cam_mtx, dist):

    if not os.path.exists(VIDEO_PATH):
        print(f"\n[ОШИБКА] Видео не найдено: {VIDEO_PATH}")
        print(f"  Положи видеофайл в папку проекта или поменяй VIDEO_PATH")
        print(f"  Текущая папка: {os.getcwd()}")
        print(f"  Файлы здесь: {os.listdir('')}")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[ОШИБКА] Не удалось открыть: {VIDEO_PATH}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[OK] Видео: {VIDEO_PATH}")
    print(f"     {w}x{h} | {video_fps:.1f} FPS | {total_frames} кадров")
    print(f"     Длительность: {total_frames / max(video_fps, 1):.1f} сек\n")

    tracker = CookieTracker()
    prev_time = time.time()
    paused = False
    frame_num = 0

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("\n[INFO] Видео закончилось. Нажми любую клавишу.")
                cv2.waitKey(0)
                break

            frame_num += 1
            now = time.time()
            fps = 1.0 / max(now - prev_time, 0.001)
            prev_time = now
            timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]

            # Детекция
            results = model.track(frame, imgsz=YOLO_IMGSZ, persist=True,
                                  conf=YOLO_CONF, verbose=False)

            active_ids = []
            cookies_data = []

            for r in results:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    conf = float(box.conf[0])
                    tid = int(box.id[0]) if box.id is not None else -1
                    if tid == -1:
                        continue

                    cx_px = (x1 + x2) // 2
                    cy_px = (y1 + y2) // 2

                    x_mm, y_mm, z_mm = pixel_to_world(
                        cx_px, cy_px, w, h,
                        cam_mtx, dist,
                        CAMERA_HEIGHT_MM, COOKIE_THICKNESS_MM
                    )

                    tracker.update(tid, x_mm, y_mm, z_mm, now)
                    active_ids.append(tid)

                    vx, vy, speed = tracker.get_velocity(tid)

                    # JSON пакет (то что пойдёт в Arduino)
                    json_packet = {
                        "id": tid,
                        "x_mm": x_mm,
                        "y_mm": y_mm,
                        "z_mm": z_mm,
                        "vx_mm_s": vx,
                        "vy_mm_s": vy,
                        "speed_mm_s": speed,
                        "confidence": round(conf, 2),
                        "cookie_count": tracker.total_count,
                        "timestamp": timestamp
                    }

                    cookies_data.append({
                        "id": tid,
                        "bbox": (x1, y1, x2, y2),
                        "cx_px": cx_px, "cy_px": cy_px,
                        "x_mm": x_mm, "y_mm": y_mm, "z_mm": z_mm,
                        "vx": vx, "vy": vy, "speed": speed,
                        "conf": conf,
                        "json": json_packet
                    })

                    # Печать в консоль PyCharm
                    print(json.dumps(json_packet, ensure_ascii=False))

            tracker.cleanup(active_ids)

            # Визуализация
            frame = draw_overlay(frame, cookies_data, fps,
                                 tracker.total_count, timestamp)

            # Прогресс-бар
            progress = frame_num / max(total_frames, 1)
            bar_w = int(w * progress)
            cv2.rectangle(frame, (0, h - 4), (bar_w, h), (0, 255, 200), -1)
            cv2.rectangle(frame, (bar_w, h - 4), (w, h), (50, 50, 50), -1)

            panel    = build_tracker_panel(cookies_data, h)
            combined = np.hstack([frame, panel])
            cv2.imshow("Cookie Pipeline Test", combined)

        # Управление
        key = cv2.waitKey(1 if not paused else 50) & 0xFF
        if key == 27:  # ESC
            break
        elif key == 32:  # SPACE
            paused = not paused
            print("[ПАУЗА]" if paused else "[ПРОДОЛЖЕНИЕ]")
        elif key == ord('s') or key == ord('S'):
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            save_path = os.path.join(OUTPUT_DIR, f"frame_{frame_num:04d}.jpg")
            cv2.imwrite(save_path, frame)
            print(f"[SAVED] {save_path}")

    cap.release()
    cv2.destroyAllWindows()


def run_on_photos(model, cam_mtx, dist):
    patterns = [f"{PHOTO_DIR}/*.jpg", f"{PHOTO_DIR}/*.jpeg",
                f"{PHOTO_DIR}/*.png", f"{PHOTO_DIR}/*.bmp"]
    images = []
    for p in patterns:
        images.extend(glob.glob(p))
    images.sort()

    if not images:
        print(f"\n[ОШИБКА] Фото не найдены в: {PHOTO_DIR}/")
        print(f"  Создай папку '{PHOTO_DIR}' и положи туда фото печенек")
        print(f"  Поддерживаемые форматы: .jpg .jpeg .png .bmp")
        print(f"  Текущая папка: {os.getcwd()}")
        return

    print(f"[OK] Найдено {len(images)} фото в {PHOTO_DIR}/\n")

    total_count = 0
    idx = 0

    while idx < len(images):
        img_path = images[idx]
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"[SKIP] Не удалось загрузить: {img_path}")
            idx += 1
            continue

        h, w = frame.shape[:2]
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]

        print(f"\n--- Фото {idx + 1}/{len(images)}: {os.path.basename(img_path)} ---")

        # Детекция (без трекинга — на фото track не работает)
        results = model.predict(frame, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)

        cookies_data = []

        for r in results:
            if r.boxes is None:
                continue
            for i, box in enumerate(r.boxes):
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0])
                tid = i + 1  # фейковый ID для фото

                cx_px = (x1 + x2) // 2
                cy_px = (y1 + y2) // 2

                x_mm, y_mm, z_mm = pixel_to_world(
                    cx_px, cy_px, w, h,
                    cam_mtx, dist,
                    CAMERA_HEIGHT_MM, COOKIE_THICKNESS_MM
                )

                total_count += 1

                json_packet = {
                    "id": tid,
                    "x_mm": x_mm,
                    "y_mm": y_mm,
                    "z_mm": z_mm,
                    "vx_mm_s": 0.0,
                    "vy_mm_s": 0.0,
                    "speed_mm_s": 0.0,
                    "confidence": round(conf, 2),
                    "cookie_count": total_count,
                    "timestamp": timestamp,
                    "source": os.path.basename(img_path)
                }

                cookies_data.append({
                    "id": tid,
                    "bbox": (x1, y1, x2, y2),
                    "cx_px": cx_px, "cy_px": cy_px,
                    "x_mm": x_mm, "y_mm": y_mm, "z_mm": z_mm,
                    "vx": 0, "vy": 0, "speed": 0,
                    "conf": conf,
                    "json": json_packet
                })

                print(json.dumps(json_packet, ensure_ascii=False))

        frame = draw_overlay(frame, cookies_data, 0,
                             total_count, timestamp)

        # Имя файла
        fname = os.path.basename(img_path)
        cv2.putText(frame, f"[{idx + 1}/{len(images)}] {fname}",
                    (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (180, 180, 180), 1)
        cv2.putText(frame, "N=next  P=prev  S=save  ESC=exit",
                    (w - 350, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (120, 120, 120), 1)

        panel    = build_tracker_panel(cookies_data, h)
        combined = np.hstack([frame, panel])
        cv2.imshow("Cookie Pipeline Test", combined)

        while True:
            key = cv2.waitKey(50) & 0xFF
            if key == 27:  # ESC
                cv2.destroyAllWindows()
                return
            elif key == ord('n') or key == ord('N') or key == 32:
                idx += 1
                break
            elif key == ord('p') or key == ord('P'):
                idx = max(0, idx - 1)
                break
            elif key == ord('s') or key == ord('S'):
                os.makedirs(OUTPUT_DIR, exist_ok=True)
                save_path = os.path.join(OUTPUT_DIR, f"detected_{fname}")
                cv2.imwrite(save_path, frame)
                print(f"[SAVED] {save_path}")

    cv2.destroyAllWindows()


def main():
    print("=" * 60)
    print("  COOKIE PIPELINE — ТЕСТ В PYCHARM")
    print("=" * 60)

    # Проверяем модель
    if not os.path.exists(MODEL_PATH):
        print(f"\n[ОШИБКА] Модель не найдена: {MODEL_PATH}")
        print(f"  Убедись что путь правильный.")
        print(f"  Текущая папка: {os.getcwd()}")
        print(f"\n  Если модель в другом месте — поменяй MODEL_PATH наверху файла")
        return

    model = YOLO(MODEL_PATH)
    print(f"[OK] Модель: {MODEL_PATH}")

    cam_mtx, dist = load_calibration(CALIBRATION_FILE)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"\n[РЕЖИМ] {MODE.upper()}")

    if MODE == "video":
        run_on_video(model, cam_mtx, dist)
    elif MODE == "photo":
        run_on_photos(model, cam_mtx, dist)
    else:
        print(f"[ОШИБКА] Неизвестный MODE: {MODE}")
        print(f"  Допустимые значения: 'video' или 'photo'")

    print(f"\nГотово!")


if __name__ == "__main__":
    main()
