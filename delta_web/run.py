#!/usr/bin/env python3
"""
run.py — запуск веб-пульта дельта-робота.

    python3 run.py                 сервер на http://127.0.0.1:8765 + браузер
    python3 run.py --sim --demo    сразу симулятор робота и демо-зрение (без железа)
    python3 run.py --connect       сразу подключиться к найденной плате
    python3 run.py --port 9000 --no-browser

Зависимости: те же, что у рабочего проекта (opencv, pyserial, ultralytics
по желанию). Сам сервер — стандартная библиотека Python, ничего ставить не надо.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys

# numpy (OpenBLAS) на каждое крошечное умножение матриц будит пул потоков, и те потом
# крутятся вхолостую: трекер двух камер (фильтр Калмана) так съедал 5–6 ядер. Наши
# матрицы — 2×2…8×8, одного потока хватает. Ставить до первого импорта numpy.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))                 # пакет backend
sys.path.insert(0, str(ROOT / "backend"))     # robot_control, computer_vision

from backend.app import RobotApp          # noqa: E402
from backend.server import Server         # noqa: E402


def request_camera_access() -> str:
    """
    macOS спрашивает разрешение на камеру только из главного потока, а зрение
    открывает камеру в рабочем потоке — запрос там невозможен, и камера просто
    «не открывается». Поэтому спрашиваем здесь, до старта сервера. Разрешение
    macOS выдаёт программе, из которой запущен сервер (Terminal, Claude, …).
    """
    import os
    try:
        import cv2
    except Exception:
        return "opencv не установлен"
    os.environ.pop("OPENCV_AVFOUNDATION_SKIP_AUTH", None)
    try:
        cap = cv2.VideoCapture(0)
        ok = cap.isOpened()
        cap.release()
    except Exception as exc:
        ok = False
        print(f"камера: ошибка проверки доступа: {exc}")
    # дальше камеру открывают рабочие потоки — без повторного запроса
    os.environ["OPENCV_AVFOUNDATION_SKIP_AUTH"] = "1"
    return "есть" if ok else "нет"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="RoboCookie Control — веб-пульт")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="не открывать браузер")
    p.add_argument("--sim", action="store_true", help="сразу подключить симулятор робота")
    p.add_argument("--connect", action="store_true", help="сразу подключиться к плате")
    p.add_argument("--demo", action="store_true", help="сразу запустить демо-зрение")
    p.add_argument("--no-camera-probe", action="store_true", help="не спрашивать доступ к камере при старте")
    args = p.parse_args(argv)

    if not args.no_camera_probe and sys.platform == "darwin":
        print("камера: доступ", request_camera_access(), flush=True)

    app = RobotApp()
    server = Server(app, args.host, args.port)
    server.start_background()
    print(f"RoboCookie Control: {server.url}   (Ctrl+C — выход)")

    if args.sim:
        app.handle("connect", {"simulate": True})
    elif args.connect:
        app.handle("connect", {})
    if args.demo:
        app.handle("vision_start", {"demo": True})

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(server.url)).start()

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        while not stop.is_set():
            time.sleep(0.3)
    finally:
        print("\nостанавливаю…")
        app.shutdown()
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
