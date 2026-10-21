"""
server.py — локальный веб-сервер пульта. Только стандартная библиотека.

    GET  /                 интерфейс (web/index.html)
    GET  /static/<файл>    стили и скрипт
    GET  /api/state        полный снимок состояния (первая отрисовка)
    POST /api/cmd          {"action": "...", "args": {...}} → {"ok": true, ...} | {"error": "..."}
    GET  /events           Server-Sent Events: state, line, msg, vision, cal, drivers, toast…
    GET  /video?cam=A      MJPEG-поток верхней камеры A, B… (multipart/x-mixed-replace); без cam — первая
    GET  /frame.jpg?cam=B  последний кадр камеры с разметкой; /raw.jpg?cam=B — без разметки

Почему не WebSocket: SSE + POST покрывают всё (события идут от сервера,
команды — от браузера), а зависимостей не нужно ни одной.
"""

from __future__ import annotations

import json
import mimetypes
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .app import CommandError, RobotApp

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MJPEG_FPS = 20
SSE_HEARTBEAT_S = 15


class Handler(BaseHTTPRequestHandler):
    app: RobotApp = None  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    # тише: стандартный сервер печатает каждую строку в консоль
    def log_message(self, fmt, *args):  # noqa: D401
        pass

    # ---------------------------------------------------------------- helpers
    def _json(self, code: int, payload) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path) -> None:
        if not path.is_file() or WEB_DIR not in path.resolve().parents and path.resolve() != WEB_DIR:
            self.send_error(404)
            return
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    # ---------------------------------------------------------------- routes
    def do_GET(self) -> None:
        url = urlparse(self.path)
        path = url.path
        cam = (parse_qs(url.query).get("cam") or [""])[0].strip().upper()[:2] or None
        if path == "/" or path == "/index.html":
            return self._file(WEB_DIR / "index.html")
        if path.startswith("/static/"):
            return self._file(WEB_DIR / path[len("/static/"):])
        if path == "/api/state":
            return self._json(200, self.app.snapshot())
        if path == "/events":
            return self._sse()
        if path == "/video":
            return self._mjpeg(lambda: self.app.latest_jpeg(cam))
        if path == "/hand_video":
            return self._mjpeg(self.app.hand.latest_jpeg)
        if path in ("/frame.jpg", "/raw.jpg", "/hand.jpg"):
            jpeg = (self.app.latest_jpeg(cam) if path == "/frame.jpg" else
                    self.app.latest_raw_jpeg(cam) if path == "/raw.jpg" else self.app.hand.latest_jpeg())
            if jpeg is None:
                return self._json(503, {"error": "нет кадра"})
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(jpeg)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/cmd":
            self.send_error(404)
            return
        # Защита от чужих страниц (CSRF): команда роботу — только с нашей же страницы.
        # Браузер ставит Origin на все POST; curl/скрипты его не шлют — им можно.
        origin = self.headers.get("Origin")
        if origin:
            host = self.headers.get("Host", "")
            if not (origin.endswith("://" + host) or origin.endswith("://localhost:" + host.split(":")[-1])):
                return self._json(403, {"error": "Команда с чужой страницы отклонена"})
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype and ctype != "application/json":
            return self._json(415, {"error": "Ожидается Content-Type: application/json"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self._json(400, {"error": "Некорректный Content-Length"})
        if length < 0 or length > 1_000_000:
            return self._json(413, {"error": "Слишком большой запрос"})
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._json(400, {"error": "Некорректный JSON"})
        if not isinstance(payload, dict):
            return self._json(400, {"error": "Ожидается JSON-объект {action, args}"})
        action = str(payload.get("action", ""))
        args = payload.get("args") or {}
        if not isinstance(args, dict):
            return self._json(400, {"error": "args должен быть объектом"})
        try:
            result = self.app.handle(action, args)
        except CommandError as exc:
            return self._json(400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001 — любая ошибка должна дойти до человека
            self.app._log("er", f"{action}: {exc}")
            return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
        out = {"ok": True}
        out.update(result or {})
        return self._json(200, out)

    # ---------------------------------------------------------------- streams
    def _sse(self) -> None:
        q = self.app.subscribe()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            # первым делом — полный снимок, чтобы страница не ждала событий
            self._sse_write("snapshot", self.app.snapshot())
            last = time.time()
            while True:
                try:
                    kind, data = q.get(timeout=1.0)
                    self._sse_write(kind, data)
                    last = time.time()
                except queue.Empty:
                    if time.time() - last > SSE_HEARTBEAT_S:
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                        last = time.time()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.app.unsubscribe(q)

    def _sse_write(self, kind: str, data) -> None:
        payload = json.dumps(data, ensure_ascii=False, default=str)
        self.wfile.write(f"event: {kind}\ndata: {payload}\n\n".encode("utf-8"))
        self.wfile.flush()

    def _mjpeg(self, source=None) -> None:
        source = source or self.app.latest_jpeg
        boundary = "frame"
        try:
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last_frame = None
            period = 1.0 / MJPEG_FPS
            while True:
                jpeg = source()
                if jpeg is None or jpeg is last_frame:
                    time.sleep(period)
                    if jpeg is None:
                        continue
                last_frame = jpeg
                self.wfile.write(
                    f"--{boundary}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode())
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
                time.sleep(period)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


class Server:
    def __init__(self, app: RobotApp, host: str = "127.0.0.1", port: int = 8765):
        Handler.app = app
        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        self.host, self.port = host, port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def start_background(self) -> threading.Thread:
        t = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        t.start()
        return t

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
