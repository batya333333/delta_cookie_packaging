import logging
import sys
import time
from typing import Optional

import cv2


class CameraManager:
    """
    Wraps cv2.VideoCapture with macOS-friendly defaults, retries, and logging.
    """

    def __init__(
        self,
        cam_id: int = 0,
        width: int = 640,
        height: int = 480,
        preferred_backend: Optional[int] = None,
        window_name: str = "Cookie Detection",
        warmup_frames: int = 5,
    ):
        self.logger = logging.getLogger(__name__)
        self.cam_id = cam_id
        self.width = width
        self.height = height
        self.window_name = window_name
        self.warmup_frames = max(0, warmup_frames)
        self.cap: Optional[cv2.VideoCapture] = None
        self._window_ready = False

        backend = preferred_backend
        if backend is None and sys.platform == "darwin":
            backend = cv2.CAP_AVFOUNDATION
        self.preferred_backend = backend or cv2.CAP_ANY

        self._open_capture_with_retry()
        self._configure_stream()
        self._warmup()

    def _open_capture_with_retry(self, attempts: int = 3, delay: float = 0.5) -> None:
        errors = []
        for attempt in range(1, attempts + 1):
            backend = self.preferred_backend if attempt == 1 else cv2.CAP_ANY
            self.logger.info(
                "Opening camera id=%s using backend=%s (attempt %s/%s)",
                self.cam_id,
                backend,
                attempt,
                attempts,
            )
            cap = cv2.VideoCapture(self.cam_id, backend)
            if cap is not None and cap.isOpened():
                self.cap = cap
                self.logger.info("Camera opened successfully on attempt %s", attempt)
                return
            errors.append(f"Attempt {attempt}: backend {backend} failed")
            time.sleep(delay)

        hint = (
            "Grant camera permissions via System Settings > Privacy > Camera "
            "and ensure the terminal application is listed."
        )
        error_msg = (
            f"Cannot open camera {self.cam_id}. Attempts: {errors}. Hint: {hint}"
        )
        self.logger.error(error_msg)
        raise RuntimeError(error_msg)

    def _configure_stream(self) -> None:
        assert self.cap is not None
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        self.cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.logger.info(
            "Camera configured: %sx%s, fourcc=MJPG", self.width, self.height
        )

    def _warmup(self) -> None:
        if not self.warmup_frames:
            return
        self.logger.info("Warming up camera with %s frames", self.warmup_frames)
        for idx in range(self.warmup_frames):
            ret, _ = self.cap.read() if self.cap else (False, None)
            if not ret:
                self.logger.warning("Warmup frame %s failed", idx + 1)
                break
            time.sleep(0.05)

    def ensure_window(self) -> None:
        if self._window_ready:
            return
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.width, self.height)
        self._window_ready = True
        self.logger.info("OpenCV window '%s' created", self.window_name)

    def get_frame(self):
        if self.cap is None or not self.cap.isOpened():
            self.logger.error("Camera is not open")
            return None
        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.logger.warning("Failed to grab frame from camera")
            return None
        return frame

    def release(self) -> None:
        if self.cap and self.cap.isOpened():
            self.cap.release()
            self.logger.info("Camera released")
        self.cap = None
