import logging
import time
from typing import Optional, Tuple

import cv2

from computer_vision.camera_manager import CameraManager
from computer_vision.cookie_detector import CookieDetector
from robot_control.delta_kinematics import DeltaKinematics
from robot_control.serial_interface import SerialInterface


class MainController:
    def __init__(
        self,
        camera: Optional[CameraManager] = None,
        detector: Optional[CookieDetector] = None,
        kinematics: Optional[DeltaKinematics] = None,
        serial_if: Optional[SerialInterface] = None,
        target_z: float = -150.0,
        loop_delay: float = 0.05,
    ):
        self.logger = logging.getLogger(__name__)
        self.camera = camera or CameraManager()
        self.detector = detector or CookieDetector()
        self.kin = kinematics or DeltaKinematics()
        self.serial = serial_if or SerialInterface()
        self.target_z = target_z
        self.loop_delay = max(0.0, loop_delay)
        self._running = False

    def run(self) -> None:
        self.logger.info("Main controller loop starting")
        self.camera.ensure_window()
        self._running = True

        while self._running:
            frame = self.camera.get_frame()
            if frame is None:
                self.logger.error("Failed to read frame; stopping loop")
                break

            detected, coords = self._safe_detect(frame)
            if detected:
                self._handle_detection(coords)

            self._render(frame, detected, coords)

            if self._should_stop():
                self.logger.info("Stop condition met (user input)")
                break

            if self.loop_delay:
                time.sleep(self.loop_delay)

        self.logger.info("Main controller loop finished")

    def _safe_detect(self, frame) -> Tuple[bool, Tuple[int, int]]:
        try:
            return self.detector.detect(frame)
        except Exception as exc:
            self.logger.exception("Detector failed: %s", exc)
            return False, (0, 0)

    def _handle_detection(self, coords: Tuple[int, int]) -> None:
        x, y = coords
        try:
            a1, a2, a3 = self.kin.to_angles(float(x), float(y), self.target_z)
            self.serial.send_angles(a1, a2, a3)
            self.logger.info(
                "Cookie at (%s, %s) -> angles (%.2f, %.2f, %.2f)",
                x,
                y,
                a1,
                a2,
                a3,
            )
        except Exception as exc:
            self.logger.exception("Failed to handle detection: %s", exc)

    def _render(self, frame, detected: bool, coords: Tuple[int, int]) -> None:
        if detected:
            x, y = coords
            cv2.circle(frame, (x, y), 10, (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Cookie: {x},{y}",
                (max(0, x - 50), max(20, y - 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        cv2.imshow(self.camera.window_name, frame)

    def _should_stop(self) -> bool:
        key = cv2.waitKey(1) & 0xFF
        return key == ord("q")

    def shutdown(self) -> None:
        self.logger.info("Shutting down controller")
        self._running = False
        if self.camera:
            self.camera.release()
        if self.serial:
            self.serial.close()
