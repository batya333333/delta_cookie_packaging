from computer_vision.camera_manager import CameraManager
from computer_vision.cookie_detector import CookieDetector
from robot_control.delta_kinematics import DeltaKinematics
from robot_control.serial_interface import SerialInterface


class MainController:
    def __init__(self):
        self.camera = CameraManager()
        self.detector = CookieDetector()
        self.kin = DeltaKinematics()
        self.serial = SerialInterface()

    def run(self):
        frame = self.camera.get_frame()
        if frame is None:
            print("No frame")
            return

        detected, (x, y) = self.detector.detect(frame)

        if detected:
            print(f"Detected cookie at: {x}, {y}")

            # Тестовое Z
            z = -150

            a1, a2, a3 = self.kin.to_angles(x, y, z)
            print(f"Angles: {a1}, {a2}, {a3}")

            self.serial.send_angles(a1, a2, a3)
            print("Sent to Arduino")
