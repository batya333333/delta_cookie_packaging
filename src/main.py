from computer_vision.camera_manager import CameraManager
from computer_vision.cookie_detector import CookieDetector
from robot_control.delta_kinematics import DeltaKinematics
from robot_control.serial_interface import SerialInterface
import cv2
import time


def main():
    print("Starting Delta Cookie Packaging Pipeline...")

    try:
        # Инициализация компонентов
        camera = CameraManager(cam_id=1)
        detector = CookieDetector(model_path="models/yolo_cookie.onnx")  # Теперь работает
        kinematics = DeltaKinematics()
        serial = SerialInterface()

        print("All components initialized")

        while True:
            # Получение кадра
            frame = camera.get_frame()
            if frame is None:
                print("No frame captured")
                break

            # Детектирование печенья
            detected, (x, y) = detector.detect(frame)

            if detected:
                print(f"Cookie detected at: ({x}, {y})")

                # Расчет углов (z - фиксированная высота)
                z = -150
                angle1, angle2, angle3 = kinematics.to_angles(x, y, z)

                print(f"Calculated angles: {angle1:.2f}, {angle2:.2f}, {angle3:.2f}")

                # Отправка на Arduino
                serial.send_angles(angle1, angle2, angle3)
                print("Angles sent to Arduino")
            else:
                print("No cookie detected")

            # Визуализация
            if detected:
                cv2.circle(frame, (x, y), 10, (0, 255, 0), 2)
                cv2.putText(frame, f"Cookie: {x},{y}", (x - 50, y - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            cv2.imshow('Cookie Detection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            time.sleep(0.1)  # Задержка для стабильности

    except KeyboardInterrupt:
        print("\nStopped by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        # Освобождение ресурсов
        if hasattr(camera, 'cap'):
            camera.cap.release()
        cv2.destroyAllWindows()
        print("Resources cleaned up")


if __name__ == "__main__":
    main()