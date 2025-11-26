import cv2


class CameraManager:
    def __init__(self, cam_id=0):
        self.cam_id = cam_id
        self.cap = cv2.VideoCapture(cam_id)

        #macos
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not self.cap.isOpened():
            print("️  Camera not accessible. Please check permissions:")
            print("   - System Preferences → Security & Privacy → Camera")
            print("   - Grant permission to your terminal app (Terminal, iTerm, etc.)")
            raise Exception(f"Cannot open camera with ID: {cam_id}")

        print(" Camera initialized successfully")


    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame
