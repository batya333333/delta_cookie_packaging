class CookieDetector:
    def __init__(self,model_path=None):
        self.model_path = model_path
        print(f"Initializing CookieDetector with model: {model_path}")

    def get_frame(self, frame):
        """Заглушка
        Должен быть YOLO (you look only once)/hsv/морфология
        Сейчас возвращается тестовая координата
        """
        height, width = frame.shape[:2]
        center_x = width//2
        center_y=height//2
        detected = True
        x, y = center_x, center_y
        return detected, (x, y)
