class DeltaKinematics:
    def __init__(self):
        pass

    def to_angles(self, x, y, z):
        """
        Возвращает 3 тестовых угла. Позже возвращение inverse kinematics
        """
        angle1 = x * 0.1
        angle2 = y * 0.1
        angle3 = z * 0.1
        return angle1, angle2, angle3
