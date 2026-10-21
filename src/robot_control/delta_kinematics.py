import logging


class DeltaKinematics:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.logger.info("DeltaKinematics initialized (stub implementation)")

    def to_angles(self, x: float, y: float, z: float):
        """
        Returns dummy angles; replace with full inverse kinematics later.
        """
        angle1 = x * 0.1
        angle2 = y * 0.1
        angle3 = z * 0.1
        self.logger.debug("Computed stub angles: %s, %s, %s", angle1, angle2, angle3)
        return angle1, angle2, angle3
