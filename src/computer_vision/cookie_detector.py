import logging
from typing import Optional, Tuple


class CookieDetector:
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self.logger = logging.getLogger(__name__)
        self.logger.info(
            "CookieDetector initialized with model=%s (stub implementation)",
            model_path,
        )

    def detect(self, frame) -> Tuple[bool, Tuple[int, int]]:
        """
        Temporary placeholder that marks the image center as the cookie position.
        """
        if frame is None:
            self.logger.error("Detector received empty frame")
            return False, (0, 0)

        height, width = frame.shape[:2]
        center_x = width // 2
        center_y = height // 2
        self.logger.debug("Stub detection: (%s, %s)", center_x, center_y)
        return True, (center_x, center_y)
