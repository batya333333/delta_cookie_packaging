import logging
from typing import Optional, Tuple


class CookieDetector:
    def __init__(
        self,
        model_path: Optional[str] = None,
        test_mode: bool = True,
    ):
        """
        test_mode=True enables deterministic test coordinates instead of a real model.
        """
        self.model_path = model_path
        self.test_mode = test_mode
        self.logger = logging.getLogger(__name__)
        self.logger.info(
            "CookieDetector initialized with model=%s, test_mode=%s (stub implementation)",
            model_path,
            test_mode,
        )

        # Internal state for moving test point
        self._test_x: Optional[float] = None
        self._test_y: Optional[float] = None
        self._direction: int = 1  # 1 -> right, -1 -> left
        self._step: int = 20
        self._margin: int = 40

    def detect(self, frame) -> Tuple[bool, Tuple[int, int]]:
        """
        Returns test coordinates while test_mode is enabled.
        Later this method should be replaced with real YOLO/HDR pipeline.
        """
        if frame is None:
            self.logger.error("Detector received empty frame")
            return False, (0, 0)

        height, width = frame.shape[:2]

        if not self.test_mode:
            # Simple center point stub (fallback)
            center_x = width // 2
            center_y = height // 2
            self.logger.debug("Stub detection (center): (%s, %s)", center_x, center_y)
            return True, (center_x, center_y)

        # Test mode: move point horizontally across the frame and bounce from edges
        if self._test_x is None or self._test_y is None:
            # Initial position: left quarter horizontally, center vertically
            self._test_x = max(self._margin, width * 0.25)
            self._test_y = height / 2.0
            self.logger.debug(
                "Test detector initial position: (%.1f, %.1f)",
                self._test_x,
                self._test_y,
            )
        else:
            self._test_x += self._direction * self._step
            if self._test_x >= width - self._margin:
                self._test_x = width - self._margin
                self._direction = -1
            elif self._test_x <= self._margin:
                self._test_x = self._margin
                self._direction = 1

        x = int(self._test_x)
        y = int(self._test_y)
        self.logger.debug("Test detector position: (%s, %s)", x, y)
        return True, (x, y)
