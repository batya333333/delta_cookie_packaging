import logging
import sys
import time
import json
from typing import Any, Dict, Optional

try:
    import serial  # type: ignore
except ImportError:  # pragma: no cover - pyserial missing
    serial = None


class _SerialSimulator:
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.buffer = []

    def write(self, data: bytes) -> None:
        self.buffer.append(data)
        self.logger.debug("Simulated write: %s", data.decode().strip())

    def close(self) -> None:
        self.logger.info("Simulated serial connection closed")


class SerialInterface:
    def __init__(
        self,
        port: Optional[str] = None,
        baud: int = 115200,
        simulate: Optional[bool] = None,
    ):
        self.logger = logging.getLogger(__name__)
        self.port = port or self._default_port()
        self.baud = baud
        self.simulate = simulate
        self.ser = None

        self._connect()

    def _default_port(self) -> str:
        if sys.platform == "darwin":
            return "/dev/tty.usbmodem12301"
        return "/dev/ttyUSB0"

    def _connect(self) -> None:
        if self.simulate:
            self._start_simulator("Simulation forced via parameter")
            return

        if serial is None:
            self._start_simulator("pyserial is not available")
            return

        try:
            self.logger.info("Connecting to serial port %s @ %s", self.port, self.baud)
            self.ser = serial.Serial(self.port, self.baud, timeout=1)
            time.sleep(2)
            self.logger.info("Serial connection established")
        except Exception as exc:
            self.logger.warning(
                "Serial connection failed (%s). Falling back to simulator.", exc
            )
            if self.simulate is False:
                raise
            self._start_simulator(str(exc))

    def _start_simulator(self, reason: str) -> None:
        self.ser = _SerialSimulator(self.logger)
        self.logger.info("Serial simulator started (%s)", reason)

    def send_angles(self, a1: float, a2: float, a3: float) -> None:
        if self.ser is None:
            self.logger.error("Serial interface is not initialized")
            return
        msg = f"{a1:.3f},{a2:.3f},{a3:.3f}\n"
        self.logger.debug("Sending angles: %s", msg.strip())
        self.ser.write(msg.encode())

    def send_json(self, payload: Dict[str, Any]) -> None:
        """
        Отправка JSON-команды, совместимой с прошивкой Arduino_test_yprav.ino.
        Пример payload:
        {"type": "move", "x": 150, "y": 150, "z": 50}
        """
        if self.ser is None:
            self.logger.error("Serial interface is not initialized")
            return
        msg = json.dumps(payload, separators=(",", ":")) + "\n"
        self.logger.debug("Sending JSON: %s", msg.strip())
        self.ser.write(msg.encode())

    def close(self) -> None:
        if hasattr(self.ser, "close") and self.ser is not None:
            self.ser.close()
            self.logger.info("Serial interface closed")
