import serial
import time


class SerialInterface:
    def __init__(self, port="/dev/ttyUSB0", baud=115200):
        self.ser = serial.Serial(port, baud, timeout=1)
        time.sleep(2)

    def send_angles(self, a1, a2, a3):
        msg = f"{a1},{a2},{a3}\n"
        self.ser.write(msg.encode())
