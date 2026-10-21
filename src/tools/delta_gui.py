"""
DELTA ROBOT LAPTOP GUI
RoboCookie Python Controller 🍪🤖

Интерфейс для Arduino-кода Delta Robot Controller через Serial.

Установка зависимости:
    pip install pyserial

Запуск:
    python delta_robot_laptop_gui.py

Важно:
- В Arduino Serial Monitor закрой порт, иначе Python не сможет подключиться.
- Baudrate должен совпадать с Arduino-кодом: 115200.
- Перед координатными движениями нажми SetPos, чтобы синхронизировать текущую физическую позицию.
- В твоей прошивке Z меньше = выше, Z больше = ниже.
"""

import json
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None


BAUDRATE = 115200
READ_TIMEOUT = 0.1


class DeltaSerial:
    def __init__(self, on_line):
        self.ser = None
        self.on_line = on_line
        self.reader_thread = None
        self.running = False
        self.lock = threading.Lock()

    def ports(self):
        if list_ports is None:
            return []
        return [p.device for p in list_ports.comports()]

    def connect(self, port, baudrate=BAUDRATE):
        if serial is None:
            raise RuntimeError("pyserial не установлен. Выполни: pip install pyserial")

        self.disconnect()
        self.ser = serial.Serial(port, baudrate=baudrate, timeout=READ_TIMEOUT)

        # Arduino часто перезагружается при открытии порта.
        time.sleep(2.0)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

        self.running = True
        self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.reader_thread.start()

    def disconnect(self):
        self.running = False
        if self.reader_thread and self.reader_thread.is_alive():
            self.reader_thread.join(timeout=0.5)
        self.reader_thread = None

        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None

    def is_connected(self):
        return self.ser is not None and self.ser.is_open

    def send_line(self, line):
        if not self.is_connected():
            raise RuntimeError("Порт не подключен")

        if not line.endswith("\n"):
            line += "\n"

        with self.lock:
            self.ser.write(line.encode("utf-8"))
            self.ser.flush()

    def send_json(self, payload):
        self.send_line(json.dumps(payload, separators=(",", ":")))

    def _reader_loop(self):
        while self.running and self.ser is not None:
            try:
                raw = self.ser.readline()
                if not raw:
                    continue
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    self.on_line(line)
            except Exception as exc:
                self.on_line(f"[SERIAL_ERROR] {exc}")
                time.sleep(0.2)


class DeltaRobotGUI(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("Delta Robot Controller — Laptop GUI")
        self.geometry("1060x760")
        self.minsize(980, 680)

        self.inbox = queue.Queue()
        self.delta = DeltaSerial(self._enqueue_line)

        self.current_pos = {"x": 0.0, "y": 0.0, "z": 700.0}
        self.synced = False
        self.moving = False

        self._build_ui()
        self._refresh_ports()
        self._poll_inbox()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # =====================================================
    # UI
    # =====================================================
    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(4, weight=1)

        self._build_connection_frame()
        self._build_pose_frame()
        self._build_motion_frame()
        self._build_raw_grip_frame()
        self._build_log_frame()

    def _build_connection_frame(self):
        frame = ttk.LabelFrame(self, text="Подключение")
        frame.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 5))

        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="COM-порт:").grid(row=0, column=0, padx=6, pady=8, sticky="w")

        self.port_var = tk.StringVar()
        self.port_combo = ttk.Combobox(frame, textvariable=self.port_var, width=25, state="readonly")
        self.port_combo.grid(row=0, column=1, padx=6, pady=8, sticky="w")

        ttk.Button(frame, text="Обновить", command=self._refresh_ports).grid(row=0, column=2, padx=6, pady=8)
        self.connect_btn = ttk.Button(frame, text="Подключить", command=self._toggle_connect)
        self.connect_btn.grid(row=0, column=3, padx=6, pady=8)

        ttk.Label(frame, text="Speed:").grid(row=0, column=4, padx=(20, 4), pady=8, sticky="e")
        self.speed_var = tk.StringVar(value="600")
        ttk.Entry(frame, textvariable=self.speed_var, width=8).grid(row=0, column=5, padx=4, pady=8)
        ttk.Button(frame, text="Set speed", command=self._send_speed).grid(row=0, column=6, padx=6, pady=8)

        self.connection_status_var = tk.StringVar(value="Не подключено")
        ttk.Label(frame, textvariable=self.connection_status_var).grid(row=0, column=7, padx=(20, 8), pady=8, sticky="e")

    def _build_pose_frame(self):
        frame = ttk.LabelFrame(self, text="Координаты / синхронизация")
        frame.grid(row=1, column=0, sticky="ew", padx=10, pady=5)

        for i in range(12):
            frame.columnconfigure(i, weight=0)
        frame.columnconfigure(11, weight=1)

        self.x_var = tk.StringVar(value="0")
        self.y_var = tk.StringVar(value="0")
        self.z_var = tk.StringVar(value="700")

        ttk.Label(frame, text="X:").grid(row=0, column=0, padx=(8, 3), pady=8)
        ttk.Entry(frame, textvariable=self.x_var, width=9).grid(row=0, column=1, padx=3, pady=8)

        ttk.Label(frame, text="Y:").grid(row=0, column=2, padx=(8, 3), pady=8)
        ttk.Entry(frame, textvariable=self.y_var, width=9).grid(row=0, column=3, padx=3, pady=8)

        ttk.Label(frame, text="Z:").grid(row=0, column=4, padx=(8, 3), pady=8)
        ttk.Entry(frame, textvariable=self.z_var, width=9).grid(row=0, column=5, padx=3, pady=8)

        ttk.Button(frame, text="SetPos / Sync", command=self._setpos).grid(row=0, column=6, padx=8, pady=8)
        ttk.Button(frame, text="Move absolute", command=self._move_absolute).grid(row=0, column=7, padx=8, pady=8)
        ttk.Button(frame, text="Home 0,0,700", command=self._home).grid(row=0, column=8, padx=8, pady=8)
        ttk.Button(frame, text="Status", command=self._status).grid(row=0, column=9, padx=8, pady=8)
        ttk.Button(frame, text="STOP", command=self._stop).grid(row=0, column=10, padx=8, pady=8)

        self.pose_status_var = tk.StringVar(value="Pose: x=0 y=0 z=700 | synced=false | moving=false")
        ttk.Label(frame, textvariable=self.pose_status_var).grid(row=1, column=0, columnspan=12, sticky="w", padx=8, pady=(0, 8))

    def _build_motion_frame(self):
        frame = ttk.LabelFrame(self, text="Движение в координатах после SetPos")
        frame.grid(row=2, column=0, sticky="ew", padx=10, pady=5)

        for i in range(10):
            frame.columnconfigure(i, weight=1)

        ttk.Label(frame, text="XY шаг, мм:").grid(row=0, column=0, padx=6, pady=6, sticky="e")
        self.xy_step_var = tk.StringVar(value="20")
        ttk.Entry(frame, textvariable=self.xy_step_var, width=8).grid(row=0, column=1, padx=6, pady=6, sticky="w")

        ttk.Label(frame, text="Z шаг, мм:").grid(row=0, column=2, padx=6, pady=6, sticky="e")
        self.z_step_var = tk.StringVar(value="20")
        ttk.Entry(frame, textvariable=self.z_step_var, width=8).grid(row=0, column=3, padx=6, pady=6, sticky="w")

        ttk.Label(frame, text="Z меньше = выше").grid(row=0, column=4, columnspan=2, padx=6, pady=6, sticky="w")

        buttons = ttk.Frame(frame)
        buttons.grid(row=1, column=0, columnspan=10, pady=8)

        # Раскладка как джойстик: Y+ сверху, Y- снизу, X- слева, X+ справа.
        ttk.Button(buttons, text="↖ X- Y+", width=12, command=lambda: self._nudge_xy(-1, +1)).grid(row=0, column=0, padx=4, pady=4)
        ttk.Button(buttons, text="↑ Y+", width=12, command=lambda: self._nudge_xy(0, +1)).grid(row=0, column=1, padx=4, pady=4)
        ttk.Button(buttons, text="↗ X+ Y+", width=12, command=lambda: self._nudge_xy(+1, +1)).grid(row=0, column=2, padx=4, pady=4)
        ttk.Button(buttons, text="Z ↑", width=12, command=lambda: self._nudge_z(-1)).grid(row=0, column=3, padx=14, pady=4)

        ttk.Button(buttons, text="← X-", width=12, command=lambda: self._nudge_xy(-1, 0)).grid(row=1, column=0, padx=4, pady=4)
        ttk.Button(buttons, text="● Status", width=12, command=self._status).grid(row=1, column=1, padx=4, pady=4)
        ttk.Button(buttons, text="X+ →", width=12, command=lambda: self._nudge_xy(+1, 0)).grid(row=1, column=2, padx=4, pady=4)
        ttk.Button(buttons, text="STOP", width=12, command=self._stop).grid(row=1, column=3, padx=14, pady=4)

        ttk.Button(buttons, text="↙ X- Y-", width=12, command=lambda: self._nudge_xy(-1, -1)).grid(row=2, column=0, padx=4, pady=4)
        ttk.Button(buttons, text="↓ Y-", width=12, command=lambda: self._nudge_xy(0, -1)).grid(row=2, column=1, padx=4, pady=4)
        ttk.Button(buttons, text="↘ X+ Y-", width=12, command=lambda: self._nudge_xy(+1, -1)).grid(row=2, column=2, padx=4, pady=4)
        ttk.Button(buttons, text="Z ↓", width=12, command=lambda: self._nudge_z(+1)).grid(row=2, column=3, padx=14, pady=4)

        ttk.Button(buttons, text="Simple u", width=12, command=lambda: self._send_simple("u")).grid(row=0, column=4, padx=4, pady=4)
        ttk.Button(buttons, text="Simple l", width=12, command=lambda: self._send_simple("l")).grid(row=1, column=4, padx=4, pady=4)
        ttk.Button(buttons, text="Simple r", width=12, command=lambda: self._send_simple("r")).grid(row=1, column=5, padx=4, pady=4)
        ttk.Button(buttons, text="Simple d", width=12, command=lambda: self._send_simple("d")).grid(row=2, column=4, padx=4, pady=4)

    def _build_raw_grip_frame(self):
        frame = ttk.LabelFrame(self, text="Raw jog / Gripper")
        frame.grid(row=3, column=0, sticky="ew", padx=10, pady=5)

        ttk.Label(frame, text="Motor:").grid(row=0, column=0, padx=6, pady=8)
        self.raw_motor_var = tk.StringVar(value="0")
        raw_motor = ttk.Combobox(
            frame,
            textvariable=self.raw_motor_var,
            values=["0", "1", "2", "3"],
            width=5,
            state="readonly",
        )
        raw_motor.grid(row=0, column=1, padx=6, pady=8)
        ttk.Label(frame, text="0 = all").grid(row=0, column=2, padx=4, pady=8)

        ttk.Label(frame, text="Steps:").grid(row=0, column=3, padx=(20, 6), pady=8)
        self.raw_steps_var = tk.StringVar(value="80")
        ttk.Entry(frame, textvariable=self.raw_steps_var, width=9).grid(row=0, column=4, padx=6, pady=8)

        ttk.Button(frame, text="Raw -", command=lambda: self._raw_jog(-1)).grid(row=0, column=5, padx=6, pady=8)
        ttk.Button(frame, text="Raw +", command=lambda: self._raw_jog(+1)).grid(row=0, column=6, padx=6, pady=8)
        ttk.Button(frame, text="Motor test", command=self._test).grid(row=0, column=7, padx=(20, 6), pady=8)

        ttk.Label(frame, text="Gripper angle:").grid(row=0, column=8, padx=(30, 6), pady=8)
        self.grip_var = tk.StringVar(value="90")
        ttk.Scale(frame, from_=0, to=180, orient="horizontal", command=self._on_grip_scale).grid(row=0, column=9, padx=6, pady=8, sticky="ew")
        ttk.Entry(frame, textvariable=self.grip_var, width=6).grid(row=0, column=10, padx=6, pady=8)
        ttk.Button(frame, text="Set grip", command=self._grip).grid(row=0, column=11, padx=6, pady=8)

        frame.columnconfigure(9, weight=1)

    def _build_log_frame(self):
        frame = ttk.LabelFrame(self, text="Лог Serial")
        frame.grid(row=4, column=0, sticky="nsew", padx=10, pady=(5, 10))

        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        self.log_text = tk.Text(frame, height=16, wrap="word")
        self.log_text.grid(row=0, column=0, sticky="nsew")

        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self.log_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set)

        bottom = ttk.Frame(frame)
        bottom.grid(row=1, column=0, columnspan=2, sticky="ew", pady=6)
        bottom.columnconfigure(0, weight=1)

        self.manual_var = tk.StringVar()
        ttk.Entry(bottom, textvariable=self.manual_var).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ttk.Button(bottom, text="Send raw line", command=self._send_manual_line).grid(row=0, column=1, padx=6)
        ttk.Button(bottom, text="Clear log", command=lambda: self.log_text.delete("1.0", "end")).grid(row=0, column=2, padx=6)

    # =====================================================
    # Helpers
    # =====================================================
    def _enqueue_line(self, line):
        self.inbox.put(line)

    def _poll_inbox(self):
        try:
            while True:
                line = self.inbox.get_nowait()
                self._handle_line(line)
        except queue.Empty:
            pass
        self.after(50, self._poll_inbox)

    def _handle_line(self, line):
        self._log_rx(line)

        # Arduino иногда шлёт обычный текст help-меню, не только JSON.
        if not (line.startswith("{") and line.endswith("}")):
            return

        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            return

        if data.get("event") == "done":
            self.moving = False
            self._update_pose_status()
            return

        if "synced" in data:
            self.synced = bool(data["synced"])
        if "moving" in data:
            self.moving = bool(data["moving"])

        if data.get("status") == "position_synced":
            self.synced = True
            self.moving = False

        if data.get("status") == "moving":
            self.moving = True

        if data.get("status") in {"stopped", "raw_moving"}:
            self.synced = False
            if data.get("status") == "stopped":
                self.moving = False

        for key in ("x", "y", "z"):
            if key in data:
                try:
                    self.current_pos[key] = float(data[key])
                except (TypeError, ValueError):
                    pass

        # Если команда move принята, Arduino часто возвращает только z.
        # Полные x/y обновляем локально при отправке команды.
        self._update_pose_status()

    def _update_pose_status(self):
        self.pose_status_var.set(
            f"Pose: x={self.current_pos['x']:.2f} "
            f"y={self.current_pos['y']:.2f} "
            f"z={self.current_pos['z']:.2f} | "
            f"synced={str(self.synced).lower()} | "
            f"moving={str(self.moving).lower()}"
        )

    def _log(self, prefix, line):
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{timestamp}] {prefix} {line}\n")
        self.log_text.see("end")

    def _log_tx(self, line):
        self._log("TX>", line)

    def _log_rx(self, line):
        self._log("RX<", line)

    def _require_connected(self):
        if not self.delta.is_connected():
            messagebox.showwarning("Нет подключения", "Сначала подключи Arduino COM-порт.")
            return False
        return True

    def _float_from(self, var, name):
        text = var.get().strip().replace(",", ".")
        try:
            return float(text)
        except ValueError:
            raise ValueError(f"Некорректное число в поле {name}: {text}")

    def _int_from(self, var, name):
        text = var.get().strip()
        try:
            return int(text)
        except ValueError:
            raise ValueError(f"Некорректное целое число в поле {name}: {text}")

    def _send_json(self, payload):
        if not self._require_connected():
            return False
        try:
            line = json.dumps(payload, separators=(",", ":"))
            self.delta.send_line(line)
            self._log_tx(line)
            return True
        except Exception as exc:
            messagebox.showerror("Ошибка отправки", str(exc))
            return False

    def _send_simple(self, cmd):
        if not self._require_connected():
            return
        try:
            self.delta.send_line(cmd)
            self._log_tx(cmd)
        except Exception as exc:
            messagebox.showerror("Ошибка отправки", str(exc))

    # =====================================================
    # Connection
    # =====================================================
    def _refresh_ports(self):
        ports = self.delta.ports()
        self.port_combo["values"] = ports
        if ports and not self.port_var.get():
            self.port_var.set(ports[0])
        if not ports:
            self.port_var.set("")

    def _toggle_connect(self):
        if self.delta.is_connected():
            self.delta.disconnect()
            self.connect_btn.configure(text="Подключить")
            self.connection_status_var.set("Не подключено")
            self._log("INFO", "Disconnected")
            return

        port = self.port_var.get().strip()
        if not port:
            messagebox.showwarning("Порт не выбран", "Выбери COM-порт Arduino.")
            return

        try:
            self.delta.connect(port, BAUDRATE)
            self.connect_btn.configure(text="Отключить")
            self.connection_status_var.set(f"Подключено: {port} @ {BAUDRATE}")
            self._log("INFO", f"Connected to {port} @ {BAUDRATE}")
        except Exception as exc:
            messagebox.showerror("Ошибка подключения", str(exc))

    # =====================================================
    # Commands
    # =====================================================
    def _setpos(self):
        try:
            x = self._float_from(self.x_var, "X")
            y = self._float_from(self.y_var, "Y")
            z = self._float_from(self.z_var, "Z")
        except ValueError as exc:
            messagebox.showerror("Ошибка", str(exc))
            return

        if self._send_json({"type": "setpos", "x": x, "y": y, "z": z}):
            self.current_pos.update({"x": x, "y": y, "z": z})
            self._update_pose_status()

    def _move_absolute(self):
        try:
            x = self._float_from(self.x_var, "X")
            y = self._float_from(self.y_var, "Y")
            z = self._float_from(self.z_var, "Z")
        except ValueError as exc:
            messagebox.showerror("Ошибка", str(exc))
            return

        if self._send_json({"type": "move", "x": x, "y": y, "z": z}):
            self.current_pos.update({"x": x, "y": y, "z": z})
            self.moving = True
            self._update_pose_status()

    def _nudge_xy(self, sx, sy):
        try:
            step = self._float_from(self.xy_step_var, "XY шаг")
        except ValueError as exc:
            messagebox.showerror("Ошибка", str(exc))
            return

        dx = sx * step
        dy = sy * step
        payload = {"type": "nudge"}
        if dx:
            payload["dx"] = dx
        if dy:
            payload["dy"] = dy

        if self._send_json(payload):
            self.current_pos["x"] += dx
            self.current_pos["y"] += dy
            self.moving = True
            self._update_pose_status()

    def _nudge_z(self, sz):
        try:
            step = self._float_from(self.z_step_var, "Z шаг")
        except ValueError as exc:
            messagebox.showerror("Ошибка", str(exc))
            return

        # В прошивке dz < 0 = вверх, dz > 0 = вниз.
        dz = sz * step
        if self._send_json({"type": "nudge", "dz": dz}):
            self.current_pos["z"] += dz
            self.moving = True
            self._update_pose_status()

    def _home(self):
        if self._send_json({"type": "home"}):
            self.current_pos.update({"x": 0.0, "y": 0.0, "z": 700.0})
            self.moving = True
            self._update_pose_status()

    def _status(self):
        self._send_json({"type": "status"})

    def _stop(self):
        self._send_json({"type": "stop"})
        self.moving = False
        self.synced = False
        self._update_pose_status()

    def _send_speed(self):
        try:
            speed = self._float_from(self.speed_var, "Speed")
        except ValueError as exc:
            messagebox.showerror("Ошибка", str(exc))
            return
        self._send_json({"type": "speed", "speed": speed})

    def _raw_jog(self, sign):
        try:
            motor = self._int_from(self.raw_motor_var, "Motor")
            steps = self._int_from(self.raw_steps_var, "Steps")
        except ValueError as exc:
            messagebox.showerror("Ошибка", str(exc))
            return

        self._send_json({"type": "raw", "motor": motor, "steps": sign * abs(steps)})
        self.synced = False
        self.moving = True
        self._update_pose_status()

    def _test(self):
        if messagebox.askyesno("Motor test", "Запустить blocking motor test? Робот будет двигать моторами по очереди."):
            self._send_json({"type": "test"})
            self.synced = False
            self.moving = True
            self._update_pose_status()

    def _on_grip_scale(self, value):
        self.grip_var.set(str(int(float(value))))

    def _grip(self):
        try:
            angle = self._float_from(self.grip_var, "Gripper angle")
        except ValueError as exc:
            messagebox.showerror("Ошибка", str(exc))
            return
        angle = max(0, min(180, angle))
        self._send_json({"type": "grip", "angle": angle})

    def _send_manual_line(self):
        line = self.manual_var.get().strip()
        if not line:
            return
        if not self._require_connected():
            return
        try:
            self.delta.send_line(line)
            self._log_tx(line)
            self.manual_var.set("")
        except Exception as exc:
            messagebox.showerror("Ошибка отправки", str(exc))

    def _on_close(self):
        try:
            self.delta.disconnect()
        finally:
            self.destroy()


if __name__ == "__main__":
    app = DeltaRobotGUI()
    app.mainloop()
