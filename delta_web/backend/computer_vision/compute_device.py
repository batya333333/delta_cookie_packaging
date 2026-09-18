"""
compute_device.py — на чём считать нейросеть: CPU, GPU или Apple-ускоритель.

Один модуль знает всё про устройства: что доступно на этой машине,
как это назвать по-человечески и что передать в ultralytics.
Им пользуются и GUI (выпадающий список + подпись в HUD), и CLI (--device).

Про MLX — честно:
    ultralytics 8.x умеет ровно три бэкенда — cpu, cuda (NVIDIA) и mps
    (GPU Apple через Metal). Устройства "mlx" в нём нет: на device="mlx"
    он отвечает ValueError. MLX — отдельный фреймворк Apple со своим
    форматом весов, чтобы гонять на нём YOLO, нужен порт модели, а не флаг.
    Поэтому mlx показан в списке, но помечен недоступным с объяснением.
    Если однажды появится рабочий MLX-бэкенд, его достаточно подключить
    в _mlx_backend() — остальной код менять не придётся.

    На Apple Silicon нужное ускорение даёт именно mps: на этом проекте
    10 мс/кадр против 45 мс на cpu.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Optional

try:
    import torch
except ImportError:
    torch = None


AUTO = "auto"
CPU = "cpu"
MPS = "mps"
CUDA = "cuda"
MLX = "mlx"

DEVICE_ORDER = (AUTO, CPU, MPS, CUDA, MLX)


@dataclass
class DeviceInfo:
    key: str                      # auto | cpu | mps | cuda | mlx
    label: str                    # что показать человеку
    available: bool
    note: str = ""                # пояснение / причина недоступности
    torch_device: Optional[str] = None   # что уходит в ultralytics

    def menu_text(self) -> str:
        return self.label if self.available else f"{self.label} — недоступно"


def _mlx_backend():
    """
    Хук под будущий MLX-бэкенд для YOLO.
    Сейчас его не существует: ultralytics MLX не поддерживает.
    """
    return None


def detect_devices() -> list[DeviceInfo]:
    """Полный список устройств с отметкой доступности — как есть на этой машине."""
    devices: list[DeviceInfo] = []

    if torch is None:
        devices.append(DeviceInfo(AUTO, "Авто", False,
                                  "не установлен torch (pip install ultralytics)"))
        devices.append(DeviceInfo(CPU, "CPU", False, "не установлен torch"))
        devices.append(DeviceInfo(MPS, "GPU Apple (mps)", False, "не установлен torch"))
        devices.append(DeviceInfo(CUDA, "GPU NVIDIA (cuda)", False, "не установлен torch"))
        devices.append(DeviceInfo(MLX, "Apple MLX", False, "не установлен torch"))
        return devices

    mps_ok = bool(getattr(torch.backends, "mps", None)
                  and torch.backends.mps.is_available())
    cuda_ok = torch.cuda.is_available()

    devices.append(DeviceInfo(
        AUTO, "Авто (быстрое доступное)", True,
        "выбирает GPU, если он есть, иначе CPU", None))

    devices.append(DeviceInfo(
        CPU, "CPU", True,
        "работает везде, но медленнее GPU", CPU))

    devices.append(DeviceInfo(
        MPS, "GPU Apple (mps)", mps_ok,
        "Metal на Apple Silicon — самый быстрый вариант на Mac" if mps_ok
        else "Metal недоступен: нужен Mac на Apple Silicon и torch с поддержкой mps",
        MPS if mps_ok else None))

    if cuda_ok:
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "cuda:0"
        devices.append(DeviceInfo(CUDA, f"GPU NVIDIA ({name})", True,
                                  "CUDA-ускорение", "cuda:0"))
    else:
        devices.append(DeviceInfo(CUDA, "GPU NVIDIA (cuda)", False,
                                  "видеокарта NVIDIA с CUDA не найдена"))

    mlx_installed = importlib.util.find_spec("mlx") is not None
    devices.append(DeviceInfo(
        MLX, "Apple MLX", _mlx_backend() is not None,
        "пакет mlx установлен, но ultralytics не умеет через него считать — "
        "нужен MLX-порт весов YOLO; на Apple Silicon используй «GPU Apple (mps)»"
        if mlx_installed else
        "ultralytics поддерживает только cpu / cuda / mps; "
        "для ускорения на Mac выбери «GPU Apple (mps)»"))

    return devices


def get_device(key: str) -> Optional[DeviceInfo]:
    for info in detect_devices():
        if info.key == key:
            return info
    return None


def best_available() -> str:
    """Ключ самого быстрого доступного устройства."""
    devices = {d.key: d for d in detect_devices()}
    for key in (CUDA, MPS):
        if devices.get(key) and devices[key].available:
            return key
    return CPU


def resolve(key: str) -> tuple[str, str, Optional[str]]:
    """
    Ключ из GUI → (torch_device, подпись, предупреждение).

    Недоступное устройство молча не подменяется: возвращается
    предупреждение, чтобы GUI и CLI могли его показать.
    """
    key = (key or AUTO).lower()
    devices = {d.key: d for d in detect_devices()}

    if key == AUTO:
        chosen = best_available()
        info = devices[chosen]
        return info.torch_device or CPU, f"Авто → {info.label}", None

    info = devices.get(key)
    if info is None:
        fallback = best_available()
        return (devices[fallback].torch_device or CPU,
                devices[fallback].label,
                f"Неизвестное устройство {key!r}, взято {fallback}")

    if not info.available:
        fallback = best_available()
        return (devices[fallback].torch_device or CPU,
                devices[fallback].label,
                f"{info.label}: {info.note}. Переключаюсь на {devices[fallback].label}")

    return info.torch_device or CPU, info.label, None


def summary() -> str:
    """Однострочный отчёт для консоли."""
    parts = []
    for d in detect_devices():
        if d.key == AUTO:
            continue
        parts.append(f"{d.key}={'да' if d.available else 'нет'}")
    return "  ".join(parts)


# Один замок на весь инференс torch в процессе: две модели (верхняя камера и камера
# платформы) из разных потоков на MPS роняют процесс без трассировки.
import threading as _threading
INFER_LOCK = _threading.RLock()
