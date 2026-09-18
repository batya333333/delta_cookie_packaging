"""
platform_mark.py — платформа в кадре верхней камеры.

На платформе жёлтая изолента: самое насыщенное жёлтое пятно кадра с оттенком
H 23…42 (печенье рыжее: H 12…21, поэтому отсекается по оттенку). Используется
для наведения замкнутым контуром: где метка, там и платформа.
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def find_mark(img: np.ndarray, near: Optional[tuple] = None) -> Optional[dict]:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    best = None
    for lo in ((23, 125, 150), (23, 105, 130)):          # сначала строго, потом мягче (у пола лента темнее)
        mask = cv2.inRange(hsv, lo, (42, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            a = cv2.contourArea(c)
            if a < 60:
                continue
            m = cv2.moments(c)
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
            x, y, w, h = cv2.boundingRect(c)
            inside = mask[y:y + h, x:x + w] > 0
            hue = float(np.median(hsv[y:y + h, x:x + w, 0][inside])) if inside.any() else 0.0
            if hue < 23:
                continue
            d = float(np.hypot(cx - near[0], cy - near[1])) if near is not None else 0.0
            score = a - 2.0 * d
            if best is None or score > best[0]:
                best = (score, cx, cy, a, (x, y, w, h), hue)
        if best is not None:
            break
    if best is None:
        return None
    _, cx, cy, a, bb, hue = best
    return {"cx": round(cx, 1), "cy": round(cy, 1), "area": float(a), "bbox": [int(v) for v in bb], "hue": round(hue)}
