
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import numpy as np

MOUTH = (61, 291, 13, 14, 78, 308, 17, 0, 267, 37, 84, 314)
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)

Box = Tuple[int, int, int, int]


def _points(landmarks: Sequence, indices: Iterable[int], width: int, height: int):
    return [(landmarks[index][0] * width, landmarks[index][1] * height)
            for index in indices]


def _square_crop(frame: np.ndarray, points, pad: float) -> Optional[np.ndarray]:
    height, width = frame.shape[:2]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * pad)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    left = int(max(0, cx - side / 2.0))
    top = int(max(0, cy - side / 2.0))
    right = int(min(width, cx + side / 2.0))
    bottom = int(min(height, cy + side / 2.0))
    if right - left < 8 or bottom - top < 8:
        return None
    return frame[top:bottom, left:right]


def eye_region(frame: np.ndarray, landmarks) -> Optional[np.ndarray]:
    if not landmarks or len(landmarks) <= max(RIGHT_EYE):
        return None
    height, width = frame.shape[:2]
    points = _points(landmarks, LEFT_EYE + RIGHT_EYE, width, height)
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, (y2 - y1) * 4.0, 64.0) * 1.25

    left = int(max(0, cx - side / 2.0))
    top = int(max(0, cy - side / 2.0))
    right = int(min(width, cx + side / 2.0))
    bottom = int(min(height, cy + side / 2.0))
    if right - left < 8 or bottom - top < 8:
        return None
    return frame[top:bottom, left:right]


def mouth_region(frame: np.ndarray, landmarks, pad: float = 0.55) -> Optional[np.ndarray]:
    if not landmarks or len(landmarks) <= max(MOUTH):
        return None
    height, width = frame.shape[:2]
    points = _points(landmarks, MOUTH, width, height)
    return _square_crop(frame, points, pad)


def eye_region_from_box(frame: np.ndarray, box: Box) -> np.ndarray:
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    return frame[top + int(0.12 * height):top + int(0.56 * height),
                 left + int(0.08 * width):right - int(0.08 * width)]


def mouth_region_from_box(frame: np.ndarray, box: Box) -> np.ndarray:
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    return frame[top + int(0.56 * height):top + int(0.98 * height),
                 left + int(0.18 * width):right - int(0.18 * width)]
