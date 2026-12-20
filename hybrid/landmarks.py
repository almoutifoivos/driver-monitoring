"""EAR/MAR from MediaPipe landmark coordinates (pure Python)."""

from __future__ import annotations

import math
from typing import Sequence

# Same landmark indices as src/config.py.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
MOUTH = (61, 37, 13, 291, 14, 84)
# MediaPipe FaceMesh iris centres and eye-corner pairs (478-landmark output).
LEFT_IRIS_CENTER = 468
RIGHT_IRIS_CENTER = 473
LEFT_EYE_CORNERS = (33, 133)
RIGHT_EYE_CORNERS = (362, 263)

Point = tuple[float, float]


def _aspect_ratio(points: Sequence[Point]) -> float:
    p1, p2, p3, p4, p5, p6 = points
    horizontal = math.hypot(p1[0] - p4[0], p1[1] - p4[1])
    vertical_1 = math.hypot(p2[0] - p6[0], p2[1] - p6[1])
    vertical_2 = math.hypot(p3[0] - p5[0], p3[1] - p5[1])
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def _select(landmarks: Sequence[Sequence[float]], indices: Sequence[int]) -> list[Point]:
    return [(float(landmarks[index][0]), float(landmarks[index][1])) for index in indices]


def ears_from_landmarks(
    landmarks: Sequence[Sequence[float]] | None,
) -> tuple[float, float]:
    """Return ``(left_ear, right_ear)``; NaN when landmarks are unavailable."""
    if landmarks is None or len(landmarks) <= max(max(LEFT_EYE), max(RIGHT_EYE)):
        return float("nan"), float("nan")
    try:
        left = _aspect_ratio(_select(landmarks, LEFT_EYE))
        right = _aspect_ratio(_select(landmarks, RIGHT_EYE))
    except (IndexError, TypeError, ValueError):
        return float("nan"), float("nan")
    return left, right


def ear_from_landmarks(landmarks: Sequence[Sequence[float]] | None) -> float:
    """Canonical mean left/right EAR, matching the rule pipeline everywhere."""
    left, right = ears_from_landmarks(landmarks)
    if math.isnan(left) or math.isnan(right):
        return float("nan")
    return (left + right) / 2.0


def mar_from_landmarks(landmarks: Sequence[Sequence[float]] | None) -> float:
    """MAR from mouth landmarks, matching the rule pipeline."""
    if landmarks is None or len(landmarks) <= max(MOUTH):
        return float("nan")
    try:
        return _aspect_ratio(_select(landmarks, MOUTH))
    except (IndexError, TypeError, ValueError):
        return float("nan")


def gaze_from_landmarks(
    landmarks: Sequence[Sequence[float]] | None,
    width: float = 1.0,
    height: float = 1.0,
) -> tuple[float, float]:
    """Return normalised horizontal/vertical iris offsets from eye centres.

    Each eye's iris-centre offset from the midpoint of its inner/outer eye
    corners is divided by that eye's corner-to-corner width, then the two eyes
    are averaged.  The result is dimensionless and scale-invariant (units:
    eye widths).  Missing iris/eye landmarks or degenerate eye width return
    ``(nan, nan)``.
    """
    indexes = (
        LEFT_IRIS_CENTER, RIGHT_IRIS_CENTER,
        *LEFT_EYE_CORNERS, *RIGHT_EYE_CORNERS,
    )
    if landmarks is None or len(landmarks) <= max(indexes):
        return float("nan"), float("nan")
    width = float(width)
    height = float(height)
    if not math.isfinite(width) or not math.isfinite(height) or width <= 0 or height <= 0:
        return float("nan"), float("nan")

    def offset(
        iris_index: int, corner_a: int, corner_b: int
    ) -> tuple[float, float]:
        ix = float(landmarks[iris_index][0]) * width
        iy = float(landmarks[iris_index][1]) * height
        ax = float(landmarks[corner_a][0]) * width
        ay = float(landmarks[corner_a][1]) * height
        bx = float(landmarks[corner_b][0]) * width
        by = float(landmarks[corner_b][1]) * height
        if not all(math.isfinite(v) for v in (ix, iy, ax, ay, bx, by)):
            return float("nan"), float("nan")
        eye_width = math.hypot(ax - bx, ay - by)
        if eye_width <= 1e-6:
            return float("nan"), float("nan")
        centre_x = (ax + bx) / 2.0
        centre_y = (ay + by) / 2.0
        return (ix - centre_x) / eye_width, (iy - centre_y) / eye_width

    try:
        left_x, left_y = offset(LEFT_IRIS_CENTER, *LEFT_EYE_CORNERS)
        right_x, right_y = offset(RIGHT_IRIS_CENTER, *RIGHT_EYE_CORNERS)
    except (IndexError, TypeError, ValueError):
        return float("nan"), float("nan")
    if not all(math.isfinite(v) for v in (left_x, left_y, right_x, right_y)):
        return float("nan"), float("nan")
    return (left_x + right_x) / 2.0, (left_y + right_y) / 2.0
