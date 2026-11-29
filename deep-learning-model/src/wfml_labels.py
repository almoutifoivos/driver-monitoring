
"""Label and geometry helpers for the WF-ML experiment.

Drowsiness labels follow the current thesis logic:
  * open eyes -> alert, unless inside a long closure or a yawn;
  * a fully-closed eye interval >= 0.8 s expanded to the enclosing blink -> drowsy;
  * blinks and transitions are ignored for eye state;
  * annotated yawn intervals -> yawning.

The two drowsiness targets are independent (multi-label), so a frame can be both
drowsy and yawning.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from wfml_config import (
    CLOSURE_SECONDS,
    DMD_ALERT_MAX_MAR,
    DMD_YAW_MIN_MAR,
)

LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
MOUTH = (61, 37, 13, 291, 14, 84)

YAWN_TYPES = ("yawning/Yawning with hand", "yawning/Yawning without hand")


def sanitize_key(key: str, max_length: int = 90) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z]+", "_", key).strip("_")
    return cleaned[-max_length:]


def load_openlabel(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["openlabel"]


def _intervals(data: dict) -> dict[str, list[dict]]:
    intervals: dict[str, list[dict]] = {}
    for action in data.get("actions", {}).values():
        action_type = action.get("type", "")
        intervals.setdefault(action_type, []).extend(action.get("frame_intervals", []))
    return intervals


def drowsiness_labels(data: dict, fps: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return (eye_label, in_yawn).

    eye_label: 0 = open, 1 = drowsy closure, -1 = ignore (blink/transition).
    in_yawn: boolean mask for annotated yawn intervals.
    """
    frame_end = int(data["frame_intervals"][0]["frame_end"])
    eye_label = np.full(frame_end + 1, -1, dtype=np.int8)
    intervals = _intervals(data)

    for interval in intervals.get("eyes_state/open", []):
        start = max(0, int(interval["frame_start"]))
        end = min(frame_end, int(interval["frame_end"]))
        if end >= start:
            eye_label[start:end + 1] = 0

    blinks = intervals.get("blinks/blinking", [])
    for interval in blinks:
        start = max(0, int(interval["frame_start"]))
        end = min(frame_end, int(interval["frame_end"]))
        if end >= start:
            eye_label[start:end + 1] = -1

    for interval in intervals.get("eyes_state/close", []):
        start = max(0, int(interval["frame_start"]))
        end = min(frame_end, int(interval["frame_end"]))
        if end < start:
            continue
        duration = (end - start + 1) / max(fps, 1e-6)
        if duration < CLOSURE_SECONDS:
            continue
        host = next(
            (blink for blink in blinks
             if blink["frame_start"] <= start and blink["frame_end"] >= end),
            None,
        )
        target = host or interval
        target_start = max(0, int(target["frame_start"]))
        target_end = min(frame_end, int(target["frame_end"]))
        if target_end >= target_start:
            eye_label[target_start:target_end + 1] = 1

    in_yawn = np.zeros(frame_end + 1, dtype=bool)
    for name in YAWN_TYPES:
        for interval in intervals.get(name, []):
            start = max(0, int(interval["frame_start"]))
            end = min(frame_end, int(interval["frame_end"]))
            if end >= start:
                in_yawn[start:end + 1] = True

    return eye_label, in_yawn


def distraction_labels(data: dict, frame_end: Optional[int] = None) -> np.ndarray:
    """Reuse the exact label mapping used by the current V2 distraction branch."""
    from gaze_distraction import build_frame_labels

    return build_frame_labels(data, frame_end=frame_end)


def _eye_aspect_ratio(points, indices) -> float:
    p1, p2, p3, p4, p5, p6 = (points[index] for index in indices)
    horizontal = ((p1[0] - p4[0]) ** 2 + (p1[1] - p4[1]) ** 2) ** 0.5
    vertical_1 = ((p2[0] - p6[0]) ** 2 + (p2[1] - p6[1]) ** 2) ** 0.5
    vertical_2 = ((p3[0] - p5[0]) ** 2 + (p3[1] - p5[1]) ** 2) ** 0.5
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def ear_mar_from_landmarks(landmarks, width: int, height: int) -> Tuple[Optional[float], Optional[float]]:
    if not landmarks or len(landmarks) <= max(RIGHT_EYE + MOUTH):
        return None, None
    points = [(x * width, y * height) for x, y in landmarks]
    ear = (
        _eye_aspect_ratio(points, LEFT_EYE)
        + _eye_aspect_ratio(points, RIGHT_EYE)
    ) / 2.0
    mar = _eye_aspect_ratio(points, MOUTH)
    return float(ear), float(mar)


def yawn_mask_from_mar(in_yawn: bool, mar: Optional[float]) -> int:
    """Primary (V2-consistent) yawn supervision mask."""
    if mar is None:
        return 1
    if in_yawn:
        return int(mar >= DMD_YAW_MIN_MAR)
    return int(mar <= DMD_ALERT_MAX_MAR)


def driver_from_path(path: Path, root: Path) -> str:
    parts = path.relative_to(root).parts
    if len(parts) < 2:
        raise ValueError(f"cannot infer driver from {path}")
    return f"{parts[0]}_{parts[1]}"


def drowsiness_session_key(path: Path, root: Path) -> str:
    relative = path.relative_to(root).with_suffix("")
    return "dmd/" + relative.as_posix()
