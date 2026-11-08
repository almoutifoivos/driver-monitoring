"""Shared deterministic EAR/MAR/PERCLOS rule engine.

The tuning script and (optionally) the evaluation scripts use this module so a
threshold search and the final run execute exactly the same state machine.

The input is one row per decoded video frame with the raw geometry signals.
``ear`` is the mean of the left/right eye aspect ratios in the current CSVs;
the live pipeline tests both eyes independently.  The difference is small, and
the final test evaluation always re-runs the real MediaPipe pipeline.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

FPS_DEFAULT = 29.76
GRACE_FRAMES = 5
YAWN_GRACE_FRAMES = 5
GT_NAMES = {0: "alert", 1: "drowsy", 2: "yawning"}
CLASSES = ("alert", "drowsy", "yawning")


@dataclass(frozen=True)
class RuleThresholds:
    ear: float = 0.30
    mar: float = 0.60
    yawn_duration_s: float = 1.0
    microsleep_duration_s: float = 0.40
    perclos: float = 0.15
    perclos_window_s: float = 10.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> "RuleThresholds":
        return cls(
            ear=float(values["ear"]),
            mar=float(values["mar"]),
            yawn_duration_s=float(values["yawn_duration_s"]),
            microsleep_duration_s=float(values["microsleep_duration_s"]),
            perclos=float(values["perclos"]),
            perclos_window_s=float(values.get("perclos_window_s", 10.0)),
        )


def build_ground_truth(annotation_path: Path | str, fps: float = FPS_DEFAULT) -> np.ndarray:
    """DMD OpenLABEL -> per-frame labels (-1 ignore, 0 alert, 1 drowsy, 2 yawning)."""

    data = json.loads(Path(annotation_path).read_text(encoding="utf-8"))["openlabel"]
    frame_end = int(data["frame_intervals"][0]["frame_end"])
    n = frame_end + 1
    intervals = {
        action["type"]: action.get("frame_intervals", [])
        for action in data["actions"].values()
    }

    gt = np.full(n, -1, dtype=np.int8)

    for interval in intervals.get("eyes_state/open", []):
        gt[max(0, interval["frame_start"]):min(frame_end, interval["frame_end"]) + 1] = 0

    blinks = intervals.get("blinks/blinking", [])
    for interval in blinks:
        gt[max(0, interval["frame_start"]):min(frame_end, interval["frame_end"]) + 1] = -1

    for interval in intervals.get("eyes_state/close", []):
        start = max(0, interval["frame_start"])
        end = min(frame_end, interval["frame_end"])
        if end < start:
            continue
        if (end - start + 1) / fps < 0.8:
            continue
        host = next(
            (
                blink
                for blink in blinks
                if blink["frame_start"] <= start and blink["frame_end"] >= end
            ),
            None,
        )
        target = host or interval
        gt[max(0, target["frame_start"]):min(frame_end, target["frame_end"]) + 1] = 1

    for name in ("yawning/Yawning with hand", "yawning/Yawning without hand"):
        for interval in intervals.get(name, []):
            gt[max(0, interval["frame_start"]):min(frame_end, interval["frame_end"]) + 1] = 2

    return gt


def _number(value: object) -> float:
    try:
        if value in (None, ""):
            return float("nan")
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def simulate_arrays(
    frames: Sequence[int],
    times: Sequence[float],
    ears: Sequence[float],
    mars: Sequence[float],
    thresholds: RuleThresholds,
    fps: float = FPS_DEFAULT,
) -> np.ndarray:
    """Run the exact rule state machine over precomputed per-frame signals."""

    n = len(frames)
    states = np.empty(n, dtype=object)
    dt = 1.0 / fps
    perclos_window = thresholds.perclos_window_s

    closed_start: float | None = None
    closed_duration = 0.0
    consecutive_open = 0

    yawn_start: float | None = None
    yawn_duration = 0.0
    consecutive_non_yawn = 0

    history: deque[tuple[float, bool, float]] = deque()
    closed_time = 0.0
    total_time = 0.0

    for i in range(n):
        time_s = float(times[i])
        ear = float(ears[i])
        mar = float(mars[i])
        valid = not (math.isnan(ear) or math.isnan(mar))

        eyes_closed = False
        is_yawning = False

        if valid:
            eyes_closed = ear < thresholds.ear

            if eyes_closed:
                consecutive_open = 0
                if closed_start is None:
                    closed_start = time_s
                closed_duration = time_s - closed_start
            else:
                consecutive_open += 1
                if consecutive_open >= GRACE_FRAMES:
                    closed_start = None
                    closed_duration = 0.0
                elif closed_start is not None:
                    closed_duration = time_s - closed_start

            if mar > thresholds.mar:
                consecutive_non_yawn = 0
                if yawn_start is None:
                    yawn_start = time_s
                yawn_duration = time_s - yawn_start
                is_yawning = yawn_duration > thresholds.yawn_duration_s
            else:
                consecutive_non_yawn += 1
                if consecutive_non_yawn >= YAWN_GRACE_FRAMES:
                    yawn_start = None
                    yawn_duration = 0.0
                    is_yawning = False
                elif yawn_start is not None:
                    yawn_duration = time_s - yawn_start
                    is_yawning = yawn_duration > thresholds.yawn_duration_s

            history.append((time_s, eyes_closed, dt))
            total_time += dt
            if eyes_closed:
                closed_time += dt
        else:
            # No face: the live pipeline clears every timer.
            closed_start = None
            closed_duration = 0.0
            consecutive_open = GRACE_FRAMES
            yawn_start = None
            yawn_duration = 0.0
            consecutive_non_yawn = YAWN_GRACE_FRAMES
            is_yawning = False

        cutoff = time_s - perclos_window
        while history and history[0][0] < cutoff:
            _, was_closed, duration = history.popleft()
            total_time -= duration
            if was_closed:
                closed_time -= duration

        perclos = closed_time / total_time if total_time > 1e-12 else 0.0
        microsleep = closed_duration > thresholds.microsleep_duration_s
        drowsy_perclos = perclos >= thresholds.perclos

        if is_yawning:
            state = "yawning"
        elif microsleep or drowsy_perclos:
            state = "drowsy"
        else:
            state = "alert"
        states[i] = state

    return states


def score_counts(
    frames: Sequence[int],
    states: Sequence[str],
    gt: np.ndarray,
) -> dict:
    """Counts needed for pooled accuracy / precision / recall / macro-F1."""

    counts = {
        "frames_scored": 0,
        "correct": 0,
        "tp": {name: 0 for name in CLASSES},
        "fp": {name: 0 for name in CLASSES},
        "fn": {name: 0 for name in CLASSES},
        "support": {name: 0 for name in CLASSES},
        "drowsy_fp_open": 0,
        "open_support": 0,
        "drowsy_fp_yawn": 0,
        "yawn_support": 0,
    }

    for frame, state in zip(frames, states):
        index = int(frame)
        if index < 0 or index >= len(gt):
            continue
        truth_index = int(gt[index])
        if truth_index < 0:
            continue

        truth = GT_NAMES[truth_index]
        prediction = str(state)
        counts["frames_scored"] += 1
        if truth == prediction:
            counts["correct"] += 1

        for name in CLASSES:
            if truth == name and prediction == name:
                counts["tp"][name] += 1
            if truth != name and prediction == name:
                counts["fp"][name] += 1
            if truth == name and prediction != name:
                counts["fn"][name] += 1
            if truth == name:
                counts["support"][name] += 1

        if truth == "alert":
            counts["open_support"] += 1
            if prediction == "drowsy":
                counts["drowsy_fp_open"] += 1
        if truth == "yawning":
            counts["yawn_support"] += 1
            if prediction == "drowsy":
                counts["drowsy_fp_yawn"] += 1

    return counts


def merge_counts(total: dict, part: dict) -> None:
    total["frames_scored"] += part["frames_scored"]
    total["correct"] += part["correct"]
    for name in CLASSES:
        for key in ("tp", "fp", "fn", "support"):
            total[key][name] += part[key][name]
    total["drowsy_fp_open"] += part["drowsy_fp_open"]
    total["open_support"] += part["open_support"]
    total["drowsy_fp_yawn"] += part["drowsy_fp_yawn"]
    total["yawn_support"] += part["yawn_support"]


def metrics_from_counts(counts: dict) -> dict:
    n = counts["frames_scored"]
    accuracy = counts["correct"] / n if n else 0.0

    per_class = {}
    f1s = []
    for name in CLASSES:
        tp = counts["tp"][name]
        fp = counts["fp"][name]
        fn = counts["fn"][name]
        support = counts["support"][name]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        f1s.append(f1)

    return {
        "frames_scored": n,
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1s)),
        "per_class": per_class,
        "drowsy_fp_open_eyes": (
            counts["drowsy_fp_open"] / counts["open_support"]
            if counts["open_support"]
            else 0.0
        ),
        "drowsy_fp_yawns": (
            counts["drowsy_fp_yawn"] / counts["yawn_support"]
            if counts["yawn_support"]
            else 0.0
        ),
    }
