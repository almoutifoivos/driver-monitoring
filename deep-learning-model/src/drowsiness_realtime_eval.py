"""Real-time (causal) decision-layer evaluation for the V2 multi-crop drowsiness branch.

Protocol
--------
Every score is computed from past frames only:

1. per-frame head probability from the frozen V2 ``eye_state`` / ``mouth_yawn`` heads;
2. causal trailing moving average of the probability (default 0.5 s at 3 fps);
3. causal per-session z-score, either expanding, EWMA, or a calibration phase
   (mean/std estimated on the first ``warmup`` frames of the session, then frozen
   or continued as EWMA), with a fallback mean/std taken from the inner-validation
   drivers (the warm-up frames of a session use that fallback);
4. per-label threshold tuned on inner-validation drivers only;
5. state = yawning > drowsy > alert, with an optional dwell rule that requires
   N consecutive frames of a non-alert state.

The whole-session z-score used elsewhere in the thesis is transductive (it uses
future frames), so it is reported only as an explicitly labelled upper bound.

No input artefact is modified. All outputs go under
``results/drowsiness_realtime``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Sequence

# ``wfml_config`` reads the sampling profile at import time, so a ``--profile``
# flag must be applied before the first config import.
def _preselect_profile() -> None:
    for index, argument in enumerate(sys.argv):
        if argument == "--profile" and index + 1 < len(sys.argv):
            os.environ["WFML_SAMPLING_PROFILE"] = sys.argv[index + 1]
        elif argument.startswith("--profile="):
            os.environ["WFML_SAMPLING_PROFILE"] = argument.split("=", 1)[1]


_preselect_profile()

import numpy as np
import torch

from wfml_baseline import positive_prob, primary_indices, true_state
from wfml_config import (
    CHECKPOINT_DIR,
    EWMA_HALF_LIFE_SECONDS,
    EWMA_HALF_LIFE_FRAMES,
    FOLDS_PATH,
    PROFILE_SUFFIX,
    REALTIME_DIR,
    RESULTS_DIR,
    SAMPLING_PROFILE,
    SAMPLE_FPS,
    SMOOTH_SECONDS,
    STREAM_DIR,
    THRESHOLD_GRID,
    WARMUP_SECONDS,
    WARMUP_FRAMES,
    WINDOW_FRAMES,
)
from wfml_data import load_dense_features, load_manifest
from wfml_evaluate import run_events
from wfml_metrics import binary_metrics, multiclass_report
from wfml_model import load_binary_head_checkpoint
from eye_aux import augment_eye_features, meta_from_checkpoint
from wfml_normalized_eval import normalize_by_session

WINDOW = max(1, int(WINDOW_FRAMES))
Z_GRID = tuple(round(-5.0 + 0.01 * index, 2) for index in range(1001))
STD_FLOOR = 1e-4
FPR_BUDGETS = (0.05, 0.10, 0.15)
# Event counting uses the same sustained rule as the final report table:
# a predicted event must last at least 2 samples (0.67 s at 3 fps).
EVENT_MIN_PRED_FRAMES = 2

STATE_CLASSES = ("alert", "drowsy", "yawning")
STATE_INDEX = {name: index for index, name in enumerate(STATE_CLASSES)}

OUT_DIR = REALTIME_DIR

# Primary protocol for the revised eye-state head, selected on inner validation:
# trailing smoothing + raw drowsy probability thresholded with F1 subject to an
# inner-validation false-positive budget of 0.05; yawning keeps the causal
# expanding z-score + F1/FPR<=0.05 decision rule unchanged. The old
# z_expanding_f1_fpr05 protocol is retained as a sensitivity row.
PRIMARY_PROTOCOL = "gated_ewma_raw_drowsy_z_yawning_f1_fpr05"
SECONDARY_PROTOCOL = "raw_causal_f1"
# Inner-validation safety margins for the revised eye head: multiply the inner
# F1/FPR<=0.05 raw drowsy cutoff by 1.05 and require causal EWMA z >= 0.75.
DROWSY_THRESHOLD_MULTIPLIER = 1.05
DROWSY_Z_GATE = 0.75
DROWSY_Z_GATE_TRANSFORM = "z_ewma"
OLD_GATED_THRESHOLD_MULTIPLIER = 1.15
OLD_GATED_Z_GATE = 1.0


# ---------------------------------------------------------------------------
# Causal primitives
# ---------------------------------------------------------------------------

def _session_order(rows: Sequence[dict]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["session"], []).append(index)
    return {
        key: sorted(indices, key=lambda i: int(rows[i]["frame_index"]))
        for key, indices in groups.items()
    }


def causal_smooth(rows: Sequence[dict], scores: np.ndarray, window: int) -> np.ndarray:
    """Trailing moving average per session. Only past/current frames are used."""
    output = np.asarray(scores, dtype=np.float64).copy()
    window = max(1, int(window))
    if window <= 1:
        return output
    for indices in _session_order(rows).values():
        values = np.asarray([scores[index] for index in indices], dtype=np.float64)
        running = np.concatenate(([0.0], np.cumsum(values)))
        for position, index in enumerate(indices):
            start = max(0, position + 1 - window)
            count = position + 1 - start
            output[index] = (running[position + 1] - running[start]) / count
    return output


def causal_expanding(
    rows: Sequence[dict],
    scores: np.ndarray,
    fallback_mean: float,
    fallback_std: float,
    warmup_frames: int,
) -> np.ndarray:
    """Expanding per-session z-score. Uses only past scores of the same session."""
    output = np.asarray(scores, dtype=np.float64).copy()
    fallback_std = max(float(fallback_std), STD_FLOOR)
    for indices in _session_order(rows).values():
        total = 0.0
        total_sq = 0.0
        for seen, index in enumerate(indices):
            value = float(scores[index])
            if seen >= warmup_frames and seen >= 2:
                mean = total / seen
                variance = max(total_sq / seen - mean * mean, 0.0)
                spread = math.sqrt(variance)
                if spread < STD_FLOOR:
                    spread = fallback_std
                output[index] = (value - mean) / spread
            else:
                output[index] = (value - fallback_mean) / fallback_std
            total += value
            total_sq += value * value
    return output


def causal_ewma(
    rows: Sequence[dict],
    scores: np.ndarray,
    fallback_mean: float,
    fallback_std: float,
    half_life_frames: float,
) -> np.ndarray:
    """EWMA per-session z-score. Uses only past scores of the same session."""
    output = np.asarray(scores, dtype=np.float64).copy()
    fallback_std = max(float(fallback_std), STD_FLOOR)
    alpha = 1.0 - 0.5 ** (1.0 / max(half_life_frames, 1.0))
    for indices in _session_order(rows).values():
        mean = float(fallback_mean)
        variance = fallback_std * fallback_std
        for index in indices:
            value = float(scores[index])
            spread = math.sqrt(max(variance, 0.0))
            if spread < STD_FLOOR:
                spread = fallback_std
            output[index] = (value - mean) / spread
            delta = value - mean
            mean += alpha * delta
            variance = (1.0 - alpha) * (variance + alpha * delta * delta)
    return output


def causal_calibrate(
    rows: Sequence[dict],
    scores: np.ndarray,
    fallback_mean: float,
    fallback_std: float,
    warmup_frames: int,
    *,
    mode: str = "freeze",
    half_life_frames: float = 1.0,
) -> np.ndarray:
    """Calibration phase: estimate mean/std on the first ``warmup_frames``.

    During the calibration window the fallback prior is used. Once the window is
    complete, the session's own calibration mean/std are used. In ``freeze`` mode
    they stay fixed; in ``ewma`` mode they keep updating with an exponential
    moving average. Only frames inside the calibration window contribute to the
    initial statistics, so no future frame is ever used.
    """
    output = np.asarray(scores, dtype=np.float64).copy()
    fallback_std = max(float(fallback_std), STD_FLOOR)
    warmup_frames = max(1, int(warmup_frames))
    alpha = 1.0 - 0.5 ** (1.0 / max(float(half_life_frames), 1.0))

    for indices in _session_order(rows).values():
        values = [float(scores[index]) for index in indices]
        count = len(values)
        calibration = np.asarray(values[: min(warmup_frames, count)], dtype=np.float64)
        calibration_mean = float(calibration.mean()) if calibration.size else float(fallback_mean)
        calibration_std = float(calibration.std(ddof=0)) if calibration.size else float(fallback_std)
        if calibration_std < STD_FLOOR:
            calibration_std = fallback_std

        mean = calibration_mean
        variance = calibration_std * calibration_std
        for position, index in enumerate(indices):
            value = values[position]
            if position < warmup_frames:
                output[index] = (value - fallback_mean) / fallback_std
                continue
            spread = math.sqrt(max(variance, 0.0))
            if spread < STD_FLOOR:
                spread = fallback_std
            output[index] = (value - mean) / spread
            if mode == "ewma":
                delta = value - mean
                mean += alpha * delta
                variance = (1.0 - alpha) * (variance + alpha * delta * delta)
    return output


def transform_scores(
    rows: Sequence[dict],
    scores: np.ndarray,
    transform: str,
    fallback_mean: float,
    fallback_std: float,
    warmup_frames: int,
    half_life_frames: float,
    window: int = WINDOW,
) -> np.ndarray:
    smooth = causal_smooth(rows, scores, window)
    if transform == "raw":
        return smooth
    if transform == "z_expanding":
        return causal_expanding(rows, smooth, fallback_mean, fallback_std, warmup_frames)
    if transform == "z_ewma":
        return causal_ewma(rows, smooth, fallback_mean, fallback_std, half_life_frames)
    if transform == "z_calibrated":
        return causal_calibrate(
            rows, smooth, fallback_mean, fallback_std, warmup_frames, mode="freeze"
        )
    if transform == "z_calibrated_ewma":
        return causal_calibrate(
            rows, smooth, fallback_mean, fallback_std, warmup_frames,
            mode="ewma", half_life_frames=half_life_frames,
        )
    if transform == "z_session":
        return normalize_by_session(list(rows), smooth)
    raise ValueError(f"unknown transform: {transform}")


# ---------------------------------------------------------------------------
# Threshold rules
# ---------------------------------------------------------------------------

def _f1_fpr_at(y: np.ndarray, score: np.ndarray, cut: float) -> tuple[float, float]:
    prediction = (score >= cut).astype(np.int64)
    report = binary_metrics(y, score, cut)
    negatives = y == 0
    fpr = float(prediction[negatives].mean()) if negatives.any() else 0.0
    return float(report["f1"]), fpr


def _best_threshold(y: np.ndarray, score: np.ndarray, grid: Sequence[float],
                    metric: str) -> float:
    if len(y) == 0 or y.min() == y.max():
        return 0.5
    best_value = -1.0
    best_cut = 0.5
    for cut in grid:
        if metric == "f1":
            value = float(binary_metrics(y, score, cut)["f1"])
        elif metric == "balanced_accuracy":
            value = float(binary_metrics(y, score, cut)["balanced_accuracy"])
        else:
            raise ValueError(metric)
        if value > best_value:
            best_value = value
            best_cut = float(cut)
    return best_cut


def _prior_cut(score: np.ndarray, target: float) -> float:
    values = np.sort(np.asarray(score, dtype=np.float64))[::-1]
    n = len(values)
    k = int(round(float(target) * n))
    if k <= 0:
        return float(values[0] + 1e-6) if n else 0.5
    if k >= n:
        return float(values[-1] - 1e-6) if n else 0.5
    return float((values[k - 1] + values[k]) / 2.0)


def tune_threshold(
    y: np.ndarray,
    score: np.ndarray,
    grid: Sequence[float],
    rule: str,
    prior: float,
    tau: float | None = None,
) -> float:
    if len(y) == 0 or y.min() == y.max():
        return 0.5
    if rule == "f1":
        return _best_threshold(y, score, grid, "f1")
    if rule == "balacc":
        return _best_threshold(y, score, grid, "balanced_accuracy")
    if rule == "prior":
        return _prior_cut(score, prior)
    if rule == "mcc":
        best_value = -2.0
        best_cut = 0.5
        for cut in grid:
            prediction = (score >= cut).astype(np.int64)
            tp = float(np.sum((y == 1) & (prediction == 1)))
            tn = float(np.sum((y == 0) & (prediction == 0)))
            fp = float(np.sum((y == 0) & (prediction == 1)))
            fn = float(np.sum((y == 1) & (prediction == 0)))
            denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            value = (tp * tn - fp * fn) / denominator if denominator else 0.0
            if value > best_value:
                best_value = value
                best_cut = float(cut)
        return best_cut
    if rule == "f1_fpr":
        assert tau is not None
        best_value = -1.0
        best_cut = None
        for cut in grid:
            f1, fpr = _f1_fpr_at(y, score, cut)
            if fpr <= tau and f1 > best_value:
                best_value = f1
                best_cut = float(cut)
        if best_cut is None:
            return _best_threshold(y, score, grid, "f1")
        return best_cut
    raise ValueError(f"unknown rule: {rule}")


def derive_state(p_drowsy: float, p_yawning: float,
                 t_drowsy: float, t_yawning: float) -> str:
    if p_yawning >= t_yawning:
        return "yawning"
    if p_drowsy >= t_drowsy:
        return "drowsy"
    return "alert"


def apply_dwell(states: Sequence[str], dwell: int) -> list[str]:
    """Require ``dwell`` consecutive frames of the same non-alert state."""
    if dwell <= 1:
        return list(states)
    output: list[str] = []
    last = "alert"
    streak = 0
    for state in states:
        if state != "alert" and state == last:
            streak += 1
        elif state != "alert":
            last = state
            streak = 1
        else:
            last = "alert"
            streak = 0
        output.append(state if (state != "alert" and streak >= dwell) else "alert")
    return output


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

def fill_scores(head, features: np.ndarray, has: np.ndarray,
                base: Sequence[int], device: torch.device) -> np.ndarray:
    values = np.zeros(len(base), dtype=np.float64)
    positions = [position for position, index in enumerate(base) if has[index]]
    if positions:
        matrix = features[[base[position] for position in positions]]
        for position, value in zip(positions, positive_prob(head, matrix, device)):
            values[position] = value
    return values


def fold_scores(fold: int, rows: list[dict], folds: dict, eye_features: np.ndarray,
                eye_has: np.ndarray, mouth_features: np.ndarray,
                mouth_has: np.ndarray, device: torch.device) -> dict:
    info = folds["folds"][str(fold)]
    inner_base = primary_indices(rows, info["inner_val_drivers"])
    test_base = primary_indices(rows, info["test_drivers"])

    eye_head, eye_ckpt = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "eye_state.pt", device)
    mouth_head, _ = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "mouth_yawn.pt", device)
    eye_input = augment_eye_features(
        rows, eye_features, meta_from_checkpoint(eye_ckpt))

    inner_rows = [rows[index] for index in inner_base]
    test_rows = [rows[index] for index in test_base]

    inner_closed = fill_scores(eye_head, eye_input, eye_has, inner_base, device)
    inner_yawn = fill_scores(mouth_head, mouth_features, mouth_has, inner_base, device)
    test_closed = fill_scores(eye_head, eye_input, eye_has, test_base, device)
    test_yawn = fill_scores(mouth_head, mouth_features, mouth_has, test_base, device)

    # Label-specific inner views used for threshold tuning and fallback stats.
    inner_drowsy_pos = [position for position, index in enumerate(inner_base)
                        if rows[index]["m_drowsy"] and eye_has[index]]
    inner_yawn_pos = [position for position, index in enumerate(inner_base)
                      if rows[index]["m_yawning"] and mouth_has[index]]

    inner_drowsy_rows = [inner_rows[position] for position in inner_drowsy_pos]
    inner_yawn_rows = [inner_rows[position] for position in inner_yawn_pos]
    inner_drowsy_scores = inner_closed[inner_drowsy_pos]
    inner_yawn_scores = inner_yawn[inner_yawn_pos]
    inner_drowsy_y = np.asarray([rows[inner_base[position]]["y_drowsy"]
                                 for position in inner_drowsy_pos], dtype=np.int64)
    inner_yawn_y = np.asarray([rows[inner_base[position]]["y_yawning"]
                               for position in inner_yawn_pos], dtype=np.int64)

    return {
        "fold": fold,
        "inner_rows": inner_rows,
        "test_rows": test_rows,
        "inner_drowsy_rows": inner_drowsy_rows,
        "inner_yawn_rows": inner_yawn_rows,
        "inner_drowsy_scores": inner_drowsy_scores,
        "inner_yawn_scores": inner_yawn_scores,
        "inner_drowsy_y": inner_drowsy_y,
        "inner_yawn_y": inner_yawn_y,
        "test_closed": test_closed,
        "test_yawn": test_yawn,
        "inner_closed": inner_closed,
        "inner_yawn": inner_yawn,
    }


# ---------------------------------------------------------------------------
# Option A: streamed 10 fps probabilities (no cached features)
# ---------------------------------------------------------------------------

_INT_STREAM_FIELDS = (
    "frame_index", "y_drowsy", "m_state", "m_drowsy", "y_yawning",
    "m_yawning", "m_yawning_loose", "y_distracted", "m_distraction",
    "m_distracted", "v2_valid", "face_found", "has_eye", "has_mouth",
    "has_face", "glasses", "fold",
)
_FLOAT_STREAM_FIELDS = ("timestamp", "ear", "mar")


def load_stream_rows(path: Path) -> list[dict]:
    """Load streamed Option-A per-frame probabilities into manifest-like rows.

    The table is produced by ``src/stream_10fps.py``. Each row carries one
    probability per fold so the same frame can be inner-validation for one fold
    and outer-test for another without re-running the backbone.
    """
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        raise SystemExit(f"no streamed probability shards found at {path}")
    rows: list[dict] = []
    for file in files:
        with file.open(newline="", encoding="utf-8") as handle:
            for raw in csv.DictReader(handle):
                row = dict(raw)
                for field in _INT_STREAM_FIELDS:
                    value = row.get(field, "")
                    row[field] = int(float(value)) if value not in ("", None) else 0
                for field in _FLOAT_STREAM_FIELDS:
                    value = row.get(field, "")
                    row[field] = float(value) if value not in ("", None) else float("nan")
                row["eye_has"] = bool(row.get("has_eye", 0))
                row["mouth_has"] = bool(row.get("has_mouth", 0))
                for fold in range(1, 6):
                    for prefix in ("eye", "mouth", "dist"):
                        key = f"p_{prefix}_f{fold}"
                        value = row.get(key, "")
                        row[key] = float(value) if value not in ("", None) else 0.0
                # primary_indices() expects a non-empty face_path on valid rows.
                row["face_path"] = "streamed" if row.get("has_face", 0) else ""
                row["path"] = ""
                rows.append(row)
    return rows


def fold_scores_from_stream(fold: int, rows: list[dict], folds: dict) -> dict:
    """Build the same fold payload as ``fold_scores`` from streamed scores."""
    info = folds["folds"][str(fold)]
    inner_base = primary_indices(rows, info["inner_val_drivers"])
    test_base = primary_indices(rows, info["test_drivers"])

    def scores_for(base: Sequence[int], prefix: str, has_field: str) -> np.ndarray:
        key = f"p_{prefix}_f{fold}"
        values = np.zeros(len(base), dtype=np.float64)
        for position, index in enumerate(base):
            if rows[index][has_field]:
                values[position] = float(rows[index][key])
        return values

    inner_closed = scores_for(inner_base, "eye", "eye_has")
    inner_yawn = scores_for(inner_base, "mouth", "mouth_has")
    test_closed = scores_for(test_base, "eye", "eye_has")
    test_yawn = scores_for(test_base, "mouth", "mouth_has")

    inner_drowsy_pos = [position for position, index in enumerate(inner_base)
                        if rows[index]["m_drowsy"] and rows[index]["eye_has"]]
    inner_yawn_pos = [position for position, index in enumerate(inner_base)
                      if rows[index]["m_yawning"] and rows[index]["mouth_has"]]

    return {
        "fold": fold,
        "inner_rows": [rows[index] for index in inner_base],
        "test_rows": [rows[index] for index in test_base],
        "inner_drowsy_rows": [rows[inner_base[position]]
                              for position in inner_drowsy_pos],
        "inner_yawn_rows": [rows[inner_base[position]]
                            for position in inner_yawn_pos],
        "inner_drowsy_scores": inner_closed[inner_drowsy_pos],
        "inner_yawn_scores": inner_yawn[inner_yawn_pos],
        "inner_drowsy_y": np.asarray(
            [rows[inner_base[position]]["y_drowsy"] for position in inner_drowsy_pos],
            dtype=np.int64),
        "inner_yawn_y": np.asarray(
            [rows[inner_base[position]]["y_yawning"] for position in inner_yawn_pos],
            dtype=np.int64),
        "test_closed": test_closed,
        "test_yawn": test_yawn,
        "inner_closed": inner_closed,
        "inner_yawn": inner_yawn,
    }


# ---------------------------------------------------------------------------
# Protocol evaluation
# ---------------------------------------------------------------------------

PROTOCOLS = (
    # (label, transform, rule, dwell, tau)
    # Mixed transform: gated raw drowsy score, causal z-score for yawning only.
    ("gated_ewma_raw_drowsy_z_yawning_f1_fpr05", "gated_ewma_raw_drowsy_z_yawning", "f1_fpr", 1, 0.05),
    ("gated_raw_drowsy_z_yawning_f1_fpr05", "gated_raw_drowsy_z_yawning", "f1_fpr", 1, 0.05),
    ("raw_drowsy_z_yawning_f1_fpr05", "raw_drowsy_z_yawning", "f1_fpr", 1, 0.05),
    ("raw_causal_f1", "raw", "f1", 1, None),
    ("z_expanding_f1", "z_expanding", "f1", 1, None),
    ("z_ewma_f1", "z_ewma", "f1", 1, None),
    ("z_expanding_balacc", "z_expanding", "balacc", 1, None),
    ("z_session_f1_upper", "z_session", "f1", 1, None),
    ("z_expanding_f1_fpr05", "z_expanding", "f1_fpr", 1, 0.05),
    ("z_expanding_f1_fpr10", "z_expanding", "f1_fpr", 1, 0.10),
    ("z_ewma_f1_fpr05", "z_ewma", "f1_fpr", 1, 0.05),
    ("z_ewma_f1_fpr10", "z_ewma", "f1_fpr", 1, 0.10),
    ("z_expanding_f1_dwell2", "z_expanding", "f1", 2, None),
    ("z_expanding_f1_dwell3", "z_expanding", "f1", 3, None),
    ("z_ewma_f1_dwell2", "z_ewma", "f1", 2, None),
    ("z_calibrated_f1", "z_calibrated", "f1", 1, None),
    ("z_calibrated_f1_fpr05", "z_calibrated", "f1_fpr", 1, 0.05),
    ("z_calibrated_ewma_f1", "z_calibrated_ewma", "f1", 1, None),
    ("z_calibrated_ewma_f1_fpr05", "z_calibrated_ewma", "f1_fpr", 1, 0.05),
)


def evaluate_fold(data: dict, warmup_frames: int, half_life_frames: float,
                  protocols: Sequence[tuple]) -> tuple[list[dict], list[dict]]:
    records: list[dict] = []
    thresholds: list[dict] = []
    fold = data["fold"]

    inner_d_rows = data["inner_drowsy_rows"]
    inner_y_rows = data["inner_yawn_rows"]
    test_rows = data["test_rows"]

    # Fallback statistics: smooth the raw inner scores causally, then use their
    # mean/std. These constants are what a deployment would bake into config.
    inner_d_smooth = causal_smooth(inner_d_rows, data["inner_drowsy_scores"], WINDOW)
    inner_y_smooth = causal_smooth(inner_y_rows, data["inner_yawn_scores"], WINDOW)
    fallback = {
        "drowsy": (float(inner_d_smooth.mean()), float(inner_d_smooth.std())),
        "yawning": (float(inner_y_smooth.mean()), float(inner_y_smooth.std())),
    }
    prior = {
        "drowsy": float(data["inner_drowsy_y"].mean()),
        "yawning": float(data["inner_yawn_y"].mean()),
    }

    transformed_inner = {}
    transformed_test = {}
    for transform in (
        "raw",
        "z_expanding",
        "z_ewma",
        "z_calibrated",
        "z_calibrated_ewma",
        "z_session",
    ):
        transformed_inner[transform] = {
            "drowsy": transform_scores(
                inner_d_rows, data["inner_drowsy_scores"], transform,
                *fallback["drowsy"], warmup_frames, half_life_frames),
            "yawning": transform_scores(
                inner_y_rows, data["inner_yawn_scores"], transform,
                *fallback["yawning"], warmup_frames, half_life_frames),
        }
        transformed_test[transform] = {
            "drowsy": transform_scores(
                test_rows, data["test_closed"], transform,
                *fallback["drowsy"], warmup_frames, half_life_frames),
            "yawning": transform_scores(
                test_rows, data["test_yawn"], transform,
                *fallback["yawning"], warmup_frames, half_life_frames),
        }

    test_truth = [true_state(row) for row in test_rows]
    for label, transform, rule, dwell, tau in protocols:
        gated = transform in ("gated_raw_drowsy_z_yawning",
                              "gated_ewma_raw_drowsy_z_yawning")
        if gated:
            drowsy_transform, yawning_transform = "raw", "z_expanding"
            if transform == "gated_ewma_raw_drowsy_z_yawning":
                drowsy_mult = DROWSY_THRESHOLD_MULTIPLIER
                drowsy_gate = DROWSY_Z_GATE
                gate_transform = DROWSY_Z_GATE_TRANSFORM
            else:
                drowsy_mult = OLD_GATED_THRESHOLD_MULTIPLIER
                drowsy_gate = OLD_GATED_Z_GATE
                gate_transform = "z_expanding"
        elif transform == "raw_drowsy_z_yawning":
            drowsy_transform, yawning_transform = "raw", "z_expanding"
            drowsy_mult = 1.0
            drowsy_gate = None
            gate_transform = None
        else:
            drowsy_transform = yawning_transform = transform
            drowsy_mult = 1.0
            drowsy_gate = None
            gate_transform = None
        drowsy_grid = THRESHOLD_GRID if drowsy_transform == "raw" else Z_GRID
        yawning_grid = THRESHOLD_GRID if yawning_transform == "raw" else Z_GRID
        inner_d = transformed_inner[drowsy_transform]["drowsy"]
        inner_y = transformed_inner[yawning_transform]["yawning"]
        test_d = transformed_test[drowsy_transform]["drowsy"]
        test_y = transformed_test[yawning_transform]["yawning"]

        cut_d_raw = tune_threshold(data["inner_drowsy_y"], inner_d, drowsy_grid, rule,
                                   prior["drowsy"], tau)
        cut_d = cut_d_raw * drowsy_mult
        cut_y = tune_threshold(data["inner_yawn_y"], inner_y, yawning_grid, rule,
                               prior["yawning"], tau)

        if gated:
            test_d_z = transformed_test[gate_transform]["drowsy"]
            states = [
                "yawning" if float(test_y[position]) >= cut_y
                else ("drowsy" if (float(test_d[position]) >= cut_d
                                   and float(test_d_z[position]) >= drowsy_gate)
                      else "alert")
                for position in range(len(test_rows))
            ]
        else:
            states = [derive_state(float(test_d[position]), float(test_y[position]),
                                   cut_d, cut_y)
                      for position in range(len(test_rows))]
        if dwell > 1:
            # Dwell is applied per session, in frame order.
            states = _apply_dwell_by_session(test_rows, states, dwell)

        thresholds.append({
            "fold": fold, "protocol": label, "transform": transform,
            "drowsy_transform": drowsy_transform,
            "yawning_transform": yawning_transform, "rule": rule,
            "dwell": dwell, "fpr_budget": tau,
            "threshold_drowsy": cut_d, "threshold_yawning": cut_y,
            "threshold_drowsy_base": cut_d_raw,
            "drowsy_threshold_multiplier": drowsy_mult,
            "drowsy_z_gate": drowsy_gate,
            "drowsy_z_gate_transform": ("ewma" if gate_transform == "z_ewma" else gate_transform),
            "fallback_mean_drowsy": fallback["drowsy"][0],
            "fallback_std_drowsy": fallback["drowsy"][1],
            "fallback_mean_yawning": fallback["yawning"][0],
            "fallback_std_yawning": fallback["yawning"][1],
            "warmup_frames": warmup_frames,
            "half_life_frames": half_life_frames,
        })

        for position, row in enumerate(test_rows):
            truth = test_truth[position]
            if not truth:
                continue
            records.append({
                "protocol": label, "fold": fold, "driver": row["driver"],
                "session": row["session"], "frame_index": row["frame_index"],
                "timestamp": row["timestamp"], "task": "state",
                "state_true": truth, "state_pred": states[position],
                "p_drowsy": float(test_d[position]),
                "p_yawning": float(test_y[position]),
                "y_drowsy": int(row["y_drowsy"]), "m_drowsy": int(row["m_drowsy"]),
                "y_yawning": int(row["y_yawning"]),
                "m_yawning": int(row["m_yawning"]),
                "m_yawning_loose": int(row["m_yawning_loose"]),
            })
    return records, thresholds


def _apply_dwell_by_session(rows: Sequence[dict], states: Sequence[str],
                            dwell: int) -> list[str]:
    output = list(states)
    for indices in _session_order(rows).values():
        pieces = apply_dwell([states[index] for index in indices], dwell)
        for index, state in zip(indices, pieces):
            output[index] = state
    return output


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def metrics_for(records: Sequence[dict]) -> dict:
    truth = [STATE_INDEX[row["state_true"]] for row in records]
    prediction = [STATE_INDEX[row["state_pred"]] for row in records]
    report = multiclass_report(truth, prediction, STATE_CLASSES)
    per_class = {entry["class"]: entry for entry in report["per_class"]}
    alert = [row for row in records if row["state_true"] == "alert"]
    total_alert = len(alert)
    fpr_any = (sum(1 for row in alert if row["state_pred"] != "alert") / total_alert
               if total_alert else 0.0)
    fpr_drowsy = (sum(1 for row in alert if row["state_pred"] == "drowsy") / total_alert
                  if total_alert else 0.0)
    fpr_yawning = (sum(1 for row in alert if row["state_pred"] == "yawning") / total_alert
                   if total_alert else 0.0)
    return {
        "n": len(records),
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro_f1"]),
        "drowsy_f1": float(per_class["drowsy"]["f1"]),
        "drowsy_recall": float(per_class["drowsy"]["recall"]),
        "yawning_f1": float(per_class["yawning"]["f1"]),
        "yawning_recall": float(per_class["yawning"]["recall"]),
        "fpr_any": float(fpr_any),
        "fpr_drowsy": float(fpr_drowsy),
        "fpr_yawning": float(fpr_yawning),
        "pred_alert": float(np.mean([row["state_pred"] == "alert" for row in records])),
        "pred_drowsy": float(np.mean([row["state_pred"] == "drowsy" for row in records])),
        "pred_yawning": float(np.mean([row["state_pred"] == "yawning" for row in records])),
    }


def official_records(rows: list[dict]) -> list[dict]:
    path = RESULTS_DIR / "predictions_v2.csv"
    if not path.is_file():
        return []
    output = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["task"] != "state" or row["state_true"] not in STATE_CLASSES:
                continue
            if not row["state_pred"]:
                continue
            output.append({
                "protocol": "official_raw_f1", "fold": int(row["fold"]),
                "driver": row["driver"], "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]), "task": "state",
                "state_true": row["state_true"], "state_pred": row["state_pred"],
                "p_drowsy": float(row["p_drowsy_smooth"]),
                "p_yawning": float(row["p_yawning_smooth"]),
                "y_drowsy": int(row["y_drowsy"]), "m_drowsy": int(row["m_drowsy"]),
                "y_yawning": int(row["y_yawning"]), "m_yawning": int(row["m_yawning"]),
                "m_yawning_loose": int(row["m_yawning_loose"]),
            })
    return output


def aggregate(records: Sequence[dict], group_field: str,
              protocols: Sequence[str]) -> list[dict]:
    output = []
    for protocol in protocols:
        subset = [row for row in records if row["protocol"] == protocol]
        for value in sorted({row[group_field] for row in subset}, key=str):
            group = [row for row in subset if row[group_field] == value]
            output.append({"protocol": protocol, group_field: value,
                           **metrics_for(group)})
    return output


def mean_sd(values: Sequence[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 0:
        return float("nan"), float("nan")
    if len(array) == 1:
        return float(array[0]), 0.0
    return float(array.mean()), float(array.std(ddof=1))


def summarize_table(per_fold: Sequence[dict], protocols: Sequence[str]) -> list[dict]:
    output = []
    for protocol in protocols:
        rows = [row for row in per_fold if row["protocol"] == protocol]
        entry = {"protocol": protocol, "folds": len(rows)}
        for field in ("accuracy", "macro_f1", "drowsy_f1", "drowsy_recall",
                      "yawning_f1", "yawning_recall", "fpr_any", "fpr_drowsy",
                      "fpr_yawning"):
            mean, sd = mean_sd([row[field] for row in rows])
            entry[f"{field}_mean"] = mean
            entry[f"{field}_sd"] = sd
        output.append(entry)
    return output


def benchmark_decision_layer(records: Sequence[dict], warmup_frames: int,
                             half_life_frames: float, repeats: int = 20) -> dict:
    """Time one causal decision pass over the real out-of-fold scores."""
    if not records:
        return {}
    rows = [{"session": row["session"], "frame_index": row["frame_index"]}
            for row in records]
    scores = np.asarray([row["p_drowsy"] for row in records], dtype=np.float64)
    fallback_mean = float(scores.mean())
    fallback_std = float(scores.std())
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        transformed = transform_scores(rows, scores, "z_expanding",
                                       fallback_mean, fallback_std,
                                       warmup_frames, half_life_frames)
        apply_dwell([derive_state(float(value), 0.0, 0.0, 10.0)
                     for value in transformed], 1)
        durations.append(time.perf_counter() - start)
    per_frame = np.asarray(durations) / max(len(records), 1)
    return {
        "frames": len(records),
        "repeats": repeats,
        "mean_us_per_frame": float(per_frame.mean() * 1e6),
        "p95_us_per_frame": float(np.percentile(per_frame, 95) * 1e6),
        "mean_ms_per_frame": float(per_frame.mean() * 1e3),
    }


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summary: Sequence[dict], events: dict,
                   thresholds: Sequence[dict], primary: str,
                   latency: dict | None = None,
                   end_to_end: dict | None = None,
                   pooled: Sequence[dict] | None = None) -> None:
    lines = [
        "# Real-time drowsiness decision layer (V2 multi-crop CNN)",
        "",
        "Causal protocol: trailing 0.5 s moving average; drowsiness uses the raw",
        "smoothed probability with an inner-validation FPR-budgeted threshold,",
        "while yawning keeps the causal expanding per-session z-score with",
        "inner-validation fallback statistics. Thresholds are tuned on",
        "inner-validation drivers only; optional dwell rule; no future frame is used.",
        "`official_raw_f1` is the existing offline protocol and is shown as the",
        "reference. `z_session_f1_upper` is transductive and an upper bound only.",
        "",
        f"Primary protocol (selected on inner validation): **{primary}** = trailing",
        "smoothed raw drowsy probability above 1.05x the inner F1/FPR<=0.05 cutoff",
        "AND causal EWMA z >= 0.75 (inner event-FA safety margin), with yawning",
        "unchanged (causal expanding z + F1/FPR<=0.05). The previous",
        "`z_expanding_f1_fpr05`, previous gated and ungated raw rows are retained as sensitivity rows.",
        "",
        "The `z_calibrated_*` rows are post-hoc sensitivity analyses requested by a",
        "reviewer: mean/std are estimated on the first 10 s of each session and then",
        "frozen (or continued as EWMA). They are not used to select the primary protocol.",
        "",
        "| protocol | accuracy | macro-F1 | drowsy F1 | yawn F1 | FPR (any) | FPR (drowsy) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        name = f"**{row['protocol']}**" if row["protocol"] == primary else row["protocol"]
        lines.append(
            f"| {name} | {row['accuracy_mean']:.3f} ± {row['accuracy_sd']:.3f} "
            f"| {row['macro_f1_mean']:.3f} ± {row['macro_f1_sd']:.3f} "
            f"| {row['drowsy_f1_mean']:.3f} ± {row['drowsy_f1_sd']:.3f} "
            f"| {row['yawning_f1_mean']:.3f} ± {row['yawning_f1_sd']:.3f} "
            f"| {row['fpr_any_mean']:.3f} ± {row['fpr_any_sd']:.3f} "
            f"| {row['fpr_drowsy_mean']:.3f} ± {row['fpr_drowsy_sd']:.3f} |")
    primary_event = events.get(primary, {})
    lines += [
        "",
        "Values are mean ± sample SD (n−1) across the 5 outer folds.",
        "",
    ]
    if pooled:
        lines += [
            "## Pooled out-of-fold (all test frames concatenated)",
            "",
            "| protocol | accuracy | macro-F1 | drowsy F1 | yawn F1 | FPR (any) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in pooled:
            name = f"**{row['protocol']}**" if row["protocol"] == primary else row["protocol"]
            lines.append(
                f"| {name} | {row['accuracy']:.3f} | {row['macro_f1']:.3f} "
                f"| {row['drowsy_f1']:.3f} | {row['yawning_f1']:.3f} "
                f"| {row['fpr_any']:.3f} |")
        lines.append("")
    lines += [
        "## Event level (primary protocol: " + primary + ")",
        "",
        "A predicted event must last at least "
        f"{EVENT_MIN_PRED_FRAMES} samples "
        f"(0.67 s at 3 fps), matching the final report rule.",
        "",
        "| event | total | detected | detected rate | median lag (s) | median recovery (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in ("drowsy", "yawning"):
        block = primary_event.get(label, {})
        lines.append(
            f"| {label} | {block.get('events', 0)} | {block.get('detected', 0)} "
            f"| {block.get('detected_rate', 0.0):.3f} "
            f"| {block.get('median_lag', float('nan')):.3f} "
            f"| {block.get('median_recovery', float('nan')):.3f} |")
    lines += [
        "",
        "## Selected thresholds and fallback statistics",
        "",
        "| fold | protocol | t_drowsy | t_yawning | fallback mean/std drowsy | fallback mean/std yawn |",
        "|---|---|---:|---:|---|---|",
    ]
    for row in thresholds:
        if row["protocol"] != primary:
            continue
        lines.append(
            f"| {row['fold']} | {row['protocol']} | {row['threshold_drowsy']:.2f} "
            f"| {row['threshold_yawning']:.2f} "
            f"| {row['fallback_mean_drowsy']:.3f} / {row['fallback_std_drowsy']:.3f} "
            f"| {row['fallback_mean_yawning']:.3f} / {row['fallback_std_yawning']:.3f} |")
    if latency:
        lines += [
            "",
            "## Decision-layer latency",
            "",
            f"One causal pass over {latency['frames']} out-of-fold frames: "
            f"{latency['mean_us_per_frame']:.1f} µs/frame mean, "
            f"{latency['p95_us_per_frame']:.1f} µs/frame p95 "
            f"(smoothing + causal z + threshold + dwell). "
            "This is added to the unchanged V2 model latency.",
        ]
    if end_to_end:
        total = end_to_end.get("total", {})
        model = end_to_end.get("model", {})
        lines += [
            "",
            "## End-to-end real-time check (V2 multi-crop, CPU)",
            "",
            f"Video segment: {end_to_end.get('frames', 0)} frames at "
            f"{end_to_end.get('source_fps', 0.0):.2f} fps "
            f"(budget {end_to_end.get('budget_ms', 0.0):.1f} ms/frame). "
            f"Total {total.get('mean_ms', 0.0):.1f} ms mean / "
            f"{total.get('p95_ms', 0.0):.1f} ms p95; "
            f"model {model.get('p50_ms', 0.0):.1f} ms p50. "
            f"Achieved {end_to_end.get('achieved_fps', 0.0):.1f} fps "
            f"(real-time factor {end_to_end.get('real_time_factor', 0.0):.2f}). "
            "The decision layer adds ~1 µs/frame, so the budget is set by the CNN.",
        ]
    if PROFILE_SUFFIX:
        reproduce = [
            "",
            "## Reproduce (10 fps profile)",
            "",
            "```powershell",
            "cd deep-learning-model",
            "..\\venv-dl\\Scripts\\python.exe src\\stream_10fps.py --profile 10fps",
            "..\\venv-dl\\Scripts\\python.exe src\\drowsiness_realtime_eval.py "
            "--profile 10fps --probabilities "
            "experiments\\whole_frame_multilabel\\stream_10fps",
            "..\\venv-dl\\Scripts\\python.exe src\\compare_10fps.py",
            "```",
        ]
    else:
        reproduce = [
            "",
            "## Reproduce",
            "",
            "```powershell",
            "cd deep-learning-model",
            "..\\venv-dl\\Scripts\\python.exe src\\drowsiness_realtime_eval.py",
            "..\\venv-dl\\Scripts\\python.exe src\\wfml_realtime.py --frames 300 "
            "--output experiments\\whole_frame_multilabel\\results\\drowsiness_realtime\\realtime_end_to_end.json",
            "..\\venv-dl\\Scripts\\python.exe src\\drowsiness_realtime_predict.py "
            "--video clip.mp4 --fold 4",
            "```",
        ]
    lines += reproduce
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_results(per_driver: Sequence[dict], summary: Sequence[dict],
                 primary: str, baseline: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    protocols = [baseline, primary]
    labels = {"official_raw_f1": "official (offline)", "raw_causal_f1": "raw causal",
              "z_expanding_f1": "causal expanding z + F1",
              "z_expanding_f1_fpr05": "causal expanding z + F1/FPR<=0.05",
              "gated_ewma_raw_drowsy_z_yawning_f1_fpr05":
                  "gated EWMA raw drowsy + causal z yawn + F1/FPR<=0.05",
              "gated_raw_drowsy_z_yawning_f1_fpr05":
                  "gated raw drowsy + causal z yawn + F1/FPR<=0.05",
              "raw_drowsy_z_yawning_f1_fpr05":
                  "raw drowsy + causal z yawn + F1/FPR<=0.05"}
    figure, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    for axis, metric, title in zip(
            axes,
            ("macro_f1", "accuracy", "fpr_any"),
            ("Macro-F1", "Accuracy", "FPR (alert->any)")):
        drivers = sorted({row["driver"] for row in per_driver})
        width = 0.8 / len(protocols)
        for offset, protocol in enumerate(protocols):
            values = []
            for driver in drivers:
                match = [row for row in per_driver
                         if row["driver"] == driver and row["protocol"] == protocol]
                values.append(match[0][metric] if match else 0.0)
            axis.bar(np.arange(len(drivers)) + offset * width, values, width,
                     label=labels.get(protocol, protocol))
        axis.set_xticks(np.arange(len(drivers)) + width)
        axis.set_xticklabels(drivers, rotation=45, ha="right")
        axis.set_title(title, fontweight="bold")
        axis.set_ylim(0, 1.0)
        axis.grid(axis="y", alpha=0.3)
        axis.legend(fontsize=7)
    figure.suptitle("Drowsiness: per-driver real-time decision layer vs official",
                    fontweight="bold")
    figure.tight_layout()
    figure.savefig(OUT_DIR / "per_driver_realtime_vs_official.png",
                   dpi=200, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    global OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=str, default=SAMPLING_PROFILE,
                        choices=("3fps", "10fps"),
                        help="Sampling profile (also settable with WFML_SAMPLING_PROFILE).")
    parser.add_argument("--folds", type=str, default="1,2,3,4,5")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--warmup-seconds", type=float, default=WARMUP_SECONDS)
    parser.add_argument("--ewma-half-life", type=float, default=EWMA_HALF_LIFE_SECONDS)
    parser.add_argument("--probabilities", type=Path, default=None,
                        help="Option A: directory of stream_10fps.py shards. "
                             "When set, cached features and checkpoints are not used.")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    out = args.out
    OUT_DIR = out
    out.mkdir(parents=True, exist_ok=True)
    folds_to_run = [int(value) for value in args.folds.split(",") if value.strip()]
    warmup_frames = max(1, int(round(args.warmup_seconds * SAMPLE_FPS)))
    half_life_frames = max(1.0, args.ewma_half_life * SAMPLE_FPS)
    device = torch.device(args.device)

    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))

    if args.probabilities is not None:
        stream_rows = load_stream_rows(args.probabilities)
        rows = [row for row in stream_rows if row["m_state"] == 1]
        print(f"Profile: {SAMPLING_PROFILE} | streamed rows: {len(stream_rows)} "
              f"(state {len(rows)}) | folds: {folds_to_run} | out: {out}")
        records: list[dict] = []
        thresholds: list[dict] = []
        for fold in folds_to_run:
            print(f"  fold {fold}: using streamed scores")
            data = fold_scores_from_stream(fold, rows, folds)
            fold_records, fold_thresholds = evaluate_fold(
                data, warmup_frames, half_life_frames, PROTOCOLS)
            records.extend(fold_records)
            thresholds.extend(fold_thresholds)
        official = []
    else:
        rows = load_manifest()
        print(f"Profile: {SAMPLING_PROFILE} | manifest rows: {len(rows)} | "
              f"folds: {folds_to_run} | out: {out}")
        eye_features, eye_has = load_dense_features("eye224", len(rows))
        mouth_features, mouth_has = load_dense_features("mouth224", len(rows))
        records: list[dict] = []
        thresholds: list[dict] = []
        for fold in folds_to_run:
            print(f"  fold {fold}: extracting scores")
            data = fold_scores(fold, rows, folds, eye_features, eye_has,
                               mouth_features, mouth_has, device)
            fold_records, fold_thresholds = evaluate_fold(
                data, warmup_frames, half_life_frames, PROTOCOLS)
            records.extend(fold_records)
            thresholds.extend(fold_thresholds)
        del eye_features, eye_has, mouth_features, mouth_has
        # The offline reference predictions are a 3 fps artifact. Never mix
        # sampling rates in a 10 fps comparison.
        official = official_records(rows) if not PROFILE_SUFFIX else []

    records = official + records
    protocol_names = [name for name, *_ in PROTOCOLS]
    if official:
        protocol_names = ["official_raw_f1"] + protocol_names

    per_fold = aggregate(records, "fold", protocol_names)
    per_driver = aggregate(records, "driver", protocol_names)
    summary = summarize_table(per_fold, protocol_names)
    pooled = [{"protocol": name, **metrics_for(
        [row for row in records if row["protocol"] == name])}
        for name in protocol_names]

    primary = PRIMARY_PROTOCOL
    baseline = "official_raw_f1" if official else "raw_causal_f1"
    primary_records = [row for row in records if row["protocol"] == primary]
    event_metrics = {
        primary: run_events(primary_records, fps=SAMPLE_FPS,
                            min_pred_frames=EVENT_MIN_PRED_FRAMES)
    }
    for name in (
        baseline,
        SECONDARY_PROTOCOL,
        "z_ewma_f1_fpr05",
        "z_calibrated_f1_fpr05",
        "z_calibrated_ewma_f1_fpr05",
    ):
        event_metrics[name] = run_events(
            [row for row in records if row["protocol"] == name], fps=SAMPLE_FPS,
            min_pred_frames=EVENT_MIN_PRED_FRAMES)

    write_csv(out / "records.csv", records)
    write_csv(out / "per_fold.csv", per_fold)
    write_csv(out / "per_driver.csv", per_driver)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "pooled.csv", pooled)
    write_csv(out / "thresholds.csv", thresholds)
    (out / "events.json").write_text(json.dumps(event_metrics, indent=2), encoding="utf-8")

    primary_threshold_row = next(
        row for row in thresholds if row["protocol"] == primary)
    deploy = {
        "scope": "V2 multi-crop, drowsiness branch, real-time decision layer",
        "primary_protocol": primary,
        "drowsy_transform": primary_threshold_row.get("drowsy_transform", "z_expanding"),
        "yawning_transform": primary_threshold_row.get("yawning_transform", "z_expanding"),
        "drowsy_threshold_multiplier": primary_threshold_row.get("drowsy_threshold_multiplier", 1.0),
        "drowsy_z_gate": primary_threshold_row.get("drowsy_z_gate"),
        "drowsy_z_gate_transform": primary_threshold_row.get("drowsy_z_gate_transform"),
        "sampling_profile": SAMPLING_PROFILE,
        "window_frames": WINDOW,
        "sample_fps": SAMPLE_FPS,
        "warmup_frames": warmup_frames,
        "ewma_half_life_frames": half_life_frames,
        "folds": {
            str(row["fold"]): {
                "threshold_drowsy": row["threshold_drowsy"],
                "threshold_yawning": row["threshold_yawning"],
                "fallback_mean_drowsy": row["fallback_mean_drowsy"],
                "fallback_std_drowsy": row["fallback_std_drowsy"],
                "fallback_mean_yawning": row["fallback_mean_yawning"],
                "fallback_std_yawning": row["fallback_std_yawning"],
            }
            for row in thresholds if row["protocol"] == primary
        },
    }
    (out / "deploy_config.json").write_text(json.dumps(deploy, indent=2), encoding="utf-8")

    decision_latency = benchmark_decision_layer(
        primary_records, warmup_frames, half_life_frames)

    end_to_end = None
    end_to_end_path = out / "realtime_end_to_end.json"
    if end_to_end_path.is_file():
        try:
            payload = json.loads(end_to_end_path.read_text(encoding="utf-8"))
            end_to_end = payload.get("results", {}).get("multi_crop")
        except (OSError, ValueError):
            end_to_end = None

    verdict = {
        "primary_protocol": primary,
        "baseline_protocol": baseline,
        "summary": summary,
        "pooled": pooled,
        "events": event_metrics,
        "decision_latency": decision_latency,
        "end_to_end": end_to_end,
        "notes": [
            "All transforms use past frames only; z_session_f1_upper is transductive.",
            "Thresholds and fallback statistics come from inner-validation drivers.",
            "Primary protocol selected on inner validation: raw smoothed drowsy score",
            "with FPR<=0.05 threshold; yawning keeps causal expanding z.",
            "official_raw_f1 is the existing offline protocol, shown as reference.",
        ],
    }
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    write_markdown(out / "summary.md", summary, event_metrics, thresholds, primary,
                   decision_latency, end_to_end, pooled)

    try:
        plot_results(per_driver, summary, primary, baseline)
    except Exception as error:  # plotting is optional
        print(f"plot skipped: {error}")

    print("\n=== Real-time drowsiness protocols (per-fold mean over outer folds) ===")
    header = (f"{'protocol':<26}{'acc':>8}{'macroF1':>9}{'drowsyF1':>9}"
              f"{'yawnF1':>8}{'FPR':>7}{'FPRd':>7}")
    print(header)
    print("-" * len(header))
    for row in sorted(summary, key=lambda item: -item["macro_f1_mean"]):
        print(f"{row['protocol']:<26}{row['accuracy_mean']:>8.3f}"
              f"{row['macro_f1_mean']:>9.3f}{row['drowsy_f1_mean']:>9.3f}"
              f"{row['yawning_f1_mean']:>8.3f}{row['fpr_any_mean']:>7.3f}"
              f"{row['fpr_drowsy_mean']:>7.3f}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
