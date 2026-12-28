"""Shared manifest/metric helpers for RGH selection and evaluation."""

from __future__ import annotations

import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

THESIS_ROOT = Path(__file__).resolve().parents[1]
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
SRC_ROOT = THESIS_ROOT / "src"
for _path in (str(SRC_ROOT), str(THESIS_ROOT)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import rule_cv as rc  # noqa: E402
import rule_distraction_cv as rdc  # noqa: E402
from hybrid.alarm import event_mask  # noqa: E402

MANIFEST_PATH = DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "manifest.csv"
FOLDS_PATH = DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "folds.json"
AUX_PATH = (
    DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "results"
    / "distraction_final" / "aux_labels.csv"
)
HYBRID_DIR = DEEP_ROOT / "experiments" / "hybrid"
RGH_DIR = HYBRID_DIR / "rgh"
FEATURES_DIR = RGH_DIR / "features"
CONFIG_PATH = HYBRID_DIR / "config.json"
EVAL_DIR = HYBRID_DIR / "eval"

INT_FIELDS = {
    "frame_index", "y_drowsy", "y_yawning", "y_distracted", "m_state",
    "m_distraction", "m_drowsy", "m_yawning", "m_yawning_loose", "m_distracted",
    "native_label", "in_yawn", "face_found", "mar_available", "v2_valid",
    "glasses", "fold", "y_eye_closed", "m_eye_closed",
}
FLOAT_FIELDS = {"timestamp", "ear", "mar"}
STATE_CLASSES = ("alert", "drowsy", "yawning")
STATE_INDEX = {name: index for index, name in enumerate(STATE_CLASSES)}


def safe_name(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_") or "item"


# ---------------------------------------------------------------------------
# Numeric helpers matching hybrid.rgh / hybrid.features exactly
# ---------------------------------------------------------------------------

FEATURE_CLIP = 8.0


def sigmoid_np(x: np.ndarray | float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    clipped = np.clip(x, -60.0, 60.0)
    out = np.empty_like(clipped)
    positive = clipped >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-clipped[positive]))
    exp_x = np.exp(clipped[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def logit_np(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(arr / (1.0 - arr))


def fit_standardizer(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    mean = np.zeros(X.shape[1], dtype=np.float64)
    scale = np.ones(X.shape[1], dtype=np.float64)
    for col in range(X.shape[1]):
        values = X[:, col]
        finite = np.isfinite(values)
        if not finite.any():
            mean[col] = 0.0
            scale[col] = 1.0
            continue
        mu = float(np.mean(values[finite]))
        sigma = float(np.std(values[finite]))
        if not math.isfinite(sigma) or sigma < 1e-9:
            sigma = 1.0
        mean[col] = mu
        scale[col] = sigma
    return mean, scale


def standardize_matrix(
    X: np.ndarray, mean: Sequence[float], scale: Sequence[float]
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mean_arr = np.asarray(mean, dtype=np.float64)
    scale_arr = np.asarray(scale, dtype=np.float64)
    scale_arr = np.where(np.abs(scale_arr) < 1e-9, 1.0, scale_arr)
    z = (X - mean_arr) / scale_arr
    z = np.clip(z, -FEATURE_CLIP, FEATURE_CLIP)
    z[~np.isfinite(z)] = 0.0
    return z


def apply_rule_expert_numpy(
    model: Mapping[str, object],
    X: np.ndarray,
    feature_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Return calibrated rule-expert probability for every row."""
    X = np.asarray(X, dtype=np.float64)
    if feature_indices is not None:
        X = X[:, list(feature_indices)]
    mean = np.asarray(model["mean"], dtype=np.float64)
    scale = np.asarray(model["scale"], dtype=np.float64)
    weights = np.asarray(model["weights"], dtype=np.float64)
    bias = float(model["bias"])
    Z = standardize_matrix(X, mean, scale)
    raw = Z @ weights + bias
    platt_a = float(model.get("platt_a", 1.0))
    platt_b = float(model.get("platt_b", 0.0))
    return sigmoid_np(platt_a * raw + platt_b)


def apply_cnn_calibration_numpy(
    model: Mapping[str, object], score: np.ndarray
) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    transform = str(model.get("transform", "z"))
    a = float(model.get("a", 1.0))
    b = float(model.get("b", 0.0))
    finite = np.isfinite(score)
    x = np.zeros_like(score)
    if transform == "logit":
        x[finite] = logit_np(score[finite])
    else:
        x[finite] = score[finite]
    p = sigmoid_np(a * x + b)
    p[~finite] = 0.5
    return p


def gate_arrays_from_model(
    model: Mapping[str, object],
    gate_features: Mapping[str, np.ndarray],
    *,
    p_cnn: np.ndarray,
    p_rule: np.ndarray,
    rule_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (gate g, fused logit before final cal, p_final) arrays."""
    names = [str(name) for name in model["features"]]
    # A gate without inputs is one fixed CNN weight (the distraction head).
    X = (
        np.column_stack([np.asarray(gate_features[name], dtype=np.float64) for name in names])
        if names else np.zeros((len(p_cnn), 0), dtype=np.float64)
    )
    mean = np.asarray(model["mean"], dtype=np.float64)
    scale = np.asarray(model["scale"], dtype=np.float64)
    weights = np.asarray(model["weights"], dtype=np.float64)
    bias = float(model["bias"])
    b_final = float(model.get("b_final", 0.0))
    final_a = float(model.get("final_a", 1.0))
    final_b = float(model.get("final_b", 0.0))
    force = bool(model.get("force_cnn_on_invalid", True))
    Z = standardize_matrix(X, mean, scale)
    eta = Z @ weights + bias
    g = sigmoid_np(eta)
    valid = np.asarray(rule_valid, dtype=bool)
    if force:
        g_eff = np.where(valid, g, 1.0)
    else:
        g_eff = g
    a = logit_np(p_cnn)
    c = logit_np(p_rule)
    fused = g_eff * a + (1.0 - g_eff) * c + b_final
    p_final = sigmoid_np(final_a * fused + final_b)
    return g_eff, fused, p_final


def typed_row(raw: Mapping[str, object]) -> dict:
    row = dict(raw)
    for key in INT_FIELDS:
        if key in row:
            value = row.get(key, "")
            row[key] = int(float(value)) if value not in ("", None) else 0
    for key in FLOAT_FIELDS:
        value = row.get(key, "")
        row[key] = float(value) if value not in ("", None) else float("nan")
    return row


def load_manifest() -> list[dict]:
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as handle:
        return [typed_row(row) for row in csv.DictReader(handle)]


def load_aux() -> dict[tuple[str, int], dict]:
    lookup: dict[tuple[str, int], dict] = {}
    with AUX_PATH.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            lookup[(raw["session"], int(raw["frame_index"]))] = {
                "y_distracted": int(raw["y_distracted"]),
                "y_observable": int(raw["y_observable"]),
                "m_scorable": int(raw["m_scorable"]),
                "y_unobservable": int(raw["y_unobservable"]),
            }
    return lookup


def true_state(row: Mapping[str, object]) -> str:
    if int(row["m_yawning"]) and int(row["y_yawning"]):
        return "yawning"
    if int(row["m_drowsy"]):
        return "drowsy" if int(row["y_drowsy"]) else "alert"
    return ""


def average_precision(y_true: Sequence[int], scores: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / positives
    mrecall = np.concatenate(([0.0], recall, [1.0]))
    mprecision = np.concatenate(([1.0], precision, [0.0]))
    for index in range(len(mprecision) - 2, -1, -1):
        mprecision[index] = max(mprecision[index], mprecision[index + 1])
    changes = np.where(mrecall[1:] != mrecall[:-1])[0]
    return float(np.sum((mrecall[changes + 1] - mrecall[changes]) * mprecision[changes + 1]))


def binary_frame_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    tp = int(np.sum((y == 1) & (p == 1)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    tn = int(np.sum((y == 0) & (p == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "fpr": fp / max(fp + tn, 1),
        "accuracy": (tp + tn) / max(len(y), 1),
    }


def drowsiness_frame_event_metrics(
    rows: Sequence[dict],
    states: Sequence[str],
    *,
    visibility: Sequence[bool] | None = None,
    include_visible: bool = False,
) -> dict:
    """Exact current-report drowsiness frame + event metrics (rc.session_events).

    With ``include_visible=True`` appends the visible-only secondary score and
    the missed-due-to-not-seen accounting; existing full-score keys are
    unchanged.
    """
    n = len(rows)
    truth = np.asarray([STATE_INDEX[true_state(row)] for row in rows], dtype=np.int8)
    counts = rc.score_counts(list(range(n)), list(states), truth)
    flat = rc.flat_metrics(counts)
    events = rc.empty_events()
    by_session: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_session[(row["driver"], row["session"])].append(index)
    for indices in by_session.values():
        indices.sort(key=lambda i: int(rows[i]["frame_index"]))
        session_rows = [rows[i] for i in indices]
        session_states = [states[i] for i in indices]
        rc.merge_events(events, rc.session_events(session_rows, session_states))
    rates = {f"event_{key}": value for key, value in rc.event_rates(events).items()}
    metrics = {**flat, **rates}
    if include_visible:
        import dual_metrics
        metrics.update(dual_metrics.drowsiness_dual_metrics(
            rows, states, visibility=visibility
        ))
    return metrics


def distraction_metrics_from_arrays(
    rows: Sequence[dict],
    prediction: Sequence[int] | np.ndarray,
    aux_lookup: Mapping[tuple[str, int], dict],
    *,
    visibility: Sequence[bool] | None = None,
    include_visible: bool = False,
) -> dict:
    y = np.asarray([int(row["y_distracted"]) for row in rows], dtype=bool)
    scorable = np.asarray([
        bool(aux_lookup[(row["session"], int(row["frame_index"]))]["m_scorable"])
        for row in rows
    ], dtype=bool)
    unobservable = np.asarray([
        bool(aux_lookup[(row["session"], int(row["frame_index"]))]["y_unobservable"])
        for row in rows
    ], dtype=bool)
    pred = np.asarray(prediction, dtype=bool)
    lookup = {
        (row["session"], int(row["frame_index"])): (
            int(aux_lookup[(row["session"], int(row["frame_index"]))]["m_scorable"]),
            int(aux_lookup[(row["session"], int(row["frame_index"]))]["y_unobservable"]),
        )
        for row in rows
    }
    frame = rdc.frame_metrics(y, pred, scorable, unobservable)
    event = rdc.scoped_event_metrics(rows, pred, lookup)
    metrics = {**frame, **event}
    if include_visible:
        import dual_metrics
        metrics.update(dual_metrics.distraction_dual_metrics(
            rows, pred, aux_lookup, visibility=visibility
        ))
    return metrics


def mean_lag_drowsy(rows: Sequence[dict], states: Sequence[str],
                    target: str = "drowsy") -> float:
    by_session: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_session[(row["driver"], row["session"])].append(index)
    lags = []
    pred_class = target
    gt_key = "y_drowsy" if target == "drowsy" else "y_yawning"
    mask_key = "m_drowsy" if target == "drowsy" else "m_yawning_loose"
    for indices in by_session.values():
        indices.sort(key=lambda i: int(rows[i]["frame_index"]))
        times = [float(rows[i]["timestamp"]) for i in indices]
        gt = [1 if int(rows[i][gt_key]) and int(rows[i][mask_key]) else 0 for i in indices]
        pred = [1 if states[i] == pred_class else 0 for i in indices]
        pred = event_mask(pred, target)
        for start, end in rc.runs(gt):
            if times[end] - times[start] < rc.EVENT_MIN_EVENT_SECONDS:
                continue
            first = next((i for i in range(start, end + 1) if pred[i]), None)
            if first is not None:
                lags.append(times[first] - times[start])
    return float(np.mean(lags)) if lags else float("inf")
