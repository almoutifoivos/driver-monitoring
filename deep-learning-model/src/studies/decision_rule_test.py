"""Read-only decision-layer test for the final multi-crop model (v2).

This is a *test*, not a model change. It never retrains anything, never writes
to ``results/``, ``checkpoints/`` or the feature cache, and fails if any input
artefact changes during the run.

Steps
-----
P0  Threshold rules: official F1 vs fixed 0.5 vs balanced accuracy vs MCC vs
    prior matching, on exactly the official per-fold scores.
P1  Platt calibration on inner-validation drivers, then a 0.5 threshold.
P2  Causal per-session normalisation (expanding and EWMA) against the
    transductive per-session z-score upper bound.
P3  State decision: current per-label cuts vs a joint 3-class search vs a
    calibrated 0.5 cascade.
P4  Threshold-free arm comparison from the stored per-arm predictions.

Every output goes under ``experiments/distraction_decision_test``.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import gc
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch

from wfml_baseline import positive_prob, primary_indices, true_state
from wfml_config import (
    CHECKPOINT_DIR,
    EXPERIMENT_ROOT,
    FOLDS_PATH,
    PROJECT_ROOT,
    RESULTS_DIR,
    SAMPLE_FPS,
    THRESHOLD_GRID,
)
from wfml_data import load_dense_features, load_manifest, predict_logits
from wfml_metrics import (
    average_precision,
    auroc,
    binary_metrics,
    mcc,
    multiclass_report,
    smooth_by_session,
)
from wfml_model import load_binary_head_checkpoint, load_head_checkpoint
from wfml_normalized_eval import normalize_by_session, sigmoid, v2_fold_thresholds
from wfml_train import primary_rows

WINDOW = max(1, int(round(0.5 * SAMPLE_FPS)))
Z_GRID = tuple(round(-5.0 + 0.01 * index, 2) for index in range(1001))
JOINT_GRID = tuple(round(0.02 * index, 2) for index in range(1, 50))

STATE_CLASSES = ("alert", "drowsy", "yawning")
STATE_INDEX = {name: index for index, name in enumerate(STATE_CLASSES)}
DIST_CLASSES = ("alert", "distracted")
LABELS = ("drowsy", "yawning", "distracted")

DEFAULT_OUT = PROJECT_ROOT / "experiments" / "distraction_decision_test"
FEATURES_DIR = EXPERIMENT_ROOT / "features"
STD_FLOOR = 1e-4

TRANSFORMS = ("none", "platt", "z_session", "z_causal_expanding", "z_causal_ewma")
DEPLOYABLE_TRANSFORMS = ("none", "platt", "z_causal_expanding", "z_causal_ewma")
RULES = ("fixed", "f1", "balacc", "mcc", "prior")


# ---------------------------------------------------------------------------
# Output guard
# ---------------------------------------------------------------------------

def resolve_out(path: Path) -> Path:
    out = Path(path).resolve()
    experiments = (PROJECT_ROOT / "experiments").resolve()
    if experiments not in out.parents:
        raise SystemExit(f"refusing to write outside {experiments}: {out}")
    forbidden = [
        (PROJECT_ROOT / "results").resolve(),
        (PROJECT_ROOT / "checkpoints").resolve(),
        (PROJECT_ROOT / "data").resolve(),
        (PROJECT_ROOT / "data_gaze_distraction").resolve(),
        (EXPERIMENT_ROOT / "results").resolve(),
        (EXPERIMENT_ROOT / "checkpoints").resolve(),
        FEATURES_DIR.resolve(),
    ]
    if any(out == item for item in forbidden):
        raise SystemExit(f"refusing to write to protected path: {out}")
    return out


def input_paths() -> List[Path]:
    paths = sorted(RESULTS_DIR.glob("predictions_*.csv"))
    for name in ("metrics.json", "training_v2.json", "training_wfml.json"):
        candidate = RESULTS_DIR / name
        if candidate.is_file():
            paths.append(candidate)
    paths.extend(sorted(CHECKPOINT_DIR.rglob("*.pt")))
    paths.extend(sorted(FEATURES_DIR.glob("*.npy")))
    return paths


def snapshot(paths: Iterable[Path]) -> Dict[str, List[int]]:
    result = {}
    for path in paths:
        if path.is_file():
            stat = path.stat()
            result[str(path)] = [int(stat.st_size), int(stat.st_mtime_ns)]
    return result


# ---------------------------------------------------------------------------
# Small numerical helpers
# ---------------------------------------------------------------------------

def positive_rate(rows: Sequence[dict], indices: Sequence[int], label: str) -> float:
    values = [rows[i][f"y_{label}"] for i in indices if rows[i][f"m_{label}"]]
    return float(np.mean(values)) if values else 0.5


def label_mask(rows: Sequence[dict], label: str) -> np.ndarray:
    return np.asarray([bool(row[f"m_{label}"]) for row in rows], dtype=bool)


def targets(rows: Sequence[dict], label: str) -> np.ndarray:
    return np.asarray([int(row[f"y_{label}"]) for row in rows], dtype=np.int64)


def state_mask(rows: Sequence[dict]) -> np.ndarray:
    return np.asarray([bool(true_state(row)) for row in rows], dtype=bool)


def macro_f1_binary(y: np.ndarray, pred: np.ndarray) -> float:
    return float(multiclass_report(y, pred, DIST_CLASSES)["macro_f1"])


def macro_f1_state(y: np.ndarray, pred: np.ndarray) -> float:
    return float(multiclass_report(y, pred, STATE_CLASSES)["macro_f1"])


def metric_at(y: np.ndarray, score: np.ndarray, cut: float, metric: str) -> float:
    pred = (score >= cut).astype(np.int64)
    if metric == "f1":
        return float(binary_metrics(y, score, cut)["f1"])
    if metric == "balanced_accuracy":
        return float(binary_metrics(y, score, cut)["balanced_accuracy"])
    if metric == "mcc":
        return float(mcc(y, pred))
    raise ValueError(metric)


def best_cut(
    y: np.ndarray,
    score: np.ndarray,
    grid: Sequence[float],
    metric: str,
) -> Tuple[float, float]:
    best_value = -1.0
    best_threshold = 0.5
    for cut in grid:
        value = metric_at(y, score, cut, metric)
        if value > best_value:
            best_value = value
            best_threshold = float(cut)
    return best_threshold, best_value


def prior_cut(score: np.ndarray, target: float) -> float:
    values = np.sort(np.asarray(score, dtype=np.float64))[::-1]
    n = len(values)
    k = int(round(float(target) * n))
    if k <= 0:
        return float(values[0] + 1e-6) if n else 0.5
    if k >= n:
        return float(values[-1] - 1e-6) if n else 0.5
    return float((values[k - 1] + values[k]) / 2.0)


def choose_cut(
    rule: str,
    y: np.ndarray,
    score: np.ndarray,
    grid: Sequence[float],
    fixed: float,
    prior: float,
) -> float:
    if rule == "fixed":
        return float(fixed)
    if rule == "prior":
        return prior_cut(score, prior)
    metric = {"f1": "f1", "balacc": "balanced_accuracy", "mcc": "mcc"}[rule]
    return best_cut(y, score, grid, metric)[0]


def fit_platt(score: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Two-parameter Platt scaling: p_cal = sigmoid(a * logit(p) + b)."""
    score = np.clip(np.asarray(score, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y, dtype=np.float64)
    if len(score) == 0 or y.min() == y.max():
        return 1.0, 0.0
    x = np.log(score / (1.0 - score))
    design = np.column_stack([x, np.ones_like(x)])
    weights = np.array([1.0, 0.0], dtype=np.float64)
    ridge = 1e-6
    for _ in range(50):
        logits = design @ weights
        mu = 1.0 / (1.0 + np.exp(-logits))
        gradient = design.T @ (mu - y) + ridge * weights
        curvature = (design * (mu * (1.0 - mu))[:, None]).T @ design + ridge * np.eye(2)
        try:
            step = np.linalg.solve(curvature, gradient)
        except np.linalg.LinAlgError:
            break
        weights -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return float(weights[0]), float(weights[1])


def apply_platt(score: np.ndarray, a: float, b: float) -> np.ndarray:
    score = np.clip(np.asarray(score, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = a * np.log(score / (1.0 - score)) + b
    return 1.0 / (1.0 + np.exp(-logits))


def _session_order(rows: Sequence[dict]) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["session"], []).append(index)
    return {
        key: sorted(indices, key=lambda i: int(rows[i]["frame_index"]))
        for key, indices in groups.items()
    }


def causal_expanding(
    rows: Sequence[dict],
    scores: np.ndarray,
    fallback_mean: float,
    fallback_std: float,
    warmup_frames: int,
) -> np.ndarray:
    """Causal z-score using only past scores of the same session."""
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
    """Causal z-score with an exponential moving mean/variance."""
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


def build_variants(
    rows_inner: Sequence[dict],
    scores_inner: np.ndarray,
    rows_test: Sequence[dict],
    scores_test: np.ndarray,
    mask_inner: np.ndarray,
    y_inner: np.ndarray,
    warmup_frames: int,
    half_life_frames: float,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, Sequence[float], float]]:
    """Return transform -> (inner, test, grid, fixed_threshold)."""
    variants: Dict[str, Tuple[np.ndarray, np.ndarray, Sequence[float], float]] = {}
    variants["none"] = (scores_inner, scores_test, THRESHOLD_GRID, 0.5)

    a, b = fit_platt(scores_inner[mask_inner], y_inner[mask_inner])
    variants["platt"] = (
        apply_platt(scores_inner, a, b),
        apply_platt(scores_test, a, b),
        THRESHOLD_GRID,
        0.5,
    )

    variants["z_session"] = (
        normalize_by_session(list(rows_inner), scores_inner),
        normalize_by_session(list(rows_test), scores_test),
        Z_GRID,
        0.0,
    )

    fallback_mean = float(np.mean(scores_inner)) if len(scores_inner) else 0.5
    fallback_std = float(np.std(scores_inner)) if len(scores_inner) else 0.2
    variants["z_causal_expanding"] = (
        causal_expanding(rows_inner, scores_inner, fallback_mean, fallback_std, warmup_frames),
        causal_expanding(rows_test, scores_test, fallback_mean, fallback_std, warmup_frames),
        Z_GRID,
        0.0,
    )
    variants["z_causal_ewma"] = (
        causal_ewma(rows_inner, scores_inner, fallback_mean, fallback_std, half_life_frames),
        causal_ewma(rows_test, scores_test, fallback_mean, fallback_std, half_life_frames),
        Z_GRID,
        0.0,
    )
    return variants


# ---------------------------------------------------------------------------
# Per-fold score extraction (read-only), matching the official protocol
# ---------------------------------------------------------------------------

def train_drivers_for(folds: dict, fold: int) -> List[str]:
    info = folds["folds"][str(fold)]
    return sorted(set(folds["drivers"]) - set(info["test_drivers"]) - set(info["inner_val_drivers"]))


def make_view(
    tune_rows: Sequence[dict],
    tune_scores: np.ndarray,
    tune_y: np.ndarray,
    tune_mask: np.ndarray,
    test_rows: Sequence[dict],
    test_scores: np.ndarray,
    test_mask: np.ndarray,
    test_y: np.ndarray,
    prior: float,
) -> dict:
    return {
        "tune_rows": list(tune_rows),
        "tune_scores": np.asarray(tune_scores, dtype=np.float64),
        "tune_y": np.asarray(tune_y, dtype=np.int64),
        "tune_mask": np.asarray(tune_mask, dtype=bool),
        "test_rows": list(test_rows),
        "test_scores": np.asarray(test_scores, dtype=np.float64),
        "test_mask": np.asarray(test_mask, dtype=bool),
        "test_y": np.asarray(test_y, dtype=np.int64),
        "prior": float(prior),
    }


def make_joint_view(
    inner_rows: Sequence[dict],
    inner_drowsy: np.ndarray,
    inner_yawning: np.ndarray,
    test_rows: Sequence[dict],
    test_drowsy: np.ndarray,
    test_yawning: np.ndarray,
) -> dict:
    return {
        "inner_rows": list(inner_rows),
        "inner_drowsy": np.asarray(inner_drowsy, dtype=np.float64),
        "inner_yawning": np.asarray(inner_yawning, dtype=np.float64),
        "inner_mask": state_mask(inner_rows),
        "test_rows": list(test_rows),
        "test_drowsy": np.asarray(test_drowsy, dtype=np.float64),
        "test_yawning": np.asarray(test_yawning, dtype=np.float64),
        "test_mask": state_mask(test_rows),
    }


def wfml_fold(
    fold: int,
    rows: List[dict],
    folds: dict,
    features: np.ndarray,
    has_view: np.ndarray,
    device: torch.device,
) -> dict:
    info = folds["folds"][str(fold)]
    inner_idx = [i for i in primary_rows(rows, info["inner_val_drivers"]) if has_view[i]]
    test_idx = [i for i in primary_rows(rows, info["test_drivers"]) if has_view[i]]
    train_idx = [i for i in primary_rows(rows, train_drivers_for(folds, fold)) if has_view[i]]

    head, checkpoint = load_head_checkpoint(CHECKPOINT_DIR / "wfml" / f"fold_{fold}.pt", device)
    inner_probs = sigmoid(predict_logits(head, features[inner_idx], device))
    test_probs = sigmoid(predict_logits(head, features[test_idx], device))

    inner_rows = [rows[i] for i in inner_idx]
    test_rows = [rows[i] for i in test_idx]
    inner_scores = {
        label: smooth_by_session(inner_rows, inner_probs[:, index], WINDOW)
        for index, label in enumerate(LABELS)
    }
    test_scores = {
        label: smooth_by_session(test_rows, test_probs[:, index], WINDOW)
        for index, label in enumerate(LABELS)
    }

    views = {}
    for index, label in enumerate(LABELS):
        views[label] = make_view(
            inner_rows, inner_scores[label],
            targets(inner_rows, label), label_mask(inner_rows, label),
            test_rows, test_scores[label],
            label_mask(test_rows, label), targets(test_rows, label),
            positive_rate(rows, train_idx, label),
        )
    joint = make_joint_view(
        inner_rows, inner_scores["drowsy"], inner_scores["yawning"],
        test_rows, test_scores["drowsy"], test_scores["yawning"],
    )
    thresholds = checkpoint.get("thresholds", {})
    return {
        "arm": "wfml",
        "fold": fold,
        "views": views,
        "joint": joint,
        "official": {
            "distracted": float(thresholds.get("distracted", 0.5)),
            "drowsy": float(thresholds.get("drowsy", 0.5)),
            "yawning": float(thresholds.get("yawning", 0.5)),
            "fusion_weight": None,
        },
    }


def v2_fold(
    fold: int,
    rows: List[dict],
    folds: dict,
    eye_features: np.ndarray,
    eye_has: np.ndarray,
    mouth_features: np.ndarray,
    mouth_has: np.ndarray,
    device: torch.device,
) -> dict:
    info = folds["folds"][str(fold)]
    inner_base = primary_indices(rows, info["inner_val_drivers"])
    test_base = primary_indices(rows, info["test_drivers"])
    train_base = primary_indices(rows, train_drivers_for(folds, fold))

    eye_head, eye_ckpt = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "eye_state.pt", device)
    mouth_head, mouth_ckpt = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "mouth_yawn.pt", device)
    deye_head, _ = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "distraction_eye.pt", device)
    dmouth_head, _ = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "distraction_mouth.pt", device)

    threshold_info = v2_fold_thresholds(fold)
    fusion = float(threshold_info["fusion_weight"])

    def fill(head, features, has, base) -> np.ndarray:
        values = np.zeros(len(base), dtype=np.float64)
        positions = [p for p, index in enumerate(base) if has[index]]
        if positions:
            matrix = features[[base[p] for p in positions]]
            for position, value in zip(positions, positive_prob(head, matrix, device)):
                values[position] = value
        return values

    test_rows = [rows[i] for i in test_base]
    test_closed = smooth_by_session(test_rows, fill(eye_head, eye_features, eye_has, test_base), WINDOW)
    test_yawn = smooth_by_session(test_rows, fill(mouth_head, mouth_features, mouth_has, test_base), WINDOW)
    test_eye_dist = smooth_by_session(test_rows, fill(deye_head, eye_features, eye_has, test_base), WINDOW)
    test_mouth_dist = smooth_by_session(test_rows, fill(dmouth_head, mouth_features, mouth_has, test_base), WINDOW)
    test_dist = fusion * test_eye_dist + (1.0 - fusion) * test_mouth_dist

    inner_drowsy = [i for i in inner_base if rows[i]["m_drowsy"] and eye_has[i]]
    inner_yawn = [i for i in inner_base if rows[i]["m_yawning"] and mouth_has[i]]
    inner_dist = [i for i in inner_base if rows[i]["m_distracted"] and eye_has[i] and mouth_has[i]]

    drowsy_rows = [rows[i] for i in inner_drowsy]
    drowsy_scores = smooth_by_session(
        drowsy_rows, positive_prob(eye_head, eye_features[inner_drowsy], device), WINDOW)
    yawn_rows = [rows[i] for i in inner_yawn]
    yawn_scores = smooth_by_session(
        yawn_rows, positive_prob(mouth_head, mouth_features[inner_yawn], device), WINDOW)
    dist_rows = [rows[i] for i in inner_dist]
    dist_eye = smooth_by_session(
        dist_rows, positive_prob(deye_head, eye_features[inner_dist], device), WINDOW)
    dist_mouth = smooth_by_session(
        dist_rows, positive_prob(dmouth_head, mouth_features[inner_dist], device), WINDOW)
    dist_scores = fusion * dist_eye + (1.0 - fusion) * dist_mouth

    views = {
        "drowsy": make_view(
            drowsy_rows, drowsy_scores,
            targets(drowsy_rows, "drowsy"), np.ones(len(drowsy_rows), dtype=bool),
            test_rows, test_closed,
            label_mask(test_rows, "drowsy"), targets(test_rows, "drowsy"),
            positive_rate(rows, train_base, "drowsy"),
        ),
        "yawning": make_view(
            yawn_rows, yawn_scores,
            targets(yawn_rows, "yawning"), np.ones(len(yawn_rows), dtype=bool),
            test_rows, test_yawn,
            label_mask(test_rows, "yawning"), targets(test_rows, "yawning"),
            positive_rate(rows, train_base, "yawning"),
        ),
        "distracted": make_view(
            dist_rows, dist_scores,
            targets(dist_rows, "distracted"), np.ones(len(dist_rows), dtype=bool),
            test_rows, test_dist,
            label_mask(test_rows, "distracted"), targets(test_rows, "distracted"),
            positive_rate(rows, train_base, "distracted"),
        ),
    }

    inner_rows = [rows[i] for i in inner_base]
    inner_closed = smooth_by_session(
        inner_rows, fill(eye_head, eye_features, eye_has, inner_base), WINDOW)
    inner_yawn_all = smooth_by_session(
        inner_rows, fill(mouth_head, mouth_features, mouth_has, inner_base), WINDOW)
    joint = make_joint_view(
        inner_rows, inner_closed, inner_yawn_all,
        test_rows, test_closed, test_yawn,
    )

    return {
        "arm": "v2",
        "fold": fold,
        "views": views,
        "joint": joint,
        "official": {
            "distracted": float(threshold_info["distracted"]),
            "drowsy": float(eye_ckpt.get("thresholds", {}).get("drowsy", 0.5)),
            "yawning": float(mouth_ckpt.get("thresholds", {}).get("yawning", 0.5)),
            "fusion_weight": fusion,
        },
    }


# ---------------------------------------------------------------------------
# P0-P2: distraction rules
# ---------------------------------------------------------------------------

def evaluate_distraction_fold(
    data: dict,
    warmup_frames: int,
    half_life_frames: float,
    per_fold_rows: List[dict],
    per_driver_rows: List[dict],
    summary_rows: Dict[Tuple[str, str, str], List[dict]],
) -> None:
    arm, fold = data["arm"], data["fold"]
    view = data["views"]["distracted"]
    tune_rows, tune_scores = view["tune_rows"], view["tune_scores"]
    tune_mask, tune_y = view["tune_mask"], view["tune_y"]
    test_rows, test_scores = view["test_rows"], view["test_scores"]
    test_mask, test_y = view["test_mask"], view["test_y"]
    drivers_test = np.asarray([row["driver"] for row in test_rows], dtype=object)

    ap = average_precision(test_y[test_mask], test_scores[test_mask])
    auc = auroc(test_y[test_mask], test_scores[test_mask])

    variants = build_variants(
        tune_rows, tune_scores, test_rows, test_scores,
        tune_mask, tune_y, warmup_frames, half_life_frames,
    )

    official = data["official"]["distracted"]
    pred = (test_scores[test_mask] >= official).astype(np.int64)
    official_report = binary_metrics(test_y[test_mask], test_scores[test_mask], official)
    official_record = {
        "arm": arm, "transform": "none", "rule": "official",
        "fold": fold, "n": int(test_mask.sum()),
        "macro_f1": macro_f1_binary(test_y[test_mask], pred),
        "distracted_f1": float(official_report["f1"]),
        "accuracy": float(official_report["accuracy"]),
        "mcc": float(mcc(test_y[test_mask], pred)),
        "fpr": float(1.0 - official_report["specificity"]),
        "predicted_rate": float(pred.mean()),
        "threshold": float(official),
        "ap": float(ap), "auroc": float(auc),
    }
    per_fold_rows.append(official_record)
    summary_rows.setdefault((arm, "none", "official"), []).append(official_record)

    for driver in sorted(set(drivers_test[test_mask])):
        subset = test_mask & (drivers_test == driver)
        if not subset.any():
            continue
        driver_pred = (test_scores[subset] >= official).astype(np.int64)
        driver_report = binary_metrics(test_y[subset], test_scores[subset], official)
        per_driver_rows.append({
            "arm": arm, "transform": "none", "rule": "official",
            "fold": fold, "driver": driver, "n": int(subset.sum()),
            "macro_f1": macro_f1_binary(test_y[subset], driver_pred),
            "accuracy": float(driver_report["accuracy"]),
            "mcc": float(mcc(test_y[subset], driver_pred)),
            "fpr": float(1.0 - driver_report["specificity"]),
            "predicted_rate": float(driver_pred.mean()),
        })

    for transform, (inner_scores, test_variant, grid, fixed) in variants.items():
        for rule in RULES:
            cut = choose_cut(
                rule, tune_y[tune_mask], inner_scores[tune_mask],
                grid, fixed, view["prior"],
            )
            report = binary_metrics(test_y[test_mask], test_variant[test_mask], cut)
            prediction = (test_variant[test_mask] >= cut).astype(np.int64)
            record = {
                "arm": arm, "transform": transform, "rule": rule,
                "fold": fold, "n": int(test_mask.sum()),
                "macro_f1": macro_f1_binary(test_y[test_mask], prediction),
                "distracted_f1": float(report["f1"]),
                "accuracy": float(report["accuracy"]),
                "mcc": float(mcc(test_y[test_mask], prediction)),
                "fpr": float(1.0 - report["specificity"]),
                "predicted_rate": float(prediction.mean()),
                "threshold": float(cut),
                "ap": float(ap), "auroc": float(auc),
            }
            per_fold_rows.append(record)
            summary_rows.setdefault((arm, transform, rule), []).append(record)

            for driver in sorted(set(drivers_test[test_mask])):
                subset = test_mask & (drivers_test == driver)
                if not subset.any():
                    continue
                driver_pred = (test_variant[subset] >= cut).astype(np.int64)
                driver_report = binary_metrics(test_y[subset], test_variant[subset], cut)
                per_driver_rows.append({
                    "arm": arm, "transform": transform, "rule": rule,
                    "fold": fold, "driver": driver, "n": int(subset.sum()),
                    "macro_f1": macro_f1_binary(test_y[subset], driver_pred),
                    "accuracy": float(driver_report["accuracy"]),
                    "mcc": float(mcc(test_y[subset], driver_pred)),
                    "fpr": float(1.0 - driver_report["specificity"]),
                    "predicted_rate": float(driver_pred.mean()),
                })


# ---------------------------------------------------------------------------
# P3: state rules
# ---------------------------------------------------------------------------

def joint_state_cut(
    rows: Sequence[dict],
    p_drowsy: np.ndarray,
    p_yawning: np.ndarray,
    mask: np.ndarray,
    grid: Sequence[float],
) -> Tuple[float, float, float]:
    indices = np.flatnonzero(mask)
    y = np.asarray(
        [STATE_INDEX.get(true_state(rows[i]), -1) for i in indices], dtype=np.int64)
    pd = p_drowsy[indices]
    py = p_yawning[indices]
    best_value, best_drowsy, best_yawning = -1.0, 0.5, 0.5
    drowsy_flags = {cut: (pd >= cut) for cut in grid}
    for yawning_cut in grid:
        yawn = py >= yawning_cut
        for drowsy_cut in grid:
            pred = np.where(yawn, 2, np.where(drowsy_flags[drowsy_cut], 1, 0))
            value = macro_f1_state(y, pred)
            if value > best_value:
                best_value = value
                best_drowsy = float(drowsy_cut)
                best_yawning = float(yawning_cut)
    return best_drowsy, best_yawning, best_value


def evaluate_state_fold(
    data: dict,
    warmup_frames: int,
    half_life_frames: float,
    state_rows: List[dict],
    summary_rows: Dict[Tuple[str, str, str], List[dict]],
) -> None:
    arm, fold = data["arm"], data["fold"]
    drowsy_view = data["views"]["drowsy"]
    yawn_view = data["views"]["yawning"]
    joint = data["joint"]
    test_rows = joint["test_rows"]
    mask_test = joint["test_mask"]
    if not joint["inner_mask"].any() or not mask_test.any():
        return

    drowsy_variants = build_variants(
        drowsy_view["tune_rows"], drowsy_view["tune_scores"],
        drowsy_view["test_rows"], drowsy_view["test_scores"],
        drowsy_view["tune_mask"], drowsy_view["tune_y"],
        warmup_frames, half_life_frames,
    )
    yawn_variants = build_variants(
        yawn_view["tune_rows"], yawn_view["tune_scores"],
        yawn_view["test_rows"], yawn_view["test_scores"],
        yawn_view["tune_mask"], yawn_view["tune_y"],
        warmup_frames, half_life_frames,
    )

    y_all = np.asarray(
        [STATE_INDEX.get(true_state(row), -1) for row in test_rows], dtype=np.int64)
    y_true = y_all[mask_test]

    combinations = [
        ("none", "current_f1"),
        ("none", "balacc"),
        ("none", "joint"),
        ("platt", "fixed"),
        ("z_causal_expanding", "balacc"),
        ("z_session", "balacc"),
    ]
    for transform, rule in combinations:
        inner_d = drowsy_variants[transform][0]
        test_d = drowsy_variants[transform][1]
        inner_y = yawn_variants[transform][0]
        test_y = yawn_variants[transform][1]
        grid = drowsy_variants[transform][2]
        fixed = drowsy_variants[transform][3]

        if rule == "joint":
            t_drowsy, t_yawning, _ = joint_state_cut(
                joint["inner_rows"], joint["inner_drowsy"], joint["inner_yawning"],
                joint["inner_mask"], JOINT_GRID)
        elif rule in ("current_f1", "balacc"):
            metric_rule = "f1" if rule == "current_f1" else "balacc"
            t_drowsy = choose_cut(
                metric_rule,
                drowsy_view["tune_y"][drowsy_view["tune_mask"]],
                inner_d[drowsy_view["tune_mask"]], grid, fixed, drowsy_view["prior"],
            )
            t_yawning = choose_cut(
                metric_rule,
                yawn_view["tune_y"][yawn_view["tune_mask"]],
                inner_y[yawn_view["tune_mask"]], grid, fixed, yawn_view["prior"],
            )
        else:
            t_drowsy = t_yawning = float(fixed)

        pred = np.where(
            test_y[mask_test] >= t_yawning, 2,
            np.where(test_d[mask_test] >= t_drowsy, 1, 0),
        )
        report = multiclass_report(y_true, pred, STATE_CLASSES)
        record = {
            "arm": arm, "transform": transform, "rule": rule,
            "fold": fold, "n": int(mask_test.sum()),
            "state_macro_f1": float(report["macro_f1"]),
            "state_accuracy": float(report["accuracy"]),
            "threshold_drowsy": float(t_drowsy),
            "threshold_yawning": float(t_yawning),
            "pred_alert": float(np.mean(pred == 0)),
            "pred_drowsy": float(np.mean(pred == 1)),
            "pred_yawning": float(np.mean(pred == 2)),
        }
        for item in report["per_class"]:
            record[f"f1_{item['class']}"] = float(item["f1"])
        state_rows.append(record)
        summary_rows.setdefault((arm, transform, rule), []).append(record)


# ---------------------------------------------------------------------------
# P4: arm comparison from stored predictions
# ---------------------------------------------------------------------------

def arm_comparison(arms: Sequence[str]) -> List[dict]:
    rows_out = []
    for arm in arms:
        path = RESULTS_DIR / f"predictions_{arm}.csv"
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            rows = [
                row for row in csv.DictReader(handle)
                if row["task"] == "distraction" and row["m_distracted"] == "1"
            ]
        if not rows:
            continue
        folds = sorted({row["fold"] for row in rows}, key=int)
        per_fold_f1, per_fold_rate, per_fold_ap, per_fold_official = [], [], [], []
        for fold in folds:
            subset = [row for row in rows if row["fold"] == fold]
            y = np.asarray([int(row["y_distracted"]) for row in subset], dtype=np.int64)
            score = np.asarray([float(row["p_distracted_smooth"]) for row in subset], dtype=np.float64)
            pred = (score >= 0.5).astype(np.int64)
            per_fold_f1.append(macro_f1_binary(y, pred))
            per_fold_rate.append(float(pred.mean()))
            per_fold_ap.append(float(average_precision(y, score)))
            official = np.asarray([float(row["threshold_distracted"]) for row in subset], dtype=np.float64)
            per_fold_official.append(macro_f1_binary(y, (score >= official).astype(np.int64)))
        rows_out.append({
            "arm": arm,
            "folds": len(folds),
            "fixed_0.5_f1_mean": float(np.mean(per_fold_f1)),
            "fixed_0.5_f1_sd": float(np.std(per_fold_f1, ddof=1)) if len(per_fold_f1) > 1 else 0.0,
            "fixed_0.5_predrate_mean": float(np.mean(per_fold_rate)),
            "ap_mean": float(np.nanmean(per_fold_ap)),
            "ap_sd": float(np.nanstd(per_fold_ap, ddof=1)) if len(per_fold_ap) > 1 else 0.0,
            "official_tuned_f1_mean": float(np.mean(per_fold_official)),
        })
    return rows_out


# ---------------------------------------------------------------------------
# Aggregation and output
# ---------------------------------------------------------------------------

def summarize(
    summary_rows: Dict[Tuple[str, str, str], List[dict]],
    metric: str,
    extra: Sequence[str],
) -> List[dict]:
    out = []
    for (arm, transform, rule), records in sorted(summary_rows.items()):
        values = np.asarray([record[metric] for record in records], dtype=np.float64)
        row = {
            "arm": arm, "transform": transform, "rule": rule,
            f"{metric}_mean": float(np.mean(values)),
            f"{metric}_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "folds": len(records),
        }
        for field in extra:
            series = np.asarray([record[field] for record in records], dtype=np.float64)
            row[f"{field}_mean"] = float(np.mean(series))
            row[f"{field}_sd"] = float(np.std(series, ddof=1)) if len(series) > 1 else 0.0
        out.append(row)
    return out


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def pick_best(rows: Sequence[dict], metric: str, allowed: Sequence[str]) -> dict:
    candidates = [
        row for row in rows
        if row["transform"] in allowed and row["rule"] not in ("official",)
    ]
    if not candidates:
        return {}
    return max(candidates, key=lambda row: (row[f"{metric}_mean"], -row[f"{metric}_sd"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--folds", type=str, default="1,2,3,4,5")
    parser.add_argument("--arms", type=str, default="v2,wfml,face,face_aux,driver,whole_aux",
                        help="Arms for the P4 comparison.")
    parser.add_argument("--warmup-seconds", type=float, default=10.0)
    parser.add_argument("--ewma-half-life", type=float, default=15.0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--skip-state", action="store_true")
    parser.add_argument("--skip-arms", action="store_true")
    parser.add_argument("--quick", action="store_true",
                        help="Fold 1 only, skip the arm comparison (smoke test).")
    args = parser.parse_args()

    out = resolve_out(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fold_numbers = [int(value) for value in args.folds.split(",") if value.strip()]
    if args.quick:
        fold_numbers = [fold_numbers[0]]
        args.skip_arms = True

    before = snapshot(input_paths())
    config = {
        "folds": fold_numbers,
        "arms": [arm.strip() for arm in args.arms.split(",") if arm.strip()],
        "warmup_seconds": args.warmup_seconds,
        "ewma_half_life_seconds": args.ewma_half_life,
        "window_frames": WINDOW,
        "sample_fps": SAMPLE_FPS,
    }
    (out / "run_manifest.json").write_text(json.dumps({
        "config": config, "inputs_before": before,
    }, indent=2), encoding="utf-8")

    warmup_frames = max(1, int(round(args.warmup_seconds * SAMPLE_FPS)))
    half_life_frames = max(1.0, args.ewma_half_life * SAMPLE_FPS)
    device = torch.device(args.device)

    rows = load_manifest()
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    print(f"Manifest rows: {len(rows)} | folds: {fold_numbers} | output: {out}")

    per_fold_rows: List[dict] = []
    per_driver_rows: List[dict] = []
    distraction_summary: Dict[Tuple[str, str, str], List[dict]] = {}
    state_records: List[dict] = []
    state_summary: Dict[Tuple[str, str, str], List[dict]] = {}

    for arm in ("v2", "wfml"):
        print(f"\n=== {arm}: loading features ===")
        if arm == "v2":
            eye_features, eye_has = load_dense_features("eye224", len(rows))
            mouth_features, mouth_has = load_dense_features("mouth224", len(rows))
            for fold in fold_numbers:
                data = v2_fold(fold, rows, folds, eye_features, eye_has,
                               mouth_features, mouth_has, device)
                evaluate_distraction_fold(data, warmup_frames, half_life_frames,
                                          per_fold_rows, per_driver_rows, distraction_summary)
                if not args.skip_state:
                    evaluate_state_fold(data, warmup_frames, half_life_frames,
                                        state_records, state_summary)
                print(f"  fold {fold} done")
            del eye_features, mouth_features, eye_has, mouth_has
        else:
            features, has_view = load_dense_features("whole448", len(rows))
            for fold in fold_numbers:
                data = wfml_fold(fold, rows, folds, features, has_view, device)
                evaluate_distraction_fold(data, warmup_frames, half_life_frames,
                                          per_fold_rows, per_driver_rows, distraction_summary)
                if not args.skip_state:
                    evaluate_state_fold(data, warmup_frames, half_life_frames,
                                        state_records, state_summary)
                print(f"  fold {fold} done")
            del features, has_view
        gc.collect()

    distraction_fields = [
        "arm", "transform", "rule", "fold", "n", "macro_f1", "distracted_f1",
        "accuracy", "mcc", "fpr", "predicted_rate", "threshold", "ap", "auroc",
    ]
    write_csv(out / "per_fold.csv", per_fold_rows, distraction_fields)
    write_csv(
        out / "per_driver.csv", per_driver_rows,
        ["arm", "transform", "rule", "fold", "driver", "n",
         "macro_f1", "accuracy", "mcc", "fpr", "predicted_rate"],
    )
    rules_summary = summarize(
        distraction_summary, "macro_f1",
        ["distracted_f1", "accuracy", "mcc", "fpr", "predicted_rate", "threshold", "ap", "auroc"],
    )
    write_csv(
        out / "rules_summary.csv", rules_summary,
        ["arm", "transform", "rule", "folds", "macro_f1_mean", "macro_f1_sd",
         "distracted_f1_mean", "distracted_f1_sd", "accuracy_mean", "accuracy_sd",
         "mcc_mean", "mcc_sd", "fpr_mean", "fpr_sd",
         "predicted_rate_mean", "predicted_rate_sd",
         "threshold_mean", "threshold_sd", "ap_mean", "ap_sd"],
    )

    state_rows_out = summarize(
        state_summary, "state_macro_f1",
        ["state_accuracy", "threshold_drowsy", "threshold_yawning",
         "pred_alert", "pred_drowsy", "pred_yawning",
         "f1_alert", "f1_drowsy", "f1_yawning"],
    )
    write_csv(
        out / "state_per_fold.csv", state_records,
        ["arm", "transform", "rule", "fold", "n", "state_macro_f1",
         "state_accuracy", "threshold_drowsy", "threshold_yawning",
         "pred_alert", "pred_drowsy", "pred_yawning",
         "f1_alert", "f1_drowsy", "f1_yawning"],
    )
    write_csv(
        out / "state_summary.csv", state_rows_out,
        ["arm", "transform", "rule", "folds", "state_macro_f1_mean", "state_macro_f1_sd",
         "state_accuracy_mean", "state_accuracy_sd",
         "f1_alert_mean", "f1_drowsy_mean", "f1_yawning_mean",
         "pred_alert_mean", "pred_drowsy_mean", "pred_yawning_mean",
         "threshold_drowsy_mean", "threshold_drowsy_sd",
         "threshold_yawning_mean", "threshold_yawning_sd"],
    )

    arms_rows = []
    if not args.skip_arms:
        arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
        arms_rows = arm_comparison(arms)
        write_csv(
            out / "arms_ap.csv", arms_rows,
            ["arm", "folds", "fixed_0.5_f1_mean", "fixed_0.5_f1_sd",
             "fixed_0.5_predrate_mean", "ap_mean", "ap_sd", "official_tuned_f1_mean"],
        )

    v2_rows = [row for row in rules_summary if row["arm"] == "v2"]
    wfml_rows = [row for row in rules_summary if row["arm"] == "wfml"]
    baseline = next(
        (row for row in v2_rows if row["transform"] == "none" and row["rule"] == "official"), {})
    recommended = pick_best(v2_rows, "macro_f1", DEPLOYABLE_TRANSFORMS)
    recommended_wfml = pick_best(wfml_rows, "macro_f1", DEPLOYABLE_TRANSFORMS)
    upper_bound = pick_best(v2_rows, "macro_f1", ("z_session",))
    near_best = [
        row for row in v2_rows
        if row["transform"] in DEPLOYABLE_TRANSFORMS
        and row["rule"] != "official"
        and row["macro_f1_mean"] >= float(recommended.get("macro_f1_mean", 0.0)) - 0.005
    ]
    robust = min(near_best, key=lambda row: row["macro_f1_sd"]) if near_best else recommended
    best_state = pick_best(state_rows_out, "state_macro_f1", DEPLOYABLE_TRANSFORMS)
    best_state_upper = pick_best(state_rows_out, "state_macro_f1", ("z_session",))

    verdict = {
        "baseline_official": baseline,
        "recommended_distraction": recommended,
        "recommended_distraction_robust": robust,
        "recommended_whole_frame": recommended_wfml,
        "transductive_upper_bound": upper_bound,
        "best_state_rule": best_state,
        "best_state_upper_bound": best_state_upper,
        "delta_vs_official": (
            float(recommended.get("macro_f1_mean", 0.0))
            - float(baseline.get("macro_f1_mean", 0.0))
            if recommended and baseline else None
        ),
        "arms": arms_rows,
        "notes": [
            "z_session is transductive (uses the whole session) and is an upper bound only.",
            "z_causal_* use only past frames plus an inner-validation fallback.",
            "No model was retrained and no input artefact was modified.",
        ],
    }
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")

    after = snapshot(input_paths())
    if before != after:
        changed = sorted(set(before) ^ set(after)) + [
            key for key in before if key in after and before[key] != after[key]
        ]
        raise SystemExit(f"input artefacts changed during the run: {changed}")
    (out / "run_manifest.json").write_text(json.dumps({
        "config": config,
        "inputs_before": before,
        "inputs_after": after,
        "inputs_unchanged": True,
    }, indent=2), encoding="utf-8")

    print("\n=== Distraction rules (v2, mean over folds) ===")
    header = f"{'transform':<20} {'rule':<8} {'macroF1':>8} {'sd':>6} {'pred':>6} {'FPR':>6}"
    print(header)
    print("-" * len(header))
    for row in sorted(v2_rows, key=lambda r: -r["macro_f1_mean"]):
        print(f"{row['transform']:<20} {row['rule']:<8} "
              f"{row['macro_f1_mean']:>8.3f} {row['macro_f1_sd']:>6.3f} "
              f"{row['predicted_rate_mean']:>6.3f} {row['fpr_mean']:>6.3f}")

    print("\n=== Recommended ===")
    print(json.dumps({key: recommended.get(key) for key in
                      ("arm", "transform", "rule", "macro_f1_mean", "macro_f1_sd",
                       "predicted_rate_mean", "fpr_mean")}, indent=2))
    print("\n=== Robust alternative (lowest SD within 0.005 of the best) ===")
    print(json.dumps({key: robust.get(key) for key in
                      ("arm", "transform", "rule", "macro_f1_mean", "macro_f1_sd",
                       "predicted_rate_mean", "fpr_mean")}, indent=2))
    print("\n=== Whole-frame arm (best deployable) ===")
    print(json.dumps({key: recommended_wfml.get(key) for key in
                      ("arm", "transform", "rule", "macro_f1_mean", "macro_f1_sd",
                       "predicted_rate_mean")}, indent=2))

    print("\n=== State (v2) ===")
    header = f"{'transform':<20} {'rule':<10} {'stateF1':>8} {'sd':>6} {'predYawn':>8}"
    print(header)
    print("-" * len(header))
    for row in sorted([r for r in state_rows_out if r["arm"] == "v2"],
                      key=lambda r: -r["state_macro_f1_mean"]):
        print(f"{row['transform']:<20} {row['rule']:<10} "
              f"{row['state_macro_f1_mean']:>8.3f} {row['state_macro_f1_sd']:>6.3f} "
              f"{row['pred_yawning_mean']:>8.3f}")

    if arms_rows:
        print("\n=== Arm comparison (distraction) ===")
        header = f"{'arm':<12} {'fixedF1':>8} {'sd':>6} {'pred':>6} {'AP':>6} {'tunedF1':>8}"
        print(header)
        print("-" * len(header))
        for row in sorted(arms_rows, key=lambda r: -r["fixed_0.5_f1_mean"]):
            print(f"{row['arm']:<12} {row['fixed_0.5_f1_mean']:>8.3f} "
                  f"{row['fixed_0.5_f1_sd']:>6.3f} {row['fixed_0.5_predrate_mean']:>6.3f} "
                  f"{row['ap_mean']:>6.3f} {row['official_tuned_f1_mean']:>8.3f}")

    delta = verdict["delta_vs_official"]
    print(f"Delta vs official: {delta:.4f}" if delta is not None else "Delta vs official: n/a")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
