"""Inner-validation training, gate selection, ablations and freezing for RGH.

Only training-driver cross-fitted rows and inner-validation rows are read by
this script.  Outer-test rows are never loaded or inspected here.  For every
outer fold and binary head (drowsy, yawning, distracted) it fits:

* the L2 logistic rule expert on the training drivers (with nested driver
  cross-fitting for honest gate-training rule probabilities);
* Platt calibration of the rule expert and of the cross-fitted CNN scores;
* the logistic reliability gate on training drivers with inner-driver early
  stopping and L2 selection, then a final Platt calibration on inner drivers;
* the causal temporal decoder (trailing smoothing, hysteresis and minimum
  sustained run) on inner drivers under the pre-declared event objective.

The final arm, ``rgh_live``, uses the live rule system as its rule side: the
drowsy and yawning experts are the live ones (checked against
``rule_features/selected_config.json``) and the distraction expert also sees the
live head-pose cues.  Like the live distraction rule it uses head pose only: no
mouth, eye or gaze input.  All three heads are fused with the CNN.

It writes ``selection.md`` / ``selection.json`` and, only if the pre-declared
inner success criteria pass, the frozen RGH configuration
``experiments/hybrid/config.json``.  ``--accept-failed-checks "reason"`` freezes
it although a check failed; the failure and the reason are written to both files.

Run from the repository root with the rule-based environment::

    .\\venv\\Scripts\\python.exe src\\rgh_select.py
    .\\venv\\Scripts\\python.exe src\\rgh_select.py --apply
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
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

import rgh_common as common  # noqa: E402
from hybrid.alarm import selection_scoring  # noqa: E402
import rule_cv as rc  # noqa: E402
import rule_distraction_cv as rdc  # noqa: E402
from hybrid import (  # noqa: E402
    DISTRACTION_RULE_FEATURES,
    DROWSINESS_RULE_FEATURES,
    CnnFeatureTracker,
    DecoderParams,
    GateHistoryTracker,
    apply_decoder_offline,
    assemble_gate_features,
    gate_feature_group_map,
    gate_feature_names,
    load_config,
    rule_valid_from_features,
)
from hybrid.features import (  # noqa: E402
    CNN_BASE_FEATURES,
    DISTRACTION_DYNAMICS_FEATURES,
    DISTRACTION_EAR_FEATURES,
    DISTRACTION_ENRICHED_FEATURES,
    DISTRACTION_GAZE_FEATURES,
    DISTRACTION_GEOMETRY_FEATURES,
    DISTRACTION_LIVE_RULE_FEATURES,
    DISTRACTION_MAR_FEATURES,
    DISTRACTION_REL_THRESHOLD_FEATURES,
    DISTRACTION_RULE_FEATURES,
    DISTRACTION_V2_RULE_FEATURES,
    DISTRACTION_VALIDITY_FEATURES,
    DROWSINESS_BLINK_EDGE_FEATURES,
    DROWSINESS_ENRICHED_FEATURES,
    DROWSINESS_INDEPENDENT_FEATURES,
    DROWSINESS_RULE_FEATURES,
    DROWSINESS_TIME_PERCLOS_FEATURES,
    DROWSINESS_V2_RULE_FEATURES,
    is_multiscale_gate_feature,
    is_multiscale_rule_feature,
)
from hybrid.hybrid_live import live_distraction_params  # noqa: E402
from hybrid.rule_live import DROWSINESS_CONFIG as LIVE_STATE_CONFIG  # noqa: E402

FOLDS_PATH = common.FOLDS_PATH
FEATURES_DIR = common.FEATURES_DIR
RGH_DIR = common.RGH_DIR
CONFIG_PATH = common.CONFIG_PATH
SELECTION_MD = common.HYBRID_DIR / "selection.md"
SELECTION_JSON = common.HYBRID_DIR / "selection.json"

HEADS = ("drowsy", "yawning", "distracted")
PRIMARY_ARM = "rgh_logistic"
ABLATION_ARMS = {
    "rgh_no_history": "no_history_features",
    "rgh_no_agreement": "no_agreement_features",
    "rgh_no_validity": "no_rule_validity_mask",
    "rgh_no_multiscale": "no_multiscale_features",
}
# D1/D2 candidate rule-feature / weighting variants (inner-only evaluated;
# promoted only if they beat the frozen v2 baseline on inner criteria).
CANDIDATE_ARMS = {
    # Final model.  Same rule side as the live rule system; the geometry group
    # is left out because the live script has no source for it, and the mouth,
    # eye and gaze groups because the live distraction rule uses head pose only.
    "rgh_live": {
        "feature_set": "live",
        "weighting": "class_balanced",
        "drop_groups": ("drowsy_blink", "geometry", "not_head_pose"),
        "gate_l2_grid": (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0),
        # Distraction: one fixed CNN weight instead of a learned gate, and the
        # most events within a false-alarm limit (see cnn_false_alarm_limit).
        # Both are fitted on all non-test drivers; two inner drivers were too few.
        "distraction_fusion": "fixed_weight",
    },
    "rgh_enriched": {
        "feature_set": "enriched",
        "weighting": "class_balanced",
        "drop_groups": (),
    },
    "rgh_enriched_event_invsqrt": {
        "feature_set": "enriched",
        "weighting": "event_invsqrt",
        "drop_groups": (),
    },
    "rgh_enriched_no_geometry": {
        "feature_set": "enriched",
        "weighting": "class_balanced",
        "drop_groups": ("geometry",),
    },
    "rgh_enriched_no_ear_mar": {
        "feature_set": "enriched",
        "weighting": "class_balanced",
        "drop_groups": ("ear_mar",),
    },
    "rgh_enriched_no_dynamics": {
        "feature_set": "enriched",
        "weighting": "class_balanced",
        "drop_groups": ("dynamics", "relative_thresholds"),
    },
    "rgh_enriched_no_drowsy_fixes": {
        "feature_set": "enriched",
        "weighting": "class_balanced",
        "drop_groups": ("drowsy_fixes",),
    },
    "rgh_enriched_no_gaze": {
        "feature_set": "enriched",
        "weighting": "class_balanced",
        "drop_groups": ("gaze",),
    },
}
COMPARATOR_ARMS = ("cnn_matched", "rule_matched", "ungated_avg")
ALL_ARMS = (
    (PRIMARY_ARM,) + COMPARATOR_ARMS + tuple(ABLATION_ARMS)
    + tuple(CANDIDATE_ARMS)
)
ARM_LABELS = {
    "rgh_logistic": "Logistic RGH (v2-feature baseline)",
    "rgh_no_history": "RGH no history features",
    "rgh_no_agreement": "RGH no agreement features",
    "rgh_no_validity": "RGH no rule validity mask",
    "rgh_no_multiscale": "RGH no multiscale features",
    "rgh_live": "RGH on the live rule system (final)",
    "rgh_enriched": "Previous RGH (enriched features, CNN-only yawning)",
    "rgh_enriched_event_invsqrt": "RGH enriched + event-duration invsqrt weights",
    "rgh_enriched_no_geometry": "RGH enriched minus geometry group",
    "rgh_enriched_no_ear_mar": "RGH enriched minus EAR/MAR group",
    "rgh_enriched_no_dynamics": "RGH enriched minus dynamics/relative group",
    "rgh_enriched_no_drowsy_fixes": "RGH enriched minus drowsiness edge fixes",
    "rgh_enriched_no_gaze": "RGH enriched minus gaze group",
    "cnn_matched": "CNN only (matched decoder)",
    "rule_matched": "Rule expert only (matched decoder)",
    "ungated_avg": "Ungated probability average",
}

GATE_L2_GRID = (0.1, 1.0, 10.0)
RULE_L2 = 1.0
GATE_STEPS = 800
GATE_EVAL_EVERY = 25
GATE_LR = 0.01
DECODER_WINDOWS = (1, 2, 3)
DECODER_MIN_RUNS = (1, 2)
DECODER_TAU_ON = tuple(round(0.15 + 0.05 * i, 2) for i in range(15))
DECODER_DELTAS = (0.0, 0.05, 0.10)
FA_TOLERANCE = 0.01
YAWN_RECALL_TOLERANCE = 0.01
# Fixed model design (ablations are diagnostics, not selected on validation
# metrics).  Operating thresholds are tuned on inner event F1.
FINAL_ARM = "rgh_live"
PREVIOUS_ARM = "rgh_enriched"
# Arms whose yawning alarm comes from their own probability and decoder.  The
# earlier arms keep the CNN-only yawning alarm they were designed with.  The
# comparators use the final arm's experts and the same decoder tuning.
FUSED_YAWNING_ARMS = (FINAL_ARM,) + COMPARATOR_ARMS
# Arms whose distraction decoder has a false-alarm limit (cnn_false_alarm_limit).
CAPPED_DISTRACTION_ARMS = (FINAL_ARM,) + COMPARATOR_ARMS
# The final arm may lose at most this much frame macro-F1 to the previous one.
MACRO_F1_TOLERANCE = 0.01


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class HeadData:
    head: str
    fold: int
    row_ids: np.ndarray
    rows: list[dict]
    drivers: list[str]
    sessions: list[str]
    frame_indices: np.ndarray
    timestamps: np.ndarray
    split: np.ndarray  # 0 = cross-fitted train, 1 = inner validation
    rule_names: tuple[str, ...]
    rule_values: np.ndarray
    raw_prob: np.ndarray
    smooth_prob: np.ndarray
    score: np.ndarray
    threshold: np.ndarray
    has_eye: np.ndarray
    has_mouth: np.ndarray
    has_face: np.ndarray
    view_gates: np.ndarray | None
    labels: np.ndarray
    task_mask: np.ndarray
    rule_valid: np.ndarray
    rule_validity_feature: str
    nested_groups: list[list[str]]
    # Distraction only: output of the rule-based system as reported.
    reported_rule: np.ndarray | None = None


def _aligned_indices(source_ids: np.ndarray, target_ids: np.ndarray) -> np.ndarray:
    lookup = {int(row_id): pos for pos, row_id in enumerate(source_ids)}
    try:
        return np.asarray([lookup[int(row_id)] for row_id in target_ids], dtype=np.int64)
    except KeyError as error:
        raise SystemExit(f"row id {error} missing from source array") from error


def _load_rule_array(path: Path) -> dict:
    npz = np.load(path)
    return {
        "row_ids": np.asarray(npz["row_ids"], dtype=np.int64),
        "feature_names": tuple(str(name) for name in npz["feature_names"]),
        "values": np.asarray(npz["values"], dtype=np.float64),
    }


def load_live_rule_columns(
    fold: int, row_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Live rule cues and reported rule output for the given manifest rows."""
    path = FEATURES_DIR / f"distraction_live_rule_fold{fold}.npz"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run src/rgh_build_features.py")
    live = _load_rule_array(path)
    if live["feature_names"] != DISTRACTION_LIVE_RULE_FEATURES:
        raise SystemExit(f"{path.name}: unexpected live rule columns")
    order = _aligned_indices(live["row_ids"], row_ids)
    reported = np.asarray(np.load(path)["reported"], dtype=bool)
    return live["values"][order], reported[order]


def load_state_fold_heads(
    manifest_rows: list[dict], fold: int, folds: dict, config,
    *, keep_splits: Sequence[int] = (0, 1),
) -> dict[str, HeadData]:
    rule_all = _load_rule_array(FEATURES_DIR / f"drowsiness_rule_fold{fold}.npz")
    cf_all = np.load(FEATURES_DIR / f"drowsiness_crossfit_fold{fold}.npz")
    cf_ids = np.asarray(cf_all["row_ids"], dtype=np.int64)
    state_ids = np.asarray(rule_all["row_ids"], dtype=np.int64)
    # Align crossfit arrays to the rule feature row order.
    order_cf = _aligned_indices(state_ids, cf_ids)
    split = np.asarray(cf_all["split"], dtype=np.int64)[order_cf]
    keep = np.isin(split, list(keep_splits))
    if not keep.any():
        raise SystemExit(f"fold {fold}: no drowsiness rows for splits {keep_splits}")
    row_ids = state_ids[keep]
    rows = [manifest_rows[int(row_id)] for row_id in row_ids]
    cf_order = order_cf[keep]
    split = split[keep]
    rule_values = np.asarray(rule_all["values"], dtype=np.float64)[keep]
    rule_names = rule_all["feature_names"]
    if tuple(rule_names) != tuple(DROWSINESS_RULE_FEATURES):
        # Feature order must match the shared definition.
        lookup = {name: pos for pos, name in enumerate(rule_names)}
        rule_values = rule_values[:, [lookup[name] for name in DROWSINESS_RULE_FEATURES]]
        rule_names = tuple(DROWSINESS_RULE_FEATURES)
    drivers = [str(row["driver"]) for row in rows]
    sessions = [str(row["session"]) for row in rows]
    frame_indices = np.asarray([int(row["frame_index"]) for row in rows], dtype=np.int64)
    timestamps = np.asarray([float(row["timestamp"]) for row in rows], dtype=np.float64)
    has_eye = np.asarray(cf_all["has_eye"], dtype=bool)[cf_order]
    has_mouth = np.asarray(cf_all["has_mouth"], dtype=bool)[cf_order]
    has_face = np.asarray(cf_all["has_face"], dtype=bool)[cf_order]
    meta = json.loads(
        (FEATURES_DIR / "drowsiness_crossfit_meta.json").read_text(encoding="utf-8")
    )
    nested_groups = meta["folds"][str(fold)]["nested_groups"]
    validity_col = {name: index for index, name in enumerate(rule_names)}

    result: dict[str, HeadData] = {}
    for head, mask_key, label_key, validity_feature in (
        ("drowsy", "m_drowsy", "y_drowsy", "ear_valid"),
        ("yawning", "m_yawning", "y_yawning", "mar_valid"),
    ):
        target_mask = np.asarray([int(row[mask_key]) == 1 for row in rows], dtype=bool)
        labels = np.asarray([int(row[label_key]) for row in rows], dtype=np.float64)
        validity_col_idx = validity_col[validity_feature]
        valid_values = rule_values[:, validity_col_idx]
        rule_valid = np.isfinite(valid_values) & (valid_values >= 0.5)
        result[head] = HeadData(
            head=head,
            fold=fold,
            row_ids=row_ids,
            rows=rows,
            drivers=drivers,
            sessions=sessions,
            frame_indices=frame_indices,
            timestamps=timestamps,
            split=split,
            rule_names=tuple(rule_names),
            rule_values=rule_values,
            raw_prob=np.asarray(cf_all[f"{head}_raw_prob"], dtype=np.float64)[cf_order],
            smooth_prob=np.asarray(cf_all[f"{head}_smooth_prob"], dtype=np.float64)[cf_order],
            score=np.asarray(cf_all[f"{head}_score"], dtype=np.float64)[cf_order],
            threshold=np.asarray(cf_all[f"{head}_threshold"], dtype=np.float64)[cf_order],
            has_eye=has_eye,
            has_mouth=has_mouth,
            has_face=has_face,
            view_gates=None,
            labels=labels,
            task_mask=target_mask,
            rule_valid=rule_valid,
            rule_validity_feature=validity_feature,
            nested_groups=[list(group) for group in nested_groups],
        )
    return result


def load_distraction_fold_data(
    manifest_rows: list[dict], aux: dict, fold: int,
    *, keep_splits: Sequence[int] = (0, 1),
) -> HeadData:
    rule_all = _load_rule_array(FEATURES_DIR / "distraction_rule.npz")
    cf_all = np.load(FEATURES_DIR / f"distraction_crossfit_fold{fold}.npz")
    cf_ids = np.asarray(cf_all["row_ids"], dtype=np.int64)
    rule_ids = np.asarray(rule_all["row_ids"], dtype=np.int64)
    order_cf = _aligned_indices(rule_ids, cf_ids)
    split = np.asarray(cf_all["split"], dtype=np.int64)[order_cf]
    available = np.asarray(cf_all["available"], dtype=bool)[order_cf]
    keep = np.isin(split, list(keep_splits)) & available
    if not keep.any():
        raise SystemExit(f"fold {fold}: no distraction rows for splits {keep_splits}")
    row_ids = rule_ids[keep]
    rows = [manifest_rows[int(row_id)] for row_id in row_ids]
    cf_order = order_cf[keep]
    split = split[keep]
    rule_values = np.asarray(rule_all["values"], dtype=np.float64)[keep]
    rule_names = rule_all["feature_names"]
    if tuple(rule_names) != tuple(DISTRACTION_RULE_FEATURES):
        lookup = {name: pos for pos, name in enumerate(rule_names)}
        rule_values = rule_values[:, [lookup[name] for name in DISTRACTION_RULE_FEATURES]]
        rule_names = tuple(DISTRACTION_RULE_FEATURES)
    live_values, reported_rule = load_live_rule_columns(fold, row_ids)
    rule_values = np.column_stack([rule_values, live_values])
    rule_names = tuple(rule_names) + DISTRACTION_LIVE_RULE_FEATURES
    drivers = [str(row["driver"]) for row in rows]
    sessions = [str(row["session"]) for row in rows]
    frame_indices = np.asarray([int(row["frame_index"]) for row in rows], dtype=np.int64)
    timestamps = np.asarray([float(row["timestamp"]) for row in rows], dtype=np.float64)
    validity_col = {name: index for index, name in enumerate(rule_names)}
    valid_values = rule_values[:, validity_col["pose_valid"]]
    rule_valid = np.isfinite(valid_values) & (valid_values >= 0.5)
    labels = []
    task_mask = []
    for row in rows:
        aux_row = aux[(row["session"], int(row["frame_index"]))]
        labels.append(int(aux_row["y_observable"]))
        task_mask.append(int(aux_row["m_scorable"]) == 1)
    view_gates = np.column_stack([
        np.asarray(cf_all["gate_face"], dtype=np.float64)[cf_order],
        np.asarray(cf_all["gate_eye"], dtype=np.float64)[cf_order],
        np.asarray(cf_all["gate_mouth"], dtype=np.float64)[cf_order],
    ])
    meta = json.loads(
        (FEATURES_DIR / "distraction_crossfit_meta.json").read_text(encoding="utf-8")
    )
    nested_groups = meta["folds"][str(fold)]["nested_groups"]
    return HeadData(
        head="distracted",
        fold=fold,
        row_ids=row_ids,
        rows=rows,
        drivers=drivers,
        sessions=sessions,
        frame_indices=frame_indices,
        timestamps=timestamps,
        split=split,
        rule_names=tuple(rule_names),
        rule_values=rule_values,
        raw_prob=np.asarray(cf_all["raw_prob"], dtype=np.float64)[cf_order],
        smooth_prob=np.asarray(cf_all["smooth_prob"], dtype=np.float64)[cf_order],
        score=np.asarray(cf_all["smooth_prob"], dtype=np.float64)[cf_order],
        threshold=np.asarray(cf_all["threshold"], dtype=np.float64)[cf_order],
        has_eye=np.asarray([
            int(row["v2_valid"]) == 1 for row in rows
        ], dtype=bool),
        has_mouth=np.asarray([
            int(row["mar_available"]) == 1 for row in rows
        ], dtype=bool),
        has_face=np.asarray([
            int(row["face_found"]) == 1 for row in rows
        ], dtype=bool),
        view_gates=view_gates,
        labels=np.asarray(labels, dtype=np.float64),
        task_mask=np.asarray(task_mask, dtype=bool),
        rule_valid=rule_valid,
        rule_validity_feature="pose_valid",
        nested_groups=[list(group) for group in nested_groups],
        reported_rule=reported_rule,
    )


# ---------------------------------------------------------------------------
# Fitting helpers
# ---------------------------------------------------------------------------


def fit_logistic_l2(
    X: np.ndarray,
    y: np.ndarray,
    sample_weights: np.ndarray | None = None,
    l2: float = 1.0,
) -> dict:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mean, scale = common.fit_standardizer(X)
    Z = common.standardize_matrix(X, mean, scale)
    if sample_weights is None:
        weights = np.ones(len(y), dtype=np.float64)
    else:
        weights = np.asarray(sample_weights, dtype=np.float64)
    weights = weights / max(weights.mean(), 1e-12)
    design = np.column_stack([Z, np.ones(len(Z), dtype=np.float64)])
    beta = np.zeros(design.shape[1], dtype=np.float64)
    reg = np.full(design.shape[1], float(l2), dtype=np.float64)
    reg[-1] = 1e-6
    for _ in range(30):
        eta = design @ beta
        p = common.sigmoid_np(eta)
        grad = design.T @ (weights * (p - y)) + reg * beta
        curvature = weights * p * (1.0 - p)
        hessian = design.T @ (design * curvature[:, None]) + np.diag(reg)
        try:
            step = np.linalg.solve(hessian, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, grad, rcond=None)[0]
        beta_new = beta - step
        if np.max(np.abs(beta_new - beta)) < 1e-8:
            beta = beta_new
            break
        beta = beta_new
    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": beta[:-1].tolist(),
        "bias": float(beta[-1]),
        "l2": float(l2),
    }


def fit_platt_1d(
    x: np.ndarray, y: np.ndarray, l2: float = 1e-3
) -> tuple[float, float]:
    """Damped Newton 1-D logistic calibration with line search/regularisation."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) == 0 or y.min() == y.max():
        return 1.0, 0.0
    design = np.column_stack([x, np.ones(len(x), dtype=np.float64)])
    beta = np.asarray([1.0, 0.0], dtype=np.float64)
    reg = np.asarray([float(l2), 1e-6], dtype=np.float64)

    def objective(values: np.ndarray) -> float:
        eta = design @ values
        return float(
            np.mean(np.logaddexp(0.0, eta) - y * eta)
            + 0.5 * np.sum(reg * values * values)
        )

    for _ in range(60):
        eta = design @ beta
        p = common.sigmoid_np(eta)
        grad = design.T @ (p - y) / max(len(y), 1) + reg * beta
        curvature = p * (1.0 - p)
        hessian = (
            design.T @ (design * curvature[:, None]) / max(len(y), 1)
            + np.diag(reg)
        )
        try:
            step = np.linalg.solve(hessian, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, grad, rcond=None)[0]
        if not np.all(np.isfinite(step)):
            break
        old = objective(beta)
        scale = 1.0
        moved = False
        for _ in range(30):
            candidate = beta - scale * step
            if objective(candidate) <= old + 1e-12:
                beta = candidate
                moved = True
                break
            scale *= 0.5
        if not moved or np.max(np.abs(scale * step)) < 1e-9:
            break
    return float(beta[0]), float(beta[1])


def class_balanced_weights(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    n_pos = int(np.sum(y == 1))
    n_neg = n - n_pos
    weights = np.ones(n, dtype=np.float64)
    if n_pos:
        weights[y == 1] = n / (2.0 * n_pos)
    if n_neg:
        weights[y == 0] = n / (2.0 * n_neg)
    return weights / max(weights.mean(), 1e-12)


def _feature_group_sets(head: str) -> dict[str, set[str]]:
    if head in ("drowsy", "yawning"):
        return {
            "ear_mar": set(DROWSINESS_ENRICHED_FEATURES),
            "drowsy_fixes": set(DROWSINESS_ENRICHED_FEATURES),
            "drowsy_time_perclos": set(DROWSINESS_TIME_PERCLOS_FEATURES),
            "drowsy_independent": set(DROWSINESS_INDEPENDENT_FEATURES),
            "drowsy_blink": set(DROWSINESS_BLINK_EDGE_FEATURES),
            "not_head_pose": set(),  # these heads need the eyes and the mouth
            "geometry": set(),
            "gaze": set(),
            "dynamics": set(),
            "relative_thresholds": set(),
            "validity": set(),
        }
    return {
        "ear_mar": set(DISTRACTION_EAR_FEATURES) | set(DISTRACTION_MAR_FEATURES),
        "drowsy_fixes": set(),
        "drowsy_blink": set(),
        "not_head_pose": (
            set(DISTRACTION_EAR_FEATURES) | set(DISTRACTION_MAR_FEATURES)
            | set(DISTRACTION_GAZE_FEATURES) | {"ear_valid", "mar_valid"}),
        "geometry": set(DISTRACTION_GEOMETRY_FEATURES),
        "gaze": set(DISTRACTION_GAZE_FEATURES),
        "dynamics": set(DISTRACTION_DYNAMICS_FEATURES),
        "relative_thresholds": set(DISTRACTION_REL_THRESHOLD_FEATURES),
        "validity": set(DISTRACTION_VALIDITY_FEATURES),
    }


def _enriched_feature_names(head: str) -> set[str]:
    if head in ("drowsy", "yawning"):
        return set(DROWSINESS_RULE_FEATURES) - set(DROWSINESS_V2_RULE_FEATURES)
    return set(DISTRACTION_RULE_FEATURES) - set(DISTRACTION_V2_RULE_FEATURES)


def rule_feature_keep_indices(
    feature_names: Sequence[str],
    *,
    drop_multiscale: bool,
    head: str = "distracted",
    feature_set: str = "v2",
    drop_groups: Sequence[str] = (),
) -> list[int]:
    if feature_set not in ("v2", "enriched", "live"):
        raise ValueError(f"unknown feature set: {feature_set!r}")
    excluded: set[str] = set()
    if feature_set != "live":
        excluded |= set(DISTRACTION_LIVE_RULE_FEATURES)
    if feature_set == "v2":
        excluded |= _enriched_feature_names(head)
    group_sets = _feature_group_sets(head)
    for group in drop_groups:
        if group not in group_sets:
            raise ValueError(f"unknown feature group: {group!r}")
        excluded |= group_sets[group]
    keep = []
    for index, name in enumerate(feature_names):
        if name in excluded:
            continue
        if drop_multiscale and is_multiscale_rule_feature(name):
            continue
        keep.append(index)
    return keep


def event_duration_balanced_weights(
    data: HeadData,
    train_idx: np.ndarray,
    y_train: np.ndarray,
    weighting: str,
) -> np.ndarray:
    """Class-balanced weights with optional event-duration ``inv_sqrt`` positives."""
    base = class_balanced_weights(y_train)
    if weighting == "class_balanced":
        return base
    if weighting != "event_invsqrt":
        raise ValueError(f"unknown weighting: {weighting!r}")
    y = np.asarray(y_train, dtype=np.float64)
    if not np.any(y == 1.0):
        return base
    weights = base.copy()
    sessions = np.asarray(data.sessions, dtype=object)[train_idx]
    frames = np.asarray(data.frame_indices, dtype=np.int64)[train_idx]
    by_session: dict[str, list[int]] = defaultdict(list)
    for pos, session in enumerate(sessions):
        by_session[str(session)].append(pos)
    factors = np.ones(len(y), dtype=np.float64)
    for positions in by_session.values():
        positions = sorted(positions, key=lambda p: int(frames[p]))
        flags = [y[p] == 1.0 for p in positions]
        start = None
        for offset, flag in enumerate(flags + [False]):
            if flag and start is None:
                start = offset
            elif not flag and start is not None:
                end = offset - 1
                duration = max(end - start + 1.0, 1.0) / 3.0
                factor = 1.0 / math.sqrt(max(duration, 0.2))
                for local in range(start, offset):
                    factors[positions[local]] = factor
                start = None
    positive = y == 1.0
    if positive.any() and factors[positive].mean() > 1e-12:
        factors[positive] /= factors[positive].mean()
        weights[positive] *= factors[positive]
    weights = weights / max(weights.mean(), 1e-12)
    return weights


def build_rule_artifacts(
    data: HeadData,
    *,
    drop_multiscale: bool = False,
    feature_set: str = "v2",
    drop_groups: Sequence[str] = (),
    weighting: str = "class_balanced",
) -> dict:
    cols = rule_feature_keep_indices(
        data.rule_names,
        drop_multiscale=drop_multiscale,
        head=data.head,
        feature_set=feature_set,
        drop_groups=drop_groups,
    )
    feature_names = [data.rule_names[i] for i in cols]
    X = data.rule_values[:, cols]
    train_idx = np.where((data.split == 0) & data.task_mask)[0]
    inner_idx = np.where((data.split == 1) & data.task_mask)[0]
    if len(train_idx) == 0 or len(inner_idx) == 0:
        raise SystemExit(f"{data.head} fold {data.fold}: empty rule train/inner rows")
    rule_l2 = float(RULE_L2)
    y_train = data.labels[train_idx]
    weights = event_duration_balanced_weights(data, train_idx, y_train, weighting)
    model_core = fit_logistic_l2(X[train_idx], y_train, weights, l2=rule_l2)

    def raw_logits(X_sub: np.ndarray) -> np.ndarray:
        Z = common.standardize_matrix(
            X_sub, model_core["mean"], model_core["scale"]
        )
        return Z @ np.asarray(model_core["weights"]) + float(model_core["bias"])

    raw_final = raw_logits(X)
    platt_a, platt_b = fit_platt_1d(raw_final[inner_idx], data.labels[inner_idx])
    model = {
        "features": feature_names,
        "mean": model_core["mean"],
        "scale": model_core["scale"],
        "weights": model_core["weights"],
        "bias": model_core["bias"],
        "platt_a": platt_a,
        "platt_b": platt_b,
        "l2": rule_l2,
        "feature_set": feature_set,
        "drop_groups": list(drop_groups),
        "weighting": weighting,
    }
    p_rule = common.sigmoid_np(platt_a * raw_final + platt_b)

    # Honest cross-fitted rule-expert logits on the training drivers.
    raw_cf = np.full(len(data.rows), np.nan, dtype=np.float64)
    driver_arr = np.asarray(data.drivers, dtype=object)
    for group in data.nested_groups:
        heldout_set = set(group)
        heldout_mask = (data.split == 0) & np.isin(driver_arr, list(heldout_set))
        nested_train_mask = (
            (data.split == 0) & data.task_mask
            & ~np.isin(driver_arr, list(heldout_set))
        )
        if not nested_train_mask.any() or not heldout_mask.any():
            continue
        nested_train_indices = np.where(nested_train_mask)[0]
        nested_core = fit_logistic_l2(
            X[nested_train_mask],
            data.labels[nested_train_mask],
            event_duration_balanced_weights(
                data, nested_train_indices, data.labels[nested_train_mask],
                weighting,
            ),
            l2=rule_l2,
        )
        Z = common.standardize_matrix(
            X[heldout_mask], nested_core["mean"], nested_core["scale"]
        )
        raw_cf[heldout_mask] = (
            Z @ np.asarray(nested_core["weights"]) + float(nested_core["bias"])
        )
    train_rows = data.split == 0
    if np.isnan(raw_cf[train_rows]).any():
        missing = int(np.isnan(raw_cf[train_rows]).sum())
        raise SystemExit(
            f"{data.head} fold {data.fold}: {missing} train rows missing rule cross-fit"
        )
    p_rule_cf = common.sigmoid_np(platt_a * raw_cf[train_rows] + platt_b)
    p_rule = p_rule.copy()
    p_rule[train_rows] = p_rule_cf
    return {
        "model": model,
        "feature_indices": cols,
        "p_rule": p_rule,
        "raw_final": raw_final,
    }


def check_live_expert(model: Mapping[str, object], head: str, fold: int) -> None:
    """Stop unless a drowsy/yawning expert is the one the live rules use."""
    document = json.loads(LIVE_STATE_CONFIG.read_text(encoding="utf-8"))
    live = document["drowsiness"]["folds"][str(fold)][head]["rule_expert"]
    same = list(model["features"]) == list(live["features"]) and all(
        np.allclose(model[key], live[key], rtol=1e-6, atol=1e-8)
        for key in ("mean", "scale", "weights", "bias", "platt_a", "platt_b")
    )
    if not same:
        raise SystemExit(
            f"fold {fold} {head}: the rule expert differs from the live rule "
            f"system ({LIVE_STATE_CONFIG})"
        )


def build_cnn_base_features(data: HeadData) -> dict[str, np.ndarray]:
    names = list(CNN_BASE_FEATURES)
    if data.head == "distracted":
        names += ["view_gate_face", "view_gate_eye", "view_gate_mouth"]
    arrays = {name: np.full(len(data.rows), np.nan, dtype=np.float64) for name in names}
    groups: dict[str, list[int]] = defaultdict(list)
    for index, session in enumerate(data.sessions):
        groups[session].append(index)
    for session, indices in groups.items():
        indices.sort(key=lambda i: int(data.frame_indices[i]))
        tracker = CnnFeatureTracker(data.head)
        for index in indices:
            view_gates = (
                data.view_gates[index].tolist()
                if data.view_gates is not None else None
            )
            feats = tracker.update(
                float(data.timestamps[index]),
                raw_prob=float(data.raw_prob[index]),
                smooth_prob=float(data.smooth_prob[index]),
                score=float(data.score[index]),
                threshold=float(data.threshold[index]),
                has_eye=bool(data.has_eye[index]),
                has_mouth=bool(data.has_mouth[index]),
                has_face=bool(data.has_face[index]),
                view_gates=view_gates,
            )
            for name in names:
                arrays[name][index] = feats.get(name, np.nan)
    return arrays


def fit_cnn_calibration(data: HeadData) -> dict:
    train_idx = np.where((data.split == 0) & data.task_mask)[0]
    transform = "logit" if data.head == "distracted" else "z"
    score = data.score[train_idx]
    finite = np.isfinite(score)
    x = np.zeros(len(train_idx), dtype=np.float64)
    if transform == "logit":
        x[finite] = common.logit_np(score[finite])
    else:
        x[finite] = score[finite]
    a, b = fit_platt_1d(x[finite], data.labels[train_idx][finite])
    return {"transform": transform, "a": a, "b": b}


def build_gate_features(
    data: HeadData,
    cnn_base: Mapping[str, np.ndarray],
    *,
    p_cnn: np.ndarray,
    p_rule: np.ndarray,
    rule_valid: np.ndarray,
) -> dict[str, np.ndarray]:
    names = gate_feature_names(data.head)
    arrays = {name: np.full(len(data.rows), np.nan, dtype=np.float64) for name in names}
    groups: dict[str, list[int]] = defaultdict(list)
    for index, session in enumerate(data.sessions):
        groups[session].append(index)
    for session, indices in groups.items():
        indices.sort(key=lambda i: int(data.frame_indices[i]))
        tracker = GateHistoryTracker()
        for index in indices:
            history = tracker.update(
                float(data.timestamps[index]),
                p_cnn=float(p_cnn[index]),
                p_rule=float(p_rule[index]),
                rule_valid=bool(rule_valid[index]),
            )
            cnn_feats = {
                "raw_prob": float(cnn_base["raw_prob"][index]),
                "smooth_prob": float(cnn_base["smooth_prob"][index]),
                "score": float(cnn_base["score"][index]),
                "raw_logit": float(cnn_base["raw_logit"][index]),
                "raw_entropy": float(cnn_base["raw_entropy"][index]),
                "score_margin": float(cnn_base["score_margin"][index]),
                "has_eye": float(cnn_base["has_eye"][index]),
                "has_mouth": float(cnn_base["has_mouth"][index]),
                "has_face": float(cnn_base["has_face"][index]),
            }
            if data.head == "distracted":
                cnn_feats.update({
                    "view_gate_face": float(cnn_base["view_gate_face"][index]),
                    "view_gate_eye": float(cnn_base["view_gate_eye"][index]),
                    "view_gate_mouth": float(cnn_base["view_gate_mouth"][index]),
                })
            assembled = assemble_gate_features(
                data.head,
                cnn_feats,
                history,
                p_cnn=float(p_cnn[index]),
                p_rule=float(p_rule[index]),
                rule_valid=bool(rule_valid[index]),
                score_threshold_margin=float(cnn_base["score_margin"][index]),
            )
            for name in names:
                arrays[name][index] = assembled.get(name, np.nan)
    return arrays


def _gate_inner_logloss(
    X_inner: np.ndarray,
    y_inner: np.ndarray,
    logit_cnn_inner: np.ndarray,
    logit_rule_inner: np.ndarray,
    valid_inner: np.ndarray,
    force: bool,
    w: np.ndarray,
    b: float,
    b_final: float,
) -> float:
    """Inner log-loss after the final 1-D Platt calibration on inner rows."""
    if len(y_inner) == 0:
        return float("inf")
    eta = X_inner @ w + b
    g = common.sigmoid_np(eta)
    g_eff = np.where(valid_inner, g, 1.0) if force else g
    z = g_eff * logit_cnn_inner + (1.0 - g_eff) * logit_rule_inner + b_final
    a, c = fit_platt_1d(z, y_inner)
    p = np.clip(common.sigmoid_np(a * z + c), 1e-7, 1.0 - 1e-7)
    return float(-np.mean(
        y_inner * np.log(p) + (1.0 - y_inner) * np.log(1.0 - p)
    ))


def train_gate_model(
    data: HeadData,
    gate_features: Mapping[str, np.ndarray],
    feature_names: Sequence[str],
    *,
    p_cnn: np.ndarray,
    p_rule: np.ndarray,
    rule_valid: np.ndarray,
    l2_grid: Sequence[float],
    force_cnn_on_invalid: bool = True,
    fixed_l2: float | None = None,
) -> dict:
    names = [str(name) for name in feature_names]
    X = np.column_stack([
        np.asarray(gate_features[name], dtype=np.float64) for name in names
    ])
    train_idx = np.where((data.split == 0) & data.task_mask)[0]
    inner_idx = np.where((data.split == 1) & data.task_mask)[0]
    mean, scale = common.fit_standardizer(X[train_idx])
    Z = common.standardize_matrix(X, mean, scale)
    Z_train = Z[train_idx]
    Z_inner = Z[inner_idx]
    y_train = data.labels[train_idx]
    y_inner = data.labels[inner_idx]
    w_sample = class_balanced_weights(y_train)
    w_sum = max(float(w_sample.sum()), 1e-12)
    lc_train = common.logit_np(p_cnn[train_idx])
    lr_train = common.logit_np(p_rule[train_idx])
    lc_inner = common.logit_np(p_cnn[inner_idx])
    lr_inner = common.logit_np(p_rule[inner_idx])
    valid_train = np.asarray(rule_valid, dtype=bool)[train_idx]
    valid_inner = np.asarray(rule_valid, dtype=bool)[inner_idx]
    force = bool(force_cnn_on_invalid)
    d = len(names)
    candidates = [float(fixed_l2)] if fixed_l2 is not None else [float(v) for v in l2_grid]
    best = None
    for l2 in candidates:
        w = np.zeros(d, dtype=np.float64)
        b = 0.0
        b_final = 0.0
        m = np.zeros(d + 2, dtype=np.float64)
        v = np.zeros(d + 2, dtype=np.float64)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        best_local = None
        for step in range(0, GATE_STEPS + 1):
            if step % GATE_EVAL_EVERY == 0:
                ll = _gate_inner_logloss(
                    Z_inner, y_inner, lc_inner, lr_inner, valid_inner, force,
                    w, b, b_final,
                )
                if best_local is None or ll < best_local[0]:
                    best_local = (ll, w.copy(), float(b), float(b_final), step)
            if step == GATE_STEPS:
                break
            eta = Z_train @ w + b
            g = common.sigmoid_np(eta)
            if force:
                g_eff = np.where(valid_train, g, 1.0)
                dg_deta = np.where(valid_train, g * (1.0 - g), 0.0)
            else:
                g_eff = g
                dg_deta = g * (1.0 - g)
            z = g_eff * lc_train + (1.0 - g_eff) * lr_train + b_final
            p = common.sigmoid_np(z)
            dL_dz = w_sample * (p - y_train) / w_sum
            grad_b_final = float(np.sum(dL_dz))
            grad_geff = dL_dz * (lc_train - lr_train)
            grad_eta = grad_geff * dg_deta
            grad_w = Z_train.T @ grad_eta + l2 * w
            grad_b = float(np.sum(grad_eta))
            grad = np.concatenate([grad_w, [grad_b, grad_b_final]])
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * (grad * grad)
            m_hat = m / (1.0 - beta1 ** (step + 1))
            v_hat = v / (1.0 - beta2 ** (step + 1))
            update = GATE_LR * m_hat / (np.sqrt(v_hat) + eps)
            w = w - update[:d]
            b = b - float(update[d])
            b_final = b_final - float(update[d + 1])
            if not np.all(np.isfinite(w)):
                break
        if best_local is not None and (best is None or best_local[0] < best[0]):
            best = (best_local[0], best_local[1], best_local[2], best_local[3],
                    best_local[4], l2)
    assert best is not None
    inner_ll, w, b, b_final, best_step, best_l2 = best
    # Final Platt calibration on inner drivers.
    eta_inner = Z_inner @ w + b
    g_inner = common.sigmoid_np(eta_inner)
    g_eff_inner = np.where(valid_inner, g_inner, 1.0) if force else g_inner
    z_inner = g_eff_inner * lc_inner + (1.0 - g_eff_inner) * lr_inner + b_final
    final_a, final_b = fit_platt_1d(z_inner, y_inner)
    model = {
        "features": names,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": w.tolist(),
        "bias": float(b),
        "b_final": float(b_final),
        "force_cnn_on_invalid": bool(force),
        "final_a": float(final_a),
        "final_b": float(final_b),
        "l2": float(best_l2),
        "best_step": int(best_step),
        "inner_logloss": float(inner_ll),
    }
    return model


def fit_fixed_weight_gate(
    data: HeadData, *, p_cnn: np.ndarray, p_rule: np.ndarray
) -> dict:
    """One CNN weight for all samples, stored as a gate without inputs.

    Fitted by log-loss on every row of ``data`` with a visible cue and a valid
    head pose.  Without a valid head pose the CNN decides alone, as in the gate.
    """
    keep = data.task_mask & data.rule_valid
    y = data.labels[keep]
    logit_cnn = common.logit_np(p_cnn[keep])
    logit_rule = common.logit_np(p_rule[keep])
    best = None
    for step in range(21):
        weight = round(0.05 * step, 2)
        z = weight * logit_cnn + (1.0 - weight) * logit_rule
        a, b = fit_platt_1d(z, y)
        eta = a * z + b
        loss = float(np.mean(np.logaddexp(0.0, eta) - y * eta))
        if best is None or loss < best[0]:
            best = (loss, weight, a, b)
    loss, weight, a, b = best
    clipped = min(max(weight, 1e-6), 1.0 - 1e-6)
    return {
        "features": [], "mean": [], "scale": [], "weights": [],
        "bias": math.log(clipped / (1.0 - clipped)),
        "b_final": 0.0,
        "force_cnn_on_invalid": True,
        "final_a": float(a),
        "final_b": float(b),
        "l2": 0.0,
        "best_step": 0,
        "inner_logloss": loss,
        "cnn_weight": weight,
    }


# ---------------------------------------------------------------------------
# Decoder tuning
# ---------------------------------------------------------------------------


def decoder_candidates() -> list[DecoderParams]:
    seen = set()
    output = []
    for window in DECODER_WINDOWS:
        for min_run in DECODER_MIN_RUNS:
            for tau_on in DECODER_TAU_ON:
                for delta in DECODER_DELTAS:
                    tau_off = round(max(0.0, tau_on - delta), 2)
                    key = (window, min_run, round(tau_on, 2), tau_off)
                    if key in seen:
                        continue
                    seen.add(key)
                    output.append(DecoderParams(
                        window=window, min_run=min_run,
                        tau_on=round(tau_on, 2), tau_off=tau_off,
                    ))
    return output


DECODER_GRID = decoder_candidates()


def _session_index_groups(sessions: Sequence[str], frames: Sequence[int]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, session in enumerate(sessions):
        groups[str(session)].append(index)
    for session in groups:
        groups[session].sort(key=lambda i: int(frames[i]))
    return groups


def _decode_grid(
    p_values: np.ndarray,
    sessions: Sequence[str],
    frames: Sequence[int],
    grid: Sequence[DecoderParams],
) -> np.ndarray:
    return np.asarray([
        apply_decoder_offline(p_values, sessions, frames, params)
        for params in grid
    ], dtype=np.int8)


def _drowsy_event_rates(rows: Sequence[dict], states: Sequence[str]) -> dict:
    events = rc.empty_events()
    by_session: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_session[(row["driver"], row["session"])].append(index)
    for indices in by_session.values():
        indices.sort(key=lambda i: int(rows[i]["frame_index"]))
        session_rows = [rows[i] for i in indices]
        session_states = [states[i] for i in indices]
        rc.merge_events(events, rc.session_events(session_rows, session_states))
    return rc.event_rates(events)


def refine_decoder_candidates(best: DecoderParams) -> list[DecoderParams]:
    """Local threshold refinement around a coarse decoder selection."""
    output: list[DecoderParams] = []
    seen = {(best.window, best.min_run, round(best.tau_on, 2), round(best.tau_off, 2))}
    for delta in (0.0, 0.05, 0.10):
        for step in range(-4, 5):
            if step == 0:
                continue
            tau_on = round(best.tau_on + 0.01 * step, 2)
            if tau_on < 0.05 or tau_on > 0.95:
                continue
            tau_off = round(max(0.0, tau_on - delta), 2)
            key = (best.window, best.min_run, tau_on, tau_off)
            if key in seen:
                continue
            seen.add(key)
            output.append(DecoderParams(
                window=best.window, min_run=best.min_run,
                tau_on=tau_on, tau_off=tau_off,
            ))
    return output


def _event_f1(tp: object, total_pos: object, fp: object) -> float:
    """Event-level F1 from detected events, true events and false alarms."""
    try:
        true_positive = float(tp)
        positives = float(total_pos)
        false_positive = float(fp)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(true_positive) or not math.isfinite(positives):
        return 0.0
    false_negative = max(0.0, positives - true_positive)
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0 else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0 else 0.0
    )
    return (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )


def drowsy_event_f1(metrics: Mapping[str, object]) -> float:
    return _event_f1(
        metrics.get("event_drowsy_detected", 0.0),
        metrics.get("event_drowsy_events", 0.0),
        metrics.get("event_false_alarms_drowsy", 0.0),
    )


def yawn_event_f1(metrics: Mapping[str, object]) -> float:
    return _event_f1(
        metrics.get("event_yawning_detected", 0.0),
        metrics.get("event_yawning_events", 0.0),
        metrics.get("event_false_alarms_yawning", 0.0),
    )


def distraction_event_f1(metrics: Mapping[str, object]) -> float:
    return _event_f1(
        metrics.get("detected", 0.0),
        metrics.get("scoped_events", 0.0),
        metrics.get("false_alarms", 0.0),
    )


@selection_scoring(mixed=True)
def tune_state_decoders(
    rows: Sequence[dict],
    sessions: Sequence[str],
    frames: Sequence[int],
    p_drowsy: np.ndarray,
    yawn_alarms: np.ndarray,
) -> dict:
    """Tune the drowsy decoder on inner rows by event-level F1.

    The yawning branch is a single-expert CNN branch, so its alarms are fixed
    externally and only the drowsy decoder is selected here.
    """
    yawn_arr = np.asarray(yawn_alarms, dtype=bool)
    best = None
    seen: set[bytes] = set()
    for params in DECODER_GRID:
        drowsy_alarms = np.asarray(apply_decoder_offline(
            p_drowsy, sessions, frames, params
        ), dtype=np.int8)
        # Same alarms give the same score, which never replaces an earlier one.
        if drowsy_alarms.tobytes() in seen:
            continue
        seen.add(drowsy_alarms.tobytes())
        states = [
            "yawning" if yawn_arr[i] else (
                "drowsy" if drowsy_alarms[i] else "alert"
            )
            for i in range(len(rows))
        ]
        metrics = common.drowsiness_frame_event_metrics(rows, states)
        key = (
            drowsy_event_f1(metrics),
            metrics["macro_f1"],
            metrics["event_drowsy_recall"],
            -metrics["event_false_alarm_rate"],
        )
        if best is None or key > best[0]:
            best = (key, params, metrics, states)
    return {
        "drowsy": best[1],
        "yawning": DecoderParams(window=1, min_run=1, tau_on=0.5, tau_off=0.5),
        "inner_metrics": best[2],
        "inner_states": best[3],
    }


@selection_scoring(mixed=True)
def tune_fused_state_decoders(
    rows: Sequence[dict],
    sessions: Sequence[str],
    frames: Sequence[int],
    p_drowsy: np.ndarray,
    p_yawning: np.ndarray,
) -> dict:
    """Tune both state decoders the way the live rule system was tuned.

    Yawning first, then drowsy given the yawning alarms.  The decoders step on
    every row; only labelled rows are scored.
    """
    from rule_feature_eval import tune_drowsy_decoder, tune_yawning_decoder

    rows, sessions = list(rows), list(sessions)
    frames = [int(frame) for frame in frames]
    scored = np.asarray(
        [i for i, row in enumerate(rows) if common.true_state(row)], dtype=np.int64
    )
    yawning = tune_yawning_decoder(rows, sessions, frames, p_yawning, scored)
    yawn_alarms = np.asarray(
        apply_decoder_offline(p_yawning, sessions, frames, yawning), dtype=bool
    )
    drowsy = tune_drowsy_decoder(rows, sessions, frames, p_drowsy, yawn_alarms, scored)
    drowsy_alarms = np.asarray(
        apply_decoder_offline(p_drowsy, sessions, frames, drowsy), dtype=bool
    )
    states = [
        "yawning" if yawn_alarms[i] else ("drowsy" if drowsy_alarms[i] else "alert")
        for i in scored
    ]
    return {
        "drowsy": drowsy,
        "yawning": yawning,
        "inner_metrics": common.drowsiness_frame_event_metrics(
            [rows[int(i)] for i in scored], states
        ),
        "inner_states": states,
        "yawn_alarms": yawn_alarms[scored],
    }


@selection_scoring(mixed=True)
def tune_distraction_decoder(
    rows: Sequence[dict],
    sessions: Sequence[str],
    frames: Sequence[int],
    p_values: np.ndarray,
    *,
    aux: dict,
) -> dict:
    """Tune the distraction decoder on inner rows by event-level F1."""
    best = None
    seen: set[bytes] = set()
    for params in DECODER_GRID:
        alarms = np.asarray(apply_decoder_offline(
            p_values, sessions, frames, params
        ), dtype=np.int8)
        # Same alarms give the same score, which never replaces an earlier one.
        if alarms.tobytes() in seen:
            continue
        seen.add(alarms.tobytes())
        metrics = common.distraction_metrics_from_arrays(rows, alarms, aux)
        key = (
            distraction_event_f1(metrics),
            metrics["macro_f1"],
            metrics["event_recall"],
            -metrics["event_false_alarm_rate"],
        )
        if best is None or key > best[0]:
            best = (key, params, metrics, alarms)
    return {
        "params": best[1],
        "inner_metrics": best[2],
        "inner_alarms": best[3],
    }


@selection_scoring(mixed=True)
def cnn_false_alarm_limit(data: HeadData, aux: dict) -> float:
    """Distraction event false-alarm rate of the CNN at threshold 0.59.

    The cross-fit files hold this fixed threshold for every fold.  The reported
    CNN uses its own threshold per fold (0.59 to 0.63) and raises fewer false
    alarms, so this limit is looser than the reported CNN's rate.
    """
    return float(common.distraction_metrics_from_arrays(
        data.rows, data.smooth_prob >= data.threshold, aux
    )["event_false_alarm_rate"])


@selection_scoring(mixed=True)
def tune_capped_distraction_decoder(
    data: HeadData, p_values: np.ndarray, *, aux: dict, max_false_alarm_rate: float
) -> DecoderParams:
    """Most events found with a false-alarm rate up to the limit.

    Uses every row of ``data``.  Frame macro-F1 breaks ties.  If no setting is
    within the limit, the one with the fewest false alarms is taken.
    """
    best = None
    scores: dict[bytes, tuple] = {}
    for params in DECODER_GRID:
        alarms = np.asarray(apply_decoder_offline(
            p_values, data.sessions, data.frame_indices, params
        ), dtype=np.int8)
        key = scores.get(alarms.tobytes())
        if key is None:
            metrics = common.distraction_metrics_from_arrays(data.rows, alarms, aux)
            within = metrics["event_false_alarm_rate"] <= max_false_alarm_rate + 1e-9
            key = (
                within,
                metrics["detected"] if within else -metrics["false_alarms"],
                metrics["macro_f1"],
            )
            scores[alarms.tobytes()] = key
        if best is None or key >= best[0]:
            best = (key, params)
    return best[1]


def apply_state_decoders(
    rows_count: int,
    sessions: Sequence[str],
    frames: Sequence[int],
    p_drowsy: np.ndarray,
    p_yawning: np.ndarray,
    drowsy_params: Mapping[str, object],
    yawn_params: Mapping[str, object],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    drowsy_alarms = apply_decoder_offline(
        p_drowsy, sessions, frames, DecoderParams.from_dict(drowsy_params)
    )
    yawn_alarms = apply_decoder_offline(
        p_yawning, sessions, frames, DecoderParams.from_dict(yawn_params)
    )
    states = [
        "yawning" if yawn_alarms[i] else (
            "drowsy" if drowsy_alarms[i] else "alert"
        )
        for i in range(rows_count)
    ]
    return states, np.asarray(drowsy_alarms), np.asarray(yawn_alarms)


def baseline_inner_state(
    manifest_rows: list[dict], fold: int, rows: Sequence[dict]
) -> tuple[list[dict], list[str]]:
    """Scored inner rows and committed current-decoder CNN states."""
    path = common.HYBRID_DIR / "inner_drowsiness_records.csv"
    lookup: dict[tuple[str, str, int], str] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if int(raw["fold"]) != int(fold):
                continue
            lookup[(
                raw["driver"], raw["session"], int(raw["frame_index"])
            )] = raw["state_pred"]
    scored_rows = []
    states = []
    for row in rows:
        state = common.true_state(row)
        if not state:
            continue
        key = (str(row["driver"]), str(row["session"]), int(row["frame_index"]))
        if key not in lookup:
            raise SystemExit(f"inner drowsiness baseline missing row {key}")
        scored_rows.append(row)
        states.append(lookup[key])
    return scored_rows, states


# ---------------------------------------------------------------------------
# Per-fold model training / evaluation
# ---------------------------------------------------------------------------


def train_fold_models(
    state_heads: dict[str, HeadData],
    dist_data: HeadData,
    fold: int,
    l2_cache: dict,
    *,
    ablations: bool = True,
) -> dict:
    """Train primary, comparators and ablations for one outer fold."""
    started = time.time()
    fold_result = {"fold": fold, "heads": {}, "arms": {}}
    arm_ablation = {PRIMARY_ARM: None}
    if ablations:
        arm_ablation.update(ABLATION_ARMS)
    for arm_key in CANDIDATE_ARMS:
        if ablations or arm_key in (FINAL_ARM, PREVIOUS_ARM):
            arm_ablation[arm_key] = "candidate"

    # ---------- state heads (drowsy + yawning) ----------
    head_outputs: dict[str, dict[str, dict]] = {head: {} for head in ("drowsy", "yawning")}
    for head in ("drowsy", "yawning"):
        data = state_heads[head]
        print(f"  fold {fold} head {head}: training rule expert, calibration, gate...",
              flush=True)
        cnn_base = build_cnn_base_features(data)
        cnn_cal = fit_cnn_calibration(data)
        p_cnn = common.apply_cnn_calibration_numpy(cnn_cal, data.score)
        primary_rule = build_rule_artifacts(data, drop_multiscale=False)
        for arm_key, ablation in arm_ablation.items():
            gate_ablation = ablation
            if arm_key in CANDIDATE_ARMS:
                candidate = CANDIDATE_ARMS[arm_key]
                rule = build_rule_artifacts(
                    data,
                    drop_multiscale=False,
                    feature_set=candidate["feature_set"],
                    drop_groups=candidate["drop_groups"],
                    weighting=candidate["weighting"],
                )
                gate_feats = build_gate_features(
                    data, cnn_base,
                    p_cnn=p_cnn, p_rule=rule["p_rule"], rule_valid=data.rule_valid,
                )
                gate_ablation = None
            elif ablation == "no_multiscale_features":
                rule = build_rule_artifacts(data, drop_multiscale=True)
                gate_feats = build_gate_features(
                    data, cnn_base,
                    p_cnn=p_cnn, p_rule=rule["p_rule"], rule_valid=data.rule_valid,
                )
            elif arm_key == PRIMARY_ARM or ablation is None:
                rule = primary_rule
                gate_feats = build_gate_features(
                    data, cnn_base,
                    p_cnn=p_cnn, p_rule=rule["p_rule"], rule_valid=data.rule_valid,
                )
            else:
                rule = primary_rule
                if "_primary_gate_feats" not in head_outputs[head]:
                    gate_feats = build_gate_features(
                        data, cnn_base,
                        p_cnn=p_cnn, p_rule=rule["p_rule"], rule_valid=data.rule_valid,
                    )
                else:
                    gate_feats = head_outputs[head]["_primary_gate_feats"]
            if arm_key == PRIMARY_ARM:
                head_outputs[head]["_primary_gate_feats"] = gate_feats
            all_names = gate_feature_names(head)
            group_map = gate_feature_group_map(head)
            if gate_ablation == "no_history_features":
                feature_names = [name for name in all_names if group_map[name] != "history"]
            elif gate_ablation == "no_agreement_features":
                feature_names = [name for name in all_names if group_map[name] != "agreement"]
            elif gate_ablation == "no_rule_validity_mask":
                feature_names = [name for name in all_names if group_map[name] != "validity"]
            elif gate_ablation == "no_multiscale_features":
                feature_names = [
                    name for name in all_names if not is_multiscale_gate_feature(name)
                ]
            else:
                feature_names = list(all_names)
            force = gate_ablation != "no_rule_validity_mask"
            if arm_key == PRIMARY_ARM:
                gate_model = train_gate_model(
                    data, gate_feats, feature_names,
                    p_cnn=p_cnn, p_rule=rule["p_rule"],
                    rule_valid=data.rule_valid,
                    l2_grid=GATE_L2_GRID,
                    force_cnn_on_invalid=force,
                )
                l2_cache[(fold, head)] = gate_model["l2"]
            else:
                own_grid = CANDIDATE_ARMS.get(arm_key, {}).get("gate_l2_grid")
                gate_model = train_gate_model(
                    data, gate_feats, feature_names,
                    p_cnn=p_cnn, p_rule=rule["p_rule"],
                    rule_valid=data.rule_valid,
                    l2_grid=own_grid or (),
                    force_cnn_on_invalid=force,
                    fixed_l2=None if own_grid else float(l2_cache[(fold, head)]),
                )
            if arm_key == FINAL_ARM:
                check_live_expert(rule["model"], head, fold)
            g, fused, p_final = common.gate_arrays_from_model(
                gate_model, gate_feats,
                p_cnn=p_cnn, p_rule=rule["p_rule"], rule_valid=data.rule_valid,
            )
            head_outputs[head][arm_key] = {
                "p_rule": rule["p_rule"],
                "p_cnn": p_cnn,
                "gate": g,
                "p_final": p_final,
                "rule_model": rule["model"],
                "cnn_calibration": cnn_cal,
                "gate_model": gate_model,
                "gate_model_for_arm": gate_model,
                "rule_valid": data.rule_valid,
                "gate_features": gate_feats,
                "feature_names": feature_names,
                "rule_feature_indices": rule["feature_indices"],
                "ablation": ablation,
            }
            print(
                f"    {arm_key}: l2={gate_model['l2']:g} step={gate_model['best_step']} "
                f"inner_ll={gate_model['inner_logloss']:.4f} "
                f"dims={len(feature_names)}",
                flush=True,
            )
        # CNN-only/rule-only/ungated comparators, on the final arm's experts.
        final_p_rule = head_outputs[head][FINAL_ARM]["p_rule"]
        head_outputs[head]["cnn_matched"] = {
            "p_final": p_cnn,
            "p_rule": final_p_rule,
            "p_cnn": p_cnn,
            "rule_valid": data.rule_valid,
        }
        head_outputs[head]["rule_matched"] = {
            "p_final": np.where(data.rule_valid, final_p_rule, 0.0),
            "p_rule": final_p_rule,
            "p_cnn": p_cnn,
            "rule_valid": data.rule_valid,
        }
        head_outputs[head]["ungated_avg"] = {
            "p_final": np.where(
                data.rule_valid,
                0.5 * (p_cnn + final_p_rule),
                p_cnn,
            ),
            "p_rule": final_p_rule,
            "p_cnn": p_cnn,
            "rule_valid": data.rule_valid,
        }
        head_outputs[head]["_data"] = data
        head_outputs[head]["_cnn_base"] = cnn_base
        head_outputs[head]["_primary_rule"] = primary_rule

    # Primary state decoder tuning and per-arm inner metrics.
    drowsy_data = state_heads["drowsy"]
    yawn_data = state_heads["yawning"]
    # Both heads share the same row set/order.
    assert np.array_equal(drowsy_data.row_ids, yawn_data.row_ids)
    inner_mask = drowsy_data.split == 1
    inner_indices = np.where(inner_mask)[0]
    inner_rows_all = [drowsy_data.rows[int(i)] for i in inner_indices]
    scored_rows, baseline_states = baseline_inner_state(
        [], fold, inner_rows_all
    )
    # Map scored rows back to inner row positions.
    scored_keys = {
        (str(row["driver"]), str(row["session"]), int(row["frame_index"]))
        for row in scored_rows
    }
    scored_positions = np.asarray([
        int(i) for i in inner_indices
        if (str(drowsy_data.rows[int(i)]["driver"]),
            str(drowsy_data.rows[int(i)]["session"]),
            int(drowsy_data.rows[int(i)]["frame_index"])) in scored_keys
    ], dtype=np.int64)
    # Align baseline states to scored_positions order (scored_rows preserves order).
    scored_sessions = [str(drowsy_data.sessions[int(i)]) for i in scored_positions]
    scored_frames = [int(drowsy_data.frame_indices[int(i)]) for i in scored_positions]
    baseline_metrics = common.drowsiness_frame_event_metrics(scored_rows, baseline_states)
    fa_budget = float(baseline_metrics["event_false_alarm_rate"]) + FA_TOLERANCE
    print(
        f"  fold {fold} inner baseline CNN: FA={baseline_metrics['event_false_alarm_rate']:.3f} "
        f"drowsy_recall={baseline_metrics['event_drowsy_recall']:.3f} "
        f"yawn_recall={baseline_metrics['event_yawning_recall']:.3f} "
        f"macroF1={baseline_metrics['macro_f1']:.3f}",
        flush=True,
    )

    fold_result["state_inner"] = {
        "positions": scored_positions,
        "rows": scored_rows,
        "sessions": scored_sessions,
        "frames": scored_frames,
        "baseline_metrics": baseline_metrics,
        "fa_budget": fa_budget,
        "baseline_states": baseline_states,
        "yawn_score": np.asarray(
            yawn_data.score[scored_positions], dtype=np.float64
        ),
        "yawn_threshold": np.asarray(
            yawn_data.threshold[scored_positions], dtype=np.float64
        ),
    }
    yawn_cnn_alarms = (
        np.asarray(yawn_data.score[scored_positions], dtype=np.float64)
        >= np.asarray(yawn_data.threshold[scored_positions], dtype=np.float64)
    )
    fold_result["state_inner"]["yawn_alarms"] = yawn_cnn_alarms
    fold_result["state_arms"] = {}
    for arm_key in list(arm_ablation) + list(COMPARATOR_ARMS):
        p_drowsy = head_outputs["drowsy"][arm_key]["p_final"][scored_positions]
        p_yawning = head_outputs["yawning"][arm_key]["p_final"][scored_positions]
        if arm_key in FUSED_YAWNING_ARMS:
            tuning = tune_fused_state_decoders(
                inner_rows_all,
                [drowsy_data.sessions[int(i)] for i in inner_indices],
                drowsy_data.frame_indices[inner_indices],
                head_outputs["drowsy"][arm_key]["p_final"][inner_indices],
                head_outputs["yawning"][arm_key]["p_final"][inner_indices],
            )
        else:
            tuning = tune_state_decoders(
                scored_rows, scored_sessions, scored_frames,
                p_drowsy, yawn_cnn_alarms,
            )
        fold_result["state_arms"][arm_key] = {
            "decoders": {
                "drowsy": tuning["drowsy"].to_dict(),
                "yawning": tuning["yawning"].to_dict(),
            },
            "inner_metrics": tuning["inner_metrics"],
            "inner_states": tuning["inner_states"],
            "yawn_alarms": tuning.get("yawn_alarms", yawn_cnn_alarms),
            "p_final_drowsy": p_drowsy,
            "p_final_yawning": p_yawning,
        }
        m = tuning["inner_metrics"]
        print(
            f"    state {arm_key}: macroF1={m['macro_f1']:.3f} "
            f"drowsy_rec={m['event_drowsy_recall']:.3f} "
            f"yawn_rec={m['event_yawning_recall']:.3f} "
            f"FA={m['event_false_alarm_rate']:.3f}",
            flush=True,
        )

    # ---------- distraction head ----------
    print(f"  fold {fold} head distracted: training rule expert, calibration, gate...",
          flush=True)
    cnn_base_d = build_cnn_base_features(dist_data)
    cnn_cal_d = fit_cnn_calibration(dist_data)
    p_cnn_d = common.apply_cnn_calibration_numpy(cnn_cal_d, dist_data.score)
    primary_rule_d = build_rule_artifacts(dist_data, drop_multiscale=False)
    d_outputs: dict[str, dict] = {}
    for arm_key, ablation in arm_ablation.items():
        gate_ablation = ablation
        if arm_key in CANDIDATE_ARMS:
            candidate = CANDIDATE_ARMS[arm_key]
            rule_d = build_rule_artifacts(
                dist_data,
                drop_multiscale=False,
                feature_set=candidate["feature_set"],
                drop_groups=candidate["drop_groups"],
                weighting=candidate["weighting"],
            )
            gate_feats_d = build_gate_features(
                dist_data, cnn_base_d,
                p_cnn=p_cnn_d, p_rule=rule_d["p_rule"],
                rule_valid=dist_data.rule_valid,
            )
            gate_ablation = None
        elif ablation == "no_multiscale_features":
            rule_d = build_rule_artifacts(dist_data, drop_multiscale=True)
            gate_feats_d = build_gate_features(
                dist_data, cnn_base_d,
                p_cnn=p_cnn_d, p_rule=rule_d["p_rule"], rule_valid=dist_data.rule_valid,
            )
        elif arm_key == PRIMARY_ARM or ablation is None:
            rule_d = primary_rule_d
            gate_feats_d = build_gate_features(
                dist_data, cnn_base_d,
                p_cnn=p_cnn_d, p_rule=rule_d["p_rule"], rule_valid=dist_data.rule_valid,
            )
            d_outputs["_primary_gate_feats"] = gate_feats_d
        else:
            rule_d = primary_rule_d
            gate_feats_d = d_outputs.get("_primary_gate_feats")
            if gate_feats_d is None:
                gate_feats_d = build_gate_features(
                    dist_data, cnn_base_d,
                    p_cnn=p_cnn_d, p_rule=rule_d["p_rule"], rule_valid=dist_data.rule_valid,
                )
                d_outputs["_primary_gate_feats"] = gate_feats_d
        all_names = gate_feature_names("distracted")
        group_map = gate_feature_group_map("distracted")
        if gate_ablation == "no_history_features":
            feature_names = [name for name in all_names if group_map[name] != "history"]
        elif gate_ablation == "no_agreement_features":
            feature_names = [name for name in all_names if group_map[name] != "agreement"]
        elif gate_ablation == "no_rule_validity_mask":
            feature_names = [name for name in all_names if group_map[name] != "validity"]
        elif gate_ablation == "no_multiscale_features":
            feature_names = [
                name for name in all_names if not is_multiscale_gate_feature(name)
            ]
        else:
            feature_names = list(all_names)
        force = gate_ablation != "no_rule_validity_mask"
        if arm_key == PRIMARY_ARM:
            gate_model_d = train_gate_model(
                dist_data, gate_feats_d, feature_names,
                p_cnn=p_cnn_d, p_rule=rule_d["p_rule"],
                rule_valid=dist_data.rule_valid,
                l2_grid=GATE_L2_GRID,
                force_cnn_on_invalid=force,
            )
            l2_cache[(fold, "distracted")] = gate_model_d["l2"]
        elif CANDIDATE_ARMS.get(arm_key, {}).get("distraction_fusion") == "fixed_weight":
            feature_names = []
            gate_model_d = fit_fixed_weight_gate(
                dist_data, p_cnn=p_cnn_d, p_rule=rule_d["p_rule"]
            )
        else:
            own_grid = CANDIDATE_ARMS.get(arm_key, {}).get("gate_l2_grid")
            gate_model_d = train_gate_model(
                dist_data, gate_feats_d, feature_names,
                p_cnn=p_cnn_d, p_rule=rule_d["p_rule"],
                rule_valid=dist_data.rule_valid,
                l2_grid=own_grid or (),
                force_cnn_on_invalid=force,
                fixed_l2=(
                    None if own_grid else float(l2_cache[(fold, "distracted")])
                ),
            )
        g_d, fused_d, p_final_d = common.gate_arrays_from_model(
            gate_model_d, gate_feats_d,
            p_cnn=p_cnn_d, p_rule=rule_d["p_rule"], rule_valid=dist_data.rule_valid,
        )
        d_outputs[arm_key] = {
            "p_rule": rule_d["p_rule"],
            "p_cnn": p_cnn_d,
            "gate": g_d,
            "p_final": p_final_d,
            "rule_model": rule_d["model"],
            "cnn_calibration": cnn_cal_d,
            "gate_model": gate_model_d,
            "gate_model_for_arm": gate_model_d,
            "rule_valid": dist_data.rule_valid,
            "gate_features": gate_feats_d,
            "feature_names": feature_names,
            "rule_feature_indices": rule_d["feature_indices"],
            "ablation": ablation,
        }
        print(
            f"    distracted {arm_key}: l2={gate_model_d['l2']:g} "
            f"step={gate_model_d['best_step']} inner_ll={gate_model_d['inner_logloss']:.4f} "
            f"dims={len(feature_names)}",
            flush=True,
        )
    final_p_rule_d = d_outputs[FINAL_ARM]["p_rule"]
    d_outputs["cnn_matched"] = {
        "p_final": p_cnn_d, "p_rule": final_p_rule_d,
        "p_cnn": p_cnn_d, "rule_valid": dist_data.rule_valid,
    }
    d_outputs["rule_matched"] = {
        "p_final": np.where(dist_data.rule_valid, final_p_rule_d, 0.0),
        "p_rule": final_p_rule_d, "p_cnn": p_cnn_d,
        "rule_valid": dist_data.rule_valid,
    }
    d_outputs["ungated_avg"] = {
        "p_final": np.where(
            dist_data.rule_valid,
            0.5 * (p_cnn_d + final_p_rule_d),
            p_cnn_d,
        ),
        "p_rule": final_p_rule_d, "p_cnn": p_cnn_d,
        "rule_valid": dist_data.rule_valid,
    }

    dist_inner_idx = np.where(dist_data.split == 1)[0]
    dist_inner_rows = [dist_data.rows[int(i)] for i in dist_inner_idx]
    dist_sessions = [dist_data.sessions[int(i)] for i in dist_inner_idx]
    dist_frames = [int(dist_data.frame_indices[int(i)]) for i in dist_inner_idx]
    # Current-decoder CNN baseline on inner distraction rows.
    baseline_pred = (
        dist_data.smooth_prob[dist_inner_idx] >= dist_data.threshold[dist_inner_idx]
    )
    baseline_dist_metrics = common.distraction_metrics_from_arrays(
        dist_inner_rows, baseline_pred, common.load_aux()
    )
    aux = common.load_aux()
    dist_fa_budget = (
        float(baseline_dist_metrics["event_false_alarm_rate"]) + FA_TOLERANCE
    )
    print(
        f"  fold {fold} inner distraction baseline: "
        f"event_recall={baseline_dist_metrics['event_recall']:.3f} "
        f"FA={baseline_dist_metrics['event_false_alarm_rate']:.3f} "
        f"macroF1={baseline_dist_metrics['macro_f1']:.3f}",
        flush=True,
    )
    fold_result["dist_inner"] = {
        "positions": dist_inner_idx,
        "rows": dist_inner_rows,
        "sessions": dist_sessions,
        "frames": dist_frames,
        "baseline_metrics": baseline_dist_metrics,
        "fa_budget": dist_fa_budget,
        "baseline_pred": baseline_pred,
    }
    fold_result["dist_arms"] = {}
    cnn_fa_limit = cnn_false_alarm_limit(dist_data, aux)
    fold_result["dist_inner"]["cnn_false_alarm_limit"] = cnn_fa_limit
    print(f"    distraction false-alarm limit (CNN at 0.59, all non-test drivers): "
          f"{cnn_fa_limit:.3f}", flush=True)
    for arm_key in list(arm_ablation) + list(COMPARATOR_ARMS):
        p_values = d_outputs[arm_key]["p_final"][dist_inner_idx]
        if arm_key in CAPPED_DISTRACTION_ARMS:
            params = tune_capped_distraction_decoder(
                dist_data, d_outputs[arm_key]["p_final"], aux=aux,
                max_false_alarm_rate=cnn_fa_limit,
            )
            alarms = np.asarray(apply_decoder_offline(
                p_values, dist_sessions, dist_frames, params
            ), dtype=np.int8)
            tuning = {
                "params": params,
                "inner_metrics": common.distraction_metrics_from_arrays(
                    dist_inner_rows, alarms, aux),
                "inner_alarms": alarms,
            }
        else:
            tuning = tune_distraction_decoder(
                dist_inner_rows, dist_sessions, dist_frames, p_values,
                aux=aux,
            )
        fold_result["dist_arms"][arm_key] = {
            "decoder": tuning["params"].to_dict(),
            "inner_metrics": tuning["inner_metrics"],
            "inner_alarms": tuning["inner_alarms"],
            "p_final": p_values,
        }
        m = tuning["inner_metrics"]
        print(
            f"    distraction {arm_key}: event_recall={m['event_recall']:.3f} "
            f"FA={m['event_false_alarm_rate']:.3f} macroF1={m['macro_f1']:.3f}",
            flush=True,
        )

    # Store primary model artefacts for config freezing and diagnostics.
    fold_result["primary_models"] = {
        head: {
            "rule_expert": head_outputs[head][PRIMARY_ARM]["rule_model"],
            "cnn_calibration": head_outputs[head][PRIMARY_ARM]["cnn_calibration"],
            "gate": head_outputs[head][PRIMARY_ARM]["gate_model"],
            "decoder": fold_result["state_arms"][PRIMARY_ARM]["decoders"][head],
            "rule_validity_feature": state_heads[head].rule_validity_feature,
            "rule_feature_indices": head_outputs[head][PRIMARY_ARM]["rule_feature_indices"],
        }
        for head in ("drowsy", "yawning")
    }
    fold_result["primary_models"]["distracted"] = {
        "rule_expert": d_outputs[PRIMARY_ARM]["rule_model"],
        "cnn_calibration": d_outputs[PRIMARY_ARM]["cnn_calibration"],
        "gate": d_outputs[PRIMARY_ARM]["gate_model"],
        "decoder": fold_result["dist_arms"][PRIMARY_ARM]["decoder"],
        "rule_validity_feature": dist_data.rule_validity_feature,
        "rule_feature_indices": d_outputs[PRIMARY_ARM]["rule_feature_indices"],
    }
    model_arms = [PRIMARY_ARM] + [
        arm for arm in list(ABLATION_ARMS) + list(CANDIDATE_ARMS)
        if arm in head_outputs["drowsy"] and arm in d_outputs
    ]
    fold_result["arm_models"] = {}
    for arm_key in model_arms:
        fold_result["arm_models"][arm_key] = {
            "drowsy": {
                "rule_expert": head_outputs["drowsy"][arm_key]["rule_model"],
                "cnn_calibration": head_outputs["drowsy"][arm_key]["cnn_calibration"],
                "gate": head_outputs["drowsy"][arm_key]["gate_model"],
                "rule_validity_feature": state_heads["drowsy"].rule_validity_feature,
            },
            "yawning": {
                "rule_expert": head_outputs["yawning"][arm_key]["rule_model"],
                "cnn_calibration": head_outputs["yawning"][arm_key]["cnn_calibration"],
                "gate": head_outputs["yawning"][arm_key]["gate_model"],
                "rule_validity_feature": state_heads["yawning"].rule_validity_feature,
            },
            "distracted": {
                "rule_expert": d_outputs[arm_key]["rule_model"],
                "cnn_calibration": d_outputs[arm_key]["cnn_calibration"],
                "gate": d_outputs[arm_key]["gate_model"],
                "rule_validity_feature": dist_data.rule_validity_feature,
            },
        }
    fold_result["arm_decoders"] = {
        arm_key: {
            "drowsy": fold_result["state_arms"][arm_key]["decoders"]["drowsy"],
            "yawning": fold_result["state_arms"][arm_key]["decoders"]["yawning"],
            "distracted": fold_result["dist_arms"][arm_key]["decoder"],
        }
        for arm_key in ALL_ARMS
        if arm_key in fold_result["state_arms"] and arm_key in fold_result["dist_arms"]
    }
    # Final-arm gate values and labels for the pooled inner metrics.  Only the
    # arrays needed there are kept, so a fold can be returned by a worker.
    def final_arrays(outputs: Mapping[str, np.ndarray]) -> dict:
        return {name: outputs[name] for name in ("p_cnn", "gate", "rule_valid")}

    fold_result["_final_arrays"] = {
        "drowsy": final_arrays(head_outputs["drowsy"][FINAL_ARM]),
        "yawning": final_arrays(head_outputs["yawning"][FINAL_ARM]),
        "distracted": final_arrays(d_outputs[FINAL_ARM]),
        "state_rows": drowsy_data.rows,
        "state_drivers": drowsy_data.drivers,
        "state_sessions": drowsy_data.sessions,
        "state_frames": drowsy_data.frame_indices,
        "state_split": drowsy_data.split,
        "state_row_ids": drowsy_data.row_ids,
        "state_scored_positions": scored_positions,
        "state_task_masks": {
            "drowsy": drowsy_data.task_mask,
            "yawning": yawn_data.task_mask,
        },
        "state_labels": {
            "drowsy": drowsy_data.labels,
            "yawning": yawn_data.labels,
        },
        "state_rule_valid": drowsy_data.rule_valid,
        "dist_rows": dist_data.rows,
        "dist_drivers": dist_data.drivers,
        "dist_sessions": dist_data.sessions,
        "dist_frames": dist_data.frame_indices,
        "dist_split": dist_data.split,
        "dist_row_ids": dist_data.row_ids,
        "dist_labels": dist_data.labels,
        "dist_task_mask": dist_data.task_mask,
        "dist_rule_valid": dist_data.rule_valid,
        "dist_positions": dist_inner_idx,
    }
    print(f"  fold {fold} trained in {time.time() - started:.1f}s", flush=True)
    return fold_result


# ---------------------------------------------------------------------------
# Pooled inner metrics and success criteria
# ---------------------------------------------------------------------------


def unique_inner_drivers(folds: dict) -> dict[str, int]:
    chosen: dict[str, int] = {}
    for fold in sorted(int(key) for key in folds["folds"]):
        for driver in folds["folds"][str(fold)]["inner_val_drivers"]:
            chosen.setdefault(str(driver), fold)
    return chosen


def evaluate_pooled_arms(fold_results: list[dict], folds: dict) -> dict:
    chosen = unique_inner_drivers(folds)
    pooled = {
        "arms": defaultdict(lambda: {"drowsy_rows": [], "drowsy_states": [],
                                     "yawning_rows": [], "yawning_states": [],
                                     "dist_rows": [], "dist_pred": []}),
        "drivers": {"drowsy": {}, "yawning": {}, "distracted": {}},
        "cnn_probabilities": {"drowsy": {}, "yawning": {}, "distracted": {}},
        "labels": {"drowsy": {}, "yawning": {}, "distracted": {}},
        "arm_probabilities": {
            arm: {"drowsy": {}, "yawning": {}, "distracted": {}}
            for arm in ALL_ARMS
        },
        "gate_diagnostics": [],
    }
    # Collect per-fold probabilities for AP/bootstrap on chosen drivers.
    for result in fold_results:
        fold = result["fold"]
        arrays = result["_final_arrays"]
        state_rows = arrays["state_rows"]
        dist_rows = arrays["dist_rows"]
        # Scored state inner rows aligned to result['state_inner']['positions'].
        scored_positions = result["state_inner"]["positions"]
        scored_rows = result["state_inner"]["rows"]
        # Driver list for scored rows from the full state arrays.
        full_drivers = arrays["state_drivers"]
        scored_drivers = [str(full_drivers[int(pos)]) for pos in scored_positions]
        p_cnn_drowsy = arrays["drowsy"]["p_cnn"][scored_positions]
        p_cnn_yawning = arrays["yawning"]["p_cnn"][scored_positions]
        rule_valid_drowsy = arrays["state_rule_valid"][scored_positions]
        drowsy_mask = arrays["state_task_masks"]["drowsy"][scored_positions]
        yawn_mask = arrays["state_task_masks"]["yawning"][scored_positions]
        drowsy_labels = arrays["state_labels"]["drowsy"][scored_positions]
        yawn_labels = arrays["state_labels"]["yawning"][scored_positions]

        # Distraction scored inner rows.
        dist_idx = arrays["dist_positions"]
        dist_rows_inner = [dist_rows[int(i)] for i in dist_idx]
        dist_drivers = [str(arrays["dist_drivers"][int(i)]) for i in dist_idx]
        dist_cnn = arrays["distracted"]["p_cnn"][dist_idx]
        dist_labels = arrays["dist_labels"][dist_idx]
        dist_valid = arrays["dist_rule_valid"][dist_idx]

        for arm_key in ALL_ARMS:
            if arm_key in result["state_arms"]:
                states = result["state_arms"][arm_key]["inner_states"]
                # Keep row copies with driver/session/frame and state in shared list.
                for row, driver, state in zip(scored_rows, scored_drivers, states):
                    ds = pooled["arms"][arm_key]
                    if driver in chosen and chosen[driver] == fold:
                        ds["drowsy_rows"].append((row, state))
                p_drowsy_arm = result["state_arms"][arm_key]["p_final_drowsy"]
                p_yawn_arm = result["state_arms"][arm_key]["p_final_yawning"]
                for driver in set(scored_drivers):
                    if chosen.get(driver) != fold:
                        continue
                    mask_driver = np.asarray([d == driver for d in scored_drivers])
                    pooled["arm_probabilities"][arm_key]["drowsy"][driver] = (
                        p_drowsy_arm[mask_driver & drowsy_mask]
                    )
                    pooled["arm_probabilities"][arm_key]["yawning"][driver] = (
                        p_yawn_arm[mask_driver & yawn_mask]
                    )
            if arm_key in result["dist_arms"]:
                arms_prob = None
                # Recompute alarm using stored arm p_final? Only primary arrays stored;
                # use stored inner_alarms for the fold inner rows.
                inner_rows = result["dist_inner"]["rows"]
                alarms = result["dist_arms"][arm_key]["inner_alarms"]
                inner_drivers = [str(row["driver"]) for row in inner_rows]
                p_dist_arm = result["dist_arms"][arm_key]["p_final"]
                for row, driver, alarm in zip(inner_rows, inner_drivers, alarms):
                    if driver in chosen and chosen[driver] == fold:
                        pooled["arms"][arm_key]["dist_rows"].append((row, int(alarm)))
                for driver in set(inner_drivers):
                    if chosen.get(driver) != fold:
                        continue
                    mask_driver = np.asarray([d == driver for d in inner_drivers])
                    pooled["arm_probabilities"][arm_key]["distracted"][driver] = (
                        p_dist_arm[mask_driver]
                    )

        # CNN probabilities and labels for AP bootstrap (chosen fold only).
        for driver in set(scored_drivers):
            if chosen.get(driver) != fold:
                continue
            mask_driver = np.asarray([d == driver for d in scored_drivers])
            mask_drowsy = mask_driver & drowsy_mask
            mask_yawn = mask_driver & yawn_mask
            pooled["cnn_probabilities"]["drowsy"][driver] = p_cnn_drowsy[mask_drowsy]
            pooled["labels"]["drowsy"][driver] = drowsy_labels[mask_drowsy]
            pooled["cnn_probabilities"]["yawning"][driver] = p_cnn_yawning[mask_yawn]
            pooled["labels"]["yawning"][driver] = yawn_labels[mask_yawn]
        # Distraction probabilities per driver.
        for driver in set(dist_drivers):
            if chosen.get(driver) != fold:
                continue
            mask_driver = np.asarray([d == driver for d in dist_drivers])
            pooled["cnn_probabilities"]["distracted"][driver] = dist_cnn[mask_driver]
            pooled["labels"]["distracted"][driver] = dist_labels[mask_driver]
        # Gate diagnostics on inner rows (final arm).
        for head in ("drowsy", "yawning", "distracted"):
            arrays_head = arrays[head]
            if head == "distracted":
                positions = np.asarray(dist_idx)
                rows_head = dist_rows_inner
                drivers_head = dist_drivers
            else:
                positions = np.asarray(scored_positions)
                rows_head = scored_rows
                drivers_head = scored_drivers
            gates = arrays_head["gate"][positions]
            valid = arrays_head["rule_valid"][positions]
            if head == "distracted":
                labels_head = dist_labels
                true_state_flags = ["distracted" if y else "alert" for y in labels_head]
            else:
                labels_head = drowsy_labels if head == "drowsy" else yawn_labels
                true_state_flags = [common.true_state(row) for row in rows_head]
            for category, mask in (
                ("all", np.ones(len(gates), dtype=bool)),
                ("rule_valid", np.asarray(valid, dtype=bool)),
                ("rule_invalid", ~np.asarray(valid, dtype=bool)),
                ("true_positive", np.asarray(labels_head, dtype=bool)),
                ("true_negative", ~np.asarray(labels_head, dtype=bool)),
            ):
                if mask.any():
                    pooled["gate_diagnostics"].append({
                        "fold": fold,
                        "head": head,
                        "category": category,
                        "n": int(mask.sum()),
                        "gate_mean": float(np.mean(gates[mask])),
                        "gate_std": float(np.std(gates[mask])),
                        "gate_p10": float(np.percentile(gates[mask], 10)),
                        "gate_p50": float(np.percentile(gates[mask], 50)),
                        "gate_p90": float(np.percentile(gates[mask], 90)),
                    })

    # Compute pooled arm metrics.
    arm_metrics = {}
    for arm_key in ALL_ARMS:
        bucket = pooled["arms"][arm_key]
        if bucket["drowsy_rows"]:
            rows = [item[0] for item in bucket["drowsy_rows"]]
            states = [item[1] for item in bucket["drowsy_rows"]]
            drowsy_metrics = common.drowsiness_frame_event_metrics(rows, states)
        else:
            drowsy_metrics = {}
        if bucket["dist_rows"]:
            rows = [item[0] for item in bucket["dist_rows"]]
            alarms = [item[1] for item in bucket["dist_rows"]]
            dist_metrics = common.distraction_metrics_from_arrays(
                rows, alarms, common.load_aux()
            )
        else:
            dist_metrics = {}
        arm_metrics[arm_key] = {
            "drowsiness": drowsy_metrics,
            "distraction": dist_metrics,
        }
    return {"arms": arm_metrics, "gate_diagnostics": pooled["gate_diagnostics"],
            "_raw": pooled, "arm_probabilities": pooled["arm_probabilities"]}


def bootstrap_auprc(
    primary: Mapping[str, np.ndarray],
    cnn: Mapping[str, np.ndarray],
    labels: Mapping[str, np.ndarray],
    *,
    n_boot: int = 1000,
    seed: int = 20261218,
) -> dict:
    drivers = sorted(labels)
    pooled_ap_p = common.average_precision(
        np.concatenate([labels[d] for d in drivers]),
        np.concatenate([primary[d] for d in drivers]),
    )
    pooled_ap_c = common.average_precision(
        np.concatenate([labels[d] for d in drivers]),
        np.concatenate([cnn[d] for d in drivers]),
    )
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        sampled = rng.choice(drivers, size=len(drivers), replace=True)
        y = np.concatenate([labels[d] for d in sampled])
        sp = np.concatenate([primary[d] for d in sampled])
        sc = np.concatenate([cnn[d] for d in sampled])
        ap_p = common.average_precision(y, sp)
        ap_c = common.average_precision(y, sc)
        if math.isfinite(ap_p) and math.isfinite(ap_c):
            deltas.append(ap_p - ap_c)
    if not deltas:
        return {"primary_ap": pooled_ap_p, "cnn_ap": pooled_ap_c,
                "delta": float("nan"), "ci_lo": float("nan"),
                "ci_hi": float("nan"), "significant": False}
    arr = np.asarray(deltas, dtype=np.float64)
    return {
        "primary_ap": float(pooled_ap_p),
        "cnn_ap": float(pooled_ap_c),
        "delta": float(pooled_ap_p - pooled_ap_c),
        "ci_lo": float(np.percentile(arr, 2.5)),
        "ci_hi": float(np.percentile(arr, 97.5)),
        "significant": bool(np.percentile(arr, 2.5) > 0.0),
        "n_boot": len(arr),
    }


def evaluate_candidate_promotion(
    pooled: dict,
    drowsy_base: Mapping[str, float],
    dist_base: Mapping[str, float],
) -> dict:
    """Compare enriched/weighted candidates against frozen RGH v2 on inner rows.

    Promotion requires: event recall improves without regression, event FA
    stays within the pre-declared inner CNN budget (+0.01), frame macro-F1
    does not regress, yawning event recall does not regress materially, and
    AUPRC does not regress (driver-level bootstrap vs v2 is reported).
    """
    raw = pooled["_raw"]
    baseline = pooled["arms"][PRIMARY_ARM]
    base_d = baseline.get("drowsiness", {})
    base_p = baseline.get("distraction", {})
    labels = raw["labels"]
    rows = []
    best = None
    for arm_key, config in CANDIDATE_ARMS.items():
        dm = pooled["arms"].get(arm_key, {}).get("drowsiness", {})
        pm = pooled["arms"].get(arm_key, {}).get("distraction", {})
        drowsy_delta = float(dm.get("event_drowsy_recall", 0.0)) - float(
            base_d.get("event_drowsy_recall", 0.0)
        )
        yawn_delta = float(dm.get("event_yawning_recall", 0.0)) - float(
            base_d.get("event_yawning_recall", 0.0)
        )
        dist_delta = float(pm.get("event_recall", 0.0)) - float(
            base_p.get("event_recall", 0.0)
        )
        drowsy_fa_delta = float(dm.get("event_false_alarm_rate", 0.0)) - float(
            base_d.get("event_false_alarm_rate", 0.0)
        )
        dist_fa_delta = float(pm.get("event_false_alarm_rate", 0.0)) - float(
            base_p.get("event_false_alarm_rate", 0.0)
        )
        frame_delta_d = float(dm.get("macro_f1", 0.0)) - float(
            base_d.get("macro_f1", 0.0)
        )
        frame_delta_p = float(pm.get("macro_f1", 0.0)) - float(
            base_p.get("macro_f1", 0.0)
        )
        improves_recall = bool(
            drowsy_delta > 1e-9 or dist_delta > 1e-9 or yawn_delta > 1e-9
        )
        no_recall_regression = bool(
            drowsy_delta >= -1e-9 and dist_delta >= -1e-9
            and yawn_delta >= -YAWN_RECALL_TOLERANCE
        )
        fa_budget_ok = bool(
            float(dm.get("event_false_alarm_rate", 1.0))
            <= float(drowsy_base.get("event_false_alarm_rate", 0.0)) + FA_TOLERANCE
            and float(pm.get("event_false_alarm_rate", 1.0))
            <= float(dist_base.get("event_false_alarm_rate", 0.0)) + FA_TOLERANCE
        )
        frame_ok = bool(frame_delta_d >= -1e-9 and frame_delta_p >= -1e-9)
        auprc_boot = {}
        for head in ("drowsy", "yawning", "distracted"):
            candidate_probs = raw["arm_probabilities"][arm_key][head]
            baseline_probs = raw["arm_probabilities"][PRIMARY_ARM][head]
            if candidate_probs and baseline_probs:
                auprc_boot[head] = bootstrap_auprc(
                    candidate_probs, baseline_probs, labels[head]
                )
            else:
                auprc_boot[head] = {
                    "primary_ap": float("nan"), "cnn_ap": float("nan"),
                    "delta": float("nan"), "ci_lo": float("nan"),
                    "ci_hi": float("nan"), "significant": False, "n_boot": 0,
                }
        auprc_no_regression = bool(all(
            (not math.isfinite(boot["primary_ap"])
             or not math.isfinite(boot["cnn_ap"])
             or boot["primary_ap"] >= boot["cnn_ap"] - 1e-6)
            for boot in auprc_boot.values()
        ))
        auprc_improves = bool(any(
            math.isfinite(boot["delta"]) and boot["delta"] > 1e-6
            for boot in auprc_boot.values()
        ))
        keep = bool(
            improves_recall and no_recall_regression and fa_budget_ok
            and frame_ok and auprc_no_regression and auprc_improves
        )
        entry = {
            "arm": arm_key,
            "label": ARM_LABELS.get(arm_key, arm_key),
            "config": {
                "feature_set": config["feature_set"],
                "weighting": config["weighting"],
                "drop_groups": list(config["drop_groups"]),
            },
            "drowsy_event_recall": dm.get("event_drowsy_recall"),
            "yawn_event_recall": dm.get("event_yawning_recall"),
            "drowsy_event_fa": dm.get("event_false_alarm_rate"),
            "drowsy_macro_f1": dm.get("macro_f1"),
            "dist_event_recall": pm.get("event_recall"),
            "dist_event_fa": pm.get("event_false_alarm_rate"),
            "dist_macro_f1": pm.get("macro_f1"),
            "deltas": {
                "drowsy_event_recall": drowsy_delta,
                "yawn_event_recall": yawn_delta,
                "dist_event_recall": dist_delta,
                "drowsy_event_fa": drowsy_fa_delta,
                "dist_event_fa": dist_fa_delta,
                "drowsy_macro_f1": frame_delta_d,
                "dist_macro_f1": frame_delta_p,
            },
            "checks": {
                "improves_recall": improves_recall,
                "no_recall_regression": no_recall_regression,
                "fa_within_predeclared_budget": fa_budget_ok,
                "frame_macro_f1_no_regression": frame_ok,
                "auprc_no_regression": auprc_no_regression,
                "auprc_improves": auprc_improves,
            },
            "auprc_vs_v2": auprc_boot,
            "keep": keep,
        }
        rows.append(entry)
        if keep:
            score = (
                float(dm.get("event_drowsy_recall", 0.0))
                + float(pm.get("event_recall", 0.0))
            )
            if best is None or score > best[0]:
                best = (score, arm_key)
    selected_arm = best[1] if best is not None else PRIMARY_ARM
    return {
        "selected_arm": selected_arm,
        "promoted": best is not None,
        "status": (
            f"promoted {selected_arm} over frozen v2 baseline"
            if best is not None else
            "negative_result_keep_v2: no candidate met all inner criteria"
        ),
        "candidates": rows,
    }


# ---------------------------------------------------------------------------
# Reporting / config application
# ---------------------------------------------------------------------------


def _fmt(value: object, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(number):
        return "-"
    return f"{number:.{digits}f}"


def freeze_config(
    config_path: Path,
    fold_results: list[dict],
    document: dict,
) -> dict:
    new_document = dict(document)
    folds_doc = {}
    for result in fold_results:
        fold = result["fold"]
        selected_arm = result.get("selected_arm", FINAL_ARM)
        primary = result["primary_models"]
        arm_models = result.get("arm_models", {})
        model_source = arm_models.get(selected_arm, primary)
        heads_doc = {}
        for head in HEADS:
            arm_model = model_source[head]
            decoders = result.get("arm_decoders", {}).get(selected_arm, {})
            decoder = decoders.get(head, primary[head]["decoder"])
            head_doc = {
                "rule_expert": dict(arm_model["rule_expert"]),
                "cnn_calibration": arm_model["cnn_calibration"],
                "gate": arm_model["gate"],
                "decoder": dict(decoder),
                "rule_validity_feature": primary[head]["rule_validity_feature"],
            }
            if head == "yawning" and selected_arm not in FUSED_YAWNING_ARMS:
                head_doc["cnn_single_expert"] = True
            heads_doc[head] = head_doc

        arm_decoders_out = {}
        for arm_key, decoders_arm in result.get("arm_decoders", {}).items():
            arm_decoders_out[arm_key] = {
                head: dict(decoder) if isinstance(decoder, Mapping) else decoder
                for head, decoder in decoders_arm.items()
            }

        folds_doc[str(fold)] = {
            "heads": heads_doc,
            "arms": arm_models,
            "arm_decoders": arm_decoders_out,
            "selected_arm": selected_arm,
            "fused_yawning_arms": list(FUSED_YAWNING_ARMS),
            # The live system checks these before it starts (hybrid_live.py).
            "live_rule_params": live_distraction_params(fold),
        }
    new_document["format"] = "rgh_hybrid_config_v1"
    new_document["description"] = (
        "Reliability-gated hybrid (RGH) with calibrated confidence arbitration "
        "between the CNN and the live rule system. Drowsiness and yawning use a "
        "logistic reliability gate and a causal event-F1-selected decoder. "
        "Distraction uses one fixed CNN weight per fold and the decoder that "
        "finds the most events with no more false alarms than the CNN at the "
        "fixed threshold 0.59. "
        "The drowsy and yawning rule experts are "
        "those of the live rule system; the distraction rule expert also sees "
        "its head-pose cues and uses head pose only. The top-level drowsiness section is shared "
        "with the live rule system and must not be edited. "
        "All artefacts were fitted on training and inner-validation "
        "drivers only; outer folds were not read during selection."
    )
    new_document.pop("confidence_gate", None)
    new_document.pop("override_policy", None)
    new_document.pop("selected_by", None)
    new_document["rgh"] = {
        "format": "rgh_fold_models_v1",
        "protocol": "driver-disjoint outer folds; nested 5-fold CNN cross-fit in training drivers",
        "folds": folds_doc,
    }
    config_path.write_text(json.dumps(new_document, indent=2) + "\n", encoding="utf-8")
    return new_document


def write_selection_outputs(
    fold_results: list[dict],
    pooled: dict,
    success: dict,
    document: dict,
    *,
    apply: bool,
    accept_failed_checks: str = "",
) -> None:
    accepted = "" if success["passed"] else accept_failed_checks
    freeze = bool(apply and (success["passed"] or accepted))
    if freeze:
        frozen = freeze_config(CONFIG_PATH, fold_results, document)
        if accepted:
            frozen["rgh"]["failed_checks_accepted"] = {
                "checks": [item for item in success["criteria"] if not item["passed"]],
                "reason": accepted,
            }
            CONFIG_PATH.write_text(
                json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
        print(f"Frozen RGH config applied -> {CONFIG_PATH}"
              + (" (failed checks accepted)" if accepted else ""))
    elif success["passed"]:
        print("Inner criteria passed; run with --apply to freeze the RGH config.")
    else:
        print("Inner success criteria NOT met: outer evaluation is not run; "
              "config is not frozen.")

    # Markdown report.
    arms = pooled["arms"]
    baseline_rows = {}
    for result in fold_results:
        baseline_rows[result["fold"]] = (
            result["state_inner"]["baseline_metrics"],
            result["dist_inner"]["baseline_metrics"],
        )
    lines = [
        "# Reliability-gated hybrid (RGH) inner-validation training",
        "",
        "Only training-driver cross-fitted rows and inner-validation rows are",
        "used by `src/rgh_select.py`. Outer-test rows are never loaded here.",
        "",
        "## Standalone model logic",
        "",
        "The deployed model fuses the CNN with the live rule system. Each of the",
        "three heads (drowsy, yawning, distracted) uses a Platt-calibrated CNN,",
        "a causal rule expert and log-odds fusion. The drowsy and yawning rule",
        "experts are those of the live rule system; the distraction expert also",
        "sees its head-pose cues and uses head pose only. The CNN decides alone",
        "when the rule stream is invalid, and the rules when the CNN is missing.",
        "",
        "Drowsy and yawning: a logistic reliability gate with causal",
        "validity/agreement/history features weighs the two experts, and causal",
        "temporal decoders are selected on inner validation by event-level F1",
        "(frame macro-F1 as tie-break).",
        "",
        "Distraction: one fixed CNN weight per fold, and the decoder that finds the",
        "most events with an event false-alarm rate no higher than that of the CNN",
        "at the fixed threshold 0.59. The reported CNN uses its own threshold per",
        "fold (0.59 to 0.63) and raises fewer false alarms than this limit. Both",
        "are fitted on all non-test drivers of the fold, because the two inner",
        "drivers gave unstable thresholds. The inner drivers are among them, so the",
        "distraction results of this arm and of the matched comparators below are",
        "not independent of the tuning. The live head-pose thresholds were",
        "chosen on all non-test drivers, so inner distraction results that use",
        "them are slightly optimistic.",
        "Feature/ablation variants are reported for diagnostic comparison only,",
        "not selected by validation metrics.",
        "",
        "## Pre-declared inner training checks",
        "",
        "| Check | Observed | Passed |",
        "|---|---|---|",
    ]
    for item in success["criteria"]:
        lines.append(
            f"| {item['name']} | {item['value']} | "
            f"{'yes' if item['passed'] else 'no'} |"
        )
    lines += [
        "",
        f"**Overall training decision:** {'PASS' if success['passed'] else 'FAIL'}.",
        *(["", f"**Frozen although a check failed.** Reason: {accepted}"]
          if freeze and accepted else []),
        "",
        "## Distraction settings per fold",
        "",
        "| Fold | CNN weight | False-alarm limit (CNN at 0.59) | Window | Min run | On | Off |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        *(
            f"| {result['fold']} | "
            f"{result['arm_models'][FINAL_ARM]['distracted']['gate']['cnn_weight']:.2f} | "
            f"{result['dist_inner']['cnn_false_alarm_limit']:.3f} | "
            + " | ".join(
                str(result["dist_arms"][FINAL_ARM]["decoder"][key])
                for key in ("window", "min_run", "tau_on", "tau_off")
            ) + " |"
            for result in fold_results
        ),
        "",
        "## Pooled unique inner-driver metrics (diagnostic comparison)",
        "",
        "| System | Drowsy frame macro-F1 | Drowsy event recall | Yawn event recall | Event FA | Distraction frame macro-F1 | Distraction event recall | Distraction event FA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def metrics_for_arm(arm_key: str):
        arm = arms.get(arm_key, {})
        dm = arm.get("drowsiness", {})
        pm = arm.get("distraction", {})
        return dm, pm

    base_d = success["inner_baseline"]["drowsiness"]
    base_p = success["inner_baseline"]["distraction"]
    lines.append(
        f"| CNN only (current decoder; distraction at threshold 0.59) | {_fmt(base_d.get('macro_f1'))} | "
        f"{_fmt(base_d.get('event_drowsy_recall'))} | "
        f"{_fmt(base_d.get('event_yawning_recall'))} | "
        f"{_fmt(base_d.get('event_false_alarm_rate'))} | "
        f"{_fmt(base_p.get('macro_f1'))} | {_fmt(base_p.get('event_recall'))} | "
        f"{_fmt(base_p.get('event_false_alarm_rate'))} |"
    )
    for arm_key in ALL_ARMS:
        dm, pm = metrics_for_arm(arm_key)
        lines.append(
            f"| {ARM_LABELS.get(arm_key, arm_key)} | "
            f"{_fmt(dm.get('macro_f1'))} | {_fmt(dm.get('event_drowsy_recall'))} | "
            f"{_fmt(dm.get('event_yawning_recall'))} | "
            f"{_fmt(dm.get('event_false_alarm_rate'))} | "
            f"{_fmt(pm.get('macro_f1'))} | {_fmt(pm.get('event_recall'))} | "
            f"{_fmt(pm.get('event_false_alarm_rate'))} |"
        )
    lines += [
        "",
        "## AUPRC driver-level bootstrap (pooled unique inner drivers)",
        "",
        "| Head | CNN AP | RGH AP | Delta | 95% CI | CI above 0 |",
        "|---|---:|---:|---:|---|---|",
    ]
    for head, boot in success["auprc"].items():
        lines.append(
            f"| {head} | {_fmt(boot['cnn_ap'])} | {_fmt(boot['primary_ap'])} | "
            f"{boot['delta']:+.3f} | [{boot['ci_lo']:+.3f}, {boot['ci_hi']:+.3f}] | "
            f"{'yes' if boot['significant'] else 'no'} |"
        )
    lines += [
        "",
        "## Gate-weight diagnostics (inner rows)",
        "",
        "| Fold | Head | Category | N | Mean g | SD | p10 | p50 | p90 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in pooled["gate_diagnostics"]:
        lines.append(
            f"| {item['fold']} | {item['head']} | {item['category']} | {item['n']} | "
            f"{item['gate_mean']:.3f} | {item['gate_std']:.3f} | "
            f"{item['gate_p10']:.3f} | {item['gate_p50']:.3f} | "
            f"{item['gate_p90']:.3f} |"
        )
    lines += [
        "",
        "## Per-fold inner metrics",
        "",
        "| Fold | Arm | Drowsy macro-F1 | Drowsy event recall | Yawn event recall | Drowsy event FA | Distraction macro-F1 | Distraction event recall | Distraction event FA |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in fold_results:
        fold = result["fold"]
        for arm_key in ALL_ARMS:
            if arm_key in result["state_arms"]:
                sm = result["state_arms"][arm_key]["inner_metrics"]
            else:
                sm = {}
            if arm_key in result["dist_arms"]:
                dm = result["dist_arms"][arm_key]["inner_metrics"]
            else:
                dm = {}
            lines.append(
                f"| {fold} | {ARM_LABELS.get(arm_key, arm_key)} | "
                f"{_fmt(sm.get('macro_f1'))} | {_fmt(sm.get('event_drowsy_recall'))} | "
                f"{_fmt(sm.get('event_yawning_recall'))} | "
                f"{_fmt(sm.get('event_false_alarm_rate'))} | "
                f"{_fmt(dm.get('macro_f1'))} | {_fmt(dm.get('event_recall'))} | "
                f"{_fmt(dm.get('event_false_alarm_rate'))} |"
            )
    lines.append("")
    SELECTION_MD.write_text("\n".join(lines), encoding="utf-8")

    # Machine-readable selection summary (models' weights live in config.json).
    selection_doc = {
        "status": "passed" if success["passed"] else "failed_inner_criteria",
        "criteria": success["criteria"],
        "auprc": success["auprc"],
        "pooled_inner_arms": arms,
        "selected_arm": success.get("selected_arm", FINAL_ARM),
        "model_logic": "CNN fused with the live rule system on all three heads; distraction with a fixed weight and a false-alarm limit",
        "gate_diagnostics": pooled["gate_diagnostics"],
        "folds": {
            str(result["fold"]): {
                "state_arms": {
                    arm: {
                        "decoders": data["decoders"],
                        "inner_metrics": data["inner_metrics"],
                    }
                    for arm, data in result["state_arms"].items()
                },
                "distraction_arms": {
                    arm: {
                        "decoder": data["decoder"],
                        "inner_metrics": data["inner_metrics"],
                    }
                    for arm, data in result["dist_arms"].items()
                },
                "inner_baseline": {
                    "drowsiness": result["state_inner"]["baseline_metrics"],
                    "distraction": result["dist_inner"]["baseline_metrics"],
                },
                "fa_budget": {
                    "drowsiness_inner": result["state_inner"]["fa_budget"],
                    "distraction_inner": result["dist_inner"]["fa_budget"],
                },
            }
            for result in fold_results
        },
        "config_applied": freeze,
        "failed_checks_accepted": accepted if freeze else "",
        "config_frozen_unchanged": bool(
            (not apply) and CONFIG_PATH.is_file()
        ),
        "optional_gbm_ablation": (
            "not promoted: optional shallow GBM ablation is only considered "
            "when the L2-logistic rule expert underfits inner drivers"
        ),
    }
    SELECTION_JSON.write_text(
        json.dumps(selection_doc, indent=2, default=float) + "\n", encoding="utf-8"
    )
    # Also write per-arm inner CSV for convenience.
    csv_path = RGH_DIR / "inner_ablation.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "task", "arm", "macro_f1", "event_recall", "event_false_alarm_rate",
            "drowsy_event_recall", "yawning_event_recall",
        ])
        for arm_key in ALL_ARMS:
            dm, pm = metrics_for_arm(arm_key)
            writer.writerow([
                "drowsiness", arm_key, dm.get("macro_f1", ""),
                dm.get("event_drowsy_recall", ""),
                dm.get("event_false_alarm_rate", ""),
                dm.get("event_drowsy_recall", ""),
                dm.get("event_yawning_recall", ""),
            ])
            writer.writerow([
                "distraction", arm_key, pm.get("macro_f1", ""),
                pm.get("event_recall", ""), pm.get("event_false_alarm_rate", ""),
                "", "",
            ])
    print(f"Selection report -> {SELECTION_MD}")
    print(f"Selection JSON   -> {SELECTION_JSON}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--apply", action="store_true",
                        help="Freeze the selected model into the hybrid config.")
    parser.add_argument("--accept-failed-checks", default="", metavar="REASON",
                        help="With --apply: freeze even if a check fails, and "
                             "record this reason.")
    parser.add_argument("--skip-ablations", action="store_true",
                        help="Development shortcut: baseline, previous and final arm only.")
    parser.add_argument("--only-folds", default="1,2,3,4,5",
                        help="Development shortcut for a subset of folds.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run selection diagnostics without writing config/selection.")
    parser.add_argument("--jobs", type=int, default=5,
                        help="Folds trained in parallel (1 = in this process).")
    return parser.parse_args()


@selection_scoring(mixed=True)
def run_fold(fold: int, config_path: Path, ablations: bool) -> dict:
    """Load and train one outer fold; folds do not depend on each other."""
    started = time.time()
    print(f"\n=== RGH select fold {fold} ===", flush=True)
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    manifest_rows = common.load_manifest()
    state_heads = load_state_fold_heads(
        manifest_rows, fold, folds, load_config(config_path)
    )
    dist_data = load_distraction_fold_data(manifest_rows, common.load_aux(), fold)
    result = train_fold_models(state_heads, dist_data, fold, {}, ablations=ablations)
    print(f"=== fold {fold} complete in {time.time() - started:.1f}s ===", flush=True)
    return result


def run_folds(
    folds: Sequence[int], config_path: Path, ablations: bool, jobs: int
) -> list[dict]:
    if jobs <= 1 or len(folds) == 1:
        return [run_fold(fold, config_path, ablations) for fold in folds]
    # Inherited by the workers: keep their BLAS threads within the CPU count.
    threads = str(max(1, (os.cpu_count() or 1) // min(jobs, len(folds))))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, threads)
    with ProcessPoolExecutor(max_workers=min(jobs, len(folds))) as pool:
        count = len(folds)
        return list(pool.map(
            run_fold, folds, [config_path] * count, [ablations] * count
        ))


def inner_checks(pooled: dict) -> list[dict]:
    """Checks fixed before the final arm was run: no loss to the previous one."""
    def metrics(arm: str) -> tuple[dict, dict]:
        return pooled["arms"][arm]["drowsiness"], pooled["arms"][arm]["distraction"]

    new_d, new_p = metrics(FINAL_ARM)
    old_d, old_p = metrics(PREVIOUS_ARM)
    rows = [
        ("Drowsiness frame macro-F1", new_d["macro_f1"],
         old_d["macro_f1"] - MACRO_F1_TOLERANCE, True),
        ("Drowsy event F1", drowsy_event_f1(new_d), drowsy_event_f1(old_d), True),
        ("Yawning event F1", yawn_event_f1(new_d), yawn_event_f1(old_d), True),
        ("Drowsiness event false-alarm rate", new_d["event_false_alarm_rate"],
         old_d["event_false_alarm_rate"] + FA_TOLERANCE, False),
        ("Distraction frame macro-F1", new_p["macro_f1"],
         old_p["macro_f1"] - MACRO_F1_TOLERANCE, True),
        ("Distraction event F1", distraction_event_f1(new_p),
         distraction_event_f1(old_p), True),
        ("Distraction event false-alarm rate", new_p["event_false_alarm_rate"],
         old_p["event_false_alarm_rate"] + FA_TOLERANCE, False),
    ]
    return [
        {
            "name": name,
            "value": f"{value:.3f} ({'at least' if higher else 'at most'} {limit:.3f})",
            "passed": bool(
                value >= limit - 1e-9 if higher else value <= limit + 1e-9
            ),
        }
        for name, value, limit, higher in rows
    ]


@selection_scoring(mixed=True)
def main() -> None:
    args = parse_args()
    aux = common.load_aux()
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    only_folds = [int(v) for v in args.only_folds.split(",") if v.strip()]
    if args.apply and sorted(only_folds) != sorted(int(k) for k in folds["folds"]):
        raise SystemExit("--apply needs all folds")
    fold_results = run_folds(
        only_folds, args.config, not args.skip_ablations, args.jobs
    )
    pooled = evaluate_pooled_arms(fold_results, folds)

    # CNN current-decoder pooled inner baseline: recompute from fold baselines on
    # chosen first-inner driver rows (collected in evaluation helper below).
    # Reconstruct baseline pooled metrics from inner records / current predictions.
    chosen = unique_inner_drivers(folds)
    drowsy_rows_base: list[tuple[dict, str]] = []
    dist_rows_base: list[tuple[dict, bool]] = []
    for result in fold_results:
        fold = result["fold"]
        rows = result["state_inner"]["rows"]
        states = result["state_inner"]["baseline_states"]
        for row, state in zip(rows, states):
            driver = str(row["driver"])
            if chosen.get(driver) == fold:
                drowsy_rows_base.append((row, state))
        inner_rows = result["dist_inner"]["rows"]
        base_pred = result["dist_inner"]["baseline_pred"]
        for row, pred in zip(inner_rows, base_pred):
            driver = str(row["driver"])
            if chosen.get(driver) == fold:
                dist_rows_base.append((row, bool(pred)))
    drowsy_base = common.drowsiness_frame_event_metrics(
        [item[0] for item in drowsy_rows_base],
        [item[1] for item in drowsy_rows_base],
    )
    dist_base = common.distraction_metrics_from_arrays(
        [item[0] for item in dist_rows_base],
        [item[1] for item in dist_rows_base],
        aux,
    )
    selected_arm = FINAL_ARM
    for result in fold_results:
        result["selected_arm"] = selected_arm
    print(f"\nFixed model: {selected_arm} (ablations are diagnostics only)")
    criteria = inner_checks(pooled)
    raw = pooled["_raw"]
    auprc = {}
    for head in ("drowsy", "yawning", "distracted"):
        auprc[head] = bootstrap_auprc(
            raw["arm_probabilities"][selected_arm][head],
            raw["cnn_probabilities"][head],
            raw["labels"][head],
        )
    success = {
        "passed": bool(all(item["passed"] for item in criteria)),
        "criteria": criteria,
        "auprc": auprc,
        "selected_arm": selected_arm,
        "inner_baseline": {"drowsiness": drowsy_base, "distraction": dist_base},
    }
    print("\nPooled inner metrics (each inner driver once):")
    for arm_key in ALL_ARMS:
        dm = pooled["arms"][arm_key]["drowsiness"]
        pm = pooled["arms"][arm_key]["distraction"]
        if dm and pm:
            print(
                f"  {arm_key:<28} drowsiness macroF1={dm['macro_f1']:.3f} "
                f"yawnF1={dm['yawning_f1']:.3f} "
                f"drowsy_rec={dm['event_drowsy_recall']:.3f} "
                f"yawn_rec={dm['event_yawning_recall']:.3f} "
                f"FA={dm['event_false_alarm_rate']:.3f} | distraction "
                f"macroF1={pm['macro_f1']:.3f} event_rec={pm['event_recall']:.3f} "
                f"FA={pm['event_false_alarm_rate']:.3f}"
            )
    print("\nInner success criteria:")
    for item in criteria:
        print(f"  [{'PASS' if item['passed'] else 'FAIL'}] {item['name']}: {item['value']}")
    print(f"Overall: {'PASS' if success['passed'] else 'FAIL'}")

    if args.dry_run:
        print("Dry run: selection/config files not written.")
        return

    # Config document preserves the rule threshold sections from the loaded file.
    document = json.loads(Path(args.config).read_text(encoding="utf-8"))
    write_selection_outputs(
        fold_results, pooled, success, document, apply=args.apply,
        accept_failed_checks=args.accept_failed_checks,
    )
    # Store full selection detail (excluding non-serialisable raw arrays).
    detail = {
        "status": "passed" if success["passed"] else "failed_inner_criteria",
        "success": success,
        "selected_arm": selected_arm,
        "pooled_arms": pooled["arms"],
        "gate_diagnostics": pooled["gate_diagnostics"],
    }
    (RGH_DIR / "selection_detail.json").write_text(
        json.dumps(detail, indent=2, default=float) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
