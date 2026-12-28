"""Outer DMD evaluation of the frozen reliability-gated hybrid (RGH).

Reads the frozen RGH config written by ``src/rgh_select.py`` and evaluates
every reported system once on the outer-test folds:

1. CNN-only with its current deployed decoder (committed out-of-fold records);
2. Rule-only: the live rule system, as reported for the rule-based branch;
3. Previous hard-override hybrid (archived outer report, reference only);
4. Ungated calibrated probability average (matched temporal decoder);
5. The final RGH on the live rule system, and the previous RGH;
6. RGH ablations (no history, no agreement, no rule validity mask, no
   multiscale features).

No parameter, threshold or decoder is fitted here: all models and inner-tuned
decoders come from the frozen config.  Outputs are written to
``deep-learning-model/experiments/hybrid/eval/``.

Run from the repository root with the rule-based environment::

    .\\venv\\Scripts\\python.exe src\\rgh_eval.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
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

import dual_metrics  # noqa: E402
import rgh_common as common  # noqa: E402
import rgh_select as rs  # noqa: E402
from hybrid import (  # noqa: E402
    DecoderParams,
    apply_decoder_offline,
    drowsiness_state_from_alarms,
    load_config,
)
from hybrid.rule_live import DROWSINESS_CONFIG as LIVE_STATE_CONFIG  # noqa: E402

FOLDS_PATH = common.FOLDS_PATH
FEATURES_DIR = common.FEATURES_DIR
EVAL_DIR = common.EVAL_DIR
DROWSINESS_RECORDS = (
    DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "results"
    / "drowsiness_realtime" / "records.csv"
)
DROWSINESS_PER_FOLD = (
    DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "results"
    / "drowsiness_realtime" / "per_fold.csv"
)
DROWSINESS_RULE_PER_FOLD = LIVE_STATE_CONFIG.parent / "per_fold.csv"
LIVE_STATE_VARIANT = "rule_enriched_no_blink"
DISTRACTION_PREDICTIONS = (
    DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "results"
    / "distraction_final" / "predictions.csv"
)
DISTRACTION_SUMMARY = (
    DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "results"
    / "distraction_final" / "summary.csv"
)
DISTRACTION_RULE_PREDICTIONS = (
    DEEP_ROOT / "outputs" / "rule_based_cv" / "distraction"
    / "head_pose_predictions.csv"
)
ARCHIVE_DIR = (
    THESIS_ROOT / "_archive" / "hybrid_override_previous" / "experiments_hybrid"
    / "eval"
)

ARM_LABELS = {
    "cnn_current": "CNN only (current decoder)",
    "rule_current": "Rule only (live rule system)",
    "hard_override_previous": "Previous hard-override hybrid (archived)",
    "cnn_matched": "CNN only (matched decoder)",
    "rule_matched": "Rule expert only (matched decoder)",
    "ungated_avg": "Ungated probability average",
    "rgh_logistic": "Logistic RGH",
    "rgh_no_history": "RGH no history features",
    "rgh_no_agreement": "RGH no agreement features",
    "rgh_no_validity": "RGH no rule validity mask",
    "rgh_no_multiscale": "RGH no multiscale features",
}
for _key, _label in rs.ARM_LABELS.items():
    ARM_LABELS.setdefault(_key, _label)
PROBABILITY_ARMS = (
    "cnn_matched", "rule_matched", "ungated_avg", "rgh_logistic",
    "rgh_no_history", "rgh_no_agreement", "rgh_no_validity",
    "rgh_no_multiscale",
) + tuple(rs.CANDIDATE_ARMS)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fields is None:
        fields = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: ("" if isinstance(row.get(key), float) and not math.isfinite(row[key])
                      else row.get(key))
                for key in fields
            })


def fmt(value: object, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(number):
        return "-"
    return f"{number:.{digits}f}"


def mean_sd(rows: Sequence[dict], field: str) -> str:
    values = [float(row[field]) for row in rows
              if row.get(field) not in ("", None)
              and math.isfinite(float(row[field]))]
    if not values:
        return "-"
    if len(values) == 1:
        return f"{values[0]:.3f} +/- 0.000"
    array = np.asarray(values, dtype=np.float64)
    return f"{array.mean():.3f} +/- {array.std(ddof=1):.3f}"


def _distraction_visibility_map(manifest_rows: list[dict]) -> dict[tuple[str, int], bool]:
    """Global distraction visibility (face found + valid pose) per manifest row."""
    rule_path = FEATURES_DIR / "distraction_rule.npz"
    if not rule_path.is_file():
        return {}
    rule = np.load(rule_path)
    names = [str(name) for name in rule["feature_names"]]
    if "pose_valid" not in names:
        return {}
    pose_valid = np.asarray(rule["values"], dtype=np.float64)[
        :, names.index("pose_valid")
    ]
    row_ids = np.asarray(rule["row_ids"], dtype=np.int64)
    output: dict[tuple[str, int], bool] = {}
    for position, row_id in enumerate(row_ids):
        row = manifest_rows[int(row_id)]
        face = bool(int(float(row.get("face_found", 1) or 0)))
        value = float(pose_valid[position]) if np.isfinite(pose_valid[position]) else 0.0
        output[(str(row["session"]), int(row["frame_index"]))] = bool(
            face and value >= 0.5
        )
    return output


def _distraction_visibility(
    rows: Sequence[dict], visibility_map: Mapping[tuple[str, int], bool]
) -> list[bool]:
    output = []
    for row in rows:
        key = (str(row["session"]), int(row["frame_index"]))
        if key in visibility_map:
            output.append(bool(visibility_map[key]))
        else:
            output.append(bool(int(float(row.get("face_found", 1) or 0))))
    return output


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------


def _test_state_rows(
    manifest_rows: list[dict], folds: dict, fold: int
) -> tuple[dict[str, rs.HeadData], list[dict], list[dict]]:
    heads = rs.load_state_fold_heads(
        manifest_rows, fold, folds, None, keep_splits=(2,)
    )
    drowsy = heads["drowsy"]
    yawn = heads["yawning"]
    if not np.array_equal(drowsy.row_ids, yawn.row_ids):
        raise SystemExit(f"fold {fold}: drowsy/yawning test row mismatch")
    return heads, drowsy.rows, drowsy.drivers


def _test_distraction_rows(
    manifest_rows: list[dict], aux: dict, fold: int
) -> rs.HeadData:
    return rs.load_distraction_fold_data(
        manifest_rows, aux, fold, keep_splits=(2,)
    )


# ---------------------------------------------------------------------------
# Committed CNN-only current-decoder test metrics
# ---------------------------------------------------------------------------


def current_cnn_drowsiness(
    manifest_rows: list[dict], folds: dict, fold: int,
    heads: dict[str, rs.HeadData],
) -> dict:
    drowsy = heads["drowsy"]
    lookup: dict[tuple[str, str, int], str] = {}
    with DROWSINESS_RECORDS.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("protocol") != "gated_ewma_raw_drowsy_z_yawning_f1_fpr05":
                continue
            if int(raw["fold"]) != int(fold):
                continue
            lookup[(raw["driver"], raw["session"], int(raw["frame_index"]))] = raw["state_pred"]
    rows = []
    states = []
    for index, row in enumerate(drowsy.rows):
        truth = common.true_state(row)
        if not truth:
            continue
        key = (str(row["driver"]), str(row["session"]), int(row["frame_index"]))
        if key not in lookup:
            raise SystemExit(f"fold {fold}: missing CNN drowsiness record for {key}")
        rows.append(row)
        states.append(lookup[key])
    return {
        "rows": rows,
        "states": states,
        "metrics": common.drowsiness_frame_event_metrics(
            rows, states, include_visible=True
        ),
    }


def current_rule_drowsiness(
    fold: int, heads: dict[str, rs.HeadData],
) -> dict:
    """The live rule system's drowsiness branch on the test rows."""
    live = json.loads(LIVE_STATE_CONFIG.read_text(encoding="utf-8"))[
        "drowsiness"]["folds"][str(fold)]
    alarms = {}
    for head, data in heads.items():
        expert = live[head]["rule_expert"]
        p_rule = common.apply_rule_expert_numpy(
            expert, _subset_rule_matrix(data, expert)
        )
        alarms[head] = apply_decoder_offline(
            np.where(data.rule_valid, p_rule, 0.0),
            data.sessions, data.frame_indices,
            DecoderParams.from_dict(live[head]["decoder"]),
        )
    rows = []
    states = []
    for index, row in enumerate(heads["drowsy"].rows):
        if not common.true_state(row):
            continue
        rows.append(row)
        states.append(drowsiness_state_from_alarms(
            bool(alarms["drowsy"][index]), bool(alarms["yawning"][index])
        ))
    return {"rows": rows, "states": states,
            "metrics": common.drowsiness_frame_event_metrics(
                rows, states, include_visible=True
            )}


def current_cnn_distraction(
    manifest_rows: list[dict], aux: dict, fold: int, data: rs.HeadData,
    visibility: Sequence[bool] | None = None,
) -> dict:
    lookup: dict[tuple[str, int], tuple[float, float]] = {}
    with DISTRACTION_PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("variant") != "F6_gated_ebsqrt":
                continue
            if int(raw["seed"]) != 42:
                continue
            if raw.get("split") != "test" or int(raw["fold"]) != int(fold):
                continue
            lookup[(raw["session"], int(raw["frame_index"]))] = (
                float(raw["p_smooth"]), float(raw["threshold_scoped_event_fa30"])
            )
    prediction = []
    for row in data.rows:
        key = (str(row["session"]), int(row["frame_index"]))
        if key not in lookup:
            raise SystemExit(f"fold {fold}: missing CNN distraction test row {key}")
        p_smooth, threshold = lookup[key]
        prediction.append(bool(p_smooth >= threshold))
    return {
        "prediction": np.asarray(prediction, dtype=bool),
        "metrics": common.distraction_metrics_from_arrays(
            data.rows, prediction, aux,
            visibility=visibility, include_visible=True,
        ),
    }


def current_rule_distraction(
    aux: dict, data: rs.HeadData, visibility: Sequence[bool] | None = None,
) -> dict:
    """The rule system's distraction branch as reported (head pose only)."""
    prediction = np.asarray(data.reported_rule, dtype=bool)
    return {
        "prediction": prediction,
        "metrics": common.distraction_metrics_from_arrays(
            data.rows, prediction, aux,
            visibility=visibility, include_visible=True,
        ),
    }


def archived_dual_metrics(
    manifest_rows: list[dict], aux: dict
) -> dict:
    """Full/visible scores for the archived hard-override hybrid (reference)."""
    output: dict = {}
    lookup = {
        (str(row["driver"]), str(row["session"]), int(row["frame_index"])): row
        for row in manifest_rows
    }
    drowsy_path = ARCHIVE_DIR / "drowsiness_predictions.csv"
    if drowsy_path.is_file():
        rows = []
        states = []
        for raw in read_csv(drowsy_path):
            truth = raw.get("state_true", "")
            if truth not in ("alert", "drowsy", "yawning"):
                continue
            key = (
                str(raw["driver"]), str(raw["session"]),
                int(raw["frame_index"]),
            )
            row = lookup.get(key)
            if row is None:
                continue
            rows.append(row)
            states.append(str(raw.get("hybrid_state", "alert")))
        if rows:
            drowsiness = dual_metrics.drowsiness_dual_metrics(rows, states)
            output["drowsiness"] = drowsiness
    dist_path = ARCHIVE_DIR / "distraction_predictions.csv"
    if dist_path.is_file() and manifest_rows:
        vis_map = _distraction_visibility_map(manifest_rows)
        rows = []
        preds = []
        for raw in read_csv(dist_path):
            key = (
                str(raw["driver"]), str(raw["session"]),
                int(raw["frame_index"]),
            )
            row = lookup.get(key)
            if row is None:
                continue
            rows.append(row)
            preds.append(bool(int(float(raw.get("hybrid_pred", 0) or 0))))
        if rows:
            output["distraction"] = common.distraction_metrics_from_arrays(
                rows, preds, aux,
                visibility=_distraction_visibility(rows, vis_map),
                include_visible=True,
            )
    return output


def archived_hard_override() -> dict:
    output = {}
    drowsy_path = ARCHIVE_DIR / "drowsiness_pooled.csv"
    dist_path = ARCHIVE_DIR / "distraction_pooled.csv"
    if drowsy_path.is_file():
        rows = read_csv(drowsy_path)
        match = [row for row in rows if row.get("method") == "hybrid"]
        if match:
            output["drowsiness"] = {key: float(value) for key, value in match[0].items()
                                    if value not in ("", None) and key not in ("task", "method")}
    if dist_path.is_file():
        rows = read_csv(dist_path)
        match = [row for row in rows if row.get("method") == "hybrid"]
        if match:
            output["distraction"] = {key: float(value) for key, value in match[0].items()
                                     if value not in ("", None) and key not in ("task", "method")}
    return output


# ---------------------------------------------------------------------------
# Frozen RGH arm inference on test rows
# ---------------------------------------------------------------------------


def _subset_rule_matrix(
    data: rs.HeadData, model: Mapping[str, object]
) -> np.ndarray:
    names = [str(name) for name in model["features"]]
    lookup = {name: index for index, name in enumerate(data.rule_names)}
    cols = [lookup[name] for name in names]
    return data.rule_values[:, cols]


def _arm_head_outputs(
    head: str,
    data: rs.HeadData,
    cnn_base: Mapping[str, np.ndarray],
    primary_gate_features: Mapping[str, np.ndarray] | None,
    primary_p_rule: np.ndarray,
    primary_p_cnn: np.ndarray,
    primary_rule_valid: np.ndarray,
    arm: str,
    fold_doc: Mapping[str, object],
) -> dict:
    if arm == "cnn_matched":
        return {"p_final": primary_p_cnn, "gate": np.ones(len(data.rows)),
                "p_rule": primary_p_rule, "p_cnn": primary_p_cnn,
                "rule_valid": primary_rule_valid}
    if arm == "rule_matched":
        return {
            "p_final": np.where(primary_rule_valid, primary_p_rule, 0.0),
            "gate": np.zeros(len(data.rows)),
            "p_rule": primary_p_rule, "p_cnn": primary_p_cnn,
            "rule_valid": primary_rule_valid,
        }
    if arm == "ungated_avg":
        return {
            "p_final": np.where(
                primary_rule_valid,
                0.5 * (primary_p_cnn + primary_p_rule),
                primary_p_cnn,
            ),
            "gate": np.full(len(data.rows), 0.5),
            "p_rule": primary_p_rule, "p_cnn": primary_p_cnn,
            "rule_valid": primary_rule_valid,
        }
    arms_doc = fold_doc.get("arms", {})
    if arm not in arms_doc:
        raise SystemExit(f"frozen config missing arm {arm!r}")
    model_bundle = arms_doc[arm][head]
    rule_model = model_bundle["rule_expert"]
    cnn_model = model_bundle["cnn_calibration"]
    gate_model = model_bundle["gate"]
    X = _subset_rule_matrix(data, rule_model)
    p_rule = common.apply_rule_expert_numpy(rule_model, X)
    p_cnn = common.apply_cnn_calibration_numpy(cnn_model, data.score)
    if (
        primary_gate_features is not None
        and np.max(np.abs(p_rule - primary_p_rule)) < 1e-12
    ):
        gate_features = primary_gate_features
    else:
        gate_features = rs.build_gate_features(
            data, cnn_base, p_cnn=p_cnn, p_rule=p_rule,
            rule_valid=primary_rule_valid,
        )
    g, _, p_final = common.gate_arrays_from_model(
        gate_model, gate_features, p_cnn=p_cnn, p_rule=p_rule,
        rule_valid=primary_rule_valid,
    )
    return {"p_final": p_final, "gate": g, "p_rule": p_rule, "p_cnn": p_cnn,
            "rule_valid": primary_rule_valid}


def evaluate_frozen_arms(
    manifest_rows: list[dict], aux: dict, folds: dict, document: dict
) -> dict:
    fold_ids = sorted(int(key) for key in folds["folds"])
    per_fold_rows = {"drowsiness": [], "distraction": []}
    pooled_rows = {"drowsiness": defaultdict(list), "distraction": defaultdict(list)}
    gate_rows: list[dict] = []
    calibration_rows: list[dict] = []
    primary_predictions_drowsy: list[dict] = []
    primary_predictions_dist: list[dict] = []
    rule_predictions_dist: dict[tuple[str, int], int] = {}
    error_audit = {"drowsiness": {"fixed": 0, "introduced": 0,
                                  "rule_errors_removed": 0,
                                  "fixed_rule_valid": 0, "fixed_rule_fire": 0,
                                  "fixed_gate_lt": 0},
                   "distraction": {"fixed": 0, "introduced": 0,
                                   "rule_errors_removed": 0,
                                   "fixed_rule_valid": 0, "fixed_rule_fire": 0,
                                   "fixed_gate_lt": 0}}
    rgh_doc = document["rgh"]["folds"]
    dist_vis_map = _distraction_visibility_map(manifest_rows)
    selected_arms = set()

    for fold in fold_ids:
        heads, state_rows, state_drivers = _test_state_rows(
            manifest_rows, folds, fold
        )
        drowsy_data = heads["drowsy"]
        yawn_data = heads["yawning"]
        dist_data = _test_distraction_rows(manifest_rows, aux, fold)
        dist_vis = _distraction_visibility(dist_data.rows, dist_vis_map)
        fold_doc = rgh_doc[str(fold)]
        arm_decoders = fold_doc.get("arm_decoders", {})
        selected_arm = str(fold_doc.get("selected_arm", "rgh_logistic"))
        selected_arms.add(selected_arm)
        fused_yawning_arms = set(fold_doc.get("fused_yawning_arms", ()))
        yawn_cnn_alarms_all = np.asarray(
            yawn_data.score >= yawn_data.threshold, dtype=bool
        )

        # Current-decoder baselines.
        cnn_drowsy = current_cnn_drowsiness(manifest_rows, folds, fold, heads)
        rule_drowsy = current_rule_drowsiness(fold, heads)
        cnn_dist = current_cnn_distraction(
            manifest_rows, aux, fold, dist_data, visibility=dist_vis
        )
        rule_dist = current_rule_distraction(aux, dist_data, visibility=dist_vis)
        for row, alarm in zip(dist_data.rows, rule_dist["prediction"]):
            rule_predictions_dist[
                (str(row["session"]), int(row["frame_index"]))
            ] = int(alarm)
        per_fold_rows["drowsiness"].append({
            "fold": fold, "arm": "cnn_current", **cnn_drowsy["metrics"],
        })
        per_fold_rows["drowsiness"].append({
            "fold": fold, "arm": "rule_current", **rule_drowsy["metrics"],
        })
        per_fold_rows["distraction"].append({
            "fold": fold, "arm": "cnn_current", **cnn_dist["metrics"],
        })
        per_fold_rows["distraction"].append({
            "fold": fold, "arm": "rule_current", **rule_dist["metrics"],
        })
        pooled_rows["drowsiness"]["cnn_current"].extend(zip(cnn_drowsy["rows"], cnn_drowsy["states"]))
        pooled_rows["drowsiness"]["rule_current"].extend(zip(rule_drowsy["rows"], rule_drowsy["states"]))
        pooled_rows["distraction"]["cnn_current"].extend(zip(dist_data.rows, cnn_dist["prediction"]))
        pooled_rows["distraction"]["rule_current"].extend(zip(dist_data.rows, rule_dist["prediction"]))

        # Build CNN base features and primary model probabilities for all test rows.
        state_cnn_base = {
            head: rs.build_cnn_base_features(heads[head])
            for head in ("drowsy", "yawning")
        }
        dist_cnn_base = rs.build_cnn_base_features(dist_data)
        primary_arm_models = fold_doc.get("arms", {}).get(selected_arm)
        if primary_arm_models is None:
            primary_arm_models = fold_doc.get("heads", {})
        primary_state = {}
        for head in ("drowsy", "yawning"):
            data = heads[head]
            model_bundle = primary_arm_models[head]
            X = _subset_rule_matrix(data, model_bundle["rule_expert"])
            p_rule = common.apply_rule_expert_numpy(model_bundle["rule_expert"], X)
            p_cnn = common.apply_cnn_calibration_numpy(
                model_bundle["cnn_calibration"], data.score
            )
            gate_feats = rs.build_gate_features(
                data, state_cnn_base[head], p_cnn=p_cnn, p_rule=p_rule,
                rule_valid=data.rule_valid,
            )
            primary_state[head] = {
                "p_rule": p_rule, "p_cnn": p_cnn,
                "gate_features": gate_feats,
            }
        dist_primary_bundle = primary_arm_models["distracted"]
        dist_X = _subset_rule_matrix(dist_data, dist_primary_bundle["rule_expert"])
        dist_p_rule = common.apply_rule_expert_numpy(
            dist_primary_bundle["rule_expert"], dist_X
        )
        dist_p_cnn = common.apply_cnn_calibration_numpy(
            dist_primary_bundle["cnn_calibration"], dist_data.score
        )
        dist_gate_feats = rs.build_gate_features(
            dist_data, dist_cnn_base, p_cnn=dist_p_cnn, p_rule=dist_p_rule,
            rule_valid=dist_data.rule_valid,
        )
        primary_state_dist = {
            "p_rule": dist_p_rule, "p_cnn": dist_p_cnn,
            "gate_features": dist_gate_feats,
        }

        # Scored state-row indices for metric evaluation.
        scored_indices = np.asarray([
            index for index, row in enumerate(state_rows)
            if common.true_state(row) != ""
        ], dtype=np.int64)
        scored_rows = [state_rows[int(i)] for i in scored_indices]
        scored_drivers = [state_drivers[int(i)] for i in scored_indices]
        scored_sessions = [drowsy_data.sessions[int(i)] for i in scored_indices]
        scored_frames = [int(drowsy_data.frame_indices[int(i)]) for i in scored_indices]
        state_all_sessions = drowsy_data.sessions
        state_all_frames = drowsy_data.frame_indices
        cnn_state_by_key = {
            (str(row["driver"]), str(row["session"]), int(row["frame_index"])): state
            for row, state in zip(cnn_drowsy["rows"], cnn_drowsy["states"])
        }
        rule_state_by_key = {
            (str(row["driver"]), str(row["session"]), int(row["frame_index"])): state
            for row, state in zip(rule_drowsy["rows"], rule_drowsy["states"])
        }
        primary_outputs = None
        primary_dist_output = None
        primary_scored_states = None
        primary_dist_alarms = None

        # Evaluate probability arms.
        for arm in PROBABILITY_ARMS:
            if arm not in arm_decoders:
                continue
            # Drowsiness/yawning heads.
            outputs = {}
            for head in ("drowsy", "yawning"):
                data = heads[head]
                primary = primary_state[head]
                outputs[head] = _arm_head_outputs(
                    head, data, state_cnn_base[head],
                    primary["gate_features"], primary["p_rule"], primary["p_cnn"],
                    data.rule_valid, arm, fold_doc,
                )
            decoders = arm_decoders[arm]
            drowsy_params = DecoderParams.from_dict(decoders["drowsy"])
            yawn_params = DecoderParams.from_dict(decoders["yawning"])
            # Decode on all state test rows per session, then evaluate scored rows.
            drowsy_alarms = apply_decoder_offline(
                outputs["drowsy"]["p_final"], state_all_sessions,
                state_all_frames, drowsy_params,
            )
            if arm in fused_yawning_arms:
                yawn_alarms = apply_decoder_offline(
                    outputs["yawning"]["p_final"], state_all_sessions,
                    state_all_frames, yawn_params,
                )
            else:
                yawn_alarms = yawn_cnn_alarms_all
            states_all = [
                "yawning" if yawn_alarms[i] else (
                    "drowsy" if drowsy_alarms[i] else "alert"
                )
                for i in range(len(state_rows))
            ]
            scored_states = [states_all[int(i)] for i in scored_indices]
            drowsy_metrics = common.drowsiness_frame_event_metrics(
                scored_rows, scored_states, include_visible=True
            )
            per_fold_rows["drowsiness"].append({
                "fold": fold, "arm": arm, **drowsy_metrics,
            })
            pooled_rows["drowsiness"][arm].extend(zip(scored_rows, scored_states))

            # Distraction head.
            dist_output = _arm_head_outputs(
                "distracted", dist_data, dist_cnn_base,
                primary_state_dist["gate_features"],
                primary_state_dist["p_rule"], primary_state_dist["p_cnn"],
                dist_data.rule_valid, arm, fold_doc,
            )
            dist_params = DecoderParams.from_dict(decoders["distracted"])
            dist_alarms = apply_decoder_offline(
                dist_output["p_final"], dist_data.sessions,
                dist_data.frame_indices, dist_params,
            )
            dist_metrics = common.distraction_metrics_from_arrays(
                dist_data.rows, dist_alarms, aux,
                visibility=dist_vis, include_visible=True,
            )
            per_fold_rows["distraction"].append({
                "fold": fold, "arm": arm, **dist_metrics,
            })
            pooled_rows["distraction"][arm].extend(
                zip(dist_data.rows, dist_alarms)
            )

            if arm == selected_arm:
                primary_outputs = outputs
                primary_dist_output = dist_output
                primary_scored_states = scored_states
                primary_dist_alarms = dist_alarms
                # Gate diagnostics, calibration, error audit and prediction logs.
                for head in ("drowsy", "yawning"):
                    data = heads[head]
                    out = outputs[head]
                    gates = out["gate"]
                    valid = out["rule_valid"]
                    mask = data.task_mask
                    labels = data.labels
                    for category, flag in (
                        ("all", np.ones(len(gates), dtype=bool)),
                        ("rule_valid", valid),
                        ("rule_invalid", ~valid),
                        ("true_positive", labels == 1.0),
                        ("true_negative", labels == 0.0),
                    ):
                        sel = mask & flag
                        if sel.any():
                            gate_rows.append({
                                "task": "drowsiness", "head": head,
                                "fold": fold, "category": category,
                                "n": int(sel.sum()),
                                "gate_mean": float(np.mean(gates[sel])),
                                "gate_std": float(np.std(gates[sel])),
                                "gate_p10": float(np.percentile(gates[sel], 10)),
                                "gate_p50": float(np.percentile(gates[sel], 50)),
                                "gate_p90": float(np.percentile(gates[sel], 90)),
                            })
                # Distraction gate diagnostics.
                gates = dist_output["gate"]
                valid = dist_output["rule_valid"]
                mask = dist_data.task_mask
                labels = dist_data.labels
                for category, flag in (
                    ("all", np.ones(len(gates), dtype=bool)),
                    ("rule_valid", valid),
                    ("rule_invalid", ~valid),
                    ("true_positive", labels == 1.0),
                    ("true_negative", labels == 0.0),
                ):
                    sel = mask & flag
                    if sel.any():
                        gate_rows.append({
                            "task": "distraction", "head": "distracted",
                            "fold": fold, "category": category,
                            "n": int(sel.sum()),
                            "gate_mean": float(np.mean(gates[sel])),
                            "gate_std": float(np.std(gates[sel])),
                            "gate_p10": float(np.percentile(gates[sel], 10)),
                            "gate_p50": float(np.percentile(gates[sel], 50)),
                            "gate_p90": float(np.percentile(gates[sel], 90)),
                        })
                # Prediction logs (scored rows for drowsiness, all rows distraction).
                gate_drowsy = outputs["drowsy"]["gate"]
                gate_yawning = outputs["yawning"]["gate"]
                dist_gate_out = dist_output["gate"]
                drowsy_vis = dual_metrics.drowsiness_visibility(scored_rows)
                for pos, row_idx in enumerate(scored_indices):
                    row = state_rows[int(row_idx)]
                    key = (str(row["driver"]), str(row["session"]),
                           int(row["frame_index"]))
                    primary_predictions_drowsy.append({
                        "fold": fold, "driver": row["driver"],
                        "session": row["session"],
                        "frame_index": int(row["frame_index"]),
                        "timestamp": float(row["timestamp"]),
                        "visible": int(drowsy_vis[pos]),
                        "no_face": int(not drowsy_vis[pos]),
                        "state_true": common.true_state(row),
                        "state_pred": scored_states[pos],
                        "cnn_state_current": cnn_state_by_key.get(key, ""),
                        "p_cnn_drowsy": float(outputs["drowsy"]["p_cnn"][row_idx]),
                        "p_rule_drowsy": float(outputs["drowsy"]["p_rule"][row_idx]),
                        "gate_drowsy": float(gate_drowsy[row_idx]),
                        "p_final_drowsy": float(outputs["drowsy"]["p_final"][row_idx]),
                        "p_cnn_yawning": float(outputs["yawning"]["p_cnn"][row_idx]),
                        "p_rule_yawning": float(outputs["yawning"]["p_rule"][row_idx]),
                        "gate_yawning": float(gate_yawning[row_idx]),
                        "p_final_yawning": float(outputs["yawning"]["p_final"][row_idx]),
                        "drowsy_alarm": int(drowsy_alarms[int(row_idx)]),
                        "yawning_alarm": int(yawn_alarms[int(row_idx)]),
                    })
                dist_rule_names = {
                    str(name): index
                    for index, name in enumerate(dist_data.rule_names)
                }
                def rule_value(name: str, i: int) -> float:
                    idx = dist_rule_names.get(name)
                    if idx is None:
                        return float("nan")
                    value = float(dist_data.rule_values[i, idx])
                    return value if np.isfinite(value) else float("nan")
                for i, row in enumerate(dist_data.rows):
                    primary_predictions_dist.append({
                        "fold": fold, "driver": row["driver"],
                        "session": row["session"],
                        "frame_index": int(row["frame_index"]),
                        "timestamp": float(row["timestamp"]),
                        "y_distracted": int(row["y_distracted"]),
                        "m_scorable": int(aux[(row["session"], int(row["frame_index"]))]["m_scorable"]),
                        "y_unobservable": int(aux[(row["session"], int(row["frame_index"]))]["y_unobservable"]),
                        "visible": int(dist_vis[i]),
                        "no_face": int(not dist_vis[i]),
                        "yaw_center": rule_value("yaw_center", i),
                        "pitch_center": rule_value("pitch_center", i),
                        "yaw_scale": rule_value("yaw_scale", i),
                        "pitch_scale": rule_value("pitch_scale", i),
                        "calibration_ready": rule_value("calibration_ready", i),
                        "calibration_progress": rule_value("calibration_progress", i),
                        "yaw_rel": rule_value("yaw_rel_calibrated", i),
                        "pitch_rel": rule_value("pitch_rel_calibrated", i),
                        "p_cnn": float(dist_output["p_cnn"][i]),
                        "p_rule": float(dist_output["p_rule"][i]),
                        "gate": float(dist_gate_out[i]),
                        "p_final": float(dist_output["p_final"][i]),
                        "alarm": int(dist_alarms[i]),
                    })

        # Calibration (primary RGH vs matched CNN) on test rows.
        for head in ("drowsy", "yawning"):
            data = heads[head]
            out = primary_state[head]
            # Recompute primary p_final/gate for calibration and audit.
            g, _, p_final = common.gate_arrays_from_model(
                (fold_doc["arms"][selected_arm][head]["gate"]
                 if selected_arm in fold_doc.get("arms", {})
                 else fold_doc["heads"][head]["gate"]),
                out["gate_features"],
                p_cnn=out["p_cnn"], p_rule=out["p_rule"],
                rule_valid=data.rule_valid,
            )
            sel = data.task_mask
            y = data.labels[sel]
            p_r = p_final[sel]
            p_c = out["p_cnn"][sel]
            calibration_rows.append({
                "task": "drowsiness", "head": head, "fold": fold,
                "n": int(sel.sum()),
                "brier_rgh": float(np.mean((p_r - y) ** 2)),
                "brier_cnn": float(np.mean((p_c - y) ** 2)),
                "ece_rgh": _ece(y, p_r),
                "ece_cnn": _ece(y, p_c),
            })
        # Distraction primary calibration.
        d_primary_gate = (
            fold_doc["arms"][selected_arm]["distracted"]["gate"]
            if selected_arm in fold_doc.get("arms", {})
            else fold_doc["heads"]["distracted"]["gate"]
        )
        _, _, dist_p_final = common.gate_arrays_from_model(
            d_primary_gate, dist_gate_feats, p_cnn=dist_p_cnn,
            p_rule=dist_p_rule, rule_valid=dist_data.rule_valid,
        )
        keep = np.asarray([
            aux[(row["session"], int(row["frame_index"]))]["m_scorable"] == 1
            for row in dist_data.rows
        ], dtype=bool)
        # Same frames as the frame metrics.
        y = np.asarray([int(row["y_distracted"]) for row in dist_data.rows])[keep]
        calibration_rows.append({
            "task": "distraction", "head": "distracted", "fold": fold,
            "n": int(keep.sum()),
            "brier_rgh": float(np.mean((dist_p_final[keep] - y) ** 2)),
            "brier_cnn": float(np.mean((dist_p_cnn[keep] - y) ** 2)),
            "ece_rgh": _ece(y, dist_p_final[keep]),
            "ece_cnn": _ece(y, dist_p_cnn[keep]),
        })

        # Frame-level error audit primary RGH vs current-decoder CNN.
        rgh_state_by_key = {
            (str(row["driver"]), str(row["session"]), int(row["frame_index"])): state
            for row, state in zip(scored_rows, primary_scored_states)
        }
        drowsy_gate_by_key = {}
        drowsy_rule_valid_by_key = {}
        drowsy_p_rule_by_key = {}
        if primary_outputs is not None:
            for row_idx, row in enumerate(state_rows):
                drowsy_gate_by_key[(
                    str(row["driver"]), str(row["session"]), int(row["frame_index"])
                )] = (
                    float(primary_outputs["drowsy"]["gate"][row_idx]),
                    bool(drowsy_data.rule_valid[row_idx]),
                    float(primary_outputs["drowsy"]["p_rule"][row_idx]),
                )
        for row in scored_rows:
            key = (str(row["driver"]), str(row["session"]), int(row["frame_index"]))
            truth = common.true_state(row)
            cnn_ok = cnn_state_by_key.get(key) == truth
            rgh_ok = rgh_state_by_key.get(key) == truth
            if rgh_ok and not cnn_ok:
                error_audit["drowsiness"]["fixed"] += 1
                gate_i, valid, p_rule_i = drowsy_gate_by_key.get(key, (1.0, False, 0.0))
                rule_fire = valid and p_rule_i >= 0.5
                error_audit["drowsiness"]["fixed_rule_valid"] += int(valid)
                error_audit["drowsiness"]["fixed_rule_fire"] += int(rule_fire)
                error_audit["drowsiness"]["fixed_gate_lt"] += int(gate_i < 0.5)
            if rgh_ok and rule_state_by_key.get(key) != truth:
                error_audit["drowsiness"]["rule_errors_removed"] += 1
            if cnn_ok and not rgh_ok:
                error_audit["drowsiness"]["introduced"] += 1
        # Distraction frame audit on scored frames.
        cnn_pred_dist = cnn_dist["prediction"]
        rgh_alarms_dist = primary_dist_alarms
        if rgh_alarms_dist is None:
            rgh_alarms_dist = apply_decoder_offline(
                dist_p_final, dist_data.sessions, dist_data.frame_indices,
                DecoderParams.from_dict(
                    arm_decoders.get(selected_arm, arm_decoders["rgh_logistic"])
                    ["distracted"]
                ),
            )
        for i, row in enumerate(dist_data.rows):
            aux_row = aux[(row["session"], int(row["frame_index"]))]
            if aux_row["m_scorable"] != 1:
                continue
            truth = bool(int(row["y_distracted"]))
            cnn_ok = bool(cnn_pred_dist[i]) == truth
            rgh_ok = bool(rgh_alarms_dist[i]) == truth
            if rgh_ok and not cnn_ok:
                error_audit["distraction"]["fixed"] += 1
                valid = bool(primary_dist_output["rule_valid"][i])
                gate_i = float(primary_dist_output["gate"][i])
                rule_fire = valid and float(primary_dist_output["p_rule"][i]) >= 0.5
                error_audit["distraction"]["fixed_rule_valid"] += int(valid)
                error_audit["distraction"]["fixed_rule_fire"] += int(rule_fire)
                error_audit["distraction"]["fixed_gate_lt"] += int(gate_i < 0.5)
            if rgh_ok and bool(rule_dist["prediction"][i]) != truth:
                error_audit["distraction"]["rule_errors_removed"] += 1
            if cnn_ok and not rgh_ok:
                error_audit["distraction"]["introduced"] += 1

    # Pooled metrics per arm.
    pooled_metrics = {"drowsiness": {}, "distraction": {}}
    all_arms = (
        "cnn_current", "rule_current", "cnn_matched", "rule_matched",
        "ungated_avg", "rgh_logistic", "rgh_no_history", "rgh_no_agreement",
        "rgh_no_validity", "rgh_no_multiscale",
    ) + tuple(rs.CANDIDATE_ARMS)
    for arm in all_arms:
        if pooled_rows["drowsiness"].get(arm):
            items = pooled_rows["drowsiness"][arm]
            rows = [item[0] for item in items]
            states = [item[1] for item in items]
            pooled_metrics["drowsiness"][arm] = common.drowsiness_frame_event_metrics(
                rows, states, include_visible=True
            )
        if pooled_rows["distraction"].get(arm):
            items = pooled_rows["distraction"][arm]
            rows = [item[0] for item in items]
            preds = [item[1] for item in items]
            pooled_metrics["distraction"][arm] = common.distraction_metrics_from_arrays(
                rows, preds, aux,
                visibility=_distraction_visibility(rows, dist_vis_map),
                include_visible=True,
            )
    return {
        "per_fold": per_fold_rows,
        "pooled": pooled_metrics,
        "gate_diagnostics": gate_rows,
        "calibration": calibration_rows,
        "error_audit": error_audit,
        "primary_predictions_drowsy": primary_predictions_drowsy,
        "primary_predictions_dist": primary_predictions_dist,
        "rule_predictions_dist": rule_predictions_dist,
        "selected_arm": (
            sorted(selected_arms)[0] if len(selected_arms) == 1
            else str(document.get("rgh", {}).get("selected_arm", "rgh_logistic"))
        ),
    }


def _ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    if len(y) == 0:
        return float("nan")
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        lo, hi = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if mask.any():
            total += abs(float(y[mask].mean()) - float(p[mask].mean())) * float(mask.mean())
    return total


# ---------------------------------------------------------------------------
# Sanity checks / reporting
# ---------------------------------------------------------------------------


def sanity_checks(result: dict) -> list[dict]:
    checks: list[dict] = []
    # CNN drowsiness current vs committed per-fold summary.
    if DROWSINESS_PER_FOLD.is_file():
        expected = {
            int(row["fold"]): row for row in read_csv(DROWSINESS_PER_FOLD)
            if row.get("protocol") == "gated_ewma_raw_drowsy_z_yawning_f1_fpr05"
        }
        actual = {
            int(row["fold"]): row for row in result["per_fold"]["drowsiness"]
            if row["arm"] == "cnn_current"
        }
        for field in ("accuracy", "macro_f1", "drowsy_recall", "yawning_f1", "fpr_any"):
            diffs = [abs(float(actual[f][field]) - float(expected[f][field]))
                     for f in expected if f in actual]
            checks.append({
                "check": f"drowsiness CNN current per-fold {field}",
                "compared": len(diffs),
                "max_abs_diff": max(diffs) if diffs else None,
                "passed": bool(diffs and max(diffs) <= 1e-6),
            })
    if DROWSINESS_RULE_PER_FOLD.is_file():
        expected = {
            int(row["fold"]): row for row in read_csv(DROWSINESS_RULE_PER_FOLD)
            if row.get("task") == "drowsiness"
            and row.get("variant") == LIVE_STATE_VARIANT
            and row.get("split") == "outer"
        }
        actual = {
            int(row["fold"]): row for row in result["per_fold"]["drowsiness"]
            if row["arm"] == "rule_current"
        }
        for field in ("accuracy", "macro_f1", "fpr_any", "drowsy_recall", "yawning_f1"):
            diffs = [abs(float(actual[f][field]) - float(expected[f][field]))
                     for f in expected if f in actual]
            checks.append({
                "check": f"drowsiness live rules per-fold {field}",
                "compared": len(diffs),
                "max_abs_diff": max(diffs) if diffs else None,
                "passed": bool(diffs and max(diffs) <= 1e-6),
            })
    if DISTRACTION_SUMMARY.is_file():
        expected = {}
        for row in read_csv(DISTRACTION_SUMMARY):
            if (int(row["seed"]) == 42
                    and row.get("operating_point") == "scoped_event_fa30"
                    and row.get("threshold_scope") == "nested"):
                expected[int(row["fold"])] = row
        actual = {
            int(row["fold"]): row for row in result["per_fold"]["distraction"]
            if row["arm"] == "cnn_current"
        }
        mapping = {
            "frame_macro_f1": "macro_f1", "frame_recall": "recall",
            "frame_fpr": "fpr", "event_event_recall": "event_recall",
            "event_within_1s": "event_within_1s",
            "event_false_alarm_rate": "event_false_alarm_rate",
        }
        for expected_key, actual_key in mapping.items():
            diffs = [abs(float(actual[f][actual_key]) - float(expected[f][expected_key]))
                     for f in expected if f in actual]
            checks.append({
                "check": f"distraction CNN current per-fold {actual_key}",
                "compared": len(diffs),
                "max_abs_diff": max(diffs) if diffs else None,
                "passed": bool(diffs and max(diffs) <= 1e-6),
            })
    if DISTRACTION_RULE_PREDICTIONS.is_file():
        expected = {
            (row["session"], int(row["frame_index"])): int(row["state_pred"])
            for row in read_csv(DISTRACTION_RULE_PREDICTIONS)
        }
        actual = result["rule_predictions_dist"]
        shared = set(expected) & set(actual)
        wrong = sum(expected[key] != actual[key] for key in shared)
        checks.append({
            "check": "distraction live rules per-row predictions",
            "compared": len(shared),
            "max_abs_diff": wrong,
            "passed": bool(shared and not wrong and len(expected) == len(actual)),
        })
    return checks


def efficiency_summary(document: dict) -> dict:
    heads = ["drowsy", "yawning", "distracted"]
    per_head = {}
    for head in heads:
        fold_doc = document["rgh"]["folds"]["1"]
        bundle = fold_doc.get("heads", {}).get(head)
        if bundle is None:
            bundle = fold_doc["arms"]["rgh_logistic"][head]
        rule = bundle["rule_expert"]
        gate = bundle["gate"]
        per_head[head] = {
            "rule_expert_weights": len(rule["weights"]),
            "gate_weights": len(gate["weights"]),
            "rule_expert_parameters": len(rule["weights"]) + len(rule["mean"]) + len(rule["scale"]) + 2,
            "gate_parameters": len(gate["weights"]) + len(gate["mean"]) + len(gate["scale"]) + 5,
            "decoder_parameters": 4,
        }
    # Pure-Python inference microbenchmark of rule expert + gate + decoder.
    from hybrid.rgh import RGHHeadConfig, RGHHeadRunner
    fold_doc = document["rgh"]["folds"]["1"]
    head_doc = fold_doc.get("heads", {}).get("distracted")
    if head_doc is None:
        head_doc = fold_doc["arms"]["rgh_logistic"]["distracted"]
    head_config = RGHHeadConfig.from_dict("distracted", head_doc)
    runner = RGHHeadRunner(head_config)
    rule_features = {name: 0.0 for name in head_config.rule_expert.features}
    t0 = time.perf_counter()
    n = 2000
    for index in range(n):
        runner.step(
            index * 0.333,
            raw_prob=0.3, smooth_prob=0.3, score=0.3, threshold=0.59,
            rule_features=rule_features,
            has_eye=True, has_mouth=True, has_face=True,
            view_gates=(0.55, 0.22, 0.23),
        )
    elapsed = time.perf_counter() - t0
    return {
        "per_head": per_head,
        "total_parameters_fold1": {
            "rule_experts": sum(v["rule_expert_parameters"] for v in per_head.values()),
            "gates": sum(v["gate_parameters"] for v in per_head.values()),
            "decoders": sum(v["decoder_parameters"] for v in per_head.values()),
            "all_three_heads": sum(
                v["rule_expert_parameters"] + v["gate_parameters"] + v["decoder_parameters"]
                for v in per_head.values()
            ),
        },
        "decision_layer_latency": {
            "samples": n,
            "total_seconds": elapsed,
            "mean_us_per_sample": elapsed / n * 1e6,
            "note": "rule expert + gate + fusion + decoder only; excludes CNN and feature extraction",
        },
    }


def write_summary(
    path: Path,
    result: dict,
    checks: list[dict],
    efficiency: dict,
    archived: dict,
) -> None:
    drowsy_pooled = result["pooled"]["drowsiness"]
    dist_pooled = result["pooled"]["distraction"]
    lines = [
        "# Reliability-gated hybrid (RGH) evaluation on DMD",
        "",
        "The RGH treats the CNN and the live rule system as two calibrated experts.",
        "Their log-odds are combined into `p_final`, with a logistic reliability",
        "gate for drowsy and yawning and one fixed CNN weight per fold for",
        "distraction; when the rule expert is invalid the calibrated CNN decides",
        "alone. A causal temporal decoder",
        "(trailing smoothing, hysteresis, minimum sustained run) produces the final",
        "alarms and drowsiness state precedence (yawning > drowsy > alert). All",
        "models, calibrations and decoders were fitted on training and",
        "inner-validation drivers only (`experiments/hybrid/selection.md`) and",
        "frozen before this outer evaluation.",
        "",
        "Alarm = 3 samples in a row (drowsy) or 2 (yawning, distraction) at 3 fps, counted from the confirming sample; ground-truth",
        "events and alert episodes >= 0.8 s. Distraction counts events with at",
        "least one visible frame, mixed events included (776/813 events). The CNN-only (current decoder) and rule-only",
        "rows reproduce the reported results of those systems (see sanity checks).",
        "",
    ]
    selected_arm = result.get("selected_arm", "rgh_logistic")
    lines += [
        f"Frozen model configuration: `{selected_arm}` "
        f"({ARM_LABELS.get(selected_arm, selected_arm)}). All three heads "
        "(drowsy, yawning, distracted) fuse a Platt-calibrated CNN and a causal "
        "rule expert and use causal temporal decoders. Drowsy and yawning have a "
        "logistic reliability gate and event-F1 operating points; distraction has "
        "a fixed weight and finds the most events with no more false alarms, on the "
        "non-test drivers, than the CNN at the fixed threshold 0.59 (the reported "
        "CNN has its own threshold per fold and raises fewer). The drowsy and "
        "yawning rule experts are those of the live rule system; the distraction "
        "expert also sees its head-pose cues and uses head pose only. "
        "Outer DMD has been inspected in development, so external confirmation "
        "is desirable.",
        "",
    ]
    lines += [
        "## Drowsiness (pooled outer test, 13 drivers)",
        "",
        "| System | Frame macro-F1 | Accuracy | Drowsy recall | Yawning F1 | Alert FPR | Drowsy event recall | Yawn event recall | Event FA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordered_arms = [
        "cnn_current", "rule_current", "rgh_live", "rgh_enriched",
        "ungated_avg", "rgh_logistic", "cnn_matched", "rule_matched", "rgh_no_history", "rgh_no_agreement",
        "rgh_no_validity", "rgh_no_multiscale",
    ]
    for arm in list(drowsy_pooled) + list(dist_pooled):
        if arm not in ordered_arms:
            ordered_arms.append(arm)
    for arm in ordered_arms:
        m = drowsy_pooled.get(arm, {})
        if not m:
            continue
        lines.append(
            f"| {ARM_LABELS.get(arm, arm)} | {fmt(m.get('macro_f1'))} | "
            f"{fmt(m.get('accuracy'))} | {fmt(m.get('drowsy_recall'))} | "
            f"{fmt(m.get('yawning_f1'))} | {fmt(m.get('fpr_any'))} | "
            f"{fmt(m.get('event_drowsy_recall'))} | "
            f"{fmt(m.get('event_yawning_recall'))} | "
            f"{fmt(m.get('event_false_alarm_rate'))} |"
        )
    if "drowsiness" in archived:
        m = archived["drowsiness"]
        lines.append(
            f"| {ARM_LABELS['hard_override_previous']} | {fmt(m.get('macro_f1'))} | "
            f"{fmt(m.get('accuracy'))} | {fmt(m.get('drowsy_recall'))} | "
            f"{fmt(m.get('yawning_f1'))} | {fmt(m.get('fpr_any'))} | "
            f"{fmt(m.get('event_drowsy_recall'))} | "
            f"{fmt(m.get('event_yawning_recall'))} | "
            f"{fmt(m.get('event_false_alarm_rate'))} |"
        )
    lines += [
        "",
        "Drowsiness per-fold means +/- sample SD (n=5):",
        "",
        "| System | Frame macro-F1 | Drowsy recall | Yawning F1 | Alert FPR | Drowsy event recall | Yawn event recall | Event FA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ordered_arms:
        rows = [row for row in result["per_fold"]["drowsiness"] if row["arm"] == arm]
        if not rows:
            continue
        cells = [
            mean_sd(rows, key) for key in (
                "macro_f1", "drowsy_recall", "yawning_f1", "fpr_any",
                "event_drowsy_recall", "event_yawning_recall",
                "event_false_alarm_rate",
            )
        ]
        lines.append(f"| {ARM_LABELS.get(arm, arm)} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Distraction (pooled outer test, 14 drivers, 776/813 scoped events)",
        "",
        "| System | Frame macro-F1 | Frame recall | Frame FPR | Event recall | Within 1 s | Coverage >=50% | Event FA | FA/min |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ordered_arms:
        m = dist_pooled.get(arm, {})
        if not m:
            continue
        lines.append(
            f"| {ARM_LABELS.get(arm, arm)} | {fmt(m.get('macro_f1'))} | "
            f"{fmt(m.get('recall'))} | {fmt(m.get('fpr'))} | "
            f"{fmt(m.get('event_recall'))} | {fmt(m.get('event_within_1s'))} | "
            f"{fmt(m.get('event_coverage_50'))} | "
            f"{fmt(m.get('event_false_alarm_rate'))} | "
            f"{fmt(m.get('event_false_alarms_per_min'))} |"
        )
    if "distraction" in archived:
        # Rescored on the same events; the archived table left mixed events out.
        m = result.get("archived_dual", {}).get("distraction") or archived["distraction"]
        lines.append(
            f"| {ARM_LABELS['hard_override_previous']} | {fmt(m.get('macro_f1'))} | "
            f"{fmt(m.get('recall'))} | {fmt(m.get('fpr'))} | "
            f"{fmt(m.get('event_recall'))} | {fmt(m.get('event_within_1s'))} | "
            f"{fmt(m.get('event_coverage_50'))} | "
            f"{fmt(m.get('event_false_alarm_rate'))} | "
            f"{fmt(m.get('event_false_alarms_per_min'))} |"
        )
    lines += [
        "",
        "Distraction per-fold means +/- sample SD (n=5):",
        "",
        "| System | Frame macro-F1 | Frame FPR | Event recall | Within 1 s | Event FA |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ordered_arms:
        rows = [row for row in result["per_fold"]["distraction"] if row["arm"] == arm]
        if not rows:
            continue
        cells = [
            mean_sd(rows, key)
            for key in ("macro_f1", "fpr", "event_recall", "event_within_1s",
                        "event_false_alarm_rate")
        ]
        lines.append(f"| {ARM_LABELS.get(arm, arm)} | " + " | ".join(cells) + " |")

    # No-face-aware full vs visible-only scores and missed-due-to-not-seen counts.
    dual_pooled = {"drowsiness": dict(drowsy_pooled), "distraction": dict(dist_pooled)}
    archived_dual = result.get("archived_dual", {})
    for task in ("drowsiness", "distraction"):
        if archived_dual.get(task):
            dual_pooled[task]["hard_override_previous"] = archived_dual[task]
    if any(
        "events_unseen" in metrics
        for task in dual_pooled.values()
        for metrics in task.values()
    ):
        lines += [
            "",
            "## Full vs visible-only score and missed-due-to-not-seen accounting (outer, pooled)",
            "",
            "Visibility (causal, per evaluation frame): distraction = face_found and "
            "valid pose; drowsiness = face_found and finite EAR/MAR. The full score keeps "
            "the existing evaluation denominator; the visible-only score drops no-face "
            "frames and excludes scoped events with zero visible frames. It is a "
            "secondary diagnostic; the primary selection criterion is unchanged.",
        ]
        for task, title in (("drowsiness", "Drowsiness"), ("distraction", "Distraction")):
            lines += [
                "",
                f"### {title}",
                "",
                "| System | Frames visible/total | Events visible/scoped | Unseen events | Unseen detected (full) | Missed due to not seen | Missed/seen | Delta full-visible recall | Visible macro-F1 | Visible event recall | Visible event FA | No-face fallback FAs |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for arm in ordered_arms + ["hard_override_previous"]:
                m = dual_pooled[task].get(arm, {})
                if not m or "events_unseen" not in m:
                    continue
                if task == "drowsiness":
                    visible_recall = m.get("visible_event_drowsy_recall")
                    visible_fa = m.get("visible_event_false_alarm_rate")
                    delta = m.get("full_vs_visible_drowsy_recall_delta")
                else:
                    visible_recall = m.get("visible_event_recall")
                    visible_fa = m.get("visible_event_false_alarm_rate")
                    delta = m.get("full_vs_visible_recall_delta")
                lines.append(
                    f"| {ARM_LABELS.get(arm, arm)} | "
                    f"{m.get('frames_visible', 0)}/{m.get('frames_total', 0)} | "
                    f"{m.get('events_with_visible_frames', 0)}/"
                    f"{m.get('events_total_scoped', 0)} | "
                    f"{m.get('events_unseen', 0)} | "
                    f"{m.get('events_unseen_detected_full', 0)} | "
                    f"{m.get('events_missed_due_to_not_seen', 0)} | "
                    f"{fmt(m.get('missed_due_to_not_seen_rate'))} | "
                    f"{fmt(delta)} | {fmt(m.get('visible_macro_f1'))} | "
                    f"{fmt(visible_recall)} | {fmt(visible_fa)} | "
                    f"{m.get('no_face_fallback_false_alarms', 0)} |"
                )

    # Gate diagnostics pooled over folds.
    lines += [
        "",
        "## Gate-weight diagnostics (outer test rows, pooled over folds)",
        "",
        "| Task | Head | Category | N | Mean g | SD | p10 | p50 | p90 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in result["gate_diagnostics"]:
        grouped[(row["task"], row["head"], row["category"])].append(row)
    for (task, head, category), rows in sorted(grouped.items()):
        n = sum(int(r["n"]) for r in rows)
        weights = np.asarray([int(r["n"]) for r in rows], dtype=np.float64)
        means = np.asarray([float(r["gate_mean"]) for r in rows])
        mean = float(np.sum(weights * means) / max(weights.sum(), 1.0))
        lines.append(
            f"| {task} | {head} | {category} | {n} | {mean:.3f} | - | - | - | - |"
        )
    lines += [
        "",
        "## Calibration (outer test rows, pooled over folds)",
        "",
        "| Task | Head | N | Brier RGH | Brier CNN | ECE RGH | ECE CNN |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    grouped_cal: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in result["calibration"]:
        grouped_cal[(row["task"], row["head"])].append(row)
    for (task, head), rows in sorted(grouped_cal.items()):
        n = sum(int(r["n"]) for r in rows)
        def weighted(key: str) -> float:
            total = sum(int(r["n"]) for r in rows)
            return sum(int(r["n"]) * float(r[key]) for r in rows) / max(total, 1)
        lines.append(
            f"| {task} | {head} | {n} | {weighted('brier_rgh'):.3f} | "
            f"{weighted('brier_cnn'):.3f} | {weighted('ece_rgh'):.3f} | "
            f"{weighted('ece_cnn'):.3f} |"
        )
    audit = result["error_audit"]
    lines += [
        "",
        "## Frame-level error audit (primary RGH vs current-decoder CNN)",
        "",
        "| Task | CNN errors fixed | Errors introduced | Net fixed | Rule errors removed | Fixed rows rule valid | Fixed rows rule firing | Fixed rows gate < 0.5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task, stats in audit.items():
        fixed = int(stats["fixed"])
        introduced = int(stats["introduced"])
        lines.append(
            f"| {task} | {fixed} | {introduced} | {fixed - introduced} | "
            f"{stats.get('rule_errors_removed', 0)} | "
            f"{stats['fixed_rule_valid']} | {stats['fixed_rule_fire']} | "
            f"{stats['fixed_gate_lt']} |"
        )
    lines += [
        "",
        "## Efficiency (three small fusion heads, fold 1)",
        "",
        "| Component | Parameter count |",
        "|---|---:|",
    ]
    totals = efficiency["total_parameters_fold1"]
    lines += [
        f"| Rule experts | {totals['rule_experts']} |",
        f"| Reliability gates | {totals['gates']} |",
        f"| Temporal decoders | {totals['decoders']} |",
        f"| Total (3 heads) | {totals['all_three_heads']} |",
        "",
        f"Decision-layer latency (rule expert + gate + fusion + decoder, excluding CNN): "
        f"{efficiency['decision_layer_latency']['mean_us_per_sample']:.1f} us/sample.",
        "",
        "## Sanity checks against the reported CNN and rule results",
        "",
        "| Check | Compared | Max abs diff | Passed |",
        "|---|---:|---:|---|",
    ]
    for check in checks:
        diff = check.get("max_abs_diff")
        lines.append(
            f"| {check['check']} | {check.get('compared', 0)} | "
            f"{'-' if diff is None else f'{diff:.3g}'} | "
            f"{'yes' if check['passed'] else 'NO'} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=common.CONFIG_PATH)
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if not config.rgh_folds:
        raise SystemExit(
            "frozen RGH config has no rgh folds; run src/rgh_select.py --apply only "
            "after inner success criteria pass"
        )
    document = json.loads(Path(args.config).read_text(encoding="utf-8"))
    manifest_rows = common.load_manifest()
    aux = common.load_aux()
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    result = evaluate_frozen_arms(manifest_rows, aux, folds, document)
    checks = sanity_checks(result)
    efficiency = efficiency_summary(document)
    archived = archived_hard_override()
    result["archived_dual"] = archived_dual_metrics(manifest_rows, aux)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    dual_rows = []
    for task, key in (("drowsiness", "drowsiness"), ("distraction", "distraction")):
        for arm, metrics in result["pooled"][key].items():
            dual_rows.append(dual_metrics.dual_table_row(
                task, arm, {"label": ARM_LABELS.get(arm, arm), **metrics}
            ))
        archived_metrics = result["archived_dual"].get(key)
        if archived_metrics:
            dual_rows.append(dual_metrics.dual_table_row(
                task, "hard_override_previous", {
                    "label": ARM_LABELS.get(
                        "hard_override_previous", "hard_override_previous"
                    ),
                    **archived_metrics,
                }
            ))
    write_csv(out_dir / "dual_metrics.csv", dual_rows)
    write_csv(out_dir / "drowsiness_per_fold.csv", result["per_fold"]["drowsiness"])
    write_csv(out_dir / "distraction_per_fold.csv", result["per_fold"]["distraction"])
    drowsy_pooled_rows = [
        {"system": arm, **metrics}
        for arm, metrics in result["pooled"]["drowsiness"].items()
    ]
    dist_pooled_rows = [
        {"system": arm, **metrics}
        for arm, metrics in result["pooled"]["distraction"].items()
    ]
    write_csv(out_dir / "drowsiness_pooled.csv", drowsy_pooled_rows)
    write_csv(out_dir / "distraction_pooled.csv", dist_pooled_rows)
    write_csv(out_dir / "gate_weight_analysis.csv", result["gate_diagnostics"])
    write_csv(out_dir / "calibration.csv", result["calibration"])
    audit_rows = []
    for task, stats in result["error_audit"].items():
        audit_rows.append({"task": task, **stats})
    write_csv(out_dir / "error_audit.csv", audit_rows)
    if result["primary_predictions_drowsy"]:
        write_csv(out_dir / "rgh_predictions_drowsiness.csv",
                  result["primary_predictions_drowsy"])
    if result["primary_predictions_dist"]:
        write_csv(out_dir / "rgh_predictions_distraction.csv",
                  result["primary_predictions_dist"])
    (out_dir / "sanity_checks.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8"
    )
    (out_dir / "efficiency.json").write_text(
        json.dumps(efficiency, indent=2), encoding="utf-8"
    )
    write_summary(out_dir / "summary.md", result, checks, efficiency, archived)

    print(f"RGH DMD outer evaluation -> {out_dir}")
    print("Drowsiness pooled:")
    for arm, metrics in result["pooled"]["drowsiness"].items():
        print(
            f"  {arm:<18} macroF1={fmt(metrics.get('macro_f1'))} "
            f"drowsy_rec={fmt(metrics.get('event_drowsy_recall'))} "
            f"yawn_rec={fmt(metrics.get('event_yawning_recall'))} "
            f"FA={fmt(metrics.get('event_false_alarm_rate'))}"
        )
    print("Distraction pooled:")
    for arm, metrics in result["pooled"]["distraction"].items():
        print(
            f"  {arm:<18} macroF1={fmt(metrics.get('macro_f1'))} "
            f"event_rec={fmt(metrics.get('event_recall'))} "
            f"FA={fmt(metrics.get('event_false_alarm_rate'))}"
        )
    print("Sanity checks:")
    failed = 0
    for check in checks:
        print(
            f"  [{'ok' if check['passed'] else 'FAIL'}] {check['check']} "
            f"n={check.get('compared', 0)} max_diff={check.get('max_abs_diff')}"
        )
        failed += int(not check["passed"])
    if failed:
        print(f"WARNING: {failed} sanity check(s) failed")


if __name__ == "__main__":
    main()
