"""Rule-only evaluation of the enriched causal features (no CNN, no gate).

This is the standalone rule-based system counterpart to the RGH hybrid:
each head is a Platt-calibrated L2-logistic rule expert on causal native-rate
features, followed by a causal temporal decoder tuned on inner-validation
drivers only.  There is no CNN, reliability gate or log-odds fusion.

Variants:

* drowsiness / yawning: frozen ``v2`` rule features vs enriched features
  (timestamp PERCLOS, independent EAR/MAR validity, blink edge fixes), plus
  per-group enriched ablations;
* distraction: frozen ``v2`` rule features vs enriched features with and
  without the new iris/gaze group.

Outputs are written under
``deep-learning-model/experiments/rule_based_cv/rule_features/``.  The best
method per head is selected from inner validation only (``selection.md`` /
``selection.json``) and frozen with per-fold rule experts and decoders in
``selected_config.json``; outer folds are reported only after selection.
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
import rgh_select as rs  # noqa: E402
from hybrid import DecoderParams, apply_decoder_offline  # noqa: E402

OUT_DIR = DEEP_ROOT / "experiments" / "rule_based_cv" / "rule_features"

STATE_VARIANTS = {
    "rule_v2": {"feature_set": "v2", "drop_groups": ()},
    "rule_enriched": {"feature_set": "enriched", "drop_groups": ()},
    "rule_enriched_no_time_perclos": {
        "feature_set": "enriched", "drop_groups": ("drowsy_time_perclos",),
    },
    "rule_enriched_no_independent": {
        "feature_set": "enriched", "drop_groups": ("drowsy_independent",),
    },
    "rule_enriched_no_blink": {
        "feature_set": "enriched", "drop_groups": ("drowsy_blink",),
    },
}
DISTRACTION_VARIANTS = {
    "rule_v2": {
        "feature_set": "v2", "drop_groups": (),
        "weighting": "class_balanced",
    },
    "rule_enriched_no_gaze": {
        "feature_set": "enriched", "drop_groups": ("gaze",),
        "weighting": "class_balanced",
    },
    "rule_enriched": {
        "feature_set": "enriched", "drop_groups": (),
        "weighting": "class_balanced",
    },
    "rule_enriched_event_invsqrt": {
        "feature_set": "enriched", "drop_groups": (),
        "weighting": "event_invsqrt",
    },
}
# Decoder selection objectives for distraction.  The first keeps the original
# event-F1 objective; the others maximise inner frame macro-F1 subject to
# pre-declared inner frame FPR and event false-alarm budgets.
DISTRACTION_FPR_BUDGETS = {
    "event_f1": None,
    "fpr010": 0.10,
    "fpr010_efa030": 0.10,
    "fpr010_efa025": 0.10,
    "fpr0133": 0.133,
    "fpr0133_efa030": 0.133,
    "fpr015": 0.15,
    "fpr020": 0.20,
}
DISTRACTION_EVENT_FA_BUDGETS = {
    "event_f1": None,
    "fpr010": None,
    "fpr010_efa030": 0.30,
    "fpr010_efa025": 0.25,
    "fpr0133": None,
    "fpr0133_efa030": 0.30,
    "fpr015": None,
    "fpr020": None,
}
# Reference deterministic temporal rule frame FPR on the outer baseline.
# The selected solution maximises inner macro-F1 subject to the inner frame
# FPR not exceeding this reference budget (no event-FA constraint; stricter
# low-FPR decoder objectives remain reported in the trade-off table).
DISTRACTION_BASELINE_FPR = 0.133
SELECTION_FPR_BUDGET = DISTRACTION_BASELINE_FPR
SELECTION_EVENT_FA_BUDGET: float | None = None

STATE_METRIC_KEYS = (
    "accuracy", "macro_f1", "fpr_any", "drowsy_f1", "drowsy_precision",
    "drowsy_recall", "yawning_f1", "yawning_precision", "yawning_recall",
    "event_drowsy_recall", "event_drowsy_within_1s_rate",
    "event_yawning_recall", "event_yawning_within_1s_rate",
    "event_false_alarm_rate", "event_false_alarms_per_min",
)
DISTRACTION_METRIC_KEYS = (
    "accuracy", "macro_f1", "precision", "recall", "fpr", "scoped_events",
    "detected", "event_recall", "event_within_1s", "event_coverage_50",
    "false_alarms", "event_false_alarm_rate", "event_false_alarms_per_min",
    "median_lag",
)


def fit_rule_probabilities(
    data: rs.HeadData,
    *,
    feature_set: str,
    drop_groups: tuple[str, ...],
    weighting: str = "class_balanced",
) -> tuple[np.ndarray, dict]:
    """Fit train-only rule expert, calibrate on inner rows, score all rows."""
    cols = rs.rule_feature_keep_indices(
        data.rule_names,
        drop_multiscale=False,
        head=data.head,
        feature_set=feature_set,
        drop_groups=drop_groups,
    )
    feature_names = [str(data.rule_names[i]) for i in cols]
    X = data.rule_values[:, cols]
    train_idx = np.where((data.split == 0) & data.task_mask)[0]
    inner_idx = np.where((data.split == 1) & data.task_mask)[0]
    y_train = data.labels[train_idx]
    weights = rs.event_duration_balanced_weights(
        data, train_idx, y_train, weighting
    )
    model = rs.fit_logistic_l2(X[train_idx], y_train, weights, l2=rs.RULE_L2)
    mean = np.asarray(model["mean"], dtype=np.float64)
    scale = np.asarray(model["scale"], dtype=np.float64)
    weights = np.asarray(model["weights"], dtype=np.float64)
    bias = float(model["bias"])
    raw = common.standardize_matrix(X, mean, scale) @ weights + bias
    a, b = rs.fit_platt_1d(raw[inner_idx], data.labels[inner_idx])
    probabilities = common.sigmoid_np(a * raw + b)
    expert = {
        "features": feature_names,
        "mean": [float(v) for v in mean],
        "scale": [float(v) for v in scale],
        "weights": [float(v) for v in weights],
        "bias": float(bias),
        "platt_a": float(a),
        "platt_b": float(b),
        "l2": float(rs.RULE_L2),
        "feature_set": feature_set,
        "drop_groups": list(drop_groups),
        "weighting": weighting,
        "validity_feature": data.rule_validity_feature,
    }
    return probabilities, expert


def _scored_subset(
    rows: list[dict], indices: np.ndarray
) -> tuple[np.ndarray, list[dict]]:
    local = [
        position for position, row_index in enumerate(indices)
        if common.true_state(rows[int(row_index)]) != ""
    ]
    scored_rows = [rows[int(indices[position])] for position in local]
    return np.asarray(local, dtype=np.int64), scored_rows


def tune_yawning_decoder(
    rows: list[dict],
    sessions: list[str],
    frames: list[int],
    p_yawning: np.ndarray,
    scored_local: np.ndarray,
) -> DecoderParams:
    scored_rows = [rows[int(i)] for i in scored_local]
    best = None
    for params in rs.DECODER_GRID:
        alarms = apply_decoder_offline(p_yawning, sessions, frames, params)
        scored_states = [
            "yawning" if bool(alarms[int(i)]) else "alert"
            for i in scored_local
        ]
        metrics = common.drowsiness_frame_event_metrics(scored_rows, scored_states)
        key = (
            rs.yawn_event_f1(metrics),
            metrics["macro_f1"],
            metrics["event_yawning_recall"],
            -metrics["event_yawning_false_alarm_rate"],
        )
        if best is None or key > best[0]:
            best = (key, params)
    assert best is not None
    return best[1]


def tune_drowsy_decoder(
    rows: list[dict],
    sessions: list[str],
    frames: list[int],
    p_drowsy: np.ndarray,
    yawn_alarms_all: np.ndarray,
    scored_local: np.ndarray,
) -> DecoderParams:
    scored_rows = [rows[int(i)] for i in scored_local]
    best = None
    for params in rs.DECODER_GRID:
        drowsy_alarms = apply_decoder_offline(p_drowsy, sessions, frames, params)
        scored_states = [
            "yawning" if bool(yawn_alarms_all[int(i)]) else (
                "drowsy" if bool(drowsy_alarms[int(i)]) else "alert"
            )
            for i in scored_local
        ]
        metrics = common.drowsiness_frame_event_metrics(scored_rows, scored_states)
        key = (
            rs.drowsy_event_f1(metrics),
            metrics["macro_f1"],
            metrics["event_drowsy_recall"],
            -metrics["event_false_alarm_rate"],
        )
        if best is None or key > best[0]:
            best = (key, params)
    assert best is not None
    return best[1]


def tune_distraction_decoders(
    rows: list[dict],
    sessions: list[str],
    frames: list[int],
    p_values: np.ndarray,
    *,
    aux: dict,
    budgets: dict[str, float | None],
    event_fa_budgets: dict[str, float | None] | None = None,
) -> dict[str, dict]:
    """Evaluate the decoder grid once and select each objective's best decoder."""
    if event_fa_budgets is None:
        event_fa_budgets = {name: None for name in budgets}
    best: dict[str, tuple | None] = {name: None for name in budgets}
    for params in rs.DECODER_GRID:
        alarms = np.asarray(
            apply_decoder_offline(p_values, sessions, frames, params), dtype=np.int8
        )
        metrics = common.distraction_metrics_from_arrays(rows, alarms, aux)
        event_key = (
            rs.distraction_event_f1(metrics),
            metrics["macro_f1"],
            metrics["event_recall"],
            -metrics["event_false_alarm_rate"],
        )
        if best["event_f1"] is None or event_key > best["event_f1"][0]:
            best["event_f1"] = (event_key, params, metrics, alarms)
        for name, budget in budgets.items():
            if budget is None:
                continue
            if float(metrics["fpr"]) > float(budget) + 1e-12:
                continue
            efa_budget = event_fa_budgets.get(name)
            if efa_budget is not None and (
                float(metrics["event_false_alarm_rate"]) > float(efa_budget) + 1e-12
            ):
                continue
            key = (
                metrics["macro_f1"],
                metrics["event_recall"],
                -metrics["event_false_alarm_rate"],
                -metrics["fpr"],
                metrics["event_within_1s"],
            )
            if best[name] is None or key > best[name][0]:
                best[name] = (key, params, metrics, alarms)
    output = {}
    for name in budgets:
        entry = best[name]
        if entry is None:
            # No feasible candidate under this budget: fall back to event F1
            # selection but mark it as a budget miss.
            entry = best["event_f1"]
        fpr_budget = budgets[name]
        efa_budget = event_fa_budgets.get(name)
        feasible = (
            fpr_budget is None
            or float(entry[2]["fpr"]) <= float(fpr_budget) + 1e-12
        ) and (
            efa_budget is None
            or float(entry[2]["event_false_alarm_rate"]) <= float(efa_budget) + 1e-12
        )
        output[name] = {
            "params": entry[1],
            "inner_metrics": entry[2],
            "inner_alarms": entry[3],
            "feasible": bool(feasible),
        }
    return output


def state_states_from_alarms(
    rows: list[dict],
    drowsy_alarms: np.ndarray,
    yawn_alarms: np.ndarray,
) -> list[str]:
    return [
        "yawning" if bool(yawn_alarms[i]) else (
            "drowsy" if bool(drowsy_alarms[i]) else "alert"
        )
        for i in range(len(rows))
    ]


def _state_rows_pack(
    rows: list[dict], sessions: list[str], frames: list[int], indices: np.ndarray
) -> tuple[list[dict], list[str], list[int]]:
    return (
        [rows[int(i)] for i in indices],
        [sessions[int(i)] for i in indices],
        [int(frames[int(i)]) for i in indices],
    )


def _pick_metrics(metrics: dict, keys: tuple[str, ...]) -> dict:
    return {
        key: float(metrics[key])
        for key in keys
        if key in metrics and metrics[key] is not None
    }


def _fmt(value: object, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(number):
        return "-"
    return f"{number:.{digits}f}"


def select_from_inner(
    pooled_results: dict,
    fpr_pooled_results: dict,
) -> dict:
    """Pick the best rule-only method per head using inner validation only."""
    state_key = {
        variant: (
            float(pooled_results["drowsiness"][variant]["inner"]["macro_f1"]),
            float(pooled_results["drowsiness"][variant]["inner"]["event_drowsy_recall"]),
            float(pooled_results["drowsiness"][variant]["inner"]["event_yawning_recall"]),
            -float(pooled_results["drowsiness"][variant]["inner"]["event_false_alarm_rate"]),
            -float(pooled_results["drowsiness"][variant]["inner"]["fpr_any"]),
        )
        for variant in STATE_VARIANTS
    }
    state_variant = max(state_key, key=lambda name: state_key[name])

    dist_candidates = []
    for variant in DISTRACTION_VARIANTS:
        for objective in DISTRACTION_FPR_BUDGETS:
            metrics = fpr_pooled_results[variant][objective]["inner"]
            if float(metrics["fpr"]) > SELECTION_FPR_BUDGET + 1e-12:
                continue
            if (
                SELECTION_EVENT_FA_BUDGET is not None
                and float(metrics["event_false_alarm_rate"])
                > SELECTION_EVENT_FA_BUDGET + 1e-12
            ):
                continue
            key = (
                float(metrics["macro_f1"]),
                float(metrics["event_recall"]),
                -float(metrics["event_false_alarm_rate"]),
                -float(metrics["fpr"]),
                float(metrics["event_within_1s"]),
            )
            dist_candidates.append((key, variant, objective))
    if not dist_candidates:
        raise SystemExit(
            "no distraction method satisfies the inner FPR/event-FA budgets"
        )
    _, dist_variant, dist_objective = max(dist_candidates, key=lambda item: item[0])
    return {
        "drowsiness": {
            "variant": state_variant,
            "selection_key": list(state_key[state_variant]),
            "spec": STATE_VARIANTS[state_variant],
        },
        "distraction": {
            "variant": dist_variant,
            "objective": dist_objective,
            "selection_key": list(max(dist_candidates, key=lambda item: item[0])[0]),
            "spec": DISTRACTION_VARIANTS[dist_variant],
        },
    }


# The whole script compares and picks rule variants, so it keeps the scoring
# they were picked with.
@selection_scoring()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-folds", default="1,2,3,4,5")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    only_folds = [int(v) for v in args.only_folds.split(",") if v.strip()]

    started_all = time.time()
    manifest = common.load_manifest()
    aux = common.load_aux()
    folds = json.loads(common.FOLDS_PATH.read_text(encoding="utf-8"))
    chosen = rs.unique_inner_drivers(folds)

    pooled_inner = {
        variant: {"rows_states": defaultdict(list), "rows_pred": defaultdict(list)}
        for variant in set(STATE_VARIANTS) | set(DISTRACTION_VARIANTS)
    }
    pooled_outer = {
        variant: {"rows_states": defaultdict(list), "rows_pred": defaultdict(list)}
        for variant in set(STATE_VARIANTS) | set(DISTRACTION_VARIANTS)
    }
    fpr_pooled = {
        variant: {
            objective: {"inner": [], "outer": []}
            for objective in DISTRACTION_FPR_BUDGETS
        }
        for variant in DISTRACTION_VARIANTS
    }
    per_fold_records = []
    fold_artifacts = {
        "drowsiness": {variant: {} for variant in STATE_VARIANTS},
        "distraction": {
            variant: {objective: {} for objective in DISTRACTION_FPR_BUDGETS}
            for variant in DISTRACTION_VARIANTS
        },
    }

    for fold in only_folds:
        fold_started = time.time()
        print(f"\n=== Rule-only feature eval fold {fold} ===", flush=True)
        state_heads = rs.load_state_fold_heads(
            manifest, fold, folds, None, keep_splits=(0, 1, 2)
        )
        dist_data = rs.load_distraction_fold_data(
            manifest, aux, fold, keep_splits=(0, 1, 2)
        )
        drowsy_data = state_heads["drowsy"]
        yawn_data = state_heads["yawning"]

        # ---------------- state heads (drowsy + yawning) ----------------
        state_inner_idx = np.where(drowsy_data.split == 1)[0]
        state_outer_idx = np.where(drowsy_data.split == 2)[0]
        inner_scored_local, inner_scored_rows = _scored_subset(
            drowsy_data.rows, state_inner_idx
        )
        outer_scored_local, outer_scored_rows = _scored_subset(
            drowsy_data.rows, state_outer_idx
        )
        inner_rows_all, inner_sessions_all, inner_frames_all = _state_rows_pack(
            drowsy_data.rows, drowsy_data.sessions,
            drowsy_data.frame_indices.tolist(), state_inner_idx,
        )
        outer_rows_all, outer_sessions_all, outer_frames_all = _state_rows_pack(
            drowsy_data.rows, drowsy_data.sessions,
            drowsy_data.frame_indices.tolist(), state_outer_idx,
        )
        drowsy_inner_drivers = np.asarray(
            [str(drowsy_data.drivers[int(i)]) for i in state_inner_idx],
            dtype=object,
        )
        outer_drivers = [str(drowsy_data.drivers[int(i)]) for i in state_outer_idx]

        for variant, spec in STATE_VARIANTS.items():
            p_drowsy_all, drowsy_expert = fit_rule_probabilities(
                drowsy_data,
                feature_set=spec["feature_set"],
                drop_groups=spec["drop_groups"],
            )
            p_yawn_all, yawn_expert = fit_rule_probabilities(
                yawn_data,
                feature_set=spec["feature_set"],
                drop_groups=spec["drop_groups"],
            )
            # Rule invalid => no rule alarm.
            p_drowsy_all = np.where(drowsy_data.rule_valid, p_drowsy_all, 0.0)
            p_yawn_all = np.where(yawn_data.rule_valid, p_yawn_all, 0.0)
            p_drowsy_inner = p_drowsy_all[state_inner_idx]
            p_yawn_inner = p_yawn_all[state_inner_idx]
            p_drowsy_outer = p_drowsy_all[state_outer_idx]
            p_yawn_outer = p_yawn_all[state_outer_idx]

            yawn_params = tune_yawning_decoder(
                inner_rows_all, inner_sessions_all, inner_frames_all,
                p_yawn_inner, inner_scored_local,
            )
            yawn_alarms_inner_all = apply_decoder_offline(
                p_yawn_inner, inner_sessions_all, inner_frames_all, yawn_params
            )
            drowsy_params = tune_drowsy_decoder(
                inner_rows_all, inner_sessions_all, inner_frames_all,
                p_drowsy_inner, yawn_alarms_inner_all, inner_scored_local,
            )
            fold_artifacts["drowsiness"][variant][str(fold)] = {
                "drowsy": {
                    "rule_expert": drowsy_expert,
                    "decoder": drowsy_params.to_dict(),
                },
                "yawning": {
                    "rule_expert": yawn_expert,
                    "decoder": yawn_params.to_dict(),
                },
            }
            drowsy_inner_alarms = apply_decoder_offline(
                p_drowsy_inner, inner_sessions_all, inner_frames_all, drowsy_params
            )
            inner_states_all = state_states_from_alarms(
                inner_rows_all, drowsy_inner_alarms, yawn_alarms_inner_all
            )
            inner_scored_states = [
                inner_states_all[int(i)] for i in inner_scored_local
            ]
            inner_metrics = common.drowsiness_frame_event_metrics(
                inner_scored_rows, inner_scored_states
            )
            inner_drivers = [
                str(inner_rows_all[int(i)]["driver"]) for i in inner_scored_local
            ]
            for row, state, driver in zip(
                inner_scored_rows, inner_scored_states, inner_drivers
            ):
                if chosen.get(str(driver)) == fold:
                    pooled_inner[variant]["rows_states"]["state"].append((row, state))

            outer_yawn_alarms = apply_decoder_offline(
                p_yawn_outer, outer_sessions_all, outer_frames_all, yawn_params
            )
            outer_drowsy_alarms = apply_decoder_offline(
                p_drowsy_outer, outer_sessions_all, outer_frames_all, drowsy_params
            )
            outer_states_all = state_states_from_alarms(
                outer_rows_all, outer_drowsy_alarms, outer_yawn_alarms
            )
            outer_scored_states = [
                outer_states_all[int(i)] for i in outer_scored_local
            ]
            outer_metrics = common.drowsiness_frame_event_metrics(
                outer_scored_rows, outer_scored_states
            )
            for row, state in zip(outer_scored_rows, outer_scored_states):
                pooled_outer[variant]["rows_states"]["state"].append((row, state))
            per_fold_records.append({
                "task": "drowsiness", "variant": variant, "fold": fold,
                "split": "inner", **{
                    key: float(inner_metrics[key])
                    for key in STATE_METRIC_KEYS if key in inner_metrics
                },
            })
            per_fold_records.append({
                "task": "drowsiness", "variant": variant, "fold": fold,
                "split": "outer", **{
                    key: float(outer_metrics[key])
                    for key in STATE_METRIC_KEYS if key in outer_metrics
                },
            })
            print(
                f"  drowsiness {variant}: inner macroF1={_fmt(inner_metrics['macro_f1'])} "
                f"drowsyRec={_fmt(inner_metrics['event_drowsy_recall'])} "
                f"yawnRec={_fmt(inner_metrics['event_yawning_recall'])} "
                f"FA={_fmt(inner_metrics['event_false_alarm_rate'])} | "
                f"outer macroF1={_fmt(outer_metrics['macro_f1'])} "
                f"drowsyRec={_fmt(outer_metrics['event_drowsy_recall'])} "
                f"yawnRec={_fmt(outer_metrics['event_yawning_recall'])} "
                f"FA={_fmt(outer_metrics['event_false_alarm_rate'])}",
                flush=True,
            )

        # ---------------- distraction head ----------------
        dist_inner_idx = np.where(dist_data.split == 1)[0]
        dist_outer_idx = np.where(dist_data.split == 2)[0]
        dist_inner_rows = [dist_data.rows[int(i)] for i in dist_inner_idx]
        dist_inner_sessions = [dist_data.sessions[int(i)] for i in dist_inner_idx]
        dist_inner_frames = [int(dist_data.frame_indices[int(i)]) for i in dist_inner_idx]
        dist_inner_drivers = [str(dist_data.drivers[int(i)]) for i in dist_inner_idx]
        dist_outer_rows = [dist_data.rows[int(i)] for i in dist_outer_idx]
        dist_outer_sessions = [dist_data.sessions[int(i)] for i in dist_outer_idx]
        dist_outer_frames = [int(dist_data.frame_indices[int(i)]) for i in dist_outer_idx]

        for variant, spec in DISTRACTION_VARIANTS.items():
            p_all, distraction_expert = fit_rule_probabilities(
                dist_data,
                feature_set=spec["feature_set"],
                drop_groups=spec["drop_groups"],
                weighting=spec.get("weighting", "class_balanced"),
            )
            p_all = np.where(dist_data.rule_valid, p_all, 0.0)
            p_inner = p_all[dist_inner_idx]
            p_outer = p_all[dist_outer_idx]
            tunings = tune_distraction_decoders(
                dist_inner_rows, dist_inner_sessions, dist_inner_frames,
                p_inner, aux=aux, budgets=DISTRACTION_FPR_BUDGETS,
                event_fa_budgets=DISTRACTION_EVENT_FA_BUDGETS,
            )
            for objective, tuning in tunings.items():
                decoder = tuning["params"]
                inner_metrics = tuning["inner_metrics"]
                inner_alarms = tuning["inner_alarms"]
                fold_artifacts["distraction"][variant][objective][str(fold)] = {
                    "rule_expert": distraction_expert,
                    "decoder": decoder.to_dict(),
                    "feasible": bool(tuning["feasible"]),
                }
                for row, alarm, driver in zip(
                    dist_inner_rows, inner_alarms, dist_inner_drivers
                ):
                    if chosen.get(str(driver)) == fold:
                        fpr_pooled[variant][objective]["inner"].append(
                            (row, bool(alarm))
                        )
                        if objective == "event_f1":
                            pooled_inner[variant]["rows_pred"]["distracted"].append(
                                (row, bool(alarm))
                            )
                outer_alarms = apply_decoder_offline(
                    p_outer, dist_outer_sessions, dist_outer_frames, decoder
                )
                outer_metrics = common.distraction_metrics_from_arrays(
                    dist_outer_rows, outer_alarms, aux
                )
                for row, alarm in zip(dist_outer_rows, outer_alarms):
                    fpr_pooled[variant][objective]["outer"].append(
                        (row, bool(alarm))
                    )
                    if objective == "event_f1":
                        pooled_outer[variant]["rows_pred"]["distracted"].append(
                            (row, bool(alarm))
                        )
                per_fold_records.append({
                    "task": "distraction", "variant": variant,
                    "objective": objective, "fold": fold, "split": "inner",
                    "fpr_budget": (
                        "" if DISTRACTION_FPR_BUDGETS[objective] is None
                        else DISTRACTION_FPR_BUDGETS[objective]
                    ),
                    "event_fa_budget": (
                        "" if DISTRACTION_EVENT_FA_BUDGETS[objective] is None
                        else DISTRACTION_EVENT_FA_BUDGETS[objective]
                    ),
                    "feasible": int(tuning["feasible"]),
                    "tau_on": decoder.tau_on, "window": decoder.window,
                    "min_run": decoder.min_run, **{
                        key: float(inner_metrics[key])
                        for key in DISTRACTION_METRIC_KEYS if key in inner_metrics
                    },
                })
                per_fold_records.append({
                    "task": "distraction", "variant": variant,
                    "objective": objective, "fold": fold, "split": "outer",
                    "fpr_budget": (
                        "" if DISTRACTION_FPR_BUDGETS[objective] is None
                        else DISTRACTION_FPR_BUDGETS[objective]
                    ),
                    "event_fa_budget": (
                        "" if DISTRACTION_EVENT_FA_BUDGETS[objective] is None
                        else DISTRACTION_EVENT_FA_BUDGETS[objective]
                    ),
                    "feasible": int(tuning["feasible"]),
                    "tau_on": decoder.tau_on, "window": decoder.window,
                    "min_run": decoder.min_run, **{
                        key: float(outer_metrics[key])
                        for key in DISTRACTION_METRIC_KEYS if key in outer_metrics
                    },
                })
                if objective == "event_f1":
                    print(
                        f"  distraction {variant}: inner macroF1={_fmt(inner_metrics['macro_f1'])} "
                        f"evRec={_fmt(inner_metrics['event_recall'])} "
                        f"FA={_fmt(inner_metrics['event_false_alarm_rate'])} | "
                        f"outer macroF1={_fmt(outer_metrics['macro_f1'])} "
                        f"FPR={_fmt(outer_metrics['fpr'])} "
                        f"evRec={_fmt(outer_metrics['event_recall'])} "
                        f"FA={_fmt(outer_metrics['event_false_alarm_rate'])}",
                        flush=True,
                    )
        print(f"=== fold {fold} complete in {time.time() - fold_started:.1f}s ===",
              flush=True)

    # ---------------- pooled metrics ----------------
    pooled_results = {"drowsiness": {}, "distraction": {}}
    for variant in STATE_VARIANTS:
        for split, bucket in (("inner", pooled_inner), ("outer", pooled_outer)):
            items = bucket[variant]["rows_states"]["state"]
            rows = [row for row, _ in items]
            states = [state for _, state in items]
            metrics = common.drowsiness_frame_event_metrics(rows, states)
            pooled_results["drowsiness"].setdefault(variant, {})[split] = _pick_metrics(
                metrics, STATE_METRIC_KEYS
            )
    for variant in DISTRACTION_VARIANTS:
        for split, bucket in (("inner", pooled_inner), ("outer", pooled_outer)):
            items = bucket[variant]["rows_pred"]["distracted"]
            rows = [row for row, _ in items]
            preds = [pred for _, pred in items]
            metrics = common.distraction_metrics_from_arrays(rows, preds, aux)
            pooled_results["distraction"].setdefault(variant, {})[split] = _pick_metrics(
                metrics, DISTRACTION_METRIC_KEYS
            )

    fpr_pooled_results: dict = {}
    for variant in DISTRACTION_VARIANTS:
        fpr_pooled_results[variant] = {}
        for objective in DISTRACTION_FPR_BUDGETS:
            fpr_pooled_results[variant][objective] = {}
            for split in ("inner", "outer"):
                items = fpr_pooled[variant][objective][split]
                rows = [row for row, _ in items]
                preds = [pred for _, pred in items]
                metrics = common.distraction_metrics_from_arrays(rows, preds, aux)
                fpr_pooled_results[variant][objective][split] = _pick_metrics(
                    metrics, DISTRACTION_METRIC_KEYS
                )

    selection = select_from_inner(pooled_results, fpr_pooled_results)
    state_winner = selection["drowsiness"]["variant"]
    dist_winner = selection["distraction"]["variant"]
    dist_objective = selection["distraction"]["objective"]
    selected_inner_drowsy = pooled_results["drowsiness"][state_winner]["inner"]
    selected_outer_drowsy = pooled_results["drowsiness"][state_winner]["outer"]
    selected_inner_dist = fpr_pooled_results[dist_winner][dist_objective]["inner"]
    selected_outer_dist = fpr_pooled_results[dist_winner][dist_objective]["outer"]

    print("\n=== Pooled rule-only results ===")
    for task in ("drowsiness", "distraction"):
        print(f"\n{task}:")
        for variant in (STATE_VARIANTS if task == "drowsiness" else DISTRACTION_VARIANTS):
            for split in ("inner", "outer"):
                print(f"  {variant:32s} {split:5s} {pooled_results[task][variant][split]}")
    print(
        f"\nSelected from inner validation: drowsiness={state_winner}; "
        f"distraction={dist_winner}/{dist_objective}"
    )

    if not args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        selected_config = {
            "format": "rule_only_selected_config_v1",
            "selection_protocol": (
                "inner-validation drivers only; outer folds evaluated once "
                "after freezing the selected methods and decoders"
            ),
            "drowsiness": {
                "method": state_winner,
                "feature_set": STATE_VARIANTS[state_winner]["feature_set"],
                "drop_groups": list(STATE_VARIANTS[state_winner]["drop_groups"]),
                "selection_rule": (
                    "max inner macro-F1; tie-break drowsy event recall, "
                    "yawning event recall, lower event FA, lower alert FPR"
                ),
                "inner_metrics": selected_inner_drowsy,
                "outer_metrics": selected_outer_drowsy,
                "folds": fold_artifacts["drowsiness"][state_winner],
            },
            "distraction": {
                "method": dist_winner,
                "objective": dist_objective,
                "feature_set": DISTRACTION_VARIANTS[dist_winner]["feature_set"],
                "drop_groups": list(DISTRACTION_VARIANTS[dist_winner]["drop_groups"]),
                "inner_fpr_budget": SELECTION_FPR_BUDGET,
                "inner_event_fa_budget": SELECTION_EVENT_FA_BUDGET,
                "selection_rule": (
                    "max inner frame macro-F1 subject to inner frame FPR <= "
                    f"{SELECTION_FPR_BUDGET:.3f}; tie-break event recall, "
                    "lower event FA, lower FPR, within-1s recall"
                ),
                "inner_metrics": selected_inner_dist,
                "outer_metrics": selected_outer_dist,
                "folds": fold_artifacts["distraction"][dist_winner][dist_objective],
            },
        }
        (args.out_dir / "selected_config.json").write_text(
            json.dumps(selected_config, indent=2) + "\n", encoding="utf-8"
        )
        selection_lines = [
            "# Rule-only method selected on inner validation",
            "",
            "Selection uses inner-validation drivers only. Outer-test metrics are",
            "reported after the selected method/decoders are frozen.",
            "",
            "## Selected methods",
            "",
            f"- Drowsiness/yawning: `{state_winner}` "
            f"(feature_set=`{STATE_VARIANTS[state_winner]['feature_set']}`, "
            f"drop_groups=`{list(STATE_VARIANTS[state_winner]['drop_groups'])}`).",
            f"- Distraction: `{dist_winner}` + decoder objective "
            f"`{dist_objective}` (inner FPR <= {SELECTION_FPR_BUDGET:.3f}).",
            "",
            "## Drowsiness / yawning selected metrics",
            "",
            "| Split | Macro-F1 | Drowsy event recall | Yawn event recall | Event FA | Accuracy |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for split, m in (("inner", selected_inner_drowsy), ("outer", selected_outer_drowsy)):
            selection_lines.append(
                f"| {split} | {_fmt(m.get('macro_f1'))} | "
                f"{_fmt(m.get('event_drowsy_recall'))} | "
                f"{_fmt(m.get('event_yawning_recall'))} | "
                f"{_fmt(m.get('event_false_alarm_rate'))} | "
                f"{_fmt(m.get('accuracy'))} |"
            )
        selection_lines += [
            "",
            "## Distraction selected metrics",
            "",
            "| Split | Macro-F1 | Precision | Recall | FPR | Event recall | Within 1 s | Event FA | FA/min |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for split, m in (("inner", selected_inner_dist), ("outer", selected_outer_dist)):
            selection_lines.append(
                f"| {split} | {_fmt(m.get('macro_f1'))} | "
                f"{_fmt(m.get('precision'))} | {_fmt(m.get('recall'))} | "
                f"{_fmt(m.get('fpr'))} | {_fmt(m.get('event_recall'))} | "
                f"{_fmt(m.get('event_within_1s'))} | "
                f"{_fmt(m.get('event_false_alarm_rate'))} | "
                f"{_fmt(m.get('event_false_alarms_per_min'))} |"
            )
        selection_lines += [
            "",
            "Frozen per-fold rule experts and decoders are in",
            "`selected_config.json`.",
        ]
        (args.out_dir / "selection.md").write_text(
            "\n".join(selection_lines) + "\n", encoding="utf-8"
        )
        (args.out_dir / "selection.json").write_text(
            json.dumps({
                "drowsiness": selection["drowsiness"],
                "distraction": selection["distraction"],
                "inner_metrics": {
                    "drowsiness": selected_inner_drowsy,
                    "distraction": selected_inner_dist,
                },
                "outer_metrics": {
                    "drowsiness": selected_outer_drowsy,
                    "distraction": selected_outer_dist,
                },
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        (args.out_dir / "summary.json").write_text(
            json.dumps(pooled_results, indent=2) + "\n", encoding="utf-8"
        )
        (args.out_dir / "fpr_tradeoff.json").write_text(
            json.dumps(fpr_pooled_results, indent=2) + "\n", encoding="utf-8"
        )
        with (args.out_dir / "per_fold.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            fields = [
                "task", "variant", "objective", "fpr_budget", "event_fa_budget",
                "feasible", "fold", "split", "tau_on", "window", "min_run",
            ] + list(dict.fromkeys(STATE_METRIC_KEYS + DISTRACTION_METRIC_KEYS))
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for record in per_fold_records:
                writer.writerow({k: record.get(k, "") for k in fields})

        lines = [
            "# Rule-only feature evaluation (no CNN, no reliability gate)",
            "",
            "Platt-calibrated L2-logistic rule experts on causal native-rate",
            "features with causal temporal decoders tuned on inner-validation",
            "drivers only. Outer folds are evaluated with the frozen decoders.",
            "",
            "## Drowsiness / yawning (pooled)",
            "",
            "| Variant | Split | Macro-F1 | Drowsy recall | Yawn recall | Event FA | Accuracy |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for variant in STATE_VARIANTS:
            for split in ("inner", "outer"):
                m = pooled_results["drowsiness"][variant][split]
                lines.append(
                    f"| {variant} | {split} | {_fmt(m.get('macro_f1'))} | "
                    f"{_fmt(m.get('event_drowsy_recall'))} | "
                    f"{_fmt(m.get('event_yawning_recall'))} | "
                    f"{_fmt(m.get('event_false_alarm_rate'))} | "
                    f"{_fmt(m.get('accuracy'))} |"
                )
        lines += [
            "",
            "## Distraction (pooled)",
            "",
            "| Variant | Split | Macro-F1 | Precision | Recall | FPR | Event recall | Within 1 s | Coverage >=50% | Event FA | FA/min |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for variant in DISTRACTION_VARIANTS:
            for split in ("inner", "outer"):
                m = pooled_results["distraction"][variant][split]
                lines.append(
                    f"| {variant} | {split} | {_fmt(m.get('macro_f1'))} | "
                    f"{_fmt(m.get('precision'))} | {_fmt(m.get('recall'))} | "
                    f"{_fmt(m.get('fpr'))} | {_fmt(m.get('event_recall'))} | "
                    f"{_fmt(m.get('event_within_1s'))} | "
                    f"{_fmt(m.get('event_coverage_50'))} | "
                    f"{_fmt(m.get('event_false_alarm_rate'))} | "
                    f"{_fmt(m.get('event_false_alarms_per_min'))} |"
                )
        lines += [
            "",
            "## Distraction decoder trade-off (inner-selected FPR budgets)",
            "",
            "| Variant | Objective | Split | Macro-F1 | Precision | Recall | FPR | Event recall | Event FA | FA/min |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for variant in DISTRACTION_VARIANTS:
            for objective in DISTRACTION_FPR_BUDGETS:
                for split in ("inner", "outer"):
                    m = fpr_pooled_results[variant][objective][split]
                    lines.append(
                        f"| {variant} | {objective} | {split} | "
                        f"{_fmt(m.get('macro_f1'))} | {_fmt(m.get('precision'))} | "
                        f"{_fmt(m.get('recall'))} | {_fmt(m.get('fpr'))} | "
                        f"{_fmt(m.get('event_recall'))} | "
                        f"{_fmt(m.get('event_false_alarm_rate'))} | "
                        f"{_fmt(m.get('event_false_alarms_per_min'))} |"
                    )
        lines += [
            "",
            "## Notes",
            "",
            "- Rule invalid frames (EAR/MAR/pose validity as appropriate) emit",
            "  probability 0 (no alarm).",
            "- Yawning uses its own rule expert and inner-tuned decoder here; the",
            "  deployed hybrid instead uses a single-expert CNN yawning branch.",
            "- Decoder grid and event rules match the shared rule evaluation",
            "  protocol (`src/rgh_select.py`, `src/rgh_common.py`).",
        ]
        (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nWrote rule-only report -> {args.out_dir / 'summary.md'}")
    print(f"Total time: {time.time() - started_all:.1f}s")


if __name__ == "__main__":
    main()
