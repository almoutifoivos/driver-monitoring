"""Evaluate WF-ML arms and the retrained V2 baseline on the outer folds.

Outputs:
    results/metrics.json
    results/per_fold.csv
    results/per_driver.csv
    results/per_session.csv
    results/paired_comparison.csv
    results/event_metrics.json
    results/confusion_matrices/*.png
    results/pr_curves.png
    results/per_fold_comparison.png
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np

from alarm_rule import state_event_masks
from metrics import plot_confusion_matrix
from wfml_config import RESULTS_DIR
from wfml_metrics import (
    auroc,
    average_precision,
    binary_metrics,
    cohen_kappa,
    mcc,
    multiclass_report,
)


PREDICTION_FILES = {
    "wfml": RESULTS_DIR / "predictions_wfml.csv",
    "face": RESULTS_DIR / "predictions_face.csv",
    "face_aux": RESULTS_DIR / "predictions_face_aux.csv",
    "driver": RESULTS_DIR / "predictions_driver.csv",
    "whole_aux": RESULTS_DIR / "predictions_whole_aux.csv",
    "v2": RESULTS_DIR / "predictions_v2.csv",
}
ARM_LABELS = {
    "wfml": "WF-ML whole448",
    "face": "face224 shared",
    "face_aux": "face224 + aux heads",
    "driver": "driver448 ablation",
    "whole_aux": "whole448 + aux heads",
    "v2": "V2 four-head",
}
STATE_CLASSES = ("alert", "drowsy", "yawning")
STATE_INDEX = {name: index for index, name in enumerate(STATE_CLASSES)}


def typed_prediction(row: dict) -> dict:
    result = dict(row)
    int_fields = (
        "fold", "frame_index", "y_drowsy", "m_drowsy", "y_yawning", "m_yawning",
        "m_yawning_loose", "y_distracted", "m_distracted", "v2_valid", "mar_available",
    )
    float_fields = (
        "timestamp", "p_drowsy", "p_yawning", "p_distracted",
        "p_drowsy_smooth", "p_yawning_smooth", "p_distracted_smooth",
        "threshold_drowsy", "threshold_yawning", "threshold_distracted",
    )
    for field in int_fields:
        value = result.get(field, "")
        result[field] = int(value) if value not in ("", None) else 0
    for field in float_fields:
        value = result.get(field, "")
        result[field] = float(value) if value not in ("", None) else float("nan")
    value = result.get("distracted_pred", "")
    result["distracted_pred"] = int(value) if value not in ("", None) else -1
    result["task"] = result.get("task", "")
    result["state_true"] = result.get("state_true", "")
    result["state_true_loose"] = result.get("state_true_loose", "")
    result["state_pred"] = result.get("state_pred", "")
    return result


def load_predictions(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [typed_prediction(row) for row in csv.DictReader(handle)]


def confusion_from_pred(truth: Iterable[int], prediction: Iterable[int]) -> dict:
    truth = np.asarray(list(truth), dtype=np.int64)
    prediction = np.asarray(list(prediction), dtype=np.int64)
    tp = int(np.sum((truth == 1) & (prediction == 1)))
    fp = int(np.sum((truth == 0) & (prediction == 1)))
    fn = int(np.sum((truth == 1) & (prediction == 0)))
    tn = int(np.sum((truth == 0) & (prediction == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    negative_precision = tn / (tn + fn) if (tn + fn) else 0.0
    negative_recall = tn / (tn + fp) if (tn + fp) else 0.0
    negative_f1 = (
        2 * negative_precision * negative_recall / (negative_precision + negative_recall)
        if (negative_precision + negative_recall) else 0.0
    )
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "specificity": float(specificity),
        "macro_precision": float((precision + negative_precision) / 2.0),
        "macro_recall": float((recall + negative_recall) / 2.0),
        "macro_f1": float((f1 + negative_f1) / 2.0),
        "accuracy": float((tp + tn) / max(tp + fp + fn + tn, 1)),
        "balanced_accuracy": float((recall + specificity) / 2.0),
        "support": int(len(truth)), "positives": int(truth.sum()),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def label_report(
    rows: Sequence[dict],
    label: str,
    mask_field: str,
    score_field: str = None,
    threshold_field: str = None,
) -> dict:
    score_field = score_field or f"p_{label}_smooth"
    threshold_field = threshold_field or f"threshold_{label}"
    selected = [row for row in rows if row[mask_field] == 1]
    if not selected:
        return {"pooled": {}, "per_fold": {}, "per_driver": {}, "auroc": float("nan"),
                "average_precision": float("nan")}

    truth = [row[f"y_{label}"] for row in selected]
    score = [row[score_field] for row in selected]
    prediction = [
        1 if row[score_field] >= row[threshold_field] else 0
        for row in selected
    ]
    pooled = confusion_from_pred(truth, prediction)
    pooled["auroc"] = auroc(truth, score)
    pooled["average_precision"] = average_precision(truth, score)

    per_fold: dict[str, dict] = {}
    for fold in sorted({row["fold"] for row in selected}):
        fold_rows = [row for row in selected if row["fold"] == fold]
        if not fold_rows:
            continue
        cut = float(np.median([row[threshold_field] for row in fold_rows]))
        fold_truth = [row[f"y_{label}"] for row in fold_rows]
        fold_score = [row[score_field] for row in fold_rows]
        report = binary_metrics(fold_truth, fold_score, cut)
        report["auroc"] = auroc(fold_truth, fold_score)
        report["average_precision"] = average_precision(fold_truth, fold_score)
        per_fold[str(fold)] = report

    per_driver: dict[str, dict] = {}
    for driver in sorted({row["driver"] for row in selected}):
        driver_rows = [row for row in selected if row["driver"] == driver]
        driver_truth = [row[f"y_{label}"] for row in driver_rows]
        driver_score = [row[score_field] for row in driver_rows]
        driver_pred = [
            1 if row[score_field] >= row[threshold_field] else 0
            for row in driver_rows
        ]
        report = confusion_from_pred(driver_truth, driver_pred)
        report["auroc"] = auroc(driver_truth, driver_score)
        report["average_precision"] = average_precision(driver_truth, driver_score)
        per_driver[driver] = report

    return {
        "pooled": pooled,
        "per_fold": per_fold,
        "per_driver": per_driver,
        "auroc": pooled["auroc"],
        "average_precision": pooled["average_precision"],
    }


def state_report(rows: Sequence[dict], field: str) -> dict:
    selected = [
        row for row in rows
        if row["task"] == "state" and row[field] and row["state_pred"]
    ]
    if not selected:
        return {"pooled": {}, "per_fold": {}, "per_driver": {}}
    truth = [STATE_INDEX[row[field]] for row in selected]
    prediction = [STATE_INDEX[row["state_pred"]] for row in selected]
    pooled = multiclass_report(truth, prediction, STATE_CLASSES)

    per_fold: dict[str, dict] = {}
    for fold in sorted({row["fold"] for row in selected}):
        fold_rows = [row for row in selected if row["fold"] == fold]
        per_fold[str(fold)] = multiclass_report(
            [STATE_INDEX[row[field]] for row in fold_rows],
            [STATE_INDEX[row["state_pred"]] for row in fold_rows],
            STATE_CLASSES,
        )

    per_driver: dict[str, dict] = {}
    for driver in sorted({row["driver"] for row in selected}):
        driver_rows = [row for row in selected if row["driver"] == driver]
        per_driver[driver] = multiclass_report(
            [STATE_INDEX[row[field]] for row in driver_rows],
            [STATE_INDEX[row["state_pred"]] for row in driver_rows],
            STATE_CLASSES,
        )

    return {"pooled": pooled, "per_fold": per_fold, "per_driver": per_driver}


def distraction_metrics(rows: Sequence[dict]) -> dict:
    selected = [
        row for row in rows
        if row["task"] == "distraction" and row["m_distracted"] == 1
        and row["distracted_pred"] >= 0
    ]
    if not selected:
        return {}
    truth = np.asarray([row["y_distracted"] for row in selected], dtype=np.int64)
    prediction = np.asarray([row["distracted_pred"] for row in selected], dtype=np.int64)
    report = confusion_from_pred(truth, prediction)
    report["mcc"] = mcc(truth, prediction)
    report["cohen_kappa"] = cohen_kappa(truth, prediction, 2)
    report["false_positive_rate"] = report["fp"] / max(report["fp"] + report["tn"], 1)
    report["majority_baseline"] = float(max(truth.mean(), 1.0 - truth.mean())) if len(truth) else 0.0
    report["predicted_distracted_rate"] = float(prediction.mean()) if len(prediction) else 0.0
    return report


def distraction_report(rows: Sequence[dict]) -> dict:
    pooled = distraction_metrics(rows)
    per_fold = {
        str(fold): distraction_metrics([row for row in rows if row["fold"] == fold])
        for fold in sorted({row["fold"] for row in rows})
    }
    per_driver = {
        driver: distraction_metrics([row for row in rows if row["driver"] == driver])
        for driver in sorted({row["driver"] for row in rows})
    }
    per_session = {
        session: distraction_metrics([row for row in rows if row["session"] == session])
        for session in sorted({row["session"] for row in rows})
    }
    return {
        "pooled": pooled, "per_fold": per_fold,
        "per_driver": per_driver, "per_session": per_session,
    }


def fixed_threshold_report(rows: Sequence[dict], threshold: float = 0.5) -> dict:
    """Sensitivity analysis with a fixed probability threshold for every label."""
    state_rows = [
        row for row in rows
        if row["task"] == "state" and row["state_true"] and row["state_pred"]
    ]
    state_pred = []
    for row in state_rows:
        if row["p_yawning_smooth"] >= threshold:
            state_pred.append("yawning")
        elif row["p_drowsy_smooth"] >= threshold:
            state_pred.append("drowsy")
        else:
            state_pred.append("alert")
    state = multiclass_report(
        [STATE_INDEX[row["state_true"]] for row in state_rows],
        [STATE_INDEX[name] for name in state_pred],
        STATE_CLASSES,
    )

    loose_rows = [
        row for row in rows
        if row["task"] == "state" and row["state_true_loose"] and row["state_pred"]
    ]
    loose_pred = []
    for row in loose_rows:
        if row["p_yawning_smooth"] >= threshold:
            loose_pred.append("yawning")
        elif row["p_drowsy_smooth"] >= threshold:
            loose_pred.append("drowsy")
        else:
            loose_pred.append("alert")
    state_loose = multiclass_report(
        [STATE_INDEX[row["state_true_loose"]] for row in loose_rows],
        [STATE_INDEX[name] for name in loose_pred],
        STATE_CLASSES,
    )

    def binary(label: str, mask_field: str) -> dict:
        selected = [row for row in rows if row[mask_field] == 1]
        truth = [row[f"y_{label}"] for row in selected]
        score = [row[f"p_{label}_smooth"] for row in selected]
        report = binary_metrics(truth, score, threshold)
        report["auroc"] = auroc(truth, score)
        report["average_precision"] = average_precision(truth, score)
        return report

    return {
        "threshold": float(threshold),
        "state": state,
        "state_loose": state_loose,
        "drowsy": binary("drowsy", "m_drowsy"),
        "yawning": binary("yawning", "m_yawning"),
        "distracted": binary("distracted", "m_distracted"),
    }


def per_driver_table(rows: Sequence[dict]) -> list[dict]:
    output = []
    for driver in sorted({row["driver"] for row in rows}):
        driver_rows = [row for row in rows if row["driver"] == driver]
        strict = state_report(driver_rows, "state_true")
        loose = state_report(driver_rows, "state_true_loose")
        distraction = distraction_metrics(driver_rows)
        drowsy = label_report(driver_rows, "drowsy", "m_drowsy")
        yawn = label_report(driver_rows, "yawning", "m_yawning")
        yawn_loose = label_report(driver_rows, "yawning", "m_yawning_loose")
        distracted = label_report(driver_rows, "distracted", "m_distracted")
        output.append({
            "driver": driver,
            "rows": len(driver_rows),
            "state_macro_f1": strict["pooled"]["macro_f1"] if strict["pooled"] else "",
            "state_loose_macro_f1": loose["pooled"]["macro_f1"] if loose["pooled"] else "",
            "state_support": strict["pooled"]["support"] if strict["pooled"] else 0,
            "distraction_accuracy": distraction.get("accuracy", ""),
            "distraction_macro_f1": distraction.get("macro_f1", ""),
            "distraction_mcc": distraction.get("mcc", ""),
            "distraction_fpr": distraction.get("false_positive_rate", ""),
            "distraction_support": distraction.get("support", 0),
            "drowsy_f1": drowsy["pooled"].get("f1", ""),
            "drowsy_ap": drowsy["average_precision"],
            "yawning_f1": yawn["pooled"].get("f1", ""),
            "yawning_ap": yawn["average_precision"],
            "yawning_loose_f1": yawn_loose["pooled"].get("f1", ""),
            "yawning_loose_ap": yawn_loose["average_precision"],
            "distracted_f1": distracted["pooled"].get("f1", ""),
            "distracted_ap": distracted["average_precision"],
        })
    return output


def per_fold_table(rows: Sequence[dict]) -> list[dict]:
    output = []
    for fold in sorted({row["fold"] for row in rows}):
        fold_rows = [row for row in rows if row["fold"] == fold]
        strict = state_report(fold_rows, "state_true")
        loose = state_report(fold_rows, "state_true_loose")
        distraction = distraction_metrics(fold_rows)
        drowsy = label_report(fold_rows, "drowsy", "m_drowsy")
        yawn = label_report(fold_rows, "yawning", "m_yawning")
        yawn_loose = label_report(fold_rows, "yawning", "m_yawning_loose")
        distracted = label_report(fold_rows, "distracted", "m_distracted")
        output.append({
            "fold": fold,
            "drivers": ",".join(sorted({row["driver"] for row in fold_rows})),
            "rows": len(fold_rows),
            "state_macro_f1": strict["pooled"].get("macro_f1", ""),
            "state_accuracy": strict["pooled"].get("accuracy", ""),
            "state_loose_macro_f1": loose["pooled"].get("macro_f1", ""),
            "distraction_accuracy": distraction.get("accuracy", ""),
            "distraction_macro_f1": distraction.get("macro_f1", ""),
            "distraction_mcc": distraction.get("mcc", ""),
            "distraction_fpr": distraction.get("false_positive_rate", ""),
            "drowsy_f1": drowsy["pooled"].get("f1", ""),
            "drowsy_ap": drowsy["average_precision"],
            "yawning_f1": yawn["pooled"].get("f1", ""),
            "yawning_ap": yawn["average_precision"],
            "yawning_loose_f1": yawn_loose["pooled"].get("f1", ""),
            "yawning_loose_ap": yawn_loose["average_precision"],
            "distracted_f1": distracted["pooled"].get("f1", ""),
            "distracted_ap": distracted["average_precision"],
        })
    return output


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_confusions(arm: str, metrics: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    strict = metrics.get("state_strict", {}).get("pooled", {})
    if strict:
        matrix = np.asarray(strict["confusion_matrix"], dtype=np.int64)
        plot_confusion_matrix(
            matrix, STATE_CLASSES,
            output_dir / f"{arm}_state_confusion.png",
            title=f"{ARM_LABELS.get(arm, arm)} - derived state",
        )
    distraction = metrics.get("distraction", {}).get("pooled", {})
    if distraction:
        matrix = np.asarray(distraction["confusion_matrix"], dtype=np.int64)
        plot_confusion_matrix(
            matrix, ("alert", "distracted"),
            output_dir / f"{arm}_distraction_confusion.png",
            title=f"{ARM_LABELS.get(arm, arm)} - distraction",
        )


def plot_pr_curves(all_rows: Dict[str, list[dict]], output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("drowsy", "yawning", "distracted")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, label in zip(axes, labels):
        mask_field = f"m_{label}"
        for arm, rows in all_rows.items():
            selected = [row for row in rows if row[mask_field] == 1]
            if not selected:
                continue
            truth = np.asarray([row[f"y_{label}"] for row in selected], dtype=np.int64)
            score = np.asarray([row[f"p_{label}_smooth"] for row in selected], dtype=np.float64)
            if truth.sum() == 0:
                continue
            order = np.argsort(-score, kind="mergesort")
            truth = truth[order]
            score = score[order]
            tp = np.cumsum(truth)
            fp = np.cumsum(1 - truth)
            precision = tp / np.maximum(tp + fp, 1)
            recall = tp / truth.sum()
            axis.plot(recall, precision, label=ARM_LABELS.get(arm, arm), linewidth=1.5)
        axis.set_title(label)
        axis.set_xlabel("recall")
        axis.set_ylabel("precision")
        axis.set_xlim(0, 1.02)
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_per_fold(per_fold: Dict[str, list[dict]], output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = list(per_fold)
    folds = sorted({int(row["fold"]) for rows in per_fold.values() for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    width = 0.8 / max(len(arms), 1)
    for axis, metric, title in (
        (axes[0], "state_macro_f1", "Derived-state macro-F1"),
        (axes[1], "distraction_macro_f1", "Distraction macro-F1"),
    ):
        for position, arm in enumerate(arms):
            values = {
                int(row["fold"]): float(row[metric])
                for row in per_fold[arm] if row[metric] not in ("", None)
            }
            xs = [fold + (position - (len(arms) - 1) / 2) * width for fold in folds]
            ys = [values.get(fold, np.nan) for fold in folds]
            axis.bar(xs, ys, width=width, label=ARM_LABELS.get(arm, arm))
        axis.set_xticks(folds)
        axis.set_xticklabels([f"fold {fold}" for fold in folds])
        axis.set_ylim(0, 1.05)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.3)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_events(rows: Sequence[dict], fps: float = 3.0,
               min_pred_frames: int = 1, alarm_rule: bool = False) -> dict:
    """Event-level drowsy/yawn metrics derived from the sampled predictions.

    ``min_pred_frames`` applies the sustained-prediction rule: a run of
    predicted frames shorter than this many samples is discarded before
    matching against ground-truth events.  The default of 1 preserves the
    original any-frame behaviour.  ``alarm_rule`` uses the shared alarm rule of
    the live system instead, as the real-time drowsiness report does.
    """
    by_session: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["task"] == "state":
            by_session[row["session"]].append(row)
    for session in by_session:
        by_session[session].sort(key=lambda row: row["frame_index"])

    def runs(values: Sequence[int]) -> list[tuple[int, int]]:
        output = []
        start: Optional[int] = None
        for index, value in enumerate(values):
            if value and start is None:
                start = index
            elif not value and start is not None:
                output.append((start, index - 1))
                start = None
        if start is not None:
            output.append((start, len(values) - 1))
        return output

    def sustained(values: Sequence[int], minimum: int) -> list[int]:
        if minimum <= 1:
            return [int(value) for value in values]
        output = [0] * len(values)
        for start, end in runs(values):
            if end - start + 1 >= minimum:
                for index in range(start, end + 1):
                    output[index] = 1
        return output

    drowsy_detected = drowsy_before_end = drowsy_within_1s = 0
    drowsy_total = 0
    drowsy_lags: list[float] = []
    drowsy_recovery: list[float] = []
    yawn_detected = yawn_before_end = 0
    yawn_total = 0
    yawn_lags: list[float] = []
    yawn_recovery: list[float] = []
    per_session: dict[str, dict] = {}

    for session, session_rows in by_session.items():
        times = [row["timestamp"] for row in session_rows]
        gt_drowsy = [row["y_drowsy"] if row["m_drowsy"] else 0 for row in session_rows]
        gt_yawn = [row["y_yawning"] if row["m_yawning_loose"] else 0 for row in session_rows]
        if alarm_rule:
            masks = state_event_masks([row["state_pred"] for row in session_rows])
            pred_drowsy, pred_yawn = masks["drowsy"], masks["yawning"]
        else:
            pred_drowsy, pred_yawn = (
                sustained([int(row["state_pred"] == state) for row in session_rows],
                          min_pred_frames)
                for state in ("drowsy", "yawning"))

        drowsy_events = [event for event in runs(gt_drowsy)
                         if times[event[1]] - times[event[0]] >= 0.8]
        yawn_events = [event for event in runs(gt_yawn)
                       if times[event[1]] - times[event[0]] >= 0.8]
        drowsy_total += len(drowsy_events)
        yawn_total += len(yawn_events)

        def score_events(gt_events, pred_values):
            detected = before_end = within_1s = 0
            lags = []
            recovery_times = []
            for start, end in gt_events:
                start_time = times[start]
                end_time = times[end]
                positive_indices = [i for i, value in enumerate(pred_values)
                                    if value and start_time - 0.5 <= times[i] <= end_time + 0.5]
                inside = [i for i in positive_indices if start_time <= times[i] <= end_time]
                if inside:
                    detected += 1
                    first = min(times[i] for i in inside)
                    if first < end_time:
                        before_end += 1
                    if first <= start_time + 1.0:
                        within_1s += 1
                    lags.append(max(0.0, first - start_time))
                after = [times[i] for i, value in enumerate(pred_values)
                         if times[i] > end_time and not value]
                if after:
                    recovery_times.append(min(after) - end_time)
            return detected, before_end, within_1s, lags, recovery_times

        d_det, d_before, d_within, d_lags, d_rec = score_events(drowsy_events, pred_drowsy)
        y_det, y_before, _, y_lags, y_rec = score_events(yawn_events, pred_yawn)
        drowsy_detected += d_det
        drowsy_before_end += d_before
        drowsy_within_1s += d_within
        drowsy_lags.extend(d_lags)
        drowsy_recovery.extend(d_rec)
        yawn_detected += y_det
        yawn_before_end += y_before
        yawn_lags.extend(y_lags)
        yawn_recovery.extend(y_rec)

        per_session[session] = {
            "drowsy_events": len(drowsy_events),
            "drowsy_detected": d_det,
            "drowsy_before_end": d_before,
            "drowsy_within_1s": d_within,
            "yawn_events": len(yawn_events),
            "yawn_detected": y_det,
            "yawn_before_end": y_before,
        }

    return {
        "drowsy": {
            "events": drowsy_total,
            "detected": drowsy_detected,
            "before_end": drowsy_before_end,
            "within_1s": drowsy_within_1s,
            "detected_rate": drowsy_detected / drowsy_total if drowsy_total else 0.0,
            "median_lag": float(np.median(drowsy_lags)) if drowsy_lags else float("nan"),
            "median_recovery": float(np.median(drowsy_recovery)) if drowsy_recovery else float("nan"),
        },
        "yawning": {
            "events": yawn_total,
            "detected": yawn_detected,
            "before_end": yawn_before_end,
            "detected_rate": yawn_detected / yawn_total if yawn_total else 0.0,
            "median_lag": float(np.median(yawn_lags)) if yawn_lags else float("nan"),
            "median_recovery": float(np.median(yawn_recovery)) if yawn_recovery else float("nan"),
        },
        "per_session": per_session,
    }


def build_paired(
    per_fold: Dict[str, list[dict]],
    per_driver: Dict[str, list[dict]],
    baseline: str = "v2",
) -> list[dict]:
    if baseline not in per_fold:
        return []
    output = []
    for arm in per_fold:
        if arm == baseline:
            continue
        for level, arm_rows, base_rows, key in (
            ("fold", per_fold[arm], per_fold[baseline], "fold"),
            ("driver", per_driver[arm], per_driver[baseline], "driver"),
        ):
            base_map = {str(row[key]): row for row in base_rows}
            for row in arm_rows:
                unit = str(row[key])
                if unit not in base_map:
                    continue
                for metric in ("state_macro_f1", "state_loose_macro_f1",
                               "distraction_macro_f1", "distraction_accuracy",
                               "drowsy_f1", "yawning_f1", "distracted_f1"):
                    arm_value = row.get(metric, "")
                    base_value = base_map[unit].get(metric, "")
                    if arm_value in ("", None) or base_value in ("", None):
                        continue
                    arm_value = float(arm_value)
                    base_value = float(base_value)
                    output.append({
                        "arm": arm,
                        "baseline": baseline,
                        "level": level,
                        "unit": unit,
                        "metric": metric,
                        "arm_value": arm_value,
                        "baseline_value": base_value,
                        "delta": arm_value - base_value,
                    })
    return output


def paired_summary(paired: Sequence[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in paired:
        grouped[(row["arm"], row["level"], row["metric"])].append(row["delta"])
    output = []
    for (arm, level, metric), values in sorted(grouped.items()):
        values_array = np.asarray(values, dtype=np.float64)
        output.append({
            "arm": arm,
            "level": level,
            "metric": metric,
            "n": len(values),
            "mean_delta": float(values_array.mean()),
            "std_delta": float(values_array.std(ddof=1)) if len(values) > 1 else 0.0,
            "wins": int((values_array > 0).sum()),
            "losses": int((values_array < 0).sum()),
            "ties": int((values_array == 0).sum()),
        })
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate WF-ML arms and V2 on the outer folds.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--arms", type=str,
                        default="wfml,face,face_aux,driver,whole_aux,v2")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
    available = {arm: PREDICTION_FILES[arm] for arm in arms
                 if PREDICTION_FILES.get(arm) and PREDICTION_FILES[arm].is_file()}
    if not available:
        raise SystemExit("No prediction files found. Run wfml_train.py and wfml_baseline.py first.")
    print(f"Evaluating: {', '.join(available)}")

    all_rows = {arm: load_predictions(path) for arm, path in available.items()}
    metrics: dict = {}
    per_fold: dict = {}
    per_driver: dict = {}

    for arm, rows in all_rows.items():
        print(f"\n=== {arm} ({len(rows)} rows) ===")
        drowsy = label_report(rows, "drowsy", "m_drowsy")
        yawn = label_report(rows, "yawning", "m_yawning")
        yawn_loose = label_report(rows, "yawning", "m_yawning_loose")
        distracted = label_report(rows, "distracted", "m_distracted")
        state_strict = state_report(rows, "state_true")
        state_loose = state_report(rows, "state_true_loose")
        distraction = distraction_report(rows)
        metrics[arm] = {
            "rows": len(rows),
            "label_drowsy": drowsy,
            "label_yawning": yawn,
            "label_yawning_loose": yawn_loose,
            "label_distracted": distracted,
            "state_strict": state_strict,
            "state_loose": state_loose,
            "distraction": distraction,
            "thresholds_mean": {
                "drowsy": float(np.mean([row["threshold_drowsy"] for row in rows])),
                "yawning": float(np.mean([row["threshold_yawning"] for row in rows])),
                "distracted": float(np.mean([row["threshold_distracted"] for row in rows])),
            },
        }
        pooled_labels = [drowsy["pooled"], yawn["pooled"], distracted["pooled"]]
        total_tp = sum(int(report.get("tp", 0)) for report in pooled_labels)
        total_fp = sum(int(report.get("fp", 0)) for report in pooled_labels)
        total_fn = sum(int(report.get("fn", 0)) for report in pooled_labels)
        total_tn = sum(int(report.get("tn", 0)) for report in pooled_labels)
        micro_precision = total_tp / max(total_tp + total_fp, 1)
        micro_recall = total_tp / max(total_tp + total_fn, 1)
        micro_f1 = (
            2 * micro_precision * micro_recall / (micro_precision + micro_recall)
            if (micro_precision + micro_recall) else 0.0
        )
        balanced = [report.get("balanced_accuracy", 0.0) for report in pooled_labels
                    if report]
        metrics[arm]["overall"] = {
            "micro_precision": float(micro_precision),
            "micro_recall": float(micro_recall),
            "micro_f1": float(micro_f1),
            "macro_balanced_accuracy": float(np.mean(balanced)) if balanced else 0.0,
            "hamming_loss": float((total_fp + total_fn) / max(
                total_tp + total_fp + total_fn + total_tn, 1)),
            "label_supports": [int(report.get("support", 0)) for report in pooled_labels],
        }
        fold_table = per_fold_table(rows)
        fold_summary = {}
        for metric in ("state_macro_f1", "state_loose_macro_f1",
                       "distraction_macro_f1", "distraction_accuracy",
                       "drowsy_f1", "yawning_f1", "distracted_f1"):
            values = [float(row[metric]) for row in fold_table
                      if row.get(metric) not in ("", None)]
            fold_summary[metric] = {
                "mean": float(np.mean(values)) if values else float("nan"),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "n": len(values),
            }
        metrics[arm]["per_fold_mean_std"] = fold_summary
        metrics[arm]["fixed_threshold"] = fixed_threshold_report(rows)
        per_fold[arm] = per_fold_table(rows)
        per_driver[arm] = per_driver_table(rows)
        print(f"  state macro-F1: {metrics[arm]['state_strict']['pooled'].get('macro_f1', 0):.4f}")
        print(f"  state (loose yawn) macro-F1: "
              f"{metrics[arm]['state_loose']['pooled'].get('macro_f1', 0):.4f}")
        print(f"  distraction macro-F1: {metrics[arm]['distraction']['pooled'].get('macro_f1', 0):.4f}")
        print(f"  drowsy AP: {drowsy['average_precision']:.4f} | "
              f"yawn AP: {yawn['average_precision']:.4f} | "
              f"distracted AP: {distracted['average_precision']:.4f}")

    paired_rows = build_paired(per_fold, per_driver, baseline="v2")
    paired_stats = paired_summary(paired_rows)

    event_metrics = {arm: run_events(rows) for arm, rows in all_rows.items()}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    (args.output_dir / "event_metrics.json").write_text(
        json.dumps(event_metrics, indent=2), encoding="utf-8")

    fold_rows = []
    for arm, rows in per_fold.items():
        for row in rows:
            fold_rows.append({"arm": arm, **row})
    driver_rows = []
    for arm, rows in per_driver.items():
        for row in rows:
            driver_rows.append({"arm": arm, **row})
    write_csv(args.output_dir / "per_fold.csv", fold_rows)
    write_csv(args.output_dir / "per_driver.csv", driver_rows)

    session_rows = []
    for arm, rows in all_rows.items():
        for session in sorted({row["session"] for row in rows}):
            session_metrics = distraction_metrics([row for row in rows if row["session"] == session])
            if session_metrics:
                session_rows.append({"arm": arm, "session": session, **session_metrics})
    write_csv(args.output_dir / "per_session.csv", session_rows)
    write_csv(args.output_dir / "paired_comparison.csv", paired_rows)
    write_csv(args.output_dir / "paired_summary.csv", paired_stats)

    for arm, arm_metrics in metrics.items():
        plot_confusions(arm, arm_metrics, args.output_dir / "confusion_matrices")
    plot_pr_curves(all_rows, args.output_dir / "pr_curves.png")
    plot_per_fold(per_fold, args.output_dir / "per_fold_comparison.png")

    print(f"\nMetrics -> {args.output_dir / 'metrics.json'}")
    print(f"Paired summary -> {args.output_dir / 'paired_summary.csv'}")
    print(f"Events -> {args.output_dir / 'event_metrics.json'}")
    print(f"Plots -> {args.output_dir}")


if __name__ == "__main__":
    main()
