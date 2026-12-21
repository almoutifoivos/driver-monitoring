"""Evaluate the distraction branch only on camera-observable events.

The DMD face camera does not see the hands/objects for radio, texting,
reach-side and reach-backseat. Those actions stay in the full binary label for
reference, but this script masks them out of the scored set:

    scorable positive frame  = y_distracted and an observable cue
                               (phone, drinking, hair/makeup, talking,
                                talking-to-passenger, any off-road gaze)
    scorable negative frame  = y_distracted == 0
    unscorable frame         = y_distracted and only radio/texting/reach cues

A ground-truth event is scored if at least one of its frames is scorable.
Alert episodes and their false alarms are unchanged.

Reports the scoped frame/event metrics for the current face-crop branch and the
new frozen-feature variants at fixed 0.5, inner F1, inner FPR<=5% and <=10%.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\build_distraction_aux_labels.py --skip-extract
    ..\\venv-dl\\Scripts\\python.exe src\\distraction_observable_eval.py
"""

from __future__ import annotations

import csv
import statistics as stats
from collections import defaultdict
from pathlib import Path

import numpy as np

from alarm_rule import event_mask, mixed_events_count
from distraction_improve import mean_sd, runs
from wfml_config import RESULTS_DIR, SAMPLE_FPS
from wfml_metrics import average_precision, auroc, multiclass_report

OUT_DIR = RESULTS_DIR / "distraction_improve"
AUX = OUT_DIR / "aux_labels.csv"
REFERENCE = RESULTS_DIR / "predictions_face_aux.csv"
REFERENCE_THRESHOLDS = RESULTS_DIR / "distraction_face_threshold" / "thresholds.csv"
VARIANT_PREDICTIONS = OUT_DIR / "predictions.csv"
MIN_EVENT_SECONDS = 0.8
OPERATING_POINTS = ("fixed_0.5", "inner_f1", "inner_fpr05", "inner_fpr10")
REFERENCE_COLUMNS = {
    "fixed_0.5": "raw_050",
    "inner_f1": "raw_f1",
    "inner_fpr05": "raw_fpr05",
    "inner_fpr10": "raw_fpr10",
}
VARIANT_FIELDS = {
    "fixed_0.5": None,
    "inner_f1": "threshold_inner_f1",
    "inner_fpr05": "threshold_inner_fpr05",
    "inner_fpr10": "threshold_inner_fpr10",
}


def load_scorable() -> dict[tuple[str, int], tuple[int, int]]:
    lookup = {}
    with AUX.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            lookup[(row["session"], int(row["frame_index"]))] = (
                int(row["m_scorable"]), int(row["y_unobservable"]))
    return lookup


def load_reference() -> tuple[list[dict], dict[int, dict[str, float]]]:
    rows = []
    with REFERENCE.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["task"] != "distraction" or row["m_distracted"] != "1":
                continue
            rows.append({
                "fold": int(row["fold"]),
                "driver": row["driver"],
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "p_smooth": float(row["p_distracted_smooth"]),
            })
    cuts = {}
    with REFERENCE_THRESHOLDS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            cuts[int(row["fold"])] = {key: float(value) for key, value in row.items()
                                      if key != "fold"}
    return rows, cuts


def load_variants() -> dict[str, list[dict]]:
    variants: dict[str, list[dict]] = defaultdict(list)
    if not VARIANT_PREDICTIONS.is_file():
        return variants
    with VARIANT_PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        has_split = "split" in (reader.fieldnames or [])
        for row in reader:
            if has_split and row.get("split") != "test":
                continue
            variants[row["variant"]].append({
                "fold": int(row["fold"]),
                "driver": row["driver"],
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "p_smooth": float(row["p_smooth"]),
                "threshold_inner_f1": float(row["threshold_inner_f1"]),
                "threshold_inner_fpr05": float(row["threshold_inner_fpr05"]),
                "threshold_inner_fpr10": float(row["threshold_inner_fpr10"]),
            })
    return variants


def frame_metrics(y: np.ndarray, pred: np.ndarray, scores: np.ndarray) -> dict:
    report = multiclass_report(y.tolist(), pred.tolist(), ["alert", "distracted"])
    matrix = np.asarray(report["confusion_matrix"], dtype=np.int64)
    tn, fp = int(matrix[0, 0]), int(matrix[0, 1])
    alert = next(row for row in report["per_class"] if row["class"] == "alert")
    dist = next(row for row in report["per_class"] if row["class"] == "distracted")
    return {
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro_f1"]),
        "precision": float(dist["precision"]),
        "recall": float(dist["recall"]),
        "fpr": float(fp / max(fp + tn, 1)),
        "alert_precision": float(alert["precision"]),
        "alert_recall": float(alert["recall"]),
        "auc": float(auroc(y, scores)),
        "ap": float(average_precision(y, scores)),
    }


def scoped_event_metrics(rows: list[dict], prediction: np.ndarray,
                         scorable: dict[tuple[str, int], tuple[int, int]],
                         strict: bool | None = None) -> dict:
    """Event metrics.  ``strict`` leaves out mixed events; by default they count,
    except under ``selection_scoring``."""
    if strict is None:
        strict = not mixed_events_count()
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["session"]].append(index)

    events = events_total = detected = within = coverage = 0
    episodes = false_alarms = 0
    lags: list[float] = []
    alert_seconds = 0.0
    for indices in groups.values():
        indices.sort(key=lambda i: int(rows[i]["frame_index"]))
        times = np.asarray([float(rows[i]["timestamp"]) for i in indices])
        truth = np.asarray([int(rows[i]["y_distracted"]) == 1 for i in indices])
        values = [
            scorable.get((rows[i]["session"], int(rows[i]["frame_index"])), (1, 0))
            for i in indices
        ]
        mask = np.asarray([value[0] for value in values], dtype=bool)
        unobservable = np.asarray([value[1] for value in values], dtype=bool)
        pred = np.asarray(event_mask(prediction[indices], "distracted"), dtype=bool)
        alert_seconds += float((~truth).sum()) / SAMPLE_FPS

        for start, end in runs(truth):
            if times[end] - times[start] < MIN_EVENT_SECONDS:
                continue
            events_total += 1
            if not mask[start:end + 1].any():
                continue
            if strict and unobservable[start:end + 1].any():
                continue
            events += 1
            inside = pred[start:end + 1]
            if inside.any():
                detected += 1
                first = start + int(np.argmax(inside))
                lags.append(float(times[first] - times[start]))
                if times[first] <= times[start] + 1.0:
                    within += 1
                if inside.mean() >= 0.5:
                    coverage += 1

        for start, end in runs(~truth):
            if times[end] - times[start] < MIN_EVENT_SECONDS:
                continue
            episodes += 1
            false_alarms += int(pred[start:end + 1].any())

    return {
        "events": events,
        "events_total": events_total,
        "detected": detected,
        "event_recall": detected / max(events, 1),
        "within_1s": within / max(events, 1),
        "coverage_50": coverage / max(events, 1),
        "episodes": episodes,
        "false_alarms": false_alarms,
        "false_alarm_rate": false_alarms / max(episodes, 1),
        "false_alarms_per_min": false_alarms / max(alert_seconds / 60.0, 1e-9),
        "median_lag": float(np.median(lags)) if lags else float("nan"),
    }


def evaluate_model(name: str, rows: list[dict], threshold_for,
                   scorable: dict[tuple[str, int], tuple[int, int]],
                   scope: str) -> list[dict]:
    output = []
    strict = scope == "strict"
    for fold in sorted({row["fold"] for row in rows}):
        fold_rows = [row for row in rows if row["fold"] == fold]
        y_all = np.asarray([row["y_distracted"] for row in fold_rows], dtype=np.int64)
        scores = np.asarray([row["p_smooth"] for row in fold_rows], dtype=np.float64)
        values = [
            scorable.get((row["session"], row["frame_index"]), (1, 0))
            for row in fold_rows
        ]
        mask = np.asarray([value[0] for value in values], dtype=bool)
        unobservable = np.asarray([value[1] for value in values], dtype=bool)
        keep_mask = (mask & ~unobservable) if strict else mask
        keep = np.where(keep_mask)[0]
        if not len(keep):
            continue
        y = y_all[keep]
        s = scores[keep]
        for operating_point in OPERATING_POINTS:
            thresholds = np.asarray([threshold_for(row, operating_point)
                                     for row in fold_rows], dtype=np.float64)
            pred = (scores >= thresholds).astype(np.int64)
            frame = frame_metrics(y, pred[keep], s)
            event = scoped_event_metrics(fold_rows, pred, scorable, strict)
            output.append({
                "model": name,
                "scope": scope,
                "fold": fold,
                "operating_point": operating_point,
                "threshold": float(np.mean(thresholds)),
                **{f"frame_{key}": value for key, value in frame.items()},
                **{f"event_{key}": value for key, value in event.items()},
            })
    return output


def main() -> None:
    scorable = load_scorable()
    summary: list[dict] = []

    reference_rows, reference_cuts = load_reference()
    def reference_threshold(row: dict, operating_point: str) -> float:
        column = REFERENCE_COLUMNS[operating_point]
        return 0.5 if column == "raw_050" else reference_cuts[row["fold"]][column]
    variants = load_variants()

    for scope in ("any", "strict"):
        summary += evaluate_model("face_aux_reference", reference_rows,
                                  reference_threshold, scorable, scope)
        for variant, rows in sorted(variants.items()):
            def variant_threshold(row: dict, operating_point: str) -> float:
                field = VARIANT_FIELDS[operating_point]
                return 0.5 if field is None else row[field]
            summary += evaluate_model(variant, rows, variant_threshold, scorable, scope)

    if not summary:
        raise SystemExit("no rows to evaluate")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "observable_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "# Scoped evaluation: only camera-observable distraction",
        "",
        "Excluded from scoring: radio, texting (left/right), reach-side, "
        "reach-backseat. They remain in the full label but the face camera does "
        "not see the hands/object. Phone, drinking, hair/makeup, talking, "
        "talking-to-passenger and gaze are kept.",
        "",
        "A positive frame is dropped if it has only excluded cues. A ground-truth "
        "event is dropped if none of its frames is scorable. Alert episodes and "
        "false alarms are unchanged. Event rule: predicted >= 2 frames, truth "
        ">= 0.8 s.",
        "",
        "| Model | Scope | Operating point | Frame macro-F1 | Frame recall | Frame FPR | Event recall | Within 1 s | FA rate | Scored events | All events |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    pairs = []
    for row in summary:
        key = (row["model"], row["scope"])
        if key not in pairs:
            pairs.append(key)
    for model, scope in pairs:
        for operating_point in OPERATING_POINTS:
            subset = [row for row in summary
                      if row["model"] == model and row["scope"] == scope
                      and row["operating_point"] == operating_point]
            if not subset:
                continue
            def pair(key: str) -> str:
                mean, sd = mean_sd([float(row[key]) for row in subset])
                return f"{mean:.3f} +/- {sd:.3f}"
            scored = sum(int(row["event_events"]) for row in subset)
            total = sum(int(row["event_events_total"]) for row in subset)
            lines.append(
                f"| {model} | {scope} | {operating_point} | {pair('frame_macro_f1')} | "
                f"{pair('frame_recall')} | {pair('frame_fpr')} | "
                f"{pair('event_event_recall')} | {pair('event_within_1s')} | "
                f"{pair('event_false_alarm_rate')} | {scored} | {total} |")

    (OUT_DIR / "observable_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_DIR / 'observable_summary.md'}")


if __name__ == "__main__":
    main()
