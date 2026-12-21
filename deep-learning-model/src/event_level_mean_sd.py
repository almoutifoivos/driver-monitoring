"""Per-fold event-level metrics with mean +/- SD (3 fps report).

The existing event tables are pooled: they sum events and detections over the
five outer folds. That is accurate but hides how variable the event rate is
between held-out drivers. This script recomputes the same event rules per fold
and reports the mean and sample standard deviation across the five folds, while
keeping the pooled numbers for reference.

Drowsiness
    primary protocol from ``results/drowsiness_realtime``:
    ``gated_ewma_raw_drowsy_z_yawning_f1_fpr05``. Drowsy/yawn events are ground-truth runs lasting
    >= 0.8 s; a sustained prediction inside the event counts as detected.

Distraction
    final F6 gated fusion at the ``scoped_event_fa30`` threshold, selected for
    each fold without that fold's test drivers.
    Events with at least one camera-observable frame are scored; fully
    unobservable events are excluded, and mixed events are included.
    Both branches use the same sustained event rule: a predicted event must
    last >= 0.67 s (2 frames at 3 fps). Ground-truth events and alert episodes
    must last >= 0.8 s.

Rule-based rows
    the live rule system on the same folds, rows and event rules. Drowsiness
    comes from ``src/plot_rule_based_final_report.py``; distraction is scored
    here from its saved predictions on the same any-observable events.

Outputs (repo root):
    results/report_tables/event_level_3fps_mean_sd.md
    results/report_tables/event_level_3fps_mean_sd.csv
    outputs/final_report/offline/event_level_table.png

Run from deep-learning-model::

    ..\\venv-dl\\Scripts\\python.exe src\\event_level_mean_sd.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# This report is explicitly the 3 fps baseline. Apply the profile before
# wfml_config is imported so SAMPLE_FPS and the event windows are the 3 fps ones.
def _preselect_profile() -> None:
    for index, argument in enumerate(sys.argv):
        if argument == "--profile" and index + 1 < len(sys.argv):
            os.environ["WFML_SAMPLING_PROFILE"] = sys.argv[index + 1]
        elif argument.startswith("--profile="):
            os.environ["WFML_SAMPLING_PROFILE"] = argument.split("=", 1)[1]


_preselect_profile()
os.environ.setdefault("WFML_SAMPLING_PROFILE", "3fps")

from wfml_config import (
    EVENT_MIN_EVENT_SECONDS,
    SAMPLE_FPS,
)

from alarm_rule import ALARM_SAMPLES, event_mask, state_event_masks
from distraction_observable_eval import scoped_event_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
RESULTS = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
OUT_DIR = REPO_ROOT / "outputs" / "final_report" / "offline"  # PNG only
TABLES_DIR = RESULTS / "report_tables"
DIST_DIR = RESULTS / "distraction_final"
SCOPED_PREDICTIONS = DIST_DIR / "predictions.csv"
SCOPED_THRESHOLDS = DIST_DIR / "thresholds.json"
SCOPED_VARIANT = "F6_gated_ebsqrt"
SCOPED_OPERATING_POINT = "scoped_event_fa30"
# Outer-fold results of the live rule system (``hybrid/rule_live.py``).
RULE_REPORT = (
    PROJECT_ROOT / "experiments" / "rule_based_cv" / "rule_features"
    / "final_report_data.json"
)
RULE_DISTRACTION_PREDICTIONS = (
    PROJECT_ROOT / "outputs" / "rule_based_cv" / "distraction"
    / "pose_mouth_predictions.csv"
)
RULE_DISTRACTION_MODEL = "rule_pose_mouth_perfold"
AUX_LABELS = DIST_DIR / "aux_labels.csv"

PRIMARY_PROTOCOL = "gated_ewma_raw_drowsy_z_yawning_f1_fpr05"
DISTRACTION_THRESHOLD = 0.5
FOLDS = (1, 2, 3, 4, 5)


def runs(values) -> list[tuple[int, int]]:
    output = []
    start = None
    for index, value in enumerate(values):
        if value and start is None:
            start = index
        elif not value and start is not None:
            output.append((start, index - 1))
            start = None
    if start is not None:
        output.append((start, len(values) - 1))
    return output


def score_events(times, truth, prediction):
    """Return event count, detections, within-1s, lags, recoveries."""
    events = [(start, end) for start, end in runs(truth)
              if times[end] - times[start] >= EVENT_MIN_EVENT_SECONDS]
    detected = within_1s = 0
    lags: list[float] = []
    recoveries: list[float] = []
    for start, end in events:
        first = next((index for index in range(start, end + 1)
                      if prediction[index]), None)
        if first is not None:
            detected += 1
            lags.append(max(0.0, float(times[first] - times[start])))
            if times[first] <= times[start] + 1.0:
                within_1s += 1
        after = next((index for index in range(end + 1, len(prediction))
                      if not prediction[index]), None)
        if after is not None:
            recoveries.append(max(0.0, float(times[after] - times[end])))
    return len(events), detected, within_1s, lags, recoveries


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def group_by_fold_session(rows: list[dict]):
    grouped: dict[int, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[int(row["fold"])][row["session"]].append(row)
    for fold in grouped:
        for session in grouped[fold]:
            grouped[fold][session].sort(key=lambda row: int(row["frame_index"]))
    return grouped


def drowsiness_fold_metrics() -> tuple[list[dict], dict]:
    records = [row for row in read_csv(RESULTS / "drowsiness_realtime" / "records.csv")
               if row["protocol"] == PRIMARY_PROTOCOL and row["task"] == "state"]
    grouped = group_by_fold_session(records)
    per_fold = []
    pooled = {"drowsy": [0, 0, 0, [], []], "yawning": [0, 0, 0, [], []]}
    alert_episodes = 0
    false_alarms = {"drowsy": 0, "yawning": 0, "any": 0}

    for fold in FOLDS:
        sessions = grouped.get(fold, {})
        fold_counts = {name: [0, 0, 0] for name in ("drowsy", "yawning")}
        fold_lags = {"drowsy": [], "yawning": []}
        fold_recovery = {"drowsy": [], "yawning": []}
        fold_episodes = 0
        fold_false_alarms = {"drowsy": 0, "yawning": 0, "any": 0}

        for session_rows in sessions.values():
            times = [float(row["timestamp"]) for row in session_rows]
            state_true = [row["state_true"] for row in session_rows]
            state_pred = [row["state_pred"] for row in session_rows]
            gt_drowsy = [bool(int(row["y_drowsy"])) and row["m_drowsy"] == "1"
                         for row in session_rows]
            gt_yawn = [bool(int(row["y_yawning"])) and row["m_yawning_loose"] == "1"
                       for row in session_rows]
            masks = {name: np.asarray(mask, dtype=bool)
                     for name, mask in state_event_masks(state_pred).items()}
            pred_drowsy, pred_yawn = masks["drowsy"], masks["yawning"]

            for name, truth, prediction in (
                    ("drowsy", gt_drowsy, pred_drowsy),
                    ("yawning", gt_yawn, pred_yawn)):
                events, detected, within, lags, rec = score_events(
                    times, truth, prediction)
                fold_counts[name][0] += events
                fold_counts[name][1] += detected
                fold_counts[name][2] += within
                fold_lags[name].extend(lags)
                fold_recovery[name].extend(rec)
                pooled[name][0] += events
                pooled[name][1] += detected
                pooled[name][2] += within
                pooled[name][3].extend(lags)
                pooled[name][4].extend(rec)

            alert_truth = [not (drowsy or yawn)
                           for drowsy, yawn in zip(gt_drowsy, gt_yawn)]
            pred_non_alert = masks["any"]
            for start, end in runs(alert_truth):
                if times[end] - times[start] < EVENT_MIN_EVENT_SECONDS:
                    continue
                fold_episodes += 1
                fold_false_alarms["drowsy"] += int(any(pred_drowsy[start:end + 1]))
                fold_false_alarms["yawning"] += int(any(pred_yawn[start:end + 1]))
                fold_false_alarms["any"] += int(any(pred_non_alert[start:end + 1]))

        alert_episodes += fold_episodes
        for key in false_alarms:
            false_alarms[key] += fold_false_alarms[key]
        entry = {
            "fold": fold,
            "alert_episodes": fold_episodes,
            "false_alarms_drowsy": fold_false_alarms["drowsy"],
            "false_alarms_yawning": fold_false_alarms["yawning"],
            "false_alarms_any": fold_false_alarms["any"],
        }
        for name in ("drowsy", "yawning"):
            events, detected, within = fold_counts[name]
            entry[f"{name}_events"] = events
            entry[f"{name}_detected"] = detected
            entry[f"{name}_detected_rate"] = detected / events if events else float("nan")
            entry[f"{name}_within_1s_rate"] = within / events if events else float("nan")
            entry[f"{name}_median_lag"] = (float(np.median(fold_lags[name]))
                                            if fold_lags[name] else float("nan"))
            entry[f"{name}_median_recovery"] = (
                float(np.median(fold_recovery[name]))
                if fold_recovery[name] else float("nan"))
        per_fold.append(entry)

    return per_fold, {
        "pooled": pooled,
        "alert_episodes": alert_episodes,
        "false_alarms": false_alarms,
    }


def distraction_fold_metrics() -> tuple[list[dict], dict]:
    rows = [row for row in read_csv(RESULTS / "predictions_face_aux.csv")
            if row["task"] == "distraction" and row["m_distracted"] == "1"]
    grouped = group_by_fold_session(rows)
    per_fold = []
    pooled = {"events": 0, "detected": 0, "within_1s": 0, "episodes": 0,
              "false_alarms": 0, "lags": []}

    for fold in FOLDS:
        events = detected = within_1s = episodes = false_alarms = 0
        lags: list[float] = []
        for session_rows in grouped.get(fold, {}).values():
            times = [float(row["timestamp"]) for row in session_rows]
            truth = [row["y_distracted"] == "1" for row in session_rows]
            prediction = [float(row["p_distracted_smooth"]) >= DISTRACTION_THRESHOLD
                          for row in session_rows]
            prediction = np.asarray(event_mask(prediction, "distracted"), dtype=bool)
            fold_events, fold_detected, fold_within, fold_lags, _ = score_events(
                times, truth, prediction)
            events += fold_events
            detected += fold_detected
            within_1s += fold_within
            lags.extend(fold_lags)
            for start, end in runs([not value for value in truth]):
                if times[end] - times[start] < EVENT_MIN_EVENT_SECONDS:
                    continue
                episodes += 1
                false_alarms += bool(prediction[start:end + 1].any())
        per_fold.append({
            "fold": fold,
            "events": events,
            "detected": detected,
            "event_recall": detected / events if events else float("nan"),
            "within_1s_rate": within_1s / events if events else float("nan"),
            "episodes": episodes,
            "false_alarms": false_alarms,
            "false_alarm_rate": false_alarms / episodes if episodes else float("nan"),
            "median_lag": float(np.median(lags)) if lags else float("nan"),
        })
        pooled["events"] += events
        pooled["detected"] += detected
        pooled["within_1s"] = pooled.get("within_1s", 0) + within_1s
        pooled["episodes"] += episodes
        pooled["false_alarms"] += false_alarms
        pooled["lags"].extend(lags)

    return per_fold, pooled


def distraction_scoped_fold_metrics() -> tuple[list[dict], list[dict], float]:
    """Per-fold event metrics on the any-observable-frame distraction target.

    An event is scored if at least one of its frames has a camera-observable
    cue; fully unobservable events are excluded and mixed events are included.
    Rates are averaged across the five seeds within each fold and summarised
    with the sample SD across the 25 held-out fold×seed cells.  Counts are
    taken from the first seed (42) so the confusion-matrix numerators match
    the committed final report.
    """
    thresholds = json.loads(SCOPED_THRESHOLDS.read_text(encoding="utf-8"))
    rows = []
    with SCOPED_PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] != SCOPED_VARIANT or row.get("split") != "test":
                continue
            rows.append({
                "seed": int(row["seed"]),
                "fold": int(row["fold"]),
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "m_scorable": int(row["m_scorable"]),
                "y_unobservable": int(row["y_unobservable"]),
                "p_smooth": float(row["p_smooth"]),
            })
    scorable = {
        (row["session"], row["frame_index"]):
            (row["m_scorable"], row["y_unobservable"])
        for row in rows
    }

    seeds = sorted({row["seed"] for row in rows})
    cells = []
    thresholds_used = []
    for seed in seeds:
        for fold in FOLDS:
            threshold = float(thresholds[SCOPED_VARIANT][str(seed)]["nested"]
                              [str(fold)][SCOPED_OPERATING_POINT])
            thresholds_used.append(threshold)
            fold_rows = [row for row in rows
                         if row["seed"] == seed and row["fold"] == fold]
            fold_rows.sort(key=lambda row: (row["session"], row["frame_index"]))
            scores = np.asarray([row["p_smooth"] for row in fold_rows],
                                dtype=np.float64)
            prediction = (scores >= threshold).astype(np.int64)
            report = scoped_event_metrics(fold_rows, prediction, scorable, strict=False)
            cells.append({
                "seed": seed,
                "fold": fold,
                "events": report["events"],
                "detected": report["detected"],
                "event_recall": report["event_recall"],
                "within_1s_rate": report["within_1s"],
                "episodes": report["episodes"],
                "false_alarms": report["false_alarms"],
                "false_alarm_rate": report["false_alarm_rate"],
                "median_lag": report["median_lag"],
            })

    first_seed = seeds[0] if seeds else None
    per_fold = []
    for fold in FOLDS:
        subset = [row for row in cells if row["fold"] == fold]
        first = next((row for row in subset if row["seed"] == first_seed), None)
        if not subset or first is None:
            continue
        # Per-fold detail is seed 42 so the counts and rates in each row refer
        # to the same predictions.  The summary table above uses all 25 cells.
        per_fold.append({
            "fold": fold,
            "events": first["events"],
            "detected": first["detected"],
            "episodes": first["episodes"],
            "false_alarms": first["false_alarms"],
            "event_recall": first["event_recall"],
            "within_1s_rate": first["within_1s_rate"],
            "false_alarm_rate": first["false_alarm_rate"],
            "median_lag": first["median_lag"],
        })
    threshold_mean = statistics.mean(thresholds_used) if thresholds_used else float("nan")
    return per_fold, cells, threshold_mean


def mean_sd(values) -> tuple[float, float]:
    clean = [float(value) for value in values if value == value]
    if not clean:
        return float("nan"), float("nan")
    if len(clean) == 1:
        return clean[0], 0.0
    return statistics.mean(clean), statistics.stdev(clean)


def fmt_pair(mean: float, sd: float, digits: int = 3) -> str:
    if mean != mean:
        return "-"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def rule_event_rows() -> dict:
    """Per-fold drowsy/yawning event means and pooled counts of the live rules."""
    if not RULE_REPORT.is_file():
        raise SystemExit(
            f"missing live-rule results: {RULE_REPORT}. "
            "Run src/plot_rule_based_final_report.py first."
        )
    data = json.loads(RULE_REPORT.read_text(encoding="utf-8"))["drowsiness"]
    output = {}
    for name in ("drowsy", "yawning"):
        output[name] = {
            "events": int(data["pooled"][f"event_{name}_events"]),
            "detected": int(data["pooled"][f"event_{name}_detected"]),
            "episodes": int(data["pooled"]["event_alert_episodes"]),
            "false_alarms": int(data["pooled"][f"event_false_alarms_{name}"]),
            "event_recall": tuple(data["fold_ms"][f"event_{name}_recall"]),
            "within_1s_rate": tuple(
                data["fold_ms"][f"event_{name}_within_1s_rate"]),
            "false_alarm_rate": tuple(
                data["fold_ms"][f"event_{name}_false_alarm_rate"]),
        }
    return output


def rule_distraction_event_rows() -> dict:
    """Any-observable event metrics of the live distraction rule.

    The final-report distraction event table uses the any-observable scope
    (776 events), so the rule is scored on the same scope for comparability.
    """
    if not RULE_DISTRACTION_PREDICTIONS.is_file():
        raise SystemExit(
            f"missing rule-based distraction predictions: "
            f"{RULE_DISTRACTION_PREDICTIONS}. Run src/rule_pose_mouth.py first."
        )
    with AUX_LABELS.open(newline="", encoding="utf-8") as handle:
        scorable = {
            (row["session"], int(row["frame_index"])):
                (int(row["m_scorable"]), int(row["y_unobservable"]))
            for row in csv.DictReader(handle)
        }
    by_fold: dict[int, list[dict]] = defaultdict(list)
    with RULE_DISTRACTION_PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["model"] != RULE_DISTRACTION_MODEL or row["mode"] != "native":
                continue
            by_fold[int(row["fold"])].append({
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "prediction": int(row["state_pred"]),
            })
    if sorted(by_fold) != list(FOLDS):
        raise SystemExit(f"live distraction rule covers folds {sorted(by_fold)}")
    reports = []
    for fold in FOLDS:
        rows = sorted(by_fold[fold],
                      key=lambda row: (row["session"], row["frame_index"]))
        prediction = np.asarray([row["prediction"] for row in rows],
                                dtype=np.int64)
        reports.append(scoped_event_metrics(rows, prediction, scorable,
                                            strict=False))
    return {
        "events": sum(report["events"] for report in reports),
        "detected": sum(report["detected"] for report in reports),
        "episodes": sum(report["episodes"] for report in reports),
        "false_alarms": sum(report["false_alarms"] for report in reports),
        "event_recall": mean_sd([report["event_recall"] for report in reports]),
        "within_1s_rate": mean_sd([report["within_1s"] for report in reports]),
        "false_alarm_rate": mean_sd([report["false_alarm_rate"]
                                     for report in reports]),
        "median_lag": mean_sd([report["median_lag"] for report in reports]),
    }


def rule_pooled(values: dict, metric: str):
    """Pooled rate from the counts; blank for rates without a stored count."""
    if metric == "event_recall":
        return values["detected"] / max(values["events"], 1)
    if metric == "false_alarm_rate":
        return values["false_alarms"] / max(values["episodes"], 1)
    return ""


def write_figure(rows: list[dict],
                 rule: dict, rule_distraction: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    drowsy = next(row for row in rows if row["group"] == "drowsiness")
    scoped = next(row for row in rows if row["group"] == "distraction_scoped")
    cell_text = [
        ["Drowsy — CNN",
         fmt_pair(drowsy["detected_rate"][0], drowsy["detected_rate"][1]),
         fmt_pair(drowsy["within_1s_rate"][0], drowsy["within_1s_rate"][1]),
         fmt_pair(drowsy["drowsy_false_alarm_rate"][0],
                  drowsy["drowsy_false_alarm_rate"][1])],
        ["Yawning — CNN",
         fmt_pair(drowsy["yawning_detected_rate"][0], drowsy["yawning_detected_rate"][1]),
         fmt_pair(drowsy["yawning_within_1s_rate"][0], drowsy["yawning_within_1s_rate"][1]),
         fmt_pair(drowsy["yawning_false_alarm_rate"][0],
                  drowsy["yawning_false_alarm_rate"][1])],
        ["Distracted — CNN",
         fmt_pair(scoped["event_recall"][0], scoped["event_recall"][1]),
         fmt_pair(scoped["within_1s_rate"][0], scoped["within_1s_rate"][1]),
         fmt_pair(scoped["false_alarm_rate"][0], scoped["false_alarm_rate"][1])],
    ]
    row_styles = ["cnn_state", "cnn_state", "cnn_distraction"]
    for label, values in (("Drowsy — EAR/MAR system", rule["drowsy"]),
                          ("Yawning — EAR/MAR system", rule["yawning"]),
                          ("Distracted — EAR/MAR system", rule_distraction)):
        cell_text.append([
            label,
            fmt_pair(*values["event_recall"]),
            fmt_pair(*values["within_1s_rate"]),
            fmt_pair(*values["false_alarm_rate"]),
        ])
        row_styles.append("rule_state")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure = plt.figure(figsize=(14.6, 5.9))
    figure.patch.set_facecolor("white")
    axis = figure.add_axes([0.0, 0.0, 1.0, 1.0])
    axis.set_axis_off()
    table = axis.table(
        cellText=cell_text,
        colLabels=["Event",
                   "Event recall\n(mean ± SD)",
                   "Within 1 s\n(mean ± SD)",
                   "False alarms\n(mean ± SD)"],
        cellLoc="center",
        colWidths=[0.37, 0.21, 0.21, 0.21],
        bbox=[0.0, 0.01, 1.0, 0.97],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.0)
    for column in range(4):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
    for row_index, style in enumerate(row_styles, start=1):
        for column in range(4):
            if (row_index, column) not in table.get_celld():
                continue
            cell = table[row_index, column]
            cell.set_facecolor("#eef3f8" if style == "rule_state" else "white")
            cell.set_edgecolor("#cfcfcf")
            if column == 0:
                cell.set_text_props(
                    ha="left", fontweight="bold",
                    style="italic" if style.endswith("baseline") else "normal")
    figure.suptitle("CNN and EAR/MAR system - Event Level", y=1.05, fontsize=15,
                    fontweight="bold", color="#1f2d3d")
    figure.savefig(OUT_DIR / "event_level_table.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)


def draw_event_confusion(axis, matrix: np.ndarray, labels: list[str],
                         predicted: tuple[str, str] = ("Predicted\nevent",
                                                       "Predicted\nalert")) -> None:
    """Draw a row-normalised 2x2 event matrix (values already sum to one)."""
    axis.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(2))
    axis.set_yticks(range(2))
    axis.set_xticklabels(list(predicted), fontsize=9)
    axis.set_yticklabels(labels, fontsize=9)
    axis.set_xlabel("Predicted", fontsize=9)
    axis.set_ylabel("True", fontsize=9)
    for row in range(2):
        for column in range(2):
            color = "white" if matrix[row, column] > 0.55 else "black"
            axis.text(column, row,
                      f"{100.0 * matrix[row, column]:.1f}%",
                      ha="center", va="center", fontsize=9, color=color)
    for spine in axis.spines.values():
        spine.set_visible(False)


def write_event_confusion_figure(rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    drowsy = next(row for row in rows if row["group"] == "drowsiness")
    scoped = next(row for row in rows if row["group"] == "distraction_scoped")
    # Every matrix: alert first.
    drowsy_matrix = np.asarray([
        [1.0 - drowsy["drowsy_false_alarm_rate"][0],
         drowsy["drowsy_false_alarm_rate"][0]],
        [1.0 - drowsy["detected_rate"][0], drowsy["detected_rate"][0]],
    ], dtype=float)
    dist_matrix = np.asarray([
        [1.0 - scoped["false_alarm_rate"][0], scoped["false_alarm_rate"][0]],
        [1.0 - scoped["event_recall"][0], scoped["event_recall"][0]],
    ], dtype=float)

    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    draw_event_confusion(
        axes[0], drowsy_matrix, ["Alert episode", "Drowsy event"],
        ("Predicted\nalert", "Predicted\ndrowsy"))
    draw_event_confusion(
        axes[1], dist_matrix, ["Alert episode", "Distracted event"],
        ("Predicted\nalert", "Predicted\ndistracted"))
    figure.suptitle("CNN - Event Level", fontsize=14, fontweight="bold",
                    color="#1f2d3d")
    figure.tight_layout()
    figure.savefig(OUT_DIR / "event_level_confusion.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=str, default="3fps",
                        choices=("3fps", "10fps"))
    parser.add_argument("--out", type=Path, default=TABLES_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    drowsy_folds, drowsy_pooled = drowsiness_fold_metrics()
    scoped_folds, scoped_cells, scoped_threshold = distraction_scoped_fold_metrics()

    def series(fold_rows, key):
        return [row[key] for row in fold_rows]

    drowsy_events = sum(row["drowsy_events"] for row in drowsy_folds)
    yawn_events = sum(row["yawning_events"] for row in drowsy_folds)
    drowsy_detected = sum(row["drowsy_detected"] for row in drowsy_folds)
    yawn_detected = sum(row["yawning_detected"] for row in drowsy_folds)
    drowsy_alert_episodes = sum(row["alert_episodes"] for row in drowsy_folds)
    drowsy_false_alarms = sum(row["false_alarms_drowsy"] for row in drowsy_folds)
    yawn_false_alarms = sum(row["false_alarms_yawning"] for row in drowsy_folds)

    rows = [
        {
            "group": "drowsiness",
            "events": drowsy_events,
            "detected": drowsy_detected,
            "detected_rate": mean_sd(series(drowsy_folds, "drowsy_detected_rate")),
            "within_1s_rate": mean_sd(series(drowsy_folds, "drowsy_within_1s_rate")),
            "median_lag": mean_sd(series(drowsy_folds, "drowsy_median_lag")),
            "yawning_events": yawn_events,
            "yawning_detected": yawn_detected,
            "yawning_detected_rate": mean_sd(series(drowsy_folds, "yawning_detected_rate")),
            "yawning_within_1s_rate": mean_sd(series(drowsy_folds, "yawning_within_1s_rate")),
            "yawning_median_lag": mean_sd(series(drowsy_folds, "yawning_median_lag")),
            "alert_episodes": drowsy_alert_episodes,
            "drowsy_false_alarms": drowsy_false_alarms,
            "yawn_false_alarms": yawn_false_alarms,
            "drowsy_false_alarm_rate": mean_sd([
                row["false_alarms_drowsy"] / row["alert_episodes"]
                if row["alert_episodes"] else float("nan")
                for row in drowsy_folds]),
            "yawning_false_alarm_rate": mean_sd([
                row["false_alarms_yawning"] / row["alert_episodes"]
                if row["alert_episodes"] else float("nan")
                for row in drowsy_folds]),
            "any_false_alarm_rate": mean_sd([
                row["false_alarms_any"] / row["alert_episodes"]
                if row["alert_episodes"] else float("nan")
                for row in drowsy_folds]),
        },
        {
            "group": "distraction_scoped",
            "events": sum(row["events"] for row in scoped_folds),
            "detected": sum(row["detected"] for row in scoped_folds),
            "episodes": sum(row["episodes"] for row in scoped_folds),
            "false_alarms": sum(row["false_alarms"] for row in scoped_folds),
            # 25 held-out fold x seed cells: the deployment-relevant spread.
            "event_recall": mean_sd(series(scoped_cells, "event_recall")),
            "within_1s_rate": mean_sd(series(scoped_cells, "within_1s_rate")),
            "false_alarm_rate": mean_sd(series(scoped_cells, "false_alarm_rate")),
            "median_lag": mean_sd(series(scoped_cells, "median_lag")),
            "threshold": scoped_threshold,
        },
    ]
    rule = rule_event_rows()
    rule_distraction = rule_distraction_event_rows()

    lines = [
        "# Event-level metrics at 3 fps (per-fold mean ± SD)",
        "",
        "The pooled event tables sum events over the five outer folds. The numbers",
        "below are the mean and sample SD of the per-fold event rates, so fold",
        "variance is visible instead of hidden by the pooling.",
        "",
        "All systems use the alarm rule of the live system. An alarm needs "
        f"{ALARM_SAMPLES['drowsy']} samples in a row for drowsy and",
        f"{ALARM_SAMPLES['yawning']} for yawning and distraction (3 fps), and "
        "counts from the sample that confirms it. Ground-truth events",
        f"and alert episodes must last >= {EVENT_MIN_EVENT_SECONDS:.1f} s.",
        "Drowsiness uses the primary `"
        f"{PRIMARY_PROTOCOL}` protocol. Distraction uses the F6 gated model on "
        "events with at least one camera-observable frame (mixed events "
        "included). CNN distraction rates are mean ± sample SD across the 25 "
        "held-out fold×seed cells; counts are seed 42.",
        "",
        "## Drowsiness — CNN",
        "",
        "| Event | Folds | Detected (n) | Event recall | Within 1 s | FA episodes (n) | False alarms | Median lag (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        f"| Drowsy | 5 | {drowsy_detected}/{drowsy_events} | "
        f"{fmt_pair(*rows[0]['detected_rate'])} | "
        f"{fmt_pair(*rows[0]['within_1s_rate'])} | "
        f"{drowsy_false_alarms}/{drowsy_alert_episodes} | "
        f"{fmt_pair(*rows[0]['drowsy_false_alarm_rate'])} | "
        f"{fmt_pair(*rows[0]['median_lag'])} |",
        f"| Yawning | 5 | {yawn_detected}/{yawn_events} | "
        f"{fmt_pair(*rows[0]['yawning_detected_rate'])} | "
        f"{fmt_pair(*rows[0]['yawning_within_1s_rate'])} | "
        f"{yawn_false_alarms}/{drowsy_alert_episodes} | "
        f"{fmt_pair(*rows[0]['yawning_false_alarm_rate'])} | "
        f"{fmt_pair(*rows[0]['yawning_median_lag'])} |",
        "",
        f"False alarms are the fraction of alert episodes (>= "
        f"{EVENT_MIN_EVENT_SECONDS:.1f} s) flagged as that event type. The "
        f"state-level any-non-alert rate is "
        f"{fmt_pair(*rows[0]['any_false_alarm_rate'])}.",
        "",
        f"Pooled reference: drowsy "
        f"{drowsy_pooled['pooled']['drowsy'][1]}/{drowsy_pooled['pooled']['drowsy'][0]} "
        f"({drowsy_pooled['pooled']['drowsy'][1] / max(drowsy_pooled['pooled']['drowsy'][0], 1):.3f}), "
        f"yawning "
        f"{drowsy_pooled['pooled']['yawning'][1]}/{drowsy_pooled['pooled']['yawning'][0]} "
        f"({drowsy_pooled['pooled']['yawning'][1] / max(drowsy_pooled['pooled']['yawning'][0], 1):.3f}).",
        "",
        "## Drowsiness — rule-based system",
        "",
        "The live rule system uses the same driver folds, rows, labels and event "
        "rules. It reads every video frame (29.76 fps) and is scored on the 3 fps "
        "rows.",
        "",
        "| Event | Folds | Detected (n) | Event recall | Within 1 s | FA episodes (n) | False alarms |",
        "|---|---|---:|---:|---:|---:|---:|",
        *(f"| {label} | 5 | {rule[name]['detected']}/{rule[name]['events']} | "
          f"{fmt_pair(*rule[name]['event_recall'])} | "
          f"{fmt_pair(*rule[name]['within_1s_rate'])} | "
          f"{rule[name]['false_alarms']}/{rule[name]['episodes']} | "
          f"{fmt_pair(*rule[name]['false_alarm_rate'])} |"
          for name, label in (("drowsy", "Drowsy"), ("yawning", "Yawning"))),
        "",
        "## Distraction",
        "",
        f"Primary target: distraction events with at least one camera-observable "
        f"frame ({rows[1]['events']} events; fully unobservable events excluded).",
        "",
        "| Event | Rule | Detected (n) | Event recall | Within 1 s | FA episodes (n) | False-alarm rate | Median lag (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        f"| Distracted — CNN | {ALARM_SAMPLES['distracted']} samples | "
        f"{rows[1]['detected']}/{rows[1]['events']} | "
        f"{fmt_pair(*rows[1]['event_recall'])} | "
        f"{fmt_pair(*rows[1]['within_1s_rate'])} | "
        f"{rows[1]['false_alarms']}/{rows[1]['episodes']} | "
        f"{fmt_pair(*rows[1]['false_alarm_rate'])} | "
        f"{fmt_pair(*rows[1]['median_lag'])} |",
        f"| Distracted — rule-based | {ALARM_SAMPLES['distracted']} samples | "
        f"{rule_distraction['detected']}/{rule_distraction['events']} | "
        f"{fmt_pair(*rule_distraction['event_recall'])} | "
        f"{fmt_pair(*rule_distraction['within_1s_rate'])} | "
        f"{rule_distraction['false_alarms']}/{rule_distraction['episodes']} | "
        f"{fmt_pair(*rule_distraction['false_alarm_rate'])} | "
        f"{fmt_pair(*rule_distraction['median_lag'])} |",
        "",
        "The rule-based row is the live rule (head pose or mouth activity), "
        "scored on the same events; its rates are mean ± sample SD across the "
        "five folds.",
        "",
        f"CNN distraction threshold: {scoped_threshold:.2f} (mean over folds "
        "and seeds), selected for each fold without its test drivers.",
        "CNN distraction counts and per-fold detail are seed 42; its rate "
        "intervals are mean ± sample SD across the 25 held-out "
        "fold×seed cells.",
        "",
        "## Per-fold detail (CNN)",
        "",
        "| Fold | Drowsy events | Drowsy detected | Yawn events | Yawn detected | Alert episodes | Drowsy FA | Yawn FA |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in drowsy_folds:
        lines.append(
            f"| {row['fold']} | {row['drowsy_events']} | "
            f"{row['drowsy_detected']} ({row['drowsy_detected_rate']:.3f}) | "
            f"{row['yawning_events']} | "
            f"{row['yawning_detected']} ({row['yawning_detected_rate']:.3f}) | "
            f"{row['alert_episodes']} | {row['false_alarms_drowsy']} | "
            f"{row['false_alarms_yawning']} |")
    lines += [
        "",
        "### Any-observable per-fold detail",
        "",
        "| Fold | Scorable events | Detected | Event recall | Within 1 s | Alert episodes | FA episodes |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in scoped_folds:
        lines.append(
            f"| {row['fold']} | {row['events']} | {row['detected']} "
            f"| {row['event_recall']:.3f} | {row['within_1s_rate']:.3f} "
            f"| {row['episodes']} "
            f"| {row['false_alarms']} ({row['false_alarm_rate']:.3f}) |")

    (args.out / "event_level_3fps_mean_sd.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")

    with (args.out / "event_level_3fps_mean_sd.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "metric", "mean", "sd", "pooled"])
        writer.writerow(["drowsiness", "drowsy_detected_rate",
                         rows[0]["detected_rate"][0], rows[0]["detected_rate"][1],
                         drowsy_pooled["pooled"]["drowsy"][1] / max(drowsy_pooled["pooled"]["drowsy"][0], 1)])
        writer.writerow(["drowsiness", "yawning_detected_rate",
                         rows[0]["yawning_detected_rate"][0], rows[0]["yawning_detected_rate"][1],
                         drowsy_pooled["pooled"]["yawning"][1] / max(drowsy_pooled["pooled"]["yawning"][0], 1)])
        writer.writerow(["drowsiness", "drowsy_within_1s_rate",
                         rows[0]["within_1s_rate"][0], rows[0]["within_1s_rate"][1],
                         drowsy_pooled["pooled"]["drowsy"][2] / max(drowsy_pooled["pooled"]["drowsy"][0], 1)])
        writer.writerow(["drowsiness", "yawning_within_1s_rate",
                         rows[0]["yawning_within_1s_rate"][0], rows[0]["yawning_within_1s_rate"][1],
                         drowsy_pooled["pooled"]["yawning"][2] / max(drowsy_pooled["pooled"]["yawning"][0], 1)])
        writer.writerow(["drowsiness", "drowsy_false_alarm_rate",
                         rows[0]["drowsy_false_alarm_rate"][0],
                         rows[0]["drowsy_false_alarm_rate"][1],
                         drowsy_pooled["false_alarms"]["drowsy"] / max(drowsy_pooled["alert_episodes"], 1)])
        writer.writerow(["drowsiness", "yawning_false_alarm_rate",
                         rows[0]["yawning_false_alarm_rate"][0],
                         rows[0]["yawning_false_alarm_rate"][1],
                         drowsy_pooled["false_alarms"]["yawning"] / max(drowsy_pooled["alert_episodes"], 1)])
        writer.writerow(["drowsiness", "any_false_alarm_rate",
                         rows[0]["any_false_alarm_rate"][0],
                         rows[0]["any_false_alarm_rate"][1],
                         drowsy_pooled["false_alarms"]["any"] / max(drowsy_pooled["alert_episodes"], 1)])
        writer.writerow(["distraction_scoped", "event_recall",
                         rows[1]["event_recall"][0], rows[1]["event_recall"][1],
                         rows[1]["detected"] / max(rows[1]["events"], 1)])
        within_pooled = (
            sum(row["within_1s_rate"] * row["events"] for row in scoped_folds)
            / max(sum(row["events"] for row in scoped_folds), 1)
        )
        writer.writerow(["distraction_scoped", "within_1s_rate",
                         rows[1]["within_1s_rate"][0], rows[1]["within_1s_rate"][1],
                         within_pooled])
        writer.writerow(["distraction_scoped", "false_alarm_rate",
                         rows[1]["false_alarm_rate"][0], rows[1]["false_alarm_rate"][1],
                         rows[1]["false_alarms"] / max(rows[1]["episodes"], 1)])
        for metric in ("event_recall", "within_1s_rate", "false_alarm_rate"):
            writer.writerow(["distraction_rule", metric,
                             *rule_distraction[metric], rule_pooled(rule_distraction, metric)])
        for name in ("drowsy", "yawning"):
            for metric, label in (("event_recall", "detected_rate"),
                                  ("within_1s_rate", "within_1s_rate"),
                                  ("false_alarm_rate", "false_alarm_rate")):
                writer.writerow(["drowsiness_rule", f"{name}_{label}",
                                 *rule[name][metric], rule_pooled(rule[name], metric)])


    try:
        write_figure(rows, rule, rule_distraction)
        write_event_confusion_figure(rows)
    except Exception as error:
        print(f"figure skipped: {error}")

    print("\n".join(lines))
    print(f"\nWrote {OUT_DIR / 'event_level_table.png'}")
    print(f"Wrote {OUT_DIR / 'event_level_confusion.png'}")
    print(f"Wrote {args.out / 'event_level_3fps_mean_sd.md'}")
    print(f"Wrote {args.out / 'event_level_3fps_mean_sd.csv'}")


if __name__ == "__main__":
    main()


