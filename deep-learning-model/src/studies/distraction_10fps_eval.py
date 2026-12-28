"""Distraction branch at the higher sampling rate (Option A).

Consumes the per-frame probabilities written by ``src/stream_10fps.py`` and
re-evaluates the deployed face-crop distraction branch:

* the smoothing window is rescaled with the sampling profile (2 -> 5 frames,
  both 0.5 s);
* the fixed 0.5 operating point is re-evaluated;
* inner-validation F1 and FPR-budget thresholds are recomputed at the new rate;
* event recall / false-alarm episodes use the shared sustained-event rule.

No outer-test labels are used for threshold selection. The 3 fps artifacts are
not touched; everything is written under ``distraction_face_threshold_10fps``.

Run from deep-learning-model::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_10fps_eval.py --profile 10fps
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import os
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

# Apply --profile before wfml_config is imported.
def _preselect_profile() -> None:
    for index, argument in enumerate(sys.argv):
        if argument == "--profile" and index + 1 < len(sys.argv):
            os.environ["WFML_SAMPLING_PROFILE"] = sys.argv[index + 1]
        elif argument.startswith("--profile="):
            os.environ["WFML_SAMPLING_PROFILE"] = argument.split("=", 1)[1]
    os.environ.setdefault("WFML_SAMPLING_PROFILE", "10fps")


_preselect_profile()

import numpy as np

from drowsiness_realtime_eval import load_stream_rows
from wfml_config import (
    DISTRACTION_THRESHOLD_DIR,
    EVENT_MIN_EVENT_SECONDS,
    EVENT_MIN_PRED_FRAMES,
    EVENT_MIN_PRED_SECONDS,
    FOLDS_PATH,
    SAMPLING_PROFILE,
    SAMPLE_FPS,
    STREAM_DIR,
    THRESHOLD_GRID,
    WINDOW_FRAMES,
)
from wfml_metrics import (
    auroc,
    average_precision,
    best_threshold,
    multiclass_report,
    smooth_by_session,
)

CLASSES = ("alert", "distracted")
FOLDS = (1, 2, 3, 4, 5)
SUSTAINED_SECONDS = 1.0

OUT_DIR = DISTRACTION_THRESHOLD_DIR


def tune(y, scores, grid, metric):
    y = np.asarray(y, dtype=np.int64)
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return 0.5
    cut, _ = best_threshold(y, scores, grid, metric=metric)
    return float(cut)


def tune_f1_fpr(y, scores, grid, budget):
    y = np.asarray(y, dtype=np.int64)
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return 0.5
    best_f1 = -1.0
    best_cut = 0.5
    for cut in grid:
        pred = np.asarray(scores) >= cut
        tp = int(((y == 1) & pred).sum())
        fp = int(((y == 0) & pred).sum())
        fn = int(((y == 1) & ~pred).sum())
        tn = int(((y == 0) & ~pred).sum())
        fpr = fp / max(fp + tn, 1)
        if fpr > budget:
            continue
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        if f1 > best_f1:
            best_f1 = f1
            best_cut = float(cut)
    return best_cut


def frame_metrics(y, scores, threshold):
    y = np.asarray(y, dtype=np.int64)
    pred = (np.asarray(scores, dtype=np.float64) >= threshold).astype(np.int64)
    report = multiclass_report(y, pred, CLASSES)
    matrix = np.asarray(report["confusion_matrix"], dtype=np.int64)
    tn, fp = int(matrix[0, 0]), int(matrix[0, 1])
    fn, tp = int(matrix[1, 0]), int(matrix[1, 1])
    return {
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro_f1"]),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "auc": float(auroc(y, scores)),
        "ap": float(average_precision(y, scores)),
    }


def runs(values):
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


def sustained(pred, min_frames):
    mask = np.zeros(len(pred), dtype=bool)
    for start, end in runs(pred):
        if end - start + 1 >= min_frames:
            mask[start:end + 1] = True
    return mask


def build_groups(records):
    by_session = defaultdict(list)
    for row in records:
        by_session[(row["fold"], row["session"])].append(row)
    groups = []
    for (fold, session), rows in sorted(by_session.items()):
        rows.sort(key=lambda row: row["frame_index"])
        times = np.asarray([row["timestamp"] for row in rows], dtype=np.float64)
        truth = np.asarray([row["y_distracted"] for row in rows], dtype=bool)
        groups.append({
            "fold": fold,
            "session": session,
            "times": times,
            "truth": truth,
            "p_distracted": np.asarray([row["p_distracted"] for row in rows]),
            "p_distracted_smooth": np.asarray(
                [row["p_distracted_smooth"] for row in rows]),
            "events": [(a, b) for a, b in runs(truth)
                       if times[b] - times[a] >= EVENT_MIN_EVENT_SECONDS],
            "episodes": [(a, b) for a, b in runs(~truth)
                         if times[b] - times[a] >= EVENT_MIN_EVENT_SECONDS],
        })
    return groups


def event_summary(groups, field, threshold, min_frames):
    events = detected = episodes = false_alarms = 0
    lags = []
    for group in groups:
        times = group["times"]
        pred = sustained(group[field] >= threshold, min_frames)
        for start, end in group["events"]:
            events += 1
            if pred[start:end + 1].any():
                detected += 1
                first = int(np.argmax(pred[start:end + 1])) + start
                lags.append(max(0.0, float(times[first] - times[start])))
        for start, end in group["episodes"]:
            episodes += 1
            false_alarms += bool(pred[start:end + 1].any())
    return {
        "events": events,
        "detected": detected,
        "recall": detected / max(events, 1),
        "episodes": episodes,
        "false_alarms": false_alarms,
        "fa_rate": false_alarms / max(episodes, 1),
        "median_lag": float(np.median(lags)) if lags else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=str, default=SAMPLING_PROFILE,
                        choices=("3fps", "10fps"))
    parser.add_argument("--probabilities", type=Path, default=STREAM_DIR)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))["folds"]
    all_rows = load_stream_rows(args.probabilities)
    rows = [row for row in all_rows if row["m_distraction"] == 1]
    print(f"Profile: {SAMPLING_PROFILE} ({SAMPLE_FPS:.2f} Hz) | "
          f"distraction rows: {len(rows)} | window: {WINDOW_FRAMES} | out: {args.out}")

    conditions = ("raw_050", "raw_f1", "raw_fpr05", "raw_fpr10")
    fold_metrics = {name: [] for name in conditions}
    thresholds = []
    records = []

    for fold in FOLDS:
        info = folds[str(fold)]
        inner = [row for row in rows
                 if row["driver"] in info["inner_val_drivers"] and row["has_face"]]
        test = [row for row in rows
                if row["driver"] in info["test_drivers"] and row["has_face"]]
        if not inner or not test:
            continue
        key = f"p_dist_f{fold}"
        inner_raw = np.asarray([row[key] for row in inner], dtype=np.float64)
        test_raw = np.asarray([row[key] for row in test], dtype=np.float64)
        inner_smooth = smooth_by_session(inner, inner_raw, WINDOW_FRAMES)
        test_smooth = smooth_by_session(test, test_raw, WINDOW_FRAMES)
        inner_y = np.asarray([row["y_distracted"] for row in inner], dtype=np.int64)
        test_y = np.asarray([row["y_distracted"] for row in test], dtype=np.int64)

        cuts = {
            "raw_050": 0.5,
            "raw_f1": tune(inner_y, inner_smooth, THRESHOLD_GRID, "f1"),
            "raw_fpr05": tune_f1_fpr(inner_y, inner_smooth, THRESHOLD_GRID, 0.05),
            "raw_fpr10": tune_f1_fpr(inner_y, inner_smooth, THRESHOLD_GRID, 0.10),
        }
        thresholds.append({"fold": fold, "window_frames": WINDOW_FRAMES,
                           **{k: round(v, 4) for k, v in cuts.items()}})
        for condition in conditions:
            fold_metrics[condition].append(
                frame_metrics(test_y, test_smooth, cuts[condition]))

        for position, row in enumerate(test):
            records.append({
                "fold": fold, "driver": row["driver"], "session": row["session"],
                "frame_index": row["frame_index"], "timestamp": row["timestamp"],
                "y_distracted": int(row["y_distracted"]),
                "m_distracted": int(row["m_distracted"]),
                "p_distracted": float(test_raw[position]),
                "p_distracted_smooth": float(test_smooth[position]),
            })

    if not records:
        raise SystemExit(
            f"No distraction test rows found in {args.probabilities}. "
            "Run src/stream_10fps.py first.")

    summary = []
    labels = {
        "raw_050": "Smoothed, fixed 0.5",
        "raw_f1": "Smoothed, inner F1",
        "raw_fpr05": "Smoothed, inner FPR <= 5%",
        "raw_fpr10": "Smoothed, inner FPR <= 10%",
    }
    for condition in conditions:
        metrics = fold_metrics[condition]
        entry = {"condition": labels[condition], "fold_count": len(metrics)}
        for key in ("accuracy", "macro_f1", "precision", "recall", "fpr", "auc", "ap"):
            values = [float(row[key]) for row in metrics]
            entry[f"{key}_mean"] = stats.mean(values) if values else float("nan")
            entry[f"{key}_sd"] = stats.stdev(values) if len(values) > 1 else 0.0
        summary.append(entry)

    with (args.out / "thresholds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(thresholds[0].keys()))
        writer.writeheader()
        writer.writerows(thresholds)
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    with (args.out / "predictions_distraction.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    groups = build_groups(records)
    fixed = next(row for row in summary if row["condition"] == labels["raw_050"])
    events_config = event_summary(groups, "p_distracted_smooth", 0.5,
                                  EVENT_MIN_PRED_FRAMES)
    events_1s = event_summary(groups, "p_distracted_smooth", 0.5,
                              max(1, int(round(SUSTAINED_SECONDS * SAMPLE_FPS))))

    lines = [
        "# Distraction face-crop at " + f"{SAMPLE_FPS:.1f} Hz sampling",
        "",
        f"Sampling profile: `{SAMPLING_PROFILE}`. Smoothing window: "
        f"{WINDOW_FRAMES} frames ({WINDOW_FRAMES / SAMPLE_FPS:.2f} s). "
        "Thresholds are tuned on inner-validation drivers only.",
        "",
        "| Condition | Accuracy | Macro-F1 | Precision | Recall | FPR | AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['condition']} | {row['accuracy_mean']:.3f} ± {row['accuracy_sd']:.3f} "
            f"| {row['macro_f1_mean']:.3f} ± {row['macro_f1_sd']:.3f} "
            f"| {row['precision_mean']:.3f} ± {row['precision_sd']:.3f} "
            f"| {row['recall_mean']:.3f} ± {row['recall_sd']:.3f} "
            f"| {row['fpr_mean']:.3f} ± {row['fpr_sd']:.3f} "
            f"| {row['auc_mean']:.3f} ± {row['auc_sd']:.3f} |")
    lines += [
        "",
        "## Event level (deployed fixed 0.5, pooled out-of-fold)",
        "",
        "| predicted event | events | detected | recall | FA episodes | FA rate | median lag (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| sustained >= {EVENT_MIN_PRED_SECONDS:.2f} s "
        f"({EVENT_MIN_PRED_FRAMES} frames) | {events_config['events']} "
        f"| {events_config['detected']} | {events_config['recall']:.3f} "
        f"| {events_config['false_alarms']}/{events_config['episodes']} "
        f"| {events_config['fa_rate']:.3f} | {events_config['median_lag']:.3f} |",
        f"| sustained >= {SUSTAINED_SECONDS:.2f} s "
        f"({max(1, int(round(SUSTAINED_SECONDS * SAMPLE_FPS)))} frames) "
        f"| {events_1s['events']} | {events_1s['detected']} | {events_1s['recall']:.3f} "
        f"| {events_1s['false_alarms']}/{events_1s['episodes']} "
        f"| {events_1s['fa_rate']:.3f} | {events_1s['median_lag']:.3f} |",
        "",
        f"Ground-truth events and alert episodes must last >= "
        f"{EVENT_MIN_EVENT_SECONDS:.1f} s.",
    ]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    payload = {
        "sampling_profile": SAMPLING_PROFILE,
        "sample_fps": SAMPLE_FPS,
        "window_frames": WINDOW_FRAMES,
        "summary": summary,
        "thresholds": thresholds,
        "events": {"config": events_config, "sustained_1s": events_1s},
    }
    (args.out / "verdict.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n".join(lines))
    print(f"\nWrote {args.out}")
    print(f"Fixed-0.5 frame: acc={fixed['accuracy_mean']:.3f} "
          f"macro-F1={fixed['macro_f1_mean']:.3f} FPR={fixed['fpr_mean']:.3f}")


if __name__ == "__main__":
    main()
