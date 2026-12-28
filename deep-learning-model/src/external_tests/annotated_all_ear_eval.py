"""Geometry branch on the annotated in-car dataset.

The CNN eye head is the learned branch. The deployed system also computes the
eye-aspect ratio (EAR) and mouth-aspect ratio (MAR) from the same MediaPipe
landmarks that it already needs for cropping, so the geometry branch is free at
run time. This script measures that branch on the same frames as the CNN
evaluation and writes ``experiments/annotated_all/ear/``.

Two EAR thresholds are compared:

* ``dmd``: the DMD preset threshold (0.12), applied zero-shot;
* ``calibrated``: a label-free per-session calibration. The baseline is the
  90th percentile of the first ``--warmup`` samples (eyes-open reference) and
  the threshold is ``--alpha`` times that baseline. This is what a real camera
  would do at start-up, where the driver is assumed alert for a few seconds.

No target labels are used to choose any threshold.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import math
import statistics as stats
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from annotated_all_eval import iter_modelling, iter_other
from annotated_all_realtime_eval import natural_key, runs
from annotated_external_eval import auc, mean_sd, metrics
from face import FaceLocator
from wfml_config import RESULTS_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = PROJECT_ROOT / "experiments" / "annotated_all" / "ear"
PER_FRAME = PROJECT_ROOT / "experiments" / "annotated_all" / "per_frame.csv"
OTHER_ROOT = Path(r"C:\Users\almou\AppData\Local\Temp\opencode\annotated_other\other_testing")
FOLDS = (1, 2, 3, 4, 5)

LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
MOUTH = (61, 37, 13, 291, 14, 84)


def aspect(points) -> float:
    p1, p2, p3, p4, p5, p6 = points
    horizontal = math.hypot(p1[0] - p4[0], p1[1] - p4[1])
    if horizontal == 0:
        return 0.0
    vertical = (math.hypot(p2[0] - p6[0], p2[1] - p6[1])
                + math.hypot(p3[0] - p5[0], p3[1] - p5[1]))
    return vertical / (2 * horizontal)


def geometry(landmarks) -> tuple[float, float]:
    points = [(x, y) for x, y in landmarks]
    left = aspect([points[i] for i in LEFT_EYE])
    right = aspect([points[i] for i in RIGHT_EYE])
    ear = (left + right) / 2.0 if left and right else max(left, right)
    mar = aspect([points[i] for i in MOUTH])
    return ear, mar


def process_folders(folder_names: list[str]) -> list[dict]:
    """Worker: geometry for every labelled image in a list of folders."""
    from annotated_all_eval import eye_label, mouth_label

    locator = FaceLocator()
    rows = []
    for folder_name in folder_names:
        folder = Path(folder_name)
        labels_path = folder / "output.labels"
        if not labels_path.is_file():
            continue
        payload = json.loads(labels_path.read_text(encoding="utf-8"))
        for entry in payload["files"]:
            image_path = folder / entry["name"]
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            boxes = entry.get("boundingBoxes", [])
            eye = eye_label(boxes)
            mouth = mouth_label(boxes)
            if eye is None and mouth is None:
                continue
            locator.largest_face(image)
            ear = mar = float("nan")
            if locator.last_landmarks is not None:
                ear, mar = geometry(locator.last_landmarks)
            rows.append({
                "source": "other_testing", "video": folder.name, "file": entry["name"],
                "eye_label": "" if eye is None else eye,
                "mouth_label": "" if mouth is None else mouth,
                "ear": ear, "mar": mar,
            })
    return rows


def fmt(pair) -> str:
    return f"{pair[0]:.3f} ± {pair[1]:.3f}"


def write_csv(path: Path, rows, fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def extract(args) -> list[dict]:
    locator = FaceLocator()
    rows = []
    counters = {"modelling": 0, "other_testing": 0}

    if not args.skip_modelling:
        for index, (_, video, name, image, eye_label, mouth_label, _) in enumerate(
                iter_modelling(), start=1):
            if args.max_modelling and index > args.max_modelling:
                break
            if eye_label is None and mouth_label is None:
                continue
            counters["modelling"] += 1
            locator.largest_face(image)
            e = m = float("nan")
            if locator.last_landmarks is not None:
                e, m = geometry(locator.last_landmarks)
            rows.append({
                "source": "modelling", "video": video, "file": name,
                "eye_label": "" if eye_label is None else eye_label,
                "mouth_label": "" if mouth_label is None else mouth_label,
                "ear": e, "mar": m,
            })

    folders = sorted(
        str(path) for path in OTHER_ROOT.iterdir()
        if (path / "output.labels").is_file()
    )
    if args.workers > 1:
        chunks = [folders[index::args.workers] for index in range(args.workers)]
        chunks = [chunk for chunk in chunks if chunk]
        total = 0
        with ProcessPoolExecutor(max_workers=len(chunks)) as executor:
            for result in executor.map(process_folders, chunks):
                rows.extend(result)
                total += len(result)
                print(f"  other_testing: {total}")
    else:
        for index, item in enumerate(iter_other(), start=1):
            if args.max_other and index > args.max_other:
                break
            _, video, name, image, eye_label, mouth_label, _ = item
            if eye_label is None and mouth_label is None:
                continue
            locator.largest_face(image)
            e = m = float("nan")
            if locator.last_landmarks is not None:
                e, m = geometry(locator.last_landmarks)
            rows.append({
                "source": "other_testing", "video": video, "file": name,
                "eye_label": "" if eye_label is None else eye_label,
                "mouth_label": "" if mouth_label is None else mouth_label,
                "ear": e, "mar": m,
            })
    counters["other_testing"] = sum(1 for row in rows
                                    if row["source"] == "other_testing")
    return rows, counters


def calibrate(rows, alpha: float, warmup: int, min_ear: float, max_ear: float):
    """Causal per-session EAR/MAR baseline, frozen after the warm-up.

    The closed-eye threshold is ``alpha * baseline`` clamped to
    ``[min_ear, max_ear]`` so an unusually narrow or wide eye opening cannot
    push the operating point outside the plausible EAR range.
    """
    by_video = {}
    for row in rows:
        by_video.setdefault(row["video"], []).append(row)
    out = []
    for video, group in by_video.items():
        group.sort(key=lambda row: natural_key(row["file"]))
        for field in ("ear", "mar"):
            if field == "ear":
                values = [float(row[field]) for row in group if np.isfinite(float(row[field]))]
                if len(values) < 5:
                    baseline = float("nan")
                else:
                    baseline = float(np.percentile(values[:min(warmup, len(values))], 90))
                for row in group:
                    value = float(row[field])
                    threshold = alpha * baseline
                    if np.isfinite(threshold):
                        threshold = float(np.clip(threshold, min_ear, max_ear))
                    row["ear_baseline"] = baseline
                    row["ear_threshold"] = threshold
                    row["ear_calibrated"] = (
                        int(value < threshold)
                        if np.isfinite(value) and np.isfinite(threshold) else -1)
            else:
                row["mar_baseline"] = ""
                row["mar_threshold"] = ""
        out.extend(group)
    return out


def frame_summary(rows, source, task, pred_field, score_field):
    per_fold = []
    for fold in FOLDS:
        subset = [
            row for row in rows
            if row["source"] == source and int(row["fold"]) == fold
            and row[f"{task}_label"] not in ("", "None")
            and float(row[score_field]) == float(row[score_field])
            and int(row[pred_field]) >= 0
        ]
        if not subset:
            continue
        y = [int(row[f"{task}_label"]) for row in subset]
        pred = [int(row[pred_field]) for row in subset]
        score = [float(row[score_field]) for row in subset]
        entry = metrics(y, pred)
        entry["auc"] = auc(y, score)
        entry["n_frames"] = len(y)
        per_fold.append(entry)
    if not per_fold:
        return None
    result = {"source": source, "task": task}
    for field in ("accuracy", "macro_f1", "f1", "precision", "recall", "auc"):
        result[f"{field}_mean"], result[f"{field}_sd"] = mean_sd(
            [row[field] for row in per_fold])
    result["n_frames"] = int(stats.mean([row["n_frames"] for row in per_fold]))
    return result


def event_summary(rows, task, pred_field, min_event, gap, grace, sample_seconds):
    per_fold = []
    for fold in FOLDS:
        subset = [
            row for row in rows
            if row["source"] == "other_testing" and int(row["fold"]) == fold
            and row[f"{task}_label"] not in ("", "None")
            and int(row[pred_field]) >= 0
            and float(row["ear"]) == float(row["ear"])
        ]
        if not subset:
            continue
        by_video = {}
        for row in subset:
            by_video.setdefault(row["video"], []).append(row)
        events = detected = episodes = hits = 0
        latencies = []
        fp_frames = neg_frames = fp_episodes = 0
        negative_seconds = 0.0
        for group in by_video.values():
            group.sort(key=lambda row: natural_key(row["file"]))
            y = np.array([int(row[f"{task}_label"]) for row in group])
            pred = np.array([int(row[pred_field]) for row in group])
            all_events = runs(y == 1)
            sustained = [(a, b) for a, b in all_events if b - a + 1 >= min_event]
            predicted = runs(pred == 1, gap=gap)
            for a, b in sustained:
                events += 1
                window = pred[a:min(b + grace + 1, len(pred))]
                if window.any():
                    detected += 1
                    latencies.append(int(np.argmax(window)))
            for a, b in predicted:
                episodes += 1
                if any(not (b < ea or a > eb) for ea, eb in all_events):
                    hits += 1
                else:
                    fp_episodes += 1
            fp_frames += int(((pred == 1) & (y == 0)).sum())
            neg_frames += int((y == 0).sum())
            negative_seconds += int((y == 0).sum()) * sample_seconds
        per_fold.append({
            "event_recall": detected / max(events, 1),
            "event_precision": hits / max(episodes, 1),
            "latency_samples": float(np.mean(latencies)) if latencies else float("nan"),
            "false_alarm_frames": fp_frames / max(neg_frames, 1),
            "false_alarms_per_minute": fp_episodes / max(negative_seconds / 60.0, 1e-9),
            "events": events,
        })
    if not per_fold:
        return None
    result = {"task": task, "min_event_samples": min_event}
    for field in ("event_recall", "event_precision", "latency_samples",
                  "false_alarm_frames", "false_alarms_per_minute"):
        result[f"{field}_mean"], result[f"{field}_sd"] = mean_sd(
            [row[field] for row in per_fold])
    result["events"] = int(stats.mean([row["events"] for row in per_fold]))
    return result


def attach_folds(rows):
    """Replicate the geometry rows for each DMD fold (geometry is fold-free)."""
    out = []
    for fold in FOLDS:
        for row in rows:
            copy = dict(row)
            copy["fold"] = fold
            out.append(copy)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--input", type=Path, default=None,
                        help="Existing per_frame.csv; skip MediaPipe extraction.")
    parser.add_argument("--alpha", type=float, default=0.65,
                        help="Closed-eye threshold as a fraction of the baseline.")
    parser.add_argument("--warmup", type=int, default=30,
                        help="Samples used for the per-session baseline.")
    parser.add_argument("--min-ear", type=float, default=0.20,
                        help="Lower clamp for the calibrated EAR threshold.")
    parser.add_argument("--max-ear", type=float, default=0.28,
                        help="Upper clamp for the calibrated EAR threshold.")
    parser.add_argument("--min-event-samples", type=int, default=3)
    parser.add_argument("--gap", type=int, default=2)
    parser.add_argument("--grace", type=int, default=2)
    parser.add_argument("--source-fps", type=float, default=30.0)
    parser.add_argument("--sample-stride", type=int, default=5)
    parser.add_argument("--max-modelling", type=int, default=0)
    parser.add_argument("--max-other", type=int, default=0)
    parser.add_argument("--skip-modelling", action="store_true",
                        help="Skip the 700-frame modelling zip (no sessions).")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel worker processes for other_testing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.input is not None:
        with args.input.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        counters = {
            "modelling": sum(1 for row in rows if row["source"] == "modelling"),
            "other_testing": sum(1 for row in rows if row["source"] == "other_testing"),
        }
    else:
        rows, counters = extract(args)
    rows = calibrate(rows, args.alpha, args.warmup, args.min_ear, args.max_ear)
    write_csv(args.out / "per_frame.csv", rows, list(rows[0].keys()))

    rows = attach_folds(rows)
    sample_seconds = args.sample_stride / max(args.source_fps, 1e-9)
    # Build the two EAR prediction columns explicitly.
    for row in rows:
        ear = float(row["ear"])
        row["neg_ear"] = -ear if np.isfinite(ear) else float("nan")
        row["ear_dmd"] = int(ear < 0.12) if np.isfinite(ear) else -1
    summary_rows = []
    for source in ("modelling", "other_testing", "all"):
        entry = frame_summary(rows, source, "eye", "ear_calibrated", "neg_ear")
        if entry:
            entry["variant"] = "EAR calibrated"
            summary_rows.append(entry)
        entry = frame_summary(rows, source, "eye", "ear_dmd", "neg_ear")
        if entry:
            entry["variant"] = "EAR DMD 0.12"
            summary_rows.append(entry)
    write_csv(args.out / "summary.csv", summary_rows,
              ["source", "task", "variant", "n_frames",
               "accuracy_mean", "accuracy_sd", "macro_f1_mean", "macro_f1_sd",
               "f1_mean", "f1_sd", "precision_mean", "precision_sd",
               "recall_mean", "recall_sd", "auc_mean", "auc_sd"])

    event_rows = []
    for label, pred in (("calibrated", "ear_calibrated"), ("dmd", "ear_dmd")):
        entry = event_summary(rows, "eye", pred, args.min_event_samples,
                              args.gap, args.grace, sample_seconds)
        if entry:
            entry["variant"] = label
            event_rows.append(entry)
    write_csv(args.out / "events.csv", event_rows,
              ["task", "min_event_samples", "variant", "events",
               "event_recall_mean", "event_recall_sd",
               "event_precision_mean", "event_precision_sd",
               "latency_samples_mean", "latency_samples_sd",
               "false_alarm_frames_mean", "false_alarm_frames_sd",
               "false_alarms_per_minute_mean", "false_alarms_per_minute_sd"])

    lines = [
        "# Annotated in-car dataset: geometry (EAR) branch",
        "",
        "EAR and MAR are computed from the same MediaPipe landmarks the deployed",
        "pipeline already uses for cropping. No target training. The calibration",
        "uses unlabeled EAR values only; no target label selects the threshold.",
        f"Baseline = 90th percentile of the first {args.warmup} samples, threshold =",
        f"clamp({args.alpha:.2f} x baseline, {args.min_ear:.2f}, {args.max_ear:.2f}).",
        "",
        "## Frame level (point estimates; EAR is fold-free)",
        "",
        "| source | variant | frames | accuracy | macro-F1 | F1 | precision | recall | AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['source']} | {row['variant']} | {row['n_frames']} | "
            f"{row['accuracy_mean']:.3f} | "
            f"{row['macro_f1_mean']:.3f} | "
            f"{row['f1_mean']:.3f} | "
            f"{row['precision_mean']:.3f} | "
            f"{row['recall_mean']:.3f} | "
            f"{row['auc_mean']:.3f} |"
        )
    lines += [
        "",
        "EAR has no fold-dependent parameters, so the fold SD is zero by construction.",
        "See `bootstrap_ci.csv` for 95% video-level bootstrap intervals.",
        "",
        f"## Sustained events (`other_testing`, at least {args.min_event_samples} samples)",
        "",
        "| variant | events/fold | recall | episode precision | latency (samples) | FA frames | FA episodes/min |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in event_rows:
        lines.append(
            f"| {row['variant']} | {row['events']} | "
            f"{fmt((row['event_recall_mean'], row['event_recall_sd']))} | "
            f"{fmt((row['event_precision_mean'], row['event_precision_sd']))} | "
            f"{fmt((row['latency_samples_mean'], row['latency_samples_sd']))} | "
            f"{fmt((row['false_alarm_frames_mean'], row['false_alarm_frames_sd']))} | "
            f"{fmt((row['false_alarms_per_minute_mean'], row['false_alarms_per_minute_sd']))} |"
        )
    lines += ["", f"Frames: modelling={counters['modelling']}, other_testing={counters['other_testing']}."]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    for row in summary_rows:
        if row["source"] == "all":
            print(f"{row['variant']:15s} acc={fmt((row['accuracy_mean'], row['accuracy_sd']))} "
                  f"macro-F1={fmt((row['macro_f1_mean'], row['macro_f1_sd']))} "
                  f"P={fmt((row['precision_mean'], row['precision_sd']))} "
                  f"R={fmt((row['recall_mean'], row['recall_sd']))} "
                  f"AUC={fmt((row['auc_mean'], row['auc_sd']))}")


if __name__ == "__main__":
    main()
