"""Real-time re-evaluation of the annotated in-car dataset.

The frame-level script (``annotated_all_eval.py``) thresholds each frame with
the DMD fallback z-score.  The deployed system does not do that: it smooths the
head probabilities over time, normalises them causally per session and only
then applies the DMD threshold (``drowsiness_realtime_predict.py``).  This
script replays the saved per-frame probabilities through that exact decision
layer, so the numbers reflect the real-time system instead of an offline
frame-by-frame baseline.

Inputs: ``experiments/annotated_all/per_frame.csv`` (no CNN re-run needed).
Outputs: ``experiments/annotated_all/realtime/``.

Event protocol (only ``other_testing`` has ordered sequences):
  - a true event is a contiguous run of positive labels;
  - a *sustained* event lasts at least ``--min-event-samples`` samples
    (default 3 = about 0.5 s at the 6 samples/s implied by the 5-frame
    sampling of the source videos at 30 fps);
  - an event is detected if an alert fires between its start and
    ``--grace`` samples after its end;
  - predicted alert episodes are merged across gaps of at most ``--gap``
    samples; precision is the share of episodes overlapping a true event;
  - false-alarm rate is reported as flagged alert frames and as false alert
    episodes per minute.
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
import re
import statistics as stats
from pathlib import Path

import numpy as np

from annotated_external_eval import auc, mean_sd, metrics
from drowsiness_realtime_predict import CausalZ
from wfml_config import RESULTS_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "experiments" / "annotated_all" / "per_frame.csv"
DEFAULT_OUT = PROJECT_ROOT / "experiments" / "annotated_all" / "realtime"
FOLDS = (1, 2, 3, 4, 5)


def natural_key(name: str):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def runs(mask, gap: int = 0):
    """Return (start, end) inclusive runs, merging gaps <= ``gap``."""
    out = []
    start = None
    last = -10**9
    for index, value in enumerate(mask):
        if value:
            if start is None:
                start = index
            last = index
        elif start is not None and index - last > gap:
            out.append((start, last))
            start = None
    if start is not None:
        out.append((start, last))
    return out


def fmt(pair) -> str:
    return f"{pair[0]:.3f} ± {pair[1]:.3f}"


def write_csv(path: Path, rows, fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_config() -> dict:
    return json.loads(
        (RESULTS_DIR / "drowsiness_realtime" / "deploy_config.json").read_text(encoding="utf-8")
    )


def build_sequences(args, config):
    """Replay the deployed causal layer for every (video, task, fold)."""
    with args.input.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    by_video = {}
    for row in rows:
        by_video.setdefault((row["source"], row["video"]), []).append(row)

    window = max(1, int(args.window or config.get("window_frames", 2)))
    warmup = max(1, int(args.warmup or config.get("warmup_frames", 30)))
    sequences = []

    for (source, video), group in by_video.items():
        group.sort(key=lambda row: natural_key(row["file"]))
        for task, label_field, prob_field, mean_key, std_key, threshold_key in (
            ("eye", "eye_label", "p_full_eye",
             "fallback_mean_drowsy", "fallback_std_drowsy", "threshold_drowsy"),
            ("mouth", "mouth_label", "p_full_mouth",
             "fallback_mean_yawning", "fallback_std_yawning", "threshold_yawning"),
        ):
            labelled = {}
            for row in group:
                if row[label_field] in ("", "None") or row[prob_field] in ("", "nan"):
                    continue
                labelled.setdefault(row["file"], row)
            labelled = [labelled[name] for name in
                        sorted(labelled, key=natural_key)]
            if not labelled:
                continue
            labels = np.array([int(row[label_field]) for row in labelled], dtype=int)
            files = [row["file"] for row in labelled]
            by_fold = {
                (row["file"], int(row["fold"])): float(row[prob_field])
                for row in group
            }
            for fold in FOLDS:
                config_fold = config["folds"][str(fold)]
                raw = np.array([by_fold[(name, fold)] for name in files])
                smooth = np.array([
                    raw[max(0, index - window + 1):index + 1].mean()
                    for index in range(len(raw))
                ])
                transform_key = "drowsy_transform" if task == "eye" else "yawning_transform"
                if config.get(transform_key, "z_expanding") == "raw":
                    z = smooth.copy()
                else:
                    causal = CausalZ(
                        config_fold[mean_key], config_fold[std_key], warmup)
                    z = np.array([causal.update(value) for value in smooth])
                threshold = float(config_fold[threshold_key])
                pred = (z >= threshold).astype(int)
                if args.dwell > 1:
                    streak = 0
                    filtered = np.zeros_like(pred)
                    for index, value in enumerate(pred):
                        streak = streak + 1 if value else 0
                        filtered[index] = 1 if streak >= args.dwell else 0
                    pred = filtered
                sequences.append({
                    "source": source, "video": video, "task": task, "fold": fold,
                    "files": files, "labels": labels, "raw": raw, "smooth": smooth,
                    "z": z, "pred": pred, "threshold": threshold,
                })
    return sequences, window, warmup


def frame_summary(sequences, source: str, task: str):
    per_fold = []
    for fold in FOLDS:
        subset = [s for s in sequences
                  if s["fold"] == fold and s["task"] == task
                  and (source == "all" or s["source"] == source)]
        if not subset:
            continue
        y = np.concatenate([s["labels"] for s in subset])
        pred = np.concatenate([s["pred"] for s in subset])
        raw = np.concatenate([s["raw"] for s in subset])
        z = np.concatenate([s["z"] for s in subset])
        row = metrics(y.tolist(), pred.tolist())
        row["auc"] = auc(y.tolist(), raw.tolist())
        row["auc_rt"] = auc(y.tolist(), z.tolist())
        row["n_frames"] = int(len(y))
        per_fold.append(row)
    if not per_fold:
        return None
    entry = {"source": source, "task": task}
    for field in ("accuracy", "macro_f1", "f1", "precision", "recall", "auc", "auc_rt"):
        entry[f"{field}_mean"], entry[f"{field}_sd"] = mean_sd(
            [row[field] for row in per_fold])
    entry["n_frames"] = int(stats.mean([row["n_frames"] for row in per_fold]))
    return entry


def event_summary(sequences, task: str, min_event: int, gap: int, grace: int,
                  sample_seconds: float):
    per_fold = []
    for fold in FOLDS:
        subset = [s for s in sequences
                  if s["fold"] == fold and s["task"] == task
                  and s["source"] == "other_testing"]
        if not subset:
            continue
        events = detected = episodes = hits = 0
        latencies = []
        fp_frames = neg_frames = 0
        fp_episodes = 0
        negative_seconds = 0.0
        for sequence in subset:
            y = sequence["labels"]
            pred = sequence["pred"]
            all_events = runs(y == 1, gap=0)
            true_events = [(a, b) for a, b in all_events
                           if b - a + 1 >= min_event]
            predicted = runs(pred == 1, gap=gap)
            for a, b in true_events:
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
            "episodes": episodes,
        })
    if not per_fold:
        return None
    entry = {"task": task, "min_event_samples": min_event, "gap": gap, "grace": grace}
    for field in ("event_recall", "event_precision", "latency_samples",
                  "false_alarm_frames", "false_alarms_per_minute"):
        entry[f"{field}_mean"], entry[f"{field}_sd"] = mean_sd(
            [row[field] for row in per_fold])
    entry["events"] = int(stats.mean([row["events"] for row in per_fold]))
    entry["episodes"] = int(stats.mean([row["episodes"] for row in per_fold]))
    return entry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--window", type=int, default=0,
                        help="Trailing moving-average samples (0 = deploy config).")
    parser.add_argument("--warmup", type=int, default=0,
                        help="Causal warm-up samples (0 = deploy config).")
    parser.add_argument("--min-event-samples", type=int, default=3)
    parser.add_argument("--dwell", type=int, default=1,
                        help="Consecutive positive samples required to alert (1 = deployed).")
    parser.add_argument("--gap", type=int, default=2)
    parser.add_argument("--grace", type=int, default=2)
    parser.add_argument("--source-fps", type=float, default=30.0,
                        help="Source video rate; frames are sampled every 5.")
    parser.add_argument("--sample-stride", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()
    sequences, window, warmup = build_sequences(args, config)
    sample_seconds = args.sample_stride / max(args.source_fps, 1e-9)
    args.out.mkdir(parents=True, exist_ok=True)

    per_frame = []
    for sequence in sequences:
        for index, name in enumerate(sequence["files"]):
            per_frame.append({
                "source": sequence["source"], "video": sequence["video"],
                "file": name, "task": sequence["task"], "fold": sequence["fold"],
                "label": int(sequence["labels"][index]),
                "p": float(sequence["raw"][index]),
                "smooth": float(sequence["smooth"][index]),
                "z": float(sequence["z"][index]),
                "threshold": float(sequence["threshold"]),
                "pred": int(sequence["pred"][index]),
            })
    write_csv(args.out / "per_sample.csv", per_frame, list(per_frame[0].keys()))

    summary_rows = []
    for source in ("modelling", "other_testing", "all"):
        for task in ("eye", "mouth"):
            entry = frame_summary(sequences, source, task)
            if entry is not None:
                summary_rows.append(entry)
    write_csv(args.out / "summary.csv", summary_rows, list(summary_rows[0].keys()))

    event_rows = []
    for task in ("eye", "mouth"):
        for min_event in (1, args.min_event_samples):
            entry = event_summary(sequences, task, min_event, args.gap, args.grace,
                                  sample_seconds)
            if entry is not None:
                event_rows.append(entry)
    write_csv(args.out / "events.csv", event_rows, list(event_rows[0].keys()))

    lines = [
        "# Annotated in-car dataset: deployed real-time decision layer",
        "",
        f"Replayed from `per_frame.csv` with the deployed `drowsiness_realtime` layer:",
        f"trailing moving average over {window} samples, causal expanding per-session",
        f"z-score with {warmup}-sample warm-up, {args.dwell}-sample alert dwell,",
        "DMD fold thresholds. No target",
        "training or threshold tuning.",
        "",
        "## Frame level, mean ± sample SD across the 5 DMD folds",
        "",
        "| source | task | frames | accuracy | macro-F1 | F1 | precision | recall | AUC (raw p) | AUC (real-time z) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['source']} | {row['task']} | {row['n_frames']} | "
            f"{fmt((row['accuracy_mean'], row['accuracy_sd']))} | "
            f"{fmt((row['macro_f1_mean'], row['macro_f1_sd']))} | "
            f"{fmt((row['f1_mean'], row['f1_sd']))} | "
            f"{fmt((row['precision_mean'], row['precision_sd']))} | "
            f"{fmt((row['recall_mean'], row['recall_sd']))} | "
            f"{fmt((row['auc_mean'], row['auc_sd']))} | "
            f"{fmt((row['auc_rt_mean'], row['auc_rt_sd']))} |"
        )
    lines += [
        "",
        "## Sustained-event level (`other_testing`, mean ± SD across folds)",
        "",
        f"Events with at least {args.min_event_samples} samples (about "
        f"{args.min_event_samples * sample_seconds:.2f} s at "
        f"{1 / sample_seconds:.1f} samples/s). An event counts as detected if an",
        f"alert fires before its end plus {args.grace} samples of grace.",
        "Alert episodes are merged across gaps of at most "
        f"{args.gap} samples.",
        "",
        "| task | min samples | events/fold | recall | episode precision | latency (samples) | FA frames | FA episodes/min |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in event_rows:
        lines.append(
            f"| {row['task']} | {row['min_event_samples']} | {row['events']} | "
            f"{fmt((row['event_recall_mean'], row['event_recall_sd']))} | "
            f"{fmt((row['event_precision_mean'], row['event_precision_sd']))} | "
            f"{fmt((row['latency_samples_mean'], row['latency_samples_sd']))} | "
            f"{fmt((row['false_alarm_frames_mean'], row['false_alarm_frames_sd']))} | "
            f"{fmt((row['false_alarms_per_minute_mean'], row['false_alarms_per_minute_sd']))} |"
        )
    lines += [
        "",
        f"Timing assumes a {args.source_fps:.0f} fps source sampled every "
        f"{args.sample_stride} frames ({1 / sample_seconds:.1f} samples/s).",
    ]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Window={window} warm-up={warmup} | wrote {args.out}")
    for row in summary_rows:
        if row["source"] == "all":
            print(f"{row['task']:5s} acc={fmt((row['accuracy_mean'], row['accuracy_sd']))} "
                  f"macro-F1={fmt((row['macro_f1_mean'], row['macro_f1_sd']))} "
                  f"P={fmt((row['precision_mean'], row['precision_sd']))} "
                  f"R={fmt((row['recall_mean'], row['recall_sd']))}")


if __name__ == "__main__":
    main()
