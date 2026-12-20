"""E5: error and label analysis for the best scoped distraction model.

Reports per-action-type and per-gaze-type event/frame recall, missed-event
durations, per-fold event counts, and whether misses are caused by the model
never separating the frames or by the event rule/threshold (late or partial
coverage).

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\distraction_diagnosis_error_analysis.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

import numpy as np

from build_distraction_aux_labels import (
    GAZE_TYPES,
    OBSERVABLE_ACTIONS,
    load_masks,
    session_annotations,
)
from distraction_improve import runs, sustained_mask
from wfml_config import RESULTS_DIR, SAMPLE_FPS

OUT_DIR = RESULTS_DIR / "distraction_diagnosis"
PREDICTIONS = OUT_DIR / "predictions.csv"
THRESHOLDS = OUT_DIR / "thresholds.json"
SUMMARY = OUT_DIR / "summary.csv"
OUT_MD = OUT_DIR / "error_analysis.md"
OUT_EVENTS = OUT_DIR / "error_events.csv"
MIN_EVENT_SECONDS = 0.8
MIN_PRED_FRAMES = 2


def load_predictions(model: str) -> list[dict]:
    rows = []
    with PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["model"] != model or row["split"] != "test":
                continue
            rows.append({
                "model": row["model"],
                "fold": int(row["fold"]),
                "driver": row["driver"],
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "m_scorable": int(row["m_scorable"]),
                "y_unobservable": int(row["y_unobservable"]),
                "y_action": int(row["y_action"]),
                "y_gaze": int(row["y_gaze"]),
                "p_smooth": float(row["p_smooth"]),
            })
    return rows


def annotation_masks(sessions: dict) -> dict[str, dict[str, np.ndarray]]:
    output = {}
    for session, files in sessions.items():
        merged: dict[str, np.ndarray] = {}
        for kind in ("distraction", "gaze"):
            path = files.get(kind)
            if path is None:
                continue
            masks, _ = load_masks(path)
            for action_type, mask in masks.items():
                if action_type in merged:
                    merged[action_type] = merged[action_type] | mask
                else:
                    merged[action_type] = mask
        if merged:
            output[session] = merged
    return output


def event_type_flags(masks: dict[str, np.ndarray], start: int, end: int) -> set[str]:
    flags = set()
    for action_type in OBSERVABLE_ACTIONS + GAZE_TYPES:
        mask = masks.get(action_type)
        if mask is None:
            continue
        lo = max(0, start)
        hi = min(len(mask) - 1, end)
        if hi >= lo and bool(mask[lo:hi + 1].any()):
            flags.add(action_type)
    return flags


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=str, default="B2_linear_obs")
    args = parser.parse_args()

    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    threshold = float(thresholds[args.model]["global"]["scoped_f1"])
    rows = load_predictions(args.model)
    sessions = annotation_masks(session_annotations())
    print(f"model={args.model} threshold={threshold:.2f} test rows={len(rows)} "
          f"sessions={len({row['session'] for row in rows})}")

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["session"]].append(row)

    type_event_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    type_frame_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    fold_counts: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    missed_events = []
    detected_events = []
    all_events = 0
    all_detected = 0
    all_scored = 0
    all_scored_detected = 0
    all_frames = 0
    all_frame_hits = 0

    for session, session_rows in groups.items():
        session_rows.sort(key=lambda row: row["frame_index"])
        times = np.asarray([row["timestamp"] for row in session_rows])
        truth = np.asarray([row["y_distracted"] == 1 for row in session_rows])
        pred = sustained_mask(
            np.asarray([row["p_smooth"] for row in session_rows]) >= threshold,
            MIN_PRED_FRAMES,
        )
        masks = sessions.get(session, {})
        for start, end in runs(truth):
            if times[end] - times[start] < MIN_EVENT_SECONDS:
                continue
            all_events += 1
            scored = any(
                session_rows[i]["m_scorable"] == 1
                and session_rows[i]["y_unobservable"] == 0
                for i in range(start, end + 1)
            )
            mixed = any(
                session_rows[i]["y_unobservable"] == 1
                for i in range(start, end + 1)
            )
            if not scored or mixed:
                continue
            all_scored += 1
            inside = pred[start:end + 1]
            detected = bool(inside.any())
            all_scored_detected += int(detected)
            duration = float(times[end] - times[start])
            first_lag = float(times[start + int(np.argmax(inside))] - times[start]) if detected else float("nan")
            coverage = float(inside.mean()) if detected else 0.0
            max_score = float(max(row["p_smooth"] for row in session_rows[start:end + 1]))
            mean_score = float(np.mean([row["p_smooth"] for row in session_rows[start:end + 1]]))
            frame_start = int(session_rows[start]["frame_index"])
            frame_end = int(session_rows[end]["frame_index"])
            types = event_type_flags(masks, frame_start, frame_end) if masks else set()
            for action_type in types:
                type_event_counts[action_type][0] += 1
                type_event_counts[action_type][1] += int(detected)
            fold = int(session_rows[start]["fold"])
            fold_counts[fold]["events"] += 1
            fold_counts[fold]["detected"] += int(detected)
            record = {
                "session": session,
                "driver": session_rows[start]["driver"],
                "fold": fold,
                "start": frame_start,
                "end": frame_end,
                "duration_s": round(duration, 2),
                "detected": int(detected),
                "lag_s": round(first_lag, 3),
                "coverage": round(coverage, 3),
                "max_score": round(max_score, 4),
                "mean_score": round(mean_score, 4),
                "types": ";".join(sorted(types)),
            }
            (detected_events if detected else missed_events).append(record)

        for index, row in enumerate(session_rows):
            if row["m_scorable"] != 1 or row["y_unobservable"] != 0:
                continue
            if row["y_distracted"] != 1:
                continue
            all_frames += 1
            all_frame_hits += int(pred[index])
            frame_start = row["frame_index"]
            types = set()
            for action_type in OBSERVABLE_ACTIONS + GAZE_TYPES:
                mask = masks.get(action_type)
                if mask is not None and frame_start < len(mask) and bool(mask[frame_start]):
                    types.add(action_type)
            for action_type in types:
                type_frame_counts[action_type][0] += 1
                type_frame_counts[action_type][1] += int(pred[index])

    missed_events.sort(key=lambda row: row["duration_s"], reverse=True)
    detected_events.sort(key=lambda row: row["duration_s"], reverse=True)
    with OUT_EVENTS.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["session", "driver", "fold", "start", "end", "duration_s",
                      "detected", "lag_s", "coverage", "max_score", "mean_score",
                      "types"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(missed_events + detected_events)

    lines = [
        "# Error and label analysis",
        "",
        f"Model `{args.model}` at the global inner-selected `scoped_f1` threshold "
        f"`{threshold:.2f}`. Event rule: predicted >= {MIN_PRED_FRAMES} frames, "
        f"truth >= {MIN_EVENT_SECONDS:.1f} s. Only strict scoped test frames and "
        "events are counted.",
        "",
        f"Scored events: {all_scored} | detected: {all_scored_detected} | "
        f"event recall: {all_scored_detected / max(all_scored, 1):.3f}",
        "",
        f"Strict scoped positive frames: {all_frames} | frame recall: "
        f"{all_frame_hits / max(all_frames, 1):.3f}",
        "",
    ]
    summary_rows = []
    if SUMMARY.is_file():
        with SUMMARY.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["model"] == args.model and row["threshold_scope"] == "global" \
                        and row["operating_point"] == "scoped_f1":
                    summary_rows.append(row)
    if summary_rows:
        auc_mean = stats.mean([float(row["frame_auc"]) for row in summary_rows])
        lines += [
            f"Out-of-fold frame AUC (mean across folds): {auc_mean:.3f}. "
            f"Event recall at the same operating point: "
            f"{all_scored_detected / max(all_scored, 1):.3f}. A high frame AUC "
            "with lower event recall points to coverage/threshold behaviour "
            "rather than a total failure to separate frames.",
            "",
        ]
    lines += [
        "## Per-type event recall",
        "",
        "An event can carry more than one type. Types are read from the DMD "
        "action/gaze annotations over the event interval.",
        "",
        "| Type | Events | Detected | Event recall |",
        "|---|---:|---:|---:|",
    ]
    for action_type in sorted(type_event_counts):
        total, hit = type_event_counts[action_type]
        lines.append(f"| {action_type} | {total} | {hit} | {hit / max(total, 1):.3f} |")

    lines += [
        "",
        "## Per-type frame recall",
        "",
        "| Type | Positive frames | Detected | Frame recall |",
        "|---|---:|---:|---:|",
    ]
    for action_type in sorted(type_frame_counts):
        total, hit = type_frame_counts[action_type]
        lines.append(f"| {action_type} | {total} | {hit} | {hit / max(total, 1):.3f} |")

    lines += [
        "",
        "## Per-fold event counts",
        "",
        "| Fold | Scored events | Detected | Event recall |",
        "|---|---:|---:|---:|",
    ]
    for fold in sorted(fold_counts):
        counts = fold_counts[fold]
        lines.append(f"| {fold} | {counts['events']} | {counts['detected']} | "
                     f"{counts['detected'] / max(counts['events'], 1):.3f} |")

    lines += [
        "",
        "## Missed-event diagnosis",
        "",
        "`max_score` is the highest smoothed score inside the event. A missed "
        "event with `max_score` close to the threshold is a threshold/coverage "
        "failure; a missed event with a low `max_score` is a representation "
        "failure (the model does not separate the frames).",
        "",
        "| Rank | Driver | Fold | Start frame | Duration (s) | Max score | Mean score | Types |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for rank, record in enumerate(missed_events[:15], 1):
        lines.append(
            f"| {rank} | {record['driver']} | {record['fold']} | {record['start']} | "
            f"{record['duration_s']:.2f} | {record['max_score']:.3f} | "
            f"{record['mean_score']:.3f} | {record['types']} |")

    if missed_events:
        near = sum(1 for record in missed_events if record["max_score"] >= threshold - 0.05)
        low = sum(1 for record in missed_events if record["max_score"] < threshold - 0.20)
        lines += [
            "",
            f"Missed events: {len(missed_events)} | max score within 0.05 of "
            f"threshold: {near} ({near / len(missed_events):.1%}) | max score "
            f"more than 0.20 below threshold: {low} "
            f"({low / len(missed_events):.1%}) | median max score: "
            f"{stats.median([record['max_score'] for record in missed_events]):.3f}",
        ]
    if detected_events:
        lines += [
            f"Detected events: median lag "
            f"{stats.median([record['lag_s'] for record in detected_events]):.2f} s | "
            f"median coverage "
            f"{stats.median([record['coverage'] for record in detected_events]):.1%}",
        ]

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_MD} and {OUT_EVENTS}")


if __name__ == "__main__":
    main()
