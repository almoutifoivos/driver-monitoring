"""Step 4: causal rolling calibration and hysteresis.

Compares raw scores with causal trailing-window z-score and percentile-rank
transforms.  Thresholds are selected on it on inner drivers only.  Hysteresis
uses a high enter threshold and a lower stay threshold to extend events and
recover near-threshold misses without using future frames.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_causal_calibration.py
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
from collections import defaultdict
from pathlib import Path

import numpy as np

from distraction_observable_eval import frame_metrics, scoped_event_metrics
from distraction_scoped_threshold_eval import (
    choose_event_threshold,
    choose_frame_threshold,
    global_inner,
    select_thresholds,
)
from distraction_improve import runs
from wfml_config import RESULTS_DIR, SAMPLE_FPS, THRESHOLD_GRID

OUT_DIR = RESULTS_DIR / "distraction_diagnosis"
DEFAULT_PRED = OUT_DIR / "ensemble_predictions.csv"
FALLBACK_PRED = OUT_DIR / "predictions.csv"
OUT_CSV = OUT_DIR / "causal_calibration.csv"
OUT_MD = OUT_DIR / "causal_calibration.md"
OUT_HYST = OUT_DIR / "hysteresis_summary.md"
MODEL_DEFAULT = "B2_ensemble5"
WINDOWS = (30, 60, 120)
MIN_PERIODS = 30
TARGET_FA = 0.30


def mean_sd(values: list[float]) -> tuple[float, float]:
    clean = [value for value in values if math.isfinite(value)]
    if not clean:
        return float("nan"), float("nan")
    if len(clean) == 1:
        return clean[0], 0.0
    return float(stats.mean(clean)), float(stats.stdev(clean))


def load_rows(path: Path, model: str) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("model") != model:
                continue
            rows.append({
                "model": row["model"],
                "fold": int(row["fold"]),
                "driver": row["driver"],
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "split": row["split"],
                "y_distracted": int(row["y_distracted"]),
                "m_scorable": int(row["m_scorable"]),
                "y_unobservable": int(row["y_unobservable"]),
                "p_smooth": float(row["p_smooth"]),
            })
    return rows


def scorable_map(rows: list[dict]) -> dict[tuple[str, int], tuple[int, int]]:
    return {(row["session"], row["frame_index"]): (row["m_scorable"],
                                                   row["y_unobservable"])
            for row in rows}


def session_groups(rows: list[dict]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["session"]].append(index)
    for indices in groups.values():
        indices.sort(key=lambda i: rows[i]["frame_index"])
    return groups


def causal_transform(rows: list[dict], scores: np.ndarray, window_seconds: int,
                     mode: str, reference: np.ndarray) -> np.ndarray:
    window = max(2, int(round(window_seconds * SAMPLE_FPS)))
    ref_mean = float(reference.mean())
    ref_std = float(reference.std())
    ref_sorted = np.sort(reference)
    ref_rank = lambda value: float(np.searchsorted(ref_sorted, value, side="right")
                                   / max(len(ref_sorted), 1))
    output = np.empty(len(scores), dtype=np.float64)
    for indices in session_groups(rows).values():
        values = np.asarray([scores[i] for i in indices], dtype=np.float64)
        for position, index in enumerate(indices):
            start = max(0, position - window + 1)
            history = values[start:position + 1]
            if len(history) < MIN_PERIODS:
                mean, std = ref_mean, max(ref_std, 1e-6)
                if mode == "rank":
                    output[index] = ref_rank(values[position])
                else:
                    output[index] = 1.0 / (1.0 + math.exp(
                        -max(-30.0, min(30.0, (values[position] - mean) / std))))
            else:
                mean = float(history.mean())
                std = max(float(history.std()), 1e-6)
                if mode == "rank":
                    output[index] = float((history <= values[position]).mean())
                else:
                    output[index] = 1.0 / (1.0 + math.exp(
                        -max(-30.0, min(30.0, (values[position] - mean) / std))))
    return output


def hysteresis_session(scores: np.ndarray, enter: float, stay: float,
                       min_enter: int = 2) -> np.ndarray:
    output = np.zeros(len(scores), dtype=bool)
    active = False
    count = 0
    for index, value in enumerate(scores):
        if not active:
            if value >= enter:
                count += 1
            else:
                count = 0
            if count >= min_enter:
                active = True
                output[index] = True
        else:
            if value >= stay:
                output[index] = True
            else:
                active = False
                count = 0
    return output


def event_metrics_with_mask(rows: list[dict], mask: np.ndarray,
                            scorable: dict[tuple[str, int], tuple[int, int]]) -> dict:
    # scoped_event_metrics applies its own sustained mask; our hysteresis mask
    # already encodes the event rule, so pass it as a float prediction.
    return scoped_event_metrics(rows, mask.astype(np.int64), scorable, strict=True)


def frame_metrics_with_mask(rows: list[dict], mask: np.ndarray) -> dict:
    keep = np.array([i for i, row in enumerate(rows)
                     if row["m_scorable"] == 1 and row["y_unobservable"] == 0],
                    dtype=np.int64)
    y = np.asarray([rows[i]["y_distracted"] for i in keep], dtype=np.int64)
    return frame_metrics(y, mask[keep].astype(np.int64),
                         np.asarray([rows[i]["p_smooth"] for i in keep]))


def evaluate_transform(test_rows: list[dict], transformed: np.ndarray,
                       threshold: float,
                       scorable: dict[tuple[str, int], tuple[int, int]]) -> dict:
    records = [{**row, "p_smooth": float(score)}
               for row, score in zip(test_rows, transformed)]
    pred = (transformed >= threshold).astype(np.int64)
    frame = frame_metrics_with_mask(records, pred)
    event = scoped_event_metrics(records, pred, scorable, strict=True)
    return {**{f"frame_{k}": v for k, v in frame.items()},
            **{f"event_{k}": v for k, v in event.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PRED)
    parser.add_argument("--model", type=str, default=MODEL_DEFAULT)
    args = parser.parse_args()
    path = args.predictions
    model = args.model
    if not path.is_file() or not load_rows(path, model):
        path = FALLBACK_PRED
        model = "B2_linear_obs"
    rows = load_rows(path, model)
    print(f"using {path} model={model} rows={len(rows)}")
    inner = [row for row in rows if row["split"] == "inner"]
    test = [row for row in rows if row["split"] == "test"]
    inner_by_fold: dict[int, list[dict]] = defaultdict(list)
    for row in inner:
        inner_by_fold[row["fold"]].append(row)
    global_inner_rows = global_inner(inner_by_fold)
    scorable = scorable_map(rows)
    reference = np.asarray([row["p_smooth"] for row in global_inner_rows],
                           dtype=np.float64)

    transforms = {"raw": None}
    for window in WINDOWS:
        transforms[f"rolling_z_{window}s"] = ("z", window)
        transforms[f"rolling_rank_{window}s"] = ("rank", window)

    output: list[dict] = []
    chosen = {}
    inner_score_map: dict[str, np.ndarray] = {}
    for name, spec in transforms.items():
        if spec is None:
            inner_scores = np.asarray([row["p_smooth"] for row in global_inner_rows],
                                      dtype=np.float64)
            test_scores = np.asarray([row["p_smooth"] for row in test],
                                     dtype=np.float64)
        else:
            mode, window = spec
            inner_scores = causal_transform(global_inner_rows,
                                            np.asarray([row["p_smooth"] for row in global_inner_rows],
                                                       dtype=np.float64),
                                            window, mode, reference)
            test_scores = causal_transform(test, np.asarray(
                [row["p_smooth"] for row in test], dtype=np.float64),
                window, mode, reference)
        # Threshold selection on inner drivers.
        inner_records = [{**row, "p_smooth": float(score)}
                         for row, score in zip(global_inner_rows, inner_scores)]
        inner_score_map[name] = inner_scores
        if name == "raw":
            f1_threshold, _ = choose_frame_threshold(inner_records, scorable, None, "f1")
            fa_threshold, _ = choose_event_threshold(inner_records, scorable, TARGET_FA)
        else:
            f1_threshold, _ = choose_frame_threshold(inner_records, scorable, None, "f1")
            fa_threshold, _ = choose_event_threshold(inner_records, scorable, TARGET_FA)
        chosen[name] = {"scoped_f1": f1_threshold, "scoped_event_fa30": fa_threshold}
        for objective, threshold in (("scoped_f1", f1_threshold),
                                     ("scoped_event_fa30", fa_threshold)):
            for fold in sorted({row["fold"] for row in test}):
                fold_rows = [row for row in test if row["fold"] == fold]
                fold_scores = np.asarray([test_scores[i] for i, row in enumerate(test)
                                          if row["fold"] == fold], dtype=np.float64)
                metrics = evaluate_transform(fold_rows, fold_scores, threshold, scorable)
                output.append({
                    "model": model,
                    "transform": name,
                    "objective": objective,
                    "fold": fold,
                    "threshold": threshold,
                    **metrics,
                })

    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0].keys()))
        writer.writeheader()
        writer.writerows(output)

    lines = [
        "# Causal rolling calibration",
        "",
        f"Model `{model}`. Transforms use only past/current scores; the first "
        f"{MIN_PERIODS} frames of a session fall back to inner-driver statistics. "
        "Thresholds are selected on inner drivers only.",
        "",
        "| Transform | Objective | Threshold | Frame macro-F1 | Frame recall | Frame FPR | Event recall | Within 1 s | FA rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for transform in transforms:
        for objective in ("scoped_f1", "scoped_event_fa30"):
            subset = [row for row in output
                      if row["transform"] == transform and row["objective"] == objective]
            if not subset:
                continue
            def pair(key):
                mean, sd = mean_sd([float(row[key]) for row in subset])
                return f"{mean:.3f} +/- {sd:.3f}"
            lines.append(
                f"| {transform} | {objective} | "
                f"{stats.mean([float(row['threshold']) for row in subset]):.2f} | "
                f"{pair('frame_macro_f1')} | {pair('frame_recall')} | "
                f"{pair('frame_fpr')} | {pair('event_event_recall')} | "
                f"{pair('event_within_1s')} | {pair('event_false_alarm_rate')} |")

    # Hysteresis on the best causal transform by *inner* event recall at FA30.
    best_transform = None
    best_recall = -1.0
    for transform in transforms:
        scores = inner_score_map[transform]
        records = [{**row, "p_smooth": float(score)}
                   for row, score in zip(global_inner_rows, scores)]
        threshold = chosen[transform]["scoped_event_fa30"]
        pred = (scores >= threshold).astype(np.int64)
        event = scoped_event_metrics(records, pred, scorable, strict=True)
        if event["event_recall"] > best_recall:
            best_recall = event["event_recall"]
            best_transform = transform
    if best_transform is None:
        best_transform = "raw"

    # Rebuild inner/test scores for the selected transform.
    spec = transforms[best_transform]
    if spec is None:
        inner_scores = np.asarray([row["p_smooth"] for row in global_inner_rows])
        test_scores = np.asarray([row["p_smooth"] for row in test])
    else:
        mode, window = spec
        inner_scores = causal_transform(global_inner_rows,
                                        np.asarray([row["p_smooth"] for row in global_inner_rows]),
                                        window, mode, reference)
        test_scores = causal_transform(test,
                                       np.asarray([row["p_smooth"] for row in test]),
                                       window, mode, reference)

    # Search hysteresis (enter, stay) on inner drivers at FA30.
    inner_records = [{**row, "p_smooth": float(score)}
                     for row, score in zip(global_inner_rows, inner_scores)]
    inner_groups = session_groups(inner_records)
    best = None
    for enter in THRESHOLD_GRID:
        for drop in (0.0, 0.05, 0.10, 0.15, 0.20):
            stay = round(max(0.01, enter - drop), 2)
            mask = np.zeros(len(inner_records), dtype=bool)
            for indices in inner_groups.values():
                values = np.asarray([inner_scores[i] for i in indices])
                mask[indices] = hysteresis_session(values, enter, stay)
            event = event_metrics_with_mask(inner_records, mask, scorable)
            frame = frame_metrics_with_mask(inner_records, mask)
            if event["false_alarm_rate"] > TARGET_FA:
                continue
            key = (event["event_recall"], -event["false_alarm_rate"],
                   frame["macro_f1"])
            if best is None or key > best[0]:
                best = (key, enter, stay, event, frame)
    hyst_lines = [
        "# Hysteresis decision rule",
        "",
        f"Transform: `{best_transform}`. Enter on a high threshold, stay active "
        "on a lower threshold; no future frames are used. Selected on inner "
        "drivers subject to event FA <= 0.30.",
        "",
        "| Enter | Stay | Inner event recall | Inner FA rate | Inner frame macro-F1 |",
        "|---:|---:|---:|---:|---:|",
    ]
    if best is not None:
        _, enter, stay, event, frame = best
        hyst_lines.append(
            f"| {enter:.2f} | {stay:.2f} | {event['event_recall']:.3f} | "
            f"{event['false_alarm_rate']:.3f} | {frame['macro_f1']:.3f} |")
        # Apply to test.
        test_groups = session_groups(test)
        mask = np.zeros(len(test), dtype=bool)
        for indices in test_groups.values():
            values = np.asarray([test_scores[i] for i in indices])
            mask[indices] = hysteresis_session(values, enter, stay)
        event = event_metrics_with_mask(test, mask, scorable)
        frame = frame_metrics_with_mask(test, mask)
        hyst_lines += [
            "",
            "## Test result",
            "",
            f"Event recall **{event['event_recall']:.3f}**, within 1 s "
            f"{event['within_1s']:.3f}, FA rate {event['false_alarm_rate']:.3f}, "
            f"frame macro-F1 {frame['macro_f1']:.3f}, frame FPR {frame['fpr']:.3f}.",
        ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    OUT_HYST.write_text("\n".join(hyst_lines) + "\n", encoding="utf-8")
    (OUT_DIR / "causal_thresholds.json").write_text(
        json.dumps(chosen, indent=2, default=float), encoding="utf-8")
    print("\n".join(lines))
    print("\n".join(hyst_lines))
    print(f"\nWrote {OUT_MD} and {OUT_HYST}")


if __name__ == "__main__":
    main()
