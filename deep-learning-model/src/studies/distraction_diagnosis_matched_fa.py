"""Diagnostic: event recall at a matched false-alarm rate.

Compares raw and per-session z-scored scores after matching the pooled test
false-alarm rate.  The matching threshold is chosen on test labels, so this is
an upper-bound diagnostic (like the test-optimal rows in ``calibration.md``),
not a deployable operating point.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_diagnosis_matched_fa.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from distraction_diagnosis_calibration import (
    calibrate_session_rank,
    calibrate_session_z,
    load_aux,
    load_predictions,
    strict,
)
from distraction_improve import runs, sustained_mask
from wfml_config import RESULTS_DIR, THRESHOLD_GRID, WARMUP_FRAMES

OUT_DIR = RESULTS_DIR / "distraction_diagnosis"
PREDICTIONS = OUT_DIR / "predictions.csv"
OUT_MD = OUT_DIR / "matched_fa.md"
MODELS = ("B1_linear_full", "B2_linear_obs", "B3_mlp_obs")
TARGETS = (0.10, 0.18, 0.30)


def session_metrics(rows: list[dict], scores: np.ndarray, threshold: float) -> dict:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["session"]].append(index)
    events = detected = episodes = false_alarms = 0
    for indices in groups.values():
        indices.sort(key=lambda i: rows[i]["frame_index"])
        times = np.asarray([rows[i]["timestamp"] for i in indices])
        truth = np.asarray([rows[i]["y_distracted"] == 1 for i in indices])
        pred = sustained_mask(scores[indices] >= threshold, 2)
        for start, end in runs(truth):
            if times[end] - times[start] < 0.8:
                continue
            if any(rows[i]["y_unobservable"] == 1 for i in indices[start:end + 1]):
                continue
            if not any(rows[i]["m_scorable"] == 1 for i in indices[start:end + 1]):
                continue
            events += 1
            detected += int(pred[start:end + 1].any())
        for start, end in runs(~truth):
            if times[end] - times[start] < 0.8:
                continue
            episodes += 1
            false_alarms += int(pred[start:end + 1].any())
    return {
        "events": events,
        "detected": detected,
        "episodes": episodes,
        "false_alarms": false_alarms,
        "event_recall": detected / max(events, 1),
        "false_alarm_rate": false_alarms / max(episodes, 1),
    }


def pooled_at(rows: list[dict], scores: np.ndarray, threshold: float) -> dict:
    # All test rows are one pool here; session metrics are pooled.
    return session_metrics(rows, scores, threshold)


def main() -> None:
    aux = load_aux()
    rows = load_predictions(PREDICTIONS, aux)
    by_model: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["model"] in MODELS:
            by_model[row["model"]].append(row)

    lines = [
        "# Event recall at a matched false-alarm rate",
        "",
        "The threshold is chosen on outer-test labels to match the pooled FA "
        "rate; this is an oracle diagnostic. It shows whether per-session "
        "normalisation improves the ranking at the same FA budget, separately "
        "from simply moving the threshold.",
        "",
        "| Model | Calibration | Target FA | Actual FA | Event recall |",
        "|---|---|---:|---:|---:|",
    ]
    for model in MODELS:
        test = [row for row in by_model.get(model, []) if row["split"] == "test"]
        if not test:
            continue
        raw = np.asarray([row["p_smooth"] for row in test], dtype=np.float64)
        variants = {
            "raw": raw,
            "session_z": calibrate_session_z(test, raw),
            "session_warmup_z": calibrate_session_z(test, raw, WARMUP_FRAMES),
            "session_rank": calibrate_session_rank(test, raw),
        }
        for name, scores in variants.items():
            for target in TARGETS:
                best = None
                for cut in THRESHOLD_GRID:
                    metrics = pooled_at(test, scores, cut)
                    gap = abs(metrics["false_alarm_rate"] - target)
                    key = (gap, -metrics["event_recall"])
                    if best is None or key < best[0]:
                        best = (key, cut, metrics)
                if best is None:
                    continue
                _, cut, metrics = best
                lines.append(
                    f"| {model} | {name} | {target:.2f} | "
                    f"{metrics['false_alarm_rate']:.3f} | "
                    f"{metrics['event_recall']:.3f} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_MD}")


if __name__ == "__main__":
    main()
