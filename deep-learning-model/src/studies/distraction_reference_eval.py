"""Reference evaluation of the current 3 fps face-crop distraction branch.

Reads the existing out-of-fold predictions and reports the same frame/event
metrics as ``distraction_improve.py`` at four operating points:

    fixed_0.5        the current final-report threshold
    inner_f1         per-fold inner F1 threshold
    inner_fpr05      per-fold threshold with inner FPR <= 5%
    inner_fpr10      per-fold threshold with inner FPR <= 10%

This is the reference row the new variants should beat at matched FPR.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_reference_eval.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import json
import statistics as stats
from collections import defaultdict
from pathlib import Path

import numpy as np

from distraction_improve import event_report, frame_report, mean_sd
from wfml_config import RESULTS_DIR

PREDICTIONS = RESULTS_DIR.parent.parent / "results" / "predictions_face_aux.csv"
THRESHOLDS = RESULTS_DIR / "distraction_face_threshold" / "thresholds.csv"
OUT_DIR = RESULTS_DIR / "distraction_improve"
OPERATING_POINTS = {
    "fixed_0.5": ("raw_050", 0.5),
    "inner_f1": ("raw_f1", None),
    "inner_fpr05": ("raw_fpr05", None),
    "inner_fpr10": ("raw_fpr10", None),
}


def load_thresholds() -> dict[int, dict[str, float]]:
    output = {}
    with THRESHOLDS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            fold = int(row["fold"])
            output[fold] = {key: float(value) for key, value in row.items() if key != "fold"}
    return output


def main() -> None:
    # PREDICTIONS lives in experiments/.../results, not outputs.
    predictions = RESULTS_DIR / "predictions_face_aux.csv"
    if not predictions.is_file():
        raise SystemExit(f"missing {predictions}")
    cuts = load_thresholds()

    rows = []
    with predictions.open(newline="", encoding="utf-8") as handle:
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
                "score": float(row["p_distracted_smooth"]),
            })
    if not rows:
        raise SystemExit("no distraction rows")

    summary = []
    for fold in sorted({row["fold"] for row in rows}):
        fold_rows = [row for row in rows if row["fold"] == fold]
        y = np.asarray([row["y_distracted"] for row in fold_rows], dtype=np.int64)
        scores = np.asarray([row["score"] for row in fold_rows], dtype=np.float64)
        for name, (column, fixed) in OPERATING_POINTS.items():
            cut = fixed if fixed is not None else cuts[fold][column]
            frame = frame_report(y, scores, cut)
            event = event_report(fold_rows, scores, cut)
            summary.append({
                "variant": "face_aux_reference", "fold": fold,
                "operating_point": name, "threshold": cut,
                **{f"frame_{key}": value for key, value in frame.items()},
                **{f"event_{key}": value for key, value in event.items()},
            })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "reference_face_aux.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "# Reference: current face-crop branch at matched operating points",
        "",
        "Out-of-fold 3 fps predictions, same event rule as the final report "
        "(predicted >= 2 frames, truth >= 0.8 s). Thresholds are per fold from "
        "`distraction_face_threshold/thresholds.csv`.",
        "",
        "| Operating point | Threshold | Macro-F1 | Recall | FPR | AUC | Event recall | Within 1 s | FA rate | FA/min |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in OPERATING_POINTS:
        subset = [row for row in summary if row["operating_point"] == name]
        def pair(key):
            mean, sd = mean_sd([float(row[key]) for row in subset])
            return f"{mean:.3f} +/- {sd:.3f}"
        lines.append(
            f"| {name} | {stats.mean([float(row['threshold']) for row in subset]):.2f} | "
            f"{pair('frame_macro_f1')} | {pair('frame_recall')} | "
            f"{pair('frame_fpr')} | {pair('frame_auc')} | "
            f"{pair('event_event_recall')} | {pair('event_within_1s')} | "
            f"{pair('event_false_alarm_rate')} | "
            f"{pair('event_false_alarms_per_min')} |")
    (OUT_DIR / "reference_face_aux.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_DIR / 'reference_face_aux.md'}")


if __name__ == "__main__":
    main()
