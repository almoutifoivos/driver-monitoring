"""Per-category error breakdown for the distraction variants.

Uses the auxiliary labels written by ``build_distraction_aux_labels.py`` to split
positive frames into action-only, gaze-only and both. This shows whether a
variant improves the action side (hands/objects) or the gaze side.

Run from ``deep-learning-model`` after ``distraction_improve.py``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_error_breakdown.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from wfml_config import RESULTS_DIR

OUT_DIR = RESULTS_DIR / "distraction_improve"
PREDICTIONS = OUT_DIR / "predictions.csv"
AUX = OUT_DIR / "aux_labels.csv"
OPERATING_POINTS = {
    "fixed_0.5": None,
    "inner_fpr05": "threshold_inner_fpr05",
    "inner_fpr10": "threshold_inner_fpr10",
}


def main() -> None:
    aux = {}
    with AUX.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            aux[(row["session"], int(row["frame_index"]))] = (
                int(row["y_action"]), int(row["y_gaze"]))
    rows = list(csv.DictReader(PREDICTIONS.open(newline="", encoding="utf-8")))
    if rows and "split" in rows[0]:
        rows = [row for row in rows if row["split"] == "test"]

    variants = sorted({row["variant"] for row in rows})
    lines = [
        "# Per-category error breakdown",
        "",
        "Positive frames split by the DMD auxiliary labels. `action_only` = a "
        "distracting driver action without an off-road gaze label; `gaze_only` = "
        "off-road gaze without an action; `both` = both.",
        "",
    ]
    for variant in variants:
        lines += [f"## {variant}", "",
                  "| Operating point | Category | Positives | Recall | Missed |",
                  "|---|---|---:|---:|---:|"]
        for operating_point, threshold_field in OPERATING_POINTS.items():
            subset = [row for row in rows if row["variant"] == variant]
            counts = defaultdict(lambda: [0, 0])
            for row in subset:
                key = (row["session"], int(row["frame_index"]))
                if key not in aux:
                    continue
                y_action, y_gaze = aux[key]
                if int(row["y_distracted"]) != 1:
                    continue
                category = ("both" if y_action and y_gaze else
                            "action_only" if y_action else
                            "gaze_only" if y_gaze else "neither")
                threshold = 0.5 if threshold_field is None else float(row[threshold_field])
                pred = float(row["p_smooth"]) >= threshold
                counts[category][0] += 1
                counts[category][1] += int(pred)
            for category in ("action_only", "gaze_only", "both"):
                positives, detected = counts[category]
                if not positives:
                    continue
                lines.append(
                    f"| {operating_point} | {category} | {positives} | "
                    f"{detected / positives:.3f} | {positives - detected} |")
        lines.append("")

    (OUT_DIR / "error_breakdown.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_DIR / 'error_breakdown.md'}")


if __name__ == "__main__":
    main()
