"""Regenerate the final-report event matrices with the scoped distraction panel.

The drowsiness panel is reused from ``_archive/final_report_removed/final_report_archive``. The
distraction panel is rebuilt from the observable-only face_linear predictions at
the global scoped threshold. Then ``event_matrices.png`` is recombined.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\old_plots\\plot_scoped_event_matrix.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from distraction_observable_eval import load_scorable, scoped_event_metrics
from plot_distraction_event_tables import matrix_png
from wfml_config import RESULTS_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
OUT_DIR = REPO_ROOT / "outputs" / "final_report"
ARCHIVE = REPO_ROOT / "_archive" / "final_report_removed" / "final_report_archive"
DIST_DIR = RESULTS_DIR / "distraction_improve"
PREDICTIONS = DIST_DIR / "scoped_variants" / "predictions.csv"
THRESHOLDS = DIST_DIR / "scoped_thresholds.json"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    drowsy_panel = ARCHIVE / "dmd_event_matrix.png"
    if drowsy_panel.is_file() and not (OUT_DIR / "dmd_event_matrix.png").is_file():
        shutil.copy2(drowsy_panel, OUT_DIR / "dmd_event_matrix.png")

    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    threshold = float(thresholds["face_linear"]["global"]["scoped_f1"])
    scorable = load_scorable()

    rows = []
    with PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] != "face_linear" or row.get("split") != "test":
                continue
            rows.append({
                "fold": int(row["fold"]),
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "p_smooth": float(row["p_smooth"]),
            })

    detected = events = false_alarms = episodes = 0
    for fold in sorted({row["fold"] for row in rows}):
        fold_rows = sorted([row for row in rows if row["fold"] == fold],
                           key=lambda row: (row["session"], row["frame_index"]))
        scores = np.asarray([row["p_smooth"] for row in fold_rows], dtype=np.float64)
        prediction = (scores >= threshold).astype(np.int64)
        report = scoped_event_metrics(fold_rows, prediction, scorable, strict=True)
        detected += int(report["detected"])
        events += int(report["events"])
        false_alarms += int(report["false_alarms"])
        episodes += int(report["episodes"])

    primary = {
        "detected": detected,
        "events": events,
        "false_alarms": false_alarms,
        "episodes": episodes,
    }
    print(f"Scoped matrix: {primary} (threshold {threshold:.2f})")
    matrix_png(primary)

    subprocess.run([sys.executable, str(PROJECT_ROOT / "src" / "old_plots" / "combine_event_matrices.py")],
                   cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
