"""Two final decision-layer confusion matrices: drowsiness and distraction."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
_sys.path.insert(1, str(_Path(__file__).resolve().parents[1] / "studies"))

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_new_decision_confusion_matrices import (
    DISTRACTION_CLASSES,
    STATE_CLASSES,
    STATE_PRIMARY,
    binary_report,
    distraction_title,
    matrix_from,
    panel,
    state_fpr,
    state_title,
)

RESULTS = Path(__file__).resolve().parents[2] / "experiments" / "whole_frame_multilabel" / "results"
OUT_DIR = RESULTS / "final_matrices"


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    drowsy_rows = [row for row in load_csv(RESULTS / "drowsiness_realtime" / "records.csv")
                   if row["protocol"] == STATE_PRIMARY]
    drowsy_matrix = matrix_from(drowsy_rows, "state_true", "state_pred", STATE_CLASSES)

    dist_rows = load_csv(RESULTS / "decision_confusion_matrices"
                         / "distraction_records_causal.csv")
    dist_matrix = np.zeros((2, 2), dtype=np.int64)
    for row in dist_rows:
        dist_matrix[int(row["y"]), int(row["pred_causal_z_balacc"])] += 1

    figure, axis = plt.subplots(figsize=(6.4, 5.6))
    panel(axis, drowsy_matrix, STATE_CLASSES,
          state_title(drowsy_matrix, drowsy_rows, "Drowsiness — final real-time model"),
          "#2f7d4f")
    figure.tight_layout()
    figure.savefig(OUT_DIR / "drowsiness_final.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.0, 5.4))
    panel(axis, dist_matrix, DISTRACTION_CLASSES,
          distraction_title(dist_matrix, "Distraction — final real-time model"),
          "#7d3f9c")
    figure.tight_layout()
    figure.savefig(OUT_DIR / "distraction_final.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)

    print(f"Drowsiness FPR: {state_fpr(drowsy_rows):.3f}")
    print(f"Distraction: {binary_report(dist_matrix)}")
    print(f"Wrote {OUT_DIR / 'drowsiness_final.png'}")
    print(f"Wrote {OUT_DIR / 'distraction_final.png'}")


if __name__ == "__main__":
    main()
