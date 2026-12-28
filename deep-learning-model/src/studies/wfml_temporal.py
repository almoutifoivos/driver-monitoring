"""Temporal smoothing sensitivity on the existing WF-ML predictions.

This is a fixed-window sensitivity analysis, not a learned sequence model and not
a test-set tuning procedure. The saved thresholds stay fixed; only the moving
average window changes. It answers whether longer temporal context improves the
derived state or event metrics.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path

import numpy as np

from wfml_config import RESULTS_DIR
from wfml_evaluate import (
    PREDICTION_FILES,
    distraction_metrics,
    load_predictions,
    run_events,
    state_report,
)
from wfml_metrics import smooth_by_session


WINDOWS = (1, 2, 3, 5, 7, 9)
LABELS = ("drowsy", "yawning", "distracted")


def apply_window(rows: list[dict], window: int) -> list[dict]:
    smoothed = {
        label: smooth_by_session(rows, [row[f"p_{label}"] for row in rows], window)
        for label in LABELS
    }
    output = []
    for index, row in enumerate(rows):
        p_drowsy = float(smoothed["drowsy"][index])
        p_yawn = float(smoothed["yawning"][index])
        p_dist = float(smoothed["distracted"][index])
        new_row = dict(row)
        new_row["p_drowsy_smooth"] = p_drowsy
        new_row["p_yawning_smooth"] = p_yawn
        new_row["p_distracted_smooth"] = p_dist
        if row["task"] == "state":
            if p_yawn >= row["threshold_yawning"]:
                new_row["state_pred"] = "yawning"
            elif p_drowsy >= row["threshold_drowsy"]:
                new_row["state_pred"] = "drowsy"
            else:
                new_row["state_pred"] = "alert"
            new_row["distracted_pred"] = ""
        else:
            new_row["state_pred"] = ""
            new_row["distracted_pred"] = int(p_dist >= row["threshold_distracted"])
        output.append(new_row)
    return output


def summarize(rows: list[dict]) -> dict:
    state = state_report(rows, "state_true")
    distraction = distraction_metrics(rows)
    events = run_events(rows)
    return {
        "state_macro_f1": state.get("pooled", {}).get("macro_f1", float("nan")),
        "state_accuracy": state.get("pooled", {}).get("accuracy", float("nan")),
        "distraction_macro_f1": distraction.get("macro_f1", float("nan")),
        "distraction_accuracy": distraction.get("accuracy", float("nan")),
        "distraction_mcc": distraction.get("mcc", float("nan")),
        "drowsy_events": events.get("drowsy", {}).get("events", 0),
        "drowsy_detected": events.get("drowsy", {}).get("detected", 0),
        "yawn_events": events.get("yawning", {}).get("events", 0),
        "yawn_detected": events.get("yawning", {}).get("detected", 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fixed temporal-window sensitivity for the saved predictions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--arms", type=str, default="face,face_aux,wfml,whole_aux,v2")
    parser.add_argument("--output", type=Path,
                        default=RESULTS_DIR / "temporal_sensitivity.json")
    args = parser.parse_args()

    arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
    results: dict = {}
    rows_for_table = []

    for arm in arms:
        path = PREDICTION_FILES.get(arm)
        if path is None or not path.is_file():
            print(f"skip {arm}: no predictions")
            continue
        rows = load_predictions(path)
        arm_results = {}
        for window in WINDOWS:
            new_rows = apply_window(rows, window)
            summary = summarize(new_rows)
            arm_results[str(window)] = summary
            rows_for_table.append((arm, window, summary))
        results[arm] = arm_results

    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"{'arm':<10}{'win':>4}{'stateF1':>9}{'distF1':>8}"
          f"{'drowsy':>9}{'yawn':>9}")
    for arm, window, summary in rows_for_table:
        print(f"{arm:<10}{window:>4}{summary['state_macro_f1']:>9.3f}"
              f"{summary['distraction_macro_f1']:>8.3f}"
              f"{summary['drowsy_detected']:>5}/{summary['drowsy_events']:<3}"
              f"{summary['yawn_detected']:>5}/{summary['yawn_events']:<3}")
    print(f"\nTemporal sensitivity -> {args.output}")


if __name__ == "__main__":
    main()
