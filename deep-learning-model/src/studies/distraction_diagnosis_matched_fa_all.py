"""Matched-FA diagnostic for all diagnosis models, including B4."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from distraction_diagnosis_report import counts_for_session, pooled_metrics
from wfml_config import RESULTS_DIR, THRESHOLD_GRID

OUT_DIR = RESULTS_DIR / "distraction_diagnosis"
FILES = [
    OUT_DIR / "predictions.csv",
    OUT_DIR / "finetune_predictions.csv",
    OUT_DIR / "same_subset_predictions.csv",
    OUT_DIR / "ensemble_predictions.csv",
    OUT_DIR / "tta_ensemble_predictions.csv",
    OUT_DIR / "loo_predictions.csv",
]
MODELS = ("B1_linear_full", "B1_linear_full_existing", "B2_linear_obs", "B3_mlp_obs",
          "B2_same_subset", "B4_finetune_obs", "B2_ensemble5",
          "B2_ensemble5_tta", "B2_linear_obs_loo")
TARGETS = (0.10, 0.18, 0.30)


def load_rows(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") != "test":
                continue
            rows.append({
                "model": row.get("model") or row.get("variant"),
                "fold": int(row["fold"]),
                "driver": row["driver"],
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "split": "test",
                "y_distracted": int(row["y_distracted"]),
                "m_scorable": int(row.get("m_scorable", 1)),
                "y_unobservable": int(row.get("y_unobservable", 0)),
                "p_smooth": float(row["p_smooth"]),
            })
    return rows


def main() -> None:
    by_model: dict[str, list[dict]] = defaultdict(list)
    for path in FILES:
        for row in load_rows(path):
            by_model[row["model"]].append(row)
    lines = [
        "# Event recall at a matched false-alarm rate (all models)",
        "",
        "Threshold chosen on outer-test labels to match the pooled FA rate; "
        "oracle diagnostic, not a deployable operating point.",
        "",
        "| Model | Target FA | Actual FA | Event recall | Threshold |",
        "|---|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        rows = by_model.get(model, [])
        if not rows:
            continue
        by_session: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            by_session[row["session"]].append(row)
        for target in TARGETS:
            best = None
            for cut in THRESHOLD_GRID:
                total = {"events": 0, "detected": 0, "episodes": 0,
                         "false_alarms": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
                for session_rows in by_session.values():
                    counts = counts_for_session(session_rows, cut)
                    for key in total:
                        total[key] += counts[key]
                metrics = pooled_metrics(total)
                gap = abs(metrics["false_alarm_rate"] - target)
                key = (gap, -metrics["event_recall"])
                if best is None or key < best[0]:
                    best = (key, cut, metrics)
            if best is None:
                continue
            _, cut, metrics = best
            lines.append(
                f"| {model} | {target:.2f} | {metrics['false_alarm_rate']:.3f} | "
                f"{metrics['event_recall']:.3f} | {cut:.2f} |")
    path = OUT_DIR / "matched_fa_all.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
