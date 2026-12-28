"""Matched-FA paired bootstrap for the diagnosis models.

The threshold for each model is chosen on outer-test labels to match a pooled
false-alarm rate; this is an oracle diagnostic. The bootstrap resamples whole
sessions and keeps each model's threshold fixed, so the comparison is at a
matched operating point rather than at each model's own inner-selected cut.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_diagnosis_matched_fa_bootstrap.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from distraction_diagnosis_report import (
    counts_for_session,
    load_predictions,
    pooled_metrics,
)
from wfml_config import RESULTS_DIR, THRESHOLD_GRID

OUT_DIR = RESULTS_DIR / "distraction_diagnosis"
OUT_CSV = OUT_DIR / "matched_fa_bootstrap.csv"
OUT_JSON = OUT_DIR / "matched_fa_bootstrap.json"
TARGETS = (0.10, 0.18, 0.30)
N_BOOT = 1000
SEED = 54321


def per_session_counts(rows: list[dict], threshold: float) -> dict[str, dict]:
    by_session: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_session[row["session"]].append(row)
    return {session: counts_for_session(session_rows, threshold)
            for session, session_rows in by_session.items()}


def choose_threshold(per_session_counts: dict[str, dict], target: float) -> tuple[float, dict]:
    best = None
    for cut in THRESHOLD_GRID:
        # This path is only used if we need to recompute; kept for completeness.
        pass
    return 1.0, {}


def main() -> None:
    models: dict[str, list[dict]] = defaultdict(list)
    for path in (
        OUT_DIR / "predictions.csv",
        OUT_DIR / "finetune_predictions.csv",
        OUT_DIR / "same_subset_predictions.csv",
    ):
        for row in load_predictions(path):
            if row["split"] == "test":
                models[row["model"]].append(row)

    comparisons = [
        ("B2_linear_obs", "B1_linear_full"),
        ("B3_mlp_obs", "B2_linear_obs"),
        ("B4_finetune_obs", "B2_same_subset"),
    ]
    rows = []
    evidence = {}
    for target in TARGETS:
        selected = {}
        session_counts = {}
        for name, model_rows in models.items():
            by_session: dict[str, list[dict]] = defaultdict(list)
            for row in model_rows:
                by_session[row["session"]].append(row)
            best = None
            for cut in THRESHOLD_GRID:
                total = {"events": 0, "detected": 0, "episodes": 0,
                         "false_alarms": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
                counts = {session: counts_for_session(session_rows, cut)
                          for session, session_rows in by_session.items()}
                for session_data in counts.values():
                    for key in total:
                        total[key] += session_data[key]
                metrics = pooled_metrics(total)
                gap = abs(metrics["false_alarm_rate"] - target)
                key = (gap, -metrics["event_recall"])
                if best is None or key < best[0]:
                    best = (key, cut, metrics, counts)
            if best is None:
                continue
            _, cut, metrics, counts = best
            selected[name] = (cut, metrics, counts)
            session_counts[name] = counts

        sessions = sorted({session for counts in session_counts.values()
                           for session in counts})
        rng = np.random.default_rng(SEED)
        boot = {pair: [] for pair in comparisons}
        for _ in range(N_BOOT):
            chosen = rng.choice(sessions, size=len(sessions), replace=True)
            recalls = {}
            for name, counts in session_counts.items():
                total = {"events": 0, "detected": 0, "episodes": 0,
                         "false_alarms": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
                for session in chosen:
                    if session in counts:
                        for key in total:
                            total[key] += counts[session][key]
                recalls[name] = pooled_metrics(total)["event_recall"]
            for left, right in comparisons:
                if left in recalls and right in recalls:
                    boot[(left, right)].append(recalls[left] - recalls[right])
        for left, right in comparisons:
            if left not in selected or right not in selected:
                continue
            values = np.asarray(boot[(left, right)], dtype=np.float64)
            row = {
                "target_fa": target,
                "left": left,
                "right": right,
                "left_fa": selected[left][1]["false_alarm_rate"],
                "right_fa": selected[right][1]["false_alarm_rate"],
                "left_recall": selected[left][1]["event_recall"],
                "right_recall": selected[right][1]["event_recall"],
                "delta": float(np.mean(values)),
                "lo": float(np.percentile(values, 2.5)),
                "hi": float(np.percentile(values, 97.5)),
            }
            rows.append(row)
            evidence[f"{left}_minus_{right}_fa{target:.2f}"] = row

    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    OUT_JSON.write_text(json.dumps(evidence, indent=2, default=float), encoding="utf-8")
    lines = [
        "# Matched-FA paired bootstrap",
        "",
        "Each model's threshold is chosen on outer-test labels to match the "
        "pooled FA rate; the bootstrap resamples sessions with the threshold "
        "fixed. Oracle diagnostic, not a deployable operating point.",
        "",
        "| Target FA | Left | Right | Left recall | Right recall | Delta [95% CI] | Left FA | Right FA |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['target_fa']:.2f} | {row['left']} | {row['right']} | "
            f"{row['left_recall']:.3f} | {row['right_recall']:.3f} | "
            f"{row['delta']:+.3f} [{row['lo']:+.3f}, {row['hi']:+.3f}] | "
            f"{row['left_fa']:.3f} | {row['right_fa']:.3f} |")
    (OUT_DIR / "matched_fa_bootstrap.md").write_text("\n".join(lines) + "\n",
                                                     encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
