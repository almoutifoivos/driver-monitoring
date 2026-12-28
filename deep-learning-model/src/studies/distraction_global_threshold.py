"""Global-threshold evaluation for the frozen-feature distraction variants.

Reads the inner and test scores written by ``distraction_improve.py`` and
selects one threshold per variant from pooled unique inner drivers. This avoids
the per-fold threshold instability seen when only two inner drivers are used.

Operating points:
    global_f1          max frame F1 on pooled inner drivers
    global_fpr05       max frame recall subject to FPR <= 0.05
    global_fpr10       max frame recall subject to FPR <= 0.10
    global_event_fa30  max event recall subject to event FA rate <= 0.30

The same threshold is then applied to every outer test fold. Metrics are
mean +/- sample SD across the five folds; the event rule matches the final
report (predicted >= 2 frames, truth >= 0.8 s).

Run from ``deep-learning-model`` after ``distraction_improve.py``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_global_threshold.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import statistics as stats
from collections import defaultdict
from pathlib import Path

import numpy as np

from distraction_improve import (
    event_report,
    frame_report,
    mean_sd,
    predict_scores,
)
from wfml_config import RESULTS_DIR, THRESHOLD_GRID

OUT_DIR = RESULTS_DIR / "distraction_improve"
PREDICTIONS = OUT_DIR / "predictions.csv"
OPERATING_POINTS = ("global_f1", "global_fpr05", "global_fpr10", "global_event_fa30")


def load_predictions() -> list[dict]:
    rows = []
    with PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append({
                "variant": row["variant"],
                "fold": int(row["fold"]),
                "driver": row["driver"],
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "split": row["split"],
                "y_distracted": int(row["y_distracted"]),
                "p_smooth": float(row["p_smooth"]),
            })
    return rows


def choose_threshold(y: np.ndarray, scores: np.ndarray, budget: float | None,
                     metric: str = "recall") -> tuple[float, dict]:
    best = None
    for cut in THRESHOLD_GRID:
        report = frame_report(y, scores, cut)
        if budget is not None and report["fpr"] > budget:
            continue
        value = report["recall"] if metric == "recall" else report["macro_f1"]
        key = (value, -report["fpr"])
        if best is None or key > best[0]:
            best = (key, float(cut), report)
    return (best[1], best[2]) if best is not None else (1.0, {})


def choose_event_threshold(rows: list[dict], scores: np.ndarray,
                           fa_budget: float) -> tuple[float, dict]:
    best = None
    for cut in THRESHOLD_GRID:
        report = event_report(rows, scores, cut)
        if report["false_alarm_rate"] > fa_budget:
            continue
        key = (report["event_recall"], -report["false_alarm_rate"])
        if best is None or key > best[0]:
            best = (key, float(cut), report)
    return (best[1], best[2]) if best is not None else (1.0, {})


def pooled_inner(rows: list[dict]) -> tuple[list[dict], np.ndarray]:
    """One fold per driver: the first fold where the driver is inner."""
    chosen: dict[str, int] = {}
    for row in rows:
        if row["split"] != "inner":
            continue
        chosen.setdefault(row["driver"], row["fold"])
    selected = [row for row in rows
                if row["split"] == "inner" and chosen.get(row["driver"]) == row["fold"]]
    selected.sort(key=lambda row: (row["session"], row["frame_index"]))
    scores = np.asarray([row["p_smooth"] for row in selected], dtype=np.float64)
    return selected, scores


def main() -> None:
    if not PREDICTIONS.is_file():
        raise SystemExit(f"missing {PREDICTIONS}; run distraction_improve.py first")
    rows = load_predictions()
    variants = sorted({row["variant"] for row in rows})
    summary = []

    for variant in variants:
        variant_rows = [row for row in rows if row["variant"] == variant]
        inner_rows, inner_scores = pooled_inner(variant_rows)
        if not inner_rows:
            print(f"skip {variant}: no inner rows")
            continue
        inner_y = np.asarray([row["y_distracted"] for row in inner_rows], dtype=np.int64)
        thresholds = {
            "global_f1": choose_threshold(inner_y, inner_scores, None, "f1")[0],
            "global_fpr05": choose_threshold(inner_y, inner_scores, 0.05, "recall")[0],
            "global_fpr10": choose_threshold(inner_y, inner_scores, 0.10, "recall")[0],
            "global_event_fa30": choose_event_threshold(inner_rows, inner_scores, 0.30)[0],
        }
        print(f"\n{variant}")
        print("  inner drivers:", len({row['driver'] for row in inner_rows}),
              "| thresholds:", {key: round(value, 2) for key, value in thresholds.items()})

        for operating_point in OPERATING_POINTS:
            cut = thresholds[operating_point]
            for fold in sorted({row["fold"] for row in variant_rows}):
                test_rows = [row for row in variant_rows
                             if row["fold"] == fold and row["split"] == "test"]
                if not test_rows:
                    continue
                test_rows.sort(key=lambda row: int(row["frame_index"]))
                test_y = np.asarray([row["y_distracted"] for row in test_rows], dtype=np.int64)
                test_scores = np.asarray([row["p_smooth"] for row in test_rows], dtype=np.float64)
                frame = frame_report(test_y, test_scores, cut)
                event = event_report(test_rows, test_scores, cut)
                summary.append({
                    "variant": variant,
                    "operating_point": operating_point,
                    "fold": fold,
                    "threshold": cut,
                    **{f"frame_{key}": value for key, value in frame.items()},
                    **{f"event_{key}": value for key, value in event.items()},
                })
            print(f"  {operating_point}: threshold {cut:.2f}")

    with (OUT_DIR / "global_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "# Global-threshold distraction results",
        "",
        "One threshold per variant, selected on pooled unique inner drivers and "
        "applied to every outer test fold. No test labels are used for selection. "
        "No backbone fine-tuning and no EAR/MAR.",
        "",
        "| Variant | Operating point | Threshold | Macro-F1 | Recall | FPR | Event recall | Within 1 s | FA rate | FA/min |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in variants:
        for operating_point in OPERATING_POINTS:
            subset = [row for row in summary
                      if row["variant"] == variant and row["operating_point"] == operating_point]
            if not subset:
                continue
            def pair(key: str) -> str:
                mean, sd = mean_sd([float(row[key]) for row in subset])
                return f"{mean:.3f} +/- {sd:.3f}"
            lines.append(
                f"| {variant} | {operating_point} | "
                f"{stats.mean([float(row['threshold']) for row in subset]):.2f} | "
                f"{pair('frame_macro_f1')} | {pair('frame_recall')} | "
                f"{pair('frame_fpr')} | {pair('event_event_recall')} | "
                f"{pair('event_within_1s')} | {pair('event_false_alarm_rate')} | "
                f"{pair('event_false_alarms_per_min')} |")
    (OUT_DIR / "global_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_DIR / 'global_summary.md'}")


if __name__ == "__main__":
    main()
