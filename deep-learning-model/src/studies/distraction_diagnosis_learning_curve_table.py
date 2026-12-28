"""Regenerate learning_curve.md from the saved per-fold learning curve CSV."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import statistics as stats
from collections import defaultdict
from pathlib import Path

from wfml_config import RESULTS_DIR

OUT_DIR = RESULTS_DIR / "distraction_diagnosis"
CSV_PATH = OUT_DIR / "learning_curve.csv"
MD_PATH = OUT_DIR / "learning_curve.md"


def mean_sd(values):
    clean = [float(value) for value in values if value not in ("", "nan")]
    if not clean:
        return float("nan"), float("nan")
    return stats.mean(clean), (stats.stdev(clean) if len(clean) > 1 else 0.0)


def main() -> None:
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    variants = sorted({row["variant"] for row in rows})
    sizes = sorted({int(row["train_drivers"]) for row in rows})
    operating_points = ("scoped_f1", "scoped_event_fa30", "scoped_fpr05")
    lines = [
        "# Data-size probe",
        "",
        "B2 is retrained on the first `k` training drivers of each fold (sorted "
        "driver IDs, nested). The inner drivers, test drivers, features, target "
        "and scoped threshold protocol are unchanged. The last point (`k=10`) is "
        "the full training set for this split.",
        "",
        "The same model is shown at three inner-selected operating points. Event "
        "recall and FA rate move together: a larger training set can select a "
        "lower threshold, so the `scoped_f1` row is not a matched-FA comparison. "
        "`scoped_event_fa30` is the closest inner-selected matched-FA view.",
        "",
        "| Variant | Train drivers | Operating point | Threshold | Frame macro-F1 | Event recall | Within 1 s | FA rate |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for variant in variants:
        for size in sizes:
            for operating_point in operating_points:
                subset = [row for row in rows
                          if row["variant"] == variant
                          and int(row["train_drivers"]) == size
                          and row["operating_point"] == operating_point]
                if not subset:
                    continue
                def pair(key):
                    mean, sd = mean_sd([row[key] for row in subset])
                    return f"{mean:.3f} +/- {sd:.3f}"
                lines.append(
                    f"| {variant} | {size} | {operating_point} | "
                    f"{stats.mean([float(row['threshold']) for row in subset]):.2f} | "
                    f"{pair('frame_macro_f1')} | {pair('event_event_recall')} | "
                    f"{pair('event_within_1s')} | {pair('event_false_alarm_rate')} |")
    MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {MD_PATH}")


if __name__ == "__main__":
    main()
