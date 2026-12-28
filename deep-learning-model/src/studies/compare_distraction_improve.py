"""Compare the new frozen-feature variants with the current face-crop branch.

Reads:
    results/distraction_improve/summary.csv
    results/distraction_improve/reference_face_aux.csv

Writes:
    results/distraction_improve/combined_summary.md
    results/distraction_improve/combined_summary.csv

The paired delta is computed per fold (variant - reference) and then averaged,
so the fold variance is visible instead of hidden by pooling.

Run from ``deep-learning-model`` after ``distraction_improve.py`` and
``distraction_reference_eval.py``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\compare_distraction_improve.py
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

from wfml_config import RESULTS_DIR

OUT_DIR = RESULTS_DIR / "distraction_improve"
SUMMARY = OUT_DIR / "summary.csv"
REFERENCE = OUT_DIR / "reference_face_aux.csv"
METRICS = (
    ("frame_macro_f1", "Macro-F1"),
    ("frame_recall", "Recall"),
    ("frame_fpr", "FPR"),
    ("frame_auc", "AUC"),
    ("event_recall", "Event recall"),
    ("event_within_1s", "Within 1 s"),
    ("event_coverage_50", "Coverage >=50%"),
    ("event_false_alarm_rate", "FA rate"),
    ("event_false_alarms_per_min", "FA/min"),
    ("event_median_lag", "Median lag"),
)
ALIASES = {"event_event_recall": "event_recall"}


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def normalise(rows: list[dict], variant: str | None = None) -> list[dict]:
    output = []
    for row in rows:
        item = dict(row)
        for source, target in ALIASES.items():
            if source in item:
                item[target] = item[source]
        if variant is not None:
            item["variant"] = variant
        output.append(item)
    return output


def mean_sd(values: list[float]) -> tuple[float, float]:
    clean = [value for value in values if value == value]
    if not clean:
        return float("nan"), float("nan")
    if len(clean) == 1:
        return clean[0], 0.0
    return stats.mean(clean), stats.stdev(clean)


def main() -> None:
    if not SUMMARY.is_file():
        raise SystemExit(f"missing {SUMMARY}")
    new_rows = normalise(read_rows(SUMMARY))
    ref_rows = normalise(read_rows(REFERENCE), "face_aux_reference") if REFERENCE.is_file() else []
    all_rows = new_rows + ref_rows

    by_key = defaultdict(dict)
    for row in all_rows:
        by_key[(row["variant"], row["operating_point"], int(row["fold"]))] = row

    variants = sorted({row["variant"] for row in new_rows})
    operating_points = sorted({row["operating_point"] for row in new_rows})
    ref_by_fold = {
        (row["operating_point"], int(row["fold"])): row for row in ref_rows
    }

    output_rows = []
    for variant in variants:
        for operating_point in operating_points:
            fold_rows = [
                by_key[(variant, operating_point, fold)]
                for fold in sorted({int(row["fold"]) for row in new_rows
                                    if row["variant"] == variant
                                    and row["operating_point"] == operating_point})
                if (variant, operating_point, fold) in by_key
            ]
            if not fold_rows:
                continue
            for key, label in METRICS:
                values = [float(row[key]) for row in fold_rows if key in row]
                mean, sd = mean_sd(values)
                deltas = []
                for row in fold_rows:
                    ref = ref_by_fold.get((operating_point, int(row["fold"])))
                    if ref is not None and key in row and key in ref:
                        deltas.append(float(row[key]) - float(ref[key]))
                delta_mean, delta_sd = mean_sd(deltas)
                wins = sum(1 for value in deltas if value > 0)
                if key in ("frame_fpr", "event_false_alarm_rate",
                           "event_false_alarms_per_min", "event_median_lag"):
                    wins = sum(1 for value in deltas if value < 0)
                output_rows.append({
                    "variant": variant,
                    "operating_point": operating_point,
                    "metric": key,
                    "label": label,
                    "mean": mean,
                    "sd": sd,
                    "delta_vs_reference_mean": delta_mean,
                    "delta_vs_reference_sd": delta_sd,
                    "wins_vs_reference": wins,
                    "folds": len(values),
                })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "combined_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)

    lines = [
        "# Frozen-feature distraction variants vs current face-crop branch",
        "",
        "Mean +/- sample SD across the 5 outer folds. Paired delta is variant minus "
        "`face_aux_reference` on the same fold. No fine-tuning and no EAR/MAR.",
        "",
    ]
    for operating_point in ("inner_fpr05", "inner_fpr10", "fixed_0.5", "inner_f1"):
        if operating_point not in operating_points:
            continue
        lines += [
            f"## {operating_point}",
            "",
            "| Variant | Macro-F1 | Recall | FPR | Event recall | Within 1 s | FA rate | FA/min |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for variant in variants:
            subset = [row for row in output_rows
                      if row["variant"] == variant
                      and row["operating_point"] == operating_point]
            if not subset:
                continue
            values = {row["metric"]: row for row in subset}
            def cell(key: str) -> str:
                row = values.get(key)
                if row is None:
                    return "-"
                return f"{row['mean']:.3f} +/- {row['sd']:.3f}"
            lines.append(
                f"| {variant} | {cell('frame_macro_f1')} | {cell('frame_recall')} | "
                f"{cell('frame_fpr')} | {cell('event_recall')} | "
                f"{cell('event_within_1s')} | {cell('event_false_alarm_rate')} | "
                f"{cell('event_false_alarms_per_min')} |")
        if ref_rows:
            subset = [row for row in ref_rows
                      if row["operating_point"] == operating_point]
            if subset:
                def cell_ref(key: str) -> str:
                    mean, sd = mean_sd([float(row[key]) for row in subset if key in row])
                    return "-" if mean != mean else f"{mean:.3f} +/- {sd:.3f}"
                lines.append(
                    f"| **face_aux_reference** | {cell_ref('frame_macro_f1')} | "
                    f"{cell_ref('frame_recall')} | {cell_ref('frame_fpr')} | "
                    f"{cell_ref('event_recall')} | {cell_ref('event_within_1s')} | "
                    f"{cell_ref('event_false_alarm_rate')} | "
                    f"{cell_ref('event_false_alarms_per_min')} |")
        lines.append("")

    lines += [
        "## Paired delta vs reference at inner_fpr05",
        "",
        "| Variant | Event recall delta | FA-rate delta | Macro-F1 delta | Folds better on recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for variant in variants:
        subset = [row for row in output_rows
                  if row["variant"] == variant and row["operating_point"] == "inner_fpr05"]
        values = {row["metric"]: row for row in subset}
        if not values:
            continue
        def delta(key: str) -> str:
            row = values.get(key)
            return "-" if row is None else f"{row['delta_vs_reference_mean']:+.3f} +/- {row['delta_vs_reference_sd']:.3f}"
        wins = values.get("event_recall", {}).get("wins_vs_reference", 0)
        lines.append(
            f"| {variant} | {delta('event_recall')} | "
            f"{delta('event_false_alarm_rate')} | {delta('frame_macro_f1')} | {wins}/5 |")

    (OUT_DIR / "combined_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_DIR / 'combined_summary.md'}")


if __name__ == "__main__":
    main()
