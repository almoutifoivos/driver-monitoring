"""PNG/PDF table: YawDD external yawn results vs majority baseline."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import statistics as stats
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "experiments" / "yawdd_external"
SUMMARY = OUT_DIR / "summary.csv"
PER_FOLD = OUT_DIR / "per_fold.csv"


def fmt(mean: float, sd: float) -> str:
    return f"{mean:.3f} ± {sd:.3f}"


def main() -> None:
    summary = next(csv.DictReader(SUMMARY.open(encoding="utf-8")))
    folds = list(csv.DictReader(PER_FOLD.open(encoding="utf-8")))

    accuracy = (float(summary["accuracy_mean"]), float(summary["accuracy_sd"]))
    macro_f1 = (float(summary["macro_f1_mean"]), float(summary["macro_f1_sd"]))
    fpr_values = [
        int(row["fp"]) / (int(row["fp"]) + int(row["tn"]))
        for row in folds
    ]
    fpr = (float(stats.mean(fpr_values)), float(stats.stdev(fpr_values)))

    n = int(summary["n"])
    positives = int(summary["label_pos"])
    positive_rate = positives / max(n, 1)
    majority_accuracy = 1.0 - positive_rate
    majority_f1_negative = 2 * majority_accuracy / (1 + majority_accuracy)
    majority_macro_f1 = majority_f1_negative / 2.0
    majority_fpr = 0.0

    rows = [
        ["YawDD results", fmt(*accuracy), fmt(*macro_f1), fmt(*fpr)],
        ["YawDD majority baseline",
         fmt(majority_accuracy, 0.0),
         fmt(majority_macro_f1, 0.0),
         fmt(majority_fpr, 0.0)],
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    figure, axis = plt.subplots(figsize=(12.6, 4.9))
    axis.set_axis_off()

    figure.suptitle(
        "YawDD Dash external yawn validation",
        fontsize=17, fontweight="bold", y=0.97,
    )
    figure.text(
        0.5, 0.845,
        "Zero-shot: all 29 Dash videos held out · YawDD+ frame-level labels · "
        "DMD 5-fold heads · 3 fps · no target tuning",
        ha="center", fontsize=10.2, color="#444444",
    )

    table = axis.table(
        cellText=rows,
        colLabels=["Model", "Accuracy", "Macro-F1", "FPR"],
        cellLoc="center",
        colWidths=[0.30, 0.23, 0.23, 0.23],
        bbox=[0.03, 0.30, 0.94, 0.40],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11.5)

    for column in range(4):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
        cell.set_linewidth(1.0)

    for row_index in (1, 2):
        for column in range(4):
            cell = table[row_index, column]
            cell.set_facecolor("#e8f3ea" if row_index == 1 else "#f4f4f4")
            cell.set_edgecolor("#cfcfcf")
            cell.set_linewidth(0.5)
            if column == 0:
                cell.set_text_props(ha="left", fontweight="bold")
            if row_index == 1:
                cell.set_text_props(fontweight="bold")

    figure.text(
        0.03, 0.13,
        "Mean ± sample SD across the 5 DMD folds. FPR = false positives among true "
        "no-yawn frames.\n"
        "Majority baseline = always “no yawn”. No target training and no target "
        "threshold tuning; DMD fold thresholds used as-is.",
        ha="left", va="top", fontsize=9.2, color="#555555",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT_DIR / "yawdd_external_table.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "yawdd_external_table.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Wrote {OUT_DIR / 'yawdd_external_table.png'}")
    print(f"Wrote {OUT_DIR / 'yawdd_external_table.pdf'}")


if __name__ == "__main__":
    main()
