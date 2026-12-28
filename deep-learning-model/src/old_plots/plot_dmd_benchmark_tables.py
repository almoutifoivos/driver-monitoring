"""Simplified DMD result tables: CNN vs majority baseline.

Two PNG/PDF tables:
* drowsiness (3-class)
* distraction (binary)
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
OUT_DIR = REPO_ROOT / "outputs" / "final_report"
CSV_PATH = (REPO_ROOT / "deep-learning-model" / "experiments" / "whole_frame_multilabel"
            / "results" / "report_tables" / "dmd_benchmark_full.csv")


def load_rows():
    with CSV_PATH.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {(row["task"], row["metric"]): row for row in rows}


def fmt(row, prefix):
    if row is None:
        return "-"
    return f"{float(row[f'{prefix}_mean']):.3f} \u00b1 {float(row[f'{prefix}_sd']):.3f}"


def table(task, fpr_metric, output_stem):
    data = load_rows()
    metrics = [
        ("Accuracy", "Accuracy"),
        ("Macro-F1", "Macro-F1"),
        ("FPR", fpr_metric),
    ]

    header = ["Model"] + [label for label, _ in metrics]
    body = [
        ["CNN", *[fmt(data.get((f"{task}/per_fold", key)), "cnn") for _, key in metrics]],
        ["Majority baseline",
         *[fmt(data.get((f"{task}/per_fold", key)), "baseline") for _, key in metrics]],
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    figure, axis = plt.subplots(figsize=(8.6, 2.9))
    axis.set_axis_off()
    table_obj = axis.table(
        cellText=body,
        colLabels=header,
        cellLoc="center",
        colWidths=[0.34, 0.22, 0.22, 0.22],
        bbox=[0.02, 0.04, 0.96, 0.88],
    )
    table_obj.auto_set_font_size(False)
    table_obj.set_fontsize(10.6)

    for column in range(len(header)):
        cell = table_obj[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
        cell.set_linewidth(1.0)

    for row_index in range(1, len(body) + 1):
        for column in range(len(header)):
            cell = table_obj[row_index, column]
            cell.set_facecolor("#e8f3ea" if row_index == 1 else "#f0f0f0")
            cell.set_edgecolor("#cfcfcf")
            cell.set_linewidth(0.5)
            if column == 0:
                cell.set_text_props(ha="left", fontweight="bold")
            if row_index == len(body):
                cell.set_text_props(style="italic")

    figure.savefig(OUT_DIR / f"{output_stem}.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / f"{output_stem}.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Wrote {OUT_DIR / (output_stem + '.png')}")


def main() -> None:
    table("state", "FPR (any non-alert)", "dmd_drowsiness_metrics")
    table("distraction", "FPR", "dmd_distraction_metrics")


if __name__ == "__main__":
    main()
