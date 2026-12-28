from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"

BLUE = "#2f6db3"
RED = "#c23b3b"
HEADER_BG = "#243b55"
MEAN_BG = "#dfe8f3"
ALT_BG = "#f7f9fc"
BORDER = "#c9d2dc"


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def values(rows: list[dict], key: str, arm: str) -> dict[str, float]:
    return {
        row[key]: float(row["State accuracy"])
        for row in rows
        if row["arm"] == arm and row["State accuracy"]
    }


def make_table(axis, rows: list[dict], key: str, title: str, order) -> None:
    wfml = values(rows, key, "Whole frame CNN")
    v2 = values(rows, key, "Multi crop CNN")
    labels = [label for label in wfml if label in v2]
    labels = order(labels)

    body = []
    for label in labels:
        delta = wfml[label] - v2[label]
        body.append([
            label,
            f"{wfml[label]:.3f}",
            f"{v2[label]:.3f}",
            f"{delta:+.3f}",
        ])

    wfml_values = [wfml[label] for label in labels]
    v2_values = [v2[label] for label in labels]
    wfml_mean = mean(wfml_values)
    wfml_std = stdev(wfml_values) if len(wfml_values) > 1 else 0.0
    v2_mean = mean(v2_values)
    v2_std = stdev(v2_values) if len(v2_values) > 1 else 0.0
    delta_mean = wfml_mean - v2_mean
    body.append([
        "mean ± SD",
        f"{wfml_mean:.3f} ± {wfml_std:.3f}",
        f"{v2_mean:.3f} ± {v2_std:.3f}",
        f"{delta_mean:+.3f}",
    ])

    columns = [
        key.capitalize(),
        "Whole frame CNN",
        "Multi crop CNN",
        "Δ (Whole Frame − Multi Crop)",
    ]
    table = axis.table(
        cellText=body,
        colLabels=columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.18, 0.25, 0.24, 0.33],
        bbox=[0.0, 0.0, 1.0, 0.94],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.6)

    row_height = 0.94 / (len(body) + 1)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor(BORDER)
        cell.set_linewidth(0.7)
        cell.set_height(row_height)
        if row == 0:
            cell.set_facecolor(HEADER_BG)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        elif row == len(body):
            cell.set_facecolor(MEAN_BG)
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("white" if row % 2 else ALT_BG)

        if row > 0 and column == 3:
            cell.get_text().set_color("#444444")

    axis.set_title(title, fontsize=14, fontweight="bold", pad=14)
    axis.axis("off")


def main() -> None:
    fold_rows = load_rows(RESULTS_DIR / "requested_per_fold.csv")
    driver_rows = load_rows(RESULTS_DIR / "requested_per_driver.csv")

    figure, axes = plt.subplots(
        2, 1, figsize=(12.0, 13.2),
        gridspec_kw={"height_ratios": [1.0, 2.5]},
    )
    make_table(
        axes[0], fold_rows, "fold", "State accuracy per fold",
        order=lambda labels: sorted(labels, key=int),
    )
    make_table(
        axes[1], driver_rows, "driver", "State accuracy per driver",
        order=lambda labels: sorted(
            labels,
            key=lambda label: -values(driver_rows, "driver", "Multi crop CNN")[label],
        ),
    )

    figure.text(
        0.5, 0.012,
        "Mean ± sample SD (n−1). Δ = Whole frame CNN − Multi crop CNN. "
        "gE_28 excluded: no state/drowsiness labels. Always-alert baseline: 0.767 ± 0.065 (folds), 0.772 ± 0.083 (drivers).",
        ha="center", va="bottom", fontsize=9, color="#444444",
    )
    figure.tight_layout(rect=(0, 0.035, 1, 1.0))

    png = RESULTS_DIR / "state_accuracy_tables.png"
    pdf = RESULTS_DIR / "state_accuracy_tables.pdf"
    figure.savefig(png, dpi=220, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    print(f"PNG -> {png}")
    print(f"PDF -> {pdf}")

    # Separate one-table images.
    fold_png = RESULTS_DIR / "state_accuracy_per_fold_table.png"
    fold_pdf = RESULTS_DIR / "state_accuracy_per_fold_table.pdf"
    fold_figure, fold_axis = plt.subplots(figsize=(12.0, 4.6))
    make_table(
        fold_axis, fold_rows, "fold", "State accuracy per fold",
        order=lambda labels: sorted(labels, key=int),
    )
    fold_figure.text(
        0.5, 0.015,
        "Mean ± sample SD (n−1). Δ = Whole frame CNN − Multi crop CNN. "
        "Always-alert baseline: 0.767 ± 0.065 (folds), 0.772 ± 0.083 (drivers).",
        ha="center", va="bottom", fontsize=9, color="#444444",
    )
    fold_figure.tight_layout(rect=(0, 0.06, 1, 1.0))
    fold_figure.savefig(fold_png, dpi=220, bbox_inches="tight")
    fold_figure.savefig(fold_pdf, bbox_inches="tight")
    plt.close(fold_figure)
    print(f"PNG -> {fold_png}")
    print(f"PDF -> {fold_pdf}")

    driver_png = RESULTS_DIR / "state_accuracy_per_driver_table.png"
    driver_pdf = RESULTS_DIR / "state_accuracy_per_driver_table.pdf"
    driver_figure, driver_axis = plt.subplots(figsize=(12.0, 8.8))
    make_table(
        driver_axis, driver_rows, "driver", "State accuracy per driver",
        order=lambda labels: sorted(
            labels,
            key=lambda label: -values(driver_rows, "driver", "Multi crop CNN")[label],
        ),
    )
    driver_figure.text(
        0.5, 0.015,
        "Mean ± sample SD (n−1). Δ = Whole frame CNN − Multi crop CNN. "
        "gE_28 excluded: no state/drowsiness labels. "
        "Always-alert baseline: 0.767 ± 0.065 (folds), 0.772 ± 0.083 (drivers).",
        ha="center", va="bottom", fontsize=9, color="#444444",
    )
    driver_figure.tight_layout(rect=(0, 0.05, 1, 1.0))
    driver_figure.savefig(driver_png, dpi=220, bbox_inches="tight")
    driver_figure.savefig(driver_pdf, bbox_inches="tight")
    plt.close(driver_figure)
    print(f"PNG -> {driver_png}")
    print(f"PDF -> {driver_pdf}")


if __name__ == "__main__":
    main()
