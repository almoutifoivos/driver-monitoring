"""Regenerate the state-accuracy figures with the raw and normalised conditions.

Raw  = official protocol (requested_per_*.csv).
Norm = per-session z-score (normalized_eval/per_*.csv, acc_norm).

Writes the same four file names as the original plotting scripts, after the
originals have been copied to normalized_eval/backup_original/.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import shutil
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
NORM_DIR = RESULTS_DIR / "normalized_eval"
BACKUP_DIR = NORM_DIR / "backup_original"

BLUE = "#2f6db3"
RED = "#c23b3b"
HEADER_BG = "#243b55"
MEAN_BG = "#dfe8f3"
ALT_BG = "#f7f9fc"
BORDER = "#c9d2dc"

ARMS = {"wfml": "Whole frame CNN", "v2": "Multi crop CNN"}
FIGURES = [
    "state_accuracy_tables.png", "state_accuracy_tables.pdf",
    "state_accuracy_per_fold_table.png", "state_accuracy_per_fold_table.pdf",
    "state_accuracy_per_driver_table.png", "state_accuracy_per_driver_table.pdf",
    "state_accuracy_per_fold_driver.png", "state_accuracy_per_fold_driver.pdf",
]


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_scope(scope: str) -> dict:
    """Return label list plus raw/normalised values for both arms."""
    raw_rows = load_rows(RESULTS_DIR / f"requested_per_{scope}.csv")
    norm_rows = load_rows(NORM_DIR / f"per_{scope}.csv")

    key = scope
    values = {("wfml", "raw"): {}, ("wfml", "norm"): {},
              ("v2", "raw"): {}, ("v2", "norm"): {}}
    for row in raw_rows:
        arm = next((a for a, label in ARMS.items() if label == row["arm"]), None)
        if arm is None or not row["State accuracy"]:
            continue
        values[(arm, "raw")][row[key]] = float(row["State accuracy"])
    for row in norm_rows:
        values[(row["arm"], "norm")][row[key]] = float(row["acc_norm"])

    labels = [label for label in values[("wfml", "raw")]
              if all(label in values[(arm, cond)] for arm in ARMS for cond in ("raw", "norm"))]
    return {"labels": labels, **{f"{arm}_{cond}": table for (arm, cond), table in values.items()}}


def make_table(axis, data: dict, title: str, order, label_header: str) -> None:
    labels = order(list(data["labels"]))
    columns = [label_header, "Whole frame\nraw", "Whole frame\nnorm",
               "Multi crop\nraw", "Multi crop\nnorm"]
    body = []
    for label in labels:
        body.append([
            label,
            f"{data['wfml_raw'][label]:.3f}",
            f"{data['wfml_norm'][label]:.3f}",
            f"{data['v2_raw'][label]:.3f}",
            f"{data['v2_norm'][label]:.3f}",
        ])
    means = {}
    for name in ("wfml_raw", "wfml_norm", "v2_raw", "v2_norm"):
        values = [data[name][label] for label in labels]
        means[name] = (mean(values), stdev(values) if len(values) > 1 else 0.0)
    body.append([
        "mean ± SD",
        f"{means['wfml_raw'][0]:.3f}±{means['wfml_raw'][1]:.3f}",
        f"{means['wfml_norm'][0]:.3f}±{means['wfml_norm'][1]:.3f}",
        f"{means['v2_raw'][0]:.3f}±{means['v2_raw'][1]:.3f}",
        f"{means['v2_norm'][0]:.3f}±{means['v2_norm'][1]:.3f}",
    ])

    table = axis.table(
        cellText=body, colLabels=columns, cellLoc="center", colLoc="center",
        loc="center", colWidths=[0.17, 0.2075, 0.2075, 0.2075, 0.2075],
        bbox=[0.0, 0.0, 1.0, 0.94],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.2)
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
        if row > 0 and column in (2, 4):
            cell.get_text().set_color("#1f4e79")
    axis.set_title(title, fontsize=14, fontweight="bold", pad=14)
    axis.axis("off")


def draw_panel(axis, data: dict, labels: list[str], title: str, cond: str) -> None:
    wfml = data[f"wfml_{cond}"]
    v2 = data[f"v2_{cond}"]
    y = np.arange(1, len(labels) + 1)
    for position, key in zip(y, labels):
        axis.plot([v2[key], wfml[key]], [position, position],
                  color="#cccccc", linewidth=1.2, zorder=1)
        axis.scatter([v2[key]], [position], color=RED, s=42, zorder=3)
        axis.scatter([wfml[key]], [position], color=BLUE, s=42, zorder=3)
        delta = wfml[key] - v2[key]
        text = (f"Whole frame +{delta:.2f}" if delta >= 0
                else f"Multi crop +{abs(delta):.2f}")
        axis.text(1.015, position, text, transform=axis.get_yaxis_transform(),
                  ha="left", va="center", fontsize=7.2,
                  color=BLUE if delta >= 0 else RED)

    wfml_values = [wfml[key] for key in labels]
    v2_values = [v2[key] for key in labels]
    wfml_mean = mean(wfml_values)
    wfml_std = stdev(wfml_values) if len(wfml_values) > 1 else 0.0
    v2_mean = mean(v2_values)
    v2_std = stdev(v2_values) if len(v2_values) > 1 else 0.0
    axis.errorbar([v2_mean], [0], xerr=[v2_std], fmt="o", color=RED, ecolor=RED,
                  elinewidth=1.8, capsize=5, markersize=6, zorder=4)
    axis.errorbar([wfml_mean], [0], xerr=[wfml_std], fmt="o", color=BLUE, ecolor=BLUE,
                  elinewidth=1.8, capsize=5, markersize=6, zorder=4)

    axis.set_yticks([0] + list(y))
    axis.set_yticklabels(["mean ± SD"] + labels, fontsize=7.8)
    axis.set_ylim(len(labels) + 0.5, -0.8)
    axis.set_xlim(0.25, 1.01)
    axis.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axis.set_xlabel("State accuracy", fontsize=9)
    axis.set_title(
        f"{title}\nWhole frame {wfml_mean:.3f}±{wfml_std:.3f}   |   Multi crop {v2_mean:.3f}±{v2_std:.3f}",
        fontsize=10.5, fontweight="bold", pad=8,
    )
    axis.grid(axis="x", alpha=0.25, linestyle="--", linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        axis.spines[spine].set_visible(False)
    axis.axvline(1.005, color="#bbbbbb", linewidth=0.8, clip_on=False)


def save(figure, stem: str) -> None:
    figure.savefig(RESULTS_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    figure.savefig(RESULTS_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)
    print(f"updated {stem}.png/.pdf")


def main() -> None:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for name in FIGURES:
        source = RESULTS_DIR / name
        if source.is_file() and not (BACKUP_DIR / name).exists():
            shutil.copy2(source, BACKUP_DIR / name)

    driver = build_scope("driver")
    fold = build_scope("fold")

    fold_order = lambda labels: sorted(labels, key=int)
    driver_order = lambda labels: sorted(labels, key=lambda label: -driver["v2_raw"][label])

    # Combined fold + driver tables.
    figure, axes = plt.subplots(2, 1, figsize=(13.0, 13.4),
                                gridspec_kw={"height_ratios": [1.0, 2.5]})
    make_table(axes[0], fold, "State accuracy per fold (raw vs normalised)", fold_order, "Fold")
    make_table(axes[1], driver, "State accuracy per driver (raw vs normalised)",
               driver_order, "Driver")
    figure.text(0.5, 0.012,
                "Raw = official primary protocol. Norm = post-hoc per-session z-score; thresholds tuned on "
                "inner-validation drivers only. Mean ± sample SD (n−1). Norm SD is not comparable: "
                "per-session z-scoring forces mean 0 / SD 1. Always-alert baseline 0.767 ± 0.065 (folds), "
                "0.772 ± 0.083 (drivers).",
                ha="center", va="bottom", fontsize=8.2, color="#444444")
    figure.tight_layout(rect=(0, 0.035, 1, 1.0))
    save(figure, "state_accuracy_tables")

    # Separate fold table.
    figure, axis = plt.subplots(figsize=(12.4, 4.8))
    make_table(axis, fold, "State accuracy per fold (raw vs normalised)", fold_order, "Fold")
    figure.text(0.5, 0.015,
                "Raw = official primary protocol. Norm = post-hoc per-session z-score; thresholds on inner "
                "validation only. Mean ± sample SD (n−1); norm SD is not comparable. "
                "Always-alert baseline 0.767 ± 0.065.",
                ha="center", va="bottom", fontsize=8.2, color="#444444")
    figure.tight_layout(rect=(0, 0.06, 1, 1.0))
    save(figure, "state_accuracy_per_fold_table")

    # Separate driver table.
    figure, axis = plt.subplots(figsize=(12.4, 9.0))
    make_table(axis, driver, "State accuracy per driver (raw vs normalised)",
               driver_order, "Driver")
    figure.text(0.5, 0.015,
                "Raw = official primary protocol. Norm = post-hoc per-session z-score; thresholds on inner "
                "validation only. Mean ± sample SD (n−1); norm SD is not comparable. "
                "gE_28 excluded: no state labels. Always-alert baseline 0.772 ± 0.083 (drivers).",
                ha="center", va="bottom", fontsize=8.2, color="#444444")
    figure.tight_layout(rect=(0, 0.05, 1, 1.0))
    save(figure, "state_accuracy_per_driver_table")

    # Four-panel dumbbell: rows = fold/driver, columns = raw/normalised.
    figure, axes = plt.subplots(2, 2, figsize=(15.0, 14.0),
                                gridspec_kw={"height_ratios": [1.0, 2.4]})
    driver_labels = driver_order(list(driver["labels"]))
    fold_labels = fold_order(list(fold["labels"]))
    draw_panel(axes[0, 0], fold, fold_labels, "Per-fold state accuracy — raw", "raw")
    draw_panel(axes[0, 1], fold, fold_labels, "Per-fold state accuracy — normalised", "norm")
    draw_panel(axes[1, 0], driver, driver_labels, "Per-driver state accuracy — raw", "raw")
    draw_panel(axes[1, 1], driver, driver_labels, "Per-driver state accuracy — normalised", "norm")

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE,
                   markeredgecolor=BLUE, markersize=8, label="Whole frame CNN"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=RED,
                   markeredgecolor=RED, markersize=8, label="Multi crop CNN"),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
                  fontsize=10.5, bbox_to_anchor=(0.5, 0.005))
    figure.tight_layout(rect=(0, 0.03, 1, 1.0))
    save(figure, "state_accuracy_per_fold_driver")


if __name__ == "__main__":
    main()
