"""Render the two primary CV tables (per fold, per driver) as PNGs.

Values come from metrics.json, so the two figures stay in sync with
requested_stats.md (state: 13 drivers; distraction: 14 drivers).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"

MODELS = ("wfml", "v2")
MODEL_LABELS = {"wfml": "Whole frame CNN", "v2": "Multi crop CNN"}
METRICS = ("State accuracy", "State macro-F1", "Distraction macro-F1")
COLUMNS = ("Model", "State accuracy", "State macro-F1", "Distraction macro-F1")

HEADER_BG = "#243b55"
BASE_BG = "#dfe8f3"
ALT_BG = "#f7f9fc"
BORDER = "#c9d2dc"


def fmt(values: list[float]) -> str:
    if not values:
        return "—"
    spread = stdev(values) if len(values) > 1 else 0.0
    return f"{mean(values):.3f} ± {spread:.3f}"


def metric_values(metrics: dict, arm: str, scope: str, metric: str) -> list[float]:
    if metric == "State accuracy":
        block, leaf = metrics[arm]["state_strict"][scope], "accuracy"
    elif metric == "State macro-F1":
        block, leaf = metrics[arm]["state_strict"][scope], "macro_f1"
    else:
        block, leaf = metrics[arm]["distraction"][scope], "macro_f1"
    return [
        float(entry[leaf])
        for entry in block.values()
        if entry.get("support", 0) > 0
    ]


def majority_accuracy(entry: dict) -> float:
    matrix = np.asarray(entry["confusion_matrix"], dtype=float)
    total = float(matrix.sum())
    return float(matrix.sum(axis=1).max() / total) if total else float("nan")


def majority_macro_f1(entry: dict) -> float:
    """Macro-F1 of always predicting the most frequent true class."""
    matrix = np.asarray(entry["confusion_matrix"], dtype=float)
    counts = matrix.sum(axis=1)
    total = float(counts.sum())
    if not total:
        return float("nan")
    majority = int(np.argmax(counts))
    true_positive = float(counts[majority])
    f1 = 2.0 * true_positive / (2.0 * true_positive + (total - true_positive))
    present = int((counts > 0).sum())
    return f1 / present if present else 0.0


def baseline_values(metrics: dict, scope: str) -> tuple[list[float], list[float], list[float]]:
    state = [
        entry for entry in metrics["wfml"]["state_strict"][scope].values()
        if entry.get("support", 0) > 0
    ]
    distraction = [
        entry for entry in metrics["wfml"]["distraction"][scope].values()
        if entry.get("support", 0) > 0
    ]
    return (
        [majority_accuracy(entry) for entry in state],
        [majority_macro_f1(entry) for entry in state],
        [majority_macro_f1(entry) for entry in distraction],
    )


def build_body(metrics: dict, scope: str) -> list[list[str]]:
    body = []
    for arm in MODELS:
        body.append([
            MODEL_LABELS[arm],
            *[fmt(metric_values(metrics, arm, scope, metric)) for metric in METRICS],
        ])
    accuracy, state_f1, distraction_f1 = baseline_values(metrics, scope)
    body.append(["Majority baseline",
                 fmt(accuracy), fmt(state_f1), fmt(distraction_f1)])
    return body


def render(body: list[list[str]], title: str) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(10.8, 3.3))
    table = axis.table(
        cellText=body,
        colLabels=COLUMNS,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.30, 0.235, 0.235, 0.235],
        bbox=[0.0, 0.05, 1.0, 0.80],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11.0)

    row_height = 0.80 / (len(body) + 1)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor(BORDER)
        cell.set_linewidth(0.7)
        cell.set_height(row_height)
        if row == 0:
            cell.set_facecolor(HEADER_BG)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        elif row == len(body):
            cell.set_facecolor(BASE_BG)
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("white" if row % 2 else ALT_BG)
            cell.get_text().set_fontweight("bold" if column == 0 else "normal")

    axis.set_title(title, fontsize=13.5, fontweight="bold", pad=14)
    axis.axis("off")
    figure.tight_layout()
    return figure


def main() -> None:
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))

    fold_figure = render(
        build_body(metrics, "per_fold"),
        "Subject-independent 5-fold CV — per fold (n = 5)",
    )
    fold_path = RESULTS_DIR / "cv_table_per_fold.png"
    fold_figure.savefig(fold_path, dpi=220, bbox_inches="tight")
    plt.close(fold_figure)
    print(f"PNG -> {fold_path}")

    driver_figure = render(
        build_body(metrics, "per_driver"),
        "Subject-independent 5-fold CV — per driver (out-of-fold predictions)",
    )
    driver_path = RESULTS_DIR / "cv_table_per_driver.png"
    driver_figure.savefig(driver_path, dpi=220, bbox_inches="tight")
    plt.close(driver_figure)
    print(f"PNG -> {driver_path}")


if __name__ == "__main__":
    main()
