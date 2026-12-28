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
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"

BLUE = "#2f6db3"
RED = "#c23b3b"
GREY = "#777777"


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fmt_direction(delta: float) -> tuple[str, str]:
    if delta >= 0:
        return f"Whole frame +{delta:.2f} ↑", BLUE
    return f"Multi crop +{abs(delta):.2f} ↓", RED


def draw_panel(axis, rows: list[dict], label_key: str, title: str,
               sort_key=None, label_header: str = "") -> None:
    """Dumbbell plot with a mean±SD summary row and a direction column."""
    wfml = {row[label_key]: float(row["State accuracy"]) for row in rows
            if row["arm"] == "Whole frame CNN" and row["State accuracy"]}
    v2 = {row[label_key]: float(row["State accuracy"]) for row in rows
          if row["arm"] == "Multi crop CNN" and row["State accuracy"]}

    labels = [key for key in wfml if key in v2]
    if sort_key is not None:
        labels = sorted(labels, key=sort_key)
    else:
        labels = sorted(labels, key=lambda value: int(value))

    wfml_values = [wfml[key] for key in labels]
    v2_values = [v2[key] for key in labels]
    wfml_mean = mean(wfml_values)
    wfml_std = stdev(wfml_values) if len(wfml_values) > 1 else 0.0
    v2_mean = mean(v2_values)
    v2_std = stdev(v2_values) if len(v2_values) > 1 else 0.0

    y = np.arange(1, len(labels) + 1)
    for position, key in zip(y, labels):
        axis.plot([v2[key], wfml[key]], [position, position],
                  color="#cccccc", linewidth=1.2, zorder=1)
        axis.scatter([v2[key]], [position], color=RED, s=42, zorder=3)
        axis.scatter([wfml[key]], [position], color=BLUE, s=42, zorder=3)
        text, colour = fmt_direction(wfml[key] - v2[key])
        axis.text(1.015, position, text, transform=axis.get_yaxis_transform(),
                  ha="left", va="center", fontsize=7.6, color=colour)

    # Mean ± SD summary row at the top.
    axis.errorbar([v2_mean], [0], xerr=[v2_std], fmt="o", color=RED,
                  ecolor=RED, elinewidth=1.8, capsize=5, markersize=6, zorder=4)
    axis.errorbar([wfml_mean], [0], xerr=[wfml_std], fmt="o", color=BLUE,
                  ecolor=BLUE, elinewidth=1.8, capsize=5, markersize=6, zorder=4)
    text, colour = fmt_direction(wfml_mean - v2_mean)
    axis.text(1.015, 0, text, transform=axis.get_yaxis_transform(),
              ha="left", va="center", fontsize=7.8, color=colour, fontweight="bold")

    axis.set_yticks([0] + list(y))
    axis.set_yticklabels(["mean ± sample SD"] + labels, fontsize=8.4)
    axis.set_ylim(len(labels) + 0.5, -0.8)
    axis.set_xlim(0.25, 1.01)
    axis.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axis.set_xlabel("State accuracy", fontsize=9.5)
    axis.set_title(title, fontsize=11.5, fontweight="bold", pad=24)
    axis.grid(axis="x", alpha=0.25, linestyle="--", linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        axis.spines[spine].set_visible(False)
    axis.axvline(1.005, color="#bbbbbb", linewidth=0.8, clip_on=False)

    axis.text(
        0.02, 1.015,
        f"Whole frame {wfml_mean:.3f} ± {wfml_std:.3f}   |   "
        f"Multi crop {v2_mean:.3f} ± {v2_std:.3f}",
        transform=axis.transAxes, ha="left", va="bottom",
        fontsize=8.0, color="#444444",
    )


def main() -> None:
    fold_rows = load_rows(RESULTS_DIR / "requested_per_fold.csv")
    driver_rows = load_rows(RESULTS_DIR / "requested_per_driver.csv")

    figure, axes = plt.subplots(2, 1, figsize=(13.0, 14.0),
                                gridspec_kw={"height_ratios": [1.0, 2.4]})
    draw_panel(
        axes[0], fold_rows, "fold",
        "Per-fold state accuracy",
        sort_key=lambda value: int(value),
    )
    draw_panel(
        axes[1], driver_rows, "driver",
        "Per-driver state accuracy",
        sort_key=lambda value: -(
            float(next(row["State accuracy"] for row in driver_rows
                       if row["arm"] == "Multi crop CNN" and row["driver"] == value))
        ),
    )

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE,
                   markeredgecolor=BLUE, markersize=8, label="Whole frame CNN"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=RED,
                   markeredgecolor=RED, markersize=8, label="Multi crop CNN"),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
                  fontsize=10.5, bbox_to_anchor=(0.5, 0.01))
    figure.tight_layout(rect=(0, 0.04, 1, 1.0))

    png = RESULTS_DIR / "state_accuracy_per_fold_driver.png"
    pdf = RESULTS_DIR / "state_accuracy_per_fold_driver.pdf"
    figure.savefig(png, dpi=200, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    print(f"PNG -> {png}")
    print(f"PDF -> {pdf}")


if __name__ == "__main__":
    main()
