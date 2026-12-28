"""Render the distraction dispersion table as a PNG/PDF."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wfml_config import RESULTS_DIR

BASE = RESULTS_DIR / "normalized_eval" / "distraction_threshold"
CONDITIONS = ["raw_f1", "raw_bal", "z_f1", "z_bal"]
LABELS = {
    "raw_f1": "raw + F1 (official)",
    "raw_bal": "raw + BalAcc",
    "z_f1": "z + F1",
    "z_bal": "z + BalAcc (pre-registered fix)",
}
NAMES = {"wfml": "Whole frame CNN", "v2": "Multi crop CNN"}
HEADER_BG = "#243b55"
FIX_BG = "#dfe8f3"
ALT_BG = "#f7f9fc"
BORDER = "#c9d2dc"


def load(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    drivers = load(BASE / "per_driver.csv")
    folds = load(BASE / "per_fold.csv")

    rows = []
    for arm in ("wfml", "v2"):
        for condition in CONDITIONS:
            d = [r for r in drivers if r["arm"] == arm and r["condition"] == condition]
            f = [r for r in folds if r["arm"] == arm and r["condition"] == condition]
            f1d = np.asarray([float(r["macro_f1"]) for r in d])
            f1f = np.asarray([float(r["macro_f1"]) for r in f])
            acc = np.asarray([float(r["accuracy"]) for r in d])
            mcc = np.asarray([float(r["mcc"]) for r in d])
            rows.append({
                "model": NAMES[arm],
                "condition": LABELS[condition],
                "fixed": condition == "raw_f1",
                "values": [
                    f"{f1d.mean():.3f} ± {f1d.std(ddof=1):.3f}",
                    f"{f1f.mean():.3f} ± {f1f.std(ddof=1):.3f}",
                    f"{acc.mean():.3f} ± {acc.std(ddof=1):.3f}",
                    f"{mcc.mean():.3f} ± {mcc.std(ddof=1):.3f}",
                ],
            })

    columns = ["Model", "Condition", "macro-F1\n(drivers)", "macro-F1\n(folds)",
               "Accuracy\n(drivers)", "MCC\n(drivers)"]
    body = [[r["model"], r["condition"], *r["values"]] for r in rows]

    figure, axis = plt.subplots(figsize=(14.0, 6.2))
    table = axis.table(cellText=body, colLabels=columns, cellLoc="center", colLoc="center",
                       loc="center", colWidths=[0.18, 0.22, 0.15, 0.15, 0.15, 0.15],
                       bbox=[0.0, 0.10, 1.0, 0.80])
    table.auto_set_font_size(False)
    table.set_fontsize(10.0)

    row_height = 0.80 / (len(body) + 1)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor(BORDER)
        cell.set_linewidth(0.7)
        cell.set_height(row_height)
        if row == 0:
            cell.set_facecolor(HEADER_BG)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("white" if row % 2 else ALT_BG)
            cell.get_text().set_fontweight("bold")

    axis.set_title("Distraction: mean ± sample SD (n−1) across drivers and folds", fontsize=14,
                   fontweight="bold", pad=16)
    axis.axis("off")
    figure.text(0.5, 0.02,
                "Raw + F1 is the official primary protocol. z + BalAcc was pre-registered as the "
                "proposed fix and also changes the threshold objective to balanced accuracy, so its "
                "gain is not attributable to normalization alone. All conditions are shown.",
                ha="center", va="bottom", fontsize=8.6, color="#444444")
    figure.tight_layout(rect=(0, 0.07, 1, 1.0))

    for suffix in ("png", "pdf"):
        figure.savefig(BASE / f"dispersion_table.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(figure)
    print(BASE / "dispersion_table.png")


if __name__ == "__main__":
    main()
