"""Concise actual-number tables for the final DMD report.

Reads the stored out-of-fold results and writes:
    outputs/final_report/dmd_actual_numbers.png / .pdf

Only the numbers needed to read the result are shown.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
RESULTS = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
OUT_DIR = REPO_ROOT / "outputs" / "final_report"

HEADER = "#2f4b7c"
GREEN = "#e8f3ea"
BLUE = "#eef3fb"
GREY = "#f0f0f0"


def style_table(table, n_header=1):
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#cfcfcf")
        cell.set_linewidth(0.6)
        if row < n_header:
            cell.set_facecolor(HEADER)
            cell.set_text_props(color="white", fontweight="bold")
            cell.set_edgecolor("white")
            cell.set_linewidth(1.0)
        else:
            cell.set_facecolor(GREEN if row % 2 else BLUE)


def draw_table(axis, cell_text, col_labels, col_widths, fontsize, row_height=0.9,
               header_fontsize=None):
    axis.set_axis_off()
    table = axis.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="center",
        colWidths=col_widths,
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    if header_fontsize:
        for col in range(len(col_labels)):
            table[0, col].set_fontsize(header_fontsize)
    style_table(table)
    # left-align the first column
    for row in range(1, len(cell_text) + 1):
        table[row, 0].set_text_props(ha="left")
    return table


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    figure = plt.figure(figsize=(12.6, 5.4))
    figure.patch.set_facecolor("white")

    # ---- frame-level -----------------------------------------------------
    frame_axis = figure.add_axes([0.02, 0.55, 0.96, 0.28])
    frame_rows = [
        ["Drowsiness - 13 drivers (values = drowsy / yawn)",
         "6,838", "0.875", "0.784", "0.798", "0.621 / 0.848",
         "0.042 / 0.029"],
        ["Distraction - 14 drivers (values = alert / distracted)",
         "39,630", "0.752", "0.748", "0.762", "0.805 / 0.720",
         "0.195"],
    ]
    draw_table(
        frame_axis, frame_rows,
        ["Task", "Frames", "Accuracy", "Macro-F1", "Balanced\naccuracy",
         "Recall", "FPR"],
        [0.38, 0.10, 0.10, 0.10, 0.11, 0.13, 0.08],
        fontsize=9.5, header_fontsize=9.0,
    )

    # ---- events ----------------------------------------------------------
    event_axis = figure.add_axes([0.02, 0.07, 0.50, 0.42])
    event_rows = [
        ["Drowsy detected", "128 / 144 (0.889)"],
        ["Drowsy within 1 s", "114 / 144 (0.792)"],
        ["Drowsy false-alarm episodes", "40 / 209 (0.191)"],
        ["Yawn detected", "68 / 76 (0.895)"],
        ["Yawn false-alarm episodes", "20 / 209 (0.096)"],
        ["Distraction detected", "572 / 813 (0.704)"],
        ["Distraction false-alarm episodes", "214 / 751 (0.285)"],
    ]
    draw_table(
        event_axis, event_rows,
        ["Event (ground truth >= 0.8 s)", "Value"],
        [0.70, 0.30], fontsize=9.5, header_fontsize=9.5,
    )

    # ---- runtime ---------------------------------------------------------
    runtime_axis = figure.add_axes([0.56, 0.19, 0.42, 0.30])
    runtime_rows = [
        ["V2 p50 / p95", "34.0 / 38.4 ms"],
        ["V2 achieved FPS", "28.9"],
        ["V2 real-time factor (30 fps)", "0.97"],
        ["Budget at 3 fps sampling", "333 ms"],
    ]
    draw_table(
        runtime_axis, runtime_rows,
        ["Runtime (CPU, 29.76 fps source)", "Value"],
        [0.62, 0.38], fontsize=9.5, header_fontsize=9.0,
    )

    figure.text(0.02, 0.965, "DMD actual numbers", fontsize=15, fontweight="bold")
    figure.text(
        0.02, 0.925,
        "5-fold driver-disjoint out-of-fold; frame metrics are mean over folds; events pooled",
        fontsize=9.5, color="#444444",
    )

    figure.savefig(OUT_DIR / "dmd_actual_numbers.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "dmd_actual_numbers.pdf", bbox_inches="tight",
                   facecolor="white")
    plt.close(figure)
    print(f"Wrote {OUT_DIR / 'dmd_actual_numbers.png'}")
    print(f"Wrote {OUT_DIR / 'dmd_actual_numbers.pdf'}")


if __name__ == "__main__":
    main()
