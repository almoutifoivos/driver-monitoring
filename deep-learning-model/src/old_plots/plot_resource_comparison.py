from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"

METHODS = ["Whole-frame 448×448 CNN", "CNN multi-crop", "EAR/MAR"]
COLORS = ["#2f6db3", "#c23b3b", "#2e8b57"]

# Latency/throughput: full four-head deployment for V2; WF-ML from the same
# 60-frame CPU inference loop used for its peak-RSS measurement.
# Peak memory/model size: D5 full four-head deployment for V2 and EAR/MAR;
# WF-ML peak RSS measured with the same 60-frame CPU inference loop.
PANELS = [
    ("Latency (ms/frame)", [22.4, 66.4, 12.3], "lower is better", "{:.1f}"),
    ("Throughput (processed FPS)", [43.2, 15.1, 81.5], "higher is better", "{:.1f}"),
    ("Peak memory (MB)", [490, 648, 224], "lower is better", "{:.0f}"),
    ("Model artifact (MB)", [10.2, 44.7, 3.6], "lower is better", "{:.1f}"),
]


def main() -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12.0, 7.6))
    x = np.arange(len(METHODS))
    width = 0.62

    for axis, (title, values, subtitle, fmt) in zip(axes.flat, PANELS):
        bars = axis.bar(x, values, width=width, color=COLORS,
                        edgecolor="white", linewidth=0.8)
        top = max(values) * 1.18 if max(values) > 0 else 1.0
        axis.set_ylim(0, top)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value + top * 0.015,
                      fmt.format(value), ha="center", va="bottom", fontsize=9.5)
        axis.set_xticks(x)
        axis.set_xticklabels(["Whole-frame\n448×448", "Multi-crop\n224×224", "EAR/MAR"],
                             fontsize=9.5)
        axis.set_title(f"{title}\n{subtitle}", fontsize=11.5, fontweight="bold")
        axis.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="white",
                             label=method)
               for method, color in zip(METHODS, COLORS)]
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
                  fontsize=10.5, bbox_to_anchor=(0.5, 0.01), handlelength=1.8)
    figure.tight_layout(rect=(0, 0.06, 1, 1.0))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / "resources_comparison.png"
    pdf_path = OUTPUT_DIR / "resources_comparison.pdf"
    figure.savefig(png_path, dpi=200, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)
    print(f"PNG -> {png_path}")
    print(f"PDF -> {pdf_path}")


if __name__ == "__main__":
    main()
