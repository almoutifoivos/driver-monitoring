"""End-to-end real-time chart from realtime.json.

Bars are the mean per-frame latency (decode + preprocessing + model); whiskers
are p95. Throughput is the achieved fps over the same 600-frame segment.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
REALTIME_PATH = RESULTS_DIR / "realtime.json"
EAR_MAR_PATH = RESULTS_DIR / "realtime_ear_mar.json"

KEYS = ["whole_frame", "multi_crop", "ear_mar"]
METHODS = ["Whole-frame CNN", "Multi-crop CNN", "EAR/MAR"]
COLORS = ["#2f6db3", "#c23b3b", "#2e8b57"]


def main() -> None:
    results = {}
    for path in (REALTIME_PATH, EAR_MAR_PATH):
        if path.is_file():
            results.update(json.loads(path.read_text(encoding="utf-8"))["results"])
    missing = [key for key in KEYS if key not in results]
    if missing:
        raise SystemExit(f"Missing realtime results: {missing}")
    source_fps = float(results[KEYS[0]]["source_fps"])
    budget_ms = 1000.0 / source_fps

    means = [float(results[key]["total"]["mean_ms"]) for key in KEYS]
    p95 = [float(results[key]["total"]["p95_ms"]) for key in KEYS]
    fps = [float(results[key]["achieved_fps"]) for key in KEYS]
    rtf = [value / source_fps for value in fps]

    figure, axes = plt.subplots(1, 2, figsize=(11.6, 5.8))
    x = range(len(METHODS))

    latency_axis = axes[0]
    bars = latency_axis.bar(x, means, width=0.58, color=COLORS,
                            edgecolor="white", linewidth=0.9, zorder=2)
    latency_axis.set_ylim(0, max(max(p95), budget_ms) * 1.22)
    top = latency_axis.get_ylim()[1]
    for position, bar, mean, tail in zip(x, bars, means, p95):
        latency_axis.text(bar.get_x() + bar.get_width() / 2, tail + top * 0.018,
                          f"{mean:.1f}", ha="center", va="bottom", fontsize=11)
        latency_axis.errorbar([position], [mean], yerr=[[0.0], [tail - mean]],
                              fmt="none", ecolor="#333333", elinewidth=1.1,
                              capsize=4, capthick=1.1, zorder=4)
    latency_axis.axhline(budget_ms, color="#555555", linestyle="--", linewidth=1.1, zorder=1)
    latency_axis.text(-0.35, budget_ms + top * 0.03,
                      f"29.76 FPS budget ({budget_ms:.1f} ms)", ha="left", va="bottom",
                      fontsize=9, color="#555555")
    latency_axis.set_xticks(list(x))
    latency_axis.set_xticklabels(METHODS, fontsize=10)
    latency_axis.set_title("End-to-end latency (lower is better)", fontsize=12.5,
                           fontweight="bold")
    latency_axis.set_ylabel("ms per frame (decode + model)")

    throughput_axis = axes[1]
    throughput_axis.bar(x, fps, width=0.58, color=COLORS,
                        edgecolor="white", linewidth=0.9, zorder=2)
    throughput_axis.set_ylim(0, max(max(fps), source_fps) * 1.35)
    top = throughput_axis.get_ylim()[1]
    for position, value, factor in zip(x, fps, rtf):
        throughput_axis.text(position, value + top * 0.03,
                             f"{value:.1f}\n({factor:.2f}× source)", ha="center",
                             va="bottom", fontsize=10)
    throughput_axis.axhline(source_fps, color="#555555", linestyle="--", linewidth=1.1, zorder=1)
    throughput_axis.set_xticks(list(x))
    throughput_axis.set_xticklabels(METHODS, fontsize=10)
    throughput_axis.set_title("Achieved throughput (higher is better)", fontsize=12.5,
                              fontweight="bold")
    throughput_axis.set_ylabel("processed frames per second")

    for axis in axes:
        axis.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6, zorder=0)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)

    figure.suptitle("End-to-end real-time benchmark (video decode included)",
                    fontsize=13.5, fontweight="bold")
    figure.tight_layout(rect=(0, 0.0, 1, 0.94))

    png_path = RESULTS_DIR / "realtime_comparison.png"
    pdf_path = RESULTS_DIR / "realtime_comparison.pdf"
    figure.savefig(png_path, dpi=200, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)
    print(f"PNG -> {png_path}")
    print(f"PDF -> {pdf_path}")


if __name__ == "__main__":
    main()
