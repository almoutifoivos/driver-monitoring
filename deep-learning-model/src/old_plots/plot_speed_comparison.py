"""Latency / throughput comparison from the measured JSON files.

Whole-frame and multi-crop values come from
`experiments/whole_frame_multilabel/results/latency.json` (stride 1, p50).
The multi-crop path uses two backbone passes (eye + mouth) and four heads,
the same implementation that is benchmarked in `wfml_latency.py`.
EAR/MAR model time comes from
`experiments/whole_frame_multilabel/results/realtime_ear_mar.json` (model-only).

Video decode is excluded from all three, so the numbers are comparable.
The older 66.4 ms multi-crop value was the four-backbone deployment with
video decode (D5); it is not plotted here to keep the comparison fair.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
LATENCY_PATH = RESULTS_DIR / "latency.json"
EAR_PATH = RESULTS_DIR / "realtime_ear_mar.json"

METHODS = ["Whole-frame CNN", "Multi-crop CNN", "EAR/MAR"]
COLORS = ["#2f6db3", "#c23b3b", "#2e8b57"]

REALTIME_MS = 1000.0 / 30.0
REALTIME_FPS = 30.0


def load_measured() -> tuple[list[float], list[float], list[float | None]]:
    latency = json.loads(LATENCY_PATH.read_text(encoding="utf-8"))
    wf = latency["wfml"]["stride1"]
    v2 = latency["v2"]["stride1"]

    ear = json.loads(EAR_PATH.read_text(encoding="utf-8"))["results"]["ear_mar"]["model"]

    ear_ms = float(ear["p50_ms"])
    latency_ms = [float(wf["total_ms_p50"]), float(v2["total_ms_p50"]), ear_ms]
    throughput = [float(wf["processed_fps"]), float(v2["processed_fps"]), 1000.0 / ear_ms]
    p95 = [float(wf["total_ms_p95"]), float(v2["total_ms_p95"]), float(ear["p95_ms"])]
    return latency_ms, throughput, p95


def style_axis(axis, values, title, ylabel, threshold, threshold_label, fmt,
               p95: list[float | None] | None = None) -> None:
    x = range(len(METHODS))
    bars = axis.bar(x, values, width=0.6, color=COLORS,
                    edgecolor="white", linewidth=0.8, zorder=2)
    top = max(max(values) * 1.22, threshold * 1.22)
    axis.set_ylim(0, top)
    for position, (bar, value) in enumerate(zip(bars, values)):
        tail = p95[position] if p95 is not None else None
        label_y = max(value, tail) if tail is not None else value
        axis.text(bar.get_x() + bar.get_width() / 2, label_y + top * 0.015,
                  fmt.format(value), ha="center", va="bottom", fontsize=10)

    if p95 is not None:
        for position, value, tail in zip(x, values, p95):
            if tail is None or tail <= value:
                continue
            axis.errorbar([position], [value], yerr=[[0.0], [tail - value]],
                          fmt="none", ecolor="#333333", elinewidth=1.1,
                          capsize=4, capthick=1.1, zorder=4)

    axis.axhline(threshold, color="#555555", linestyle="--", linewidth=1.1, zorder=1)
    axis.text(len(METHODS) - 0.45, threshold + top * 0.015, threshold_label,
              ha="right", va="bottom", fontsize=8.8, color="#555555")
    axis.set_xticks(list(x))
    axis.set_xticklabels(METHODS, fontsize=9.5)
    axis.set_title(title, fontsize=12.5, fontweight="bold")
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6, zorder=0)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)


def main() -> None:
    for name in ("speed_comparison.png", "speed_comparison.pdf"):
        source = RESULTS_DIR / name
        backup = RESULTS_DIR / "speed_comparison_prev" / name
        backup.parent.mkdir(parents=True, exist_ok=True)
        if source.is_file() and not backup.exists():
            shutil.copy2(source, backup)

    latency_ms, throughput_fps, p95 = load_measured()
    print("Measured values:")
    for method, latency, fps, tail in zip(METHODS, latency_ms, throughput_fps, p95):
        print(f"  {method:18s} p50 {latency:6.2f} ms | "
              f"{fps:5.2f} fps | p95 {tail if tail is not None else '—'}")

    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.8))

    style_axis(
        axes[0], latency_ms,
        "Latency (lower is better)", "ms per processed frame",
        REALTIME_MS, "30 FPS budget (33.3 ms)", "{:.1f}", p95=p95,
    )
    style_axis(
        axes[1], throughput_fps,
        "Throughput (higher is better)", "processed frames per second",
        REALTIME_FPS, "30 FPS budget", "{:.1f}",
    )

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="white",
                             label=method)
               for method, color in zip(METHODS, COLORS)]
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
                  fontsize=10, bbox_to_anchor=(0.5, 0.02), handlelength=1.8)
    figure.tight_layout(rect=(0, 0.06, 1, 1.0))

    png_path = RESULTS_DIR / "speed_comparison.png"
    pdf_path = RESULTS_DIR / "speed_comparison.pdf"
    figure.savefig(png_path, dpi=200, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)
    print(f"\nPNG -> {png_path}")
    print(f"PDF -> {pdf_path}")


if __name__ == "__main__":
    main()
