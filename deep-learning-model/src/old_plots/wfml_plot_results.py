"""Create a single summary figure for the WF-ML vs V2 comparison."""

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
import numpy as np
from matplotlib.patches import Patch

from wfml_config import RESULTS_DIR


ARMS = ["wfml", "face", "driver", "v2"]
NAMES = {
    "wfml": "WF-ML\nwhole 448",
    "face": "Face-crop\n224 shared",
    "driver": "Driver-square\n448",
    "v2": "V2\neye + mouth",
}
COLORS = {
    "wfml": "#2f6db3",
    "face": "#2a9d63",
    "driver": "#e08a1e",
    "v2": "#c23b3b",
}


def load_json(name: str) -> dict:
    path = RESULTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def value(metrics: dict, arm: str, *keys, default=np.nan):
    current = metrics.get(arm, {})
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
        if current is None:
            return default
    try:
        return float(current)
    except (TypeError, ValueError):
        return default


def grouped_bars(axis, metrics, groups, title, ylim=(0, 1.0), digits=3):
    x = np.arange(len(groups))
    width = 0.8 / len(ARMS)
    for position, arm in enumerate(ARMS):
        values = []
        for _, keys in groups:
            values.append(value(metrics, arm, *keys))
        offsets = x + (position - (len(ARMS) - 1) / 2) * width
        bars = axis.bar(offsets, values, width=width, label=NAMES[arm].replace("\n", " "),
                        color=COLORS[arm], edgecolor="white", linewidth=0.6)
        for bar, number in zip(bars, values):
            if not np.isnan(number):
                axis.text(bar.get_x() + bar.get_width() / 2, min(number + 0.02, ylim[1] - 0.02),
                          f"{number:.{digits}f}", ha="center", va="bottom",
                          fontsize=7.5, rotation=90, color="#222222")
    axis.set_xticks(x)
    axis.set_xticklabels([group[0] for group in groups], fontsize=9)
    axis.set_ylim(*ylim)
    axis.set_ylabel("score")
    axis.set_title(title, fontsize=11, fontweight="bold")
    axis.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)


def main() -> None:
    metrics = load_json("metrics.json")
    events = load_json("event_metrics.json")
    latency = load_json("latency.json")

    figure, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    figure.suptitle(
        "WF-ML vs current V2 under driver-level 5-fold cross-validation",
        fontsize=16, fontweight="bold", y=0.98,
    )

    grouped_bars(
        axes[0, 0], metrics,
        [
            ("State\nmacro-F1", ("state_strict", "pooled", "macro_f1")),
            ("Drowsy\nAP", ("label_drowsy", "average_precision")),
            ("Yawn\nAP", ("label_yawning", "average_precision")),
            ("Distraction\nmacro-F1", ("distraction", "pooled", "macro_f1")),
        ],
        "A. Main comparison",
    )

    grouped_bars(
        axes[0, 1], metrics,
        [
            ("Distraction\nmacro-F1", ("distraction", "pooled", "macro_f1")),
            ("Distraction\nMCC", ("distraction", "pooled", "mcc")),
            ("Distraction\nFPR (lower better)", ("distraction", "pooled", "false_positive_rate")),
        ],
        "B. Distraction branch detail",
    )

    # Event-level detection rates.
    x = np.arange(2)
    width = 0.8 / len(ARMS)
    for position, arm in enumerate(ARMS):
        payload = events.get(arm, {})
        values = [
            float(payload.get("drowsy", {}).get("detected_rate", np.nan)),
            float(payload.get("yawning", {}).get("detected_rate", np.nan)),
        ]
        offsets = x + (position - (len(ARMS) - 1) / 2) * width
        bars = axes[1, 0].bar(offsets, values, width=width,
                              label=NAMES[arm].replace("\n", " "),
                              color=COLORS[arm], edgecolor="white", linewidth=0.6)
        for bar, number in zip(bars, values):
            if not np.isnan(number):
                axes[1, 0].text(bar.get_x() + bar.get_width() / 2, number + 0.02,
                                f"{number:.2f}", ha="center", va="bottom",
                                fontsize=8, rotation=90)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(["Drowsy events\ndetected", "Yawn events\ndetected"], fontsize=9)
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].set_ylabel("detected rate")
    axes[1, 0].set_title("C. Event-level detection", fontsize=11, fontweight="bold")
    axes[1, 0].grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6)
    axes[1, 0].set_axisbelow(True)
    for spine in ("top", "right"):
        axes[1, 0].spines[spine].set_visible(False)

    # Latency (only the two deployed-style pipelines are directly comparable).
    latency_arms = ["wfml", "v2"]
    names = ["WF-ML\nwhole 448", "V2\neye + mouth"]
    colors = [COLORS["wfml"], COLORS["v2"]]
    fps = [
        float(latency.get("wfml", {}).get("stride1", {}).get("processed_fps", np.nan)),
        float(latency.get("v2", {}).get("stride1", {}).get("processed_fps", np.nan)),
    ]
    p50 = [
        float(latency.get("wfml", {}).get("stride1", {}).get("total_ms_p50", np.nan)),
        float(latency.get("v2", {}).get("stride1", {}).get("total_ms_p50", np.nan)),
    ]
    bars = axes[1, 1].bar(names, fps, color=colors, edgecolor="white", linewidth=0.6)
    for bar, fps_value, ms_value in zip(bars, fps, p50):
        if not np.isnan(fps_value):
            axes[1, 1].text(bar.get_x() + bar.get_width() / 2, fps_value + 0.8,
                            f"{fps_value:.1f} FPS\n{ms_value:.1f} ms p50",
                            ha="center", va="bottom", fontsize=9)
    axes[1, 1].set_ylim(0, max(fps) * 1.25 if fps else 50)
    axes[1, 1].set_ylabel("processed frames per second")
    axes[1, 1].set_title("D. CPU latency (stride 1)", fontsize=11, fontweight="bold")
    axes[1, 1].grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6)
    axes[1, 1].set_axisbelow(True)
    for spine in ("top", "right"):
        axes[1, 1].spines[spine].set_visible(False)

    handles = [
        Patch(facecolor=COLORS[arm], edgecolor="white", label=NAMES[arm].replace("\n", " "))
        for arm in ARMS
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=len(ARMS),
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 0.052),
        handlelength=1.6,
        columnspacing=2.2,
    )

    figure.text(
        0.5, 0.012,
        "State metrics: drowsiness test frames. Distraction metrics: gaze/distraction test frames. "
        "Thresholds tuned on inner-validation drivers. "
        "FPR: lower is better. "
        "V2 latency includes face detection and eye/mouth cropping; WF-ML has no face detector.",
        ha="center", fontsize=8.5, color="#444444",
    )
    figure.tight_layout(rect=(0, 0.10, 1, 0.955))
    output = RESULTS_DIR / "results_summary.png"
    figure.savefig(output, dpi=200, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"Figure -> {output}")
    print(f"PDF    -> {output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
