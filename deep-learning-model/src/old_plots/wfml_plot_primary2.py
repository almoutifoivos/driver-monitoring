"""Simple two-arm primary comparison: whole-frame WF-ML vs V2 eye/mouth."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from wfml_config import RESULTS_DIR


ARMS = ["wfml", "v2"]
NAMES = {"wfml": "Whole frame CNN", "v2": "Multi crop CNN"}
COLORS = {
    "wfml": "#2f6db3",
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


def grouped_bars(axis, metrics, groups, title, ylim=(0, 1.0)):
    x = np.arange(len(groups))
    width = 0.34
    for position, arm in enumerate(ARMS):
        values = [value(metrics, arm, *keys) for _, keys in groups]
        offsets = x + (position - 0.5) * width
        bars = axis.bar(offsets, values, width=width,
                        label=NAMES[arm].replace("\n", " "),
                        color=COLORS[arm], edgecolor="white", linewidth=0.8)
        for bar, number in zip(bars, values):
            if not np.isnan(number):
                axis.text(bar.get_x() + bar.get_width() / 2,
                          min(number + 0.02, ylim[1] - 0.02),
                          f"{number:.3f}", ha="center", va="bottom", fontsize=9)
    axis.set_xticks(x)
    axis.set_xticklabels([group[0] for group in groups], fontsize=10)
    axis.set_ylim(*ylim)
    axis.set_ylabel("score")
    axis.set_title(title, fontsize=12, fontweight="bold")
    axis.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)


def main() -> None:
    metrics = load_json("metrics.json")
    events = load_json("event_metrics.json")
    if "wfml" not in metrics or "v2" not in metrics:
        raise SystemExit("Run src/wfml_evaluate.py first")

    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))

    grouped_bars(
        axes[0], metrics,
        [
            ("State\nmacro-F1", ("state_strict", "pooled", "macro_f1")),
            ("Drowsy\nAverage Precision", ("label_drowsy", "average_precision")),
            ("Yawn\nAverage Precision", ("label_yawning", "average_precision")),
            ("Distraction\nmacro-F1", ("distraction", "pooled", "macro_f1")),
        ],
        "A. Frame-level results",
    )

    x = np.arange(2)
    width = 0.34
    for position, arm in enumerate(ARMS):
        payload = events.get(arm, {})
        values = [
            float(payload.get("drowsy", {}).get("detected_rate", np.nan)),
            float(payload.get("yawning", {}).get("detected_rate", np.nan)),
        ]
        offsets = x + (position - 0.5) * width
        bars = axes[1].bar(offsets, values, width=width,
                           label=NAMES[arm].replace("\n", " "),
                           color=COLORS[arm], edgecolor="white", linewidth=0.8)
        for bar, number in zip(bars, values):
            if not np.isnan(number):
                axes[1].text(bar.get_x() + bar.get_width() / 2, number + 0.02,
                             f"{number:.2f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Drowsy events\ndetected", "Yawn events\ndetected"], fontsize=10)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("detected rate")
    axes[1].set_title("B. Event-level detection", fontsize=12, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6)
    axes[1].set_axisbelow(True)
    for spine in ("top", "right"):
        axes[1].spines[spine].set_visible(False)

    handles = [Patch(facecolor=COLORS[arm], edgecolor="white",
                     label=NAMES[arm]) for arm in ARMS]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
                  fontsize=11, bbox_to_anchor=(0.5, 0.03),
                  handlelength=1.6, columnspacing=3.0)
    figure.tight_layout(rect=(0, 0.09, 1, 1.0))
    output = RESULTS_DIR / "results_primary_2arm_raw.png"
    figure.savefig(output, dpi=200, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"Figure -> {output}")
    print(f"PDF    -> {output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
