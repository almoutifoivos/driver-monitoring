"""Focused figure for the auxiliary-head single-crop check."""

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


ARMS = ["face", "face_aux", "driver", "whole_aux", "v2"]
NAMES = {
    "face": "face-crop 224\n3-sigmoid",
    "face_aux": "face-crop 224\n+ aux heads",
    "driver": "driver-square 448\n3-sigmoid",
    "whole_aux": "whole-frame 448\n+ aux heads",
    "v2": "V2\neye + mouth",
}
COLORS = {
    "face": "#2a9d63",
    "face_aux": "#17a2b8",
    "driver": "#e08a1e",
    "whole_aux": "#8e44ad",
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
    width = 0.82 / len(ARMS)
    for position, arm in enumerate(ARMS):
        values = [value(metrics, arm, *keys) for _, keys in groups]
        offsets = x + (position - (len(ARMS) - 1) / 2) * width
        bars = axis.bar(offsets, values, width=width,
                        label=NAMES[arm].replace("\n", " "),
                        color=COLORS[arm], edgecolor="white", linewidth=0.6)
        for bar, number in zip(bars, values):
            if not np.isnan(number):
                axis.text(bar.get_x() + bar.get_width() / 2,
                          min(number + 0.02, ylim[1] - 0.02),
                          f"{number:.{digits}f}", ha="center", va="bottom",
                          fontsize=7.5, rotation=90)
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
    if "wfml" not in metrics or "v2" not in metrics:
        raise SystemExit("Run src/wfml_evaluate.py first")

    figure, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    figure.suptitle(
        "Auxiliary-head single-crop check: does the head architecture explain the gap?",
        fontsize=15.5, fontweight="bold", y=0.98,
    )

    grouped_bars(
        axes[0, 0], metrics,
        [
            ("State\nmacro-F1", ("state_strict", "pooled", "macro_f1")),
            ("Drowsy\nAP", ("label_drowsy", "average_precision")),
            ("Yawn\nAP", ("label_yawning", "average_precision")),
            ("Distraction\nmacro-F1", ("distraction", "pooled", "macro_f1")),
        ],
        "A. Frame-level results",
    )

    grouped_bars(
        axes[0, 1], metrics,
        [
            ("Distraction\nmacro-F1", ("distraction", "pooled", "macro_f1")),
            ("Distraction\nMCC", ("distraction", "pooled", "mcc")),
            ("Distraction\nFPR (lower better)", ("distraction", "pooled", "false_positive_rate")),
        ],
        "B. Distraction branch",
    )

    x = np.arange(2)
    width = 0.82 / len(ARMS)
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
    axes[1, 0].set_xticklabels(["Drowsy events", "Yawn events"], fontsize=9)
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].set_ylabel("detected rate")
    axes[1, 0].set_title("C. Event-level detection", fontsize=11, fontweight="bold")
    axes[1, 0].grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6)
    axes[1, 0].set_axisbelow(True)
    for spine in ("top", "right"):
        axes[1, 0].spines[spine].set_visible(False)

    v2_state = value(metrics, "v2", "state_strict", "pooled", "macro_f1")
    v2_dist = value(metrics, "v2", "distraction", "pooled", "macro_f1")
    x = np.arange(2)
    for position, arm in enumerate(ARMS):
        if arm == "v2":
            continue
        values = [
            value(metrics, arm, "state_strict", "pooled", "macro_f1") - v2_state,
            value(metrics, arm, "distraction", "pooled", "macro_f1") - v2_dist,
        ]
        offsets = x + (position - (len(ARMS) - 1) / 2) * width
        bars = axes[1, 1].bar(offsets, values, width=width,
                              label=NAMES[arm].replace("\n", " "),
                              color=COLORS[arm], edgecolor="white", linewidth=0.6)
        for bar, number in zip(bars, values):
            if not np.isnan(number):
                axes[1, 1].text(bar.get_x() + bar.get_width() / 2,
                                number + (0.02 if number >= 0 else -0.02),
                                f"{number:+.3f}", ha="center",
                                va="bottom" if number >= 0 else "top",
                                fontsize=7.5, rotation=90)
    axes[1, 1].axhline(0, color="#333333", linewidth=1)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(["State macro-F1\nΔ vs V2", "Distraction macro-F1\nΔ vs V2"],
                               fontsize=9)
    axes[1, 1].set_ylabel("delta")
    axes[1, 1].set_title("D. Gap to V2", fontsize=11, fontweight="bold")
    axes[1, 1].grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6)
    axes[1, 1].set_axisbelow(True)
    for spine in ("top", "right"):
        axes[1, 1].spines[spine].set_visible(False)

    handles = [
        Patch(facecolor=COLORS[arm], edgecolor="white", label=NAMES[arm].replace("\n", " "))
        for arm in ARMS
    ]
    figure.legend(handles=handles, loc="lower center", ncol=len(ARMS),
                  frameon=False, fontsize=10.5,
                  bbox_to_anchor=(0.5, 0.052), handlelength=1.6, columnspacing=1.8)
    figure.text(
        0.5, 0.012,
        "Aux heads: separate eye-state, mouth-yawn and distraction binary heads on the "
        "same frozen features. Thresholds tuned on inner-validation drivers. "
        "FPR: lower is better.",
        ha="center", fontsize=8.5, color="#444444",
    )
    figure.tight_layout(rect=(0, 0.10, 1, 0.955))
    output = RESULTS_DIR / "results_aux_summary.png"
    figure.savefig(output, dpi=200, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"Figure -> {output}")
    print(f"PDF    -> {output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
