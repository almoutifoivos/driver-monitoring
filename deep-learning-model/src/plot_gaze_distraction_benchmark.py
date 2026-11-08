"""Per-video accuracy figure for the gaze/distraction late-fusion test.

Mirrors the style of ``benchmark_per_video_dual_full_accuracy.png``:
accuracy bars, macro-F1 diamonds, annotated values, mean lines, split header
and the same typography.  Reads the JSON written by
``benchmark_gaze_distraction.py``.

Example::

    python src/plot_gaze_distraction_benchmark.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from config import OUTPUT_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the 3-video gaze/distraction benchmark.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--results", type=Path,
                        default=OUTPUT_DIR / "gaze_distraction" / "test_per_video.json")
    parser.add_argument("--output", type=Path,
                        default=OUTPUT_DIR / "gaze_distraction" / "test_per_video_accuracy.png")
    return parser.parse_args()


def session_label(row: dict) -> str:
    parts = str(row["key"]).split("/")
    session = parts[3] if len(parts) > 3 else str(row["key"])
    label = f"{row['participant']}_{session}"
    if str(row.get("glasses", "")).lower() == "true":
        label += "\n(unseen glasses)"
    return label


def main() -> None:
    args = parse_args()
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    rows = payload["per_video"]
    rows = sorted(rows, key=lambda row: (str(row["participant"]), str(row["key"])))
    fusion = payload.get("fusion", {})
    weight_eye = float(fusion.get("weight_eye", 0.5))
    threshold = float(fusion.get("threshold", 0.5))
    video_count = len(rows)

    x = np.arange(len(rows))
    accuracy_fraction = np.array([row["accuracy"] for row in rows], dtype=float)
    macro_f1_fraction = np.array([row["macro_f1"] for row in rows], dtype=float)
    frames = np.array([int(row["frames_scored"]) for row in rows], dtype=float)
    correct = np.array(
        [round(row["accuracy"] * row["frames_scored"]) for row in rows], dtype=float
    )
    # Display percentages, while the JSON keeps the 0-1 scores and counts.
    accuracy = accuracy_fraction * 100.0
    macro_f1 = macro_f1_fraction * 100.0
    held_acc = float(np.mean(accuracy))
    held_f1 = float(np.mean(macro_f1))
    weighted_acc = float(correct.sum() / max(frames.sum(), 1) * 100.0)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    test_color = "#d1495b"
    test_dark = "#7a1020"

    fig = plt.figure(figsize=(9.4, 7.0))
    ax = fig.add_axes([0.10, 0.285, 0.86, 0.485])

    bars = ax.bar(x, accuracy, width=0.60, color=test_color, edgecolor="white",
                  linewidth=0.8, zorder=2)
    ax.scatter(x, macro_f1, marker="D", s=58, color="#1b1b1b", edgecolor="white",
               linewidth=1.0, zorder=4, label="macro-F1")

    for bar, acc in zip(bars, accuracy):
        ax.text(bar.get_x() + bar.get_width() / 2.0, acc + 1.2,
                f"{acc:.1f}%", ha="center", va="bottom", fontsize=9.4, zorder=5)

    ax.axhline(held_acc, color=test_dark, linestyle="--", linewidth=1.3, zorder=3)
    ax.axhline(weighted_acc, color="#2f5f86", linestyle=":", linewidth=1.3, zorder=3)

    ax.text(len(rows) / 2.0 - 0.5, 1.01,
            f"TEST - HELD-OUT  ({video_count} VIDEOS)",
            transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=9.2, fontweight="bold", color=test_dark, clip_on=False)

    ax.set_xticks(x)
    ax.set_xticklabels([session_label(row) for row in rows], rotation=12, ha="center",
                       fontsize=9.3)
    ax.set_ylabel("Score vs DMD frame-level ground truth (%)", fontsize=10.5)
    ax.set_ylim(0.0, 104.5)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_yticks(np.arange(0.0, 101.0, 20.0))
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    handles = [
        Patch(facecolor=test_color, edgecolor="white", label=f"test - held-out ({video_count})"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#1b1b1b",
               markeredgecolor="white", markersize=7,
               label=f"macro-F1 (held-out mean {held_f1:.1f}%)"),
        Line2D([0], [0], color=test_dark, linestyle="--", linewidth=1.3,
               label=f"held-out accuracy mean {held_acc:.1f}%"),
        Line2D([0], [0], color="#2f5f86", linestyle=":", linewidth=1.3,
               label=f"frame-weighted accuracy {weighted_acc:.1f}%"),
    ]

    fig.text(0.5, 0.955,
             "Gaze & distraction late-fusion (eye + mouth) per-video accuracy vs DMD ground truth",
             ha="center", va="center", fontsize=14.2, fontweight="bold")
    fig.text(
        0.5, 0.915,
        "MobileNetV4-ConvSmall + linear head (eye + mouth) · 0.5 s probability smoothing · "
        f"frame-level accuracy on scored frames · w_eye={weight_eye:.2f}, "
        f"threshold {threshold:.2f} · mean accuracy {held_acc:.1f}% vs "
        f"frame-weighted {weighted_acc:.1f}%",
        ha="center", va="center", fontsize=8.8, color="#444444",
    )
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.035),
               ncol=2, frameon=False, fontsize=9.0)
    fig.text(
        0.5, 0.005,
        "Glasses participants are marked on the x-axis.  Test participants are the "
        "same held-out participants as the 4-class CNN.",
        ha="center", va="bottom", fontsize=7.8, color="#555555",
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {args.output}")


if __name__ == "__main__":
    main()
