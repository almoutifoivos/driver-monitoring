"""Compare per-video DMD results: face-only, dual-crop, EAR/MAR rule-based.

Reads the JSON outputs of the two CNN benchmarks and the rule-based benchmark,
matches videos by their relative ``key``, and writes a two-panel figure plus a
summary CSV with per-split means.

Example::

    python src/plot_method_comparison.py
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from config import OUTPUT_DIR

ORDER = {"train": 0, "val": 1, "test": 2, "unknown": 3}
COLORS = {
    "Face-only (baseline)": "#8a8a8a",
    "Dual-crop (eye + mouth)": "#2f7fb8",
    "EAR/MAR rule-based": "#e08a1e",
}


def load_videos(path: Path) -> List[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return payload["videos"]
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot per-video accuracy/F1 for the three methods.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--face-json", type=Path,
                        default=OUTPUT_DIR / "benchmark_per_video.json")
    parser.add_argument("--dual-json", type=Path,
                        default=OUTPUT_DIR / "benchmark_per_video_dual_full.json")
    parser.add_argument("--rule-json", type=Path,
                        default=OUTPUT_DIR / "rule_based_per_video.json")
    parser.add_argument("--output", type=Path,
                        default=OUTPUT_DIR / "method_comparison.png")
    parser.add_argument("--summary-csv", type=Path,
                        default=OUTPUT_DIR / "method_comparison_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    face = {row["key"]: row for row in load_videos(args.face_json)}
    dual = {row["key"]: row for row in load_videos(args.dual_json)}
    rule = {row["key"]: row for row in load_videos(args.rule_json)}

    rows = sorted(face.values(),
                  key=lambda row: (ORDER.get(str(row["split"]), 9), str(row["label"])))
    keys = [row["key"] for row in rows]
    labels = [str(row["label"]) for row in rows]
    splits = [str(row["split"]) for row in rows]

    methods = [
        ("Face-only (baseline)", face, COLORS["Face-only (baseline)"]),
        ("Dual-crop (eye + mouth)", dual, COLORS["Dual-crop (eye + mouth)"]),
        ("EAR/MAR rule-based", rule, COLORS["EAR/MAR rule-based"]),
    ]

    # Summary rows: one per method and split, plus overall.
    summary: List[dict] = []
    for name, data, _ in methods:
        for split in ("train", "val", "test", "all"):
            subset = [data[key] for key, value in zip(keys, splits)
                      if split == "all" or value == split]
            if not subset:
                continue
            summary.append({
                "method": name,
                "split": split,
                "videos": len(subset),
                "accuracy_mean": float(np.mean([row["accuracy"] for row in subset])),
                "macro_f1_mean": float(np.mean([row["macro_f1"] for row in subset])),
            })
    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(keys))
    width = 0.26
    fig, axes = plt.subplots(2, 1, figsize=(17.5, 9.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.05, 1.0]})

    for ax, metric, title in (
        (axes[0], "accuracy", "Frame-level accuracy vs DMD ground truth"),
        (axes[1], "macro_f1", "Macro-F1 vs DMD ground truth"),
    ):
        for index, (name, data, color) in enumerate(methods):
            values = [data[key][metric] for key in keys]
            bars = ax.bar(x + (index - 1) * width, values, width=width,
                          color=color, edgecolor="white", linewidth=0.6,
                          label=name, zorder=2)
            for bar, split, value in zip(bars, splits, values):
                if split == "test":
                    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012,
                            f"{value:.2f}", ha="center", va="bottom",
                            fontsize=7.5, rotation=90, zorder=5)
        ax.set_ylim(0, 1.13)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_ylabel(title, fontsize=10.5)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    # Split separators and headers on the top panel.
    for index in range(1, len(keys)):
        if splits[index] != splits[index - 1]:
            for ax in axes:
                ax.axvline(index - 0.5, color="#9a9a9a", linestyle=":", linewidth=1.0)
    axes[0].set_title("", loc="left")
    start = 0
    while start < len(keys):
        end = start
        while end + 1 < len(keys) and splits[end + 1] == splits[start]:
            end += 1
        center = (start + end) / 2.0
        name = {"train": "TRAIN - in-sample", "val": "VALIDATION - held-out",
                "test": "TEST - held-out"}.get(splits[start], splits[start].upper())
        axes[0].text(center, 1.02, f"{name} ({end - start + 1})",
                     transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom", fontsize=9, fontweight="bold",
                     color="#444444", clip_on=False)
        start = end + 1

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=32, ha="right", fontsize=9)
    axes[1].set_xlim(-0.6, len(keys) - 0.4)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(0.5, 0.012),
               ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle("Per-video DMD benchmark: face-only vs dual-crop vs EAR/MAR",
                 fontsize=16, fontweight="bold", y=0.985)
    fig.text(0.5, 0.947,
             "Bar values on the test participants are annotated · full 16-video set · "
             "same OpenLABEL ground truth and blink handling for all methods",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=[0, 0.055, 1, 0.925])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    print(f"Figure: {args.output}")
    print(f"Summary: {args.summary_csv}")
    for row in summary:
        print(f"  {row['method']:<26} {row['split']:<5} "
              f"acc={row['accuracy_mean']:.3f} f1={row['macro_f1_mean']:.3f}")


if __name__ == "__main__":
    main()
