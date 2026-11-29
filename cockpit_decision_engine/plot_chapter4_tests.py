"""Variant of the D1/D2 chapter-4 figures without the LLM arms.

Produces two standalone PNGs (test_1.png, test_2.png) using the frozen payload
in outputs/chapter4/ch4_metrics.json:

* the LLM 3B / LLM 7B series are dropped from both charts,
* the descriptive subtitle paragraph under the figure title is removed,
* "CNN-V2" is labelled "CNN".

Usage:
    .\\venv-dl\\Scripts\\python.exe -m cockpit_decision_engine.plot_chapter4_tests
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cockpit_decision_engine.plot_chapter4_column import (
    COLORS,
    COL_W,
    DPI,
    load_payload,
    series_legend,
    style_axis,
    value_label,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "chapter4"

D1_SERIES = [
    ("ear_mar", "EAR/MAR global", COLORS["ear_mar"]),
    ("ear_mar_opt", "EAR/MAR per-driver", COLORS["ear_mar_opt"]),
    ("cnn", "CNN", COLORS["cnn"]),
]

D2_SERIES = [
    ("ear_mar", "EAR/MAR", COLORS["ear_mar"]),
    ("cnn", "CNN", COLORS["cnn"]),
]


def figure_title(fig: plt.Figure, title: str) -> None:
    """Draw only the figure title; no descriptive subtitle is rendered."""
    fig.suptitle(title, fontsize=12.2, fontweight="bold", y=0.988, linespacing=1.15)


def plot_d1(d1: dict, per_video: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(COL_W, 8.5),
        gridspec_kw={"height_ratios": [1.12, 1.12, 0.82, 0.82], "hspace": 0.58},
    )
    ax_a, ax_b, ax_c, ax_d = axes
    width = 0.8 / len(D1_SERIES)

    groups_a = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-\nF1"),
        ("balanced_accuracy", "Balanced\naccuracy"),
        ("alert_recall", "Alert\nrecall"),
        ("drowsy_recall", "Drowsy\nrecall"),
        ("yawning_recall", "Yawning\nrecall"),
    ]
    x = np.arange(len(groups_a))
    for index, (key, _, color) in enumerate(D1_SERIES):
        values = [
            d1[key]["per_class"][metric.replace("_recall", "")]["recall"]
            if metric.endswith("_recall")
            else d1[key][metric]
            for metric, _ in groups_a
        ]
        bars = ax_a.bar(
            x + (index - (len(D1_SERIES) - 1) / 2.0) * width,
            values,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            label=key,
            zorder=2,
        )
        value_label(ax_a, bars, values, fontsize=5.3)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([label for _, label in groups_a], fontsize=6.8)
    ax_a.set_ylim(0, 1.14)
    ax_a.set_yticks(np.arange(0, 1.01, 0.2))
    style_axis(ax_a, "D1a  Overall accuracy and class recall (higher is better)", "Score")

    groups_b = [
        ("alert_precision", "Alert\nprecision"),
        ("drowsy_precision", "Drowsy\nprecision"),
        ("yawning_precision", "Yawning\nprecision"),
        ("alert_far", "Alert false\nalarm rate"),
        ("drowsy_fpr", "Drowsy\nFPR"),
        ("yawning_fpr", "Yawning\nFPR"),
    ]
    for index, (key, _, color) in enumerate(D1_SERIES):
        values = []
        for metric, _ in groups_b:
            if metric == "alert_far":
                values.append(d1[key]["alert_false_alarm_rate"])
            elif metric.endswith("_precision"):
                values.append(d1[key]["per_class"][metric.replace("_precision", "")]["precision"])
            else:
                values.append(d1[key]["per_class"][metric.replace("_fpr", "")]["fpr"])
        bars = ax_b.bar(
            x + (index - (len(D1_SERIES) - 1) / 2.0) * width,
            values,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )
        value_label(ax_b, bars, values, fontsize=5.3)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([label for _, label in groups_b], fontsize=6.6)
    ax_b.set_ylim(0, 1.14)
    ax_b.set_yticks(np.arange(0, 1.01, 0.2))
    style_axis(ax_b, "D1b  Precision (higher) vs FAR/FPR (lower)", "Score")

    targets = list(per_video.keys())
    xv = np.arange(len(targets))
    for ax, metric_key, title in (
        (ax_c, "macro_f1", "D1c  Per-video macro-F1"),
        (ax_d, "accuracy", "D1d  Per-video accuracy"),
    ):
        for index, (key, _, color) in enumerate(D1_SERIES):
            values = [per_video[target][key][metric_key] for target in targets]
            bars = ax.bar(
                xv + (index - (len(D1_SERIES) - 1) / 2.0) * width,
                values,
                width=width,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                zorder=2,
            )
            value_label(ax, bars, values, fontsize=5.6)
        ax.set_xticks(xv)
        ax.set_xticklabels(
            [{"gB9": "gB_9 (no glasses)", "gE29": "gE_29 (glasses)"}.get(t, t) for t in targets],
            fontsize=7.2,
        )
        ax.set_ylim(0, 1.10)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        style_axis(ax, title, "Score")

    figure_title(fig, "D1  Drowsiness classification on the held-out\ngB_9 + gE_29 samples")
    series_legend(fig, D1_SERIES, y=0.014, ncol=3)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.885, bottom=0.078)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Figure: {out_path}")


def plot_d2(d2: dict, per_session: dict, payload: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(COL_W, 8.3),
        gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.34},
    )
    ax_a, ax_b = axes
    width = 0.8 / len(D2_SERIES)

    groups = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-\nF1"),
        ("balanced_accuracy", "Balanced\naccuracy"),
        ("alert_precision", "Alert\nprecision"),
        ("alert_recall", "Alert\nrecall"),
        ("distracted_precision", "Distracted\nprecision"),
        ("distracted_recall", "Distracted\nrecall"),
        ("false_alarm_rate", "False alarm\nrate (FPR)"),
    ]
    x = np.arange(len(groups))
    for index, (key, _, color) in enumerate(D2_SERIES):
        values = []
        for metric, _ in groups:
            if metric.endswith("_precision") or metric.endswith("_recall"):
                cls, stat = metric.split("_", 1)
                values.append(d2[key]["per_class"][cls][stat])
            else:
                values.append(d2[key][metric])
        bars = ax_a.bar(
            x + (index - (len(D2_SERIES) - 1) / 2.0) * width,
            values,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )
        value_label(ax_a, bars, values, fontsize=5.5)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([label for _, label in groups], fontsize=6.5)
    ax_a.set_ylim(0, 1.14)
    ax_a.set_yticks(np.arange(0, 1.01, 0.2))
    style_axis(ax_a, "D2a  Distraction classification (DISTRACTED is the positive class)", "Score")

    def session_label(key: str, row: dict) -> str:
        if row.get("label"):
            return str(row["label"])
        stem = key.split("/")[-1]
        return stem.split("_20")[0] if "_20" in stem else stem

    sessions = sorted(
        per_session.items(),
        key=lambda item: (item[1]["participant"], session_label(item[0], item[1])),
    )
    xs = np.arange(len(sessions))
    for index, (key, _, color) in enumerate(D2_SERIES):
        values = [row["accuracy"][key] for _, row in sessions]
        bars = ax_b.bar(
            xs + (index - (len(D2_SERIES) - 1) / 2.0) * width,
            values,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )
        value_label(ax_b, bars, values, fontsize=5.2)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(
        [session_label(key, row) for key, row in sessions],
        rotation=38, ha="right", fontsize=6.4,
    )
    ax_b.set_ylim(0, 1.14)
    ax_b.set_yticks(np.arange(0, 1.01, 0.2))
    style_axis(ax_b, "D2b  Per-session accuracy (8 sessions, sorted by participant)", "Accuracy")

    figure_title(fig, "D2  Distraction classification on the held-out sessions")
    series_legend(fig, D2_SERIES, y=0.012, ncol=2)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.885, bottom=0.155)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Figure: {out_path}")


def main() -> None:
    payload = load_payload()
    plot_d1(payload["d1_drowsiness"], payload["d1_per_video"], OUT_DIR / "test_1.png")
    plot_d2(
        payload["d2_distraction"],
        payload["d2_per_session"],
        {"samples": 328, "class_counts": {"alert": 136, "distracted": 192}},
        OUT_DIR / "test_2.png",
    )


if __name__ == "__main__":
    main()
