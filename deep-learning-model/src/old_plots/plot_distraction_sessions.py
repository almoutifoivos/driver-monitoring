"""Visualise the distraction sessions: calibration vs majority baseline.

Panel A: true distracted rate (x) vs predicted distracted rate (y) per session.
Panel B: accuracy (y) vs majority baseline (x) per session.

Predictions come from the per-session normalised distracted scores
(``distraction_records_{arm}.csv``) when available, and fall back to the raw
``distracted_pred`` column otherwise. Near-chance sessions (0.45-0.55 accuracy)
are outlined in black.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

RESULTS_DIR = Path(__file__).resolve().parents[2] / "experiments" / "whole_frame_multilabel" / "results"
OUT_DIR = RESULTS_DIR / "normalized_eval"
ARMS = ["wfml", "v2"]
NAMES = {"wfml": "Whole frame CNN", "v2": "Multi crop CNN"}
COLORS = {"wfml": "#2f6db3", "v2": "#c23b3b"}
MARKERS = {"wfml": "o", "v2": "^"}


def load(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mcc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    tp = np.sum((y == 1) & (p == 1)); tn = np.sum((y == 0) & (p == 0))
    fp = np.sum((y == 0) & (p == 1)); fn = np.sum((y == 1) & (p == 0))
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else float((tp * tn - fp * fn) / den)


def session_stats(arm: str) -> tuple[list[dict], str]:
    fixed = OUT_DIR / "distraction_threshold" / "records.csv"
    normalized = OUT_DIR / f"distraction_records_{arm}.csv"
    if fixed.is_file():
        rows = [r for r in load(fixed) if r["arm"] == arm]
        condition = "normalised + balanced-accuracy threshold"
        y_field, pred_field = "y", "pred_z_bal"
    elif normalized.is_file():
        rows = [r for r in load(normalized) if int(r["m_distracted"]) == 1]
        condition = "normalised + F1 threshold"
        y_field, pred_field = "y_distracted", "pred_norm"
    else:
        rows = [r for r in load(RESULTS_DIR / f"predictions_{arm}.csv")
                if r["task"] == "distraction" and int(r["m_distracted"]) == 1]
        condition = "raw + F1 threshold"
        y_field, pred_field = "y_distracted", "distracted_pred"

    groups = defaultdict(list)
    for row in rows:
        groups[row["session"]].append(row)
    stats = []
    for session, members in groups.items():
        y = [int(r[y_field]) for r in members]
        p = [1 if r[pred_field] == "distracted" else 0 for r in members]
        n = len(y); pos = sum(y)
        accuracy = float(np.mean(np.asarray(y) == np.asarray(p)))
        stats.append({
            "driver": members[0]["driver"],
            "session": session,
            "n": n,
            "pos_rate": pos / n,
            "pred_rate": float(np.mean(p)),
            "accuracy": accuracy,
            "mcc": mcc(y, p),
            "majority": max(pos, n - pos) / n,
            "near": 0.45 <= accuracy <= 0.55,
        })
    return stats, condition


def main() -> None:
    stats = {arm: session_stats(arm) for arm in ARMS}
    data = {arm: stats[arm][0] for arm in ARMS}
    conditions = {arm: stats[arm][1] for arm in ARMS}
    condition = conditions[ARMS[0]]

    figure, axes = plt.subplots(1, 2, figsize=(13.5, 6.0))
    axis = axes[0]
    axis.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1, zorder=1)
    axis.axhline(0.8, color="#cccccc", linestyle=":", linewidth=1, zorder=1)
    for arm in ARMS:
        for row in data[arm]:
            axis.scatter(
                row["pos_rate"], row["pred_rate"], s=38 + 60 * row["n"] / 1400,
                marker=MARKERS[arm], color=COLORS[arm],
                edgecolor="black" if row["near"] else "white",
                linewidth=1.6 if row["near"] else 0.6, alpha=0.85, zorder=3,
            )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("True distracted rate in session", fontsize=10)
    axis.set_ylabel("Predicted distracted rate", fontsize=10)
    axis.set_title("A. Positive-rate calibration (per session)",
                   fontsize=11.5, fontweight="bold")
    axis.grid(alpha=0.25, linestyle="--", linewidth=0.6)

    axis = axes[1]
    axis.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1, zorder=1)
    for arm in ARMS:
        for row in data[arm]:
            axis.scatter(
                row["majority"], row["accuracy"], s=38 + 60 * row["n"] / 1400,
                marker=MARKERS[arm], color=COLORS[arm],
                edgecolor="black" if row["near"] else "white",
                linewidth=1.6 if row["near"] else 0.6, alpha=0.85, zorder=3,
            )
    axis.set_xlim(0.45, 0.9)
    axis.set_ylim(0.3, 1.0)
    axis.set_xlabel("Majority baseline (predict the larger class)", fontsize=10)
    axis.set_ylabel("Session accuracy", fontsize=10)
    axis.set_title("B. Accuracy against majority baseline",
                   fontsize=11.5, fontweight="bold")
    axis.grid(alpha=0.25, linestyle="--", linewidth=0.6)
    axis.text(0.03, 0.95,
              f"below baseline: {sum(r['accuracy'] < r['majority'] for r in data['wfml'])}/"
              f"{len(data['wfml'])} (WF), "
              f"{sum(r['accuracy'] < r['majority'] for r in data['v2'])}/"
              f"{len(data['v2'])} (MC)",
              transform=axis.transAxes, fontsize=8.5, va="top",
              bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc"))

    near = {arm: [row for row in data[arm] if row["near"]] for arm in ARMS}
    high = {arm: [row for row in near[arm] if row["pred_rate"] > 0.8] for arm in ARMS}

    handles = [
        Line2D([0], [0], marker=MARKERS[arm], color="none", markerfacecolor=COLORS[arm],
               markeredgecolor="white", markersize=8, label=NAMES[arm])
        for arm in ARMS
    ]
    handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
                          markeredgecolor="black", markeredgewidth=1.6, markersize=8,
                          label="near chance (0.45–0.55)"))
    handles.append(Line2D([0], [0], color="#888888", linestyle="--", label="perfect"))
    figure.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
                  fontsize=9, bbox_to_anchor=(0.5, 0.005))
    total = len(data[ARMS[0]])
    fixed_condition = condition.startswith("normalised + balanced")
    figure.text(0.5, 0.975,
                f"Distraction: {total} sessions, {condition}. "
                "Marker size = frames in session.",
                ha="center", va="top", fontsize=9.5, color="#333333", fontweight="bold")
    if fixed_condition:
        detail = (f"Near-chance (0.45–0.55): {len(near['wfml'])}/{total} whole frame, "
                  f"{len(near['v2'])}/{total} multi crop.")
    else:
        detail = (f"Near-chance (0.45–0.55): {len(near['wfml'])}/{total} whole frame, "
                  f"{len(near['v2'])}/{total} multi crop; "
                  f"{len(high['wfml'])}/{len(near['wfml'])} and "
                  f"{len(high['v2'])}/{len(near['v2'])} of them predict distracted for "
                  ">80% of frames.")
    figure.text(0.5, 0.94, detail,
                ha="center", va="top", fontsize=8.8, color="#444444")
    figure.tight_layout(rect=(0, 0.06, 1, 0.89))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = ("distraction_session_calibration_fixed" if fixed_condition
            else "distraction_session_calibration")
    for suffix in ("png", "pdf"):
        figure.savefig(OUT_DIR / f"{stem}.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(figure)
    print(OUT_DIR / f"{stem}.png")

    for arm in ARMS:
        print(f"{arm}: near={len(near[arm])}/{len(data[arm])}, "
              f"pred_rate>0.8 in {len(high[arm])}/{len(near[arm])} near-chance")


if __name__ == "__main__":
    main()
