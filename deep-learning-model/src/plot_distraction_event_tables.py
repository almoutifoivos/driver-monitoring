"""Event-level distraction table and matrix for the single face-crop CNN.

The deployed distraction branch is the face-crop CNN at a fixed 0.5 threshold on
``p_distracted_smooth``. A predicted event must last at least 1 s (3 frames at
3 fps).
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
RESULTS = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
OUT_DIR = REPO_ROOT / "outputs" / "final_report"
THRESHOLD = 0.5
FPS = 3.0
MIN_EVENT_SECONDS = 0.8
MIN_PRED_SECONDS = 1.0
MIN_PRED_FRAMES = max(1, int(round(MIN_PRED_SECONDS * FPS)))


def runs(values):
    output = []
    start = None
    for index, value in enumerate(values):
        if value and start is None:
            start = index
        elif not value and start is not None:
            output.append((start, index - 1))
            start = None
    if start is not None:
        output.append((start, len(values) - 1))
    return output


def sustained_mask(pred, min_frames):
    mask = np.zeros(len(pred), dtype=bool)
    for start, end in runs(pred):
        if end - start + 1 >= min_frames:
            mask[start:end + 1] = True
    return mask


def load_sessions():
    sessions = defaultdict(list)
    with (RESULTS / "predictions_face_aux.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["task"] == "distraction" and row["m_distracted"] == "1":
                sessions[row["session"]].append(row)
    for session in sessions:
        sessions[session].sort(key=lambda row: int(row["frame_index"]))
    return sessions


def event_stats(sessions):
    events = detected = episodes = false_alarms = 0
    lags = []
    for rows in sessions.values():
        times = np.asarray([float(row["timestamp"]) for row in rows])
        truth = np.asarray([int(row["y_distracted"]) for row in rows], dtype=bool)
        score = np.asarray([float(row["p_distracted_smooth"]) for row in rows])
        pred = sustained_mask(score >= THRESHOLD, MIN_PRED_FRAMES)
        true_events = [(a, b) for a, b in runs(truth)
                       if times[b] - times[a] >= MIN_EVENT_SECONDS]
        alert_episodes = [(a, b) for a, b in runs(~truth)
                          if times[b] - times[a] >= MIN_EVENT_SECONDS]
        for start, end in true_events:
            events += 1
            if pred[start:end + 1].any():
                detected += 1
                first = int(np.argmax(pred[start:end + 1])) + start
                lags.append(max(0.0, times[first] - times[start]))
        for start, end in alert_episodes:
            episodes += 1
            if pred[start:end + 1].any():
                false_alarms += 1
    return {
        "events": events,
        "detected": detected,
        "episodes": episodes,
        "false_alarms": false_alarms,
        "median_lag": float(np.median(lags)) if lags else float("nan"),
    }


def format_fa(item):
    rate = item["false_alarms"] / max(item["episodes"], 1)
    return f"{item['false_alarms']}/{item['episodes']} ({rate:.3f})"


def table_png(primary):
    rows = [
        ["Distracted - CNN", str(primary["events"]), str(primary["detected"]),
         f"{primary['detected'] / max(primary['events'], 1):.3f}",
         f"{primary['median_lag']:.3f}", format_fa(primary)],
        ["Distracted - majority baseline", str(primary["events"]),
         str(primary["events"]), "1.000", "-",
         f"{primary['episodes']}/{primary['episodes']} (1.000)"],
    ]
    header = ["Event / model", "Total", "Detected", "Recall",
              "Median lag (s)", "False-alarm episodes"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axis = plt.subplots(figsize=(12.6, 3.2))
    axis.set_axis_off()
    table = axis.table(
        cellText=rows,
        colLabels=header,
        cellLoc="center",
        colWidths=[0.30, 0.09, 0.10, 0.10, 0.14, 0.25],
        bbox=[0.01, 0.06, 0.98, 0.88],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.6)
    for column in range(len(header)):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
    for index in range(1, len(rows) + 1):
        for column in range(len(header)):
            cell = table[index, column]
            cell.set_facecolor("#e8f3ea" if index == 1 else "#f0f0f0")
            cell.set_edgecolor("#cfcfcf")
            if column == 0:
                cell.set_text_props(ha="left", fontweight="bold")
            if index == 2:
                cell.set_text_props(style="italic")
    figure.savefig(OUT_DIR / "dmd_distraction_event_metrics.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "dmd_distraction_event_metrics.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)


def matrix_png(primary):
    values = np.asarray([
        [primary["detected"], primary["events"] - primary["detected"]],
        [primary["false_alarms"], primary["episodes"] - primary["false_alarms"]],
    ], dtype=float)
    totals = values.sum(axis=1, keepdims=True)
    normalized = np.divide(values, totals, out=np.zeros_like(values), where=totals > 0)
    row_labels = ["Distracted event", "Alert episode"]
    col_labels = ["Predicted\ndistracted", "Predicted\nalert"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axis = plt.subplots(figsize=(6.8, 4.6))
    axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(2))
    axis.set_yticks(range(2))
    axis.set_xticklabels(col_labels, fontsize=9.5)
    axis.set_yticklabels(row_labels, fontsize=9.5)
    axis.set_ylabel("True event", fontsize=9.5)
    for row in range(2):
        for column in range(2):
            color = "white" if normalized[row, column] > 0.55 else "black"
            axis.text(
                column, row,
                f"{int(values[row, column])}\n{100.0 * normalized[row, column]:.1f}%",
                ha="center", va="center", fontsize=9.5, color=color,
            )
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    figure.savefig(OUT_DIR / "dmd_distraction_event_matrix.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "dmd_distraction_event_matrix.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    primary = event_stats(load_sessions())
    table_png(primary)
    matrix_png(primary)
    print("Wrote dmd_distraction_event_metrics.png / .pdf")
    print("Wrote dmd_distraction_event_matrix.png / .pdf")
    print("primary:", primary)


if __name__ == "__main__":
    main()
