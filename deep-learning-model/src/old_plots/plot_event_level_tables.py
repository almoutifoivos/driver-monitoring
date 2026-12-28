"""Event-level DMD tables: CNN vs majority baseline, plus detection matrix.

The event rule is the shared metric definition from ``wfml_config``: a
predicted event is a contiguous run of at least ``EVENT_MIN_PRED_SECONDS``
(0.33 s = 1 sample at 3 fps) above the decision threshold, and ground-truth
drowsy events, yawning events and alert episodes are counted only if they last
at least ``EVENT_MIN_EVENT_SECONDS`` (0.8 s). The same rule is used by the
distraction evaluator.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
from collections import defaultdict
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from wfml_config import (  # noqa: E402
    EVENT_MIN_EVENT_SECONDS,
    EVENT_MIN_PRED_SECONDS,
    SAMPLE_FPS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
RESULTS = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
OUT_DIR = REPO_ROOT / "outputs" / "final_report"
PROTOCOL = "gated_ewma_raw_drowsy_z_yawning_f1_fpr05"

FPS = SAMPLE_FPS
MIN_EVENT_SECONDS = EVENT_MIN_EVENT_SECONDS
MIN_PRED_SECONDS = EVENT_MIN_PRED_SECONDS
MIN_PRED_FRAMES = max(1, int(round(MIN_PRED_SECONDS * FPS)))


def runs(values, min_duration=0):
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
    if min_duration:
        output = [(a, b) for a, b in output if b - a + 1 >= min_duration]
    return output


def sustained_mask(pred, min_frames):
    mask = np.zeros(len(pred), dtype=bool)
    for start, end in runs(pred):
        if end - start + 1 >= min_frames:
            mask[start:end + 1] = True
    return mask


def load_records():
    rows = [
        row for row in csv.DictReader(
            (RESULTS / "drowsiness_realtime" / "records.csv").open(
                newline="", encoding="utf-8"))
        if row["protocol"] == PROTOCOL and row["task"] == "state"
    ]
    by_session = defaultdict(list)
    for row in rows:
        by_session[row["session"]].append(row)
    for session in by_session:
        by_session[session].sort(key=lambda row: int(row["frame_index"]))
    return by_session


def event_stats(min_frames):
    """Event detection and alert-episode false alarms for one predicted-event rule."""
    stats = {
        "drowsy": {"total": 0, "detected": 0, "false_alarms": 0, "lags": []},
        "yawning": {"total": 0, "detected": 0, "false_alarms": 0, "lags": []},
        "alert_episodes": 0,
        "any_false_alarms": 0,
    }
    for rows in load_records().values():
        times = np.asarray([float(row["timestamp"]) for row in rows])
        gt_drowsy = np.asarray([
            int(row["y_drowsy"]) if row["m_drowsy"] == "1" else 0 for row in rows
        ], dtype=bool)
        gt_yawn = np.asarray([
            int(row["y_yawning"]) if row["m_yawning_loose"] == "1" else 0
            for row in rows
        ], dtype=bool)
        pred_drowsy = sustained_mask(
            np.asarray([row["state_pred"] == "drowsy" for row in rows]), min_frames)
        pred_yawn = sustained_mask(
            np.asarray([row["state_pred"] == "yawning" for row in rows]), min_frames)
        pred_any = pred_drowsy | pred_yawn

        drowsy_events = [(a, b) for a, b in runs(gt_drowsy)
                         if times[b] - times[a] >= MIN_EVENT_SECONDS]
        yawn_events = [(a, b) for a, b in runs(gt_yawn)
                       if times[b] - times[a] >= MIN_EVENT_SECONDS]

        for label, events, correct in (
            ("drowsy", drowsy_events, pred_drowsy),
            ("yawning", yawn_events, pred_yawn),
        ):
            for start, end in events:
                stats[label]["total"] += 1
                if correct[start:end + 1].any():
                    stats[label]["detected"] += 1
                    first = int(np.argmax(correct[start:end + 1])) + start
                    stats[label]["lags"].append(max(0.0, times[first] - times[start]))

        alert = ~(gt_drowsy | gt_yawn)
        for start, end in runs(alert):
            if times[end] - times[start] < MIN_EVENT_SECONDS:
                continue
            stats["alert_episodes"] += 1
            stats["drowsy"]["false_alarms"] += int(pred_drowsy[start:end + 1].any())
            stats["yawning"]["false_alarms"] += int(pred_yawn[start:end + 1].any())
            stats["any_false_alarms"] += int(pred_any[start:end + 1].any())
    return stats


def detection_matrix(min_frames):
    """Rows: true drowsy event, true yawn event, true alert episode."""
    matrix = np.zeros((3, 3), dtype=float)
    for rows in load_records().values():
        times = np.asarray([float(row["timestamp"]) for row in rows])
        gt_drowsy = np.asarray([
            int(row["y_drowsy"]) if row["m_drowsy"] == "1" else 0 for row in rows
        ], dtype=bool)
        gt_yawn = np.asarray([
            int(row["y_yawning"]) if row["m_yawning_loose"] == "1" else 0
            for row in rows
        ], dtype=bool)
        pred_drowsy = sustained_mask(
            np.asarray([row["state_pred"] == "drowsy" for row in rows]), min_frames)
        pred_yawn = sustained_mask(
            np.asarray([row["state_pred"] == "yawning" for row in rows]), min_frames)

        for start, end in [(a, b) for a, b in runs(gt_drowsy)
                           if times[b] - times[a] >= MIN_EVENT_SECONDS]:
            if pred_drowsy[start:end + 1].any():
                matrix[0, 0] += 1
            elif pred_yawn[start:end + 1].any():
                matrix[0, 1] += 1
            else:
                matrix[0, 2] += 1
        for start, end in [(a, b) for a, b in runs(gt_yawn)
                           if times[b] - times[a] >= MIN_EVENT_SECONDS]:
            if pred_yawn[start:end + 1].any():
                matrix[1, 1] += 1
            elif pred_drowsy[start:end + 1].any():
                matrix[1, 0] += 1
            else:
                matrix[1, 2] += 1
        alert = ~(gt_drowsy | gt_yawn)
        for start, end in runs(alert):
            if times[end] - times[start] < MIN_EVENT_SECONDS:
                continue
            if pred_drowsy[start:end + 1].any():
                matrix[2, 0] += 1
            elif pred_yawn[start:end + 1].any():
                matrix[2, 1] += 1
            else:
                matrix[2, 2] += 1
    return matrix


def format_fa(item, alert_episodes):
    rate = item["false_alarms"] / max(alert_episodes, 1)
    return f"{item['false_alarms']}/{alert_episodes} ({rate:.3f})"


def table_png(primary):
    rows = []
    for label, display in (("drowsy", "Drowsy"), ("yawning", "Yawning")):
        item = primary[label]
        recall = item["detected"] / max(item["total"], 1)
        lag = float(np.median(item["lags"])) if item["lags"] else float("nan")
        rows.append([
            f"{display} - CNN", str(item["total"]),
            str(item["detected"]), f"{recall:.3f}", f"{lag:.3f}",
            format_fa(item, primary["alert_episodes"]),
        ])
    for label, display in (("drowsy", "Drowsy"), ("yawning", "Yawning")):
        rows.append([
            f"{display} - majority baseline", str(primary[label]["total"]), "0",
            "0.000", "-", f"0/{primary['alert_episodes']} (0.000)",
        ])
    header = ["Event / model", "Total", "Detected", "Recall",
              "Median lag (s)", "False-alarm episodes"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axis = plt.subplots(figsize=(12.6, 3.8))
    axis.set_axis_off()
    table = axis.table(
        cellText=rows,
        colLabels=header,
        cellLoc="center",
        colWidths=[0.28, 0.09, 0.10, 0.10, 0.14, 0.26],
        bbox=[0.01, 0.06, 0.98, 0.88],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.6)
    for column in range(len(header)):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
    for index in range(1, len(rows) + 1):
        for column in range(len(header)):
            cell = table[index, column]
            cell.set_facecolor("#e8f3ea" if index <= 2 else "#f0f0f0")
            cell.set_edgecolor("#cfcfcf")
            if column == 0:
                cell.set_text_props(ha="left", fontweight="bold")
            if index >= 3:
                cell.set_text_props(style="italic")
    figure.savefig(OUT_DIR / "dmd_event_metrics.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "dmd_event_metrics.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)


def matrix_png(matrix):
    totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)
    row_labels = ["Drowsy event", "Yawning event", "Alert episode"]
    col_labels = ["Predicted\ndrowsy", "Predicted\nyawning", "Predicted\nalert"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axis = plt.subplots(figsize=(7.2, 5.4))
    axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(col_labels)))
    axis.set_yticks(range(len(row_labels)))
    axis.set_xticklabels(col_labels, fontsize=9.5)
    axis.set_yticklabels(row_labels, fontsize=9.5)
    axis.set_ylabel("True event", fontsize=9.5)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if normalized[i, j] > 0.55 else "black"
            axis.text(
                j, i, f"{int(matrix[i, j])}\n{100.0 * normalized[i, j]:.1f}%",
                ha="center", va="center", fontsize=9.5, color=color,
            )
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    figure.savefig(OUT_DIR / "dmd_event_matrix.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "dmd_event_matrix.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-pred-frames", type=int, default=MIN_PRED_FRAMES,
                        help="Sustained predicted-event length in frames.")
    args = parser.parse_args()
    primary = event_stats(args.min_pred_frames)
    matrix = detection_matrix(args.min_pred_frames)
    table_png(primary)
    matrix_png(matrix)
    print("Wrote dmd_event_metrics.png / .pdf")
    print("Wrote dmd_event_matrix.png / .pdf")
    print(f"alert_episodes={primary['alert_episodes']} "
          f"any_fa={primary['any_false_alarms']}")
    for label in ("drowsy", "yawning"):
        item = primary[label]
        print(f"  {label}: {item['detected']}/{item['total']} detected, "
              f"fa={item['false_alarms']}")
    print("matrix:\n", matrix.astype(int))


if __name__ == "__main__":
    main()
