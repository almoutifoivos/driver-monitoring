"""Scoped distraction table for the final report.

Primary target: distraction that is fully observable from the DMD face camera.
Radio, texting, reach-side and reach-backseat are excluded, as are events that
contain any of them (mixed events). The previous full-label result is kept as a
secondary reference and is not directly comparable because the denominator
changes from 813 to 307 events.

Outputs (repo root ``outputs/final_report/``):
    distraction_scoped_metrics.png / .pdf / .csv / .md
    confusion_distraction_scoped.png / .pdf
    README_scoped.md

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\old_plots\\plot_scoped_final_report.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import json
import statistics as stats
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from distraction_improve import event_report, frame_report, mean_sd
from distraction_observable_eval import frame_metrics, scoped_event_metrics
from wfml_config import RESULTS_DIR
from wfml_metrics import multiclass_report

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT.parent / "outputs" / "final_report"
DIST_DIR = RESULTS_DIR / "distraction_improve"
AUX_PATH = DIST_DIR / "aux_labels.csv"
THRESHOLD_PATH = DIST_DIR / "scoped_thresholds.json"
VARIANT_PREDICTIONS = DIST_DIR / "scoped_variants" / "predictions.csv"
REFERENCE_PREDICTIONS = RESULTS_DIR / "predictions_face_aux.csv"

FACE_LINEAR = "face_linear"
FACE_AUX = "face_aux_reference"
FULL_THRESHOLD = 0.5


def load_aux() -> dict[tuple[str, int], tuple[int, int]]:
    lookup = {}
    with AUX_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            lookup[(row["session"], int(row["frame_index"]))] = (
                int(row["m_scorable"]), int(row["y_unobservable"]))
    return lookup


def load_thresholds() -> dict:
    return json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))


def load_variant(name: str) -> list[dict]:
    rows = []
    with VARIANT_PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] != name or row.get("split") != "test":
                continue
            rows.append({
                "fold": int(row["fold"]),
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "p_smooth": float(row["p_smooth"]),
            })
    return rows


def load_reference() -> list[dict]:
    rows = []
    with REFERENCE_PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["task"] != "distraction" or row["m_distracted"] != "1":
                continue
            rows.append({
                "fold": int(row["fold"]),
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "p_smooth": float(row["p_distracted_smooth"]),
            })
    return rows


def scoped_fold_metrics(rows: list[dict], threshold: float,
                        aux: dict[tuple[str, int], tuple[int, int]]) -> dict:
    frame_values, event_values = [], []
    for fold in sorted({row["fold"] for row in rows}):
        fold_rows = [row for row in rows if row["fold"] == fold]
        scores = np.asarray([row["p_smooth"] for row in fold_rows], dtype=np.float64)
        pred = (scores >= threshold).astype(np.int64)
        values = [aux.get((row["session"], row["frame_index"]), (1, 0))
                  for row in fold_rows]
        mask = np.asarray([value[0] for value in values], dtype=bool)
        unobservable = np.asarray([value[1] for value in values], dtype=bool)
        keep = np.where(mask & ~unobservable)[0]
        if not len(keep):
            continue
        y = np.asarray([row["y_distracted"] for row in fold_rows], dtype=np.int64)[keep]
        frame_values.append(frame_metrics(y, pred[keep], scores[keep]))
        event_values.append(scoped_event_metrics(fold_rows, pred, aux, strict=True))
    return {
        "frame": {key: mean_sd([value[key] for value in frame_values])
                  for key in frame_values[0]},
        "event": {key: mean_sd([value[key] for value in event_values])
                  for key in event_values[0]},
        "frame_values": frame_values,
        "event_values": event_values,
    }


def full_fold_metrics(rows: list[dict]) -> dict:
    frame_values, event_values = [], []
    for fold in sorted({row["fold"] for row in rows}):
        fold_rows = [row for row in rows if row["fold"] == fold]
        y = np.asarray([row["y_distracted"] for row in fold_rows], dtype=np.int64)
        scores = np.asarray([row["p_smooth"] for row in fold_rows], dtype=np.float64)
        frame_values.append(frame_report(y, scores, FULL_THRESHOLD))
        event_values.append(event_report(fold_rows, scores, FULL_THRESHOLD))
    return {
        "frame": {key: mean_sd([value[key] for value in frame_values])
                  for key in frame_values[0]},
        "event": {key: mean_sd([value[key] for value in event_values])
                  for key in event_values[0]},
        "frame_values": frame_values,
        "event_values": event_values,
    }


def fmt(pair: tuple[float, float]) -> str:
    mean, sd = pair
    return f"{mean:.3f} ± {sd:.3f}"


def write_table(rows: list[dict]) -> None:
    header = ["Distraction evaluation", "Scored events", "Frame macro-F1",
              "Frame recall", "Frame FPR", "Event recall", "Within 1 s", "FA rate"]
    body = []
    for row in rows:
        body.append([
            row["label"], str(row["events"]),
            fmt(row["frame"]["macro_f1"]), fmt(row["frame"]["recall"]),
            fmt(row["frame"]["fpr"]), fmt(row["event"]["event_recall"]),
            fmt(row["event"]["within_1s"]), fmt(row["event"]["false_alarm_rate"]),
        ])

    with (OUT_DIR / "distraction_scoped_metrics.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["evaluation", "scored_events", "frame_macro_f1_mean",
                         "frame_macro_f1_sd", "frame_recall_mean", "frame_recall_sd",
                         "frame_fpr_mean", "frame_fpr_sd", "event_recall_mean",
                         "event_recall_sd", "within_1s_mean", "within_1s_sd",
                         "fa_rate_mean", "fa_rate_sd"])
        for row in rows:
            writer.writerow([
                row["label"], row["events"],
                *row["frame"]["macro_f1"], *row["frame"]["recall"],
                *row["frame"]["fpr"], *row["event"]["event_recall"],
                *row["event"]["within_1s"], *row["event"]["false_alarm_rate"],
            ])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axis = plt.subplots(figsize=(15.8, 3.6))
    axis.set_axis_off()
    table = axis.table(cellText=body, colLabels=header, cellLoc="center",
                       colWidths=[0.28, 0.10, 0.13, 0.11, 0.09, 0.11, 0.09, 0.09],
                       bbox=[0.0, 0.0, 1.0, 0.84])
    table.auto_set_font_size(False)
    table.set_fontsize(9.4)
    for column in range(len(header)):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
    for row_index in range(1, len(body) + 1):
        for column in range(len(header)):
            cell = table[row_index, column]
            cell.set_facecolor("#eef3fb" if row_index < 3 else "#f2f2f2")
            cell.set_edgecolor("#cfcfcf")
            if column == 0:
                cell.set_text_props(ha="left", fontweight="bold")
    axis.set_title(
        "Distraction — observable-only\n"
        "307/813 events; radio, texting, reach-side, reach-backseat and "
        "mixed events excluded.",
        fontsize=9.2, loc="left", pad=8)
    figure.savefig(OUT_DIR / "distraction_scoped_metrics.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "distraction_scoped_metrics.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)

    lines = [
        "# Scoped distraction result",
        "",
        "**Primary target:** fully observable distraction. Radio, texting, "
        "reach-side and reach-backseat are excluded, as are events containing "
        "them (mixed events). **307 / 813 events** are scored.",
        "",
        "| Evaluation | Scored events | Frame macro-F1 | Frame recall | Frame FPR | Event recall | Within 1 s | FA rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "All rows score the observable-only target: 307/813 events. Radio, "
        "texting, reach-side and reach-backseat are excluded, as are mixed "
        "events containing them.",
    ]
    (OUT_DIR / "distraction_scoped_metrics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def write_confusion(rows: list[dict], threshold: float,
                    aux: dict[tuple[str, int], tuple[int, int]]) -> None:
    truth, prediction = [], []
    for row in rows:
        m_scorable, unobservable = aux.get(
            (row["session"], row["frame_index"]), (1, 0))
        if not m_scorable:
            continue
        if row["y_distracted"] == 1 and unobservable:
            continue
        truth.append(row["y_distracted"])
        prediction.append(int(row["p_smooth"] >= threshold))
    report = multiclass_report(truth, prediction, ["alert", "distracted"])
    matrix = np.asarray(report["confusion_matrix"], dtype=np.int64)
    labels = ["alert", "distracted"]
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float),
                           where=row_sums > 0)

    figure, axis = plt.subplots(figsize=(6.0, 5.0))
    axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(2))
    axis.set_yticks(range(2))
    axis.set_xticklabels(labels, fontsize=9.5)
    axis.set_yticklabels(labels, fontsize=9.5)
    axis.set_xlabel("Predicted", fontsize=9.5)
    axis.set_ylabel("True", fontsize=9.5)
    axis.set_title("Observable-only distraction\n"
                   f"face_linear @{threshold:.2f} · 307/813 events",
                   fontsize=9.5, loc="left")
    for i in range(2):
        for j in range(2):
            value = int(matrix[i, j])
            percent = 100.0 * normalized[i, j]
            color = "white" if normalized[i, j] > 0.55 else "black"
            axis.text(j, i, f"{value}\n{percent:.1f}%", ha="center", va="center",
                      fontsize=9.5, color=color)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    figure.savefig(OUT_DIR / "confusion_distraction_scoped.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "confusion_distraction_scoped.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    aux = load_aux()
    thresholds = load_thresholds()
    face_linear_threshold = float(thresholds[FACE_LINEAR]["global"]["scoped_f1"])
    face_aux_threshold = float(thresholds[FACE_AUX]["global"]["scoped_f1"])

    face_linear = load_variant(FACE_LINEAR)
    reference = load_reference()

    face_linear_metrics = scoped_fold_metrics(face_linear, face_linear_threshold, aux)
    face_aux_metrics = scoped_fold_metrics(reference, face_aux_threshold, aux)

    rows = [
        {"label": f"Observable-only · face_linear @{face_linear_threshold:.2f}",
         "events": 307, **face_linear_metrics},
        {"label": f"Observable-only · face_aux @{face_aux_threshold:.2f}",
         "events": 307, **face_aux_metrics},
    ]

    write_table(rows)
    write_confusion(face_linear, face_linear_threshold, aux)

    (OUT_DIR / "README_scoped.md").write_text(
        "# Final report: observable-only distraction\n\n"
        "The distraction result is the fully observable-only target. Radio, "
        "texting, reach-side and reach-backseat are excluded because the DMD "
        "face camera does not see the hands/object; mixed events containing any "
        "of those actions are also excluded. The scoped denominator is "
        "307 / 813 events.\n\n"
        "Primary table: `distraction_scoped_metrics.png` / `.md`.\n\n"
        "Scoped confusion matrix: `confusion_distraction_scoped.png`.\n",
        encoding="utf-8")

    print("Wrote scoped final-report tables:")
    for path in ("distraction_scoped_metrics.png", "distraction_scoped_metrics.md",
                 "confusion_distraction_scoped.png"):
        print(" ", OUT_DIR / path)


if __name__ == "__main__":
    main()
