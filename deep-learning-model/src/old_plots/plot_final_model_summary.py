"""Render the final drowsiness + distraction table vs the majority-class baseline."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import json
import statistics as stats
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "whole_frame_multilabel" / "results"
DROWSY_RT_RECORDS = RESULTS / "drowsiness_realtime" / "records.csv"
DROWSY_RT_PRIMARY = "gated_ewma_raw_drowsy_z_yawning_f1_fpr05"
OUT_DIR = ROOT / "experiments" / "face_resolution" / "results"
OUT_PNG = OUT_DIR / "final_model_summary_table.png"
OUT_PDF = OUT_DIR / "final_model_summary_table.pdf"

import sys

sys.path.insert(0, str(ROOT / "src"))
from wfml_baseline import true_state  # noqa: E402
from wfml_config import FOLDS_PATH  # noqa: E402
from wfml_data import load_manifest  # noqa: E402
from wfml_train import primary_rows  # noqa: E402


def macro_f1_binary(y, pred):
    scores = []
    for value in (0, 1):
        tp = sum(1 for a, b in zip(y, pred) if a == value and b == value)
        fp = sum(1 for a, b in zip(y, pred) if a != value and b == value)
        fn = sum(1 for a, b in zip(y, pred) if a == value and b != value)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / 2


def macro_f1_state(y, pred):
    scores = []
    for value in ("alert", "drowsy", "yawning"):
        tp = sum(1 for a, b in zip(y, pred) if a == value and b == value)
        fp = sum(1 for a, b in zip(y, pred) if a != value and b == value)
        fn = sum(1 for a, b in zip(y, pred) if a == value and b != value)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(scores) / 3


def mean_sd(values):
    return stats.mean(values), stats.stdev(values)


def fmt(pair):
    return f"{pair[0]:.3f} ± {pair[1]:.3f}"


def majority_baseline():
    rows = load_manifest()
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    state_acc, state_f1, dist_acc, dist_f1 = [], [], [], []
    for fold in sorted(folds["folds"], key=int):
        info = folds["folds"][fold]
        train_drivers = sorted(
            set(folds["drivers"]) - set(info["test_drivers"]) - set(info["inner_val_drivers"])
        )
        train = primary_rows(rows, train_drivers)
        test = primary_rows(rows, info["test_drivers"])

        train_states = [true_state(rows[i]) for i in train if true_state(rows[i])]
        test_states = [true_state(rows[i]) for i in test if true_state(rows[i])]
        state_majority = Counter(train_states).most_common(1)[0][0]
        state_pred = [state_majority] * len(test_states)
        state_acc.append(sum(a == b for a, b in zip(test_states, state_pred)) / len(test_states))
        state_f1.append(macro_f1_state(test_states, state_pred))

        train_y = [rows[i]["y_distracted"] for i in train if rows[i]["m_distracted"]]
        test_y = [rows[i]["y_distracted"] for i in test if rows[i]["m_distracted"]]
        dist_majority = 1 if sum(train_y) / len(train_y) >= 0.5 else 0
        dist_pred = [dist_majority] * len(test_y)
        dist_acc.append(sum(a == b for a, b in zip(test_y, dist_pred)) / len(test_y))
        dist_f1.append(macro_f1_binary(test_y, dist_pred))
    return mean_sd(state_acc), mean_sd(state_f1), mean_sd(dist_acc), mean_sd(dist_f1)


def drowsiness():
    rows = [
        row for row in csv.DictReader((RESULTS / "predictions_v2.csv").open(encoding="utf-8"))
        if row["task"] == "state"
        and row["state_true"] in ("alert", "drowsy", "yawning")
    ]
    accuracy, f1, fpr = [], [], []
    for fold in sorted({row["fold"] for row in rows}, key=int):
        subset = [row for row in rows if row["fold"] == fold]
        truth = [row["state_true"] for row in subset]
        prediction = [row["state_pred"] for row in subset]
        accuracy.append(sum(a == b for a, b in zip(truth, prediction)) / len(truth))
        f1.append(macro_f1_state(truth, prediction))
        true_alert = [value for value in truth if value == "alert"]
        false_alarm = sum(1 for a, b in zip(truth, prediction) if a == "alert" and b != "alert")
        fpr.append(false_alarm / max(len(true_alert), 1))
    return mean_sd(accuracy), mean_sd(f1), mean_sd(fpr)


def drowsiness_realtime():
    """Out-of-fold real-time decision layer (raw drowsy + causal z yawn, F1/FPR<=0.05)."""
    if not DROWSY_RT_RECORDS.is_file():
        return None
    rows = [
        row for row in csv.DictReader(DROWSY_RT_RECORDS.open(encoding="utf-8"))
        if row["protocol"] == DROWSY_RT_PRIMARY
        and row["state_true"] in ("alert", "drowsy", "yawning")
    ]
    if not rows:
        return None
    accuracy, f1, fpr = [], [], []
    for fold in sorted({row["fold"] for row in rows}, key=int):
        subset = [row for row in rows if row["fold"] == fold]
        truth = [row["state_true"] for row in subset]
        prediction = [row["state_pred"] for row in subset]
        accuracy.append(sum(a == b for a, b in zip(truth, prediction)) / len(truth))
        f1.append(macro_f1_state(truth, prediction))
        false_alarm = sum(1 for a, b in zip(truth, prediction) if a == "alert" and b != "alert")
        true_alert = sum(1 for value in truth if value == "alert")
        fpr.append(false_alarm / max(true_alert, 1))
    return mean_sd(accuracy), mean_sd(f1), mean_sd(fpr), len(rows)


def distraction():
    rows = [
        row for row in csv.DictReader((RESULTS / "predictions_face_aux.csv").open(encoding="utf-8"))
        if row["task"] == "distraction" and row["m_distracted"] == "1"
    ]
    accuracy, f1, fpr = [], [], []
    for fold in sorted({row["fold"] for row in rows}, key=int):
        subset = [row for row in rows if row["fold"] == fold]
        truth = [int(row["y_distracted"]) for row in subset]
        prediction = [1 if float(row["p_distracted_smooth"]) >= 0.5 else 0 for row in subset]
        accuracy.append(sum(a == b for a, b in zip(truth, prediction)) / len(truth))
        f1.append(macro_f1_binary(truth, prediction))
        true_alert = sum(1 for value in truth if value == 0)
        false_alarm = sum(1 for a, b in zip(truth, prediction) if a == 0 and b == 1)
        fpr.append(false_alarm / max(true_alert, 1))
    return mean_sd(accuracy), mean_sd(f1), mean_sd(fpr)


def main() -> None:
    maj_d_acc, maj_d_f1, maj_x_acc, maj_x_f1 = majority_baseline()
    drowsy_acc, drowsy_f1, drowsy_fpr = drowsiness()
    realtime = drowsiness_realtime()
    face_acc, face_f1, face_fpr = distraction()

    header = [
        "Task",
        "Model",
        "Accuracy",
        "Macro-F1",
        "FPR",
        "Δ macro-F1",
    ]
    body = [
        ["Drowsiness (3-class)", "CNN (offline, raw)",
         fmt(drowsy_acc), fmt(drowsy_f1), fmt(drowsy_fpr),
         f"{drowsy_f1[0] - maj_d_f1[0]:+.3f}"],
    ]
    if realtime is not None:
        rt_acc, rt_f1, rt_fpr, _ = realtime
        body.append(
            ["Drowsiness (3-class)", "CNN (real-time layer)",
             fmt(rt_acc), fmt(rt_f1), fmt(rt_fpr),
             f"{rt_f1[0] - maj_d_f1[0]:+.3f}"])
    body += [
        ["Drowsiness (3-class)", "Majority baseline",
         fmt(maj_d_acc), fmt(maj_d_f1), "0.000", "—"],
        ["Distraction (binary)", "CNN (deployed)",
         fmt(face_acc), fmt(face_f1), fmt(face_fpr),
         f"{face_f1[0] - maj_x_f1[0]:+.3f}"],
        ["Distraction (binary)", "Majority baseline",
         fmt(maj_x_acc), fmt(maj_x_f1), "1.000", "—"],
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
    figure, axis = plt.subplots(figsize=(15.6, 7.0))
    axis.set_axis_off()
    table = axis.table(
        cellText=body,
        colLabels=header,
        cellLoc="center",
        colWidths=[0.18, 0.20, 0.16, 0.16, 0.15, 0.15],
        loc="center",
        bbox=[0.01, 0.26, 0.98, 0.60],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.4)
    for column in range(len(header)):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
        cell.set_linewidth(1.0)
    row_colors = ("#eef3fb", "#d8f0d0", "#f4f4f4", "#eef3fb", "#f4f4f4")
    bold_rows = (1, 2, 4) if realtime is not None else (1, 3)
    for row_index, color in enumerate(row_colors, start=1):
        for column in range(len(header)):
            cell = table[row_index, column]
            cell.set_facecolor(color)
            cell.set_edgecolor("#cfcfcf")
            cell.set_linewidth(0.5)
            if column in (0, 1):
                cell.set_text_props(ha="left")
            if row_index in bold_rows:
                cell.set_text_props(fontweight="bold")

    figure.suptitle(
        "Final model vs majority-class baseline — driver-level 5-fold CV",
        fontsize=15, fontweight="bold", y=0.965,
    )
    figure.text(
        0.5, 0.855,
        "Model rows = CNN variants · baseline rows = always predict the most frequent "
        "training class (alert for drowsiness, distracted for distraction)",
        ha="center", fontsize=10.2, color="#444444",
    )
    figure.text(
        0.012, 0.155,
        "Mean ± sample SD across the 5 driver folds (n = 5). "
        "Majority baseline: always alert for drowsiness (alert false-alarm rate 0), "
        "always distracted for distraction (FPR 1.000).\n"
        "Drowsiness FPR = alert false-alarm rate (3-class task; binary FPR is not defined). "
        "The offline row keeps the official raw protocol; the real-time row uses only past frames: "
        "trailing smoothing, raw smoothed drowsy probability with an inner-validation F1/FPR<=0.05 "
        "threshold (yawning keeps the causal expanding per-session z-score).",
        ha="left", va="top", fontsize=8.5, color="#555555",
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT_PNG, dpi=220, bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_PDF, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Wrote {OUT_PNG}")
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
