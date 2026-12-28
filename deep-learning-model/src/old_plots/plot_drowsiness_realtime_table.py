"""Render the drowsiness real-time results table (CNN vs majority baseline) as PNG/PDF."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import json
import statistics as stats
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "whole_frame_multilabel" / "results"
RT_DIR = RESULTS / "drowsiness_realtime"
PER_FOLD = RT_DIR / "per_fold.csv"
OUTPUT_PNG = RT_DIR / "drowsiness_realtime_table.png"
OUTPUT_PDF = RT_DIR / "drowsiness_realtime_table.pdf"

sys.path.insert(0, str(ROOT / "src"))
from wfml_baseline import true_state  # noqa: E402
from wfml_config import FOLDS_PATH  # noqa: E402
from wfml_data import load_manifest  # noqa: E402
from wfml_train import primary_rows  # noqa: E402

PRIMARY = "gated_ewma_raw_drowsy_z_yawning_f1_fpr05"
STATE_CLASSES = ("alert", "drowsy", "yawning")


def macro_f1_state(truth, prediction) -> float:
    scores = []
    for value in STATE_CLASSES:
        tp = sum(1 for a, b in zip(truth, prediction) if a == value and b == value)
        fp = sum(1 for a, b in zip(truth, prediction) if a != value and b == value)
        fn = sum(1 for a, b in zip(truth, prediction) if a == value and b != value)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall)
                      if precision + recall else 0.0)
    return sum(scores) / len(scores)


def mean_sd(values) -> str:
    return f"{stats.mean(values):.3f} ± {stats.stdev(values):.3f}"


def cnn_series() -> tuple[list[float], list[float], list[float]]:
    rows = [row for row in csv.DictReader(PER_FOLD.open(encoding="utf-8"))
            if row["protocol"] == PRIMARY]
    rows.sort(key=lambda row: int(row["fold"]))
    return ([float(row["accuracy"]) for row in rows],
            [float(row["macro_f1"]) for row in rows],
            [float(row["fpr_any"]) for row in rows])


def majority_series() -> tuple[list[float], list[float], list[float]]:
    rows = load_manifest()
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    accuracy, macro_f1, fpr = [], [], []
    for fold in sorted(folds["folds"], key=int):
        info = folds["folds"][fold]
        train_drivers = sorted(
            set(folds["drivers"]) - set(info["test_drivers"])
            - set(info["inner_val_drivers"]))
        train = [true_state(rows[i]) for i in primary_rows(rows, train_drivers)
                 if true_state(rows[i])]
        test = [true_state(rows[i]) for i in primary_rows(rows, info["test_drivers"])
                if true_state(rows[i])]
        counts = {name: train.count(name) for name in STATE_CLASSES}
        majority = max(counts, key=counts.get)
        prediction = [majority] * len(test)
        accuracy.append(sum(a == b for a, b in zip(test, prediction)) / len(test))
        macro_f1.append(macro_f1_state(test, prediction))
        true_alert = sum(1 for value in test if value == "alert")
        false_alarm = sum(1 for a, b in zip(test, prediction)
                          if a == "alert" and b != "alert")
        fpr.append(false_alarm / max(true_alert, 1))
    return accuracy, macro_f1, fpr


def main() -> None:
    cnn = cnn_series()
    majority = majority_series()

    header = ["Model", "Accuracy", "Macro-F1", "FPR"]
    body = [
        ["CNN (multi-crop, real-time)",
         mean_sd(cnn[0]), mean_sd(cnn[1]), mean_sd(cnn[2])],
        ["Majority baseline (always alert)",
         mean_sd(majority[0]), mean_sd(majority[1]), mean_sd(majority[2])],
    ]
    colors = ("#d8f0d0", "#f4f4f4")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
    figure, axis = plt.subplots(figsize=(12.6, 4.2))
    axis.set_axis_off()
    table = axis.table(
        cellText=body,
        colLabels=header,
        cellLoc="center",
        colWidths=[0.40, 0.20, 0.20, 0.20],
        loc="center",
        bbox=[0.01, 0.24, 0.98, 0.52],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.0)
    for column in range(len(header)):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
        cell.set_linewidth(1.0)
    for row_index, color in enumerate(colors, start=1):
        for column in range(len(header)):
            cell = table[row_index, column]
            cell.set_facecolor(color)
            cell.set_edgecolor("#cfcfcf")
            cell.set_linewidth(0.5)
            if column == 0:
                cell.set_text_props(ha="left")
            if row_index == 1:
                cell.set_text_props(fontweight="bold")

    figure.suptitle(
        "Drowsiness detection — CNN vs majority baseline",
        fontsize=15, fontweight="bold", y=0.965,
    )
    figure.text(
        0.5, 0.845,
        "Driver-level 5-fold CV · mean ± sample SD across the 5 folds (n = 5)",
        ha="center", fontsize=10.2, color="#444444",
    )
    figure.text(
        0.012, 0.115,
        "CNN = V2 multi-crop real-time decision layer: trailing smoothed raw drowsy score "
        ">= 1.05x inner F1/FPR<=0.05 cutoff AND causal EWMA z>=0.75; yawning keeps causal z.\n"
        "FPR = alert false-alarm rate (P(pred ≠ alert | true alert)); the always-alert baseline has FPR 0.",
        ha="left", va="top", fontsize=8.4, color="#555555",
    )

    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PNG, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Wrote {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
