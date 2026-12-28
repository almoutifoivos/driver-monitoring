"""PNG/PDF table: final out-of-DMD CNN results vs majority baseline."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "experiments" / "annotated_all"
SUMMARY = OUT_DIR / "realtime" / "summary.csv"
SAMPLES = OUT_DIR / "realtime" / "per_sample.csv"
FOLDS = (1, 2, 3, 4, 5)


def load_summary():
    with SUMMARY.open(encoding="utf-8") as handle:
        return {(row["source"], row["task"]): row for row in csv.DictReader(handle)}


def mean_sd(values):
    import statistics as stats

    return float(stats.mean(values)), float(stats.stdev(values))


def false_positive_rate(samples, task):
    values = []
    for fold in FOLDS:
        subset = samples[(samples["fold"] == fold) & (samples["task"] == task)]
        y = subset["label"].astype(int)
        pred = subset["pred"].astype(int)
        fp = int(((y == 0) & (pred == 1)).sum())
        tn = int(((y == 0) & (pred == 0)).sum())
        values.append(fp / max(fp + tn, 1))
    return mean_sd(values)


def baseline(samples, task):
    labels = samples[(samples["fold"] == 1) & (samples["task"] == task)]["label"]
    prevalence = float(labels.mean())
    majority = max(prevalence, 1.0 - prevalence)
    f1_negative = 2.0 * majority / (1.0 + majority) if majority else 0.0
    return {
        "accuracy": (majority, 0.0),
        "macro_f1": (f1_negative / 2.0, 0.0),
        "fpr": (0.0, 0.0),
        "auc": (0.5, 0.0),
    }


def model(summary, samples, task):
    row = summary[("other_testing", task)]
    fpr = false_positive_rate(samples, task)
    return {
        "accuracy": (float(row["accuracy_mean"]), float(row["accuracy_sd"])),
        "macro_f1": (float(row["macro_f1_mean"]), float(row["macro_f1_sd"])),
        "fpr": fpr,
        "auc": (float(row["auc_mean"]), float(row["auc_sd"])),
    }


def fmt(pair):
    return f"{pair[0]:.3f} ± {pair[1]:.3f}"


def line(label, values):
    return [
        label,
        fmt(values["accuracy"]),
        fmt(values["macro_f1"]),
        fmt(values["fpr"]),
        fmt(values["auc"]),
    ]


def main() -> None:
    summary = load_summary()
    samples = pd.read_csv(SAMPLES)
    rows = [
        line("Eye — CNN", model(summary, samples, "eye")),
        line("Eye — majority baseline", baseline(samples, "eye")),
        line("Mouth — CNN", model(summary, samples, "mouth")),
        line("Mouth — majority baseline", baseline(samples, "mouth")),
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    figure, axis = plt.subplots(figsize=(11.8, 5.4))
    axis.set_axis_off()

    figure.suptitle(
        "Annotated in-car dataset (out-of-DMD) — final CNN results",
        fontsize=17, fontweight="bold", y=0.96,
    )
    figure.text(
        0.5, 0.865,
        "47 held-out videos · 16,842 eye / 16,840 mouth frames · 5 DMD folds · "
        "deployed real-time decision layer",
        ha="center", fontsize=10.2, color="#444444",
    )

    table = axis.table(
        cellText=rows,
        colLabels=["Task", "Accuracy", "Macro-F1", "FPR", "AUC"],
        cellLoc="center",
        colWidths=[0.34, 0.17, 0.17, 0.16, 0.16],
        bbox=[0.04, 0.28, 0.92, 0.46],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11.0)

    for column in range(5):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")

    colors = {1: "#e8f3ea", 2: "#f0f0f0", 3: "#eef3fb", 4: "#f0f0f0"}
    for index in range(1, 5):
        for column in range(5):
            cell = table[index, column]
            cell.set_facecolor(colors[index])
            cell.set_edgecolor("#cfcfcf")
            cell.set_linewidth(0.5)
            if column == 0:
                cell.set_text_props(ha="left", fontweight="bold")
            if column == 4:
                cell.set_text_props(fontweight="bold")
            if index in (2, 4):
                cell.set_text_props(style="italic")

    figure.text(
        0.04, 0.16,
        "Mean ± sample SD across the 5 DMD folds. FPR = false positives / negatives. CNN rows use the deployed real-time layer:\n"
        "trailing 2-sample mean, causal expanding per-session z-score, 30-sample warm-up, DMD fold thresholds. The majority baseline\n"
        "always predicts the majority class (open eyes / no yawn), so its FPR is zero by construction. AUC is threshold-free.",
        ha="left", va="top", fontsize=9.2, color="#555555",
    )

    figure.savefig(OUT_DIR / "annotated_all_final_table.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "annotated_all_final_table.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Wrote {OUT_DIR / 'annotated_all_final_table.png'}")


if __name__ == "__main__":
    main()
