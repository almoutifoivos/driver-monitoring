"""Render the final-model (v2) distraction results table as a PNG.

Only the final multi-crop model is shown. The table is built from the saved
per-fold records of ``decision_rule_test.py``; nothing is recomputed from the
checkpoints and no model artefact is touched.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import statistics as stats
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPERIMENT = Path(__file__).resolve().parents[2] / "experiments" / "distraction_decision_test"
PER_FOLD = EXPERIMENT / "per_fold.csv"
OUTPUT_PNG = EXPERIMENT / "final_model_distraction_table.png"
OUTPUT_PDF = EXPERIMENT / "final_model_distraction_table.pdf"

SPECS = [
    ("none", "official", "Baseline", "baseline"),
    ("z_causal_expanding", "balacc", "Deployable real-time fix", "best"),
]

COLORS = {
    "baseline": "#eeeeee",
    "best": "#d8f0d0",
    "robust": "#eef7e9",
    "upper": "#dce9f7",
    "": "#ffffff",
}


def series(rows, transform, rule, field):
    return [
        float(row[field]) for row in rows
        if row["arm"] == "v2"
        and row["transform"] == transform
        and row["rule"] == rule
    ]


def mean_sd(values):
    return f"{stats.mean(values):.3f} ± {stats.stdev(values):.3f}"


def main() -> None:
    rows = list(csv.DictReader(PER_FOLD.open(encoding="utf-8")))
    baseline_acc = series(rows, "none", "official", "accuracy")
    baseline_f1 = series(rows, "none", "official", "macro_f1")

    header = [
        "Configuration",
        "Accuracy",
        "Macro-F1",
        "FPR",
        "Δ accuracy",
        "Δ macro-F1",
    ]
    body = []
    styles = []
    for transform, rule, label, style in SPECS:
        accuracy = series(rows, transform, rule, "accuracy")
        macro_f1 = series(rows, transform, rule, "macro_f1")
        fpr = series(rows, transform, rule, "fpr")
        delta_acc = stats.mean(accuracy) - stats.mean(baseline_acc)
        delta_f1 = stats.mean(macro_f1) - stats.mean(baseline_f1)
        body.append([
            label,
            mean_sd(accuracy),
            mean_sd(macro_f1),
            mean_sd(fpr),
            f"{delta_acc:+.3f}" if style != "baseline" else "—",
            f"{delta_f1:+.3f}" if style != "baseline" else "—",
        ])
        styles.append(style)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": "none",
    })
    figure, axis = plt.subplots(figsize=(14.2, 4.6))
    axis.set_axis_off()

    table = axis.table(
        cellText=body,
        colLabels=header,
        cellLoc="center",
        colWidths=[0.33, 0.14, 0.14, 0.14, 0.125, 0.125],
        loc="center",
        bbox=[0.01, 0.22, 0.98, 0.55],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)

    for column in range(len(header)):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
        cell.set_linewidth(1.0)

    for row_index, style in enumerate(styles, start=1):
        for column in range(len(header)):
            cell = table[row_index, column]
            cell.set_facecolor(COLORS[style])
            cell.set_edgecolor("#cfcfcf")
            cell.set_linewidth(0.5)
            if column == 0:
                cell.set_text_props(ha="left")
            if style == "best":
                cell.set_text_props(fontweight="bold")
            if style == "upper":
                cell.set_text_props(style="italic")

    figure.suptitle(
        "Final multi-crop CNN (v2) — distraction, driver-level 5-fold CV",
        fontsize=15, fontweight="bold", y=0.965,
    )
    figure.text(
        0.5, 0.855,
        "DMD gaze/distraction set · mean ± sample SD across 5 driver folds (n = 5)",
        ha="center", fontsize=10.5, color="#444444",
    )
    figure.text(
        0.012, 0.115,
        "Baseline = official raw-score + F1-tuned threshold. "
        "Deployable fix = causal expanding per-session z-score (past frames only, 10 s warm-up) "
        "+ balanced-accuracy threshold tuned on inner-validation drivers.\n"
        "FPR = false-positive rate on true alert frames. No future frames or whole-session statistics are used.",
        ha="left", va="top", fontsize=8.4, color="#555555",
    )

    figure.savefig(OUTPUT_PNG, dpi=220, bbox_inches="tight", facecolor="white")
    figure.savefig(OUTPUT_PDF, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Wrote {OUTPUT_PNG}")
    print(f"Wrote {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
