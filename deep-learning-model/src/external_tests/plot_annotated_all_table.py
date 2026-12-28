"""PNG/PDF table: total frame-level results on all annotated frames."""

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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "experiments" / "annotated_all"
SUMMARY = OUT_DIR / "summary.csv"
PER_FRAME = OUT_DIR / "per_frame.csv"


def fmt(mean: float, sd: float) -> str:
    return f"{mean:.3f} ± {sd:.3f}"


def main() -> None:
    summary = {
        (row["source"], row["task"]): row
        for row in csv.DictReader(SUMMARY.open(encoding="utf-8"))
    }
    frames = [
        row for row in csv.DictReader(PER_FRAME.open(encoding="utf-8"))
        if row["fold"] == "1"
    ]

    def baseline(label_field, pred_field):
        y = [
            int(row[label_field]) for row in frames
            if row[label_field] not in ("", "None") and int(row[pred_field]) >= 0
        ]
        n = len(y)
        positives = sum(y)
        majority = max(positives, n - positives) / max(n, 1)
        f1_negative = 2 * majority / (1 + majority) if majority else 0.0
        return {
            "accuracy": (majority, 0.0),
            "macro_f1": (f1_negative / 2.0, 0.0),
            "f1": (0.0, 0.0),
            "precision": (0.0, 0.0),
            "recall": (0.0, 0.0),
            "auc": (0.5, 0.0),
        }

    def model(task):
        row = summary[("all", task)]
        return {
            key: (float(row[f"{key}_mean"]), float(row[f"{key}_sd"]))
            for key in ("accuracy", "macro_f1", "f1", "precision", "recall", "auc")
        }

    def line(label, values):
        return [
            label,
            fmt(*values["accuracy"]),
            fmt(*values["macro_f1"]),
            fmt(*values["f1"]),
            fmt(*values["precision"]),
            fmt(*values["recall"]),
            fmt(*values["auc"]),
        ]

    rows = [
        line("Eye — model", model("eye_full")),
        line("Eye — majority baseline", baseline("eye_label", "pred_full_eye")),
        line("Mouth — model", model("mouth_full")),
        line("Mouth — majority baseline", baseline("mouth_label", "pred_full_mouth")),
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    figure, axis = plt.subplots(figsize=(14.2, 5.8))
    axis.set_axis_off()

    figure.suptitle(
        "Annotated in-car dataset — frame-level ablation (fallback z)",
        fontsize=17, fontweight="bold", y=0.96,
    )
    figure.text(
        0.5, 0.855,
        "All annotated frames: 17,516 eye / 17,506 mouth · 5 DMD folds · "
        "no target training or threshold tuning",
        ha="center", fontsize=10.2, color="#444444",
    )

    table = axis.table(
        cellText=rows,
        colLabels=["Task", "Accuracy", "Macro-F1", "F1 (positive)", "Precision", "Recall", "AUC"],
        cellLoc="center",
        colWidths=[0.24, 0.13, 0.13, 0.13, 0.13, 0.13, 0.12],
        bbox=[0.03, 0.27, 0.94, 0.48],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)

    for column in range(7):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
        cell.set_linewidth(1.0)

    for index in range(1, 5):
        for column in range(7):
            cell = table[index, column]
            if index == 1:
                color = "#e8f3ea"
            elif index == 2:
                color = "#f0f0f0"
            elif index == 3:
                color = "#eef3fb"
            else:
                color = "#f0f0f0"
            cell.set_facecolor(color)
            cell.set_edgecolor("#cfcfcf")
            cell.set_linewidth(0.5)
            if column == 0:
                cell.set_text_props(ha="left", fontweight="bold")
            if column == 6:
                cell.set_text_props(fontweight="bold")
            if index in (2, 4):
                cell.set_text_props(style="italic")

    figure.text(
        0.03, 0.14,
        "Frame-level fallback-z ablation; not the deployed real-time system. See annotated_all_final_table.png for the CNN results.\n"
        "Mean ± sample SD across the 5 DMD folds. Majority baseline = always open eyes (eye) "
        "or always no-yawn (mouth).\n"
        "Eye accuracy is below the majority baseline (0.818 vs 0.865), but eye macro-F1 (0.663 vs 0.464) "
        "and AUC (0.823) are above chance.\n"
        "Mouth AUC is 0.851, but the DMD threshold is badly calibrated (precision 0.22, recall 0.79).",
        ha="left", va="top", fontsize=9.0, color="#555555",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT_DIR / "annotated_all_table.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "annotated_all_table.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Wrote {OUT_DIR / 'annotated_all_table.png'}")
    print(f"Wrote {OUT_DIR / 'annotated_all_table.pdf'}")


if __name__ == "__main__":
    main()
