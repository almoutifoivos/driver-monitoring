"""Final-report-style table and confusion matrix for the crop-fusion result.

Renders the same kind of artifacts as
``outputs/final_report/distraction_scoped_metrics.*`` and
``outputs/final_report/confusion_distraction_scoped.*``, but for the new
observable-only crop-fusion experiment:

    F0_face_linear    linear face baseline (B2 reproduction)
    F4_late_avg       equal late fusion of face/eye/mouth heads
    F6_gated          gated fusion (the fully-qualified winner)

All rows use the seed-42 global inner-selected ``scoped_f1`` threshold, the
scoped 307/813 event target, and mean +/- sample SD across the five outer folds.
The confusion matrix is written for F6_gated.

Outputs (repo root ``outputs/final_report/multicrop_gaze/``):
    distraction_multicrop_metrics.png / .pdf / .csv / .md
    confusion_distraction_multicrop_f6.png / .pdf
    confusion_distraction_multicrop_f6_event.png / .pdf
    README.md

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\old_plots\\plot_multicrop_final_report.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from distraction_improve import mean_sd
from distraction_observable_eval import frame_metrics, scoped_event_metrics
from wfml_config import RESULTS_DIR
from wfml_metrics import multiclass_report

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT.parent / "outputs" / "final_report" / "multicrop_gaze"
FUSION_DIR = RESULTS_DIR / "distraction_diagnosis" / "fusion"
PREDICTIONS = FUSION_DIR / "predictions.csv"
THRESHOLDS = FUSION_DIR / "thresholds.json"
SEED = 42
SCORED_EVENTS = 307

VARIANTS = (
    ("F0_face_linear", "F0 face linear", "#eef3fb"),
    ("F4_late_avg", "F4 late fusion", "#eef3fb"),
    ("F6_gated", "F6 gated fusion", "#d8f0d0"),
)
CONFUSION_VARIANT = "F6_gated"
CONFUSION_LABEL = "F6 gated fusion"


def load_variant(name: str) -> list[dict]:
    rows = []
    with PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] != name or row["split"] != "test":
                continue
            if int(row["seed"]) != SEED:
                continue
            rows.append({
                "fold": int(row["fold"]),
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "m_scorable": int(row["m_scorable"]),
                "y_unobservable": int(row["y_unobservable"]),
                "p_smooth": float(row["p_smooth"]),
            })
    if not rows:
        raise SystemExit(f"no test rows for {name} seed {SEED} in {PREDICTIONS}")
    return rows


def load_thresholds() -> dict:
    doc = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    return {
        name: float(doc[name][str(SEED)]["global"]["scoped_f1"])
        for name, _, _ in VARIANTS
    }


def scorable_lookup(rows: list[dict]) -> dict[tuple[str, int], tuple[int, int]]:
    return {
        (row["session"], row["frame_index"]): (
            row["m_scorable"], row["y_unobservable"])
        for row in rows
    }


def scoped_fold_metrics(
    rows: list[dict],
    threshold: float,
    scorable: dict[tuple[str, int], tuple[int, int]],
) -> dict:
    frame_values, event_values = [], []
    for fold in sorted({row["fold"] for row in rows}):
        fold_rows = [row for row in rows if row["fold"] == fold]
        scores = np.asarray([row["p_smooth"] for row in fold_rows], dtype=np.float64)
        pred = (scores >= threshold).astype(np.int64)
        values = [scorable.get((row["session"], row["frame_index"]), (1, 0))
                  for row in fold_rows]
        mask = np.asarray([value[0] for value in values], dtype=bool)
        unobservable = np.asarray([value[1] for value in values], dtype=bool)
        keep = np.where(mask & ~unobservable)[0]
        if not len(keep):
            continue
        y = np.asarray([row["y_distracted"] for row in fold_rows],
                       dtype=np.int64)[keep]
        frame_values.append(frame_metrics(y, pred[keep], scores[keep]))
        event_values.append(
            scoped_event_metrics(fold_rows, pred, scorable, strict=True))
    return {
        "frame": {key: mean_sd([value[key] for value in frame_values])
                  for key in frame_values[0]},
        "event": {key: mean_sd([value[key] for value in event_values])
                  for key in event_values[0]},
    }


def fmt(pair: tuple[float, float]) -> str:
    mean, sd = pair
    return f"{mean:.3f} ± {sd:.3f}"


def write_table(rows: list[dict], thresholds: dict[str, float]) -> None:
    header = ["Distraction evaluation", "Scored events", "Frame macro-F1",
              "Frame recall", "Frame FPR", "Event recall", "Within 1 s", "FA rate"]
    body = []
    for variant, label, _ in VARIANTS:
        metrics = rows[variant]
        body.append([
            f"Observable-only · {label} @{thresholds[variant]:.2f}",
            str(SCORED_EVENTS),
            fmt(metrics["frame"]["macro_f1"]),
            fmt(metrics["frame"]["recall"]),
            fmt(metrics["frame"]["fpr"]),
            fmt(metrics["event"]["event_recall"]),
            fmt(metrics["event"]["within_1s"]),
            fmt(metrics["event"]["false_alarm_rate"]),
        ])

    with (OUT_DIR / "distraction_multicrop_metrics.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["evaluation", "scored_events", "frame_macro_f1_mean",
                         "frame_macro_f1_sd", "frame_recall_mean", "frame_recall_sd",
                         "frame_fpr_mean", "frame_fpr_sd", "event_recall_mean",
                         "event_recall_sd", "within_1s_mean", "within_1s_sd",
                         "fa_rate_mean", "fa_rate_sd"])
        for variant, label, _ in VARIANTS:
            metrics = rows[variant]
            writer.writerow([
                f"Observable-only · {label} @{thresholds[variant]:.2f}",
                SCORED_EVENTS,
                *metrics["frame"]["macro_f1"], *metrics["frame"]["recall"],
                *metrics["frame"]["fpr"], *metrics["event"]["event_recall"],
                *metrics["event"]["within_1s"],
                *metrics["event"]["false_alarm_rate"],
            ])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axis = plt.subplots(figsize=(16.0, 4.2))
    axis.set_axis_off()
    table = axis.table(
        cellText=body, colLabels=header, cellLoc="center",
        colWidths=[0.30, 0.10, 0.13, 0.11, 0.09, 0.11, 0.09, 0.09],
        bbox=[0.0, 0.08, 1.0, 0.78])
    table.auto_set_font_size(False)
    table.set_fontsize(9.4)
    for column in range(len(header)):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
    for row_index, (_, _, color) in enumerate(VARIANTS, start=1):
        for column in range(len(header)):
            cell = table[row_index, column]
            cell.set_facecolor(color)
            cell.set_edgecolor("#cfcfcf")
            if column == 0:
                cell.set_text_props(ha="left", fontweight="bold")
    axis.set_title(
        "Distraction — observable-only\n"
        "Crop-fusion variants; 307/813 events; radio, texting, reach-side, "
        "reach-backseat and mixed events excluded.",
        fontsize=9.2, loc="left", pad=8)
    figure.text(
        0.0, -0.02,
        "F4 = strongest matched-FA variant but frame macro-F1 delta ≈ -0.022; "
        "F6 = fully-qualified winner.  Seed 42, global inner scoped_f1 thresholds.",
        ha="left", va="top", fontsize=8.2, color="#555555")
    figure.savefig(OUT_DIR / "distraction_multicrop_metrics.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "distraction_multicrop_metrics.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)

    lines = [
        "# Scoped distraction result — crop fusion",
        "",
        "**Primary target:** fully observable distraction. Radio, texting, "
        "reach-side and reach-backseat are excluded, as are events containing "
        "them (mixed events). **307 / 813 events** are scored.",
        "",
        "| Evaluation | Scored events | Frame macro-F1 | Frame recall | Frame FPR | "
        "Event recall | Within 1 s | FA rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "Seed 42, global inner-selected `scoped_f1` threshold per variant, "
        "mean ± sample SD across the five outer folds.  F4 has the strongest "
        "matched-FA result but a frame-F1 cost of about -0.022; F6 is the "
        "fully-qualified fusion winner.  The F6 multi-seed (42–46) matched-FA "
        "delta at 18% FA is +0.074 [0.026, 0.132].",
    ]
    (OUT_DIR / "distraction_multicrop_metrics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def write_confusion(
    rows: list[dict],
    threshold: float,
    scorable: dict[tuple[str, int], tuple[int, int]],
) -> None:
    truth, prediction = [], []
    for row in rows:
        m_scorable, unobservable = scorable.get(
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
    normalized = np.divide(matrix, row_sums,
                           out=np.zeros_like(matrix, dtype=float),
                           where=row_sums > 0)

    figure, axis = plt.subplots(figsize=(6.0, 5.0))
    axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(2))
    axis.set_yticks(range(2))
    axis.set_xticklabels(labels, fontsize=9.5)
    axis.set_yticklabels(labels, fontsize=9.5)
    axis.set_xlabel("Predicted", fontsize=9.5)
    axis.set_ylabel("True", fontsize=9.5)
    axis.set_title(
        "Observable-only distraction — gated crop fusion\n"
        f"{CONFUSION_LABEL} @{threshold:.2f} · 307/813 events",
        fontsize=9.5, loc="left")
    for i in range(2):
        for j in range(2):
            value = int(matrix[i, j])
            percent = 100.0 * normalized[i, j]
            color = "white" if normalized[i, j] > 0.55 else "black"
            axis.text(j, i, f"{value}\n{percent:.1f}%", ha="center",
                      va="center", fontsize=9.5, color=color)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    figure.savefig(OUT_DIR / "confusion_distraction_multicrop_f6.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "confusion_distraction_multicrop_f6.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)


def event_confusion_counts(
    rows: list[dict],
    threshold: float,
    scorable: dict[tuple[str, int], tuple[int, int]],
) -> dict:
    detected = events = false_alarms = episodes = 0
    for fold in sorted({row["fold"] for row in rows}):
        fold_rows = sorted(
            [row for row in rows if row["fold"] == fold],
            key=lambda row: (row["session"], row["frame_index"]))
        scores = np.asarray([row["p_smooth"] for row in fold_rows],
                            dtype=np.float64)
        prediction = (scores >= threshold).astype(np.int64)
        report = scoped_event_metrics(fold_rows, prediction, scorable,
                                      strict=True)
        detected += int(report["detected"])
        events += int(report["events"])
        false_alarms += int(report["false_alarms"])
        episodes += int(report["episodes"])
    return {"detected": detected, "events": events,
            "false_alarms": false_alarms, "episodes": episodes}


def write_event_confusion(counts: dict, threshold: float) -> None:
    values = np.asarray([
        [counts["detected"], counts["events"] - counts["detected"]],
        [counts["false_alarms"], counts["episodes"] - counts["false_alarms"]],
    ], dtype=float)
    totals = values.sum(axis=1, keepdims=True)
    normalized = np.divide(values, totals, out=np.zeros_like(values),
                           where=totals > 0)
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
    axis.set_title(
        "Observable-only distraction — event level\n"
        f"{CONFUSION_LABEL} @{threshold:.2f} · "
        f"{counts['events']} events / {counts['episodes']} alert episodes",
        fontsize=9.5, loc="left")
    for row in range(2):
        for column in range(2):
            color = "white" if normalized[row, column] > 0.55 else "black"
            axis.text(
                column, row,
                f"{int(values[row, column])}\n"
                f"{100.0 * normalized[row, column]:.1f}%",
                ha="center", va="center", fontsize=9.5, color=color)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    figure.savefig(
        OUT_DIR / "confusion_distraction_multicrop_f6_event.png", dpi=220,
        bbox_inches="tight", facecolor="white")
    figure.savefig(
        OUT_DIR / "confusion_distraction_multicrop_f6_event.pdf",
        bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    thresholds = load_thresholds()
    loaded = {name: load_variant(name) for name, _, _ in VARIANTS}
    first_rows = loaded[VARIANTS[0][0]]
    scorable = scorable_lookup(first_rows)
    metrics = {
        name: scoped_fold_metrics(loaded[name], thresholds[name], scorable)
        for name, _, _ in VARIANTS
    }

    write_table(metrics, thresholds)
    write_confusion(loaded[CONFUSION_VARIANT], thresholds[CONFUSION_VARIANT],
                    scorable)
    event_counts = event_confusion_counts(
        loaded[CONFUSION_VARIANT], thresholds[CONFUSION_VARIANT], scorable)
    write_event_confusion(event_counts, thresholds[CONFUSION_VARIANT])

    (OUT_DIR / "README.md").write_text(
        "# Final-report-style crop-fusion artifacts\n\n"
        "Same table/confusion-matrix conventions as `outputs/final_report/`.\n\n"
        "| File | Contents |\n|---|---|\n"
        "| `distraction_multicrop_metrics.png` / `.pdf` / `.md` / `.csv` | "
        "Observable-only table for F0/F4/F6 at seed-42 global inner "
        "`scoped_f1` thresholds. |\n"
        "| `confusion_distraction_multicrop_f6.png` / `.pdf` | "
        "Observable-only frame-level confusion matrix for F6_gated. |\n"
        "| `confusion_distraction_multicrop_f6_event.png` / `.pdf` | "
        "Observable-only event-level confusion matrix for F6_gated "
        "(distracted events vs alert episodes). |\n\n"
        "Scored denominator: 307/813 events.  F4 is the strongest matched-FA "
        "variant but has a frame macro-F1 cost of about -0.022; F6 is the "
        "fully-qualified fusion winner.  F6 multi-seed (42–46) matched-FA delta "
        "at 18% FA is +0.074 [0.026, 0.132].\n\n"
        "F6 event-level matrix (pooled out-of-fold): 253/307 distracted events "
        "detected (82.4%), 306/751 alert episodes with a false alarm (40.7%).  "
        "The table's per-fold mean rates are 0.825 and 0.396; the matrix pools "
        "counts, as in the existing final report.\n",
        encoding="utf-8")

    print("Wrote crop-fusion final-report artifacts:")
    for name in ("distraction_multicrop_metrics.png",
                 "distraction_multicrop_metrics.pdf",
                 "distraction_multicrop_metrics.md",
                 "distraction_multicrop_metrics.csv",
                 "confusion_distraction_multicrop_f6.png",
                 "confusion_distraction_multicrop_f6.pdf",
                 "confusion_distraction_multicrop_f6_event.png",
                 "confusion_distraction_multicrop_f6_event.pdf"):
        print(" ", OUT_DIR / name)


if __name__ == "__main__":
    main()
