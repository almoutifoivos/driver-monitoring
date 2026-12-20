"""Build the final report bundle: metrics table + confusion matrices.

Outputs (repo root ``outputs/final_report/``):

* ``metrics_table.csv`` / ``.png`` / ``.pdf`` -- deployed model vs majority baseline
* ``confusion_drowsiness.png`` / ``.pdf``    -- baseline vs deployed (3 classes)
* ``confusion_distraction.png`` / ``.pdf``   -- baseline vs deployed (binary)
* ``confusion_matrices.png`` / ``.pdf``      -- 2x2 combined figure
* ``README.md``

Sources (read-only):
* Drowsiness deployed rule: ``results/drowsiness_realtime/records.csv`` with the
  pre-declared primary protocol ``gated_ewma_raw_drowsy_z_yawning_f1_fpr05``.
* Distraction deployed rule: ``results/predictions_face_aux.csv`` at a fixed 0.5
  threshold on ``p_distracted_smooth`` (the single face-crop branch).
* Majority baseline: most frequent *training* class of each fold (alert for
  drowsiness, distracted for distraction), applied to the same outer-test rows.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\plot_final_report_bundle.py
"""

from __future__ import annotations

import csv
import json
import statistics as stats
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from wfml_baseline import true_state  # noqa: E402
from wfml_config import FOLDS_PATH  # noqa: E402
from wfml_data import load_manifest  # noqa: E402
from wfml_metrics import multiclass_report  # noqa: E402
from wfml_train import primary_rows  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
RESULTS = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
OUT_DIR = REPO_ROOT / "outputs" / "final_report"

DROWSY_PROTOCOL = "gated_ewma_raw_drowsy_z_yawning_f1_fpr05"
DISTRACTION_THRESHOLD = 0.5

STATE_CLASSES = ("alert", "drowsy", "yawning")
DISTRACTION_CLASSES = ("alert", "distracted")

TABLE_HEADER = (
    "Task",
    "Metric",
    "Deployed model\n(mean \u00b1 SD)",
    "Majority baseline\n(mean \u00b1 SD)",
    "\u0394 (model \u2212 baseline)",
)

ACCENT_MODEL = "#2f7d4f"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _metrics(records: list[tuple[int, int, int]], labels: tuple[str, ...]) -> dict:
    report = multiclass_report(
        [record[1] for record in records],
        [record[2] for record in records],
        labels,
    )
    return report


def _by_fold(records: list[tuple[int, int, int]], labels: tuple[str, ...]) -> tuple[list[float], list[float]]:
    accuracy, macro_f1 = [], []
    for fold in sorted({record[0] for record in records}):
        subset = [record for record in records if record[0] == fold]
        report = _metrics(subset, labels)
        accuracy.append(float(report["accuracy"]))
        macro_f1.append(float(report["macro_f1"]))
    return accuracy, macro_f1


def _mean_sd(values: list[float]) -> tuple[float, float]:
    return stats.mean(values), stats.stdev(values)


def _fmt(pair: tuple[float, float]) -> str:
    return f"{pair[0]:.3f} ± {pair[1]:.3f}"


# ---------------------------------------------------------------------------
# Fold majority baseline
# ---------------------------------------------------------------------------

def _fold_majorities() -> tuple[dict[int, str], dict[int, int]]:
    rows = load_manifest()
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    state_majority: dict[int, str] = {}
    distraction_majority: dict[int, int] = {}

    for fold_key, info in folds["folds"].items():
        fold = int(fold_key)
        train_drivers = sorted(
            set(folds["drivers"]) - set(info["test_drivers"]) - set(info["inner_val_drivers"])
        )
        train = primary_rows(rows, train_drivers)

        states = [true_state(rows[index]) for index in train if true_state(rows[index])]
        state_majority[fold] = Counter(states).most_common(1)[0][0]

        targets = [rows[index]["y_distracted"] for index in train if rows[index]["m_distracted"]]
        distraction_majority[fold] = 1 if sum(targets) / len(targets) >= 0.5 else 0

    return state_majority, distraction_majority


# ---------------------------------------------------------------------------
# Record builders
# ---------------------------------------------------------------------------

def drowsiness_records() -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    state_majority, _ = _fold_majorities()
    with (RESULTS / "drowsiness_realtime" / "records.csv").open(newline="", encoding="utf-8") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["protocol"] == DROWSY_PROTOCOL
            and row["state_true"] in STATE_CLASSES
        ]
    if not rows:
        raise SystemExit(f"no '{DROWSY_PROTOCOL}' rows in records.csv")

    model, baseline = [], []
    for row in rows:
        fold = int(row["fold"])
        truth = STATE_CLASSES.index(row["state_true"])
        model.append((fold, truth, STATE_CLASSES.index(row["state_pred"])))
        baseline.append((fold, truth, STATE_CLASSES.index(state_majority[fold])))
    return model, baseline


def distraction_records() -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    _, distraction_majority = _fold_majorities()
    with (RESULTS / "predictions_face_aux.csv").open(
            newline="", encoding="utf-8") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["task"] == "distraction" and row["m_distracted"] == "1"
        ]
    if not rows:
        raise SystemExit("no distraction rows in predictions_face_aux.csv")

    model, baseline = [], []
    for row in rows:
        fold = int(row["fold"])
        truth = int(row["y_distracted"])
        prediction = 1 if float(row["p_distracted_smooth"]) >= DISTRACTION_THRESHOLD else 0
        model.append((fold, truth, prediction))
        baseline.append((fold, truth, distraction_majority[fold]))
    return model, baseline


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------

def write_table(
    state_model: dict,
    state_base: dict,
    dist_model: dict,
    dist_base: dict,
) -> None:
    rows = [
        ("Drowsiness (3-class)", "Accuracy",
         state_model["accuracy"], state_base["accuracy"]),
        ("Drowsiness (3-class)", "Macro-F1",
         state_model["macro_f1"], state_base["macro_f1"]),
        ("Distraction (binary)", "Accuracy",
         dist_model["accuracy"], dist_base["accuracy"]),
        ("Distraction (binary)", "Macro-F1",
         dist_model["macro_f1"], dist_base["macro_f1"]),
    ]

    with (OUT_DIR / "metrics_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "task", "metric",
            "cnn_mean", "cnn_sd",
            "majority_mean", "majority_sd",
            "delta_cnn_minus_majority",
        ])
        for task, metric, model, base in rows:
            writer.writerow([
                task, metric,
                f"{model[0]:.6f}", f"{model[1]:.6f}",
                f"{base[0]:.6f}", f"{base[1]:.6f}",
                f"{model[0] - base[0]:+.6f}",
            ])

    body = [
        [task, metric, _fmt(model), _fmt(base), f"{model[0] - base[0]:+.3f}"]
        for task, metric, model, base in rows
    ]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axis = plt.subplots(figsize=(14.2, 4.9))
    axis.set_axis_off()

    table = axis.table(
        cellText=body,
        colLabels=TABLE_HEADER,
        cellLoc="center",
        colWidths=[0.23, 0.14, 0.21, 0.21, 0.16],
        loc="center",
        bbox=[0.01, 0.20, 0.98, 0.58],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.2)

    for column in range(len(TABLE_HEADER)):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
        cell.set_linewidth(1.0)

    for row_index in range(1, len(rows) + 1):
        for column in range(len(TABLE_HEADER)):
            cell = table[row_index, column]
            cell.set_facecolor("#e8f3ea" if row_index in (1, 2) else "#eef3fb")
            cell.set_edgecolor("#cfcfcf")
            cell.set_linewidth(0.5)
            if column in (0, 1):
                cell.set_text_props(ha="left")
            if column == 4:
                cell.set_text_props(fontweight="bold", color=ACCENT_MODEL)

    figure.suptitle(
        "Final deployed models vs majority-class baseline",
        fontsize=15.5, fontweight="bold", y=0.975,
    )
    figure.text(
        0.5, 0.865,
        "Driver-level 5-fold CV · mean ± sample SD across the 5 folds (n = 5)",
        ha="center", fontsize=10.5, color="#444444",
    )
    figure.text(
        0.012, 0.115,
        "Drowsiness: V2 multi-crop + real-time decision layer (causal expanding per-session z-score, "
        "10 s warm-up, inner-validation thresholds, 0.05 FPR budget).\n"
        "Distraction: single face-crop shared CNN at a fixed 0.5 threshold on the "
        "smoothed distracted probability. "
        "Majority baseline = most frequent training class of each fold (alert "
        "for drowsiness, "
        "distracted for distraction).\n"
        "Δ is the difference of the unrounded fold means. All rules use past frames only; no future or "
        "whole-session statistics.",
        ha="left", va="top", fontsize=8.6, color="#555555",
    )

    figure.savefig(OUT_DIR / "metrics_table.png", dpi=220, bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "metrics_table.pdf", bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("  metrics_table.csv / .png / .pdf")


# ---------------------------------------------------------------------------
# Matrices
# ---------------------------------------------------------------------------

def matrix_from(records: list[tuple[int, int, int]], num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for _, truth, prediction in records:
        matrix[truth, prediction] += 1
    return matrix


def draw_panel(axis, matrix, labels, title, accent) -> None:
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums > 0
    )
    axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels(labels, fontsize=9.5)
    axis.set_yticklabels(labels, fontsize=9.5)
    axis.set_xlabel("Predicted", fontsize=9.5)
    axis.set_ylabel("True", fontsize=9.5)
    if title:
        axis.set_title(title, fontsize=10.5, fontweight="bold", color=accent)

    for i in range(len(labels)):
        for j in range(len(labels)):
            count = int(matrix[i, j])
            pct = 100.0 * normalized[i, j]
            color = "white" if normalized[i, j] > 0.55 else "black"
            axis.text(
                j, i, f"{count}\n{pct:.1f}%",
                ha="center", va="center", fontsize=9.0, color=color,
            )
    for spine in axis.spines.values():
        spine.set_visible(False)


def panel_title(label: str, records: list[tuple[int, int, int]], labels: tuple[str, ...]) -> str:
    report = _metrics(records, labels)
    return (
        f"{label}\n"
        f"acc={report['accuracy']:.3f}  macro-F1={report['macro_f1']:.3f}  n={report['support']}"
    )


def save_figure(figure, stem: str) -> None:
    figure.savefig(OUT_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"  {stem}.png / .pdf")


def write_matrix_csv(
    path: Path,
    task: str,
    matrix: np.ndarray,
    labels: tuple[str, ...],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "model", "true", "predicted", "count", "row_percent"])
        row_sums = matrix.sum(axis=1, keepdims=True)
        for i, true_label in enumerate(labels):
            for j, predicted_label in enumerate(labels):
                count = int(matrix[i, j])
                percent = 100.0 * count / int(row_sums[i, 0]) if row_sums[i, 0] else 0.0
                writer.writerow([
                    task, "deployed_cnn", true_label, predicted_label,
                    count, f"{percent:.4f}",
                ])


def write_matrices(
    state_model_records: list[tuple[int, int, int]],
    dist_model_records: list[tuple[int, int, int]],
) -> None:
    state_model = matrix_from(state_model_records, len(STATE_CLASSES))
    dist_model = matrix_from(dist_model_records, len(DISTRACTION_CLASSES))

    # Per-task figures: deployed model only, matrix-only output.
    for stem, matrix, records, labels, panel_label in (
        ("confusion_drowsiness", state_model, state_model_records,
         STATE_CLASSES, ""),
        ("confusion_distraction", dist_model, dist_model_records,
         DISTRACTION_CLASSES, ""),
    ):
        figure, axis = plt.subplots(figsize=(6.0, 5.0))
        draw_panel(axis, matrix, labels, panel_label, ACCENT_MODEL)
        figure.tight_layout()
        save_figure(figure, stem)

    # Combined figure: both deployed models, no external titles or notes.
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    draw_panel(axes[0], state_model, STATE_CLASSES, "", ACCENT_MODEL)
    draw_panel(axes[1], dist_model, DISTRACTION_CLASSES, "", ACCENT_MODEL)
    figure.tight_layout()
    save_figure(figure, "confusion_matrices")

    write_matrix_csv(
        OUT_DIR / "confusion_drowsiness.csv",
        "drowsiness",
        state_model,
        STATE_CLASSES,
    )
    write_matrix_csv(
        OUT_DIR / "confusion_distraction.csv",
        "distraction",
        dist_model,
        DISTRACTION_CLASSES,
    )
    print("  confusion_drowsiness.csv / confusion_distraction.csv")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output: {OUT_DIR}")

    state_model_records, state_base_records = drowsiness_records()
    dist_model_records, dist_base_records = distraction_records()

    state_model = _metrics(state_model_records, STATE_CLASSES)
    state_base = _metrics(state_base_records, STATE_CLASSES)
    dist_model = _metrics(dist_model_records, DISTRACTION_CLASSES)
    dist_base = _metrics(dist_base_records, DISTRACTION_CLASSES)

    # Mean ± sample SD across folds (the table), pooled report (the matrices).
    state_model_fold = _by_fold(state_model_records, STATE_CLASSES)
    state_base_fold = _by_fold(state_base_records, STATE_CLASSES)
    dist_model_fold = _by_fold(dist_model_records, DISTRACTION_CLASSES)
    dist_base_fold = _by_fold(dist_base_records, DISTRACTION_CLASSES)

    state_model_summary = {
        "accuracy": _mean_sd(state_model_fold[0]),
        "macro_f1": _mean_sd(state_model_fold[1]),
    }
    state_base_summary = {
        "accuracy": _mean_sd(state_base_fold[0]),
        "macro_f1": _mean_sd(state_base_fold[1]),
    }
    dist_model_summary = {
        "accuracy": _mean_sd(dist_model_fold[0]),
        "macro_f1": _mean_sd(dist_model_fold[1]),
    }
    dist_base_summary = {
        "accuracy": _mean_sd(dist_base_fold[0]),
        "macro_f1": _mean_sd(dist_base_fold[1]),
    }

    write_table(
        state_model_summary, state_base_summary,
        dist_model_summary, dist_base_summary,
    )
    # Matrices show the deployed models only (the baseline stays in the table).
    write_matrices(
        state_model_records,
        dist_model_records,
    )

    print("\nFold means (table):")
    for task, model, base in (
        ("Drowsiness", state_model_summary, state_base_summary),
        ("Distraction", dist_model_summary, dist_base_summary),
    ):
        print(
            f"  {task:11s} acc {_fmt(model['accuracy'])} vs {_fmt(base['accuracy'])} | "
            f"macro-F1 {_fmt(model['macro_f1'])} vs {_fmt(base['macro_f1'])}"
        )
    print("\nPooled (matrices):")
    for task, model in (
        ("Drowsiness", state_model),
        ("Distraction", dist_model),
    ):
        print(
            f"  {task:11s} acc={model['accuracy']:.3f} f1={model['macro_f1']:.3f} "
            f"n={model['support']}"
        )


if __name__ == "__main__":
    main()
