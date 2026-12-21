"""Frame-level metrics at 3 fps (per-fold mean ± SD).

Compact report table with three metrics per row:

* Accuracy;
* Macro-F1;
* FPR.

Rows are the two CNN branches, the live rule-based system on both tasks and the
two task-specific majority baselines. Reads the per-fold benchmark table
produced by ``benchmark_dmd_full.py`` and the live-rule results produced by
``src/plot_rule_based_final_report.py``.

Outputs (repo root):
    outputs/final_report/offline/frame_level_table.png
    results/report_tables/frame_level_3fps_mean_sd.md
    results/report_tables/frame_level_3fps_mean_sd.csv

Run from deep-learning-model::

    ..\\venv-dl\\Scripts\\python.exe src\\frame_level_mean_sd.py
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as stats
from collections import defaultdict
from pathlib import Path

import numpy as np

from distraction_observable_eval import frame_metrics
from wfml_config import FOLDS_PATH, MANIFEST_PATH, RESULTS_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
OUT_DIR = REPO_ROOT / "outputs" / "final_report" / "offline"  # PNG only
TABLES_DIR = RESULTS_DIR / "report_tables"
DEFAULT_SOURCE = TABLES_DIR / "dmd_benchmark_full.csv"
DIST_DIR = RESULTS_DIR / "distraction_final"
SCOPED_PREDICTIONS = DIST_DIR / "predictions.csv"
SCOPED_THRESHOLDS = DIST_DIR / "thresholds.json"
SCOPED_VARIANT = "F6_gated_ebsqrt"
SCOPED_OPERATING_POINT = "scoped_event_fa30"
# Outer-fold results of the live rule system (``hybrid/rule_live.py``).
RULE_REPORT = (
    PROJECT_ROOT / "experiments" / "rule_based_cv" / "rule_features"
    / "final_report_data.json"
)
AUX_LABELS = DIST_DIR / "aux_labels.csv"

# (label, task, fpr_metric, is_baseline)
ROW_SPECS = [
    ("Drowsiness (CNN)", "state", "FPR (any non-alert)", False),
    ("Majority baseline (drowsiness, always alert)", "state", "FPR (any non-alert)", True),
]

RULE_LABELS = (
    ("drowsiness", "Drowsiness (EAR/MAR system)"),
    ("distraction", "Distraction (EAR/MAR system)"),
)


def read_table(path: Path) -> dict[tuple[str, str], dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {(row["task"], row["metric"]): row for row in rows}


def fmt_pair(row: dict, field: str) -> str:
    try:
        mean = float(row[f"{field}_mean"])
        sd = float(row[f"{field}_sd"])
    except (KeyError, TypeError, ValueError):
        return "-"
    return f"{mean:.3f} ± {sd:.3f}"


def build_rows(table: dict) -> list[dict]:
    output = []
    for label, task, fpr_metric, is_baseline in ROW_SPECS:
        prefix = "baseline" if is_baseline else "cnn"
        values = {}
        for metric, key in (("Accuracy", "accuracy"),
                            ("Macro-F1", "macro_f1"),
                            ("FPR", "fpr")):
            source_metric = fpr_metric if metric == "FPR" else metric
            row = table.get((f"{task}/per_fold", source_metric))
            values[metric] = fmt_pair(row, prefix) if row else "-"
        output.append({
            "label": label,
            "is_baseline": is_baseline,
            "task": task,
            **values,
        })
    return output


def rule_frame_rows() -> dict[str, dict[str, tuple[float, float]]]:
    """Per-fold frame means of the live rule system, for both tasks."""
    if not RULE_REPORT.is_file():
        raise SystemExit(
            f"missing live-rule results: {RULE_REPORT}. "
            "Run src/plot_rule_based_final_report.py first."
        )
    data = json.loads(RULE_REPORT.read_text(encoding="utf-8"))
    output = {}
    for task, fpr_key in (("drowsiness", "fpr_any"), ("distraction", "fpr")):
        values = data[task]["fold_ms"]
        output[task] = {
            "accuracy": tuple(values["accuracy"]),
            "macro_f1": tuple(values["macro_f1"]),
            "fpr": tuple(values[fpr_key]),
        }
    return output


def load_training_majorities() -> dict[int, int]:
    """Most frequent camera-observable distraction class per training fold.

    The baseline is fixed from the training drivers, not from the outer-test
    rows.  A tie falls back to alert (0).
    """
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    aux: dict[tuple[str, int], tuple[int, int]] = {}
    with AUX_LABELS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            aux[(row["session"], int(row["frame_index"]))] = (
                int(row["m_scorable"]), int(row["y_unobservable"]))
    scoped = []
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["annotation_type"] == "drowsiness":
                continue
            if int(row["v2_valid"]) != 1 or not row["face_path"]:
                continue
            mask, _ = aux.get(
                (row["session"], int(row["frame_index"])), (1, 0))
            if not mask:
                continue
            scoped.append({
                "driver": row["driver"],
                "y": int(row["y_distracted"]),
            })
    all_drivers = set(folds["drivers"])
    majorities = {}
    for fold in sorted(int(key) for key in folds["folds"]):
        info = folds["folds"][str(fold)]
        train = all_drivers - set(info["test_drivers"]) - set(info["inner_val_drivers"])
        positives = sum(1 for row in scoped
                        if row["driver"] in train and row["y"] == 1)
        negatives = sum(1 for row in scoped
                        if row["driver"] in train and row["y"] == 0)
        majorities[fold] = 1 if positives > negatives else 0
    return majorities


def scoped_frame_metrics() -> tuple[dict[str, tuple[float, float]],
                                     dict[str, tuple[float, float]]]:
    thresholds = json.loads(SCOPED_THRESHOLDS.read_text(encoding="utf-8"))
    majorities = load_training_majorities()
    rows = []
    with SCOPED_PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] != SCOPED_VARIANT or row.get("split") != "test":
                continue
            rows.append({
                "seed": int(row["seed"]),
                "fold": int(row["fold"]),
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "y_distracted": int(row["y_distracted"]),
                "m_scorable": int(row["m_scorable"]),
                "y_unobservable": int(row["y_unobservable"]),
                "p_smooth": float(row["p_smooth"]),
            })

    per_seed_fold = []
    baseline_seed_fold = []
    for seed in sorted({row["seed"] for row in rows}):
        for fold in sorted({row["fold"] for row in rows if row["seed"] == seed}):
            threshold = float(thresholds[SCOPED_VARIANT][str(seed)]["nested"]
                              [str(fold)][SCOPED_OPERATING_POINT])
            fold_rows = [row for row in rows
                         if row["seed"] == seed and row["fold"] == fold]
            scores = np.asarray([row["p_smooth"] for row in fold_rows],
                                dtype=np.float64)
            prediction = (scores >= threshold).astype(np.int64)
            values = [(row["m_scorable"], row["y_unobservable"])
                      for row in fold_rows]
            mask = np.asarray([value[0] for value in values], dtype=bool)
            keep = np.where(mask)[0]
            if not len(keep):
                continue
            y = np.asarray([row["y_distracted"] for row in fold_rows],
                           dtype=np.int64)[keep]
            per_seed_fold.append({
                "seed": seed, "fold": fold,
                **frame_metrics(y, prediction[keep], scores[keep]),
            })
            majority = majorities[fold]
            baseline_prediction = np.full(len(keep), majority, dtype=np.int64)
            baseline = frame_metrics(
                y, baseline_prediction, baseline_prediction.astype(np.float64))
            baseline_seed_fold.append({
                "seed": seed, "fold": fold,
                "accuracy": baseline["accuracy"],
                "macro_f1": baseline["macro_f1"],
                "fpr": baseline["fpr"],
            })

    def average_by_fold(cell_rows: list[dict]) -> list[dict]:
        output = []
        for fold in sorted({row["fold"] for row in cell_rows}):
            subset = [row for row in cell_rows if row["fold"] == fold]
            output.append({
                key: stats.mean([row[key] for row in subset])
                for key in ("accuracy", "macro_f1", "fpr")
            })
        return output

    def mean_sd(fold_rows: list[dict], key: str) -> tuple[float, float]:
        values = [row[key] for row in fold_rows]
        if not values:
            return float("nan"), float("nan")
        return (stats.mean(values),
                stats.stdev(values) if len(values) > 1 else 0.0)

    return (
        {key: mean_sd(per_seed_fold, key)
         for key in ("accuracy", "macro_f1", "fpr")},
        {key: mean_sd(baseline_seed_fold, key)
         for key in ("accuracy", "macro_f1", "fpr")},
    )


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    row_totals = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float),
                     where=row_totals > 0)


def drowsiness_frame_matrix() -> tuple[np.ndarray, list[str]]:
    path = RESULTS_DIR / "drowsiness_realtime" / "records.csv"
    classes = ["alert", "drowsy", "yawning"]
    total = np.zeros((len(classes), len(classes)), dtype=np.int64)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["protocol"] != "gated_ewma_raw_drowsy_z_yawning_f1_fpr05" or row["task"] != "state":
                continue
            if row["state_true"] not in classes or row["state_pred"] not in classes:
                continue
            total[classes.index(row["state_true"]), classes.index(row["state_pred"])] += 1
    return _normalise_rows(total), classes


def distraction_frame_matrix() -> tuple[np.ndarray, list[str]]:
    thresholds = json.loads(SCOPED_THRESHOLDS.read_text(encoding="utf-8"))
    classes = ["alert", "distracted"]
    total = np.zeros((2, 2), dtype=np.int64)
    with SCOPED_PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] != SCOPED_VARIANT or row.get("split") != "test":
                continue
            if int(row["m_scorable"]) == 0:
                continue
            y = int(row["y_distracted"])
            seed = int(row["seed"])
            threshold = float(thresholds[SCOPED_VARIANT][str(seed)]["nested"]
                              [row["fold"]][SCOPED_OPERATING_POINT])
            pred = int(float(row["p_smooth"]) >= threshold)
            total[y, pred] += 1
    return _normalise_rows(total), classes


def draw_confusion(axis, matrix: np.ndarray, classes: list[str],
                   title: str) -> None:
    """Draw a row-normalised frame matrix (values already sum to one)."""
    axis.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(classes)))
    axis.set_yticks(range(len(classes)))
    axis.set_xticklabels(classes, fontsize=9)
    axis.set_yticklabels(classes, fontsize=9)
    axis.set_xlabel("Predicted", fontsize=9)
    axis.set_ylabel("True", fontsize=9)
    for row in range(len(classes)):
        for column in range(len(classes)):
            color = "white" if matrix[row, column] > 0.55 else "black"
            axis.text(column, row,
                      f"{100.0 * matrix[row, column]:.1f}%",
                      ha="center", va="center", fontsize=9, color=color)
    for spine in axis.spines.values():
        spine.set_visible(False)


def write_confusion_figure(out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    drowsy_matrix, drowsy_classes = drowsiness_frame_matrix()
    dist_matrix, dist_classes = distraction_frame_matrix()
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    draw_confusion(axes[0], drowsy_matrix, drowsy_classes, "")
    draw_confusion(axes[1], dist_matrix, dist_classes, "")
    figure.suptitle("CNN - Frame Level", fontsize=14, fontweight="bold",
                    color="#1f2d3d")
    figure.tight_layout()
    figure.savefig(out_dir / "frame_level_confusion.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)


def write_figure(rows: list[dict], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cell_text = [[
        row["label"], row["Accuracy"], row["Macro-F1"], row["FPR"],
    ] for row in rows]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure = plt.figure(figsize=(11.0, 6.0))
    figure.patch.set_facecolor("white")
    axis = figure.add_axes([0.0, 0.0, 1.0, 1.0])
    axis.set_axis_off()
    table = axis.table(
        cellText=cell_text,
        colLabels=["Model", "Accuracy", "Macro-F1", "FPR"],
        cellLoc="center",
        colWidths=[0.44, 0.18, 0.19, 0.19],
        bbox=[0.0, 0.01, 1.0, 0.98],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.2)
    for column in range(4):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
    for row_index, row in enumerate(rows, start=1):
        for column in range(4):
            if (row_index, column) not in table.get_celld():
                continue
            cell = table[row_index, column]
            cell.set_facecolor("white")
            cell.set_edgecolor("#cfcfcf")
            if column == 0:
                cell.set_text_props(
                    ha="left", fontweight="bold",
                    style="italic" if row["is_baseline"] else "normal")
    figure.suptitle("CNN and EAR/MAR system - Frame Level", y=1.05, fontsize=15,
                    fontweight="bold", color="#1f2d3d")
    figure.savefig(out_dir / "frame_level_table.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    source = args.source
    if not source.is_file():
        raise SystemExit(f"missing frame-level source: {args.source}. "
                         "Run benchmark_dmd_full.py first.")

    table = read_table(source)
    base_rows = build_rows(table)
    scoped, scoped_baseline = scoped_frame_metrics()
    rule = rule_frame_rows()
    majorities = load_training_majorities()
    if all(value == 0 for value in majorities.values()):
        majority_name = "always alert"
    elif all(value == 1 for value in majorities.values()):
        majority_name = "always distracted"
    else:
        majority_name = "per-fold training majority"

    def fmt_pair(pair: tuple[float, float]) -> str:
        return f"{pair[0]:.3f} ± {pair[1]:.3f}"

    rule_rows = [{
        "label": label,
        "is_baseline": False,
        "task": f"rule_{task}",
        "Accuracy": fmt_pair(rule[task]["accuracy"]),
        "Macro-F1": fmt_pair(rule[task]["macro_f1"]),
        "FPR": fmt_pair(rule[task]["fpr"]),
    } for task, label in RULE_LABELS]

    distraction_row = {
        "label": "Distraction (CNN)",
        "is_baseline": False,
        "task": "distraction_scoped",
        "Accuracy": fmt_pair(scoped["accuracy"]),
        "Macro-F1": fmt_pair(scoped["macro_f1"]),
        "FPR": fmt_pair(scoped["fpr"]),
    }
    distraction_baseline = {
        "label": f"Majority baseline (distraction, {majority_name})",
        "is_baseline": True,
        "task": "distraction_scoped_baseline",
        "Accuracy": fmt_pair(scoped_baseline["accuracy"]),
        "Macro-F1": fmt_pair(scoped_baseline["macro_f1"]),
        "FPR": fmt_pair(scoped_baseline["fpr"]),
    }
    rows = [
        base_rows[0],  # CNN drowsiness
        distraction_row,  # CNN distraction
        *rule_rows,  # live rule system, both tasks
        base_rows[1],  # drowsiness majority baseline
        distraction_baseline,
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Frame-level metrics at 3 fps (mean ± SD)",
        "",
        "Driver-disjoint 5-fold cross-validation. CNN drowsiness values are mean ±",
        "sample SD across the five outer folds. CNN distraction values are mean ±",
        "sample SD across the 25 held-out fold×seed cells (5 folds × 5 seeds).",
        "The majority baselines predict the most frequent class: alert for",
        f"drowsiness and, for distraction, {majority_name}.",
        "",
        "The rule-based rows are the live rule system. It reads every video frame",
        "(29.76 fps) and is scored on the same 3 fps rows and labels as the CNN;",
        "values are mean ± sample SD across the five outer folds. Drowsiness uses",
        "EAR/MAR/PERCLOS features, distraction uses head pose or mouth activity.",
        "",
        "Distraction counts alert frames and frames with a cue the camera can",
        "see, mixed events included. The CNN threshold of each fold is selected without that fold's test drivers.",
        "",
        "| Model | Accuracy | Macro-F1 | FPR |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['Accuracy']} | {row['Macro-F1']} | {row['FPR']} |")
    (TABLES_DIR / "frame_level_3fps_mean_sd.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")

    with (TABLES_DIR / "frame_level_3fps_mean_sd.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "metric", "mean", "sd"])
        for label, task, fpr_metric, is_baseline in ROW_SPECS:
            prefix = "baseline" if is_baseline else "cnn"
            for metric, key in (("Accuracy", "accuracy"),
                                ("Macro-F1", "macro_f1"),
                                ("FPR", "fpr")):
                source_metric = fpr_metric if metric == "FPR" else metric
                row = table.get((f"{task}/per_fold", source_metric))
                if row is None:
                    continue
                writer.writerow([label, metric,
                                 row[f"{prefix}_mean"], row[f"{prefix}_sd"]])
        writer.writerow(["Distraction (CNN)", "Accuracy", *scoped["accuracy"]])
        writer.writerow(["Distraction (CNN)", "Macro-F1", *scoped["macro_f1"]])
        writer.writerow(["Distraction (CNN)", "FPR", *scoped["fpr"]])
        for task, label in RULE_LABELS:
            for metric, key in (("Accuracy", "accuracy"),
                                ("Macro-F1", "macro_f1"),
                                ("FPR", "fpr")):
                writer.writerow([label, metric, *rule[task][key]])
        writer.writerow([f"Majority baseline (distraction, {majority_name})", "Accuracy",
                         *scoped_baseline["accuracy"]])
        writer.writerow([f"Majority baseline (distraction, {majority_name})", "Macro-F1",
                         *scoped_baseline["macro_f1"]])
        writer.writerow([f"Majority baseline (distraction, {majority_name})", "FPR",
                         *scoped_baseline["fpr"]])

    try:
        write_figure(rows, args.out)
        write_confusion_figure(args.out)
    except Exception as error:
        print(f"figure skipped: {error}")

    print("\n".join(lines))
    print(f"\nWrote {args.out / 'frame_level_table.png'}")
    print(f"Wrote {args.out / 'frame_level_confusion.png'}")


if __name__ == "__main__":
    main()
