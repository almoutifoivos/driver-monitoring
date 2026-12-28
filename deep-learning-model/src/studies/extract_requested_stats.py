from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"

ARMS = {"wfml": "Whole frame CNN", "v2": "Multi crop CNN"}
METRIC_SPECS = [
    ("State accuracy", ("state_strict", "per_fold", "accuracy")),
    ("State macro-F1", ("state_strict", "per_fold", "macro_f1")),
    ("Drowsy F1", ("label_drowsy", "per_fold", "f1")),
    ("Drowsy AP", ("label_drowsy", "per_fold", "average_precision")),
    ("Yawn F1", ("label_yawning", "per_fold", "f1")),
    ("Yawn AP", ("label_yawning", "per_fold", "average_precision")),
    ("Distraction accuracy", ("distraction", "per_fold", "accuracy")),
    ("Distraction macro-F1", ("distraction", "per_fold", "macro_f1")),
    ("Distraction MCC", ("distraction", "per_fold", "mcc")),
    ("Distraction FPR", ("distraction", "per_fold", "false_positive_rate")),
    ("Distracted F1", ("label_distracted", "per_fold", "f1")),
    ("Distracted AP", ("label_distracted", "per_fold", "average_precision")),
]


def load_metrics() -> dict:
    return json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))


def fold_values(arm: dict, path: tuple[str, ...]) -> list[float]:
    current = arm
    for key in path[:-1]:
        current = current[key]
    values = []
    for fold in sorted(current.keys(), key=lambda value: int(value)):
        entry = current[fold]
        value = entry[path[-1]]
        if value is not None and not (isinstance(value, float) and np.isnan(value)):
            values.append(float(value))
    return values


def driver_values(arm: dict, path: tuple[str, ...]) -> list[float]:
    path = tuple("per_driver" if key == "per_fold" else key for key in path)
    current = arm
    for key in path[:-1]:
        current = current[key]
    values = []
    for entry in current.values():
        value = entry[path[-1]]
        if value is not None and not (isinstance(value, float) and np.isnan(value)):
            values.append(float(value))
    return values


def fmt_mean_std(values: list[float]) -> str:
    if not values:
        return "—"
    spread = stdev(values) if len(values) > 1 else 0.0
    return f"{mean(values):.3f} ± {spread:.3f}"


def majority_accuracy(entry: dict) -> float:
    matrix = np.asarray(entry["confusion_matrix"], dtype=float)
    total = float(matrix.sum())
    if total == 0:
        return float("nan")
    return float(matrix.sum(axis=1).max() / total)


def majority_macro_f1(entry: dict) -> float:
    """Macro-F1 of always predicting the most frequent true class."""
    matrix = np.asarray(entry["confusion_matrix"], dtype=float)
    counts = matrix.sum(axis=1)
    total = float(counts.sum())
    if total == 0:
        return float("nan")
    majority = int(np.argmax(counts))
    true_positive = float(counts[majority])
    f1 = 2.0 * true_positive / (2.0 * true_positive + (total - true_positive))
    present = int((counts > 0).sum())
    return f1 / present if present else 0.0


def confusion_panel(axis, matrix, labels, title):
    matrix = np.asarray(matrix, dtype=float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)
    axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels(labels, fontsize=9)
    axis.set_yticklabels(labels, fontsize=9)
    axis.set_xlabel("Predicted", fontsize=9)
    axis.set_ylabel("True", fontsize=9)
    axis.set_title(title, fontsize=11, fontweight="bold")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            count = int(matrix[row, column])
            pct = 100.0 * normalized[row, column]
            color = "white" if normalized[row, column] > 0.55 else "black"
            axis.text(column, row, f"{count}\n{pct:.1f}%", ha="center", va="center",
                      fontsize=8.5, color=color)


def main() -> None:
    metrics = load_metrics()
    report_lines = [
        "# Requested statistics: Whole frame CNN vs Multi crop CNN",
        "",
        "## Protocol",
        "",
        "- Driver-level 5-fold cross-validation; each fold uses 2–3 outer-test drivers and 2 inner-validation drivers.",
        "- Every driver is an outer-test driver exactly once. Per-driver metrics use only that driver's out-of-fold predictions.",
        "- Sampling: 3 fps; thresholds/fusion selected only on inner validation.",
        "- Hardware: AMD Ryzen 5 5600 (6C/12T, 3.5 GHz), 32 GB DDR4, Windows 11, PyTorch 2.15.0+cpu, 6 threads (CPU-only).",
        "- Labels: drowsy = closure ≥0.8 s; yawning = yawn interval with MAR > 0.30; distracted = DMD action/gaze labels; alert = none of the above.",
        "",
        "Values are mean ± sample SD (n−1) across the 5 outer folds. "
        "Per-fold means can differ from pooled metrics because AP/accuracy are not linear over folds.",
        "",
        "## 1. Mean ± sample SD across folds",
        "",
        "| Metric | Whole frame CNN | Multi crop CNN |",
        "|---|---:|---:|",
    ]

    table_rows = []
    for label, path in METRIC_SPECS:
        wfml_values = fold_values(metrics["wfml"], path)
        v2_values = fold_values(metrics["v2"], path)
        report_lines.append(f"| {label} | {fmt_mean_std(wfml_values)} | {fmt_mean_std(v2_values)} |")
        table_rows.append({
            "metric": label,
            "wfml_mean": mean(wfml_values) if wfml_values else None,
            "wfml_std": stdev(wfml_values) if len(wfml_values) > 1 else 0.0,
            "wfml_n": len(wfml_values),
            "v2_mean": mean(v2_values) if v2_values else None,
            "v2_std": stdev(v2_values) if len(v2_values) > 1 else 0.0,
            "v2_n": len(v2_values),
        })

    report_lines += [
        "",
        "## 2. Mean ± sample SD across drivers",
        "",
        "| Metric | Whole frame CNN | Multi crop CNN |",
        "|---|---:|---:|",
    ]
    for label, path in METRIC_SPECS:
        wfml_values = driver_values(metrics["wfml"], path)
        v2_values = driver_values(metrics["v2"], path)
        report_lines.append(f"| {label} | {fmt_mean_std(wfml_values)} | {fmt_mean_std(v2_values)} |")

    fold_state = [
        entry for entry in metrics["wfml"]["state_strict"]["per_fold"].values()
        if entry.get("support", 0) > 0
    ]
    driver_state = [
        entry for entry in metrics["wfml"]["state_strict"]["per_driver"].values()
        if entry.get("support", 0) > 0
    ]
    fold_distraction = [
        entry for entry in metrics["wfml"]["distraction"]["per_fold"].values()
        if entry.get("support", 0) > 0
    ]
    driver_distraction = [
        entry for entry in metrics["wfml"]["distraction"]["per_driver"].values()
        if entry.get("support", 0) > 0
    ]
    report_lines += [
        "",
        "## 2b. Reference baseline: majority class",
        "",
        "| Scope | State accuracy | State macro-F1 | Distraction macro-F1 |",
        "|---|---:|---:|---:|",
        f"| Per fold | {fmt_mean_std([majority_accuracy(e) for e in fold_state])} | "
        f"{fmt_mean_std([majority_macro_f1(e) for e in fold_state])} | "
        f"{fmt_mean_std([majority_macro_f1(e) for e in fold_distraction])} |",
        f"| Per driver | {fmt_mean_std([majority_accuracy(e) for e in driver_state])} | "
        f"{fmt_mean_std([majority_macro_f1(e) for e in driver_state])} | "
        f"{fmt_mean_std([majority_macro_f1(e) for e in driver_distraction])} |",
        "",
        "The baseline uses no model: it predicts the most frequent class of each task "
        "(alert for state, distracted for distraction). Its macro-F1 is non-zero because "
        "the majority class still has a non-trivial F1; the minority classes have F1 = 0. "
        "The state and distraction tables must be read against this reference.",
        "",
    ]

    report_lines += [
        "",
        "## 3. Pooled out-of-fold metrics",
        "",
        "Metrics computed after concatenating all out-of-fold predictions (the values shown in the main results table).",
        "",
        "| Metric | Whole frame CNN | Multi crop CNN |",
        "|---|---:|---:|",
    ]
    pooled_specs = [
        ("State accuracy", ("state_strict", "pooled", "accuracy")),
        ("State macro-F1", ("state_strict", "pooled", "macro_f1")),
        ("Drowsy F1", ("label_drowsy", "pooled", "f1")),
        ("Drowsy AP", ("label_drowsy", "pooled", "average_precision")),
        ("Yawn F1", ("label_yawning", "pooled", "f1")),
        ("Yawn AP", ("label_yawning", "pooled", "average_precision")),
        ("Distraction accuracy", ("distraction", "pooled", "accuracy")),
        ("Distraction macro-F1", ("distraction", "pooled", "macro_f1")),
        ("Distraction MCC", ("distraction", "pooled", "mcc")),
        ("Distraction FPR", ("distraction", "pooled", "false_positive_rate")),
        ("Distracted F1", ("label_distracted", "pooled", "f1")),
        ("Distracted AP", ("label_distracted", "pooled", "average_precision")),
    ]

    def pooled_value(arm: dict, path: tuple[str, ...]) -> float:
        current = arm
        for key in path:
            current = current[key]
        return float(current)

    for label, path in pooled_specs:
        wfml_value = pooled_value(metrics["wfml"], path)
        v2_value = pooled_value(metrics["v2"], path)
        report_lines.append(f"| {label} | {wfml_value:.3f} | {v2_value:.3f} |")

    report_lines += [
        "",
        "## 4. Pooled confusion matrices",
        "",
        "Counts and row-normalized percentages. State: alert / drowsy / yawning. Distraction: alert / distracted.",
        "",
    ]
    for arm in ("wfml", "v2"):
        state = metrics[arm]["state_strict"]["pooled"]["confusion_matrix"]
        distraction = metrics[arm]["distraction"]["pooled"]["confusion_matrix"]
        report_lines += [
            f"### {ARMS[arm]}",
            "",
            "State:",
            "",
            "| true \\ pred | alert | drowsy | yawning |",
            "|---|---:|---:|---:|",
        ]
        state_labels = ["alert", "drowsy", "yawning"]
        for row_label, row in zip(state_labels, state):
            report_lines.append(f"| {row_label} | " + " | ".join(str(int(v)) for v in row) + " |")
        report_lines += [
            "",
            "Distraction:",
            "",
            "| true \\ pred | alert | distracted |",
            "|---|---:|---:|",
        ]
        for row_label, row in zip(["alert", "distracted"], distraction):
            report_lines.append(f"| {row_label} | " + " | ".join(str(int(v)) for v in row) + " |")
        report_lines.append("")

    # Sessions near chance (accuracy 0.45-0.55) for distraction.
    session_rows = []
    for arm in ("wfml", "v2"):
        for session, entry in metrics[arm]["distraction"]["per_session"].items():
            if not entry or "accuracy" not in entry or entry.get("support", 0) <= 0:
                continue
            accuracy = float(entry["accuracy"])
            if 0.45 <= accuracy <= 0.55:
                session_rows.append({
                    "arm": ARMS[arm],
                    "session": session,
                    "support": int(entry["support"]),
                    "positives": int(entry["positives"]),
                    "accuracy": accuracy,
                    "macro_f1": float(entry["macro_f1"]),
                    "mcc": float(entry["mcc"]),
                    "majority_baseline": float(entry["majority_baseline"]),
                })

    report_lines += [
        "## 5. Distraction sessions near chance (accuracy 0.45–0.55)",
        "",
        f"Total rows: {len(session_rows)} — "
        + ", ".join(
            f"{arm}: {sum(1 for row in session_rows if row['arm'] == arm)}"
            for arm in ARMS.values()
        ),
        "",
        "| Arm | Session | n | positives | accuracy | macro-F1 | MCC | majority baseline |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(session_rows, key=lambda item: (item["arm"], item["accuracy"], item["session"])):
        report_lines.append(
            f"| {row['arm']} | `{row['session']}` | {row['support']} | {row['positives']} | "
            f"{row['accuracy']:.3f} | {row['macro_f1']:.3f} | {row['mcc']:.3f} | "
            f"{row['majority_baseline']:.3f} |"
        )

    # Combined confusion-matrix figure.
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 9.0))
    confusion_panel(axes[0, 0], metrics["wfml"]["state_strict"]["pooled"]["confusion_matrix"],
                    ["alert", "drowsy", "yawning"], "Whole frame CNN state")
    confusion_panel(axes[0, 1], metrics["wfml"]["distraction"]["pooled"]["confusion_matrix"],
                    ["alert", "distracted"], "Whole frame CNN distraction")
    confusion_panel(axes[1, 0], metrics["v2"]["state_strict"]["pooled"]["confusion_matrix"],
                    ["alert", "drowsy", "yawning"], "Multi crop CNN state")
    confusion_panel(axes[1, 1], metrics["v2"]["distraction"]["pooled"]["confusion_matrix"],
                    ["alert", "distracted"], "Multi crop CNN distraction")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "requested_confusion_matrices.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    report_path = RESULTS_DIR / "requested_stats.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    csv_path = RESULTS_DIR / "requested_stats.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)

    def scope_block(arm: dict, path: tuple[str, ...], scope: str):
        current = arm
        for key in path[:-2]:
            current = current[key]
        return current[scope], path[-1]

    per_fold_rows = []
    for arm_key, arm_name in ARMS.items():
        for fold in sorted(metrics[arm_key]["state_strict"]["per_fold"], key=int):
            row = {"arm": arm_name, "fold": int(fold)}
            for label, path in METRIC_SPECS:
                block, leaf = scope_block(metrics[arm_key], path, "per_fold")
                entry = block.get(fold, {})
                row[label] = entry.get(leaf)
            per_fold_rows.append(row)
    per_fold_path = RESULTS_DIR / "requested_per_fold.csv"
    with per_fold_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_fold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_fold_rows)

    all_drivers = sorted(
        set(metrics["wfml"]["state_strict"]["per_driver"])
        | set(metrics["v2"]["state_strict"]["per_driver"])
    )
    per_driver_rows = []
    for arm_key, arm_name in ARMS.items():
        for driver in all_drivers:
            row = {"arm": arm_name, "driver": driver}
            for label, path in METRIC_SPECS:
                block, leaf = scope_block(metrics[arm_key], path, "per_driver")
                entry = block.get(driver, {})
                row[label] = entry.get(leaf)
            per_driver_rows.append(row)
    per_driver_path = RESULTS_DIR / "requested_per_driver.csv"
    with per_driver_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_driver_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_driver_rows)

    near_path = RESULTS_DIR / "requested_sessions_near_chance.csv"
    if session_rows:
        with near_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(session_rows[0].keys()))
            writer.writeheader()
            writer.writerows(session_rows)

    print(f"Report -> {report_path}")
    print(f"CSV    -> {csv_path}")
    print(f"Per-fold CSV -> {per_fold_path}")
    print(f"Per-driver CSV -> {per_driver_path}")
    print(f"Near-chance CSV -> {near_path}")
    print(f"Figure -> {RESULTS_DIR / 'requested_confusion_matrices.png'}")
    print(f"Near-chance rows: {len(session_rows)}")


if __name__ == "__main__":
    main()
