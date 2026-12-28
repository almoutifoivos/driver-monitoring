"""New decision-layer confusion matrices: drowsiness (3-class) and distraction (binary).

Drowsiness: official raw+F1 vs the real-time primary protocol
(``gated_ewma_raw_drowsy_z_yawning_f1_fpr05``) read from ``results/drowsiness_realtime/records.csv``.

Distraction: official raw+F1 vs the deployable fix (causal expanding per-session
z-score + balanced-accuracy threshold), recomputed from the cached V2 heads with
the same helpers as ``decision_rule_test.py``.

Outputs go to ``results/decision_confusion_matrices/``.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
_sys.path.insert(1, str(_Path(__file__).resolve().parents[1] / "studies"))

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from wfml_config import FOLDS_PATH, RESULTS_DIR, SAMPLE_FPS
from wfml_data import load_dense_features, load_manifest
from wfml_metrics import binary_metrics, mcc, multiclass_report
from decision_rule_test import build_variants, choose_cut, v2_fold

STATE_CLASSES = ("alert", "drowsy", "yawning")
DISTRACTION_CLASSES = ("alert", "distracted")
STATE_PRIMARY = "gated_ewma_raw_drowsy_z_yawning_f1_fpr05"
STATE_BASELINE = "official_raw_f1"

OUT_DIR = RESULTS_DIR / "decision_confusion_matrices"
WARMUP_FRAMES = max(1, int(round(10.0 * SAMPLE_FPS)))
HALF_LIFE_FRAMES = max(1.0, 15.0 * SAMPLE_FPS)

STATE_ACCENT = "#2f7d4f"
DIST_ACCENT = "#7d3f9c"


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def matrix_from(rows, truth_field, pred_field, labels, order=None) -> np.ndarray:
    index = {name: i for i, name in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for row in rows:
        truth = row[truth_field]
        prediction = row[pred_field]
        if truth not in index or prediction not in index:
            continue
        matrix[index[truth], index[prediction]] += 1
    return matrix


def state_fpr(rows) -> float:
    alert = [row for row in rows if row["state_true"] == "alert"]
    if not alert:
        return 0.0
    return sum(1 for row in alert if row["state_pred"] != "alert") / len(alert)


def panel(axis, matrix, labels, title, accent):
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float),
                           where=row_sums > 0)
    axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels(labels, fontsize=9)
    axis.set_yticklabels(labels, fontsize=9)
    axis.set_xlabel("Predicted", fontsize=9)
    axis.set_ylabel("True", fontsize=9)
    axis.set_title(title, fontsize=10.0, fontweight="bold", color=accent)
    for i in range(len(labels)):
        for j in range(len(labels)):
            count = int(matrix[i, j])
            pct = 100.0 * normalized[i, j]
            color = "white" if normalized[i, j] > 0.55 else "black"
            axis.text(j, i, f"{count}\n{pct:.1f}%", ha="center", va="center",
                      fontsize=8.5, color=color)
    for spine in axis.spines.values():
        spine.set_visible(False)


def state_title(matrix, rows, prefix) -> str:
    report = multiclass_report(
        [STATE_CLASSES.index(row["state_true"]) for row in rows],
        [STATE_CLASSES.index(row["state_pred"]) for row in rows],
        STATE_CLASSES,
    )
    return (f"{prefix}\nacc={report['accuracy']:.3f}  "
            f"macro-F1={report['macro_f1']:.3f}  FPR={state_fpr(rows):.3f}  "
            f"n={int(matrix.sum())}")


def binary_report(matrix) -> dict:
    tn, fp = int(matrix[0, 0]), int(matrix[0, 1])
    fn, tp = int(matrix[1, 0]), int(matrix[1, 1])
    truth = [0] * (tn + fp) + [1] * (fn + tp)
    prediction = [0] * tn + [1] * fp + [0] * fn + [1] * tp
    report = multiclass_report(truth, prediction, DISTRACTION_CLASSES)
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "accuracy": report["accuracy"],
        "macro_f1": report["macro_f1"],
        "fpr": 1.0 - specificity,
        "mcc": mcc(truth, prediction),
    }


def distraction_title(matrix, prefix) -> str:
    report = binary_report(matrix)
    return (f"{prefix}\nacc={report['accuracy']:.3f}  "
            f"macro-F1={report['macro_f1']:.3f}  FPR={report['fpr']:.3f}  "
            f"MCC={report['mcc']:.3f}  n={int(matrix.sum())}")


def save(figure, stem):
    figure.savefig(OUT_DIR / f"{stem}.png", dpi=220, bbox_inches="tight",
                   facecolor="white")
    figure.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"  {stem}.png")


def distraction_matrices(folds_to_run) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    rows = load_manifest()
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    eye_features, eye_has = load_dense_features("eye224", len(rows))
    mouth_features, mouth_has = load_dense_features("mouth224", len(rows))
    device = torch.device("cpu")

    baseline = np.zeros((2, 2), dtype=np.int64)
    improved = np.zeros((2, 2), dtype=np.int64)
    records = []
    for fold in folds_to_run:
        print(f"  distraction fold {fold}: extracting scores")
        data = v2_fold(fold, rows, folds, eye_features, eye_has,
                       mouth_features, mouth_has, device)
        view = data["views"]["distracted"]
        variants = build_variants(
            view["tune_rows"], view["tune_scores"],
            view["test_rows"], view["test_scores"],
            view["tune_mask"], view["tune_y"],
            WARMUP_FRAMES, HALF_LIFE_FRAMES,
        )
        inner_z, test_z, grid, fixed = variants["z_causal_expanding"]
        cut = choose_cut("balacc", view["tune_y"][view["tune_mask"]],
                         inner_z[view["tune_mask"]], grid, fixed, view["prior"])

        official = float(data["official"]["distracted"])
        mask = view["test_mask"]
        truth = view["test_y"][mask]
        pred_base = (view["test_scores"][mask] >= official).astype(np.int64)
        pred_new = (test_z[mask] >= cut).astype(np.int64)
        for value, base, new in zip(truth, pred_base, pred_new):
            baseline[int(value), int(base)] += 1
            improved[int(value), int(new)] += 1
            records.append({"fold": fold, "y": int(value),
                            "pred_baseline": int(base), "pred_causal_z_balacc": int(new),
                            "threshold_baseline": official,
                            "threshold_causal_z_balacc": float(cut)})
    del eye_features, eye_has, mouth_features, mouth_has
    return baseline, improved, records


def main() -> None:
    global OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=str, default="1,2,3,4,5")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    OUT_DIR = args.out
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    drowsy_rows = load_csv(RESULTS_DIR / "drowsiness_realtime" / "records.csv")
    drowsy_base_rows = [row for row in drowsy_rows if row["protocol"] == STATE_BASELINE]
    drowsy_new_rows = [row for row in drowsy_rows if row["protocol"] == STATE_PRIMARY]
    if not drowsy_base_rows or not drowsy_new_rows:
        raise SystemExit("missing drowsiness real-time records")

    drowsy_base = matrix_from(drowsy_base_rows, "state_true", "state_pred", STATE_CLASSES)
    drowsy_new = matrix_from(drowsy_new_rows, "state_true", "state_pred", STATE_CLASSES)

    folds_to_run = [int(value) for value in args.folds.split(",") if value.strip()]
    dist_base, dist_new, dist_records = distraction_matrices(folds_to_run)
    with (OUT_DIR / "distraction_records_causal.csv").open("w", newline="",
                                                           encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dist_records[0].keys()))
        writer.writeheader()
        writer.writerows(dist_records)

    with (OUT_DIR / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "protocol", "accuracy", "macro_f1", "fpr", "mcc", "n"])
        for task, label, matrix, rows in (
            ("drowsiness", "official_raw_f1", drowsy_base, drowsy_base_rows),
            ("drowsiness", STATE_PRIMARY, drowsy_new, drowsy_new_rows),
        ):
            report = multiclass_report(
                [STATE_CLASSES.index(row["state_true"]) for row in rows],
                [STATE_CLASSES.index(row["state_pred"]) for row in rows],
                STATE_CLASSES)
            writer.writerow([task, label, f"{report['accuracy']:.4f}",
                             f"{report['macro_f1']:.4f}", f"{state_fpr(rows):.4f}",
                             "", int(matrix.sum())])
        for label, matrix in (("official_raw_f1", dist_base),
                              ("z_causal_expanding_balacc", dist_new)):
            report = binary_report(matrix)
            writer.writerow(["distraction", label, f"{report['accuracy']:.4f}",
                             f"{report['macro_f1']:.4f}", f"{report['fpr']:.4f}",
                             f"{report['mcc']:.4f}", int(matrix.sum())])

    print("Writing pooled pair")
    figure, axes = plt.subplots(2, 2, figsize=(11.8, 9.8))
    panel(axes[0, 0], drowsy_base, STATE_CLASSES,
          state_title(drowsy_base, drowsy_base_rows,
                      "Drowsiness — official raw + F1"), "#2f6fa8")
    panel(axes[0, 1], drowsy_new, STATE_CLASSES,
          state_title(drowsy_new, drowsy_new_rows,
                      "Drowsiness — real-time layer"), STATE_ACCENT)
    panel(axes[1, 0], dist_base, DISTRACTION_CLASSES,
          distraction_title(dist_base, "Distraction — official raw + F1"), "#2f6fa8")
    panel(axes[1, 1], dist_new, DISTRACTION_CLASSES,
          distraction_title(dist_new, "Distraction — causal z + BalAcc"), DIST_ACCENT)
    figure.suptitle("New decision-layer confusion matrices (rows = true, columns = predicted)",
                    fontsize=13.5, fontweight="bold", y=0.98)
    figure.text(0.5, 0.012,
                "Pooled out-of-fold matrices. Drowsiness: 3-class, real-time primary = causal "
                "raw smoothed drowsy score with an inner-validation F1/FPR<=0.05 threshold; yawning uses causal expanding z with F1/FPR<=0.05. "
                "Distraction: binary, causal expanding z + balanced-accuracy threshold. "
                "Cell text: count / row-normalised percentage.",
                ha="center", va="bottom", fontsize=8.4, color="#444444")
    figure.tight_layout(rect=(0, 0.03, 1, 0.955))
    save(figure, "summary_new_decision_matrices")

    print("Writing individual panels")
    for stem, matrix, labels, title, accent in (
        ("drowsiness_official", drowsy_base, STATE_CLASSES,
         state_title(drowsy_base, drowsy_base_rows, "Drowsiness — official raw + F1"), "#2f6fa8"),
        ("drowsiness_realtime", drowsy_new, STATE_CLASSES,
         state_title(drowsy_new, drowsy_new_rows, "Drowsiness — real-time layer"), STATE_ACCENT),
        ("distraction_official", dist_base, DISTRACTION_CLASSES,
         distraction_title(dist_base, "Distraction — official raw + F1"), "#2f6fa8"),
        ("distraction_causal_z_balacc", dist_new, DISTRACTION_CLASSES,
         distraction_title(dist_new, "Distraction — causal z + BalAcc"), DIST_ACCENT),
    ):
        figure, axis = plt.subplots(figsize=(6.0, 5.3))
        panel(axis, matrix, labels, title, accent)
        figure.tight_layout()
        save(figure, stem)

    print("\nDone")
    print(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
