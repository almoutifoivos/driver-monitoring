"""Face-crop distraction: raw vs causal z-score, with validation thresholds.

Thresholds are selected on the inner-validation drivers of each fold and then
applied to that fold's outer-test drivers. No outer-test labels are used for
threshold selection.

Conditions compared:
* raw probability, fixed 0.5 (current final report)
* raw probability, inner-validation F1 / balanced-accuracy / FPR-budget thresholds
* causal expanding per-session z, same inner-validation criteria
* transductive whole-session z, reported as an upper bound only
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from wfml_baseline import positive_prob
from wfml_config import CHECKPOINT_DIR, FOLDS_PATH, THRESHOLD_GRID
from wfml_data import load_dense_features, load_manifest
from wfml_metrics import auroc, average_precision, best_threshold, multiclass_report
from wfml_model import load_binary_head_checkpoint
from wfml_normalized_eval import Z_GRID, normalize_by_session, smooth_by_session

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
OUT_DIR = RESULTS / "distraction_face_threshold"
WINDOW = 2
WARMUP = 30
CLASSES = ("alert", "distracted")
FOLDS = (1, 2, 3, 4, 5)


def causal_z(rows, scores, fallback_mean, fallback_std, warmup=WARMUP):
    output = np.asarray(scores, dtype=np.float64).copy()
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["session"]].append(index)
    for indices in groups.values():
        indices = sorted(indices, key=lambda i: int(rows[i]["frame_index"]))
        total = total_sq = 0.0
        seen = 0
        for index in indices:
            value = float(output[index])
            if seen >= warmup and seen >= 2:
                mean = total / seen
                variance = max(total_sq / seen - mean * mean, 0.0)
                spread = math.sqrt(variance)
                if spread < 1e-4:
                    spread = fallback_std
                output[index] = (value - mean) / spread
            else:
                output[index] = (value - fallback_mean) / fallback_std
            total += value
            total_sq += value * value
            seen += 1
    return output


def tune_f1_fpr(y, scores, grid, budget):
    best_f1 = -1.0
    best_cut = 0.5
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    for cut in grid:
        pred = (scores >= cut).astype(np.int64)
        tp = int(((y == 1) & (pred == 1)).sum())
        fp = int(((y == 0) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum())
        tn = int(((y == 0) & (pred == 0)).sum())
        fpr = fp / max(fp + tn, 1)
        if fpr > budget:
            continue
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        if f1 > best_f1:
            best_f1 = f1
            best_cut = float(cut)
    return best_cut


def tune(y, scores, grid, metric):
    y = np.asarray(y, dtype=np.int64)
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return 0.5
    cut, _ = best_threshold(y, scores, grid, metric=metric)
    return float(cut)


def metrics(y, scores, threshold):
    y = np.asarray(y, dtype=np.int64)
    pred = (np.asarray(scores, dtype=np.float64) >= threshold).astype(np.int64)
    report = multiclass_report(y, pred, CLASSES)
    matrix = np.asarray(report["confusion_matrix"], dtype=np.int64)
    tn, fp = int(matrix[0, 0]), int(matrix[0, 1])
    fn, tp = int(matrix[1, 0]), int(matrix[1, 1])
    return {
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro_f1"]),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "fpr": fp / max(fp + tn, 1),
        "auc": auroc(y, scores),
        "ap": average_precision(y, scores),
    }


def fmt(pair):
    return f"{pair[0]:.3f} ± {pair[1]:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    device = get_device = torch.device(args.device)

    rows = load_manifest()
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))["folds"]
    features, has_row = load_dense_features("face224", len(rows))
    features = features.astype(np.float32)

    conditions = ["raw_050", "raw_f1", "raw_bal", "raw_fpr05", "raw_fpr10",
                  "z_f1", "z_bal", "z_fpr05", "z_fpr10", "z_session_f1"]
    records = {condition: [] for condition in conditions}
    baseline = []
    thresholds = []

    for fold in FOLDS:
        info = folds[str(fold)]
        inner_rows = [rows[i] for i in range(len(rows))
                      if rows[i]["driver"] in info["inner_val_drivers"]
                      and rows[i]["m_distracted"] and has_row[i]]
        test_rows = [rows[i] for i in range(len(rows))
                     if rows[i]["driver"] in info["test_drivers"]
                     and rows[i]["m_distracted"] and has_row[i]]
        inner_idx = [i for i in range(len(rows))
                     if rows[i]["driver"] in info["inner_val_drivers"]
                     and rows[i]["m_distracted"] and has_row[i]]
        test_idx = [i for i in range(len(rows))
                    if rows[i]["driver"] in info["test_drivers"]
                    and rows[i]["m_distracted"] and has_row[i]]

        head, _ = load_binary_head_checkpoint(
            CHECKPOINT_DIR / "face_aux" / f"fold_{fold}" / "distraction.pt", device)
        inner_smooth = smooth_by_session(
            inner_rows, positive_prob(head, features[inner_idx], device), WINDOW)
        test_smooth = smooth_by_session(
            test_rows, positive_prob(head, features[test_idx], device), WINDOW)

        inner_y = np.asarray([row["y_distracted"] for row in inner_rows], dtype=np.int64)
        test_y = np.asarray([row["y_distracted"] for row in test_rows], dtype=np.int64)

        inner_mean = float(inner_smooth.mean())
        inner_std = max(float(inner_smooth.std()), 1e-4)
        inner_z = causal_z(inner_rows, inner_smooth, inner_mean, inner_std)
        test_z = causal_z(test_rows, test_smooth, inner_mean, inner_std)
        inner_session_z = normalize_by_session(inner_rows, inner_smooth)
        test_session_z = normalize_by_session(test_rows, test_smooth)

        cuts = {
            "raw_050": 0.5,
            "raw_f1": tune(inner_y, inner_smooth, THRESHOLD_GRID, "f1"),
            "raw_bal": tune(inner_y, inner_smooth, THRESHOLD_GRID, "balanced_accuracy"),
            "raw_fpr05": tune_f1_fpr(inner_y, inner_smooth, THRESHOLD_GRID, 0.05),
            "raw_fpr10": tune_f1_fpr(inner_y, inner_smooth, THRESHOLD_GRID, 0.10),
            "z_f1": tune(inner_y, inner_z, Z_GRID, "f1"),
            "z_bal": tune(inner_y, inner_z, Z_GRID, "balanced_accuracy"),
            "z_fpr05": tune_f1_fpr(inner_y, inner_z, Z_GRID, 0.05),
            "z_fpr10": tune_f1_fpr(inner_y, inner_z, Z_GRID, 0.10),
            "z_session_f1": tune(inner_y, inner_session_z, Z_GRID, "f1"),
        }
        thresholds.append({"fold": fold, **{k: round(v, 4) for k, v in cuts.items()}})

        scores = {
            "raw_050": test_smooth, "raw_f1": test_smooth, "raw_bal": test_smooth,
            "raw_fpr05": test_smooth, "raw_fpr10": test_smooth,
            "z_f1": test_z, "z_bal": test_z, "z_fpr05": test_z, "z_fpr10": test_z,
            "z_session_f1": test_session_z,
        }
        majority = 1 if inner_y.mean() >= 0.5 else 0
        for condition in conditions:
            records[condition].append(metrics(test_y, scores[condition], cuts[condition]))
        baseline.append(metrics(test_y, test_y * 0 + majority, 0.5))

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "thresholds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(thresholds[0].keys()))
        writer.writeheader()
        writer.writerows(thresholds)

    summary = []
    labels = {
        "raw_050": "Raw, fixed 0.5",
        "raw_f1": "Raw, inner F1",
        "raw_bal": "Raw, inner balanced acc.",
        "raw_fpr05": "Raw, inner FPR <= 5%",
        "raw_fpr10": "Raw, inner FPR <= 10%",
        "z_f1": "Causal z, inner F1",
        "z_bal": "Causal z, inner balanced acc.",
        "z_fpr05": "Causal z, inner FPR <= 5%",
        "z_fpr10": "Causal z, inner FPR <= 10%",
        "z_session_f1": "Whole-session z, inner F1 (upper bound)",
    }
    for condition in conditions + ["baseline"]:
        folds_metrics = records[condition] if condition != "baseline" else baseline
        entry = {"condition": labels.get(condition, "Majority baseline")}
        for key in ("accuracy", "macro_f1", "precision", "recall", "fpr", "auc", "ap"):
            values = [float(row[key]) for row in folds_metrics]
            entry[f"{key}_mean"] = stats.mean(values)
            entry[f"{key}_sd"] = stats.stdev(values)
        summary.append(entry)

    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "# Distraction face-crop: raw vs causal z-score",
        "",
        "Thresholds are tuned on the inner-validation drivers of each fold and",
        "applied to the outer-test drivers. No outer-test labels are used.",
        "",
        "| Condition | Accuracy | Macro-F1 | Precision | Recall | FPR | AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['condition']} | {fmt((row['accuracy_mean'], row['accuracy_sd']))} | "
            f"{fmt((row['macro_f1_mean'], row['macro_f1_sd']))} | "
            f"{fmt((row['precision_mean'], row['precision_sd']))} | "
            f"{fmt((row['recall_mean'], row['recall_sd']))} | "
            f"{fmt((row['fpr_mean'], row['fpr_sd']))} | "
            f"{fmt((row['auc_mean'], row['auc_sd']))} |"
        )
    lines += [
        "",
        "The whole-session z row is transductive (uses future frames) and is",
        "reported only as an upper bound. The causal z row uses only past frames",
        "with a 30-frame warm-up and inner-validation fallback statistics.",
    ]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
