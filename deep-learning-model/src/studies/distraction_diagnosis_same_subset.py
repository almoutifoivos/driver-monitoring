"""Compare B4 fine-tuning against B2 on the *same* training rows.

B4 uses a CPU row cap, so comparing it to the full-data B2 would confound
capacity with data size.  This script retrains the frozen B2 linear probe on
exactly the rows saved by ``distraction_diagnosis_finetune.py`` and evaluates it
with the same inner rows and scoped threshold protocol.

Run after the fine-tune job::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_diagnosis_same_subset.py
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
from pathlib import Path

import numpy as np
import torch

import distraction_diagnosis as dd
from distraction_scoped_threshold_eval import evaluate, global_inner, select_thresholds
from distraction_diagnosis_finetune import stratified_sample
from wfml_config import FOLDS_PATH, RESULTS_DIR

OUT_DIR = RESULTS_DIR / "distraction_diagnosis"
TRAINING = OUT_DIR / "finetune_training.json"
OUT_PRED = OUT_DIR / "same_subset_predictions.csv"
OUT_SUMMARY = OUT_DIR / "same_subset_summary.csv"
OUT_MD = OUT_DIR / "same_subset_summary.md"


def mean_sd(values: list[float]) -> tuple[float, float]:
    clean = [value for value in values if math.isfinite(value)]
    if not clean:
        return float("nan"), float("nan")
    if len(clean) == 1:
        return clean[0], 0.0
    return float(stats.mean(clean)), float(stats.stdev(clean))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-inner", type=int, default=1500)
    parser.add_argument("--max-train", type=int, default=4000)
    parser.add_argument("--folds", type=str, default="1,2,3,4,5")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    training = json.loads(TRAINING.read_text(encoding="utf-8")) if TRAINING.is_file() else {}
    rows, x, y_full, y_obs, m_scorable, y_unobs, y_action, y_gaze = dd.load_dataset()
    dd.y_full_global = y_full
    dd.y_obs_global = y_obs
    dd.m_scorable_global = m_scorable
    dd.y_unobs_global = y_unobs
    dd.y_action_global = y_action
    dd.y_gaze_global = y_gaze
    fold_doc = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    folds = [int(value) for value in args.folds.split(",") if value.strip()]
    if training:
        folds = sorted(int(value) for value in training["folds"])
    else:
        # Reconstruct the deterministic B4 subset if the fine-tune job has not
        # written its training log yet.
        training = {"folds": {}}
        for fold in folds:
            train_pool = dd.fold_indices(rows, fold_doc, fold)[0]
            train_pool = train_pool[m_scorable[train_pool] == 1]
            sample_pos = stratified_sample(
                [rows[i] for i in train_pool], y_obs[train_pool],
                args.max_train, args.seed + fold)
            training["folds"][str(fold)] = {
                "train_row_indices": [int(i) for i in train_pool[sample_pos]]
            }

    scorable = {
        (row["session"], int(row["frame_index"])): (
            int(m_scorable[i]), int(y_unobs[i]))
        for i, row in enumerate(rows)
    }
    inner_records: dict[int, list[dict]] = {}
    test_records: list[dict] = []
    for fold in sorted(int(value) for value in training["folds"]):
        record = training["folds"][str(fold)]
        train_idx = np.asarray(record["train_row_indices"], dtype=np.int64)
        _, inner_pool, test_idx = dd.fold_indices(rows, fold_doc, fold)
        inner_pool = inner_pool[(m_scorable[inner_pool] == 1)
                                & (y_unobs[inner_pool] == 0)]
        inner_pos = stratified_sample(
            [rows[i] for i in inner_pool], y_full[inner_pool],
            args.max_inner, args.seed + 100 + fold)
        inner_idx = inner_pool[inner_pos]
        print(f"\n=== B2 same-subset fold {fold}: train={len(train_idx)} "
              f"inner={len(inner_idx)} ===", flush=True)
        model, info, _ = dd.train_model(
            x, y_obs, m_scorable, rows, fold_doc, fold, 0, args, device,
            train_indices_override=train_idx,
        )
        inner_raw = dd.predict(model, torch.from_numpy(x[inner_idx]), device)
        test_raw = dd.predict(model, torch.from_numpy(x[test_idx]), device)
        inner_part = dd.records_from_scores(
            rows, inner_idx, inner_raw, "inner", "B2_same_subset", "observable", fold)
        test_part = dd.records_from_scores(
            rows, test_idx, test_raw, "test", "B2_same_subset", "observable", fold)
        inner_records[fold] = inner_part
        test_records.extend(test_part)
        print(f"  fold {fold}: best epoch {info['best_epoch']} "
              f"inner AUC {info['inner_auc']:.4f}", flush=True)

    global_thresholds = select_thresholds(global_inner(inner_records), scorable)
    summary = evaluate(test_records, scorable, global_thresholds, "global",
                       "B2_same_subset")
    per_fold = {fold: select_thresholds(inner, scorable)
                for fold, inner in inner_records.items()}
    for record in test_records:
        record["threshold_inner_f1"] = per_fold[record["fold"]]["scoped_f1"]
        record["threshold_inner_fpr05"] = per_fold[record["fold"]]["scoped_fpr05"]
        record["threshold_inner_fpr10"] = per_fold[record["fold"]]["scoped_fpr10"]
    with OUT_PRED.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["model", "target", "fold", "driver", "session", "frame_index",
                      "timestamp", "split", "y_distracted", "y_observable",
                      "m_scorable", "y_unobservable", "y_action", "y_gaze",
                      "p_raw", "p_smooth", "threshold_inner_f1",
                      "threshold_inner_fpr05", "threshold_inner_fpr10"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([record for fold in sorted(inner_records)
                          for record in inner_records[fold]] + test_records)
    with OUT_SUMMARY.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "# B2 vs B4 on the same training subset",
        "",
        "B2 is the frozen linear probe retrained on exactly the rows used by the "
        "B4 fine-tune job. Inner rows and the threshold protocol match B4.",
        "",
        "| Operating point | Threshold | Frame macro-F1 | Frame recall | Frame FPR | Event recall | Within 1 s | FA rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['operating_point']} | {float(row['threshold']):.2f} | "
            f"{float(row['frame_macro_f1']):.3f} | {float(row['frame_recall']):.3f} | "
            f"{float(row['frame_fpr']):.3f} | {float(row['event_event_recall']):.3f} | "
            f"{float(row['event_within_1s']):.3f} | "
            f"{float(row['event_false_alarm_rate']):.3f} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_MD}")


if __name__ == "__main__":
    main()
