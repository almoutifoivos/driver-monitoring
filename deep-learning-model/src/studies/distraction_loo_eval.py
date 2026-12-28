"""Step 2: leave-one-driver-out evaluation of the observable linear probe.

Each of the 14 drivers is held out as test.  One other driver is used as inner
validation for early stopping and threshold selection, leaving 12 training
drivers (+20% versus the 5-fold protocol's 10).  This is a supplementary
data-efficiency check, not a replacement for the pre-registered 5-fold table.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_loo_eval.py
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

import distraction_diagnosis as dd
from distraction_scoped_threshold_eval import evaluate, global_inner, select_thresholds
from wfml_config import FOLDS_PATH, RESULTS_DIR

OUT_DIR = RESULTS_DIR / "distraction_diagnosis"
OUT_PRED = OUT_DIR / "loo_predictions.csv"
OUT_SUMMARY = OUT_DIR / "loo_summary.csv"
OUT_MD = OUT_DIR / "loo_summary.md"
OUT_THRESHOLDS = OUT_DIR / "loo_thresholds.json"
MODEL = "B2_linear_obs_loo"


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
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    rows, x, y_full, y_obs, m_scorable, y_unobs, y_action, y_gaze = dd.load_dataset()
    dd.y_full_global = y_full
    dd.y_obs_global = y_obs
    dd.m_scorable_global = m_scorable
    dd.y_unobs_global = y_unobs
    dd.y_action_global = y_action
    dd.y_gaze_global = y_gaze
    fold_doc_all = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    drivers = sorted(fold_doc_all["drivers"])
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    scorable = {
        (row["session"], int(row["frame_index"])): (
            int(m_scorable[i]), int(y_unobs[i]))
        for i, row in enumerate(rows)
    }

    inner_records: dict[int, list[dict]] = {}
    test_records: list[dict] = []
    for fold, test_driver in enumerate(drivers, 1):
        inner_driver = drivers[(fold) % len(drivers)]
        if inner_driver == test_driver:
            inner_driver = drivers[(fold + 1) % len(drivers)]
        train_drivers = set(drivers) - {test_driver, inner_driver}
        fold_doc = {
            "drivers": drivers,
            "folds": {
                str(fold): {
                    "test_drivers": [test_driver],
                    "inner_val_drivers": [inner_driver],
                }
            },
        }
        print(f"\n=== LOO fold {fold}: test={test_driver} inner={inner_driver} "
              f"train={len(train_drivers)} ===", flush=True)
        model, info, _ = dd.train_model(
            x, y_obs, m_scorable, rows, fold_doc, fold, 0, args, device,
            train_drivers_override=train_drivers,
        )
        _, inner_idx, test_idx = dd.fold_indices(rows, fold_doc, fold)
        inner_raw = dd.predict(model, torch.from_numpy(x[inner_idx]), device)
        test_raw = dd.predict(model, torch.from_numpy(x[test_idx]), device)
        inner_part = dd.records_from_scores(
            rows, inner_idx, inner_raw, "inner", MODEL, "observable", fold)
        test_part = dd.records_from_scores(
            rows, test_idx, test_raw, "test", MODEL, "observable", fold)
        inner_records[fold] = inner_part
        test_records.extend(test_part)
        print(f"  best epoch {info['best_epoch']} inner AUC {info['inner_auc']:.4f} "
              f"train rows {info['train_rows']}", flush=True)

    thresholds = select_thresholds(global_inner(inner_records), scorable)
    summary = evaluate(test_records, scorable, thresholds, "global", MODEL)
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
    OUT_THRESHOLDS.write_text(json.dumps({"global": thresholds, "per_fold": per_fold},
                                         indent=2, default=float), encoding="utf-8")

    lines = [
        "# Leave-one-driver-out evaluation",
        "",
        "Each of the 14 drivers is held out as test; one other driver is inner "
        "validation, leaving 12 training drivers. Thresholds are selected on the "
        "inner driver only. This is a data-efficiency supplement to the 5-fold "
        "protocol, not a replacement.",
        "",
        "| Operating point | Threshold | Frame macro-F1 | Frame recall | Frame FPR | Event recall | Within 1 s | FA rate | Scored events |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['operating_point']} | {float(row['threshold']):.2f} | "
            f"{float(row['frame_macro_f1']):.3f} | {float(row['frame_recall']):.3f} | "
            f"{float(row['frame_fpr']):.3f} | {float(row['event_event_recall']):.3f} | "
            f"{float(row['event_within_1s']):.3f} | "
            f"{float(row['event_false_alarm_rate']):.3f} | {row['event_events']} |")
    lines += [
        "",
        "## Per-driver event recall",
        "",
        "| Fold | Driver | Scored events | Detected | Event recall | FA rate |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in summary:
        if row["operating_point"] != "scoped_f1":
            continue
        driver = drivers[int(row["fold"]) - 1]
        lines.append(
            f"| {row['fold']} | {driver} | {row['event_events']} | "
            f"{row['event_detected']} | {float(row['event_event_recall']):.3f} | "
            f"{float(row['event_false_alarm_rate']):.3f} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_MD}")


if __name__ == "__main__":
    main()
