"""E4: data-size probe for the observable distraction target.

Trains the B2 linear probe on nested subsets of the training drivers and
reports the learning curve on the fixed scoped test.  This tests whether the
current 10 training drivers are the limiting factor; the inner drivers and the
outer-test set never change.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_diagnosis_learning_curve.py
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
OUT_CSV = OUT_DIR / "learning_curve.csv"
OUT_MD = OUT_DIR / "learning_curve.md"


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
    parser.add_argument("--sizes", type=str, default="4,7,10")
    parser.add_argument("--variants", type=str, default="B2_linear_obs,B3_mlp_obs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    sizes = [int(value) for value in args.sizes.split(",") if value.strip()]
    variants = [value.strip() for value in args.variants.split(",") if value.strip()]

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

    scorable = {
        (row["session"], int(row["frame_index"])): (
            int(m_scorable[i]), int(y_unobs[i]))
        for i, row in enumerate(rows)
    }
    all_drivers = set(fold_doc["drivers"])
    summary: list[dict] = []
    for variant in variants:
        config = dd.VARIANTS[variant]
        target = config["target"]
        y_target = y_full if target == "full" else y_obs
        loss_mask = np.ones(len(rows), dtype=np.int64) if target == "full" else m_scorable
        for size in sizes:
            inner_records: dict[int, list[dict]] = {}
            test_records: list[dict] = []
            train_counts = []
            for fold in (1, 2, 3, 4, 5):
                info = fold_doc["folds"][str(fold)]
                train_drivers = sorted(all_drivers
                                       - set(info["test_drivers"])
                                       - set(info["inner_val_drivers"]))
                subset = set(train_drivers[:size])
                print(f"\n=== {variant} size={size} fold={fold} "
                      f"train_drivers={sorted(subset)} ===")
                model, model_info, _ = dd.train_model(
                    x, y_target, loss_mask, rows, fold_doc, fold,
                    int(config["hidden"]), args, device,
                    train_drivers_override=subset,
                )
                _, inner_idx, test_idx = dd.fold_indices(rows, fold_doc, fold)
                inner_raw = dd.predict(model, torch.from_numpy(x[inner_idx]), device)
                test_raw = dd.predict(model, torch.from_numpy(x[test_idx]), device)
                inner_part = dd.records_from_scores(
                    rows, inner_idx, inner_raw, "inner", variant, target, fold)
                test_part = dd.records_from_scores(
                    rows, test_idx, test_raw, "test", variant, target, fold)
                inner_records[fold] = inner_part
                test_records.extend(test_part)
                train_counts.append(model_info["train_rows"])
            global_thresholds = select_thresholds(global_inner(inner_records), scorable)
            fold_summary = evaluate(test_records, scorable, global_thresholds,
                                    "global", variant)
            for row in fold_summary:
                summary.append({
                    "variant": variant,
                    "train_drivers": size,
                    **{key: value for key, value in row.items()},
                })
            train_rows = int(round(stats.mean(train_counts))) if train_counts else 0
            print(f"  size={size}: mean train rows {train_rows}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "# Data-size probe",
        "",
        "B2/B3 are retrained on the first `k` training drivers of each fold "
        "(sorted driver IDs, nested). The inner drivers, test drivers, features, "
        "target and scoped threshold protocol are unchanged. The last point "
        "(`k=10`) is the full training set for this split.",
        "",
        "| Variant | Train drivers | Operating point | Threshold | Frame macro-F1 | Frame recall | Event recall | Within 1 s | FA rate |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in variants:
        for size in sizes:
            subset = [row for row in summary
                      if row["variant"] == variant and row["train_drivers"] == size
                      and row["operating_point"] == "scoped_f1"]
            if not subset:
                continue
            def pair(key: str) -> str:
                mean, sd = mean_sd([float(row[key]) for row in subset])
                return f"{mean:.3f} +/- {sd:.3f}"
            lines.append(
                f"| {variant} | {size} | scoped_f1 | "
                f"{stats.mean([float(row['threshold']) for row in subset]):.2f} | "
                f"{pair('frame_macro_f1')} | {pair('frame_recall')} | "
                f"{pair('event_event_recall')} | {pair('event_within_1s')} | "
                f"{pair('event_false_alarm_rate')} |")
    (OUT_MD).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_MD}")


if __name__ == "__main__":
    main()
