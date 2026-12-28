"""Step 3a: five-seed ensemble of the observable linear probe.

Trains B2 observable linear with five seeds on each 5-fold split, averages the
scores, and evaluates at the scoped inner-selected threshold.  TTA is added by
``distraction_ensemble_tta_eval.py`` if the TTA features have been extracted.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_ensemble_eval.py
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
OUT_PRED = OUT_DIR / "ensemble_predictions.csv"
OUT_SUMMARY = OUT_DIR / "ensemble_summary.csv"
OUT_MD = OUT_DIR / "ensemble_summary.md"
OUT_TRAINING = OUT_DIR / "ensemble_training.json"
MODEL = "B2_ensemble5"
SEEDS = (42, 43, 44, 45, 46)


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
    parser.add_argument("--seeds", type=str, default=",".join(map(str, SEEDS)))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]

    rows, x, y_full, y_obs, m_scorable, y_unobs, y_action, y_gaze = dd.load_dataset()
    dd.y_full_global = y_full
    dd.y_obs_global = y_obs
    dd.m_scorable_global = m_scorable
    dd.y_unobs_global = y_unobs
    dd.y_action_global = y_action
    dd.y_gaze_global = y_gaze
    fold_doc = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    device = torch.device(args.device)

    scorable = {
        (row["session"], int(row["frame_index"])): (
            int(m_scorable[i]), int(y_unobs[i]))
        for i, row in enumerate(rows)
    }

    all_records: list[dict] = []
    training = {"seeds": {}}
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        args.seed = seed
        print(f"\n=== seed {seed} ===", flush=True)
        training["seeds"][str(seed)] = {}
        for fold in (1, 2, 3, 4, 5):
            print(f"  fold {fold}", flush=True)
            model, info, _ = dd.train_model(
                x, y_obs, m_scorable, rows, fold_doc, fold, 0, args, device,
            )
            _, inner_idx, test_idx = dd.fold_indices(rows, fold_doc, fold)
            inner_raw = dd.predict(model, torch.from_numpy(x[inner_idx]), device)
            test_raw = dd.predict(model, torch.from_numpy(x[test_idx]), device)
            for split, indices, raw in (("inner", inner_idx, inner_raw),
                                        ("test", test_idx, test_raw)):
                records = dd.records_from_scores(
                    rows, indices, raw, split, MODEL, "observable", fold)
                for record in records:
                    record["seed"] = seed
                all_records.extend(records)
            training["seeds"][str(seed)][str(fold)] = info

    # Average p_raw and p_smooth per frame across seeds.
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for record in all_records:
        key = (record["fold"], record["split"], record["session"],
               record["frame_index"])
        grouped[key].append(record)
    ensemble_records = []
    for key, records in grouped.items():
        base = dict(records[0])
        base["model"] = MODEL
        base["seed"] = -1
        base["p_raw"] = float(np.mean([record["p_raw"] for record in records]))
        base["p_smooth"] = float(np.mean([record["p_smooth"] for record in records]))
        ensemble_records.append(base)

    inner_records: dict[int, list[dict]] = defaultdict(list)
    test_records: list[dict] = []
    for record in ensemble_records:
        if record["split"] == "inner":
            inner_records[record["fold"]].append(record)
        else:
            test_records.append(record)

    thresholds = select_thresholds(global_inner(inner_records), scorable)
    summary = evaluate(test_records, scorable, thresholds, "global", MODEL)
    per_fold = {fold: select_thresholds(inner, scorable)
                for fold, inner in inner_records.items()}
    for record in ensemble_records:
        if record["split"] == "test":
            record["threshold_inner_f1"] = per_fold[record["fold"]]["scoped_f1"]
            record["threshold_inner_fpr05"] = per_fold[record["fold"]]["scoped_fpr05"]
            record["threshold_inner_fpr10"] = per_fold[record["fold"]]["scoped_fpr10"]

    with OUT_PRED.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["model", "target", "seed", "fold", "driver", "session",
                      "frame_index", "timestamp", "split", "y_distracted",
                      "y_observable", "m_scorable", "y_unobservable", "y_action",
                      "y_gaze", "p_raw", "p_smooth", "threshold_inner_f1",
                      "threshold_inner_fpr05", "threshold_inner_fpr10"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ensemble_records)
    with OUT_SUMMARY.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    OUT_TRAINING.write_text(json.dumps(training, indent=2, default=float),
                            encoding="utf-8")

    lines = [
        "# Five-seed ensemble",
        "",
        f"Seeds: {', '.join(map(str, seeds))}. Scores are averaged before "
        "thresholding. Thresholds are selected on inner drivers only.",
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
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_MD}")


if __name__ == "__main__":
    main()
