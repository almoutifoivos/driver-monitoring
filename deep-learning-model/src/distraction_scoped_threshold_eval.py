"""Scoped inner-threshold selection for the distraction branch.

Target: only distraction events that are fully observable from the face
camera. Radio, texting, reach-side and reach-backseat are excluded, as are
events that contain any of those actions (mixed events).

Thresholds are selected on inner drivers against the scoped target:
    scoped_f1          max frame macro-F1
    scoped_fpr05       max frame recall subject to FPR <= 0.05
    scoped_fpr10       max frame recall subject to FPR <= 0.10
    scoped_event_fa30  max event recall subject to FA episodes <= 0.30

Both per-fold and global (one fold per driver) thresholds are reported, then
applied to the outer test folds. No test labels are used for selection.

Reference inner scores are recomputed from the saved ``face_aux`` heads so the
current branch can be scored without retraining. Optional variant predictions
must contain both ``inner`` and ``test`` rows (as written by the current
``distraction_improve.py``).

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\build_distraction_aux_labels.py --skip-extract
    ..\\venv-dl\\Scripts\\python.exe src\\distraction_scoped_threshold_eval.py
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as stats
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from distraction_improve import WINDOW
from alarm_rule import scored_frame, selection_scoring
from distraction_observable_eval import (
    frame_metrics,
    load_reference,
    load_scorable,
    scoped_event_metrics,
)
from wfml_baseline import positive_prob
from wfml_config import CHECKPOINT_DIR, FOLDS_PATH, RESULTS_DIR, THRESHOLD_GRID
from wfml_data import load_dense_features, load_manifest
from wfml_metrics import smooth_by_session
from wfml_model import load_binary_head_checkpoint

OUT_DIR = RESULTS_DIR / "distraction_improve"
AUX = OUT_DIR / "aux_labels.csv"
VARIANT_PREDICTIONS = OUT_DIR / "scoped_variants" / "predictions.csv"
OUT_MD = OUT_DIR / "scoped_threshold_summary.md"
OUT_CSV = OUT_DIR / "scoped_threshold_summary.csv"
OPERATING_POINTS = ("scoped_f1", "scoped_fpr05", "scoped_fpr10", "scoped_event_fa30")


def mean_sd(values: list[float]) -> tuple[float, float]:
    clean = [value for value in values if value == value]
    if not clean:
        return float("nan"), float("nan")
    if len(clean) == 1:
        return clean[0], 0.0
    return float(stats.mean(clean)), float(stats.stdev(clean))


def inner_scores(device: torch.device) -> dict[int, list[dict]]:
    """Recompute the face_aux inner scores from the saved fold heads."""
    rows = load_manifest()
    features, has_row = load_dense_features("face224", len(rows))
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))["folds"]
    output: dict[int, list[dict]] = {}
    for fold in sorted(folds, key=int):
        inner_drivers = set(folds[fold]["inner_val_drivers"])
        index = [
            i for i, row in enumerate(rows)
            if row["driver"] in inner_drivers and row["m_distracted"] and has_row[i]
        ]
        if not index:
            continue
        head, _ = load_binary_head_checkpoint(
            CHECKPOINT_DIR / "face_aux" / f"fold_{fold}" / "distraction.pt", device)
        scores = positive_prob(head, features[index], device)
        inner_rows = [rows[i] for i in index]
        smooth = smooth_by_session(inner_rows, scores, WINDOW)
        records = []
        for row, value in zip(inner_rows, smooth):
            records.append({
                "fold": int(fold),
                "driver": row["driver"],
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "p_smooth": float(value),
            })
        output[int(fold)] = records
    return output


def scoped_rows(rows: list[dict], scorable: dict[tuple[str, int], tuple[int, int]]):
    kept = []
    for row in rows:
        m_scorable, unobservable = scorable.get(
            (row["session"], row["frame_index"]), (1, 0))
        if not m_scorable:
            continue
        if row["y_distracted"] == 1 and unobservable:
            continue
        kept.append(row)
    return kept


def choose_frame_threshold(rows: list[dict],
                           scorable: dict[tuple[str, int], tuple[int, int]],
                           budget: float | None, metric: str) -> tuple[float, dict]:
    rows = scoped_rows(rows, scorable)
    y = np.asarray([row["y_distracted"] for row in rows], dtype=np.int64)
    scores = np.asarray([row["p_smooth"] for row in rows], dtype=np.float64)
    best = None
    for cut in THRESHOLD_GRID:
        pred = (scores >= cut).astype(np.int64)
        report = frame_metrics(y, pred, scores)
        if budget is not None and report["fpr"] > budget:
            continue
        value = report["macro_f1"] if metric == "f1" else report["recall"]
        key = (value, -report["fpr"])
        if best is None or key > best[0]:
            best = (key, float(cut), report)
    return (best[1], best[2]) if best is not None else (1.0, {})


@selection_scoring()
def choose_event_threshold(rows: list[dict],
                           scorable: dict[tuple[str, int], tuple[int, int]],
                           fa_budget: float) -> tuple[float, dict]:
    scores = np.asarray([row["p_smooth"] for row in rows], dtype=np.float64)
    best = None
    for cut in THRESHOLD_GRID:
        pred = (scores >= cut).astype(np.int64)
        report = scoped_event_metrics(rows, pred, scorable, strict=True)
        if report["false_alarm_rate"] > fa_budget:
            continue
        key = (report["event_recall"], -report["false_alarm_rate"])
        if best is None or key > best[0]:
            best = (key, float(cut), report)
    return (best[1], best[2]) if best is not None else (1.0, {})


def global_inner(inner_by_fold: dict[int, list[dict]]) -> list[dict]:
    """All rows from the first fold in which each driver is inner."""
    chosen: dict[str, int] = {}
    for fold in sorted(inner_by_fold):
        for row in inner_by_fold[fold]:
            chosen.setdefault(row["driver"], fold)
    output = []
    for fold in sorted(inner_by_fold):
        for row in inner_by_fold[fold]:
            if chosen.get(row["driver"]) == fold:
                output.append(row)
    return output


@selection_scoring()
def select_thresholds(rows: list[dict],
                      scorable: dict[tuple[str, int], tuple[int, int]]) -> dict:
    return {
        "scoped_f1": choose_frame_threshold(rows, scorable, None, "f1")[0],
        "scoped_fpr05": choose_frame_threshold(rows, scorable, 0.05, "recall")[0],
        "scoped_fpr10": choose_frame_threshold(rows, scorable, 0.10, "recall")[0],
        "scoped_event_fa30": choose_event_threshold(rows, scorable, 0.30)[0],
    }


def evaluate(rows: list[dict], scorable: dict[tuple[str, int], tuple[int, int]],
             thresholds: dict[str, float], threshold_scope: str,
             model: str) -> list[dict]:
    output = []
    for fold in sorted({row["fold"] for row in rows}):
        fold_rows = [row for row in rows if row["fold"] == fold]
        if not fold_rows:
            continue
        scores = np.asarray([row["p_smooth"] for row in fold_rows], dtype=np.float64)
        for operating_point in OPERATING_POINTS:
            cut = thresholds[operating_point]
            pred = (scores >= cut).astype(np.int64)
            values = [
                scorable.get((row["session"], row["frame_index"]), (1, 0))
                for row in fold_rows
            ]
            mask = np.asarray([value[0] for value in values], dtype=bool)
            unobservable = np.asarray([value[1] for value in values], dtype=bool)
            keep = np.where(scored_frame(mask, unobservable))[0]
            if not len(keep):
                continue
            y = np.asarray([row["y_distracted"] for row in fold_rows], dtype=np.int64)[keep]
            frame = frame_metrics(y, pred[keep], scores[keep])
            event = scoped_event_metrics(fold_rows, pred, scorable)
            output.append({
                "model": model,
                "threshold_scope": threshold_scope,
                "operating_point": operating_point,
                "fold": fold,
                "threshold": cut,
                **{f"frame_{key}": value for key, value in frame.items()},
                **{f"event_{key}": value for key, value in event.items()},
            })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--variants", type=str, default="",
                        help="Optional comma list of variant names from the variant predictions file.")
    args = parser.parse_args()

    scorable = load_scorable()
    device = torch.device(args.device)
    summary: list[dict] = []
    chosen: dict[str, dict] = {}

    reference_inner = inner_scores(device)
    reference_test, _ = load_reference()
    global_rows = global_inner(reference_inner)
    thresholds = {
        "per_fold": {fold: select_thresholds(rows, scorable)
                     for fold, rows in reference_inner.items()},
        "global": select_thresholds(global_rows, scorable),
    }
    chosen["face_aux_reference"] = thresholds
    for threshold_scope in ("per_fold", "global"):
        if threshold_scope == "per_fold":
            for fold in sorted(thresholds["per_fold"]):
                fold_test = [row for row in reference_test if row["fold"] == fold]
                summary += evaluate(fold_test, scorable, thresholds["per_fold"][fold],
                                    f"per_fold", "face_aux_reference")
        else:
            summary += evaluate(reference_test, scorable, thresholds["global"],
                                "global", "face_aux_reference")

    if args.variants and VARIANT_PREDICTIONS.is_file():
        rows = list(csv.DictReader(VARIANT_PREDICTIONS.open(newline="", encoding="utf-8")))
        wanted = {name.strip() for name in args.variants.split(",") if name.strip()}
        for variant in sorted({row["variant"] for row in rows if row["variant"] in wanted}):
            variant_rows = [row for row in rows if row["variant"] == variant]
            inner = []
            test = []
            for row in variant_rows:
                record = {
                    "fold": int(row["fold"]),
                    "driver": row["driver"],
                    "session": row["session"],
                    "frame_index": int(row["frame_index"]),
                    "timestamp": float(row["timestamp"]),
                    "y_distracted": int(row["y_distracted"]),
                    "p_smooth": float(row["p_smooth"]),
                }
                (inner if row["split"] == "inner" else test).append(record)
            inner_by_fold: dict[int, list[dict]] = defaultdict(list)
            for row in inner:
                inner_by_fold[row["fold"]].append(row)
            global_rows = global_inner(inner_by_fold)
            thresholds = {
                "per_fold": {fold: select_thresholds(rows, scorable)
                             for fold, rows in inner_by_fold.items()},
                "global": select_thresholds(global_rows, scorable),
            }
            chosen[variant] = thresholds
            for threshold_scope in ("per_fold", "global"):
                if threshold_scope == "per_fold":
                    for fold in sorted(thresholds["per_fold"]):
                        fold_test = [row for row in test if row["fold"] == fold]
                        summary += evaluate(fold_test, scorable, thresholds["per_fold"][fold],
                                            f"per_fold", variant)
                else:
                    summary += evaluate(test, scorable, thresholds["global"],
                                        "global", variant)

    if not summary:
        raise SystemExit("no results")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "scoped_thresholds.json").write_text(
        json.dumps(chosen, indent=2, default=float), encoding="utf-8")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "# Scoped inner-threshold evaluation",
        "",
        "Target: fully observable distraction only. Radio, texting, reach-side "
        "and reach-backseat are excluded; events that contain any of them (mixed "
        "events) are excluded. Negative frames and alert episodes are unchanged.",
        "",
        "Thresholds are selected on inner drivers for the scoped target. "
        "`per_fold` uses each fold's inner drivers; `global` pools one fold per "
        "driver. No outer-test labels are used for selection.",
        "",
        "| Model | Threshold scope | Operating point | Threshold | Frame macro-F1 | Frame recall | Frame FPR | Event recall | Within 1 s | FA rate | Scored events | All events |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    pairs = []
    for row in summary:
        key = (row["model"], row["threshold_scope"])
        if key not in pairs:
            pairs.append(key)
    for model, threshold_scope in pairs:
        for operating_point in OPERATING_POINTS:
            subset = [row for row in summary
                      if row["model"] == model and row["threshold_scope"] == threshold_scope
                      and row["operating_point"] == operating_point]
            if not subset:
                continue
            def pair(key: str) -> str:
                mean, sd = mean_sd([float(row[key]) for row in subset])
                return f"{mean:.3f} +/- {sd:.3f}"
            scored = sum(int(row["event_events"]) for row in subset)
            total = sum(int(row["event_events_total"]) for row in subset)
            lines.append(
                f"| {model} | {threshold_scope} | {operating_point} | "
                f"{stats.mean([float(row['threshold']) for row in subset]):.2f} | "
                f"{pair('frame_macro_f1')} | {pair('frame_recall')} | "
                f"{pair('frame_fpr')} | {pair('event_event_recall')} | "
                f"{pair('event_within_1s')} | {pair('event_false_alarm_rate')} | "
                f"{scored} | {total} |")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_MD}")


if __name__ == "__main__":
    main()
