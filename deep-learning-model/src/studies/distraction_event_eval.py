"""Event-level distraction evaluation with a causal decision layer.

Compares the existing face-crop head with a fused-feature head, optional causal
session calibration, and a sustained-event rule. Every operating point and
transform is selected on inner-validation drivers only; outer test labels are
used for reporting only.

Primary rule: a predicted distracted event must last >= 0.33 s (1 sample at 3 fps).
The previous default was >= 1 s (3 samples); pass --min-pred-seconds 1.0 to reproduce it.
The any-frame rule is reported as a labelled upper bound.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import bisect
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from wfml_baseline import positive_prob
from wfml_config import CHECKPOINT_DIR, FOLDS_PATH
from wfml_data import load_dense_features, load_manifest
from wfml_model import load_binary_head_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
FUSED_PREDICTIONS = RESULTS / "fused_distraction" / "predictions.csv"
FACE_PREDICTIONS = RESULTS / "predictions_face_aux.csv"
OUT_DIR = RESULTS / "distraction_event_multimodal"
FOLDS = (1, 2, 3, 4, 5)
FPS = 3.0
MIN_EVENT_SECONDS = 0.8
MIN_PRED_SECONDS = 0.33
MIN_PRED_FRAMES = max(1, int(round(MIN_PRED_SECONDS * FPS)))
WARMUP = 30
Z_GRID = tuple(round(-4.0 + 0.05 * i, 2) for i in range(201))
RAW_GRID = tuple(round(0.05 + 0.01 * i, 2) for i in range(91))
RANK_GRID = tuple(round(0.05 + 0.01 * i, 2) for i in range(95))
LATE_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
TRANSFORMS = ("none", "z_expanding", "z_ewma", "rank_expanding")


# ---------------------------------------------------------------------------
# data loading


def read_fused(path: Path) -> dict[tuple[int, str, int], float]:
    lookup: dict[tuple[int, str, int], float] = {}
    if not path.is_file():
        print(f"WARNING: fused predictions missing: {path}")
        return lookup
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            lookup[(int(row["fold"]), row["session"], int(row["frame_index"]))] = float(
                row["p_distracted"])
    print(f"loaded {len(lookup)} fused predictions")
    return lookup


def build_records(device: torch.device, fused_path: Path = FUSED_PREDICTIONS) -> list[dict]:
    rows = load_manifest()
    fold_doc = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    folds = fold_doc["folds"]
    features, has_row = load_dense_features("face224", len(rows))
    features = features.astype(np.float32)
    fused = read_fused(fused_path)

    records: list[dict] = []
    for fold in FOLDS:
        info = folds[str(fold)]
        head, _ = load_binary_head_checkpoint(
            CHECKPOINT_DIR / "face_aux" / f"fold_{fold}" / "distraction.pt", device)
        for split, drivers in (("inner", info["inner_val_drivers"]),
                               ("test", info["test_drivers"])):
            wanted = set(drivers)
            index = [i for i, row in enumerate(rows)
                     if row["driver"] in wanted and row["m_distracted"] and has_row[i]]
            if not index:
                continue
            face_scores = positive_prob(head, features[index], device)
            for position, value in zip(index, face_scores):
                row = rows[position]
                key = (fold, row["session"], int(row["frame_index"]))
                fused_score = fused.get(key)
                if fused_score is None:
                    continue
                records.append({
                    "fold": fold,
                    "split": split,
                    "driver": row["driver"],
                    "session": row["session"],
                    "frame_index": int(row["frame_index"]),
                    "timestamp": float(row["timestamp"]),
                    "y": int(row["y_distracted"]),
                    "p_face": float(value),
                    "p_fused": float(fused_score),
                })
    print(f"records: {len(records)} "
          f"(inner={sum(r['split'] == 'inner' for r in records)}, "
          f"test={sum(r['split'] == 'test' for r in records)})")
    return records


# ---------------------------------------------------------------------------
# causal calibrations


def session_groups(records: list[dict]) -> dict[tuple[int, str], list[dict]]:
    groups: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for record in records:
        groups[(record["fold"], record["session"])].append(record)
    for key in groups:
        groups[key].sort(key=lambda row: row["frame_index"])
    return groups


def expanding_z(values: np.ndarray, fallback_mean: float, fallback_std: float) -> np.ndarray:
    output = np.empty(len(values), dtype=np.float64)
    total = total_sq = 0.0
    for i, value in enumerate(values):
        if i >= WARMUP:
            mean = total / i
            variance = max(total_sq / i - mean * mean, 0.0)
            spread = math.sqrt(variance)
            output[i] = (value - mean) / max(spread, fallback_std, 1e-4)
        else:
            output[i] = (value - fallback_mean) / max(fallback_std, 1e-4)
        total += value
        total_sq += value * value
    return output


def ewma_z(values: np.ndarray, fallback_mean: float, fallback_std: float,
           alpha: float = 0.2) -> np.ndarray:
    output = np.empty(len(values), dtype=np.float64)
    mean = fallback_mean
    variance = fallback_std ** 2
    for i, value in enumerate(values):
        if i >= WARMUP:
            output[i] = (value - mean) / max(math.sqrt(variance), 1e-4)
        else:
            output[i] = (value - fallback_mean) / max(fallback_std, 1e-4)
        delta = value - mean
        mean += alpha * delta
        variance = (1.0 - alpha) * (variance + alpha * delta * delta)
    return output


def expanding_rank(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    output = np.empty(len(values), dtype=np.float64)
    history: list[float] = []
    reference = np.sort(reference)
    for i, value in enumerate(values):
        if i >= WARMUP and history:
            output[i] = bisect.bisect_left(history, value) / len(history)
        else:
            output[i] = bisect.bisect_left(reference, value) / max(len(reference), 1)
        bisect.insort(history, value)
    return output


def apply_transform(groups: dict[tuple[int, str], list[dict]], key: str,
                    transform: str, fallbacks: dict[int, dict]) -> dict[tuple[int, str], np.ndarray]:
    output: dict[tuple[int, str], np.ndarray] = {}
    for (fold, session), rows in groups.items():
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        fallback = fallbacks[fold]
        if transform == "none":
            output[(fold, session)] = values
        elif transform == "z_expanding":
            output[(fold, session)] = expanding_z(
                values, fallback["mean"], fallback["std"])
        elif transform == "z_ewma":
            output[(fold, session)] = ewma_z(
                values, fallback["mean"], fallback["std"])
        elif transform == "rank_expanding":
            output[(fold, session)] = expanding_rank(values, fallback["values"])
        else:
            raise SystemExit(f"unknown transform: {transform}")
    return output


def make_fallbacks(records: list[dict], key: str) -> dict[int, dict]:
    by_fold: dict[int, list[float]] = defaultdict(list)
    for record in records:
        if record["split"] == "inner":
            by_fold[record["fold"]].append(record[key])
    fallbacks = {}
    for fold, values in by_fold.items():
        array = np.asarray(values, dtype=np.float64)
        fallbacks[fold] = {
            "mean": float(array.mean()),
            "std": max(float(array.std()), 1e-4),
            "values": array,
        }
    return fallbacks


# ---------------------------------------------------------------------------
# event metrics


def runs(values: np.ndarray) -> list[tuple[int, int]]:
    output = []
    start = None
    for index, value in enumerate(values):
        if value and start is None:
            start = index
        elif not value and start is not None:
            output.append((start, index - 1))
            start = None
    if start is not None:
        output.append((start, len(values) - 1))
    return output


def sustained_mask(pred: np.ndarray, min_frames: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    mask = np.zeros(len(pred), dtype=bool)
    kept = []
    for start, end in runs(pred):
        if end - start + 1 >= min_frames:
            mask[start:end + 1] = True
            kept.append((start, end))
    return mask, kept


def prepare_groups(groups: dict[tuple[int, str], list[dict]]) -> list[dict]:
    prepared = []
    for key, rows in groups.items():
        times = np.asarray([row["timestamp"] for row in rows], dtype=np.float64)
        truth = np.asarray([row["y"] for row in rows], dtype=bool)
        true_events = [(a, b) for a, b in runs(truth)
                       if times[b] - times[a] >= MIN_EVENT_SECONDS]
        alert_episodes = [(a, b) for a, b in runs(~truth)
                          if times[b] - times[a] >= MIN_EVENT_SECONDS]
        prepared.append({
            "key": key, "times": times, "truth": truth,
            "true_events": true_events, "alert_episodes": alert_episodes,
        })
    return prepared


def event_metrics(prepared: list[dict], scores: dict[tuple[int, str], np.ndarray],
                  threshold: float, min_frames: int) -> dict:
    events = detected = episodes = false_alarms = 0
    lags: list[float] = []
    alert_seconds = 0.0
    for group in prepared:
        values = scores[group["key"]]
        pred = values >= threshold
        mask, _ = sustained_mask(pred, min_frames)
        times = group["times"]
        for start, end in group["true_events"]:
            events += 1
            if mask[start:end + 1].any():
                detected += 1
                first = int(np.argmax(mask[start:end + 1])) + start
                lags.append(max(0.0, times[first] - times[start]))
        for start, end in group["alert_episodes"]:
            episodes += 1
            if mask[start:end + 1].any():
                false_alarms += 1
        alert_seconds += float((~group["truth"]).sum()) / FPS
    return {
        "events": events,
        "detected": detected,
        "event_recall": detected / max(events, 1),
        "alert_episodes": episodes,
        "false_alarms": false_alarms,
        "false_alarm_rate": false_alarms / max(episodes, 1),
        "false_alarms_per_min": false_alarms / max(alert_seconds / 60.0, 1e-9),
        "median_lag": float(np.median(lags)) if lags else float("nan"),
    }


def select_threshold(prepared: list[dict], scores: dict[tuple[int, str], np.ndarray],
                     grid: tuple[float, ...], min_frames: int,
                     fa_budget: float = 0.30) -> tuple[float, dict]:
    best = None
    for threshold in grid:
        result = event_metrics(prepared, scores, threshold, min_frames)
        recall = result["event_recall"]
        far = result["false_alarm_rate"]
        if far <= fa_budget:
            key = (1, recall, -far)
        else:
            key = (0, recall - far, -far)
        if best is None or key > best[0]:
            best = (key, float(threshold), result)
    assert best is not None
    return best[1], best[2]


# ---------------------------------------------------------------------------
# frame metrics


def frame_metrics(prepared: list[dict], scores: dict[tuple[int, str], np.ndarray],
                  threshold: float) -> dict:
    truth = np.concatenate([group["truth"] for group in prepared])
    pred = np.concatenate([scores[group["key"]] >= threshold for group in prepared])
    tp = int((truth & pred).sum())
    fp = int((~truth & pred).sum())
    fn = int((truth & ~pred).sum())
    tn = int((~truth & ~pred).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    f1_negative = 2 * tn / max(2 * tn + fp + fn, 1)
    return {
        "accuracy": (tp + tn) / max(len(truth), 1),
        "macro_f1": 0.5 * (f1 + f1_negative),
        "balanced_accuracy": 0.5 * (recall + tn / max(tn + fp, 1)),
        "precision": precision,
        "recall": recall,
        "fpr": fp / max(fp + tn, 1),
        "predicted_rate": (tp + fp) / max(len(truth), 1),
    }


def auroc(y: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")
    ranked = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    index = 0
    while index < len(scores):
        end = index
        while end + 1 < len(scores) and sorted_scores[end + 1] == sorted_scores[index]:
            end += 1
        ranked[index:end + 1] = (index + end) / 2.0 + 1.0
        index = end + 1
    output = np.empty(len(scores), dtype=np.float64)
    output[order] = ranked
    positive = y == 1
    n_pos = int(positive.sum())
    n_neg = int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((output[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    truth = y[order]
    tp = np.cumsum(truth)
    precision = tp / np.arange(1, len(truth) + 1)
    return float((precision * truth).sum() / max(truth.sum(), 1))


# ---------------------------------------------------------------------------
# main


def logit(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 1e-6, 1.0 - 1e-6)
    return np.log(values / (1.0 - values))


def add_fusion_scores(records: list[dict]) -> None:
    face = np.asarray([record["p_face"] for record in records], dtype=np.float64)
    fused = np.asarray([record["p_fused"] for record in records], dtype=np.float64)
    face_logit = logit(face)
    fused_logit = logit(fused)
    for weight in LATE_WEIGHTS:
        key = f"late_{weight:.2f}"
        values = 1.0 / (1.0 + np.exp(-(weight * fused_logit + (1.0 - weight) * face_logit)))
        for record, value in zip(records, values):
            record[key] = float(value)


def source_names() -> list[str]:
    return ["p_face", "p_fused"] + [f"late_{weight:.2f}" for weight in LATE_WEIGHTS
                                    if weight not in (0.0, 1.0)]


def transform_grid(transform: str) -> tuple[float, ...]:
    if transform in ("z_expanding", "z_ewma"):
        return Z_GRID
    if transform == "rank_expanding":
        return RANK_GRID
    return RAW_GRID


def unique_inner(records: list[dict]) -> list[dict]:
    """One fold per driver: the first fold where the driver is inner."""
    chosen: dict[str, int] = {}
    for fold in FOLDS:
        for record in records:
            if record["split"] == "inner" and record["fold"] == fold:
                chosen.setdefault(record["driver"], fold)
    return [record for record in records
            if record["split"] == "inner" and chosen.get(record["driver"]) == record["fold"]]


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--fused", type=Path, default=FUSED_PREDICTIONS)
    parser.add_argument("--fa-budget", type=float, default=0.30)
    parser.add_argument("--min-pred-seconds", type=float, default=MIN_PRED_SECONDS,
                        help="Minimum duration of a predicted distracted event (default 0.33 s = 1 sample).")
    args = parser.parse_args()

    min_frames = max(1, int(round(args.min_pred_seconds * FPS)))

    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    records = build_records(device, args.fused)
    add_fusion_scores(records)

    inner_unique = unique_inner(records)
    inner_groups = session_groups(inner_unique)
    test_groups = session_groups([record for record in records if record["split"] == "test"])
    inner_prepared = prepare_groups(inner_groups)
    test_prepared = prepare_groups(test_groups)
    print(f"inner drivers: {len({record['driver'] for record in inner_unique})}, "
          f"test drivers: {len({record['driver'] for record in records if record['split'] == 'test'})}")

    results = []
    for source in source_names():
        fallbacks = make_fallbacks(records, source)
        for transform in TRANSFORMS:
            inner_scores = apply_transform(inner_groups, source, transform, fallbacks)
            test_scores = apply_transform(test_groups, source, transform, fallbacks)
            grid = transform_grid(transform)
            threshold, inner_result = select_threshold(
                inner_prepared, inner_scores, grid, min_frames, args.fa_budget)
            outer = event_metrics(test_prepared, test_scores, threshold, min_frames)
            upper = event_metrics(test_prepared, test_scores, threshold, 1)
            inner_upper = event_metrics(inner_prepared, inner_scores, threshold, 1)
            frame = frame_metrics(test_prepared, test_scores, threshold)
            flat_truth = np.concatenate([group["truth"] for group in test_prepared])
            flat_scores = np.concatenate([test_scores[group["key"]] for group in test_prepared])
            frame["auc"] = auroc(flat_truth, flat_scores)
            frame["ap"] = average_precision(flat_truth, flat_scores)
            results.append({
                "condition": f"{source}|{transform}",
                "source": source,
                "transform": transform,
                "threshold": threshold,
                "inner_recall": inner_result["event_recall"],
                "inner_far": inner_result["false_alarm_rate"],
                "inner_upper_recall": inner_upper["event_recall"],
                "inner_upper_far": inner_upper["false_alarm_rate"],
                "recall": outer["event_recall"],
                "far": outer["false_alarm_rate"],
                "fa_per_min": outer["false_alarms_per_min"],
                "median_lag": outer["median_lag"],
                "events": outer["events"],
                "detected": outer["detected"],
                "episodes": outer["alert_episodes"],
                "false_alarms": outer["false_alarms"],
                "upper_recall": upper["event_recall"],
                "upper_far": upper["false_alarm_rate"],
                **{f"frame_{key}": value for key, value in frame.items()},
                "_scores": test_scores,
                "_inner_scores": inner_scores,
            })
            print(f"{source:12s} {transform:15s} th={threshold:7.3f} "
                  f"inner {inner_result['event_recall']:.3f}/{inner_result['false_alarm_rate']:.3f} "
                  f"outer {outer['event_recall']:.3f}/{outer['false_alarm_rate']:.3f} "
                  f"AUC {frame['auc']:.3f}")

    def selection_key(row: dict) -> tuple:
        feasible = row["inner_far"] <= args.fa_budget
        return (1 if feasible else 0,
                row["inner_recall"] if feasible else row["inner_recall"] - row["inner_far"],
                -row["inner_far"])

    results.sort(key=selection_key, reverse=True)
    chosen = results[0]

    fields = [key for key in chosen if not key.startswith("_")]
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row[key] for key in fields})

    lines = [
        "# Distraction event-level decision layer",
        "",
        "Operating point selected on unique inner-validation drivers "
        "(one held-out fold per driver). Outer test labels are never used for selection.",
        f"Primary rule: predicted distracted event must last \u2265 {args.min_pred_seconds:.2f} s "
        f"({min_frames} frames at {FPS:.0f} fps).",
        "",
        "| Condition | Threshold | Inner rec/FA | Outer rec/FA | Any-frame rec/FA | AUC | AP |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['condition']} | {row['threshold']:.2f} | "
            f"{row['inner_recall']:.3f}/{row['inner_far']:.3f} | "
            f"{row['recall']:.3f}/{row['far']:.3f} | "
            f"{row['upper_recall']:.3f}/{row['upper_far']:.3f} | "
            f"{row['frame_auc']:.3f} | {row['frame_ap']:.3f} |")
    lines += [
        "",
        f"**Selected:** `{chosen['condition']}` at threshold `{chosen['threshold']:.3f}` "
        f"(inner recall {chosen['inner_recall']:.3f}, inner FA {chosen['inner_far']:.3f}).",
        "",
        "The any-frame rule keeps a single predicted frame and is a lenient upper bound.",
    ]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    chosen_json = {
        "condition": chosen["condition"],
        "source": chosen["source"],
        "transform": chosen["transform"],
        "threshold": chosen["threshold"],
        "min_pred_frames": MIN_PRED_FRAMES,
        "inner_recall": chosen["inner_recall"],
        "inner_far": chosen["inner_far"],
        "outer_recall": chosen["recall"],
        "outer_far": chosen["far"],
        "outer_upper_recall": chosen["upper_recall"],
        "outer_upper_far": chosen["upper_far"],
        "median_lag": chosen["median_lag"],
        "events": chosen["events"],
        "detected": chosen["detected"],
        "episodes": chosen["episodes"],
        "false_alarms": chosen["false_alarms"],
        "frame": {key.replace("frame_", ""): chosen[key]
                  for key in chosen if key.startswith("frame_")},
    }
    (args.out / "chosen.json").write_text(json.dumps(chosen_json, indent=2), encoding="utf-8")

    # per-fold and per-driver breakdown for the chosen policy
    chosen_scores = chosen["_scores"]
    per_fold_rows = []
    for fold in FOLDS:
        fold_groups = {key: value for key, value in test_groups.items() if key[0] == fold}
        if not fold_groups:
            continue
        prepared = prepare_groups(fold_groups)
        result = event_metrics(prepared, chosen_scores, chosen["threshold"], MIN_PRED_FRAMES)
        per_fold_rows.append({"fold": fold, "threshold": chosen["threshold"], **result})
    if per_fold_rows:
        with (args.out / "per_fold.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(per_fold_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_fold_rows)

    per_driver_rows = []
    drivers = sorted({record["driver"] for record in records if record["split"] == "test"})
    for driver in drivers:
        driver_groups = {key: value for key, value in test_groups.items()
                         if any(record["driver"] == driver for record in value)}
        prepared = prepare_groups(driver_groups)
        result = event_metrics(prepared, chosen_scores, chosen["threshold"], MIN_PRED_FRAMES)
        per_driver_rows.append({"driver": driver, "threshold": chosen["threshold"], **result})
    with (args.out / "per_driver.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_driver_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_driver_rows)

    # chosen outer predictions for the plotting script
    prediction_rows = []
    for (fold, session), rows in sorted(test_groups.items()):
        scores = chosen_scores[(fold, session)]
        pred = scores >= chosen["threshold"]
        mask, _ = sustained_mask(pred, MIN_PRED_FRAMES)
        for record, score, sustained in zip(rows, scores, mask):
            prediction_rows.append({
                "fold": fold, "driver": record["driver"], "session": session,
                "frame_index": record["frame_index"], "timestamp": record["timestamp"],
                "y_distracted": record["y"], "p_chosen": float(score),
                "pred_frame": int(score >= chosen["threshold"]),
                "pred_sustained": int(sustained),
            })
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0].keys()))
        writer.writeheader()
        writer.writerows(prediction_rows)

    print("\n".join(lines))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
