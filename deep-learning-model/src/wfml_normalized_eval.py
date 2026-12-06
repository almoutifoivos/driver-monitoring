"""Per-session normalised state and distraction evaluation (frozen protocol).

See ``results/normalized_eval/preregistration.md``. This script:

1. Loads the per-fold heads and cached features for WF-ML and V2.
2. Recomputes the official raw predictions as a reproduction check.
3. Repeats the evaluation with a per-session z-score of the smoothed scores.
4. Tunes thresholds on inner-validation drivers only, in both conditions.
5. Writes per-driver / per-fold tables and a figure under
   ``results/normalized_eval/``.

State (alert / drowsy / yawning) and distraction (alert / distracted) use the
same per-session z-score. For distraction the score is the smoothed distracted
probability (the fused eye + mouth score for V2), normalised per session.

It never reads labels when computing the normalisation, and it never tunes
anything on the outer-test drivers.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from wfml_config import (
    CHECKPOINT_DIR,
    FOLDS_PATH,
    RESULTS_DIR,
    SAMPLE_FPS,
    SMOOTH_SECONDS,
    THRESHOLD_GRID,
)
from wfml_data import load_dense_features, load_manifest, predict_logits
from wfml_metrics import (
    average_precision,
    auroc,
    best_threshold,
    multiclass_report,
    smooth_by_session,
)
from wfml_model import load_binary_head_checkpoint, load_head_checkpoint
from wfml_baseline import positive_prob, primary_indices
from wfml_train import primary_rows, true_state

WINDOW = max(1, int(round(SMOOTH_SECONDS * SAMPLE_FPS)))
Z_GRID = tuple(round(-5.0 + 0.01 * index, 2) for index in range(1001))
MIN_SESSION_ROWS = 10
STD_FLOOR = 1e-4
STATE_CLASSES = ("alert", "drowsy", "yawning")
STATE_INDEX = {name: index for index, name in enumerate(STATE_CLASSES)}
DISTRACTION_CLASSES = ("alert", "distracted")
DISTRACTION_INDEX = {name: index for index, name in enumerate(DISTRACTION_CLASSES)}
OUT_DIR = RESULTS_DIR / "normalized_eval"
ARM_LABELS = {"wfml": "Whole frame CNN", "v2": "Multi crop CNN"}


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))


def normalize_by_session(rows: list[dict], scores: np.ndarray) -> np.ndarray:
    """Per-session z-score. Uses scores only, never labels."""
    output = np.asarray(scores, dtype=np.float64).copy()
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["session"], []).append(index)
    for indices in groups.values():
        if len(indices) < MIN_SESSION_ROWS:
            continue
        values = output[indices]
        spread = float(values.std())
        if spread < STD_FLOOR:
            continue
        output[indices] = (values - float(values.mean())) / spread
    return output


def tune_threshold(rows: list[dict], scores: np.ndarray, label: str,
                   grid: tuple[float, ...]) -> float:
    mask_field = f"m_{label}"
    selected = [index for index, row in enumerate(rows) if row[mask_field]]
    if not selected:
        return 0.5
    truth = np.asarray([rows[index][f"y_{label}"] for index in selected], dtype=np.int64)
    if truth.sum() == 0:
        return 0.5
    cut, _ = best_threshold(truth, np.asarray(scores)[selected], grid)
    return float(cut)


def v2_fold_thresholds(fold: int) -> dict:
    """Officially tuned raw thresholds and fusion weight for a V2 fold."""
    path = RESULTS_DIR / "training_v2.json"
    if not path.is_file():
        return {"distracted": 0.5, "fusion_weight": 0.5}
    data = json.loads(path.read_text(encoding="utf-8"))
    thresholds = data["folds"][str(fold)]["thresholds"]
    return {
        "distracted": float(thresholds.get("distracted", 0.5)),
        "fusion_weight": float(thresholds.get("fusion_weight", 0.5)),
    }


def derive_state(p_drowsy: float, p_yawning: float, t_drowsy: float,
                 t_yawning: float) -> str:
    if p_yawning >= t_yawning:
        return "yawning"
    if p_drowsy >= t_drowsy:
        return "drowsy"
    return "alert"


def task_of(row: dict) -> str:
    return "distraction" if row["m_distraction"] else "state"


def wfml_fold(fold: int, rows: list[dict], folds: dict, features: np.ndarray,
              has_view: np.ndarray, device: torch.device
              ) -> tuple[list[dict], list[dict], dict, list[dict]]:
    info = folds["folds"][str(fold)]
    inner_drivers = list(info["inner_val_drivers"])
    test_drivers = list(info["test_drivers"])

    inner_idx = [index for index in primary_rows(rows, inner_drivers) if has_view[index]]
    test_idx = [index for index in primary_rows(rows, test_drivers) if has_view[index]]
    inner_rows = [rows[index] for index in inner_idx]
    test_rows = [rows[index] for index in test_idx]

    head, checkpoint = load_head_checkpoint(CHECKPOINT_DIR / "wfml" / f"fold_{fold}.pt", device)
    inner_probs = sigmoid(predict_logits(head, features[inner_idx], device))
    test_probs = sigmoid(predict_logits(head, features[test_idx], device))

    inner_smooth = np.column_stack([
        smooth_by_session(inner_rows, inner_probs[:, label], WINDOW) for label in range(3)
    ])
    test_smooth = np.column_stack([
        smooth_by_session(test_rows, test_probs[:, label], WINDOW) for label in range(3)
    ])
    inner_norm = np.column_stack([
        normalize_by_session(inner_rows, inner_smooth[:, label]) for label in range(3)
    ])
    test_norm = np.column_stack([
        normalize_by_session(test_rows, test_smooth[:, label]) for label in range(3)
    ])

    raw_d = tune_threshold(inner_rows, inner_smooth[:, 0], "drowsy", THRESHOLD_GRID)
    raw_y = tune_threshold(inner_rows, inner_smooth[:, 1], "yawning", THRESHOLD_GRID)
    norm_d = tune_threshold(inner_rows, inner_norm[:, 0], "drowsy", Z_GRID)
    norm_y = tune_threshold(inner_rows, inner_norm[:, 1], "yawning", Z_GRID)

    stored = checkpoint.get("thresholds", {})
    raw_dist = float(stored.get("distracted", 0.5))
    norm_dist = tune_threshold(inner_rows, inner_norm[:, 2], "distracted", Z_GRID)
    threshold_info = {
        "fold": fold,
        "raw_drowsy": raw_d, "raw_yawning": raw_y,
        "norm_drowsy": norm_d, "norm_yawning": norm_y,
        "raw_distracted": raw_dist, "norm_distracted": norm_dist,
        "checkpoint_drowsy": stored.get("drowsy"),
        "checkpoint_yawning": stored.get("yawning"),
        "checkpoint_distracted": stored.get("distracted"),
        "fusion_weight": None,
    }

    records = []
    sequence = []
    distraction_records = []
    for position, row in enumerate(test_rows):
        if task_of(row) == "state":
            truth = true_state(row, loose=False)
            raw_pred = derive_state(test_smooth[position, 0], test_smooth[position, 1],
                                    raw_d, raw_y)
            norm_pred = derive_state(test_norm[position, 0], test_norm[position, 1],
                                     norm_d, norm_y)
            entry = {
                "arm": "wfml", "fold": fold, "driver": row["driver"],
                "session": row["session"], "frame_index": row["frame_index"],
                "timestamp": row["timestamp"],
                "state_true": truth,
                "pred_raw": raw_pred, "pred_norm": norm_pred,
                "p_drowsy_raw": float(test_smooth[position, 0]),
                "p_yawning_raw": float(test_smooth[position, 1]),
                "p_drowsy_norm": float(test_norm[position, 0]),
                "p_yawning_norm": float(test_norm[position, 1]),
                "y_drowsy": int(row["y_drowsy"]), "m_drowsy": int(row["m_drowsy"]),
                "y_yawning": int(row["y_yawning"]), "m_yawning": int(row["m_yawning"]),
                "m_yawning_loose": int(row["m_yawning_loose"]),
            }
            sequence.append(entry)
            if truth:
                records.append(entry)
            continue
        if not row["m_distracted"]:
            continue
        distraction_records.append({
            "arm": "wfml", "fold": fold, "driver": row["driver"],
            "session": row["session"], "frame_index": row["frame_index"],
            "timestamp": row["timestamp"],
            "y_distracted": int(row["y_distracted"]),
            "m_distracted": int(row["m_distracted"]),
            "p_distracted_raw": float(test_smooth[position, 2]),
            "p_distracted_norm": float(test_norm[position, 2]),
            "pred_raw": "distracted" if test_smooth[position, 2] >= raw_dist else "alert",
            "pred_norm": "distracted" if test_norm[position, 2] >= norm_dist else "alert",
        })
    return records, sequence, threshold_info, distraction_records


def v2_fold(fold: int, rows: list[dict], folds: dict, eye_features: np.ndarray,
            eye_has: np.ndarray, mouth_features: np.ndarray, mouth_has: np.ndarray,
            device: torch.device) -> tuple[list[dict], list[dict], dict, list[dict]]:
    info = folds["folds"][str(fold)]
    inner_drivers = list(info["inner_val_drivers"])
    test_drivers = list(info["test_drivers"])

    inner_base = primary_indices(rows, inner_drivers)
    test_base = primary_indices(rows, test_drivers)

    inner_drowsy = [index for index in inner_base if rows[index]["m_drowsy"] and eye_has[index]]
    mouth_inner = [index for index in inner_base if rows[index]["m_yawning"] and mouth_has[index]]
    inner_eye_rows = [rows[index] for index in inner_drowsy]
    inner_mouth_rows = [rows[index] for index in mouth_inner]

    eye_head, eye_ckpt = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "eye_state.pt", device)
    mouth_head, mouth_ckpt = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "mouth_yawn.pt", device)
    deye_head, _ = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "distraction_eye.pt", device)
    dmouth_head, _ = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "distraction_mouth.pt", device)

    fold_thresholds = v2_fold_thresholds(fold)
    fusion_weight = fold_thresholds["fusion_weight"]
    raw_dist = fold_thresholds["distracted"]

    eye_inner = smooth_by_session(
        inner_eye_rows, positive_prob(eye_head, eye_features[inner_drowsy], device), WINDOW)
    mouth_inner = smooth_by_session(
        inner_mouth_rows, positive_prob(mouth_head, mouth_features[mouth_inner], device), WINDOW)
    eye_inner_norm = normalize_by_session(inner_eye_rows, eye_inner)
    mouth_inner_norm = normalize_by_session(inner_mouth_rows, mouth_inner)

    inner_dist = [index for index in inner_base
                  if rows[index]["m_distracted"] and eye_has[index] and mouth_has[index]]
    inner_dist_rows = [rows[index] for index in inner_dist]
    if inner_dist:
        eye_dist_inner = smooth_by_session(
            inner_dist_rows, positive_prob(deye_head, eye_features[inner_dist], device), WINDOW)
        mouth_dist_inner = smooth_by_session(
            inner_dist_rows, positive_prob(dmouth_head, mouth_features[inner_dist], device), WINDOW)
        fused_inner = (fusion_weight * eye_dist_inner
                       + (1.0 - fusion_weight) * mouth_dist_inner)
        fused_inner_norm = normalize_by_session(inner_dist_rows, fused_inner)
        norm_dist = tune_threshold(inner_dist_rows, fused_inner_norm, "distracted", Z_GRID)
    else:
        norm_dist = 0.5

    test_rows = [rows[index] for index in test_base]
    p_closed = np.zeros(len(test_base), dtype=np.float64)
    p_yawn = np.zeros(len(test_base), dtype=np.float64)
    p_eye_dist = np.zeros(len(test_base), dtype=np.float64)
    p_mouth_dist = np.zeros(len(test_base), dtype=np.float64)
    eye_positions = [position for position, index in enumerate(test_base) if eye_has[index]]
    mouth_positions = [position for position, index in enumerate(test_base) if mouth_has[index]]
    if eye_positions:
        matrix = eye_features[[test_base[position] for position in eye_positions]]
        for position, value in zip(eye_positions, positive_prob(eye_head, matrix, device)):
            p_closed[position] = value
        for position, value in zip(eye_positions, positive_prob(deye_head, matrix, device)):
            p_eye_dist[position] = value
    if mouth_positions:
        matrix = mouth_features[[test_base[position] for position in mouth_positions]]
        for position, value in zip(mouth_positions, positive_prob(mouth_head, matrix, device)):
            p_yawn[position] = value
        for position, value in zip(mouth_positions, positive_prob(dmouth_head, matrix, device)):
            p_mouth_dist[position] = value

    closed_smooth = smooth_by_session(test_rows, p_closed, WINDOW)
    yawn_smooth = smooth_by_session(test_rows, p_yawn, WINDOW)
    closed_norm = normalize_by_session(test_rows, closed_smooth)
    yawn_norm = normalize_by_session(test_rows, yawn_smooth)

    eye_dist_smooth = smooth_by_session(test_rows, p_eye_dist, WINDOW)
    mouth_dist_smooth = smooth_by_session(test_rows, p_mouth_dist, WINDOW)
    dist_smooth = fusion_weight * eye_dist_smooth + (1.0 - fusion_weight) * mouth_dist_smooth
    dist_norm = normalize_by_session(test_rows, dist_smooth)

    raw_d = tune_threshold(inner_eye_rows, eye_inner, "drowsy", THRESHOLD_GRID)
    raw_y = tune_threshold(inner_mouth_rows, mouth_inner, "yawning", THRESHOLD_GRID)
    norm_d = tune_threshold(inner_eye_rows, eye_inner_norm, "drowsy", Z_GRID)
    norm_y = tune_threshold(inner_mouth_rows, mouth_inner_norm, "yawning", Z_GRID)

    threshold_info = {
        "fold": fold,
        "raw_drowsy": raw_d, "raw_yawning": raw_y,
        "norm_drowsy": norm_d, "norm_yawning": norm_y,
        "raw_distracted": raw_dist, "norm_distracted": norm_dist,
        "checkpoint_drowsy": eye_ckpt.get("thresholds", {}).get("drowsy"),
        "checkpoint_yawning": mouth_ckpt.get("thresholds", {}).get("yawning"),
        "checkpoint_distracted": raw_dist,
        "fusion_weight": fusion_weight,
    }

    records = []
    sequence = []
    distraction_records = []
    for position, row in enumerate(test_rows):
        if task_of(row) == "state":
            truth = true_state(row, loose=False)
            raw_pred = derive_state(closed_smooth[position], yawn_smooth[position], raw_d, raw_y)
            norm_pred = derive_state(closed_norm[position], yawn_norm[position], norm_d, norm_y)
            entry = {
                "arm": "v2", "fold": fold, "driver": row["driver"],
                "session": row["session"], "frame_index": row["frame_index"],
                "timestamp": row["timestamp"],
                "state_true": truth,
                "pred_raw": raw_pred, "pred_norm": norm_pred,
                "p_drowsy_raw": float(closed_smooth[position]),
                "p_yawning_raw": float(yawn_smooth[position]),
                "p_drowsy_norm": float(closed_norm[position]),
                "p_yawning_norm": float(yawn_norm[position]),
                "y_drowsy": int(row["y_drowsy"]), "m_drowsy": int(row["m_drowsy"]),
                "y_yawning": int(row["y_yawning"]), "m_yawning": int(row["m_yawning"]),
                "m_yawning_loose": int(row["m_yawning_loose"]),
            }
            sequence.append(entry)
            if truth:
                records.append(entry)
            continue
        if not row["m_distracted"]:
            continue
        distraction_records.append({
            "arm": "v2", "fold": fold, "driver": row["driver"],
            "session": row["session"], "frame_index": row["frame_index"],
            "timestamp": row["timestamp"],
            "y_distracted": int(row["y_distracted"]),
            "m_distracted": int(row["m_distracted"]),
            "p_distracted_raw": float(dist_smooth[position]),
            "p_distracted_norm": float(dist_norm[position]),
            "pred_raw": "distracted" if dist_smooth[position] >= raw_dist else "alert",
            "pred_norm": "distracted" if dist_norm[position] >= norm_dist else "alert",
        })
    return records, sequence, threshold_info, distraction_records


def metrics_for(records: list[dict], field: str) -> dict:
    truth = [STATE_INDEX[row["state_true"]] for row in records]
    prediction = [STATE_INDEX[row[field]] for row in records]
    report = multiclass_report(truth, prediction, STATE_CLASSES)
    per_class = {entry["class"]: entry for entry in report["per_class"]}
    return {
        "n": len(records),
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro_f1"]),
        "drowsy_recall": float(per_class["drowsy"]["recall"]),
        "drowsy_f1": float(per_class["drowsy"]["f1"]),
        "yawn_recall": float(per_class["yawning"]["recall"]),
        "yawn_f1": float(per_class["yawning"]["f1"]),
        "majority": float(max(np.bincount(truth, minlength=3)) / len(truth)),
    }


def distraction_metrics_for(records: list[dict], field: str) -> dict:
    truth = [int(row["y_distracted"]) for row in records]
    prediction = [DISTRACTION_INDEX[row[field]] for row in records]
    report = multiclass_report(truth, prediction, DISTRACTION_CLASSES)
    per_class = {entry["class"]: entry for entry in report["per_class"]}
    return {
        "n": len(records),
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro_f1"]),
        "distracted_recall": float(per_class["distracted"]["recall"]),
        "distracted_f1": float(per_class["distracted"]["f1"]),
        "majority": float(max(np.bincount(truth, minlength=2)) / len(truth)),
        "predicted_distracted_rate": float(np.mean(prediction)),
    }


def ranking_metrics(records: list[dict]) -> dict:
    drowsy_rows = [row for row in records if row["m_drowsy"]]
    yawn_rows = [row for row in records if row["m_yawning"]]
    out = {"ap_drowsy": float("nan"), "auroc_drowsy": float("nan"),
           "ap_yawning": float("nan"), "auroc_yawning": float("nan")}
    if drowsy_rows:
        truth = np.asarray([row["y_drowsy"] for row in drowsy_rows], dtype=np.int64)
        score = np.asarray([row["p_drowsy_raw"] for row in drowsy_rows])
        out["ap_drowsy"] = float(average_precision(truth, score))
        out["auroc_drowsy"] = float(auroc(truth, score))
    if yawn_rows:
        truth = np.asarray([row["y_yawning"] for row in yawn_rows], dtype=np.int64)
        score = np.asarray([row["p_yawning_raw"] for row in yawn_rows])
        out["ap_yawning"] = float(average_precision(truth, score))
        out["auroc_yawning"] = float(auroc(truth, score))
    return out


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    index = 0
    while index < len(values):
        end = index
        while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[index]:
            end += 1
        ranks[order[index:end + 1]] = (index + end + 2) / 2.0
        index = end + 1
    return ranks


def correlation(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) < 3:
        return float("nan"), float("nan")
    pearson = float(np.corrcoef(a, b)[0, 1])
    spearman = float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
    return pearson, spearman


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def official_raw_accuracy() -> dict[tuple[str, str], float]:
    path = RESULTS_DIR / "requested_per_driver.csv"
    if not path.is_file():
        return {}
    mapping = {value: key for key, value in ARM_LABELS.items()}
    out = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            arm = mapping.get(row["arm"])
            if arm is None:
                continue
            out[(arm, row["driver"])] = float(row["State accuracy"])
    return out


def official_raw_distraction() -> dict[tuple[str, str], float]:
    path = RESULTS_DIR / "requested_per_driver.csv"
    if not path.is_file():
        return {}
    mapping = {value: key for key, value in ARM_LABELS.items()}
    out = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            arm = mapping.get(row["arm"])
            if arm is None or not row["Distraction macro-F1"]:
                continue
            out[(arm, row["driver"])] = float(row["Distraction macro-F1"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default="wfml,v2")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]

    device = torch.device(args.device)
    rows = load_manifest()
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    fold_numbers = sorted(int(key) for key in folds["folds"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_records: dict[str, list[dict]] = {}
    all_distraction: dict[str, list[dict]] = {}
    thresholds: list[dict] = []

    for arm in arms:
        print(f"\n=== {arm} ===")
        records: list[dict] = []
        sequence: list[dict] = []
        distraction_records: list[dict] = []
        if arm == "wfml":
            features, has_view = load_dense_features("whole448", len(rows))
            for fold in fold_numbers:
                fold_records, fold_sequence, info, fold_distraction = wfml_fold(
                    fold, rows, folds, features, has_view, device)
                records.extend(fold_records)
                sequence.extend(fold_sequence)
                distraction_records.extend(fold_distraction)
                thresholds.append({"arm": arm, **info})
                print(f"  fold {fold}: {len(fold_records)} state rows, "
                      f"{len(fold_distraction)} distraction rows")
            del features
        elif arm == "v2":
            eye_features, eye_has = load_dense_features("eye224", len(rows))
            mouth_features, mouth_has = load_dense_features("mouth224", len(rows))
            for fold in fold_numbers:
                fold_records, fold_sequence, info, fold_distraction = v2_fold(
                    fold, rows, folds, eye_features, eye_has,
                    mouth_features, mouth_has, device)
                records.extend(fold_records)
                sequence.extend(fold_sequence)
                distraction_records.extend(fold_distraction)
                thresholds.append({"arm": arm, **info})
                print(f"  fold {fold}: {len(fold_records)} state rows, "
                      f"{len(fold_distraction)} distraction rows")
            del eye_features, mouth_features
        else:
            raise SystemExit(f"unknown arm: {arm}")
        all_records[arm] = records
        all_distraction[arm] = distraction_records
        write_csv(OUT_DIR / f"state_sequence_{arm}.csv", sequence, list(sequence[0].keys()))
        write_csv(OUT_DIR / f"distraction_records_{arm}.csv", distraction_records,
                  list(distraction_records[0].keys()))

    write_csv(OUT_DIR / "thresholds.csv", thresholds, list(thresholds[0].keys()))

    official = official_raw_accuracy()
    official_distraction = official_raw_distraction()
    per_driver_rows = []
    per_fold_rows = []
    distraction_driver_rows = []
    distraction_fold_rows = []
    reproduction = []
    distraction_reproduction = []
    arm_driver_rows: dict[str, list[dict]] = {}
    arm_distraction_rows: dict[str, list[dict]] = {}
    summary_lines = [
        "# Per-session normalised state and distraction evaluation",
        "",
        "Protocol: `preregistration.md`. Raw = official rule; norm = per-session z-score.",
        "Thresholds tuned on inner-validation drivers only in both conditions.",
        "The distraction score is normalised with the same per-session rule.",
        "Values are mean ± sample SD (n−1) across drivers.",
        "Raw is the primary protocol. The normalised SD is not comparable: per-session z-scoring",
        "forces mean 0 / SD 1, so the across-driver SD falls by construction.",
        "",
        "**Transductive (not deployable):** the normalised condition uses the score mean/SD of the",
        "whole session, including future frames. It is a sensitivity analysis and an upper bound,",
        "not a real-time result. The causal variants are in `results/drowsiness_realtime/` and",
        "`experiments/distraction_decision_test/`.",
        "",
        "Always-alert baseline: 0.767 ± 0.065 (folds), 0.772 ± 0.083 (drivers).",
        "",
    ]

    for arm in arms:
        records = all_records[arm]
        drivers = sorted({row["driver"] for row in records})
        per_driver_rows_arm = []
        for driver in drivers:
            subset = [row for row in records if row["driver"] == driver]
            raw = metrics_for(subset, "pred_raw")
            norm = metrics_for(subset, "pred_norm")
            ranking = ranking_metrics(subset)
            row = {
                "arm": arm, "driver": driver, "fold": int(subset[0]["fold"]),
                "n": raw["n"],
                "acc_raw": round(raw["accuracy"], 4),
                "acc_norm": round(norm["accuracy"], 4),
                "macro_f1_raw": round(raw["macro_f1"], 4),
                "macro_f1_norm": round(norm["macro_f1"], 4),
                "drowsy_recall_raw": round(raw["drowsy_recall"], 4),
                "drowsy_recall_norm": round(norm["drowsy_recall"], 4),
                "yawn_recall_raw": round(raw["yawn_recall"], 4),
                "yawn_recall_norm": round(norm["yawn_recall"], 4),
                "majority": round(raw["majority"], 4),
                **{key: round(value, 4) for key, value in ranking.items()},
            }
            per_driver_rows.append(row)
            per_driver_rows_arm.append(row)
            if (arm, driver) in official:
                reproduction.append(abs(raw["accuracy"] - official[(arm, driver)]))

        arm_driver_rows[arm] = per_driver_rows_arm
        write_csv(OUT_DIR / f"records_{arm}.csv", records, list(records[0].keys()))

        for fold in fold_numbers:
            subset = [row for row in records if row["fold"] == fold]
            raw = metrics_for(subset, "pred_raw")
            norm = metrics_for(subset, "pred_norm")
            per_fold_rows.append({
                "arm": arm, "fold": fold, "n": raw["n"],
                "acc_raw": round(raw["accuracy"], 4),
                "acc_norm": round(norm["accuracy"], 4),
            })

        distraction = all_distraction[arm]
        distraction_drivers = sorted({row["driver"] for row in distraction})
        per_driver_distraction_arm = []
        for driver in distraction_drivers:
            subset = [row for row in distraction if row["driver"] == driver]
            raw = distraction_metrics_for(subset, "pred_raw")
            norm = distraction_metrics_for(subset, "pred_norm")
            row = {
                "arm": arm, "driver": driver, "fold": int(subset[0]["fold"]),
                "n": raw["n"],
                "acc_raw": round(raw["accuracy"], 4),
                "acc_norm": round(norm["accuracy"], 4),
                "macro_f1_raw": round(raw["macro_f1"], 4),
                "macro_f1_norm": round(norm["macro_f1"], 4),
                "distracted_recall_raw": round(raw["distracted_recall"], 4),
                "distracted_recall_norm": round(norm["distracted_recall"], 4),
                "majority": round(raw["majority"], 4),
                "predicted_rate_raw": round(raw["predicted_distracted_rate"], 4),
                "predicted_rate_norm": round(norm["predicted_distracted_rate"], 4),
            }
            distraction_driver_rows.append(row)
            per_driver_distraction_arm.append(row)
            if (arm, driver) in official_distraction:
                distraction_reproduction.append(
                    abs(raw["macro_f1"] - official_distraction[(arm, driver)]))
        arm_distraction_rows[arm] = per_driver_distraction_arm

        for fold in fold_numbers:
            subset = [row for row in distraction if row["fold"] == fold]
            raw = distraction_metrics_for(subset, "pred_raw")
            norm = distraction_metrics_for(subset, "pred_norm")
            distraction_fold_rows.append({
                "arm": arm, "fold": fold, "n": raw["n"],
                "acc_raw": round(raw["accuracy"], 4),
                "acc_norm": round(norm["accuracy"], 4),
                "macro_f1_raw": round(raw["macro_f1"], 4),
                "macro_f1_norm": round(norm["macro_f1"], 4),
            })

        def stats(key: str) -> tuple[float, float, float, float]:
            values = np.asarray([row[key] for row in per_driver_rows_arm], dtype=float)
            spread = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            return float(values.mean()), spread, float(values.min()), float(values.max())

        summary_lines += [
            f"## {ARM_LABELS[arm]}",
            "",
            "| metric across drivers | raw | normalised |",
            "|---|---:|---:|",
        ]
        for label, key in [("Accuracy", "acc"), ("Macro-F1", "macro_f1"),
                           ("Drowsy recall", "drowsy_recall"),
                           ("Yawn recall", "yawn_recall")]:
            r = stats(f"{key}_raw")
            n = stats(f"{key}_norm")
            summary_lines.append(
                f"| {label} mean ± sample SD (n−1) | {r[0]:.3f} ± {r[1]:.3f} | {n[0]:.3f} ± {n[1]:.3f} |")
            summary_lines.append(
                f"| {label} min–max | {r[2]:.3f}–{r[3]:.3f} | {n[2]:.3f}–{n[3]:.3f} |")
        summary_lines.append("")
        summary_lines.append("Per-driver accuracy:")
        summary_lines.append("")
        summary_lines.append("| driver | fold | n | raw | norm | Δ | AP drowsy | AP yawn |")
        summary_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in sorted(per_driver_rows_arm, key=lambda item: item["acc_raw"]):
            summary_lines.append(
                f"| {row['driver']} | {row['fold']} | {row['n']} | {row['acc_raw']:.3f} | "
                f"{row['acc_norm']:.3f} | {row['acc_norm'] - row['acc_raw']:+.3f} | "
                f"{row['ap_drowsy']:.3f} | {row['ap_yawning']:.3f} |")
        summary_lines.append("")

        def dist_stats(key: str) -> tuple[float, float]:
            values = np.asarray([row[key] for row in per_driver_distraction_arm], dtype=float)
            spread = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            return float(values.mean()), spread

        summary_lines += [
            "### Distraction (alert vs distracted)",
            "",
            "| metric across drivers | raw | normalised |",
            "|---|---:|---:|",
        ]
        for label, key in [("Accuracy", "acc"), ("Macro-F1", "macro_f1"),
                           ("Distracted recall", "distracted_recall")]:
            r = dist_stats(f"{key}_raw")
            n = dist_stats(f"{key}_norm")
            summary_lines.append(
                f"| {label} mean ± sample SD (n−1) | {r[0]:.3f} ± {r[1]:.3f} | {n[0]:.3f} ± {n[1]:.3f} |")
        summary_lines += [
            "",
            "Per-driver scores:",
            "",
            "| driver | fold | n | acc raw | acc norm | macro-F1 raw | macro-F1 norm | "
            "pred. rate raw | pred. rate norm |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in sorted(per_driver_distraction_arm, key=lambda item: item["acc_raw"]):
            summary_lines.append(
                f"| {row['driver']} | {row['fold']} | {row['n']} | {row['acc_raw']:.3f} | "
                f"{row['acc_norm']:.3f} | {row['macro_f1_raw']:.3f} | "
                f"{row['macro_f1_norm']:.3f} | {row['predicted_rate_raw']:.3f} | "
                f"{row['predicted_rate_norm']:.3f} |")
        summary_lines.append("")

    max_reproduction = max(reproduction) if reproduction else float("nan")
    max_reproduction_distraction = (max(distraction_reproduction)
                                    if distraction_reproduction else float("nan"))
    summary_lines += [
        "## Reproduction check",
        "",
        f"Max |raw accuracy − official per-driver accuracy| = {max_reproduction:.4f}.",
        f"Max |raw distraction macro-F1 − official per-driver macro-F1| = "
        f"{max_reproduction_distraction:.4f}.",
        "The raw condition must reproduce the official table before the normalised numbers are read.",
        "",
        "## Pre-registered decision rule",
        "",
        "Criterion 1: across-driver SD of accuracy must fall.",
        "Criterion 2: normalised accuracy must agree better with threshold-free AP.",
        "Mean AP = mean of per-driver drowsy AP and yawn AP.",
        "",
        "| arm | SD raw (n−1) | SD norm (n−1) | criterion 1 | r(acc, AP) raw | r(acc, AP) norm | criterion 2 |",
        "|---|---:|---:|:---:|---:|---:|:---:|",
    ]
    verdicts: list[tuple[str, bool, bool]] = []
    for arm in arms:
        rows_arm = arm_driver_rows[arm]
        raw = np.asarray([row["acc_raw"] for row in rows_arm], dtype=float)
        norm = np.asarray([row["acc_norm"] for row in rows_arm], dtype=float)
        ap = np.asarray([(row["ap_drowsy"] + row["ap_yawning"]) / 2.0 for row in rows_arm])
        pearson_raw, spearman_raw = correlation(raw, ap)
        pearson_norm, spearman_norm = correlation(norm, ap)
        raw_sd = float(raw.std(ddof=1)) if len(raw) > 1 else 0.0
        norm_sd = float(norm.std(ddof=1)) if len(norm) > 1 else 0.0
        criterion1 = norm_sd < raw_sd
        criterion2 = pearson_norm > pearson_raw
        verdicts.append((arm, criterion1, criterion2))
        summary_lines.append(
            f"| {ARM_LABELS[arm]} | {raw_sd:.3f} | {norm_sd:.3f} | "
            f"{'yes' if criterion1 else 'no'} | {pearson_raw:.3f} | "
            f"{pearson_norm:.3f} | {'yes' if criterion2 else 'no'} |")

    summary_lines += [
        "",
        "**Pre-registered verdict.** The rule requires both criteria. "
        + "; ".join(
            f"{ARM_LABELS[arm]}: "
            + ("explains the spread" if (c1 and c2) else "does not explain the spread")
            for arm, c1, c2 in verdicts)
        + ".",
        "Criterion 1 is structural, not evidential: per-session z-scoring forces mean 0 / SD 1, "
        "so the across-driver SD falls by construction. The always-alert baseline has SD 0.083 "
        "per driver (mean 0.772), so criterion 1 alone cannot distinguish the model from a constant predictor.",
    ]

    summary_lines += [
        "",
        "Rank (Spearman) version of the same correlation:",
        "",
        "| arm | raw | normalised |",
        "|---|---:|---:|",
    ]
    for arm in arms:
        rows_arm = arm_driver_rows[arm]
        raw = np.asarray([row["acc_raw"] for row in rows_arm], dtype=float)
        norm = np.asarray([row["acc_norm"] for row in rows_arm], dtype=float)
        ap = np.asarray([(row["ap_drowsy"] + row["ap_yawning"]) / 2.0 for row in rows_arm])
        summary_lines.append(
            f"| {ARM_LABELS[arm]} | {correlation(raw, ap)[1]:.3f} | {correlation(norm, ap)[1]:.3f} |")
    summary_lines.append("")

    summary_lines += [
        "## Post-hoc diagnostics (descriptive; not part of the decision rule)",
        "",
        "Predicted-label rate and pooled confusion matrix, to check whether the",
        "normalised gain is only a shift toward the majority class.",
        "",
    ]
    for arm in arms:
        records = all_records[arm]
        summary_lines += [f"### {ARM_LABELS[arm]}", ""]
        summary_lines += [
            "| condition | alert | drowsy | yawning | true alert | true drowsy | true yawning |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for field, label in [("pred_raw", "raw"), ("pred_norm", "normalised")]:
            total = len(records)
            counts = {name: sum(1 for row in records if row[field] == name) for name in STATE_CLASSES}
            truth = {name: sum(1 for row in records if row["state_true"] == name) for name in STATE_CLASSES}
            summary_lines.append(
                f"| {label} | {counts['alert']/total:.3f} | {counts['drowsy']/total:.3f} | "
                f"{counts['yawning']/total:.3f} | {truth['alert']/total:.3f} | "
                f"{truth['drowsy']/total:.3f} | {truth['yawning']/total:.3f} |")
        summary_lines.append("")
        for field, label in [("pred_raw", "raw"), ("pred_norm", "normalised")]:
            report = multiclass_report(
                [STATE_INDEX[row["state_true"]] for row in records],
                [STATE_INDEX[row[field]] for row in records],
                STATE_CLASSES,
            )
            summary_lines.append(f"Pooled confusion ({label}), rows = true, columns = predicted:")
            summary_lines.append("")
            summary_lines.append("| true \\ pred | alert | drowsy | yawning |")
            summary_lines.append("|---|---:|---:|---:|")
            for name, row in zip(STATE_CLASSES, report["confusion_matrix"]):
                summary_lines.append(f"| {name} | " + " | ".join(str(int(v)) for v in row) + " |")
            summary_lines.append("")

        distraction = all_distraction[arm]
        summary_lines += [
            f"#### {ARM_LABELS[arm]} distraction",
            "",
            "| condition | predicted distracted rate | true distracted rate |",
            "|---|---:|---:|",
        ]
        true_rate = np.mean([int(row["y_distracted"]) for row in distraction])
        for field, label in [("pred_raw", "raw"), ("pred_norm", "normalised")]:
            predicted_rate = np.mean([1 if row[field] == "distracted" else 0
                                      for row in distraction])
            summary_lines.append(
                f"| {label} | {predicted_rate:.3f} | {true_rate:.3f} |")
        summary_lines.append("")

    write_csv(OUT_DIR / "per_driver.csv", per_driver_rows, list(per_driver_rows[0].keys()))
    write_csv(OUT_DIR / "per_fold.csv", per_fold_rows, list(per_fold_rows[0].keys()))
    write_csv(OUT_DIR / "distraction_per_driver.csv", distraction_driver_rows,
              list(distraction_driver_rows[0].keys()))
    write_csv(OUT_DIR / "distraction_per_fold.csv", distraction_fold_rows,
              list(distraction_fold_rows[0].keys()))
    (OUT_DIR / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms_present = [arm for arm in arms if all_records[arm]]
    figure, axes = plt.subplots(len(arms_present), 1, figsize=(11, 4.2 * len(arms_present)),
                                squeeze=False)
    for axis, arm in zip(axes[:, 0], arms_present):
        subset = sorted([row for row in per_driver_rows if row["arm"] == arm],
                        key=lambda item: item["acc_raw"])
        drivers = [row["driver"] for row in subset]
        x = np.arange(len(drivers))
        width = 0.4
        axis.bar(x - width / 2, [row["acc_raw"] for row in subset], width, label="raw", color="#4C72B0")
        axis.bar(x + width / 2, [row["acc_norm"] for row in subset], width, label="normalised", color="#DD8452")
        axis.set_xticks(x)
        axis.set_xticklabels(drivers, rotation=45, ha="right")
        axis.set_ylim(0, 1.0)
        axis.set_ylabel("State accuracy")
        axis.set_title(ARM_LABELS[arm], fontweight="bold")
        axis.axhline(1 / 3, color="grey", linestyle=":", linewidth=1)
        axis.legend(loc="lower right")
        axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(OUT_DIR / "per_driver_accuracy_raw_vs_norm.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    distraction_arms = [arm for arm in arms if all_distraction[arm]]
    figure, axes = plt.subplots(len(distraction_arms), 1,
                                figsize=(11, 4.2 * len(distraction_arms)), squeeze=False)
    for axis, arm in zip(axes[:, 0], distraction_arms):
        subset = sorted([row for row in distraction_driver_rows if row["arm"] == arm],
                        key=lambda item: item["macro_f1_raw"])
        drivers = [row["driver"] for row in subset]
        x = np.arange(len(drivers))
        width = 0.4
        axis.bar(x - width / 2, [row["macro_f1_raw"] for row in subset], width,
                 label="raw", color="#4C72B0")
        axis.bar(x + width / 2, [row["macro_f1_norm"] for row in subset], width,
                 label="normalised", color="#DD8452")
        axis.set_xticks(x)
        axis.set_xticklabels(drivers, rotation=45, ha="right")
        axis.set_ylim(0, 1.0)
        axis.set_ylabel("Distraction macro-F1")
        axis.set_title(ARM_LABELS[arm], fontweight="bold")
        axis.axhline(0.5, color="grey", linestyle=":", linewidth=1)
        axis.legend(loc="lower right")
        axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(OUT_DIR / "distraction_per_driver_macro_f1_raw_vs_norm.png",
                   dpi=200, bbox_inches="tight")
    plt.close(figure)

    print(f"\nWrote {OUT_DIR}")
    print(f"Reproduction max diff: {max_reproduction:.4f}")
    print(f"Distraction reproduction max diff: {max_reproduction_distraction:.4f}")


if __name__ == "__main__":
    main()
