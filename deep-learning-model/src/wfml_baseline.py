"""Retrain the current V2 four-head eye/mouth pipeline inside each driver fold.

Heads:
    eye_state        closed vs open        (drowsiness sessions)
    mouth_yawn       yawn vs no-yawn       (drowsiness sessions)
    distraction_eye  distracted vs alert   (distraction/gaze sessions)
    distraction_mouth distracted vs alert  (distraction/gaze sessions)

This is the same architecture and recipe as the current V2 pipeline, but the
frames, labels and driver folds are the new shared ones. Existing checkpoints
are not modified.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from wfml_config import (
    CHECKPOINT_DIR,
    DROPOUT,
    EARLY_STOP_PATIENCE,
    EPOCHS,
    FOLDS_PATH,
    GRAD_CLIP_NORM,
    HEAD_LR,
    RESULTS_DIR,
    SAMPLE_FPS,
    SEED,
    SMOOTH_SECONDS,
    THRESHOLD_GRID,
    WEIGHT_DECAY,
    WARMUP_EPOCHS,
)
from wfml_data import load_dense_features, load_manifest, predict_logits, target_matrix
from wfml_metrics import (
    average_precision,
    best_fusion,
    best_threshold,
    binary_metrics,
    multiclass_report,
    smooth_by_session,
)
from wfml_model import build_binary_head, save_binary_head_checkpoint
from eye_aux import (
    AUX_NAMES,
    augment_eye_features_for_indices,
    fit_normalizer,
    raw_aux_matrix,
)
from utils import describe_device, get_device, seed_everything


WINDOW = max(1, int(round(SMOOTH_SECONDS * SAMPLE_FPS)))
WEIGHT_GRID = tuple(round(0.05 * i, 2) for i in range(21))

# Eye-state head recipe selected on inner validation:
#   - no inverse-frequency class weights (CE with label smoothing 0.1),
#   - 1x distraction/gaze-session awake frames as extra open-eye negatives
#     from the training drivers only,
#   - early stopping on inner-validation drowsy AP,
#   - dropout 0.1.
# Yawning and distraction heads keep the original train_binary recipe.
EYE_DROPOUT = 0.1
EYE_EXTRA_NEG_RATIO = 1.0
EYE_EXTRA_NEG_SEED = 123
EYE_LABEL_SMOOTHING = 0.1

PREDICTION_FIELDS = [
    "arm", "seed", "fold", "driver", "session", "frame_index", "timestamp",
    "task", "y_drowsy", "m_drowsy", "y_yawning", "m_yawning",
    "m_yawning_loose", "y_distracted", "m_distracted",
    "p_drowsy", "p_yawning", "p_distracted",
    "p_drowsy_smooth", "p_yawning_smooth", "p_distracted_smooth",
    "state_true", "state_true_loose", "state_pred", "distracted_pred",
    "threshold_drowsy", "threshold_yawning", "threshold_distracted",
    "v2_valid", "mar_available",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrain the V2 four-head baseline under the WF-ML folds.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--folds", type=str, default="1,2,3,4,5")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def build_scheduler(optimizer, epochs: int, warmup_epochs: int) -> LambdaLR:
    warmup_epochs = max(0, min(warmup_epochs, epochs))

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def primary_indices(rows: Sequence[dict], drivers: Sequence[str]) -> list[int]:
    wanted = set(drivers)
    selected = []
    for index, row in enumerate(rows):
        if row["driver"] not in wanted:
            continue
        if row["v2_valid"] != 1 or not row["face_path"]:
            continue
        if not (row["m_drowsy"] or row["m_yawning"] or row["m_yawning_loose"]
                or row["m_distracted"]):
            continue
        selected.append(index)
    return selected


def class_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels.astype(np.int64), minlength=2).astype(np.float64)
    weights = counts.sum() / np.maximum(counts, 1.0) / 2.0
    if weights.mean() > 0:
        weights = weights / weights.mean()
    return weights.astype(np.float32)


def train_binary(
    features: np.ndarray,
    labels: np.ndarray,
    inner_features: np.ndarray,
    inner_labels: np.ndarray,
    *,
    args: argparse.Namespace,
    device: torch.device,
    negative_name: str,
    positive_name: str,
) -> tuple[object, list[dict], dict]:
    seed_everything(args.seed)
    head = build_binary_head(features.shape[1], num_classes=2, dropout=DROPOUT).to(device)
    weights = torch.tensor(class_weights(labels), dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    optimizer = AdamW(head.parameters(), lr=HEAD_LR, weight_decay=WEIGHT_DECAY)
    scheduler = build_scheduler(optimizer, args.epochs, WARMUP_EPOCHS)

    X = torch.from_numpy(features)
    y = torch.from_numpy(labels.astype(np.int64))
    inner_X = torch.from_numpy(inner_features)
    inner_y = inner_labels.astype(np.int64)

    best_f1 = -1.0
    best_state = copy.deepcopy(head.state_dict())
    best_epoch = 0
    best_report: dict = {}
    history: list[dict] = []
    epochs_without_improvement = 0
    n = len(X)

    for epoch in range(1, args.epochs + 1):
        head.train()
        permutation = torch.randperm(n)
        running_loss = 0.0
        for start in range(0, n, args.batch_size):
            index = permutation[start:start + args.batch_size]
            batch_x = X[index].to(device)
            batch_y = y[index].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            if GRAD_CLIP_NORM:
                torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            running_loss += float(loss.item()) * len(index)
        scheduler.step()

        inner_logits = predict_logits(head, inner_X.numpy(), device)
        inner_pred = inner_logits.argmax(axis=1)
        report = multiclass_report(inner_y, inner_pred, [negative_name, positive_name])
        row = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(n, 1), 6),
            "inner_accuracy": round(float(report["accuracy"]), 6),
            "inner_macro_f1": round(float(report["macro_f1"]), 6),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        print(f"    {positive_name} epoch {epoch:02d}/{args.epochs:02d} | "
              f"loss {row['train_loss']:.4f} | "
              f"inner F1 {row['inner_macro_f1']:.4f}", flush=True)

        if report["macro_f1"] > best_f1:
            best_f1 = float(report["macro_f1"])
            best_state = copy.deepcopy(head.state_dict())
            best_epoch = epoch
            best_report = report
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    head.load_state_dict(best_state)
    head.eval()
    return head, history, {
        "best_epoch": best_epoch,
        "best_inner_macro_f1": float(best_f1),
        **best_report,
    }


def select_eye_extra_negatives(
    rows: Sequence[dict],
    train_base: Sequence[int],
    n_eye_rows: int,
    eye_has: np.ndarray,
) -> list[int]:
    """Sample training-driver distraction/gaze frames as open-eye negatives."""
    pool = [i for i in train_base if rows[i]["m_distraction"] and eye_has[i]]
    if not pool or n_eye_rows <= 0:
        return []
    max_neg = int(EYE_EXTRA_NEG_RATIO * n_eye_rows)
    if len(pool) <= max_neg:
        return list(pool)
    rng = np.random.default_rng(EYE_EXTRA_NEG_SEED)
    return list(rng.choice(pool, size=max_neg, replace=False))


def train_eye_head(
    features: np.ndarray,
    labels: np.ndarray,
    inner_drowsy_features: np.ndarray,
    inner_drowsy_labels: np.ndarray,
    inner_eye_features: np.ndarray,
    inner_eye_labels: np.ndarray,
    *,
    args: argparse.Namespace,
    device: torch.device,
    negative_name: str = "open",
    positive_name: str = "closed",
) -> tuple[object, list[dict], dict]:
    """Train the eye-state head with the inner-selected X1 recipe."""
    seed_everything(args.seed)
    head = build_binary_head(features.shape[1], num_classes=2, dropout=EYE_DROPOUT).to(device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=EYE_LABEL_SMOOTHING)
    optimizer = AdamW(head.parameters(), lr=HEAD_LR, weight_decay=WEIGHT_DECAY)
    scheduler = build_scheduler(optimizer, args.epochs, WARMUP_EPOCHS)

    X = torch.from_numpy(features)
    y = torch.from_numpy(labels.astype(np.int64))
    inner_X = torch.from_numpy(inner_eye_features)
    inner_y = inner_eye_labels.astype(np.int64)
    inner_drowsy_X = torch.from_numpy(inner_drowsy_features)
    inner_drowsy_y = inner_drowsy_labels.astype(np.int64)

    best_ap = -1.0
    best_state = copy.deepcopy(head.state_dict())
    best_epoch = 0
    best_report: dict = {}
    history: list[dict] = []
    epochs_without_improvement = 0
    n = len(X)

    for epoch in range(1, args.epochs + 1):
        head.train()
        permutation = torch.randperm(n)
        running_loss = 0.0
        for start in range(0, n, args.batch_size):
            index = permutation[start:start + args.batch_size]
            batch_x = X[index].to(device)
            batch_y = y[index].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            if GRAD_CLIP_NORM:
                torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            running_loss += float(loss.item()) * len(index)
        scheduler.step()

        inner_logits = predict_logits(head, inner_X.numpy(), device)
        inner_pred = inner_logits.argmax(axis=1)
        report = multiclass_report(inner_y, inner_pred, [negative_name, positive_name])
        drowsy_probs = positive_prob(head, inner_drowsy_features, device)
        inner_ap = average_precision(inner_drowsy_y, drowsy_probs)
        if not np.isfinite(inner_ap):
            inner_ap = -1.0
        row = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(n, 1), 6),
            "inner_ap": round(float(inner_ap), 6),
            "inner_accuracy": round(float(report["accuracy"]), 6),
            "inner_macro_f1": round(float(report["macro_f1"]), 6),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        print(f"    {positive_name} epoch {epoch:02d}/{args.epochs:02d} | "
              f"loss {row['train_loss']:.4f} | "
              f"inner AP {row['inner_ap']:.4f} | "
              f"inner F1 {row['inner_macro_f1']:.4f}", flush=True)

        if inner_ap > best_ap:
            best_ap = float(inner_ap)
            best_state = copy.deepcopy(head.state_dict())
            best_epoch = epoch
            best_report = {
                "best_epoch": best_epoch,
                "best_inner_ap": float(best_ap),
                "inner_eye_accuracy": float(report["accuracy"]),
                "inner_eye_macro_f1": float(report["macro_f1"]),
                "inner_eye_report": report,
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    head.load_state_dict(best_state)
    head.eval()
    return head, history, best_report


def positive_prob(head, features: np.ndarray, device: torch.device) -> np.ndarray:
    logits = predict_logits(head, features, device)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)
    return probs[:, 1]


def true_state(row: dict, loose: bool = False) -> str:
    yawn_mask = row["m_yawning_loose"] if loose else row["m_yawning"]
    if yawn_mask and row["y_yawning"]:
        return "yawning"
    if row["m_drowsy"]:
        return "drowsy" if row["y_drowsy"] else "alert"
    return ""


def state_from_v2(p_closed: float, p_yawn: float,
                  thresholds: dict) -> str:
    if p_yawn >= thresholds["yawning"]:
        return "yawning"
    if p_closed >= thresholds["drowsy"]:
        return "drowsy"
    return "alert"


def write_rows(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    fold_numbers = [int(value) for value in args.folds.split(",") if value.strip()]
    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")

    rows = load_manifest()
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    eye_features, eye_has = load_dense_features("eye224", len(rows))
    eye_aux_raw = raw_aux_matrix(rows)
    mouth_features, mouth_has = load_dense_features("mouth224", len(rows))
    print(f"Manifest rows: {len(rows)} | eye cached {int(eye_has.sum())} | "
          f"mouth cached {int(mouth_has.sum())}")

    predictions_path = RESULTS_DIR / "predictions_v2.csv"
    summary_path = RESULTS_DIR / "training_v2.json"
    if predictions_path.is_file() and summary_path.is_file() and not args.overwrite:
        print(f"V2 predictions already exist; skipping (use --overwrite): {predictions_path}")
        return

    all_predictions: list[dict] = []
    summary: dict = {"arm": "v2", "folds": {}}

    for fold in fold_numbers:
        fold_info = folds["folds"][str(fold)]
        test_drivers = list(fold_info["test_drivers"])
        inner_drivers = list(fold_info["inner_val_drivers"])
        train_drivers = sorted(set(folds["drivers"]) - set(test_drivers) - set(inner_drivers))

        train_base = primary_indices(rows, train_drivers)
        inner_base = primary_indices(rows, inner_drivers)
        test_base = primary_indices(rows, test_drivers)

        eye_train = [i for i in train_base if rows[i]["m_eye_closed"] and eye_has[i]]
        eye_inner = [i for i in inner_base if rows[i]["m_eye_closed"] and eye_has[i]]
        eye_test = [i for i in test_base if rows[i]["m_eye_closed"] and eye_has[i]]
        eye_y = np.asarray([rows[i]["y_eye_closed"] for i in eye_train], dtype=np.int64)
        eye_inner_y = np.asarray([rows[i]["y_eye_closed"] for i in eye_inner], dtype=np.int64)
        extra_negatives = select_eye_extra_negatives(rows, train_base, len(eye_train), eye_has)
        eye_fit_indices = eye_train + extra_negatives
        eye_fit_y = np.concatenate(
            [eye_y, np.zeros(len(extra_negatives), dtype=np.int64)])
        inner_drowsy = [i for i in inner_base if rows[i]["m_drowsy"] and eye_has[i]]
        inner_drowsy_y = np.asarray([rows[i]["y_drowsy"] for i in inner_drowsy], dtype=np.int64)
        eye_norm_meta = fit_normalizer(eye_aux_raw, eye_fit_indices)
        eye_all_features = augment_eye_features_for_indices(
            rows, eye_features, list(range(len(rows))), eye_norm_meta)
        print(f"  eye_state extra open-eye negatives: {len(extra_negatives)} | aux {eye_norm_meta['aux_names']}")
        eye_head, eye_history, eye_metrics = train_eye_head(
            eye_all_features[eye_fit_indices], eye_fit_y,
            eye_all_features[inner_drowsy], inner_drowsy_y,
            eye_all_features[eye_inner], eye_inner_y,
            args=args, device=device, negative_name="open", positive_name="closed",
        )

        mouth_train = [i for i in train_base if rows[i]["m_yawning"] and mouth_has[i]]
        mouth_inner = [i for i in inner_base if rows[i]["m_yawning"] and mouth_has[i]]
        mouth_test = [i for i in test_base if rows[i]["m_yawning"] and mouth_has[i]]
        mouth_y = np.asarray([rows[i]["y_yawning"] for i in mouth_train], dtype=np.int64)
        mouth_inner_y = np.asarray([rows[i]["y_yawning"] for i in mouth_inner], dtype=np.int64)
        mouth_head, mouth_history, mouth_metrics = train_binary(
            mouth_features[mouth_train], mouth_y,
            mouth_features[mouth_inner], mouth_inner_y,
            args=args, device=device, negative_name="no_yawn", positive_name="yawn",
        )

        dist_train = [i for i in train_base if rows[i]["m_distracted"]]
        dist_inner = [i for i in inner_base if rows[i]["m_distracted"]]
        dist_test = [i for i in test_base if rows[i]["m_distracted"]]

        deye_train = [i for i in dist_train if eye_has[i]]
        deye_inner = [i for i in dist_inner if eye_has[i]]
        deye_y = np.asarray([rows[i]["y_distracted"] for i in deye_train], dtype=np.int64)
        deye_inner_y = np.asarray([rows[i]["y_distracted"] for i in deye_inner], dtype=np.int64)
        deye_head, deye_history, deye_metrics = train_binary(
            eye_features[deye_train], deye_y,
            eye_features[deye_inner], deye_inner_y,
            args=args, device=device, negative_name="alert", positive_name="distracted_eye",
        )

        dmouth_train = [i for i in dist_train if mouth_has[i]]
        dmouth_inner = [i for i in dist_inner if mouth_has[i]]
        dmouth_y = np.asarray([rows[i]["y_distracted"] for i in dmouth_train], dtype=np.int64)
        dmouth_inner_y = np.asarray([rows[i]["y_distracted"] for i in dmouth_inner], dtype=np.int64)
        dmouth_head, dmouth_history, dmouth_metrics = train_binary(
            mouth_features[dmouth_train], dmouth_y,
            mouth_features[dmouth_inner], dmouth_inner_y,
            args=args, device=device, negative_name="alert", positive_name="distracted_mouth",
        )

        inner_rows = [rows[i] for i in inner_base]
        inner_eye_rows = [rows[i] for i in inner_drowsy]
        inner_mouth_rows = [rows[i] for i in mouth_inner]
        inner_dist_rows = [rows[i] for i in dist_inner]

        eye_inner_probs = positive_prob(eye_head, eye_all_features[inner_drowsy], device)
        mouth_inner_probs = positive_prob(mouth_head, mouth_features[mouth_inner], device)
        deye_inner_probs = positive_prob(deye_head, eye_features[deye_inner], device)
        dmouth_inner_probs = positive_prob(dmouth_head, mouth_features[dmouth_inner], device)

        eye_smooth = smooth_by_session(inner_eye_rows, eye_inner_probs, WINDOW)
        mouth_smooth = smooth_by_session(inner_mouth_rows, mouth_inner_probs, WINDOW)
        eye_truth = np.asarray([row["y_drowsy"] for row in inner_eye_rows], dtype=np.int64)
        mouth_truth = np.asarray([row["y_yawning"] for row in inner_mouth_rows], dtype=np.int64)
        if len(eye_truth) and eye_truth.sum() > 0:
            eye_threshold, eye_f1 = best_threshold(eye_truth, eye_smooth, THRESHOLD_GRID)
        else:
            eye_threshold, eye_f1 = 0.5, float("nan")
        if len(mouth_truth) and mouth_truth.sum() > 0:
            mouth_threshold, mouth_f1 = best_threshold(mouth_truth, mouth_smooth, THRESHOLD_GRID)
        else:
            mouth_threshold, mouth_f1 = 0.5, float("nan")

        fuse_inner = [i for i in dist_inner if eye_has[i] and mouth_has[i]]
        if fuse_inner:
            fuse_rows = [rows[i] for i in fuse_inner]
            fuse_eye = positive_prob(deye_head, eye_features[fuse_inner], device)
            fuse_mouth = positive_prob(dmouth_head, mouth_features[fuse_inner], device)
            fuse_eye = smooth_by_session(fuse_rows, fuse_eye, WINDOW)
            fuse_mouth = smooth_by_session(fuse_rows, fuse_mouth, WINDOW)
            fuse_truth = np.asarray([row["y_distracted"] for row in fuse_rows], dtype=np.int64)
            if fuse_truth.sum() > 0 and (len(fuse_truth) - fuse_truth.sum()) > 0:
                fusion_weight, dist_threshold, dist_f1 = best_fusion(
                    fuse_eye, fuse_mouth, fuse_truth, WEIGHT_GRID, THRESHOLD_GRID,
                )
            else:
                fusion_weight, dist_threshold, dist_f1 = 0.5, 0.5, float("nan")
        else:
            fusion_weight, dist_threshold, dist_f1 = 0.5, 0.5, float("nan")

        thresholds = {
            "drowsy": float(eye_threshold),
            "yawning": float(mouth_threshold),
            "distracted": float(dist_threshold),
            "fusion_weight": float(fusion_weight),
        }
        print(f"  fold {fold} thresholds: drowsy={eye_threshold:.2f} "
              f"yawn={mouth_threshold:.2f} dist={dist_threshold:.2f} "
              f"w_eye={fusion_weight:.2f}")

        test_rows = [rows[i] for i in test_base]
        p_closed = np.zeros(len(test_base), dtype=np.float64)
        p_yawn = np.zeros(len(test_base), dtype=np.float64)
        p_eye_dist = np.zeros(len(test_base), dtype=np.float64)
        p_mouth_dist = np.zeros(len(test_base), dtype=np.float64)

        eye_positions = [position for position, index in enumerate(test_base) if eye_has[index]]
        mouth_positions = [position for position, index in enumerate(test_base) if mouth_has[index]]
        if eye_positions:
            eye_matrix = eye_features[[test_base[position] for position in eye_positions]]
            eye_aug_matrix = eye_all_features[[test_base[position] for position in eye_positions]]
            for position, value in zip(eye_positions, positive_prob(eye_head, eye_aug_matrix, device)):
                p_closed[position] = value
            for position, value in zip(eye_positions, positive_prob(deye_head, eye_matrix, device)):
                p_eye_dist[position] = value
        if mouth_positions:
            mouth_matrix = mouth_features[[test_base[position] for position in mouth_positions]]
            for position, value in zip(mouth_positions, positive_prob(mouth_head, mouth_matrix, device)):
                p_yawn[position] = value
            for position, value in zip(mouth_positions, positive_prob(dmouth_head, mouth_matrix, device)):
                p_mouth_dist[position] = value

        p_closed_smooth = smooth_by_session(test_rows, p_closed, WINDOW)
        p_yawn_smooth = smooth_by_session(test_rows, p_yawn, WINDOW)
        p_eye_dist_smooth = smooth_by_session(test_rows, p_eye_dist, WINDOW)
        p_mouth_dist_smooth = smooth_by_session(test_rows, p_mouth_dist, WINDOW)
        p_dist = fusion_weight * p_eye_dist + (1.0 - fusion_weight) * p_mouth_dist
        p_dist_smooth = fusion_weight * p_eye_dist_smooth + (1.0 - fusion_weight) * p_mouth_dist_smooth

        for position, row in enumerate(test_rows):
            task = "distraction" if row["m_distraction"] else "state"
            state_true = true_state(row, loose=False)
            state_true_loose = true_state(row, loose=True)
            state_pred = ""
            distracted_pred = ""
            if task == "state":
                state_pred = state_from_v2(p_closed_smooth[position],
                                           p_yawn_smooth[position], thresholds)
            else:
                distracted_pred = int(p_dist_smooth[position] >= thresholds["distracted"])
            all_predictions.append({
                "arm": "v2",
                "seed": args.seed,
                "fold": fold,
                "driver": row["driver"],
                "session": row["session"],
                "frame_index": row["frame_index"],
                "timestamp": row["timestamp"],
                "task": task,
                "y_drowsy": row["y_drowsy"],
                "m_drowsy": row["m_drowsy"],
                "y_yawning": row["y_yawning"],
                "m_yawning": row["m_yawning"],
                "m_yawning_loose": row["m_yawning_loose"],
                "y_distracted": row["y_distracted"],
                "m_distracted": row["m_distracted"],
                "p_drowsy": round(float(p_closed[position]), 6),
                "p_yawning": round(float(p_yawn[position]), 6),
                "p_distracted": round(float(p_dist[position]), 6),
                "p_drowsy_smooth": round(float(p_closed_smooth[position]), 6),
                "p_yawning_smooth": round(float(p_yawn_smooth[position]), 6),
                "p_distracted_smooth": round(float(p_dist_smooth[position]), 6),
                "state_true": state_true,
                "state_true_loose": state_true_loose,
                "state_pred": state_pred,
                "distracted_pred": distracted_pred,
                "threshold_drowsy": thresholds["drowsy"],
                "threshold_yawning": thresholds["yawning"],
                "threshold_distracted": thresholds["distracted"],
                "v2_valid": row["v2_valid"],
                "mar_available": row["mar_available"],
            })

        checkpoint_dir = CHECKPOINT_DIR / "v2" / f"fold_{fold}"
        save_binary_head_checkpoint(
            checkpoint_dir / "eye_state.pt", eye_head,
            feature_dim=eye_all_features.shape[1], label_names=["open", "closed"],
            feature_view="eye224+aux", thresholds={"drowsy": thresholds["drowsy"]},
            fold=fold, train_drivers=train_drivers,
            inner_val_drivers=inner_drivers, test_drivers=test_drivers,
            best_epoch=eye_metrics["best_epoch"], metrics=eye_metrics,
            aux_meta=eye_norm_meta,
        )
        save_binary_head_checkpoint(
            checkpoint_dir / "mouth_yawn.pt", mouth_head,
            feature_dim=mouth_features.shape[1], label_names=["no_yawn", "yawn"],
            feature_view="mouth224", thresholds={"yawning": thresholds["yawning"]},
            fold=fold, train_drivers=train_drivers,
            inner_val_drivers=inner_drivers, test_drivers=test_drivers,
            best_epoch=mouth_metrics["best_epoch"], metrics=mouth_metrics,
        )
        save_binary_head_checkpoint(
            checkpoint_dir / "distraction_eye.pt", deye_head,
            feature_dim=eye_features.shape[1], label_names=["alert", "distracted"],
            feature_view="eye224", fold=fold, train_drivers=train_drivers,
            inner_val_drivers=inner_drivers, test_drivers=test_drivers,
            best_epoch=deye_metrics["best_epoch"], metrics=deye_metrics,
        )
        save_binary_head_checkpoint(
            checkpoint_dir / "distraction_mouth.pt", dmouth_head,
            feature_dim=mouth_features.shape[1], label_names=["alert", "distracted"],
            feature_view="mouth224", fold=fold, train_drivers=train_drivers,
            inner_val_drivers=inner_drivers, test_drivers=test_drivers,
            best_epoch=dmouth_metrics["best_epoch"], metrics=dmouth_metrics,
        )

        for name, history in (
            ("eye_state", eye_history), ("mouth_yawn", mouth_history),
            ("distraction_eye", deye_history), ("distraction_mouth", dmouth_history),
        ):
            write_rows(RESULTS_DIR / f"history_v2_{name}_fold{fold}.csv",
                       history, list(history[0].keys()))

        summary["folds"][str(fold)] = {
            "test_drivers": test_drivers,
            "inner_val_drivers": inner_drivers,
            "train_drivers": train_drivers,
            "rows": {
                "train": len(train_base), "inner": len(inner_base), "test": len(test_base),
                "eye_train": len(eye_train), "eye_inner": len(eye_inner),
                "eye_extra_negatives": len(extra_negatives),
                "mouth_train": len(mouth_train), "mouth_inner": len(mouth_inner),
                "distraction_train": len(dist_train), "distraction_inner": len(dist_inner),
            },
            "thresholds": thresholds,
            "inner_metrics": {
                "eye": eye_metrics, "mouth": mouth_metrics,
                "distraction_eye": deye_metrics,
                "distraction_mouth": dmouth_metrics,
                "eye_threshold_f1": float(eye_f1),
                "mouth_threshold_f1": float(mouth_f1),
                "fusion_f1": float(dist_f1),
            },
        }

    summary["thresholds_mean"] = {
        label: float(np.mean([summary["folds"][str(f)]["thresholds"][label]
                              for f in fold_numbers]))
        for label in ("drowsy", "yawning", "distracted", "fusion_weight")
    }
    summary["thresholds_std"] = {
        label: float(np.std([summary["folds"][str(f)]["thresholds"][label]
                             for f in fold_numbers]))
        for label in ("drowsy", "yawning", "distracted", "fusion_weight")
    }
    write_rows(predictions_path, all_predictions, PREDICTION_FIELDS)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nV2 predictions -> {predictions_path}")
    print(f"V2 summary -> {summary_path}")


if __name__ == "__main__":
    main()
