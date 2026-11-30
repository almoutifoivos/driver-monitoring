"""Train the WF-ML arms with driver-level 5-fold cross-validation.

Arms:
    wfml    whole-frame 448, shared backbone, 3 sigmoids
    face    face-crop 224, shared backbone, 3 sigmoids (arm B control)
    driver  central driver-square 448 (ablation)

Phase 1 uses cached frozen-backbone features and trains only the linear head.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from wfml_config import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    DROPOUT,
    EARLY_STOP_PATIENCE,
    EPOCHS,
    FOLDS_PATH,
    GRAD_CLIP_NORM,
    HEAD_LR,
    LABEL_NAMES,
    POS_WEIGHT_MAX,
    POS_WEIGHT_MIN,
    RESULTS_DIR,
    SAMPLE_FPS,
    SEED,
    SMOOTH_SECONDS,
    THRESHOLD_GRID,
    WEIGHT_DECAY,
    WARMUP_EPOCHS,
)
from wfml_data import (
    load_dense_features,
    load_manifest,
    predict_logits,
    target_matrix,
)
from wfml_metrics import (
    average_precision,
    best_threshold,
    binary_metrics,
    smooth_by_session,
)
from wfml_model import build_head, save_head_checkpoint
from utils import describe_device, get_device, seed_everything


ARM_VIEWS = {
    "wfml": "whole448",
    "face": "face224",
    "driver": "driver448",
}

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

WINDOW = max(1, int(round(SMOOTH_SECONDS * SAMPLE_FPS)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train WF-ML arms with driver-level 5-fold CV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--arms", type=str, default=",".join(ARM_VIEWS),
                        help="Comma-separated arms.")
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


def primary_rows(rows: Sequence[dict], drivers: Sequence[str],
                 require_v2: bool = True) -> list[int]:
    wanted = set(drivers)
    selected = []
    for index, row in enumerate(rows):
        if row["driver"] not in wanted:
            continue
        if require_v2 and (row["v2_valid"] != 1 or not row["face_path"]):
            continue
        if not (row["m_drowsy"] or row["m_yawning"] or row["m_yawning_loose"]
                or row["m_distracted"]):
            continue
        selected.append(index)
    return selected


def pos_weights(targets: np.ndarray, masks: np.ndarray) -> np.ndarray:
    weights = np.ones(targets.shape[1], dtype=np.float32)
    for label in range(targets.shape[1]):
        valid = masks[:, label] > 0
        positives = float(targets[valid, label].sum()) if valid.any() else 0.0
        total = float(valid.sum())
        negatives = total - positives
        if positives > 0:
            weights[label] = np.clip(negatives / positives, POS_WEIGHT_MIN, POS_WEIGHT_MAX)
    return weights


def evaluate_head(
    head,
    features: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, dict]:
    logits = predict_logits(head, features, device)
    probs = 1.0 / (1.0 + np.exp(-logits))
    aps = []
    f1s = []
    for label in range(targets.shape[1]):
        valid = masks[:, label] > 0
        if not valid.any():
            continue
        truth = targets[valid, label]
        if truth.sum() > 0:
            aps.append(average_precision(truth, probs[valid, label]))
            report = binary_metrics(truth, probs[valid, label], 0.5)
            f1s.append(report["f1"])
    return probs, {
        "macro_ap": float(np.mean(aps)) if aps else 0.0,
        "macro_f1_at_0.5": float(np.mean(f1s)) if f1s else 0.0,
        "labels_with_positives": len(aps),
    }


def train_head(
    features: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    inner_features: np.ndarray,
    inner_targets: np.ndarray,
    inner_masks: np.ndarray,
    *,
    args: argparse.Namespace,
    device: torch.device,
    pos_weight_values: np.ndarray,
) -> tuple[object, list[dict], dict]:
    feature_dim = features.shape[1]
    seed_everything(args.seed)
    head = build_head(feature_dim=feature_dim, num_labels=3, dropout=DROPOUT).to(device)
    optimizer = AdamW(head.parameters(), lr=HEAD_LR, weight_decay=WEIGHT_DECAY)
    scheduler = build_scheduler(optimizer, args.epochs, WARMUP_EPOCHS)
    pos_weight = torch.tensor(pos_weight_values, dtype=torch.float32, device=device)

    X = torch.from_numpy(features)
    y = torch.from_numpy(targets)
    m = torch.from_numpy(masks)
    inner_X = torch.from_numpy(inner_features)
    inner_y = torch.from_numpy(inner_targets)
    inner_m = torch.from_numpy(inner_masks)

    best_ap = -1.0
    best_state = copy.deepcopy(head.state_dict())
    best_epoch = 0
    best_metrics: dict = {}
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
            batch_m = m[index].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = head(batch_x)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, batch_y, reduction="none", pos_weight=pos_weight,
            )
            loss = (loss * batch_m).sum() / batch_m.sum().clamp(min=1.0)
            loss.backward()
            if GRAD_CLIP_NORM:
                torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            running_loss += float(loss.item()) * len(index)
        scheduler.step()

        _, metrics = evaluate_head(head, inner_X.numpy(), inner_targets, inner_masks, device)
        row = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(n, 1), 6),
            "inner_macro_ap": round(metrics["macro_ap"], 6),
            "inner_macro_f1_at_0.5": round(metrics["macro_f1_at_0.5"], 6),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        print(f"    epoch {epoch:02d}/{args.epochs:02d} | loss {row['train_loss']:.4f} | "
              f"inner mAP {row['inner_macro_ap']:.4f} | "
              f"inner F1@0.5 {row['inner_macro_f1_at_0.5']:.4f}", flush=True)

        if metrics["macro_ap"] > best_ap:
            best_ap = metrics["macro_ap"]
            best_state = copy.deepcopy(head.state_dict())
            best_epoch = epoch
            best_metrics = metrics
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"    early stopping at epoch {epoch}", flush=True)
                break

    head.load_state_dict(best_state)
    head.eval()
    return head, history, {
        "best_epoch": best_epoch,
        "best_inner_macro_ap": float(best_ap),
        **best_metrics,
    }


def tune_thresholds(
    rows: Sequence[dict],
    probs: np.ndarray,
    window: int,
) -> tuple[dict, np.ndarray, dict]:
    smoothed = np.zeros_like(probs)
    for label in range(probs.shape[1]):
        smoothed[:, label] = smooth_by_session(rows, probs[:, label], window)

    thresholds: dict[str, float] = {}
    details: dict[str, dict] = {}
    for label_index, label in enumerate(LABEL_NAMES):
        mask_field = f"m_{label}"
        selected = [i for i, row in enumerate(rows) if row[mask_field] == 1]
        truth = np.asarray([rows[i][f"y_{label}"] for i in selected], dtype=np.int64)
        scores = smoothed[selected, label_index]
        if len(selected) and truth.sum() > 0:
            cut, f1 = best_threshold(truth, scores, THRESHOLD_GRID)
            report = binary_metrics(truth, scores, cut)
        else:
            cut, f1 = 0.5, float("nan")
            report = {}
        thresholds[label] = float(cut)
        details[label] = {
            "threshold": float(cut),
            "inner_f1": float(f1),
            "support": int(len(selected)),
            "positives": int(truth.sum()) if len(selected) else 0,
            **report,
        }
    return thresholds, smoothed, details


def true_state(row: dict, loose: bool = False) -> str:
    yawn_mask = row["m_yawning_loose"] if loose else row["m_yawning"]
    if yawn_mask and row["y_yawning"]:
        return "yawning"
    if row["m_drowsy"]:
        return "drowsy" if row["y_drowsy"] else "alert"
    return ""


def predicted_state(row: dict, p_drowsy: float, p_yawning: float,
                    thresholds: dict[str, float]) -> str:
    if p_yawning >= thresholds["yawning"]:
        return "yawning"
    if p_drowsy >= thresholds["drowsy"]:
        return "drowsy"
    return "alert"


def write_rows(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_arm(
    arm: str,
    view: str,
    rows: list[dict],
    folds: dict,
    features: np.ndarray,
    has_view: np.ndarray,
    *,
    args: argparse.Namespace,
    device: torch.device,
    fold_numbers: Sequence[int],
) -> dict:
    arm_checkpoint_dir = CHECKPOINT_DIR / arm
    predictions_path = RESULTS_DIR / f"predictions_{arm}.csv"
    summary_path = RESULTS_DIR / f"training_{arm}.json"
    if predictions_path.is_file() and summary_path.is_file() and not args.overwrite:
        print(f"[{arm}] predictions already exist; skipping (use --overwrite)")
        return json.loads(summary_path.read_text(encoding="utf-8"))

    all_predictions: list[dict] = []
    summary: dict = {"arm": arm, "view": view, "folds": {}}

    for fold in fold_numbers:
        fold_info = folds["folds"][str(fold)]
        test_drivers = list(fold_info["test_drivers"])
        inner_drivers = list(fold_info["inner_val_drivers"])
        train_drivers = sorted(
            set(folds["drivers"]) - set(test_drivers) - set(inner_drivers)
        )

        train_idx = [i for i in primary_rows(rows, train_drivers) if has_view[i]]
        inner_idx = [i for i in primary_rows(rows, inner_drivers) if has_view[i]]
        test_idx = [i for i in primary_rows(rows, test_drivers) if has_view[i]]
        if not train_idx or not inner_idx or not test_idx:
            raise SystemExit(
                f"[{arm}] fold {fold}: empty split "
                f"(train={len(train_idx)}, inner={len(inner_idx)}, test={len(test_idx)})"
            )

        train_x = features[train_idx]
        train_y, train_m = target_matrix([rows[i] for i in train_idx])
        inner_x = features[inner_idx]
        inner_y, inner_m = target_matrix([rows[i] for i in inner_idx])
        test_x = features[test_idx]
        test_y, test_m = target_matrix([rows[i] for i in test_idx])

        weights = pos_weights(train_y, train_m)
        print(f"\n[{arm}] fold {fold} | train={len(train_idx)} inner={len(inner_idx)} "
              f"test={len(test_idx)} | pos_weight={weights.round(3).tolist()}")

        head, history, train_metrics = train_head(
            train_x, train_y, train_m,
            inner_x, inner_y, inner_m,
            args=args, device=device, pos_weight_values=weights,
        )

        inner_rows = [rows[i] for i in inner_idx]
        test_rows = [rows[i] for i in test_idx]
        inner_probs = predict_logits(head, inner_x, device)
        inner_probs = 1.0 / (1.0 + np.exp(-inner_probs))
        test_probs = predict_logits(head, test_x, device)
        test_probs = 1.0 / (1.0 + np.exp(-test_probs))

        thresholds, _, threshold_details = tune_thresholds(inner_rows, inner_probs, WINDOW)
        test_smoothed = np.zeros_like(test_probs)
        for label in range(test_probs.shape[1]):
            test_smoothed[:, label] = smooth_by_session(test_rows, test_probs[:, label], WINDOW)

        for row_index, row in enumerate(test_rows):
            p_drowsy, p_yawning, p_distracted = test_probs[row_index]
            sd, sy, sdist = test_smoothed[row_index]
            task = "distraction" if row["m_distraction"] else "state"
            state_true = true_state(row, loose=False)
            state_true_loose = true_state(row, loose=True)
            state_pred = predicted_state(row, sd, sy, thresholds) if task == "state" else ""
            distracted_pred = "" if task == "state" else int(sdist >= thresholds["distracted"])
            all_predictions.append({
                "arm": arm,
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
                "p_drowsy": round(float(p_drowsy), 6),
                "p_yawning": round(float(p_yawning), 6),
                "p_distracted": round(float(p_distracted), 6),
                "p_drowsy_smooth": round(float(sd), 6),
                "p_yawning_smooth": round(float(sy), 6),
                "p_distracted_smooth": round(float(sdist), 6),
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

        checkpoint_path = save_head_checkpoint(
            arm_checkpoint_dir / f"fold_{fold}.pt",
            head,
            feature_dim=features.shape[1],
            label_names=LABEL_NAMES,
            feature_view=view,
            img_size=int(448 if view in ("whole448", "driver448") else 224),
            thresholds=thresholds,
            fold=fold,
            train_drivers=train_drivers,
            inner_val_drivers=inner_drivers,
            test_drivers=test_drivers,
            pos_weight=weights.tolist(),
            best_epoch=train_metrics["best_epoch"],
            metrics=train_metrics,
        )
        history_path = RESULTS_DIR / f"history_{arm}_fold{fold}.csv"
        write_rows(history_path, history, list(history[0].keys()))

        summary["folds"][str(fold)] = {
            "test_drivers": test_drivers,
            "inner_val_drivers": inner_drivers,
            "train_drivers": train_drivers,
            "rows": {"train": len(train_idx), "inner": len(inner_idx), "test": len(test_idx)},
            "pos_weight": weights.tolist(),
            "thresholds": thresholds,
            "threshold_details": threshold_details,
            "training": train_metrics,
            "checkpoint": str(checkpoint_path),
            "history": str(history_path),
        }
        print(f"  fold {fold} thresholds: "
              f"drowsy={thresholds['drowsy']:.2f} "
              f"yawn={thresholds['yawning']:.2f} "
              f"distracted={thresholds['distracted']:.2f}")

    summary["thresholds_mean"] = {
        label: float(np.mean([summary["folds"][str(f)]["thresholds"][label]
                              for f in fold_numbers]))
        for label in LABEL_NAMES
    }
    summary["thresholds_std"] = {
        label: float(np.std([summary["folds"][str(f)]["thresholds"][label]
                             for f in fold_numbers]))
        for label in LABEL_NAMES
    }
    write_rows(predictions_path, all_predictions, PREDICTION_FIELDS)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[{arm}] predictions -> {predictions_path}")
    print(f"[{arm}] training summary -> {summary_path}")
    return summary


def main() -> None:
    args = parse_args()
    arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
    unknown = [arm for arm in arms if arm not in ARM_VIEWS]
    if unknown:
        raise SystemExit(f"Unknown arms: {unknown}. Choose from {list(ARM_VIEWS)}")
    fold_numbers = [int(value) for value in args.folds.split(",") if value.strip()]

    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")
    rows = load_manifest()
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    print(f"Manifest rows: {len(rows)} | folds: {fold_numbers} | arms: {arms}")

    for arm in arms:
        view = ARM_VIEWS[arm]
        print(f"\n=== Loading features for {arm} ({view}) ===")
        features, has_view = load_dense_features(view, len(rows))
        print(f"  cached rows: {int(has_view.sum())}/{len(rows)}")
        run_arm(arm, view, rows, folds, features, has_view,
                args=args, device=device, fold_numbers=fold_numbers)


if __name__ == "__main__":
    main()
