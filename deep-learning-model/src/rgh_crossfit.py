"""Nested driver-disjoint cross-fit of the frozen-backbone CNN heads for RGH.

For every outer fold and every driver in that fold's training split, the task
heads are refitted on the other training drivers (a 5-group nested driver
cross-fit) and used to score the held-out training drivers.  Inner-validation
and outer-test scores come from the existing outer-fold base models
(``checkpoints/v2/fold_k`` for drowsiness and the committed
``F6_gated_ebsqrt`` fold predictions for distraction).  This gives the RGH
gate honest, non-in-sample CNN scores on which to fit its parameters without
touching outer-test labels.

Outputs (under ``experiments/hybrid/rgh/features/``):

* ``drowsiness_crossfit_fold{k}.npz``: raw/smoothed probs, causal z scores,
  deployed thresholds, split codes and availability flags for all drowsiness
  manifest rows.
* ``distraction_crossfit_fold{k}.npz``: raw/smoothed probabilities, deployed
  threshold, view gate weights, split codes and availability flags for all
  distraction/gaze manifest rows.

Run from the repository root with the deep-learning environment::

    ..\\venv-dl\\Scripts\\python.exe deep-learning-model\\src\\rgh_crossfit.py
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


def _ensure_paths() -> None:
    deep_src = Path(__file__).resolve().parent
    thesis_root = deep_src.parents[1]
    # Keep deep-learning-model/src ahead of repo src/ so ``metrics`` resolves
    # to the deep-learning metrics module.
    for path in (str(thesis_root), str(deep_src)):
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)


_ensure_paths()

import torch  # noqa: E402

import drowsiness_realtime_eval as dre  # noqa: E402
import wfml_baseline as wb  # noqa: E402
from distraction_multicrop_fusion import (  # noqa: E402
    GatedLinearFusion,
    VIEW_DIMS,
    VIEWS,
    class_weights,
    event_duration_weights,
    load_dataset,
    predict_binary,
)
from hybrid import fold_driver_splits, nested_driver_groups  # noqa: E402
from utils import describe_device, get_device, seed_everything  # noqa: E402
from wfml_config import (  # noqa: E402
    CHECKPOINT_DIR,
    DROPOUT,
    EPOCHS,
    FOLDS_PATH,
    GRAD_CLIP_NORM,
    HEAD_LR,
    PROFILE_SUFFIX,
    PROJECT_ROOT,
    SAMPLE_FPS,
    WARMUP_EPOCHS,
    WEIGHT_DECAY,
)
from wfml_data import load_dense_features, load_manifest  # noqa: E402
from wfml_metrics import smooth_by_session  # noqa: E402
from wfml_model import build_binary_head, load_binary_head_checkpoint  # noqa: E402
from eye_aux import (
    augment_eye_features_for_indices,
    fit_normalizer,
    meta_from_checkpoint,
    raw_aux_matrix,
)

THESIS_ROOT = PROJECT_ROOT.parent
HYBRID_DIR = PROJECT_ROOT / "experiments" / "hybrid"
FEATURES_DIR = HYBRID_DIR / "rgh" / "features"
DROWSINESS_DEPLOY_CONFIG = (
    PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
    / f"drowsiness_realtime{PROFILE_SUFFIX}" / "deploy_config.json"
)
DROWSINESS_RECORDS = (
    PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
    / f"drowsiness_realtime{PROFILE_SUFFIX}" / "records.csv"
)
DROWSINESS_INNER_RECORDS = HYBRID_DIR / "inner_drowsiness_records.csv"
DISTRACTION_PREDICTIONS = (
    PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
    / "distraction_final" / "predictions.csv"
)
DISTRACTION_TRAINING = (
    PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
    / "distraction_final" / "training.json"
)
DISTRACTION_VARIANT = "F6_gated_ebsqrt"
DISTRACTION_SEED = 42
DISTRACTION_THRESHOLD = 0.59
NESTED_GROUPS = 5


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_predictions_lookup() -> dict[tuple[int, str, str, int], dict]:
    lookup: dict[tuple[int, str, str, int], dict] = {}
    with DISTRACTION_PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("variant") != DISTRACTION_VARIANT:
                continue
            if int(raw["seed"]) != DISTRACTION_SEED:
                continue
            key = (
                int(raw["fold"]),
                raw["split"],
                raw["session"],
                int(raw["frame_index"]),
            )
            lookup[key] = {
                "p_raw": float(raw["p_raw"]),
                "p_smooth": float(raw["p_smooth"]),
                "threshold": float(raw["threshold_scoped_event_fa30"]),
            }
    return lookup


# ---------------------------------------------------------------------------
# Drowsiness
# ---------------------------------------------------------------------------


def build_lr_scheduler(optimizer: torch.optim.Optimizer, epochs: int = EPOCHS) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_epochs = max(0, min(WARMUP_EPOCHS, epochs))

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_head_prefix(
    features: np.ndarray,
    labels: np.ndarray,
    epochs_target: int,
    device: torch.device,
    seed: int = 42,
    batch_size: int = 128,
) -> object:
    """Train a V2 binary head for a fixed prefix of the 30-epoch base recipe."""
    seed_everything(seed)
    head = build_binary_head(features.shape[1], num_classes=2, dropout=DROPOUT).to(device)
    weights = torch.tensor(wb.class_weights(labels), dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(head.parameters(), lr=HEAD_LR, weight_decay=WEIGHT_DECAY)
    scheduler = build_lr_scheduler(optimizer, epochs=EPOCHS)
    X = torch.from_numpy(np.ascontiguousarray(features))
    y = torch.from_numpy(labels.astype(np.int64))
    n = len(X)
    epochs_target = max(1, int(epochs_target))
    for _ in range(epochs_target):
        head.train()
        permutation = torch.randperm(n)
        for start in range(0, n, batch_size):
            index = permutation[start:start + batch_size]
            batch_x = X[index].to(device)
            batch_y = y[index].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            if GRAD_CLIP_NORM:
                torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
        scheduler.step()
    head.eval()
    return head


def train_eye_head_prefix(
    features: np.ndarray,
    labels: np.ndarray,
    epochs_target: int,
    device: torch.device,
    seed: int = 42,
    batch_size: int = 128,
) -> object:
    """Train the current aux eye-state head for a fixed number of epochs."""
    seed_everything(seed)
    head = build_binary_head(features.shape[1], num_classes=2, dropout=wb.EYE_DROPOUT).to(device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=wb.EYE_LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(head.parameters(), lr=HEAD_LR, weight_decay=WEIGHT_DECAY)
    scheduler = build_lr_scheduler(optimizer, epochs=EPOCHS)
    X = torch.from_numpy(np.ascontiguousarray(features))
    y = torch.from_numpy(labels.astype(np.int64))
    n = len(X)
    epochs_target = max(1, int(epochs_target))
    for _ in range(epochs_target):
        head.train()
        permutation = torch.randperm(n)
        for start in range(0, n, batch_size):
            index = permutation[start:start + batch_size]
            batch_x = X[index].to(device)
            batch_y = y[index].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            if GRAD_CLIP_NORM:
                torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
        scheduler.step()
    head.eval()
    return head


def _fallback_stats(head, features_subset: np.ndarray, rows_subset: list[dict],
                    device: torch.device) -> tuple[float, float]:
    if len(rows_subset) == 0:
        return 0.5, 0.1
    raw = wb.positive_prob(head, features_subset, device)
    smooth = dre.causal_smooth(rows_subset, raw, dre.WINDOW)
    return float(np.mean(smooth)), float(np.std(smooth))


def build_drowsiness_crossfit(
    rows: list[dict], folds: dict, device: torch.device, only_folds: list[int]
) -> None:
    deploy = _read_json(DROWSINESS_DEPLOY_CONFIG)
    state_npz = np.load(FEATURES_DIR / "drowsiness_rule_fold1.npz")
    state_row_ids = np.asarray(state_npz["row_ids"], dtype=np.int64)
    state_rows = [rows[int(index)] for index in state_row_ids]
    state_drivers = np.asarray([row["driver"] for row in state_rows])
    state_sessions = np.asarray([row["session"] for row in state_rows])
    state_frames = np.asarray([int(row["frame_index"]) for row in state_rows], dtype=np.int64)
    state_times = np.asarray([float(row["timestamp"]) for row in state_rows], dtype=np.float64)
    n_state = len(state_rows)

    print(f"Loading drowsiness crop features for {n_state} state rows...", flush=True)
    eye_features, eye_has = load_dense_features("eye224", len(rows))
    mouth_features, mouth_has = load_dense_features("mouth224", len(rows))
    aux_raw_full = raw_aux_matrix(rows)
    mouth_matrix = np.ascontiguousarray(mouth_features[state_row_ids], dtype=np.float32)
    has_eye_state = np.asarray(eye_has[state_row_ids], dtype=bool)
    has_mouth_state = np.asarray(mouth_has[state_row_ids], dtype=bool)
    has_face_state = np.asarray(
        [bool(row["v2_valid"] and row["face_path"]) for row in state_rows], dtype=bool
    )
    del mouth_features
    gc.collect()

    # Existing records used only for parity sanity checks.
    existing: dict[int, dict[tuple[str, str, int], tuple[float, float]]] = defaultdict(dict)
    if DROWSINESS_INNER_RECORDS.is_file():
        with DROWSINESS_INNER_RECORDS.open(newline="", encoding="utf-8") as handle:
            for raw in csv.DictReader(handle):
                fold = int(raw["fold"])
                existing[fold][(
                    raw["driver"], raw["session"], int(raw["frame_index"])
                )] = (float(raw["p_drowsy"]), float(raw["p_yawning"]))
    with DROWSINESS_RECORDS.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("protocol") != dre.PRIMARY_PROTOCOL:
                continue
            fold = int(raw["fold"])
            existing[fold][(
                raw["driver"], raw["session"], int(raw["frame_index"])
            )] = (float(raw["p_drowsy"]), float(raw["p_yawning"]))

    meta: dict = {"folds": {}}
    for fold in only_folds:
        started = time.time()
        split_drivers = fold_driver_splits(folds, fold)
        state_train_drivers = [
            driver for driver in split_drivers["train"]
            if driver in set(state_drivers.tolist())
        ]
        inner_drivers = set(split_drivers["inner"])
        test_drivers = set(split_drivers["test"])
        cfg = deploy["folds"][str(fold)]
        warmup = int(cfg.get("warmup_frames", round(10.0 * SAMPLE_FPS)))
        print(
            f"\n=== drowsiness fold {fold}: train={state_train_drivers} "
            f"inner={sorted(inner_drivers)} test={sorted(test_drivers)} ===",
            flush=True,
        )

        # Base fold models (trained on the outer-fold training drivers only).
        base_eye, eye_ckpt = load_binary_head_checkpoint(
            CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "eye_state.pt", device
        )
        base_mouth, mouth_ckpt = load_binary_head_checkpoint(
            CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "mouth_yawn.pt", device
        )
        eye_meta = meta_from_checkpoint(eye_ckpt)
        eye_state_matrix = augment_eye_features_for_indices(
            rows, eye_features, state_row_ids, eye_meta)
        raw_eye_base = wb.positive_prob(base_eye, eye_state_matrix, device)
        raw_mouth_base = wb.positive_prob(base_mouth, mouth_matrix, device)

        arrays = {
            "drowsy_raw_prob": np.full(n_state, np.nan, dtype=np.float64),
            "drowsy_smooth_prob": np.full(n_state, np.nan, dtype=np.float64),
            "drowsy_score": np.full(n_state, np.nan, dtype=np.float64),
            "drowsy_threshold": np.full(n_state, np.nan, dtype=np.float64),
            "drowsy_fallback_mean": np.full(n_state, np.nan, dtype=np.float64),
            "drowsy_fallback_std": np.full(n_state, np.nan, dtype=np.float64),
            "yawning_raw_prob": np.full(n_state, np.nan, dtype=np.float64),
            "yawning_smooth_prob": np.full(n_state, np.nan, dtype=np.float64),
            "yawning_score": np.full(n_state, np.nan, dtype=np.float64),
            "yawning_threshold": np.full(n_state, np.nan, dtype=np.float64),
            "yawning_fallback_mean": np.full(n_state, np.nan, dtype=np.float64),
            "yawning_fallback_std": np.full(n_state, np.nan, dtype=np.float64),
        }
        split_codes = np.full(n_state, -1, dtype=np.int8)

        # Inner + test rows scored with the outer-fold base CNN and fold fallback.
        eval_positions = np.asarray([
            pos for pos, driver in enumerate(state_drivers)
            if driver in inner_drivers or driver in test_drivers
        ], dtype=np.int64)
        eval_rows = [state_rows[int(pos)] for pos in eval_positions]
        eye_smooth = dre.causal_smooth(
            eval_rows, raw_eye_base[eval_positions], dre.WINDOW
        )
        mouth_smooth = dre.causal_smooth(
            eval_rows, raw_mouth_base[eval_positions], dre.WINDOW
        )
        mouth_z = dre.causal_expanding(
            eval_rows, mouth_smooth,
            float(cfg["fallback_mean_yawning"]), float(cfg["fallback_std_yawning"]),
            warmup,
        )
        for local, pos in enumerate(eval_positions):
            pos = int(pos)
            driver = str(state_drivers[pos])
            split_codes[pos] = 1 if driver in inner_drivers else 2
            arrays["drowsy_raw_prob"][pos] = raw_eye_base[pos]
            arrays["drowsy_smooth_prob"][pos] = eye_smooth[local]
            arrays["drowsy_score"][pos] = eye_smooth[local]
            arrays["drowsy_threshold"][pos] = float(cfg["threshold_drowsy"])
            arrays["drowsy_fallback_mean"][pos] = float(cfg["fallback_mean_drowsy"])
            arrays["drowsy_fallback_std"][pos] = float(cfg["fallback_std_drowsy"])
            arrays["yawning_raw_prob"][pos] = raw_mouth_base[pos]
            arrays["yawning_smooth_prob"][pos] = mouth_smooth[local]
            arrays["yawning_score"][pos] = mouth_z[local]
            arrays["yawning_threshold"][pos] = float(cfg["threshold_yawning"])
            arrays["yawning_fallback_mean"][pos] = float(cfg["fallback_mean_yawning"])
            arrays["yawning_fallback_std"][pos] = float(cfg["fallback_std_yawning"])

        # Parity check of inner/test z scores against committed records.
        max_diff = 0.0
        compared = 0
        for pos in eval_positions:
            pos = int(pos)
            key = (
                str(state_drivers[pos]), str(state_sessions[pos]), int(state_frames[pos])
            )
            expected = existing[fold].get(key)
            if expected is None:
                continue
            compared += 1
            max_diff = max(
                max_diff,
                abs(arrays["drowsy_score"][pos] - expected[0]),
                abs(arrays["yawning_score"][pos] - expected[1]),
            )
        print(
            f"  parity vs committed inner/test records: {compared} rows, "
            f"max |z diff| = {max_diff:.2e}",
            flush=True,
        )
        if compared == 0 or max_diff > 1e-3:
            raise SystemExit(
                f"drowsiness fold {fold} base-model z replay does not match records "
                f"(compared={compared}, max_diff={max_diff})"
            )

        # Nested cross-fit on the outer-fold training drivers.
        groups = nested_driver_groups(state_train_drivers, NESTED_GROUPS)
        best_epochs = {
            "drowsy": int(eye_ckpt.get("best_epoch") or 10),
            "yawning": int(mouth_ckpt.get("best_epoch") or 10),
        }
        meta["folds"][str(fold)] = {
            "split_drivers": split_drivers,
            "state_train_drivers": state_train_drivers,
            "nested_groups": groups,
            "base_best_epochs": best_epochs,
            "parity_rows": compared,
            "parity_max_abs_z_diff": max_diff,
        }
        print(f"  nested groups: {groups} | epochs {best_epochs}", flush=True)

        for group_index, heldout_drivers in enumerate(groups):
            heldout_set = set(heldout_drivers)
            nested_train_drivers = [
                driver for driver in state_train_drivers
                if driver not in heldout_set
            ]
            nested_train_set = set(nested_train_drivers)
            positions_train = np.asarray([
                pos for pos, driver in enumerate(state_drivers)
                if driver in nested_train_set
            ], dtype=np.int64)
            positions_heldout = np.asarray([
                pos for pos, driver in enumerate(state_drivers)
                if driver in heldout_set
            ], dtype=np.int64)
            if len(positions_train) == 0 or len(positions_heldout) == 0:
                raise SystemExit(f"empty nested split fold {fold} group {group_index}")

            # Eye (drowsy) head: current X1+aux recipe on nested training drivers.
            eye_train_pos = np.asarray([
                int(pos) for pos in positions_train
                if state_rows[int(pos)]["m_eye_closed"] == 1 and has_eye_state[int(pos)]
            ], dtype=np.int64)
            eye_train_y = np.asarray([
                int(state_rows[int(pos)]["y_eye_closed"]) for pos in eye_train_pos
            ], dtype=np.int64)
            eye_train_ids = state_row_ids[eye_train_pos]
            nested_base_indices = wb.primary_indices(rows, nested_train_drivers)
            extra_neg_ids = np.asarray(
                wb.select_eye_extra_negatives(
                    rows, nested_base_indices, len(eye_train_pos), eye_has),
                dtype=np.int64,
            )
            eye_fit_ids = np.concatenate([eye_train_ids, extra_neg_ids])
            eye_fit_y = np.concatenate([
                eye_train_y, np.zeros(len(extra_neg_ids), dtype=np.int64)])
            eye_nested_meta = fit_normalizer(aux_raw_full, eye_fit_ids)
            eye_fit_X = augment_eye_features_for_indices(
                rows, eye_features, eye_fit_ids, eye_nested_meta)
            eye_head = train_eye_head_prefix(
                eye_fit_X, eye_fit_y, best_epochs["drowsy"], device,
                seed=42 + fold * 10 + group_index,
            )
            # Mouth (yawning) head: label y_yawning on m_yawning rows.
            mouth_train_pos = np.asarray([
                int(pos) for pos in positions_train
                if state_rows[int(pos)]["m_yawning"] == 1 and has_mouth_state[int(pos)]
            ], dtype=np.int64)
            mouth_train_y = np.asarray([
                int(state_rows[int(pos)]["y_yawning"]) for pos in mouth_train_pos
            ], dtype=np.int64)
            mouth_head = train_head_prefix(
                mouth_matrix[mouth_train_pos], mouth_train_y,
                best_epochs["yawning"], device,
                seed=143 + fold * 10 + group_index,
            )

            # Fallback statistics recomputed inside this nested training split.
            train_drowsy_pos = np.asarray([
                int(pos) for pos in positions_train
                if state_rows[int(pos)]["m_drowsy"] == 1 and has_eye_state[int(pos)]
            ], dtype=np.int64)
            train_yawn_pos = np.asarray([
                int(pos) for pos in positions_train
                if state_rows[int(pos)]["m_yawning"] == 1 and has_mouth_state[int(pos)]
            ], dtype=np.int64)
            train_drowsy_ids = state_row_ids[train_drowsy_pos]
            train_drowsy_X = augment_eye_features_for_indices(
                rows, eye_features, train_drowsy_ids, eye_nested_meta)
            fallback_eye = _fallback_stats(
                eye_head, train_drowsy_X,
                [state_rows[int(pos)] for pos in train_drowsy_pos], device,
            )
            fallback_mouth = _fallback_stats(
                mouth_head, mouth_matrix[train_yawn_pos],
                [state_rows[int(pos)] for pos in train_yawn_pos], device,
            )

            heldout_rows = [state_rows[int(pos)] for pos in positions_heldout]
            heldout_X = augment_eye_features_for_indices(
                rows, eye_features, state_row_ids[positions_heldout], eye_nested_meta)
            raw_eye = wb.positive_prob(eye_head, heldout_X, device)
            raw_mouth = wb.positive_prob(mouth_head, mouth_matrix[positions_heldout], device)
            smooth_eye = dre.causal_smooth(heldout_rows, raw_eye, dre.WINDOW)
            smooth_mouth = dre.causal_smooth(heldout_rows, raw_mouth, dre.WINDOW)
            z_mouth = dre.causal_expanding(
                heldout_rows, smooth_mouth, fallback_mouth[0], fallback_mouth[1], warmup
            )
            for local, pos in enumerate(positions_heldout):
                pos = int(pos)
                split_codes[pos] = 0
                arrays["drowsy_raw_prob"][pos] = raw_eye[local]
                arrays["drowsy_smooth_prob"][pos] = smooth_eye[local]
                arrays["drowsy_score"][pos] = smooth_eye[local]
                arrays["drowsy_threshold"][pos] = float(cfg["threshold_drowsy"])
                arrays["drowsy_fallback_mean"][pos] = fallback_eye[0]
                arrays["drowsy_fallback_std"][pos] = fallback_eye[1]
                arrays["yawning_raw_prob"][pos] = raw_mouth[local]
                arrays["yawning_smooth_prob"][pos] = smooth_mouth[local]
                arrays["yawning_score"][pos] = z_mouth[local]
                arrays["yawning_threshold"][pos] = float(cfg["threshold_yawning"])
                arrays["yawning_fallback_mean"][pos] = fallback_mouth[0]
                arrays["yawning_fallback_std"][pos] = fallback_mouth[1]
            print(
                f"  nested split {group_index + 1}/{len(groups)} heldout="
                f"{heldout_drivers} rows={len(positions_heldout)}",
                flush=True,
            )

        if (split_codes < 0).any():
            raise SystemExit(f"fold {fold}: {int((split_codes < 0).sum())} unassigned state rows")
        out = FEATURES_DIR / f"drowsiness_crossfit_fold{fold}.npz"
        np.savez_compressed(
            out,
            row_ids=state_row_ids,
            split=split_codes,
            drivers=state_drivers.astype("U16"),
            sessions=state_sessions.astype("U128"),
            frame_indices=state_frames,
            timestamps=state_times,
            has_eye=has_eye_state,
            has_mouth=has_mouth_state,
            has_face=has_face_state,
            **arrays,
        )
        print(
            f"  saved {out.name} in {time.time() - started:.1f}s "
            f"(train={int((split_codes == 0).sum())}, "
            f"inner={int((split_codes == 1).sum())}, test={int((split_codes == 2).sum())})",
            flush=True,
        )

    (FEATURES_DIR / "drowsiness_crossfit_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    del eye_features, mouth_matrix, aux_raw_full
    gc.collect()


# ---------------------------------------------------------------------------
# Distraction
# ---------------------------------------------------------------------------


def train_f6_nested(
    blocks_torch: list[torch.Tensor],
    train_idx: np.ndarray,
    labels: np.ndarray,
    sample_weights: np.ndarray,
    epochs: int,
    seed_value: int,
    device: torch.device,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
) -> GatedLinearFusion:
    torch.manual_seed(seed_value)
    np.random.seed(seed_value)
    model = GatedLinearFusion([VIEW_DIMS[view] for view in VIEWS], dropout=0.3)
    model = model.to(device)
    train_y = labels[train_idx]
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights(train_y), dtype=torch.float32, device=device),
        label_smoothing=0.1,
        reduction="none",
    )
    values = np.asarray(sample_weights, dtype=np.float64).copy()
    positive = train_y == 1
    if positive.any():
        mean = float(values[positive].mean())
        if mean > 0:
            values[positive] /= mean
    values[~positive] = 1.0
    sample = torch.tensor(values, dtype=torch.float32, device=device)
    target = torch.from_numpy(train_y.astype(np.int64))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(int(seed_value))
    n = len(train_idx)
    for _ in range(int(epochs)):
        model.train()
        order = torch.randperm(n, generator=generator)
        for start in range(0, n, batch_size):
            batch_local = order[start:start + batch_size]
            batch_idx = torch.as_tensor(
                train_idx[batch_local.numpy()], dtype=torch.long
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model([block[batch_idx].to(device) for block in blocks_torch])
            losses = criterion(logits, target[batch_local].to(device))
            weights_batch = sample[batch_local].to(device)
            loss = (losses * weights_batch).sum() / weights_batch.sum().clamp(min=1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    model.eval()
    return model


def build_distraction_crossfit(
    rows: list[dict], folds: dict, device: torch.device, only_folds: list[int]
) -> None:
    print("\nLoading distraction multi-view features...", flush=True)
    data = load_dataset()
    data_rows = data["rows"]
    blocks = data["blocks"]
    y_full = data["y_full"]
    y_obs = data["y_obs"]
    m_scorable = data["m_scorable"]
    n_dist = len(data_rows)
    print(f"  distraction rows: {n_dist}", flush=True)

    rule_npz = np.load(FEATURES_DIR / "distraction_rule.npz")
    row_ids = np.asarray(rule_npz["row_ids"], dtype=np.int64)
    key_to_manifest = {
        (row["session"], int(row["frame_index"])): int(index)
        for index, row in enumerate(rows)
    }
    row_id_to_feature_pos = {int(row_id): pos for pos, row_id in enumerate(row_ids)}
    dataset_to_feature = np.empty(n_dist, dtype=np.int64)
    drivers = np.empty(n_dist, dtype=object)
    sessions = np.empty(n_dist, dtype=object)
    frames = np.empty(n_dist, dtype=np.int64)
    for index, row in enumerate(data_rows):
        manifest_idx = key_to_manifest[(row["session"], int(row["frame_index"]))]
        dataset_to_feature[index] = row_id_to_feature_pos[manifest_idx]
        drivers[index] = row["driver"]
        sessions[index] = row["session"]
        frames[index] = int(row["frame_index"])
    if len(set(dataset_to_feature.tolist())) != n_dist:
        raise SystemExit("distraction rows do not map one-to-one onto rule feature rows")

    driver_by_feature = np.empty(n_dist, dtype=object)
    for index in range(n_dist):
        driver_by_feature[int(dataset_to_feature[index])] = drivers[index]

    weights_all = event_duration_weights(data_rows, y_full, "inv_sqrt")
    predictions = _read_predictions_lookup()
    training = _read_json(DISTRACTION_TRAINING)[DISTRACTION_VARIANT][str(DISTRACTION_SEED)]["folds"]

    blocks_torch = [
        torch.from_numpy(np.ascontiguousarray(blocks[view])) for view in VIEWS
    ]
    meta: dict = {"folds": {}}

    for fold in only_folds:
        started = time.time()
        split_drivers = fold_driver_splits(folds, fold)
        train_drivers = set(split_drivers["train"])
        inner_drivers = set(split_drivers["inner"])
        test_drivers = set(split_drivers["test"])
        gates = [float(value) for value in training[str(fold)]["gates"]]
        print(
            f"\n=== distraction fold {fold}: train={sorted(train_drivers)} "
            f"inner={sorted(inner_drivers)} test={sorted(test_drivers)} ===",
            flush=True,
        )
        raw = np.full(n_dist, np.nan, dtype=np.float64)
        smooth = np.full(n_dist, np.nan, dtype=np.float64)
        threshold = np.full(n_dist, np.nan, dtype=np.float64)
        gate_arr = np.full((n_dist, 3), np.nan, dtype=np.float64)
        split_codes = np.full(n_dist, -1, dtype=np.int8)
        available = np.zeros(n_dist, dtype=bool)
        for pos in range(n_dist):
            driver = driver_by_feature[pos]
            if driver in train_drivers:
                split_codes[pos] = 0
            elif driver in inner_drivers:
                split_codes[pos] = 1
            elif driver in test_drivers:
                split_codes[pos] = 2
            else:
                raise SystemExit(f"fold {fold}: driver {driver} not in split")

        # Inner + test base fold predictions from committed F6 predictions.
        inner_count = test_count = 0
        for index in range(n_dist):
            driver = drivers[index]
            if driver not in inner_drivers and driver not in test_drivers:
                continue
            split_name = "inner" if driver in inner_drivers else "test"
            key = (fold, split_name, str(sessions[index]), int(frames[index]))
            record = predictions.get(key)
            if record is None:
                if split_name == "test":
                    raise SystemExit(f"fold {fold}: missing test prediction for {key}")
                continue
            pos = int(dataset_to_feature[index])
            available[pos] = True
            raw[pos] = record["p_raw"]
            smooth[pos] = record["p_smooth"]
            threshold[pos] = record["threshold"]
            gate_arr[pos] = gates
            if split_name == "inner":
                inner_count += 1
            else:
                test_count += 1
        print(
            f"  base inner rows={inner_count} test rows={test_count} "
            f"gates={[round(value, 4) for value in gates]}",
            flush=True,
        )
        if inner_count == 0 or test_count == 0:
            raise SystemExit(f"fold {fold}: missing base inner/test predictions")

        # Nested driver cross-fit on the outer-fold training drivers.
        groups = nested_driver_groups(sorted(train_drivers), NESTED_GROUPS)
        meta["folds"][str(fold)] = {
            "split_drivers": split_drivers,
            "nested_groups": groups,
            "base_gates": gates,
            "inner_available_rows": inner_count,
            "test_available_rows": test_count,
        }
        print(f"  nested groups: {groups}", flush=True)
        for group_index, heldout_drivers in enumerate(groups):
            heldout_set = set(heldout_drivers)
            nested_train = sorted(train_drivers - heldout_set)
            train_positions = np.asarray([
                index for index, driver in enumerate(drivers)
                if driver in set(nested_train) and int(m_scorable[index]) == 1
            ], dtype=np.int64)
            if len(train_positions) == 0:
                raise SystemExit(f"fold {fold} group {group_index}: no train rows")
            model = train_f6_nested(
                blocks_torch,
                train_positions,
                y_obs,
                weights_all[train_positions],
                epochs=20,
                seed_value=42 + fold * 100 + group_index,
                device=device,
            )
            heldout_index = np.asarray([
                index for index, driver in enumerate(drivers)
                if driver in heldout_set
            ], dtype=np.int64)
            heldout_rows = [data_rows[int(index)] for index in heldout_index]
            heldout_raw = predict_binary(
                model, blocks_torch, heldout_index, device
            )
            heldout_smooth = smooth_by_session(heldout_rows, heldout_raw, dre.WINDOW)
            heldout_gates = [float(value) for value in model.gate_values()]
            for local, dataset_index in enumerate(heldout_index):
                pos = int(dataset_to_feature[int(dataset_index)])
                available[pos] = True
                raw[pos] = heldout_raw[local]
                smooth[pos] = heldout_smooth[local]
                threshold[pos] = DISTRACTION_THRESHOLD
                gate_arr[pos] = heldout_gates
            print(
                f"  nested split {group_index + 1}/{len(groups)} heldout="
                f"{heldout_drivers} rows={len(heldout_index)} "
                f"gates={[round(value, 3) for value in heldout_gates]}",
                flush=True,
            )

        if (split_codes < 0).any():
            raise SystemExit(f"fold {fold}: unassigned distraction rows")
        if not available[split_codes == 0].all():
            missing = int((~available[split_codes == 0]).sum())
            raise SystemExit(f"fold {fold}: {missing} training rows without cross-fit score")
        out = FEATURES_DIR / f"distraction_crossfit_fold{fold}.npz"
        np.savez_compressed(
            out,
            row_ids=row_ids,
            split=split_codes,
            available=available,
            raw_prob=raw,
            smooth_prob=smooth,
            threshold=threshold,
            gate_face=gate_arr[:, 0],
            gate_eye=gate_arr[:, 1],
            gate_mouth=gate_arr[:, 2],
        )
        print(
            f"  saved {out.name} in {time.time() - started:.1f}s",
            flush=True,
        )
    (FEATURES_DIR / "distraction_crossfit_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    del blocks_torch
    gc.collect()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--only-folds", default="1,2,3,4,5")
    parser.add_argument("--skip-drowsiness", action="store_true")
    parser.add_argument("--skip-distraction", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"Device: {describe_device(device)}", flush=True)
    rows = load_manifest()
    folds = _read_json(FOLDS_PATH)
    only_folds = [int(value) for value in args.only_folds.split(",") if value.strip()]
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    if not args.skip_drowsiness:
        build_drowsiness_crossfit(rows, folds, device, only_folds)
    if not args.skip_distraction:
        build_distraction_crossfit(rows, folds, device, only_folds)
    print("\nCross-fit score store complete.")


if __name__ == "__main__":
    main()
