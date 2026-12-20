"""Eye + mouth crop fusion for the distraction branch (frozen features).

Implements Step 1 of ``distraction_multicrop_gaze_plan.md``.  The primary
experiment keeps the backbone frozen and adds small heads on the cached
``face224`` / ``eye224`` / ``mouth224`` MobileNetV4 features.

Variants
--------
F0_face_linear          face, linear head (B2 baseline)
F1_face_eye             face + eye, early concatenation
F2_face_mouth           face + mouth, early concatenation
F3_face_eye_mouth       face + eye + mouth, early concatenation
F4_late_avg             one head per view, equal score average
F5_late_weighted        one head per view, inner-tuned score weights
F6_gated                per-view linear heads + learned softmax gates
F7_token                small 2-layer attention over 3 view tokens (ablation)

Event-balanced variants (opt-in):

F0_face_linear_eb       face, linear head, inverse event-duration weights
F0_face_linear_ebsqrt   face, linear head, inverse sqrt event-duration weights
F6_gated_eb             gated fusion, inverse event-duration weights
F6_gated_ebsqrt         gated fusion, inverse sqrt event-duration weights

``*_eb`` weights make every ground-truth distraction event contribute the
same total positive weight: a positive frame in an event of ``d`` sampled
frames gets weight ``1/d``, then the positive weights are renormalised to mean
1 inside each training split.  ``*_ebsqrt`` uses ``1/sqrt(d)`` as a softer
version.  Raw weights are clipped to ``[1/10, 10]`` before renormalisation so
extremely long events are not down-weighted without bound.  Negative frames
keep weight 1.  This targets the event-level metric:
63% of the scoped test events are shorter than 3 s but contain only 26% of the
positive frames, so plain frame loss under-weights them.

Protocol
--------
Driver-disjoint 5-fold CV from ``folds.json``.  Features are L2-normalised per
view.  Rows must have all three cached views; the three cached views cover the
same 39,630 distraction rows, so no row is imputed.  The binary target is the
observable target used by B2 (``y_observable``) and unobservable-only positives
are masked out of the loss.  Early stopping uses inner-driver scoped AUC.
Thresholds are selected on inner drivers only:

    scoped_f1          max frame macro-F1
    scoped_fpr05       max frame recall subject to FPR <= 0.05
    scoped_event_fa30  max event recall subject to FA episodes <= 0.30

The global inner threshold is the primary table; per-fold thresholds are the
secondary table.  The outer test labels are never used for threshold selection.
The final variant selection is documented separately in
``select_distraction_finalist.py`` and uses pooled inner drivers only; the
``compute_verdict`` block in this script is an exploratory outer comparison,
not the final selection.

Evaluation adds per-type event recall, event recall split by ground-truth event
duration (``duration_recall.md``), and event recall at a matched false-alarm
rate (10%, 18%, 30%).  The matched-FA thresholds are selected on test labels and
are therefore an explicitly labelled oracle diagnostic, not a deployable
operating point.  Multi-seed summaries use ``--seeds``; session-bootstrap CIs
resample whole test sessions.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\build_distraction_aux_labels.py --skip-extract
    ..\\venv-dl\\Scripts\\python.exe src\\distraction_multicrop_fusion.py
    ..\\venv-dl\\Scripts\\python.exe src\\distraction_multicrop_fusion.py ^
        --variants F1_face_eye,F3_face_eye_mouth --seeds 42,43,44,45,46
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from distraction_diagnosis_report import (
    counts_for_session,
    pooled_metrics,
)
from alarm_rule import ALARM_SAMPLES, event_mask
from distraction_improve import MLP, runs
from distraction_observable_eval import scoped_event_metrics
from distraction_scoped_threshold_eval import (
    evaluate as scoped_evaluate,
    global_inner,
    select_thresholds,
)
from wfml_config import FOLDS_PATH, RESULTS_DIR, SAMPLE_FPS, THRESHOLD_GRID
from wfml_data import load_dense_features, load_manifest
from wfml_metrics import auroc, smooth_by_session

DIAG_DIR = RESULTS_DIR / "distraction_diagnosis"
OUT_DIR = DIAG_DIR / "fusion"
AUX_PATH = RESULTS_DIR / "distraction_final" / "aux_labels.csv"
FOLDS = (1, 2, 3, 4, 5)
VIEWS = ("face224", "eye224", "mouth224")
VIEW_DIMS = {view: 1280 for view in VIEWS}
WINDOW = max(1, int(round(0.5 * SAMPLE_FPS)))
OPERATING_POINTS = ("scoped_f1", "scoped_fpr05", "scoped_event_fa30")
MATCHED_FA_TARGETS = (0.10, 0.18, 0.30)
MIN_EVENT_SECONDS = 0.8
MIN_PRED_FRAMES = ALARM_SAMPLES["distracted"]
N_BOOT = 1000
BOOT_SEED = 20261207
PER_TYPE_FIELDS = (
    "gaze_zone/left",
    "gaze_zone/right",
    "gaze_zone/infotainment",
    "gaze_zone/steering_wheel",
    "gaze_on_road/not_looking_road",
    "talking/talking",
    "driver_actions/talking_to_passenger",
    "driver_actions/phonecall_left",
    "driver_actions/phonecall_right",
    "driver_actions/drinking",
    "driver_actions/hair_and_makeup",
)

VARIANTS = {
    "F0_face_linear": dict(views=("face224",), fusion="concat"),
    "F1_face_eye": dict(views=("face224", "eye224"), fusion="concat"),
    "F2_face_mouth": dict(views=("face224", "mouth224"), fusion="concat"),
    "F3_face_eye_mouth": dict(views=VIEWS, fusion="concat"),
    "F4_late_avg": dict(views=VIEWS, fusion="late_avg"),
    "F5_late_weighted": dict(views=VIEWS, fusion="late_weighted"),
    "F6_gated": dict(views=VIEWS, fusion="gated"),
    "F7_token": dict(views=VIEWS, fusion="token"),
    # Event-balanced training variants: same heads, inverse-duration positive
    # sample weights.  ``_ebsqrt`` is the softer inverse-square-root version.
    "F0_face_linear_eb": dict(views=("face224",), fusion="concat",
                              weight_mode="inv_duration"),
    "F0_face_linear_ebsqrt": dict(views=("face224",), fusion="concat",
                                  weight_mode="inv_sqrt"),
    "F6_gated_eb": dict(views=VIEWS, fusion="gated",
                        weight_mode="inv_duration"),
    "F6_gated_ebsqrt": dict(views=VIEWS, fusion="gated",
                            weight_mode="inv_sqrt"),
    # Mouth-crop ablation for the finalist architecture: same gated fusion and
    # event-balanced training, but drop one crop view.
    "G2_face_eye_ebsqrt": dict(views=("face224", "eye224"), fusion="gated",
                               weight_mode="inv_sqrt"),
    "G2_face_mouth_ebsqrt": dict(views=("face224", "mouth224"), fusion="gated",
                                 weight_mode="inv_sqrt"),
    "G3_face_eye_mouth_ebsqrt": dict(views=VIEWS, fusion="gated",
                                     weight_mode="inv_sqrt"),
}
BASE_VARIANTS = (
    "F0_face_linear", "F1_face_eye", "F2_face_mouth", "F3_face_eye_mouth",
    "F4_late_avg", "F5_late_weighted", "F6_gated", "F7_token",
)
DEFAULT_VARIANTS = ",".join(BASE_VARIANTS)
WEIGHT_MODES = ("none", "inv_duration", "inv_sqrt")

PREDICTION_FIELDS = [
    "variant", "seed", "fold", "driver", "session", "frame_index", "timestamp",
    "split", "y_distracted", "m_scorable", "y_unobservable", "y_action",
    "y_gaze", "p_raw", "p_smooth", "threshold_scoped_f1",
    "threshold_scoped_fpr05", "threshold_scoped_event_fa30",
]


# ---------------------------------------------------------------------------
# data


def load_aux() -> dict[tuple[str, int], dict]:
    lookup: dict[tuple[str, int], dict] = {}
    with AUX_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            lookup[(row["session"], int(row["frame_index"]))] = {
                "y_observable": int(row["y_observable"]),
                "y_unobservable": int(row["y_unobservable"]),
                "m_scorable": int(row["m_scorable"]),
                "y_action": int(row["y_action"]),
                "y_gaze": int(row["y_gaze"]),
            }
    return lookup


def load_dataset() -> dict:
    """Load rows, normalised view blocks and the B2 binary targets."""
    manifest = load_manifest()
    raw_blocks: dict[str, np.ndarray] = {}
    has_view: dict[str, np.ndarray] = {}
    for view in VIEWS:
        features, has_row = load_dense_features(view, len(manifest))
        raw_blocks[view] = features
        has_view[view] = has_row

    keep = np.array([
        bool(row["m_distracted"]) and all(bool(has_view[view][i]) for view in VIEWS)
        for i, row in enumerate(manifest)
    ])
    index = np.where(keep)[0]
    rows = [manifest[i] for i in index]
    blocks: dict[str, np.ndarray] = {}
    for view in VIEWS:
        block = raw_blocks[view][index].astype(np.float32, copy=False)
        norm = np.linalg.norm(block, axis=1, keepdims=True)
        blocks[view] = block / np.maximum(norm, 1e-6)

    aux = load_aux()
    y_full = np.zeros(len(rows), dtype=np.int64)
    y_obs = np.zeros(len(rows), dtype=np.int64)
    m_scorable = np.zeros(len(rows), dtype=np.int64)
    y_unobs = np.zeros(len(rows), dtype=np.int64)
    y_action = np.zeros(len(rows), dtype=np.int64)
    y_gaze = np.zeros(len(rows), dtype=np.int64)
    missing_aux = 0
    for i, row in enumerate(rows):
        values = aux.get((row["session"], int(row["frame_index"])))
        y_full[i] = int(row["y_distracted"])
        if values is None:
            missing_aux += 1
            m_scorable[i] = int(row["y_distracted"] == 0)
            continue
        y_obs[i] = values["y_observable"]
        m_scorable[i] = values["m_scorable"]
        y_unobs[i] = values["y_unobservable"]
        y_action[i] = values["y_action"]
        y_gaze[i] = values["y_gaze"]

    print(f"rows: {len(rows)} | full positives: {y_full.sum()} | "
          f"observable positives: {y_obs.sum()} | scorable: {m_scorable.sum()} | "
          f"missing aux: {missing_aux}")
    return {
        "rows": rows,
        "blocks": blocks,
        "y_full": y_full,
        "y_obs": y_obs,
        "m_scorable": m_scorable,
        "y_unobs": y_unobs,
        "y_action": y_action,
        "y_gaze": y_gaze,
    }


def make_scorable(rows: list[dict], m_scorable: np.ndarray,
                  y_unobs: np.ndarray) -> dict[tuple[str, int], tuple[int, int]]:
    return {
        (row["session"], int(row["frame_index"])): (
            int(m_scorable[i]), int(y_unobs[i]))
        for i, row in enumerate(rows)
    }


def fold_indices(rows: list[dict], fold_doc: dict, fold: int
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    info = fold_doc["folds"][str(fold)]
    all_drivers = set(fold_doc["drivers"])
    train_drivers = all_drivers - set(info["test_drivers"]) - set(info["inner_val_drivers"])
    train_idx = np.array([i for i, row in enumerate(rows)
                          if row["driver"] in train_drivers], dtype=np.int64)
    inner_idx = np.array([i for i, row in enumerate(rows)
                          if row["driver"] in info["inner_val_drivers"]], dtype=np.int64)
    test_idx = np.array([i for i, row in enumerate(rows)
                         if row["driver"] in info["test_drivers"]], dtype=np.int64)
    return train_idx, inner_idx, test_idx


def class_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels.astype(np.int64), minlength=2).astype(np.float64)
    weights = counts.sum() / np.maximum(counts, 1.0) / 2.0
    if weights.mean() > 0:
        weights = weights / weights.mean()
    return weights.astype(np.float32)


def event_durations(rows: list[dict], y_full: np.ndarray) -> np.ndarray:
    """Sampled-frame length of the contiguous event containing each row.

    Negative rows get duration 0.  Events are computed per session after
    sorting by ``frame_index``, matching the event evaluation grouping.
    """
    durations = np.zeros(len(rows), dtype=np.float64)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["session"]].append(index)
    for indices in groups.values():
        indices.sort(key=lambda i: int(rows[i]["frame_index"]))
        start = None
        for position, index in enumerate(indices):
            if y_full[index] == 1 and start is None:
                start = position
            elif y_full[index] == 0 and start is not None:
                length = float(position - start)
                for offset in range(start, position):
                    durations[indices[offset]] = length
                start = None
        if start is not None:
            length = float(len(indices) - start)
            for offset in range(start, len(indices)):
                durations[indices[offset]] = length
    return durations


def event_duration_weights(rows: list[dict], y_full: np.ndarray, mode: str,
                           clip: float = 10.0) -> np.ndarray:
    """Per-row positive weights for event-balanced training.

    ``inv_duration`` gives every ground-truth event the same total positive
    weight (a frame in an event of d sampled frames gets 1/d).  ``inv_sqrt`` is
    the softer version.  Negative rows always keep weight 1; the weights are
    renormalised to mean 1 for positives inside each training split by
    ``train_binary_model``.
    """
    if mode == "none":
        return np.ones(len(rows), dtype=np.float32)
    durations = event_durations(rows, y_full)
    positive = (y_full == 1) & (durations > 0)
    weights = np.ones(len(rows), dtype=np.float64)
    if not positive.any():
        return weights.astype(np.float32)
    if mode == "inv_duration":
        raw = 1.0 / durations[positive]
    elif mode == "inv_sqrt":
        raw = 1.0 / np.sqrt(durations[positive])
    else:
        raise ValueError(f"unknown weight mode: {mode}")
    raw = np.clip(raw, 1.0 / clip, clip)
    weights[positive] = raw / raw.mean()
    return weights.astype(np.float32)


# ---------------------------------------------------------------------------
# models


class ConcatFusion(nn.Module):
    """Early concatenation of L2-normalised view blocks."""

    def __init__(self, dims: list[int], hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = MLP(sum(dims), hidden, dropout)

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        return self.net(torch.cat(inputs, dim=1))


class GatedLinearFusion(nn.Module):
    """One linear head per view, softmax-normalised scalar gates."""

    def __init__(self, dims: list[int], dropout: float = 0.0) -> None:
        super().__init__()
        self.heads = nn.ModuleList([nn.Linear(dim, 2) for dim in dims])
        self.gate_logits = nn.Parameter(torch.zeros(len(dims)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        logits = torch.stack(
            [head(self.dropout(x)) for head, x in zip(self.heads, inputs)], dim=1)
        gates = torch.softmax(self.gate_logits, dim=0)
        return (logits * gates.view(1, -1, 1)).sum(dim=1)

    @torch.no_grad()
    def gate_values(self) -> list[float]:
        return torch.softmax(self.gate_logits, dim=0).cpu().numpy().tolist()


class TokenFusion(nn.Module):
    """Small 2-layer attention over one token per view (optional ablation)."""

    def __init__(self, dims: list[int], token_dim: int = 128, nhead: int = 4,
                 layers: int = 2, dropout: float = 0.3) -> None:
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(dim, token_dim) for dim in dims])
        self.view_emb = nn.Parameter(torch.zeros(len(dims), token_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=nhead,
            dim_feedforward=token_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(token_dim, 2)

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        tokens = torch.stack(
            [proj(x) for proj, x in zip(self.proj, inputs)], dim=1)
        tokens = tokens + self.view_emb.unsqueeze(0)
        encoded = self.encoder(tokens)
        return self.head(self.dropout(encoded.mean(dim=1)))


def build_model(fusion: str, dims: list[int], args: argparse.Namespace) -> nn.Module:
    if fusion == "concat":
        return ConcatFusion(dims, args.head_hidden, args.dropout)
    if fusion == "gated":
        return GatedLinearFusion(dims, args.dropout)
    if fusion == "token":
        return TokenFusion(dims, args.token_dim, args.token_heads,
                           args.token_layers, args.dropout)
    raise ValueError(f"unknown fusion: {fusion}")


# ---------------------------------------------------------------------------
# training / prediction


def batch_inputs(inputs: list[torch.Tensor], batch: torch.Tensor,
                 device: torch.device) -> list[torch.Tensor]:
    return [block[batch].to(device) for block in inputs]


def predict_binary(model: nn.Module, inputs: list[torch.Tensor],
                   indices: np.ndarray, device: torch.device,
                   batch_size: int = 4096) -> np.ndarray:
    model.eval()
    output = np.empty(len(indices), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            block = indices[start:start + batch_size]
            batch = torch.as_tensor(block, dtype=torch.long)
            logits = model(batch_inputs(inputs, batch, device))
            output[start:start + len(block)] = (
                torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return output


def predict_binary_gaze(model: nn.Module, inputs: list[torch.Tensor],
                        indices: np.ndarray, device: torch.device,
                        batch_size: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    binary = np.empty(len(indices), dtype=np.float64)
    gaze = np.empty((len(indices), 6), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch = torch.as_tensor(indices[start:start + batch_size], dtype=torch.long)
            logits, gaze_logits = model(batch_inputs(inputs, batch, device))
            size = int(len(batch))
            binary[start:start + size] = (
                torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            gaze[start:start + size] = torch.sigmoid(gaze_logits).cpu().numpy()
    return binary, gaze


def train_binary_model(
    model: nn.Module,
    inputs: list[torch.Tensor],
    train_idx: np.ndarray,
    inner_idx: np.ndarray,
    train_y: np.ndarray,
    inner_y: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    fold: int,
    seed: int,
    label: str,
    seed_offset: int = 0,
    train_weights: np.ndarray | None = None,
) -> tuple[nn.Module, dict]:
    model = model.to(device)
    train_x = [block[train_idx] for block in inputs]
    inner_x = [block[inner_idx] for block in inputs]
    train_target = torch.from_numpy(train_y)
    weights = torch.tensor(class_weights(train_y), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1,
                                    reduction="none")

    # Per-sample weights are normalised inside the training split so the mean
    # positive weight stays 1.  Negatives keep weight 1.  With no weights this
    # is exactly the old unweighted mean loss.
    if train_weights is None:
        sample_weights = torch.ones(len(train_idx), dtype=torch.float32)
    else:
        values = np.asarray(train_weights, dtype=np.float64).copy()
        positive = train_y == 1
        if positive.any():
            mean = float(values[positive].mean())
            if mean > 0:
                values[positive] /= mean
        values[~positive] = 1.0
        sample_weights = torch.tensor(values, dtype=torch.float32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(seed + fold + seed_offset)

    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_x[0]), generator=generator)
        total_loss = 0.0
        for start in range(0, len(train_x[0]), args.batch_size):
            batch = order[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_inputs(train_x, batch, device))
            losses = criterion(logits, train_target[batch].to(device))
            batch_weights = sample_weights[batch].to(device)
            loss = (losses * batch_weights).sum() / batch_weights.sum().clamp(min=1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch)
        inner_scores = predict_binary(model, inner_x, np.arange(len(inner_idx)), device)
        auc = float(auroc(inner_y, inner_scores))
        if not math.isfinite(auc):
            auc = -1.0
        history.append({"epoch": epoch,
                        "loss": total_loss / max(len(train_x[0]), 1),
                        "inner_auc": auc})
        print(f"  {label} fold {fold} epoch {epoch:02d}/{args.epochs:02d} "
              f"loss {total_loss / max(len(train_x[0]), 1):.4f} inner AUC {auc:.4f}",
              flush=True)
        if auc > best_auc + 1e-5:
            best_auc = auc
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    info = {"best_epoch": best_epoch, "inner_auc": float(best_auc),
            "epochs_run": len(history), "train_rows": int(len(train_idx)),
            "inner_rows": int(len(inner_idx)), "history": history}
    return model, info


# ---------------------------------------------------------------------------
# late fusion


def simplex_weights(n_views: int, step: float = 0.05) -> list[np.ndarray]:
    """Non-negative weights summing to one on a coarse grid."""
    units = int(round(1.0 / step))
    output: list[np.ndarray] = []

    def walk(remaining: int, slots: int, prefix: list[int]) -> None:
        if slots == 1:
            output.append(np.asarray(prefix + [remaining], dtype=np.float64) / units)
            return
        for value in range(remaining + 1):
            walk(remaining - value, slots - 1, prefix + [value])

    walk(units, n_views, [])
    return output


def scoped_auc(rows: list[dict], scores: np.ndarray,
               scorable: dict[tuple[str, int], tuple[int, int]]) -> float:
    keep = []
    truth = []
    for i, row in enumerate(rows):
        mask, unobservable = scorable.get(
            (row["session"], int(row["frame_index"])), (1, 0))
        if mask and not unobservable:
            keep.append(i)
            truth.append(int(row["y_distracted"]))
    if not keep:
        return float("nan")
    return float(auroc(np.asarray(truth, dtype=np.int64), scores[keep]))


def tune_late_weights(
    inner_rows: list[dict],
    view_scores: list[np.ndarray],
    scorable: dict[tuple[str, int], tuple[int, int]],
    step: float = 0.05,
) -> tuple[np.ndarray, float]:
    best = None
    for weights in simplex_weights(len(view_scores), step):
        combined = sum(weight * score for weight, score in zip(weights, view_scores))
        auc = scoped_auc(inner_rows, combined, scorable)
        if not math.isfinite(auc):
            continue
        key = (auc, -float(np.std(weights)))
        if best is None or key > best[0]:
            best = (key, weights, auc)
    if best is None:
        return np.full(len(view_scores), 1.0 / len(view_scores)), float("nan")
    return best[1], best[2]


# ---------------------------------------------------------------------------
# records / evaluation


def build_records(
    rows: list[dict],
    index: np.ndarray,
    raw: np.ndarray,
    smooth: np.ndarray,
    split: str,
    variant: str,
    fold: int,
    seed: int,
    data: dict,
) -> list[dict]:
    output = []
    for position, i in enumerate(index):
        row = rows[i]
        output.append({
            "variant": variant,
            "seed": seed,
            "fold": fold,
            "driver": row["driver"],
            "session": row["session"],
            "frame_index": int(row["frame_index"]),
            "timestamp": float(row["timestamp"]),
            "split": split,
            "y_distracted": int(data["y_full"][i]),
            "m_scorable": int(data["m_scorable"][i]),
            "y_unobservable": int(data["y_unobs"][i]),
            "y_action": int(data["y_action"][i]),
            "y_gaze": int(data["y_gaze"][i]),
            "p_raw": float(raw[position]),
            "p_smooth": float(smooth[position]),
        })
    return output


def attach_thresholds(records: list[dict], thresholds: dict[str, float]) -> None:
    for record in records:
        record["threshold_scoped_f1"] = float(thresholds["scoped_f1"])
        record["threshold_scoped_fpr05"] = float(thresholds["scoped_fpr05"])
        record["threshold_scoped_event_fa30"] = float(thresholds["scoped_event_fa30"])


def evaluate_variant(
    name: str,
    seed: int,
    inner_by_fold: dict[int, list[dict]],
    test_records: list[dict],
    scorable: dict[tuple[str, int], tuple[int, int]],
) -> tuple[list[dict], dict]:
    per_fold = {fold: select_thresholds(rows, scorable)
                for fold, rows in sorted(inner_by_fold.items())}
    global_thresholds = select_thresholds(global_inner(inner_by_fold), scorable)
    thresholds = {"per_fold": per_fold, "global": global_thresholds}

    summary: list[dict] = []
    for fold in sorted(per_fold):
        fold_test = [row for row in test_records if row["fold"] == fold]
        summary += scoped_evaluate(fold_test, scorable, per_fold[fold],
                                   "per_fold", name)
    summary += scoped_evaluate(test_records, scorable, global_thresholds,
                               "global", name)
    for row in summary:
        row["seed"] = seed
    summary = [row for row in summary if row["operating_point"] in OPERATING_POINTS]
    for records in inner_by_fold.values():
        attach_thresholds(records, global_thresholds)
    attach_thresholds(test_records, global_thresholds)
    return summary, thresholds


def mean_sd(values: list[float]) -> tuple[float, float]:
    clean = [value for value in values if math.isfinite(value)]
    if not clean:
        return float("nan"), float("nan")
    if len(clean) == 1:
        return clean[0], 0.0
    return float(stats.mean(clean)), float(stats.stdev(clean))


def aggregate_summary(summary_rows: list[dict], variant: str,
                      scope: str, operating_point: str) -> dict:
    subset = [row for row in summary_rows
              if row["model"] == variant and row["threshold_scope"] == scope
              and row["operating_point"] == operating_point]
    if not subset:
        return {}
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for row in subset:
        by_seed[int(row["seed"])].append(row)
    seed_values: dict[str, list[float]] = defaultdict(list)
    all_values: dict[str, list[float]] = defaultdict(list)
    for seed_rows in by_seed.values():
        for key in ("threshold", "frame_macro_f1", "frame_recall", "frame_fpr",
                    "frame_auc", "frame_ap", "event_event_recall",
                    "event_within_1s", "event_coverage_50",
                    "event_false_alarm_rate", "event_false_alarms_per_min",
                    "event_median_lag"):
            values = [float(row[key]) for row in seed_rows
                      if math.isfinite(float(row[key]))]
            all_values[key].extend(values)
            if values:
                seed_values[key].append(stats.mean(values))
    output = {"variant": variant, "scope": scope, "operating_point": operating_point,
              "n_seeds": len(by_seed),
              "n_folds": stats.mean([len(rows) for rows in by_seed.values()])}
    for key in all_values:
        # One seed: report fold SD.  Multiple seeds: report the SD of the
        # per-seed fold means (the pre-declared multi-seed summary).
        values = seed_values[key] if len(by_seed) > 1 else all_values[key]
        mean, sd = mean_sd(values)
        output[f"{key}_mean"] = mean
        output[f"{key}_sd"] = sd
    output["scored_events"] = stats.mean(
        [sum(int(row["event_events"]) for row in rows) for rows in by_seed.values()])
    output["all_events"] = stats.mean(
        [sum(int(row["event_events_total"]) for row in rows) for rows in by_seed.values()])
    return output


# ---------------------------------------------------------------------------
# matched-FA and bootstrap


def group_sessions(rows: list[dict]) -> dict[str, list[dict]]:
    by_session: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_session[row["session"]].append(row)
    return by_session


def add_counts_flexible(a: dict, b: dict) -> dict:
    """Float-safe count accumulation (averaged seed counts are not integers)."""
    return {key: float(a[key]) + float(b[key]) for key in a}


def matched_fa_counts(test_rows: list[dict], target: float
                      ) -> tuple[float, dict[str, dict], dict]:
    by_session = group_sessions(test_rows)
    best = None
    for cut in THRESHOLD_GRID:
        counts = {session: counts_for_session(session_rows, cut)
                  for session, session_rows in by_session.items()}
        total = {key: 0.0 for key in ("events", "detected", "episodes",
                                      "false_alarms", "tp", "fp", "fn", "tn")}
        for session_counts in counts.values():
            total = add_counts_flexible(total, session_counts)
        metrics = pooled_metrics(total)
        gap = abs(metrics["false_alarm_rate"] - target)
        key = (gap, -metrics["event_recall"])
        if best is None or key < best[0]:
            best = (key, float(cut), metrics, counts)
    if best is None:
        return float("nan"), {}, {}
    _, cut, metrics, counts = best
    return cut, counts, metrics


def average_session_counts(per_seed: list[dict[str, dict]]) -> dict[str, dict]:
    sessions = sorted({session for counts in per_seed for session in counts})
    keys = ("events", "detected", "episodes", "false_alarms", "tp", "fp", "fn", "tn")
    output: dict[str, dict] = {}
    for session in sessions:
        values = [counts.get(session, {key: 0 for key in keys}) for counts in per_seed]
        output[session] = {key: float(np.mean([value[key] for value in values]))
                           for key in keys}
    return output


def bootstrap_delta(
    left: dict[str, dict],
    right: dict[str, dict],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict:
    sessions = sorted(set(left) | set(right))
    rng = np.random.default_rng(seed)
    keys = ("events", "detected", "episodes", "false_alarms", "tp", "fp", "fn", "tn")
    deltas: dict[str, list[float]] = defaultdict(list)
    for _ in range(n_boot):
        chosen = rng.choice(sessions, size=len(sessions), replace=True)
        metrics = {}
        for name, counts in (("left", left), ("right", right)):
            total = {key: 0.0 for key in keys}
            for session in chosen:
                if session in counts:
                    total = add_counts_flexible(total, counts[session])
            metrics[name] = pooled_metrics(total)
        for key in ("event_recall", "frame_macro_f1", "frame_fpr", "false_alarm_rate"):
            deltas[key].append(metrics["left"][key] - metrics["right"][key])
    output = {}
    for key, values in deltas.items():
        array = np.asarray(values, dtype=np.float64)
        output[f"{key}_mean"] = float(np.mean(array))
        output[f"{key}_lo"] = float(np.percentile(array, 2.5))
        output[f"{key}_hi"] = float(np.percentile(array, 97.5))
    return output


# ---------------------------------------------------------------------------
# per-type event recall


def load_annotation_masks() -> dict[str, dict[str, np.ndarray]]:
    try:
        from distraction_diagnosis_error_analysis import annotation_masks
        from build_distraction_aux_labels import session_annotations
        return annotation_masks(session_annotations())
    except Exception as exc:  # pragma: no cover - diagnostics only
        print(f"WARNING: per-type annotations unavailable: {exc}")
        return {}


def event_type_flags(masks: dict[str, np.ndarray], start: int, end: int) -> set[str]:
    from build_distraction_aux_labels import GAZE_TYPES, OBSERVABLE_ACTIONS
    flags = set()
    for action_type in OBSERVABLE_ACTIONS + GAZE_TYPES:
        mask = masks.get(action_type)
        if mask is None:
            continue
        lo = max(0, start)
        hi = min(len(mask) - 1, end)
        if hi >= lo and bool(mask[lo:hi + 1].any()):
            flags.add(action_type)
    return flags


DURATION_BUCKETS = (
    (0.0, 1.5, "0-1.5s"),
    (1.5, 3.0, "1.5-3s"),
    (3.0, 6.0, "3-6s"),
    (6.0, float("inf"), "6s+"),
)


def duration_event_counts(records: list[dict], threshold: float
                          ) -> dict[str, list[int]]:
    """Scoped event counts and detections split by ground-truth duration."""
    by_session = group_sessions(records)
    counts = {label: [0, 0] for _, _, label in DURATION_BUCKETS}
    for session_rows in by_session.values():
        session_rows.sort(key=lambda row: row["frame_index"])
        times = np.asarray([row["timestamp"] for row in session_rows])
        truth = np.asarray([row["y_distracted"] == 1 for row in session_rows])
        pred = np.asarray(event_mask(
            [row["p_smooth"] >= threshold for row in session_rows],
            "distracted"), dtype=bool)
        for start, end in runs(truth):
            duration = float(times[end] - times[start])
            if duration < MIN_EVENT_SECONDS:
                continue
            scorable = any(
                session_rows[i]["m_scorable"] == 1
                and session_rows[i]["y_unobservable"] == 0
                for i in range(start, end + 1)
            )
            mixed = any(session_rows[i]["y_unobservable"] == 1
                        for i in range(start, end + 1))
            if not scorable or mixed:
                continue
            detected = int(pred[start:end + 1].any())
            for lo, hi, label in DURATION_BUCKETS:
                if lo <= duration < hi:
                    counts[label][0] += 1
                    counts[label][1] += detected
                    break
    return counts


def write_duration_report(
    predictions: list[dict],
    thresholds: dict,
    variant_names: list[str],
    seeds: list[int],
    out: Path,
) -> list[dict]:
    """Per-duration event recall at each variant's deployable FA-30 threshold."""
    rows: list[dict] = []
    labels = [label for _, _, label in DURATION_BUCKETS]
    for name in variant_names:
        for seed in seeds:
            cut = float(thresholds[name][str(seed)]["global"]["scoped_event_fa30"])
            test_rows = [row for row in predictions
                         if row["variant"] == name and row["seed"] == seed
                         and row["split"] == "test"]
            counts = duration_event_counts(test_rows, cut)
            total_events = sum(value[0] for value in counts.values())
            total_detected = sum(value[1] for value in counts.values())
            for label in labels:
                events, detected = counts[label]
                rows.append({
                    "variant": name, "seed": seed, "bucket": label,
                    "threshold": cut, "events": events, "detected": detected,
                    "recall": detected / max(events, 1),
                })
            rows.append({
                "variant": name, "seed": seed, "bucket": "overall",
                "threshold": cut, "events": total_events,
                "detected": total_detected,
                "recall": total_detected / max(total_events, 1),
            })
    if not rows:
        return rows

    with (out / "duration_recall.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["variant", "seed", "bucket", "threshold",
                                "events", "detected", "recall"])
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Event recall by ground-truth duration",
        "",
        "Threshold: global inner `scoped_event_fa30` per variant. Event rule: "
        f"predicted >= {MIN_PRED_FRAMES} frames, truth >= {MIN_EVENT_SECONDS:.1f} s. "
        "Only strict scoped events are counted.",
        "",
        "| Variant | " + " | ".join(labels) + " | Overall |",
        "|---|" + "---:|" * (len(labels) + 1),
    ]
    for name in variant_names:
        subset = [row for row in rows if row["variant"] == name]
        cuts = [row["threshold"] for row in subset if row["bucket"] == "overall"]
        cells = [name]
        for label in labels + ["overall"]:
            bucket_rows = [row for row in subset if row["bucket"] == label]
            events = sum(int(row["events"]) for row in bucket_rows)
            detected = sum(int(row["detected"]) for row in bucket_rows)
            recall = detected / max(events, 1)
            cells.append(f"{detected}/{events} ({recall:.3f})")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", f"Mean threshold: " + ", ".join(
        f"{name}={stats.mean([row['threshold'] for row in rows
                              if row['variant'] == name and row['bucket'] == 'overall']):.3f}"
        for name in variant_names) + ".", ""]
    (out / "duration_recall.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return rows


def per_type_counts(
    records: list[dict],
    threshold: float,
    sessions: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict[str, float]]:
    by_session = group_sessions(records)
    counts: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for session, session_rows in by_session.items():
        session_rows.sort(key=lambda row: row["frame_index"])
        times = np.asarray([row["timestamp"] for row in session_rows])
        truth = np.asarray([row["y_distracted"] == 1 for row in session_rows])
        pred = np.asarray(event_mask(
            [row["p_smooth"] >= threshold for row in session_rows],
            "distracted"), dtype=bool)
        masks = sessions.get(session, {})
        for start, end in runs(truth):
            if times[end] - times[start] < MIN_EVENT_SECONDS:
                continue
            scorable = any(
                session_rows[i]["m_scorable"] == 1
                and session_rows[i]["y_unobservable"] == 0
                for i in range(start, end + 1)
            )
            mixed = any(session_rows[i]["y_unobservable"] == 1
                        for i in range(start, end + 1))
            if not scorable or mixed:
                continue
            detected = bool(pred[start:end + 1].any())
            frame_start = int(session_rows[start]["frame_index"])
            frame_end = int(session_rows[end]["frame_index"])
            types = event_type_flags(masks, frame_start, frame_end) if masks else set()
            for action_type in types:
                counts[action_type][0] += 1.0
                counts[action_type][1] += float(detected)
    return {action_type: {"events": value[0], "detected": value[1],
                          "recall": value[1] / max(value[0], 1.0)}
            for action_type, value in counts.items()}


# ---------------------------------------------------------------------------
# reporting


def measure_summary_row(summary_rows: list[dict], variant: str,
                        scope: str, operating_point: str) -> dict:
    return aggregate_summary(summary_rows, variant, scope, operating_point)


def fmt(value: float, digits: int = 3) -> str:
    return "nan" if not math.isfinite(value) else f"{value:.{digits}f}"


def fmt_pair(mean: float, sd: float, digits: int = 3) -> str:
    return f"{fmt(mean, digits)} +/- {fmt(sd, digits)}"


def read_b2_reference() -> dict | None:
    path = DIAG_DIR / "summary.csv"
    if not path.is_file():
        return None
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["model"] == "B2_linear_obs" and row["threshold_scope"] == "global" \
                    and row["operating_point"] == "scoped_f1":
                rows.append(row)
    if not rows:
        return None
    output = {}
    for key in ("frame_macro_f1", "event_event_recall", "event_false_alarm_rate"):
        output[key] = stats.mean([float(row[key]) for row in rows])
    return output


def write_summary_md(
    summary_rows: list[dict],
    variant_names: list[str],
    thresholds: dict,
    matched_rows: list[dict],
    bootstrap_rows: list[dict],
    per_type_rows: list[dict],
    f0_check: dict,
    seeds: list[int],
    args: argparse.Namespace,
    verdict: dict,
) -> None:
    lines = [
        "# Eye + mouth crop fusion (frozen features)",
        "",
        "Implements Step 1 of `distraction_multicrop_gaze_plan.md`.  The backbone "
        "is frozen; all heads are small (linear by default, optional 128-unit "
        "hidden layer via `--head-hidden`).  F7 is an optional attention ablation.",
        "",
        "Driver-disjoint 5-fold CV, B2 observable target (`y_observable`, "
        "unobservable-only positives masked out of the loss), L2-normalised view "
        "blocks.  Rows missing any cached view are excluded (the three views "
        "cover the same rows; no zero imputation).  Thresholds are selected on "
        "inner drivers only; the global inner threshold is the primary table and "
        "per-fold thresholds are secondary.  Event rule: predicted >= 2 frames, "
        "truth >= 0.8 s.  F5 tunes late-fusion weights on inner drivers; F6 learns "
        "softmax-normalised scalar gates with the per-view heads and early-stops "
        "on inner drivers.  The B1 full-label and B2 face-only references remain "
        "in the diagnosis report; F0 reproduces B2 here.",
        "",
        f"Seeds: {', '.join(str(seed) for seed in seeds)}.  Values are mean +/- "
        "sample SD across folds (single seed) or across per-seed fold means "
        "(multiple seeds).",
        "",
    ]
    if any(name.endswith("_eb") or name.endswith("_ebsqrt")
           for name in variant_names):
        lines += [
            "Event-balanced variants (`*_eb`, `*_ebsqrt`) weight each positive "
            "frame by `1/d` or `1/sqrt(d)`, where `d` is the sampled-frame "
            "length of its ground-truth event, then renormalise the positive "
            "weights to mean 1 inside each training split.  Negative frames "
            "keep weight 1.  This gives every event the same total positive "
            "weight instead of every frame.",
            "",
        ]
    if not f0_check.get("available", False):
        lines += ["## F0 sanity check", "",
                  f"Existing B2 reference not found or incomplete: "
                  f"{f0_check.get('note', 'n/a')}", ""]
    else:
        lines += [
            "## F0 sanity check vs existing B2",
            "",
            "| Metric | F0 | B2 reference | Delta | Match |",
            "|---|---:|---:|---:|---|",
        ]
        for key, label in (("frame_macro_f1", "Frame macro-F1"),
                           ("event_event_recall", "Event recall"),
                           ("event_false_alarm_rate", "FA rate")):
            value = f0_check["f0"].get(key, float("nan"))
            reference = f0_check["b2"].get(key, float("nan"))
            delta = value - reference
            lines.append(f"| {label} | {fmt(value)} | {fmt(reference)} | "
                         f"{delta:+.3f} | {'yes' if f0_check['match'] else 'no'} |")
        lines += ["", f"Tolerance: {f0_check.get('tolerance', 'n/a')}.", ""]
        if not f0_check.get("match", False) and len(seeds) > 1:
            lines += [
                "Note: the multi-seed F0 mean differs slightly from the single-run "
                "B2 reference because seeds 43-46 vary around it; the seed-42 F0 run "
                "in the main fusion report is the exact B2 reproduction.  All "
                "multi-seed deltas below are against the same multi-seed F0 runs.",
                "",
            ]

    lines += [
        "## Primary table: global inner threshold",
        "",
        "| Variant | Operating point | Threshold | Frame macro-F1 | Frame recall | "
        "Frame FPR | Frame AUC | Frame AP | Event recall | Within 1 s | "
        "Coverage >=50% | FA rate | FA/min | Median lag (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in variant_names:
        for operating_point in OPERATING_POINTS:
            row = measure_summary_row(summary_rows, name, "global", operating_point)
            if not row:
                continue
            lines.append(
                f"| {name} | {operating_point} | {row['threshold_mean']:.2f} | "
                f"{fmt_pair(row['frame_macro_f1_mean'], row['frame_macro_f1_sd'])} | "
                f"{fmt_pair(row['frame_recall_mean'], row['frame_recall_sd'])} | "
                f"{fmt_pair(row['frame_fpr_mean'], row['frame_fpr_sd'])} | "
                f"{fmt_pair(row['frame_auc_mean'], row['frame_auc_sd'])} | "
                f"{fmt_pair(row['frame_ap_mean'], row['frame_ap_sd'])} | "
                f"{fmt_pair(row['event_event_recall_mean'], row['event_event_recall_sd'])} | "
                f"{fmt_pair(row['event_within_1s_mean'], row['event_within_1s_sd'])} | "
                f"{fmt_pair(row['event_coverage_50_mean'], row['event_coverage_50_sd'])} | "
                f"{fmt_pair(row['event_false_alarm_rate_mean'], row['event_false_alarm_rate_sd'])} | "
                f"{fmt_pair(row['event_false_alarms_per_min_mean'], row['event_false_alarms_per_min_sd'])} | "
                f"{fmt_pair(row['event_median_lag_mean'], row['event_median_lag_sd'])} |")

    lines += [
        "",
        "## Secondary table: per-fold inner threshold",
        "",
        "| Variant | Operating point | Frame macro-F1 | Event recall | FA rate |",
        "|---|---|---:|---:|---:|",
    ]
    for name in variant_names:
        for operating_point in OPERATING_POINTS:
            row = measure_summary_row(summary_rows, name, "per_fold", operating_point)
            if not row:
                continue
            lines.append(
                f"| {name} | {operating_point} | "
                f"{fmt_pair(row['frame_macro_f1_mean'], row['frame_macro_f1_sd'])} | "
                f"{fmt_pair(row['event_event_recall_mean'], row['event_event_recall_sd'])} | "
                f"{fmt_pair(row['event_false_alarm_rate_mean'], row['event_false_alarm_rate_sd'])} |")

    lines += [
        "",
        "## Matched-FA event recall (oracle diagnostic)",
        "",
        "Each threshold is chosen on outer-test labels to match the pooled FA "
        "rate, so this is an upper-bound diagnostic, not a deployable operating "
        "point.  Delta is against F0 with a 95% session-bootstrap CI.",
        "",
        "| Variant | Recall @10% FA | Actual FA | Delta vs F0 [95% CI] | "
        "Recall @18% FA | Actual FA | Delta vs F0 [95% CI] | "
        "Recall @30% FA | Actual FA | Delta vs F0 [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    matched_lookup = {(row["variant"], row["target_fa"]): row for row in matched_rows}
    for name in variant_names:
        cells = [name]
        for target in MATCHED_FA_TARGETS:
            row = matched_lookup.get((name, target), {})
            cells.append(fmt(row.get("event_recall", float("nan"))))
            cells.append(fmt(row.get("actual_fa", float("nan"))))
            cells.append(
                f"{row.get('delta_event_recall', float('nan')):+.3f} "
                f"[{row.get('delta_lo', float('nan')):+.3f}, "
                f"{row.get('delta_hi', float('nan')):+.3f}]")
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Paired session bootstrap vs F0 at the primary operating point",
        "",
        "Global inner `scoped_f1` threshold, whole test sessions resampled.  "
        "Deltas are variant minus F0.",
        "",
        "| Variant | Event recall delta | Frame macro-F1 delta | Frame FPR delta | FA-rate delta |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in bootstrap_rows:
        if row.get("comparison") != "own_threshold":
            continue
        lines.append(
            f"| {row['left']} - {row['right']} | "
            f"{row['event_recall_mean']:+.3f} "
            f"[{row['event_recall_lo']:+.3f}, {row['event_recall_hi']:+.3f}] | "
            f"{row['frame_macro_f1_mean']:+.3f} "
            f"[{row['frame_macro_f1_lo']:+.3f}, {row['frame_macro_f1_hi']:+.3f}] | "
            f"{row['frame_fpr_mean']:+.3f} "
            f"[{row['frame_fpr_lo']:+.3f}, {row['frame_fpr_hi']:+.3f}] | "
            f"{row['false_alarm_rate_mean']:+.3f} "
            f"[{row['false_alarm_rate_lo']:+.3f}, {row['false_alarm_rate_hi']:+.3f}] |")

    if per_type_rows:
        selected_types = [value for value in PER_TYPE_FIELDS
                          if any(row["type"] == value for row in per_type_rows)]
        lines += [
            "",
            "## Per-type event recall (global `scoped_f1`)",
            "",
            "An event can carry more than one type.  The full table is in "
            "`per_type.csv`.",
            "",
            "| Variant | " + " | ".join(selected_types) + " |",
            "|---|" + "---:|" * len(selected_types),
        ]
        lookup = {(row["variant"], row["type"]): row for row in per_type_rows}
        for name in variant_names:
            cells = [name]
            for action_type in selected_types:
                row = lookup.get((name, action_type), {})
                cells.append(
                    f"{fmt(row.get('recall', float('nan')))} "
                    f"({int(round(row.get('events', 0.0)))})")
            lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "Per-duration event recall at the deployable `scoped_event_fa30` "
        "threshold is in `duration_recall.md`.",
        "",
        "## Verdict",
        "",
        f"Best variant: **{verdict.get('best_variant', 'n/a')}**.",
        "",
        f"Best variant meeting all pre-declared criteria: "
        f"**{verdict.get('best_useful_variant') or 'none'}**.",
        "",
        f"- Fusion useful (pre-declared criteria): "
        f"**{verdict.get('fusion_useful', False)}**",
        f"- Matched-FA gain >= 0.05 with CI above 0: "
        f"**{verdict.get('matched_fa_gain', False)}**",
        f"- Gain visible on gaze-left or talking: "
        f"**{verdict.get('per_type_gain', False)}**",
        f"- Frame macro-F1 drop <= 0.02: **{verdict.get('frame_ok', False)}**",
        f"- Stage B/C justified: **{verdict.get('stage_bc_justified', False)}**",
        "",
    ]
    for note in verdict.get("notes", []):
        lines.append(f"- {note}")
    lines.append("")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# main


def compute_verdict(
    summary_rows: list[dict],
    matched_rows: list[dict],
    per_type_rows: list[dict],
    variant_names: list[str],
    f0_check: dict,
) -> dict:
    """Pre-declared success criteria, shared by training and report-only runs."""
    f0 = variant_names[0]
    lookup = {(row["variant"], row["target_fa"]): row for row in matched_rows}
    per_type_lookup = {(row["variant"], row["type"]): row for row in per_type_rows}
    variant_criteria = {}
    for name in variant_names:
        if name == f0:
            continue
        gains = []
        for target in MATCHED_FA_TARGETS:
            row = lookup.get((name, target))
            if row and row["delta_event_recall"] >= 0.05 and row["delta_lo"] > 0:
                gains.append(target)
        f1_row = measure_summary_row(summary_rows, name, "global", "scoped_f1")
        f0_row = measure_summary_row(summary_rows, f0, "global", "scoped_f1")
        f1_drop = (f1_row.get("frame_macro_f1_mean", float("nan"))
                   - f0_row.get("frame_macro_f1_mean", float("nan")))
        frame_ok = math.isfinite(f1_drop) and f1_drop >= -0.02
        gaze_left = per_type_lookup.get((name, "gaze_zone/left"), {})
        talking = per_type_lookup.get((name, "talking/talking"), {})
        f0_gaze_left = per_type_lookup.get((f0, "gaze_zone/left"), {})
        f0_talking = per_type_lookup.get((f0, "talking/talking"), {})
        gaze_delta = (gaze_left.get("recall", float("nan"))
                      - f0_gaze_left.get("recall", float("nan")))
        talk_delta = (talking.get("recall", float("nan"))
                      - f0_talking.get("recall", float("nan")))
        per_type_gain = ((math.isfinite(gaze_delta) and gaze_delta > 0.02)
                         or (math.isfinite(talk_delta) and talk_delta > 0.02))
        own_recall = f1_row.get("event_event_recall_mean", float("nan"))
        f0_recall = f0_row.get("event_event_recall_mean", float("nan"))
        own_delta = own_recall - f0_recall
        fa_cost = (f1_row.get("event_false_alarm_rate_mean", float("nan"))
                   - f0_row.get("event_false_alarm_rate_mean", float("nan")))
        fpr_cost = (f1_row.get("frame_fpr_mean", float("nan"))
                    - f0_row.get("frame_fpr_mean", float("nan")))
        variant_criteria[name] = {
            "matched_fa_targets_with_gain": gains,
            "matched_fa_gain": bool(gains),
            "frame_macro_f1_delta": f1_drop,
            "frame_ok": bool(frame_ok),
            "gaze_left_delta": gaze_delta,
            "talking_delta": talk_delta,
            "per_type_gain": bool(per_type_gain),
            "own_threshold_event_recall_delta": own_delta,
            "fa_cost": fa_cost,
            "frame_fpr_cost": fpr_cost,
            "fusion_useful": bool(gains and per_type_gain and frame_ok),
        }

    candidates = [name for name in variant_names if name in variant_criteria]
    best_variant = f0
    if candidates:
        def score(name: str) -> tuple[float, float]:
            row = lookup.get((name, 0.18))
            delta = row["delta_event_recall"] if row else -1.0
            f1_delta = -abs(variant_criteria[name]["frame_macro_f1_delta"])
            return (delta, f1_delta)
        best_variant = max(candidates, key=score)
    useful_candidates = [name for name in candidates
                         if variant_criteria[name]["fusion_useful"]]
    best_useful_variant = max(useful_candidates, key=score) if useful_candidates else None
    best = variant_criteria.get(best_variant, {})
    selected_for_criteria = best_useful_variant or best_variant
    selected_criteria = variant_criteria.get(selected_for_criteria, {})
    fusion_useful = any(value["fusion_useful"]
                        for value in variant_criteria.values())
    matched_gain = any(value["matched_fa_gain"]
                       for value in variant_criteria.values())
    per_type_gain = any(value["per_type_gain"]
                        for value in variant_criteria.values())
    frame_ok = bool(selected_criteria.get("frame_ok", not variant_criteria))
    notes = []
    for name, value in variant_criteria.items():
        if value["own_threshold_event_recall_delta"] > 0.05 \
                and not value["matched_fa_gain"]:
            notes.append(
                f"{name}: own-threshold event recall improves by "
                f"{value['own_threshold_event_recall_delta']:+.3f}, but the gain "
                "does not survive matched-FA; report it as an operating-point effect.")
    if not matched_gain:
        notes.append("No fusion variant clears the pre-declared matched-FA bar "
                     "(>= 0.05 absolute, 95% CI above 0).")
    if not per_type_gain:
        notes.append("No fusion variant shows a clear gaze-left or talking gain.")
    if best_useful_variant is None:
        notes.append("No fusion variant meets all three pre-declared criteria "
                     "(matched-FA gain, gaze-left/talking gain, frame-F1 drop "
                     "<= 0.02).")
    elif best_useful_variant != best_variant:
        notes.append(
            f"{best_variant} ranks first on the 18% matched-FA delta but fails "
            f"a criterion; {best_useful_variant} is the best fully-qualified "
            "variant.")
    return {
        "best_variant": best_variant,
        "best_useful_variant": best_useful_variant,
        "best_variant_criteria": best,
        "variant_criteria": variant_criteria,
        "fusion_useful": bool(fusion_useful),
        "matched_fa_gain": bool(matched_gain),
        "per_type_gain": bool(per_type_gain),
        "frame_ok": bool(frame_ok),
        "stage_bc_justified": bool(fusion_useful),
        "f0_check": f0_check,
        "notes": notes,
    }


def load_csv_rows(path: Path) -> list[dict]:
    """Load a result CSV and coerce numeric strings back to numbers."""
    if not path.is_file():
        return []
    text_fields = {"model", "threshold_scope", "operating_point", "variant",
                   "type", "comparison", "left", "right"}
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            record = {}
            for key, value in row.items():
                if key in text_fields:
                    record[key] = value
                elif key == "seed":
                    record[key] = int(float(value)) if value not in ("", None) else 0
                else:
                    try:
                        record[key] = float(value)
                    except (TypeError, ValueError):
                        record[key] = value
            rows.append(record)
    return rows


def run_report_only(args: argparse.Namespace) -> None:
    """Rebuild summary.md and verdict.json from saved result CSVs."""
    out = args.out
    summary_rows = load_csv_rows(out / "summary.csv")
    if not summary_rows:
        raise SystemExit(f"no summary.csv in {out}")
    matched_rows = load_csv_rows(out / "matched_fa.csv")
    bootstrap_rows = load_csv_rows(out / "bootstrap.csv")
    per_type_rows = load_csv_rows(out / "per_type.csv")
    f0_check_path = out / "f0_check.json"
    f0_check = (json.loads(f0_check_path.read_text(encoding="utf-8"))
                if f0_check_path.is_file()
                else {"available": False, "match": False, "note": "missing"})
    thresholds_path = out / "thresholds.json"
    thresholds = (json.loads(thresholds_path.read_text(encoding="utf-8"))
                  if thresholds_path.is_file() else {})
    seeds = sorted({int(row["seed"]) for row in summary_rows})
    variant_names = [name for name in VARIANTS
                     if any(row["model"] == name for row in summary_rows)]
    if "F0_face_linear" in variant_names:
        variant_names.remove("F0_face_linear")
        variant_names.insert(0, "F0_face_linear")
    verdict = compute_verdict(summary_rows, matched_rows, per_type_rows,
                              variant_names, f0_check)
    (out / "verdict.json").write_text(
        json.dumps(verdict, indent=2, default=float), encoding="utf-8")
    write_summary_md(summary_rows, variant_names, thresholds, matched_rows,
                     bootstrap_rows, per_type_rows, f0_check, seeds, args, verdict)
    print(f"Rebuilt {out / 'summary.md'} and {out / 'verdict.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", type=str, default=DEFAULT_VARIANTS)
    parser.add_argument("--fold", type=int, default=0,
                        help="Train one fold only (debug).")
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--head-hidden", type=int, default=0,
                        help="Hidden units for early/late heads; 0 is linear.")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--token-dim", type=int, default=128)
    parser.add_argument("--token-heads", type=int, default=4)
    parser.add_argument("--token-layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--report-only", action="store_true",
                        help="Rebuild summary.md/verdict.json from saved CSVs.")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.report_only:
        run_report_only(args)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    variant_names = [name.strip() for name in args.variants.split(",") if name.strip()]
    unknown = [name for name in variant_names if name not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variants: {unknown}")
    if "F0_face_linear" not in variant_names:
        print("adding F0_face_linear baseline")
        variant_names.insert(0, "F0_face_linear")

    data = load_dataset()
    rows = data["rows"]
    blocks = data["blocks"]
    y_full = data["y_full"]
    y_obs = data["y_obs"]
    m_scorable = data["m_scorable"]
    y_unobs = data["y_unobs"]
    scorable = make_scorable(rows, m_scorable, y_unobs)
    fold_doc = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    fold_numbers = [args.fold] if args.fold else list(FOLDS)

    weight_modes = sorted({VARIANTS[name].get("weight_mode", "none")
                           for name in variant_names})
    weights_by_mode = {
        mode: event_duration_weights(rows, y_full, mode)
        for mode in weight_modes if mode != "none"
    }
    if weights_by_mode:
        durations = event_durations(rows, y_full)
        positive = (y_full == 1) & (durations > 0)
        print(f"event durations (sampled frames): "
              f"median={np.median(durations[positive]):.1f} "
              f"min={durations[positive].min():.1f} "
              f"max={durations[positive].max():.1f} | "
              f"positive rows={int(positive.sum())}")
        for mode, values in weights_by_mode.items():
            print(f"  weight mode {mode}: positive weight "
                  f"min={values[positive].min():.3f} "
                  f"median={np.median(values[positive]):.3f} "
                  f"max={values[positive].max():.3f}")

    all_summary: list[dict] = []
    all_predictions: list[dict] = []
    all_thresholds: dict = {}
    all_training: dict = {}

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        for name in variant_names:
            config = VARIANTS[name]
            views = tuple(config["views"])
            dims = [VIEW_DIMS[view] for view in views]
            inputs = [torch.from_numpy(blocks[view]) for view in views]
            print(f"\n=== {name} | seed={seed} views={views} fusion={config['fusion']} ===")
            all_training.setdefault(name, {})[str(seed)] = {"config": {
                "views": list(views), "fusion": config["fusion"],
                "weight_mode": config.get("weight_mode", "none")},
                "folds": {}}
            inner_by_fold: dict[int, list[dict]] = {}
            test_records: list[dict] = []

            for fold in fold_numbers:
                train_idx, inner_idx, test_idx = fold_indices(rows, fold_doc, fold)
                train_idx = train_idx[m_scorable[train_idx] == 1]
                inner_idx = inner_idx[(m_scorable[inner_idx] == 1)
                                      & (y_unobs[inner_idx] == 0)]
                if len(train_idx) == 0 or len(inner_idx) == 0:
                    raise SystemExit(f"empty split in fold {fold}")
                weight_mode = config.get("weight_mode", "none")
                train_weights = (weights_by_mode[weight_mode][train_idx]
                                 if weight_mode != "none" else None)

                if config["fusion"] == "concat":
                    model = build_model("concat", dims, args)
                    model, info = train_binary_model(
                        model, inputs, train_idx, inner_idx,
                        y_obs[train_idx], y_full[inner_idx], args, device, fold,
                        seed, name, train_weights=train_weights)
                    inner_raw = predict_binary(
                        model, inputs, inner_idx, device)
                    test_raw = predict_binary(model, inputs, test_idx, device)
                    inner_rows = [rows[i] for i in inner_idx]
                    test_rows = [rows[i] for i in test_idx]
                    inner_smooth = smooth_by_session(inner_rows, inner_raw, WINDOW)
                    test_smooth = smooth_by_session(test_rows, test_raw, WINDOW)
                elif config["fusion"] in ("late_avg", "late_weighted"):
                    inner_view_raw = []
                    test_view_raw = []
                    infos = {}
                    for view_index, view in enumerate(views):
                        view_input = [torch.from_numpy(blocks[view])]
                        model = build_model("concat", [VIEW_DIMS[view]], args)
                        model, info = train_binary_model(
                            model, view_input, train_idx, inner_idx,
                            y_obs[train_idx], y_full[inner_idx], args, device, fold,
                            seed, f"{name}/{view}",
                            seed_offset=1000 * (view_index + 1),
                            train_weights=train_weights)
                        inner_view_raw.append(
                            predict_binary(model, view_input, inner_idx, device))
                        test_view_raw.append(
                            predict_binary(model, view_input, test_idx, device))
                        infos[view] = info
                    inner_rows = [rows[i] for i in inner_idx]
                    test_rows = [rows[i] for i in test_idx]
                    inner_view_smooth = [
                        smooth_by_session(inner_rows, raw, WINDOW)
                        for raw in inner_view_raw]
                    test_view_smooth = [
                        smooth_by_session(test_rows, raw, WINDOW)
                        for raw in test_view_raw]
                    if config["fusion"] == "late_avg":
                        weights = np.full(len(views), 1.0 / len(views))
                        weight_auc = float("nan")
                    else:
                        weights, weight_auc = tune_late_weights(
                            inner_rows, inner_view_smooth, scorable)
                    inner_smooth = sum(weight * score for weight, score
                                       in zip(weights, inner_view_smooth))
                    test_smooth = sum(weight * score for weight, score
                                      in zip(weights, test_view_smooth))
                    inner_raw = sum(weight * raw for weight, raw
                                    in zip(weights, inner_view_raw))
                    test_raw = sum(weight * raw for weight, raw
                                   in zip(weights, test_view_raw))
                    info = {"views": infos, "weights": weights.tolist(),
                            "weight_inner_auc": float(weight_auc),
                            "inner_auc": float(np.mean(
                                [value["inner_auc"] for value in infos.values()]))}
                elif config["fusion"] == "gated":
                    model = build_model("gated", dims, args)
                    model, info = train_binary_model(
                        model, inputs, train_idx, inner_idx,
                        y_obs[train_idx], y_full[inner_idx], args, device, fold,
                        seed, name, train_weights=train_weights)
                    inner_raw = predict_binary(model, inputs, inner_idx, device)
                    test_raw = predict_binary(model, inputs, test_idx, device)
                    inner_rows = [rows[i] for i in inner_idx]
                    test_rows = [rows[i] for i in test_idx]
                    inner_smooth = smooth_by_session(inner_rows, inner_raw, WINDOW)
                    test_smooth = smooth_by_session(test_rows, test_raw, WINDOW)
                    info["gates"] = model.gate_values()
                elif config["fusion"] == "token":
                    model = build_model("token", dims, args)
                    model, info = train_binary_model(
                        model, inputs, train_idx, inner_idx,
                        y_obs[train_idx], y_full[inner_idx], args, device, fold,
                        seed, name, train_weights=train_weights)
                    inner_raw = predict_binary(model, inputs, inner_idx, device)
                    test_raw = predict_binary(model, inputs, test_idx, device)
                    inner_rows = [rows[i] for i in inner_idx]
                    test_rows = [rows[i] for i in test_idx]
                    inner_smooth = smooth_by_session(inner_rows, inner_raw, WINDOW)
                    test_smooth = smooth_by_session(test_rows, test_raw, WINDOW)
                else:
                    raise ValueError(config["fusion"])

                inner_records = build_records(
                    rows, inner_idx, inner_raw, inner_smooth, "inner", name, fold,
                    seed, data)
                test_part = build_records(
                    rows, test_idx, test_raw, test_smooth, "test", name, fold,
                    seed, data)
                inner_by_fold[fold] = inner_records
                test_records.extend(test_part)
                all_training[name][str(seed)]["folds"][str(fold)] = info
                print(f"  fold {fold}: best epoch {info.get('best_epoch', 'n/a')} "
                      f"inner AUC {info.get('inner_auc', float('nan')):.4f} | "
                      f"train {len(train_idx)} inner {len(inner_idx)} "
                      f"test {len(test_idx)}", flush=True)

            summary, thresholds = evaluate_variant(
                name, seed, inner_by_fold, test_records, scorable)
            all_summary.extend(summary)
            all_thresholds.setdefault(name, {})[str(seed)] = thresholds
            for fold, records in inner_by_fold.items():
                all_predictions.extend(records)
            all_predictions.extend(test_records)

    if not all_summary:
        raise SystemExit("no results")

    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = sorted({key for row in all_summary for key in row})
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_summary)
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_FIELDS,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_predictions)
    (args.out / "thresholds.json").write_text(
        json.dumps(all_thresholds, indent=2, default=float), encoding="utf-8")
    (args.out / "training.json").write_text(
        json.dumps(all_training, indent=2, default=float), encoding="utf-8")

    # ---- matched-FA oracle diagnostic -------------------------------------
    matched_rows: list[dict] = []
    matched_counts: dict[tuple[str, float], dict[str, dict]] = {}
    for name in variant_names:
        for target in MATCHED_FA_TARGETS:
            per_seed_counts = []
            per_seed_metrics = []
            cuts = []
            for seed in seeds:
                test_rows = [row for row in all_predictions
                             if row["variant"] == name and row["seed"] == seed
                             and row["split"] == "test"]
                if not test_rows:
                    continue
                cut, counts, metrics = matched_fa_counts(test_rows, target)
                per_seed_counts.append(counts)
                per_seed_metrics.append(metrics)
                cuts.append(cut)
            if not per_seed_counts:
                continue
            averaged = average_session_counts(per_seed_counts)
            total = {key: 0.0 for key in ("events", "detected", "episodes",
                                          "false_alarms", "tp", "fp", "fn", "tn")}
            for counts in averaged.values():
                total = add_counts_flexible(total, counts)
            metrics = pooled_metrics(total)
            matched_counts[(name, target)] = averaged
            matched_rows.append({
                "variant": name,
                "target_fa": target,
                "actual_fa": metrics["false_alarm_rate"],
                "event_recall": metrics["event_recall"],
                "frame_macro_f1": metrics["frame_macro_f1"],
                "threshold_mean": float(np.mean(cuts)),
                "n_seeds": len(cuts),
            })

    # Deltas against F0, paired over sessions.
    f0 = variant_names[0]
    for row in matched_rows:
        reference = matched_counts.get((f0, row["target_fa"]))
        left = matched_counts.get((row["variant"], row["target_fa"]))
        if reference is None or left is None or row["variant"] == f0:
            row["delta_event_recall"] = 0.0
            row["delta_lo"] = 0.0
            row["delta_hi"] = 0.0
            row["delta_actual_fa"] = 0.0
            continue
        boot = bootstrap_delta(left, reference, args.n_boot)
        row["delta_event_recall"] = boot["event_recall_mean"]
        row["delta_lo"] = boot["event_recall_lo"]
        row["delta_hi"] = boot["event_recall_hi"]
        row["delta_actual_fa"] = row["actual_fa"] - next(
            ref["actual_fa"] for ref in matched_rows
            if ref["variant"] == f0 and ref["target_fa"] == row["target_fa"])

    with (args.out / "matched_fa.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matched_rows[0].keys()))
        writer.writeheader()
        writer.writerows(matched_rows)

    # ---- own-threshold bootstrap vs F0 -----------------------------------
    own_counts: dict[str, dict[str, dict]] = {}
    for name in variant_names:
        per_seed = []
        for seed in seeds:
            seed_threshold = all_thresholds[name][str(seed)]["global"]["scoped_f1"]
            test_rows = [row for row in all_predictions
                         if row["variant"] == name and row["seed"] == seed
                         and row["split"] == "test"]
            by_session = group_sessions(test_rows)
            per_seed.append({
                session: counts_for_session(session_rows, seed_threshold)
                for session, session_rows in by_session.items()
            })
        own_counts[name] = average_session_counts(per_seed)

    bootstrap_rows: list[dict] = []
    for name in variant_names:
        if name == f0:
            continue
        boot = bootstrap_delta(own_counts[name], own_counts[f0], args.n_boot)
        bootstrap_rows.append({"comparison": "own_threshold", "left": name,
                               "right": f0, "target_fa": "", **boot})
    for target in MATCHED_FA_TARGETS:
        for name in variant_names:
            if name == f0 or (name, target) not in matched_counts:
                continue
            boot = bootstrap_delta(matched_counts[(name, target)],
                                   matched_counts[(f0, target)], args.n_boot)
            bootstrap_rows.append({"comparison": "matched_fa", "left": name,
                                   "right": f0, "target_fa": target, **boot})
    if bootstrap_rows:
        with (args.out / "bootstrap.csv").open("w", newline="", encoding="utf-8") as handle:
            fieldnames = sorted({key for row in bootstrap_rows for key in row})
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(bootstrap_rows)

    # ---- per-type event recall -------------------------------------------
    annotation_sessions = load_annotation_masks()
    per_type_rows: list[dict] = []
    if annotation_sessions:
        for name in variant_names:
            aggregated: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
            for seed in seeds:
                threshold = all_thresholds[name][str(seed)]["global"]["scoped_f1"]
                test_rows = [row for row in all_predictions
                             if row["variant"] == name and row["seed"] == seed
                             and row["split"] == "test"]
                counts = per_type_counts(test_rows, threshold, annotation_sessions)
                for action_type, values in counts.items():
                    aggregated[action_type][0] += values["events"]
                    aggregated[action_type][1] += values["detected"]
            for action_type, values in aggregated.items():
                events = values[0] / max(len(seeds), 1)
                detected = values[1] / max(len(seeds), 1)
                per_type_rows.append({
                    "variant": name, "type": action_type,
                    "events": events, "detected": detected,
                    "recall": detected / max(events, 1e-9),
                })
        with (args.out / "per_type.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["variant", "type", "events",
                                                        "detected", "recall"])
            writer.writeheader()
            writer.writerows(per_type_rows)

    # ---- per-duration event recall ---------------------------------------
    write_duration_report(all_predictions, all_thresholds, variant_names,
                          seeds, args.out)

    # ---- F0 sanity check --------------------------------------------------
    b2 = read_b2_reference()
    f0_check: dict = {"available": False, "match": False,
                      "note": "B2 summary not found"}
    if b2 is not None:
        f0_row = measure_summary_row(all_summary, f0, "global", "scoped_f1")
        f0_values = {
            "frame_macro_f1": f0_row.get("frame_macro_f1_mean", float("nan")),
            "event_event_recall": f0_row.get("event_event_recall_mean", float("nan")),
            "event_false_alarm_rate": f0_row.get("event_false_alarm_rate_mean",
                                                float("nan")),
        }
        diffs = {
            "frame_macro_f1": abs(f0_values["frame_macro_f1"]
                                  - b2["frame_macro_f1"]),
            "event_event_recall": abs(f0_values["event_event_recall"]
                                      - b2["event_event_recall"]),
            "event_false_alarm_rate": abs(f0_values["event_false_alarm_rate"]
                                          - b2["event_false_alarm_rate"]),
        }
        match = (diffs["frame_macro_f1"] <= 0.02
                 and diffs["event_event_recall"] <= 0.02
                 and diffs["event_false_alarm_rate"] <= 0.05)
        f0_check = {"available": True, "match": bool(match),
                    "f0": f0_values, "b2": b2, "diffs": diffs,
                    "tolerance": "frame F1/event recall 0.02; FA rate 0.05"}
        (args.out / "f0_check.json").write_text(
            json.dumps(f0_check, indent=2, default=float), encoding="utf-8")

    # ---- verdict ----------------------------------------------------------
    verdict = compute_verdict(all_summary, matched_rows, per_type_rows,
                              variant_names, f0_check)
    (args.out / "verdict.json").write_text(
        json.dumps(verdict, indent=2, default=float), encoding="utf-8")

    write_summary_md(all_summary, variant_names, all_thresholds, matched_rows,
                     bootstrap_rows, per_type_rows, f0_check, seeds, args, verdict)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
