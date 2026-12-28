"""Gaze-zone auxiliary supervision for the distraction branch.

Implements Step 2 of ``distraction_multicrop_gaze_plan.md``.  The binary head
stays the primary output.  A small multi-label auxiliary head is trained on the
existing DMD gaze annotations, and two inference modes are compared:

    regulariser-only   discard the gaze head; binary head only
    gaze-aware score   p_final = p_binary + alpha * max(gaze_left, gaze_right,
                                                        gaze_off_road)

The multi-label target is built from ``_rgb_ann_gaze.json`` and
``_rgb_ann_distraction.json``:

    gaze_left          gaze_zone/left
    gaze_right         gaze_zone/right
    gaze_infotainment  gaze_zone/infotainment
    gaze_steering      gaze_zone/steering_wheel
    gaze_off_road      gaze_on_road/not_looking_road
    talking            talking/talking

Loss: ``CE_binary + lambda * masked_BCE_gaze``.  The auxiliary BCE is masked per
target; a session without the relevant annotation is never treated as a
negative.  ``lambda`` is selected on inner drivers only, as is ``alpha``.  G0-G4
share a 128-unit hidden trunk (dropout 0.3) so the auxiliary loss can regularise
the representation used by the binary head; the linear B2 reference is verified
separately by the fusion F0 check.

Variants
--------
G0_face_binary              face, binary only (B2 baseline)
G1_face_aux                 face, binary + gaze aux, discards gaze head
G2_fusion_aux               face + eye + mouth, binary + gaze aux, discards head
G3_face_aux_gaze_score      face, binary + gaze aux, gaze-aware score
G4_fusion_aux_gaze_score    face + eye + mouth, binary + gaze aux, gaze-aware score

The scoped event protocol is identical to Step 1: driver-disjoint 5-fold CV,
thresholds selected on inner drivers only, predicted >= 2 frames, truth >= 0.8 s,
matched-FA thresholds labelled as an oracle diagnostic.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\build_distraction_aux_labels.py --skip-extract
    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_gaze_aux.py
    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_gaze_aux.py ^
        --variants G1_face_aux,G3_face_aux_gaze_score --seeds 42,43,44,45,46

For a finalist multi-seed run, pass ``--fixed-lambda`` / ``--fixed-alpha`` from
the seed-42 inner selection so the hyperparameter sweep is not repeated.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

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

from build_distraction_aux_labels import (
    load_masks,
    session_annotations,
)
from distraction_diagnosis_report import counts_for_session, pooled_metrics
from distraction_scoped_threshold_eval import global_inner
from distraction_multicrop_fusion import (
    DIAG_DIR,
    FOLDS,
    MATCHED_FA_TARGETS,
    N_BOOT,
    OPERATING_POINTS,
    PER_TYPE_FIELDS,
    VIEWS,
    VIEW_DIMS,
    WINDOW,
    average_session_counts,
    bootstrap_delta,
    class_weights,
    evaluate_variant,
    fold_indices,
    fmt,
    fmt_pair,
    group_sessions,
    load_annotation_masks,
    load_dataset,
    make_scorable,
    matched_fa_counts,
    mean_sd,
    measure_summary_row,
    per_type_counts,
    predict_binary_gaze,
    scoped_auc,
)
from wfml_config import FOLDS_PATH
from wfml_metrics import auroc, binary_metrics, smooth_by_session

OUT_DIR = DIAG_DIR / "gaze_aux"
GAZE_TARGETS = (
    ("gaze_left", "gaze", "gaze_zone/left"),
    ("gaze_right", "gaze", "gaze_zone/right"),
    ("gaze_infotainment", "gaze", "gaze_zone/infotainment"),
    ("gaze_steering", "gaze", "gaze_zone/steering_wheel"),
    ("gaze_off_road", "distraction", "gaze_on_road/not_looking_road"),
    ("talking", "distraction", "talking/talking"),
)
GAZE_INDEX = {name: index for index, (name, _, _) in enumerate(GAZE_TARGETS)}
GAZE_SCORE_INDICES = (GAZE_INDEX["gaze_left"], GAZE_INDEX["gaze_right"],
                      GAZE_INDEX["gaze_off_road"])
LAMBDAS = (0.0, 0.1, 0.3, 0.5)
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)

VARIANTS = {
    "G0_face_binary": dict(views=("face224",), aux=False, gaze_score=False),
    "G1_face_aux": dict(views=("face224",), aux=True, gaze_score=False),
    "G2_fusion_aux": dict(views=VIEWS, aux=True, gaze_score=False),
    "G3_face_aux_gaze_score": dict(views=("face224",), aux=True, gaze_score=True),
    "G4_fusion_aux_gaze_score": dict(views=VIEWS, aux=True, gaze_score=True),
}
DEFAULT_VARIANTS = ",".join(VARIANTS)
INPUT_SETS = {
    "face": ("face224",),
    "fusion": VIEWS,
}
VARIANT_INPUT = {
    "G0_face_binary": "face",
    "G1_face_aux": "face",
    "G2_fusion_aux": "fusion",
    "G3_face_aux_gaze_score": "face",
    "G4_fusion_aux_gaze_score": "fusion",
}

PREDICTION_FIELDS = [
    "variant", "seed", "fold", "driver", "session", "frame_index", "timestamp",
    "split", "y_distracted", "m_scorable", "y_unobservable", "y_action",
    "y_gaze", "p_raw", "p_smooth", "p_binary_raw", "lambda_aux", "alpha_gaze",
    "threshold_scoped_f1", "threshold_scoped_fpr05",
    "threshold_scoped_event_fa30",
] + [f"p_gaze_{index}" for index in range(len(GAZE_TARGETS))] \
  + [f"y_gaze_{index}" for index in range(len(GAZE_TARGETS))] \
  + [f"m_gaze_{index}" for index in range(len(GAZE_TARGETS))]


# ---------------------------------------------------------------------------
# gaze labels


def build_gaze_targets(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (targets, masks, per-target stats) aligned to ``rows``."""
    sessions = session_annotations()
    cache: dict[str, dict[str, tuple[dict[str, np.ndarray], int]]] = {}
    for session, files in sessions.items():
        loaded = {}
        for kind in ("gaze", "distraction"):
            path = files.get(kind)
            if path is None:
                continue
            loaded[kind] = load_masks(path)
        if loaded:
            cache[session] = loaded

    targets = np.zeros((len(rows), len(GAZE_TARGETS)), dtype=np.float32)
    masks = np.zeros((len(rows), len(GAZE_TARGETS)), dtype=np.float32)
    missing_sessions = set()
    for i, row in enumerate(rows):
        loaded = cache.get(row["session"])
        if not loaded:
            missing_sessions.add(row["session"])
            continue
        frame_index = int(row["frame_index"])
        for j, (_, kind, action_type) in enumerate(GAZE_TARGETS):
            entry = loaded.get(kind)
            if entry is None:
                continue
            masks_by_type, n_frames = entry
            if frame_index >= n_frames:
                continue
            masks[i, j] = 1.0
            mask = masks_by_type.get(action_type)
            if mask is not None:
                targets[i, j] = float(mask[frame_index])

    stats = {}
    for j, (name, _, _) in enumerate(GAZE_TARGETS):
        stats[name] = {
            "positives": int(targets[:, j].sum()),
            "annotated_rows": int(masks[:, j].sum()),
            "annotated_sessions": int(len({
                rows[i]["session"] for i in range(len(rows)) if masks[i, j] > 0
            })),
        }
    print(f"gaze targets: {stats} | sessions without annotations: "
          f"{len(missing_sessions)}/{len({row['session'] for row in rows})}")
    return targets, masks, stats


# ---------------------------------------------------------------------------
# model / training


class GazeAuxModel(nn.Module):
    """A small binary trunk with a multi-label gaze auxiliary head."""

    def __init__(self, input_dim: int, hidden: int, dropout: float,
                 num_aux: int) -> None:
        super().__init__()
        if hidden > 0:
            self.trunk = nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            trunk_dim = hidden
        else:
            self.trunk = nn.Identity()
            trunk_dim = input_dim
        self.binary = nn.Linear(trunk_dim, 2)
        self.aux = nn.Linear(trunk_dim, num_aux)

    def forward(self, x) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(x, (list, tuple)):
            x = torch.cat(x, dim=1)
        hidden = self.trunk(x)
        return self.binary(hidden), self.aux(hidden)


def train_gaze_model(
    model: nn.Module,
    inputs: list[torch.Tensor],
    train_idx: np.ndarray,
    inner_idx: np.ndarray,
    train_y: np.ndarray,
    inner_y: np.ndarray,
    gaze_targets: np.ndarray,
    gaze_masks: np.ndarray,
    lam: float,
    args: argparse.Namespace,
    device: torch.device,
    fold: int,
    seed: int,
    label: str,
) -> tuple[nn.Module, dict]:
    model = model.to(device)
    train_x = [block[train_idx] for block in inputs]
    inner_x = [block[inner_idx] for block in inputs]
    train_target = torch.from_numpy(train_y)
    train_aux = torch.from_numpy(gaze_targets[train_idx])
    train_aux_mask = torch.from_numpy(gaze_masks[train_idx])
    weights = torch.tensor(class_weights(train_y), dtype=torch.float32, device=device)
    ce = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(seed + fold + int(round(lam * 100)))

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
            logits, aux_logits = model(
                torch.cat([block[batch].to(device) for block in train_x], dim=1))
            loss = ce(logits, train_target[batch].to(device))
            if lam > 0:
                aux_loss = bce(aux_logits, train_aux[batch].to(device))
                mask = train_aux_mask[batch].to(device)
                loss = loss + lam * (aux_loss * mask).sum() / mask.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch)
        inner_scores = _predict_binary(
            model, inner_x, np.arange(len(inner_idx)), device)
        auc = float(auroc(inner_y, inner_scores))
        if not math.isfinite(auc):
            auc = -1.0
        history.append({"epoch": epoch,
                        "loss": total_loss / max(len(train_x[0]), 1),
                        "inner_auc": auc})
        print(f"  {label} lambda={lam:.2f} fold {fold} epoch {epoch:02d}/"
              f"{args.epochs:02d} loss {total_loss / max(len(train_x[0]), 1):.4f} "
              f"inner AUC {auc:.4f}", flush=True)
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
            "inner_rows": int(len(inner_idx)), "lambda": lam,
            "history": history}
    return model, info


def _predict_binary(model: nn.Module, inputs: list[torch.Tensor],
                    indices: np.ndarray, device: torch.device,
                    batch_size: int = 4096) -> np.ndarray:
    model.eval()
    output = np.empty(len(indices), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            block = indices[start:start + batch_size]
            batch = torch.as_tensor(block, dtype=torch.long)
            logits, _ = model(torch.cat([x[batch].to(device) for x in inputs], dim=1))
            output[start:start + len(block)] = (
                torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return output


# ---------------------------------------------------------------------------
# prediction records


def make_gaze_records(
    rows: list[dict],
    index: np.ndarray,
    binary_raw: np.ndarray,
    gaze_raw: np.ndarray,
    split: str,
    variant: str,
    fold: int,
    seed: int,
    data: dict,
    gaze_targets: np.ndarray,
    gaze_masks: np.ndarray,
    lam: float,
    alpha: float,
    p_raw: np.ndarray,
    p_smooth: np.ndarray,
) -> list[dict]:
    output = []
    for position, i in enumerate(index):
        row = rows[i]
        record = {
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
            "p_raw": float(p_raw[position]),
            "p_smooth": float(p_smooth[position]),
            "p_binary_raw": float(binary_raw[position]),
            "lambda_aux": float(lam),
            "alpha_gaze": float(alpha),
        }
        for j in range(len(GAZE_TARGETS)):
            record[f"p_gaze_{j}"] = float(gaze_raw[position, j])
            record[f"y_gaze_{j}"] = float(gaze_targets[i, j])
            record[f"m_gaze_{j}"] = float(gaze_masks[i, j])
        output.append(record)
    return output


def combined_score(records: list[dict], alpha: float) -> np.ndarray:
    binary = np.asarray([row["p_binary_raw"] for row in records], dtype=np.float64)
    gaze = np.asarray([
        max(row[f"p_gaze_{j}"] for j in GAZE_SCORE_INDICES) for row in records
    ], dtype=np.float64)
    return binary + alpha * gaze


def smooth_records(records: list[dict], raw: np.ndarray) -> np.ndarray:
    return smooth_by_session(records, raw, WINDOW)


# ---------------------------------------------------------------------------
# lambda / alpha selection


def inner_global(inner_by_fold: dict[int, list[dict]]) -> list[dict]:
    return global_inner(inner_by_fold)


def select_lambda_binary(
    input_name: str,
    seed: int,
    predictions: dict,
    lambdas: tuple[float, ...],
    scorable: dict[tuple[str, int], tuple[int, int]],
) -> tuple[float, list[dict]]:
    table = []
    best = None
    folds = sorted({key[2] for key in predictions
                    if key[0] == input_name and key[1] == seed})
    for lam in lambdas:
        inner_by_fold = {
            fold: predictions[(input_name, seed, fold, lam)]["inner"]
            for fold in folds
            if (input_name, seed, fold, lam) in predictions
        }
        if not inner_by_fold:
            continue
        for fold, records in inner_by_fold.items():
            smooth = smooth_records(records, np.asarray(
                [row["p_binary_raw"] for row in records], dtype=np.float64))
            for record, value in zip(records, smooth):
                record["_score"] = float(value)
        pooled = inner_global(inner_by_fold)
        scores = np.asarray([row["_score"] for row in pooled], dtype=np.float64)
        auc = scoped_auc(pooled, scores, scorable)
        table.append({"seed": seed, "lambda": lam, "inner_auc": auc})
        key = (auc if math.isfinite(auc) else -1.0, -abs(lam - 0.1))
        if best is None or key > best[0]:
            best = (key, lam)
    if best is None:
        return 0.0, table
    return float(best[1]), table


def select_lambda_alpha(
    input_name: str,
    seed: int,
    predictions: dict,
    lambdas: tuple[float, ...],
    alphas: tuple[float, ...],
    scorable: dict[tuple[str, int], tuple[int, int]],
) -> tuple[float, float, list[dict]]:
    table = []
    best = None
    folds = sorted({key[2] for key in predictions
                    if key[0] == input_name and key[1] == seed})
    for lam in lambdas:
        inner_by_fold = {
            fold: predictions[(input_name, seed, fold, lam)]["inner"]
            for fold in folds
            if (input_name, seed, fold, lam) in predictions
        }
        if not inner_by_fold:
            continue
        allowed_alphas = (0.0,) if lam == 0 else alphas
        for alpha in allowed_alphas:
            for fold, records in inner_by_fold.items():
                raw = combined_score(records, alpha)
                smooth = smooth_records(records, raw)
                for record, value in zip(records, smooth):
                    record["_score"] = float(value)
            pooled = inner_global(inner_by_fold)
            scores = np.asarray([row["_score"] for row in pooled], dtype=np.float64)
            auc = scoped_auc(pooled, scores, scorable)
            table.append({"seed": seed, "lambda": lam, "alpha": alpha,
                          "inner_auc": auc})
            key = (auc if math.isfinite(auc) else -1.0,
                   -abs(alpha - 0.1), -abs(lam - 0.1))
            if best is None or key > best[0]:
                best = (key, lam, alpha)
    if best is None:
        return 0.0, 0.0, table
    return float(best[1]), float(best[2]), table


# ---------------------------------------------------------------------------
# variant construction


def build_variant_records(
    seed: int,
    variant: str,
    input_name: str,
    predictions: dict,
    selected: dict,
    folds: list[int],
    data: dict,
    gaze_targets: np.ndarray,
    gaze_masks: np.ndarray,
    scorable: dict[tuple[str, int], tuple[int, int]],
) -> tuple[dict[int, list[dict]], list[dict], list[dict]]:
    """Return inner_by_fold, test_records and gaze diagnostic records."""
    lam = selected["lambda"]
    alpha = selected["alpha"]
    inner_by_fold: dict[int, list[dict]] = {}
    test_records: list[dict] = []
    gaze_diagnostics: list[dict] = []
    for fold in folds:
        key = (input_name, seed, fold, lam)
        if key not in predictions:
            continue
        for split in ("inner", "test"):
            source = predictions[key][split]
            raw = (np.asarray([row["p_binary_raw"] for row in source], dtype=np.float64)
                   if alpha == 0 else combined_score(source, alpha))
            smooth = smooth_records(source, raw)
            records = []
            for row, raw_value, smooth_value in zip(source, raw, smooth):
                record = dict(row)
                record["variant"] = variant
                record["p_raw"] = float(raw_value)
                record["p_smooth"] = float(smooth_value)
                record["lambda_aux"] = float(lam)
                record["alpha_gaze"] = float(alpha)
                records.append(record)
            if split == "inner":
                inner_by_fold[fold] = records
            else:
                test_records.extend(records)
                # A lambda=0 (or G0) gaze head is untrained; its diagnostics
                # would be misleading.
                if lam > 0 and variant != "G0_face_binary":
                    gaze_diagnostics.extend(evaluate_gaze_diagnostics(
                        records, variant, seed, fold, gaze_targets, gaze_masks))
    return inner_by_fold, test_records, gaze_diagnostics


def evaluate_gaze_diagnostics(
    records: list[dict],
    variant: str,
    seed: int,
    fold: int,
    gaze_targets: np.ndarray,
    gaze_masks: np.ndarray,
) -> list[dict]:
    output = []
    for j, (name, _, _) in enumerate(GAZE_TARGETS):
        masked = [row for row in records if row[f"m_gaze_{j}"] > 0]
        if not masked:
            continue
        y = np.asarray([row[f"y_gaze_{j}"] for row in masked], dtype=np.int64)
        score = np.asarray([row[f"p_gaze_{j}"] for row in masked], dtype=np.float64)
        if len(y) == 0:
            continue
        report = binary_metrics(y, score, 0.5)
        output.append({
            "variant": variant,
            "seed": seed,
            "fold": fold,
            "target": name,
            "auc": float(auroc(y, score)) if 0 < y.sum() < len(y) else float("nan"),
            "accuracy": float(report["accuracy"]),
            "precision": float(report["precision"]),
            "recall": float(report["recall"]),
            "f1": float(report["f1"]),
            "support": int(len(y)),
            "positives": int(y.sum()),
        })
    return output


# ---------------------------------------------------------------------------
# optional fusion-winner reference


def load_fusion_reference(seeds: list[int]) -> tuple[str | None, dict[int, list[dict]],
                                                     dict[int, dict]]:
    verdict_path = DIAG_DIR / "fusion" / "verdict.json"
    predictions_path = DIAG_DIR / "fusion" / "predictions.csv"
    if not verdict_path.is_file() or not predictions_path.is_file():
        return None, {}, {}
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    best = (verdict.get("best_useful_variant")
            or verdict.get("best_variant"))
    if not best:
        return None, {}, {}
    rows_by_seed: dict[int, list[dict]] = defaultdict(list)
    with predictions_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] != best or row["split"] != "test":
                continue
            seed = int(row["seed"])
            if seeds and seed not in seeds:
                continue
            rows_by_seed[seed].append({
                "seed": seed,
                "fold": int(row["fold"]),
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "m_scorable": int(row["m_scorable"]),
                "y_unobservable": int(row["y_unobservable"]),
                "p_smooth": float(row["p_smooth"]),
                "threshold_scoped_f1": float(row["threshold_scoped_f1"]),
            })
    thresholds: dict[int, dict] = {}
    for seed, rows in rows_by_seed.items():
        if rows:
            thresholds[seed] = {"scoped_f1": float(rows[0]["threshold_scoped_f1"])}
    return best, rows_by_seed, thresholds


def load_b2_reference() -> dict:
    """Global scoped_f1 F0 metrics from the fusion report, if available."""
    path = DIAG_DIR / "fusion" / "summary.csv"
    if not path.is_file():
        return {}
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["model"] == "F0_face_linear" \
                    and row["threshold_scope"] == "global" \
                    and row["operating_point"] == "scoped_f1":
                rows.append(row)
    if not rows:
        return {}
    return {
        "frame_macro_f1": stats.mean([float(row["frame_macro_f1"]) for row in rows]),
        "event_recall": stats.mean([float(row["event_event_recall"]) for row in rows]),
        "false_alarm_rate": stats.mean(
            [float(row["event_false_alarm_rate"]) for row in rows]),
    }


def matched_counts_for_rows(
    rows_by_seed: dict[int, list[dict]], target: float,
) -> dict[str, dict]:
    per_seed = []
    for seed, rows in rows_by_seed.items():
        _, counts, _ = matched_fa_counts(rows, target)
        per_seed.append(counts)
    return average_session_counts(per_seed) if per_seed else {}


def own_counts_for_rows(
    rows_by_seed: dict[int, list[dict]], thresholds: dict[int, dict],
) -> dict[str, dict]:
    per_seed = []
    for seed, rows in rows_by_seed.items():
        cut = thresholds.get(seed, {}).get("scoped_f1", 0.5)
        by_session = group_sessions(rows)
        per_seed.append({
            session: counts_for_session(session_rows, cut)
            for session, session_rows in by_session.items()
        })
    return average_session_counts(per_seed) if per_seed else {}


# ---------------------------------------------------------------------------
# reporting


def write_summary_md(
    summary_rows: list[dict],
    variant_names: list[str],
    selection_rows: list[dict],
    gaze_rows: list[dict],
    matched_rows: list[dict],
    bootstrap_rows: list[dict],
    per_type_rows: list[dict],
    stats_targets: dict,
    b2_reference: dict,
    seeds: list[int],
    args: argparse.Namespace,
    verdict: dict,
) -> None:
    lines = [
        "# Gaze-zone auxiliary supervision",
        "",
        "Implements Step 2 of `distraction_multicrop_gaze_plan.md`.  Frozen "
        "features; binary head remains the primary output.  The gaze auxiliary "
        "head is a multi-label sigmoid trained with a per-target mask, so a "
        "missing gaze annotation is never a negative.",
        "",
        "Driver-disjoint 5-fold CV, B2 observable binary target, L2-normalised "
        "views.  `lambda` and `alpha` are selected on inner drivers only.  "
        "Thresholds are selected on inner drivers only; event rule: predicted "
        ">= 2 frames, truth >= 0.8 s.  G0-G4 share a 128-unit hidden trunk; G0 is "
        "the binary-only control with the same trunk.  The linear B2 reference is "
        "F0 in the fusion report, verified by its F0 sanity check.",
        "",
        f"Seeds: {', '.join(str(seed) for seed in seeds)}.",
        "",
        "## Auxiliary target coverage",
        "",
        "| Target | Positives | Annotated rows | Annotated sessions |",
        "|---|---:|---:|---:|",
    ]
    for name, values in stats_targets.items():
        lines.append(f"| {name} | {values['positives']} | "
                     f"{values['annotated_rows']} | {values['annotated_sessions']} |")

    lines += [
        "",
        "## Inner selection (mean across seeds)",
        "",
        "| Input set | Lambda | Alpha | Inner scoped AUC | Selected |",
        "|---|---:|---:|---:|---|",
    ]
    grouped: dict[tuple[str, float, float], list[float]] = defaultdict(list)
    selected_keys = set()
    for row in selection_rows:
        grouped[(row["input_set"], float(row["lambda"]),
                 float(row.get("alpha", 0.0)))].append(float(row["inner_auc"]))
        if row.get("selected"):
            selected_keys.add((row["input_set"], float(row["lambda"]),
                               float(row.get("alpha", 0.0))))
    for (input_set, lam, alpha), values in sorted(grouped.items()):
        mean, sd = mean_sd(values)
        lines.append(
            f"| {input_set} | {lam:.2f} | {alpha:.2f} | "
            f"{fmt_pair(mean, sd)} | "
            f"{'yes' if (input_set, lam, alpha) in selected_keys else ''} |")

    lines += [
        "",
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

    if b2_reference:
        lines += [
            "",
            "## Linear B2 reference (fusion F0)",
            "",
            "G0 is the matched-trunk binary-only control.  The exact linear B2 "
            "reference is F0 in the fusion report:",
            "",
            "| Frame macro-F1 | Event recall | FA rate |",
            "|---:|---:|---:|",
            f"| {fmt(b2_reference.get('frame_macro_f1', float('nan')))} | "
            f"{fmt(b2_reference.get('event_recall', float('nan')))} | "
            f"{fmt(b2_reference.get('false_alarm_rate', float('nan')))} |",
        ]

    if gaze_rows:
        lines += [
            "",
            "## Gaze-head diagnostic (not the headline)",
            "",
            "Per-target test AUC and accuracy/F1 at 0.5, mean +/- SD across "
            "folds/seeds.  The full table is in `gaze_diagnostics.csv`.",
            "",
            "| Variant | Target | AUC | Accuracy | F1 | Positives |",
            "|---|---|---:|---:|---:|---:|",
        ]
        aggregated: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in gaze_rows:
            aggregated[(row["variant"], row["target"])].append(row)
        for (variant, target), rows in sorted(aggregated.items()):
            def pair(key: str) -> str:
                mean, sd = mean_sd([float(row[key]) for row in rows])
                return fmt_pair(mean, sd)
            positives = stats.mean([int(row["positives"]) for row in rows])
            lines.append(f"| {variant} | {target} | {pair('auc')} | "
                         f"{pair('accuracy')} | {pair('f1')} | {positives:.0f} |")

    lines += [
        "",
        "## Matched-FA event recall (oracle diagnostic)",
        "",
        "Thresholds are chosen on outer-test labels to match the pooled FA "
        "rate; this is an upper bound, not a deployable operating point.  "
        "Delta is against G0 with a 95% session-bootstrap CI.",
        "",
        "| Variant | Recall @10% FA | Actual FA | Delta vs G0 [95% CI] | "
        "Recall @18% FA | Actual FA | Delta vs G0 [95% CI] | "
        "Recall @30% FA | Actual FA | Delta vs G0 [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    matched_lookup = {(row["variant"], row["target_fa"]): row for row in matched_rows}
    display_names = list(variant_names)
    for row in matched_rows:
        if str(row["variant"]).startswith("FUSION_BEST:") \
                and row["variant"] not in display_names:
            display_names.append(row["variant"])
    for name in display_names:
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

    if bootstrap_rows:
        lines += [
            "",
            "## Paired session bootstrap",
            "",
            "Deltas are variant minus reference at the global inner `scoped_f1` "
            "threshold (own-threshold rows) or at the matched-FA oracle point.",
            "",
            "| Comparison | Left | Right | Target FA | Event recall delta | "
            "Frame macro-F1 delta | FA-rate delta |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        for row in bootstrap_rows:
            lines.append(
                f"| {row['comparison']} | {row['left']} | {row['right']} | "
                f"{row.get('target_fa', '')} | "
                f"{row['event_recall_mean']:+.3f} "
                f"[{row['event_recall_lo']:+.3f}, {row['event_recall_hi']:+.3f}] | "
                f"{row['frame_macro_f1_mean']:+.3f} "
                f"[{row['frame_macro_f1_lo']:+.3f}, {row['frame_macro_f1_hi']:+.3f}] | "
                f"{row['false_alarm_rate_mean']:+.3f} "
                f"[{row['false_alarm_rate_lo']:+.3f}, {row['false_alarm_rate_hi']:+.3f}] |")

    if per_type_rows:
        selected_types = [value for value in PER_TYPE_FIELDS
                          if any(row["type"] == value for row in per_type_rows)]
        lines += [
            "",
            "## Per-type event recall (global `scoped_f1`)",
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
        "## Verdict",
        "",
        f"Best variant: **{verdict.get('best_variant', 'n/a')}**.",
        "",
        f"Best variant meeting all pre-declared criteria: "
        f"**{verdict.get('best_useful_variant') or 'none'}**.",
        "",
        f"- Regulariser-only gain (G1/G2): "
        f"**{verdict.get('regulariser_gain', False)}**",
        f"- Gaze-aware score gain (G3/G4): "
        f"**{verdict.get('combination_gain', False)}**",
        f"- Matched-FA gain >= 0.05 with CI above 0: "
        f"**{verdict.get('matched_fa_gain', False)}**",
        f"- Gain visible on gaze-left or talking: "
        f"**{verdict.get('per_type_gain', False)}**",
        f"- Frame macro-F1 drop <= 0.02: **{verdict.get('frame_ok', False)}**",
        f"- Own-threshold FA cost (selected variant minus G0): "
        f"{verdict.get('fa_cost', float('nan')):+.3f}",
        f"- Stage B/C justified: **{verdict.get('stage_bc_justified', False)}**",
        "",
    ]
    for note in verdict.get("notes", []):
        lines.append(f"- {note}")
    lines.append("")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def write_combined_verdict(args: argparse.Namespace) -> None:
    fusion_verdict_path = DIAG_DIR / "fusion" / "verdict.json"
    gaze_verdict_path = OUT_DIR / "verdict.json"
    if not gaze_verdict_path.is_file():
        return
    gaze_verdict = json.loads(gaze_verdict_path.read_text(encoding="utf-8"))
    fusion_verdict = (json.loads(fusion_verdict_path.read_text(encoding="utf-8"))
                      if fusion_verdict_path.is_file() else {})
    fusion_best = (fusion_verdict.get("best_useful_variant")
                   or fusion_verdict.get("best_variant"))
    gaze_best = (gaze_verdict.get("best_useful_variant")
                 or gaze_verdict.get("best_variant"))

    def matched_delta(path: Path, variant: str | None, target: float) -> dict:
        if variant is None or not path.is_file():
            return {}
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["variant"] == variant and abs(float(row["target_fa"]) - target) < 1e-9:
                    return row
        return {}

    fusion_matched = matched_delta(DIAG_DIR / "fusion" / "matched_fa.csv",
                                   fusion_best, 0.18)
    gaze_matched = matched_delta(OUT_DIR / "matched_fa.csv", gaze_best, 0.18)

    def per_type(path: Path, variant: str | None, action_type: str) -> dict:
        if variant is None or not path.is_file():
            return {}
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["variant"] == variant and row["type"] == action_type:
                    return row
        return {}

    combined = {
        "fusion_best_variant": fusion_best,
        "fusion_useful": bool(fusion_verdict.get("fusion_useful", False)),
        "fusion_matched_fa_delta_018": float(
            fusion_matched.get("delta_event_recall", float("nan"))),
        "fusion_fa_cost": float(
            fusion_verdict.get("variant_criteria", {}).get(fusion_best, {})
            .get("fa_cost", float("nan"))),
        "fusion_gaze_left_recall": float(
            per_type(DIAG_DIR / "fusion" / "per_type.csv", fusion_best,
                     "gaze_zone/left").get("recall", float("nan"))),
        "fusion_talking_recall": float(
            per_type(DIAG_DIR / "fusion" / "per_type.csv", fusion_best,
                     "talking/talking").get("recall", float("nan"))),
        "gaze_best_variant": gaze_best,
        "gaze_useful": bool(gaze_verdict.get("gaze_useful", False)),
        "gaze_matched_fa_delta_018": float(
            gaze_matched.get("delta_event_recall", float("nan"))),
        "gaze_fa_cost": float(gaze_verdict.get("fa_cost", float("nan"))),
        "gaze_left_recall": float(
            per_type(OUT_DIR / "per_type.csv", gaze_best,
                     "gaze_zone/left").get("recall", float("nan"))),
        "talking_recall": float(
            per_type(OUT_DIR / "per_type.csv", gaze_best,
                     "talking/talking").get("recall", float("nan"))),
        "stage_bc_justified": bool(
            fusion_verdict.get("stage_bc_justified", False)
            or gaze_verdict.get("stage_bc_justified", False)),
    }
    combined_path = DIAG_DIR / "multicrop_gaze_verdict.json"
    combined_path.write_text(json.dumps(combined, indent=2, default=float),
                             encoding="utf-8")

    lines = [
        "# Combined verdict: crop fusion + gaze auxiliary",
        "",
        "This is the pre-declared combined read-out.  Matched-FA numbers are "
        "oracle diagnostics (test labels choose the threshold); treat them as "
        "upper bounds, not deployable operating points.",
        "",
        "| Experiment | Best variant | Useful | Matched-FA delta @18% | "
        "Gaze-left recall | Talking recall |",
        "|---|---|---|---:|---:|---:|",
        f"| Crop fusion | {fusion_best or 'n/a'} | "
        f"{combined['fusion_useful']} | "
        f"{combined['fusion_matched_fa_delta_018']:+.3f} | "
        f"{combined['fusion_gaze_left_recall']:.3f} | "
        f"{combined['fusion_talking_recall']:.3f} |",
        f"| Gaze auxiliary | {gaze_best or 'n/a'} | "
        f"{combined['gaze_useful']} | "
        f"{combined['gaze_matched_fa_delta_018']:+.3f} | "
        f"{combined['gaze_left_recall']:.3f} | "
        f"{combined['talking_recall']:.3f} |",
        "",
        f"Gaze-aware FA cost (own threshold, selected gaze variant minus G0): "
        f"**{combined['gaze_fa_cost']:+.3f}**.",
        f"Fusion FA cost (own threshold, selected fusion variant minus F0): "
        f"**{combined['fusion_fa_cost']:+.3f}**.",
        "",
        f"Stage B/C (limited adaptation) justified: "
        f"**{combined['stage_bc_justified']}**.",
        "",
        "Multi-seed finalist runs (seeds 42-46), when present, are written to "
        "`fusion/multiseed/` and `gaze_aux/multiseed/` and summarized in their "
        "own `summary.md`.",
        "",
    ]
    if not combined["stage_bc_justified"]:
        lines += [
            "Neither frozen experiment clears the pre-declared matched-FA bar. "
            "The plan's fallback is event-level sampling / hard-negative mining "
            "or accepting the gaze-left label/camera ceiling; do not start full "
            "backbone fine-tuning.",
            "",
        ]
    (DIAG_DIR / "multicrop_gaze_verdict.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {combined_path} and {DIAG_DIR / 'multicrop_gaze_verdict.md'}")


# ---------------------------------------------------------------------------
# main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", type=str, default=DEFAULT_VARIANTS)
    parser.add_argument("--fold", type=int, default=0,
                        help="Train one fold only (debug).")
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--lambdas", type=str, default=",".join(str(x) for x in LAMBDAS))
    parser.add_argument("--alphas", type=str, default=",".join(str(x) for x in ALPHAS))
    parser.add_argument("--fixed-lambda", type=float, default=None,
                        help="Finalist mode: use this lambda instead of the sweep.")
    parser.add_argument("--fixed-alpha", type=float, default=None,
                        help="Finalist mode: use this alpha instead of the sweep.")
    parser.add_argument("--head-hidden", type=int, default=128,
                        help="Shared trunk width for G0-G4; 0 is a linear head. "
                             "The default 128-unit trunk is required for the "
                             "auxiliary loss to regularise the binary head.")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--skip-combined", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    lambdas = tuple(float(value) for value in args.lambdas.split(",") if value.strip())
    alphas = tuple(float(value) for value in args.alphas.split(",") if value.strip())
    selection_lambdas = ((args.fixed_lambda,) if args.fixed_lambda is not None
                         else lambdas)
    selection_alphas = ((args.fixed_alpha,) if args.fixed_alpha is not None
                        else alphas)
    variant_names = [name.strip() for name in args.variants.split(",") if name.strip()]
    unknown = [name for name in variant_names if name not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variants: {unknown}")
    if "G0_face_binary" not in variant_names:
        print("adding G0_face_binary baseline")
        variant_names.insert(0, "G0_face_binary")

    data = load_dataset()
    rows = data["rows"]
    blocks = data["blocks"]
    y_full = data["y_full"]
    y_obs = data["y_obs"]
    m_scorable = data["m_scorable"]
    y_unobs = data["y_unobs"]
    gaze_targets, gaze_masks, target_stats = build_gaze_targets(rows)
    scorable = make_scorable(rows, m_scorable, y_unobs)
    fold_doc = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    folds = [args.fold] if args.fold else list(FOLDS)

    need_face_aux = any(VARIANTS[name]["aux"] and VARIANT_INPUT[name] == "face"
                        for name in variant_names)
    need_fusion_aux = any(VARIANTS[name]["aux"] and VARIANT_INPUT[name] == "fusion"
                          for name in variant_names)
    face_train_lambdas = set(selection_lambdas) if need_face_aux else set()
    if "G0_face_binary" in variant_names:
        # G0 must always be the lambda=0 binary baseline.
        face_train_lambdas.add(0.0)
    face_lambdas = tuple(sorted(face_train_lambdas))
    fusion_lambdas = (tuple(sorted(set(selection_lambdas)))
                      if need_fusion_aux else ())

    # predictions[(input_set, seed, fold, lambda)] = {"inner": [...], "test": [...]}
    predictions: dict[tuple, dict] = {}
    training: dict = {}
    selection_rows: list[dict] = []

    torch.manual_seed(seeds[0])
    np.random.seed(seeds[0])

    for input_name, input_views, run_lambdas in (
        ("face", INPUT_SETS["face"], face_lambdas),
        ("fusion", INPUT_SETS["fusion"], fusion_lambdas),
    ):
        if not run_lambdas:
            continue
        dims = [VIEW_DIMS[view] for view in input_views]
        inputs = [torch.from_numpy(blocks[view]) for view in input_views]
        for lam in run_lambdas:
            print(f"\n=== input={input_name} lambda={lam:.2f} ===")
            training.setdefault(input_name, {})[str(lam)] = {"folds": {}}
            for seed in seeds:
                for fold in folds:
                    torch.manual_seed(seed + fold + int(round(lam * 1000)))
                    model = GazeAuxModel(sum(dims), args.head_hidden,
                                         args.dropout, len(GAZE_TARGETS))
                    train_idx, inner_idx, test_idx = fold_indices(rows, fold_doc, fold)
                    train_idx = train_idx[m_scorable[train_idx] == 1]
                    inner_idx = inner_idx[(m_scorable[inner_idx] == 1)
                                          & (y_unobs[inner_idx] == 0)]
                    if len(train_idx) == 0 or len(inner_idx) == 0:
                        raise SystemExit(f"empty split in fold {fold}")
                    model, info = train_gaze_model(
                        model, inputs, train_idx, inner_idx,
                        y_obs[train_idx], y_full[inner_idx],
                        gaze_targets, gaze_masks, lam, args, device, fold, seed,
                        f"{input_name}")
                    inner_binary, inner_gaze = predict_binary_gaze(
                        model, inputs, inner_idx, device)
                    test_binary, test_gaze = predict_binary_gaze(
                        model, inputs, test_idx, device)
                    inner_rows = [rows[i] for i in inner_idx]
                    test_rows = [rows[i] for i in test_idx]
                    # Placeholder p_raw/p_smooth: binary only.  The selected
                    # alpha is applied later without retraining.
                    inner_smooth = smooth_by_session(inner_rows, inner_binary, WINDOW)
                    test_smooth = smooth_by_session(test_rows, test_binary, WINDOW)
                    inner_records = make_gaze_records(
                        rows, inner_idx, inner_binary, inner_gaze, "inner",
                        f"{input_name}_aux", fold, seed, data, gaze_targets,
                        gaze_masks, lam, 0.0, inner_binary, inner_smooth)
                    test_records = make_gaze_records(
                        rows, test_idx, test_binary, test_gaze, "test",
                        f"{input_name}_aux", fold, seed, data, gaze_targets,
                        gaze_masks, lam, 0.0, test_binary, test_smooth)
                    predictions[(input_name, seed, fold, lam)] = {
                        "inner": inner_records, "test": test_records}
                    training[input_name][str(lam)][f"seed{seed}_fold{fold}"] = info
                    print(f"  input={input_name} lambda={lam:.2f} seed={seed} "
                          f"fold={fold}: best epoch {info['best_epoch']} "
                          f"inner AUC {info['inner_auc']:.4f} | train "
                          f"{len(train_idx)} inner {len(inner_idx)} "
                          f"test {len(test_idx)}", flush=True)

    # ---- select lambda / alpha on inner drivers --------------------------
    selection: dict[tuple[str, int], dict] = {}
    for input_name in ("face", "fusion"):
        if not any(key[0] == input_name for key in predictions):
            continue
        for seed in seeds:
            if input_name == "face":
                lam, table = select_lambda_binary(
                    input_name, seed, predictions, selection_lambdas, scorable)
                for row in table:
                    selection_rows.append({"input_set": input_name, **row,
                                           "selected": bool(row["lambda"] == lam)})
                selection[(input_name, seed)] = {"lambda": lam, "alpha": 0.0}
            else:
                lam, alpha, table = select_lambda_alpha(
                    input_name, seed, predictions, selection_lambdas,
                    selection_alphas, scorable)
                for row in table:
                    selection_rows.append({"input_set": input_name, **row,
                                           "selected": bool(
                                               row["lambda"] == lam
                                               and abs(row["alpha"] - alpha) < 1e-9)})
                selection[(input_name, seed)] = {"lambda": lam, "alpha": alpha}

    # For G1/G2 (regulariser-only), alpha is irrelevant; for G3/G4 use alpha.
    # The face/fusion selection above uses binary AUC for face and combined AUC
    # for fusion.  To keep the pre-declared variants explicit, run a second
    # selection for gaze-aware face (G3) and regulariser-only fusion (G2).
    face_score_selection: dict[int, dict] = {}
    fusion_binary_selection: dict[int, dict] = {}
    if any(VARIANTS[name]["gaze_score"] and VARIANT_INPUT[name] == "face"
           for name in variant_names):
        for seed in seeds:
            lam, alpha, table = select_lambda_alpha(
                "face", seed, predictions, selection_lambdas,
                selection_alphas, scorable)
            for row in table:
                selection_rows.append({"input_set": "face_gaze_score", **row,
                                       "selected": bool(
                                           row["lambda"] == lam
                                           and abs(row["alpha"] - alpha) < 1e-9)})
            face_score_selection[seed] = {"lambda": lam, "alpha": alpha}
    if any(not VARIANTS[name]["gaze_score"] and VARIANTS[name]["aux"]
           and VARIANT_INPUT[name] == "fusion" for name in variant_names):
        for seed in seeds:
            lam, table = select_lambda_binary(
                "fusion", seed, predictions, selection_lambdas, scorable)
            for row in table:
                selection_rows.append({"input_set": "fusion_regulariser", **row,
                                       "selected": bool(row["lambda"] == lam)})
            fusion_binary_selection[seed] = {"lambda": lam, "alpha": 0.0}

    # ---- build variant predictions and evaluate --------------------------
    all_summary: list[dict] = []
    all_predictions: list[dict] = []
    all_thresholds: dict = {}
    gaze_diagnostics: list[dict] = []
    matched_counts: dict[tuple[str, float], dict[str, dict]] = {}

    for name in variant_names:
        config = VARIANTS[name]
        input_name = VARIANT_INPUT[name]
        if not any(key[0] == input_name for key in predictions):
            print(f"WARNING: no trained predictions for {name} ({input_name})")
            continue
        all_thresholds.setdefault(name, {})
        for seed in seeds:
            if name == "G0_face_binary":
                selected = {"lambda": 0.0, "alpha": 0.0}
            elif config["gaze_score"] and input_name == "face":
                selected = face_score_selection.get(seed, {"lambda": 0.0, "alpha": 0.0})
            elif config["gaze_score"] and input_name == "fusion":
                selected = selection.get((input_name, seed),
                                         {"lambda": 0.0, "alpha": 0.0})
            elif input_name == "fusion":
                selected = fusion_binary_selection.get(
                    seed, {"lambda": 0.0, "alpha": 0.0})
            else:
                selected = selection.get((input_name, seed),
                                         {"lambda": 0.0, "alpha": 0.0})
            inner_by_fold, test_records, diagnostics = build_variant_records(
                seed, name, input_name, predictions, selected, folds, data,
                gaze_targets, gaze_masks, scorable)
            if not inner_by_fold or not test_records:
                continue
            summary, thresholds = evaluate_variant(
                name, seed, inner_by_fold, test_records, scorable)
            all_summary.extend(summary)
            all_thresholds[name][str(seed)] = thresholds
            for fold, records in inner_by_fold.items():
                all_predictions.extend(records)
            all_predictions.extend(test_records)
            gaze_diagnostics.extend(diagnostics)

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
        json.dumps(training, indent=2, default=float), encoding="utf-8")
    if selection_rows:
        selection_fields = ["input_set", "seed", "lambda", "alpha",
                            "inner_auc", "selected"]
        with (args.out / "selection.csv").open(
                "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=selection_fields,
                                    extrasaction="ignore")
            writer.writeheader()
            for row in selection_rows:
                writer.writerow({**row, "alpha": row.get("alpha", 0.0)})
    if gaze_diagnostics:
        with (args.out / "gaze_diagnostics.csv").open(
                "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle,
                                    fieldnames=list(gaze_diagnostics[0].keys()))
            writer.writeheader()
            writer.writerows(gaze_diagnostics)

    # ---- matched-FA oracle diagnostic ------------------------------------
    matched_rows: list[dict] = []
    for name in variant_names:
        if name not in all_thresholds:
            continue
        for target in MATCHED_FA_TARGETS:
            per_seed_counts = []
            cuts = []
            for seed in seeds:
                test_rows = [row for row in all_predictions
                             if row["variant"] == name and row["seed"] == seed
                             and row["split"] == "test"]
                if not test_rows:
                    continue
                cut, counts, metrics = matched_fa_counts(test_rows, target)
                per_seed_counts.append(counts)
                cuts.append(cut)
            if not per_seed_counts:
                continue
            averaged = average_session_counts(per_seed_counts)
            total = {key: 0.0 for key in ("events", "detected", "episodes",
                                          "false_alarms", "tp", "fp", "fn", "tn")}
            for counts in averaged.values():
                total = {key: total[key] + counts[key] for key in total}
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
                "delta_event_recall": 0.0,
                "delta_lo": 0.0,
                "delta_hi": 0.0,
                "delta_actual_fa": 0.0,
            })

    g0 = "G0_face_binary" if "G0_face_binary" in variant_names else variant_names[0]
    for row in matched_rows:
        reference = matched_counts.get((g0, row["target_fa"]))
        left = matched_counts.get((row["variant"], row["target_fa"]))
        if reference is None or left is None or row["variant"] == g0:
            continue
        boot = bootstrap_delta(left, reference, args.n_boot)
        row["delta_event_recall"] = boot["event_recall_mean"]
        row["delta_lo"] = boot["event_recall_lo"]
        row["delta_hi"] = boot["event_recall_hi"]
        reference_fa = next(
            ref["actual_fa"] for ref in matched_rows
            if ref["variant"] == g0 and ref["target_fa"] == row["target_fa"])
        row["delta_actual_fa"] = row["actual_fa"] - reference_fa

    # ---- fusion-winner reference rows ------------------------------------
    fusion_best, fusion_rows, fusion_thresholds = load_fusion_reference(seeds)
    fusion_label = f"FUSION_BEST:{fusion_best}" if fusion_best else None
    if fusion_label:
        for target in MATCHED_FA_TARGETS:
            counts = matched_counts_for_rows(fusion_rows, target)
            if not counts:
                continue
            total = {key: 0.0 for key in ("events", "detected", "episodes",
                                          "false_alarms", "tp", "fp", "fn", "tn")}
            for value in counts.values():
                total = {key: total[key] + value[key] for key in total}
            metrics = pooled_metrics(total)
            matched_counts[(fusion_label, target)] = counts
            matched_rows.append({
                "variant": fusion_label,
                "target_fa": target,
                "actual_fa": metrics["false_alarm_rate"],
                "event_recall": metrics["event_recall"],
                "frame_macro_f1": metrics["frame_macro_f1"],
                "threshold_mean": float("nan"),
                "n_seeds": len(fusion_rows),
                "delta_event_recall": 0.0,
                "delta_lo": 0.0,
                "delta_hi": 0.0,
                "delta_actual_fa": 0.0,
            })
        # Give the fusion reference the same G0-relative delta columns.
        for row in matched_rows:
            if row["variant"] != fusion_label:
                continue
            reference = matched_counts.get((g0, row["target_fa"]))
            left = matched_counts.get((fusion_label, row["target_fa"]))
            if reference is None or left is None:
                continue
            boot = bootstrap_delta(left, reference, args.n_boot)
            row["delta_event_recall"] = boot["event_recall_mean"]
            row["delta_lo"] = boot["event_recall_lo"]
            row["delta_hi"] = boot["event_recall_hi"]
            g0_fa = next(
                ref["actual_fa"] for ref in matched_rows
                if ref["variant"] == g0 and ref["target_fa"] == row["target_fa"])
            row["delta_actual_fa"] = row["actual_fa"] - g0_fa

    if matched_rows:
        with (args.out / "matched_fa.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(matched_rows[0].keys()))
            writer.writeheader()
            writer.writerows(matched_rows)

    # ---- own-threshold bootstrap -----------------------------------------
    own_counts: dict[str, dict[str, dict]] = {}
    for name in variant_names:
        if name not in all_thresholds:
            continue
        per_seed = []
        for seed in seeds:
            cut = all_thresholds[name][str(seed)]["global"]["scoped_f1"]
            test_rows = [row for row in all_predictions
                         if row["variant"] == name and row["seed"] == seed
                         and row["split"] == "test"]
            by_session = group_sessions(test_rows)
            per_seed.append({
                session: counts_for_session(session_rows, cut)
                for session, session_rows in by_session.items()
            })
        own_counts[name] = average_session_counts(per_seed)

    bootstrap_rows: list[dict] = []
    for name in variant_names:
        if name == g0 or name not in own_counts or g0 not in own_counts:
            continue
        boot = bootstrap_delta(own_counts[name], own_counts[g0], args.n_boot)
        bootstrap_rows.append({"comparison": "own_threshold", "left": name,
                               "right": g0, "target_fa": "", **boot})
    for target in MATCHED_FA_TARGETS:
        for name in variant_names:
            if name == g0 or (name, target) not in matched_counts:
                continue
            if (g0, target) not in matched_counts:
                continue
            boot = bootstrap_delta(matched_counts[(name, target)],
                                   matched_counts[(g0, target)], args.n_boot)
            bootstrap_rows.append({"comparison": "matched_fa", "left": name,
                                   "right": g0, "target_fa": target, **boot})
        if fusion_label and (fusion_label, target) in matched_counts:
            for name in ("G3_face_aux_gaze_score", "G4_fusion_aux_gaze_score"):
                if (name, target) not in matched_counts:
                    continue
                boot = bootstrap_delta(matched_counts[(name, target)],
                                       matched_counts[(fusion_label, target)],
                                       args.n_boot)
                bootstrap_rows.append({
                    "comparison": "matched_fa_vs_fusion", "left": name,
                    "right": fusion_label, "target_fa": target, **boot})
    if fusion_label and g0 in own_counts:
        fusion_own = own_counts_for_rows(fusion_rows, fusion_thresholds)
        if fusion_own:
            for name in ("G1_face_aux", "G2_fusion_aux",
                         "G3_face_aux_gaze_score", "G4_fusion_aux_gaze_score"):
                if name not in own_counts:
                    continue
                boot = bootstrap_delta(own_counts[name], fusion_own, args.n_boot)
                bootstrap_rows.append({
                    "comparison": "own_threshold_vs_fusion", "left": name,
                    "right": fusion_label, "target_fa": "", **boot})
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
            if name not in all_thresholds:
                continue
            aggregated: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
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

    # ---- verdict ----------------------------------------------------------
    lookup = {(row["variant"], row["target_fa"]): row for row in matched_rows}
    per_type_lookup = {(row["variant"], row["type"]): row for row in per_type_rows}
    variant_criteria = {}
    for name in variant_names:
        if name not in all_thresholds or name == g0:
            continue
        gains = []
        for target in MATCHED_FA_TARGETS:
            row = lookup.get((name, target))
            if row and row["delta_event_recall"] >= 0.05 and row["delta_lo"] > 0:
                gains.append(target)
        f1_row = measure_summary_row(all_summary, name, "global", "scoped_f1")
        g0_row = measure_summary_row(all_summary, g0, "global", "scoped_f1")
        f1_drop = (f1_row.get("frame_macro_f1_mean", float("nan"))
                   - g0_row.get("frame_macro_f1_mean", float("nan")))
        frame_ok = math.isfinite(f1_drop) and f1_drop >= -0.02
        gaze_left = per_type_lookup.get((name, "gaze_zone/left"), {})
        talking = per_type_lookup.get((name, "talking/talking"), {})
        gaze_delta = (gaze_left.get("recall", float("nan"))
                      - per_type_lookup.get((g0, "gaze_zone/left"), {}).get(
                          "recall", float("nan")))
        talk_delta = (talking.get("recall", float("nan"))
                      - per_type_lookup.get((g0, "talking/talking"), {}).get(
                          "recall", float("nan")))
        per_type_gain = ((math.isfinite(gaze_delta) and gaze_delta > 0.02)
                         or (math.isfinite(talk_delta) and talk_delta > 0.02))
        fa_cost = (f1_row.get("event_false_alarm_rate_mean", float("nan"))
                   - g0_row.get("event_false_alarm_rate_mean", float("nan")))
        fpr_cost = (f1_row.get("frame_fpr_mean", float("nan"))
                    - g0_row.get("frame_fpr_mean", float("nan")))
        own_recall = f1_row.get("event_event_recall_mean", float("nan"))
        own_delta = own_recall - g0_row.get("event_event_recall_mean",
                                            float("nan"))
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
            "useful": bool(gains and per_type_gain and frame_ok),
        }

    candidates = [name for name in variant_names if name in variant_criteria]
    best_variant = g0
    if candidates:
        def score(name: str) -> tuple[float, float]:
            row = lookup.get((name, 0.18))
            delta = row["delta_event_recall"] if row else -1.0
            f1_delta = -abs(variant_criteria[name]["frame_macro_f1_delta"])
            return (delta, f1_delta)
        best_variant = max(candidates, key=score)
    useful_candidates = [name for name in candidates
                         if variant_criteria[name]["useful"]]
    best_useful_variant = max(useful_candidates, key=score) if useful_candidates else None
    selected_for_criteria = best_useful_variant or best_variant
    selected_criteria = variant_criteria.get(selected_for_criteria, {})
    best = variant_criteria.get(best_variant, {})
    regulariser = [variant_criteria[name]["useful"]
                   for name in ("G1_face_aux", "G2_fusion_aux")
                   if name in variant_criteria]
    combination = [variant_criteria[name]["useful"]
                   for name in ("G3_face_aux_gaze_score",
                                "G4_fusion_aux_gaze_score")
                   if name in variant_criteria]
    notes = []
    for name, value in variant_criteria.items():
        if value["own_threshold_event_recall_delta"] > 0.05 \
                and not value["matched_fa_gain"]:
            notes.append(
                f"{name}: own-threshold event recall improves by "
                f"{value['own_threshold_event_recall_delta']:+.3f}, but the gain "
                "does not survive matched-FA; report it as an operating-point effect.")
    if not any(regulariser):
        notes.append("Regulariser-only gaze auxiliary (G1/G2) does not clear the "
                     "matched-FA bar; the gaze head is at best a diagnostic.")
    if not any(combination):
        notes.append("Gaze-aware score combination (G3/G4) does not clear the "
                     "matched-FA bar.")
    if best_useful_variant is None:
        notes.append("No gaze variant meets all three pre-declared criteria "
                     "(matched-FA gain, gaze-left/talking gain, frame-F1 drop "
                     "<= 0.02).")
    elif best_useful_variant != best_variant:
        notes.append(
            f"{best_variant} ranks first on the 18% matched-FA delta but fails "
            f"a criterion; {best_useful_variant} is the best fully-qualified "
            "variant.")
    if per_type_rows:
        gaze_left = per_type_lookup.get((selected_for_criteria, "gaze_zone/left"), {})
        if gaze_left:
            notes.append(
                f"Gaze-left recall for {selected_for_criteria}: "
                f"{gaze_left.get('recall', float('nan')):.3f}.")
    verdict = {
        "best_variant": best_variant,
        "best_useful_variant": best_useful_variant,
        "best_variant_criteria": best,
        "variant_criteria": variant_criteria,
        "regulariser_gain": bool(any(regulariser)),
        "combination_gain": bool(any(combination)),
        "gaze_useful": bool(any(regulariser) or any(combination)),
        "matched_fa_gain": bool(any(value["matched_fa_gain"]
                                    for value in variant_criteria.values())),
        "per_type_gain": bool(any(value["per_type_gain"]
                                  for value in variant_criteria.values())),
        "frame_ok": bool(selected_criteria.get("frame_ok", False)),
        "fa_cost": float(selected_criteria.get("fa_cost", float("nan"))),
        "stage_bc_justified": bool(any(regulariser) or any(combination)),
        "notes": notes,
    }
    (args.out / "verdict.json").write_text(
        json.dumps(verdict, indent=2, default=float), encoding="utf-8")

    write_summary_md(all_summary, variant_names, selection_rows, gaze_diagnostics,
                     matched_rows, bootstrap_rows, per_type_rows, target_stats,
                     load_b2_reference(), seeds, args, verdict)
    if not args.skip_combined:
        write_combined_verdict(args)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
