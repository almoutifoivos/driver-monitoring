"""Cheap improvements to the distraction branch, frozen features only.

This script tests the levers that do not require fine-tuning the backbone and
does not use EAR/MAR anywhere, so results stay comparable with the existing
3 fps face-crop branch.

Variants
--------
face_linear                 face224, linear head (the current baseline)
face_mlp                    face224, shallow MLP
face_temporal               face224, 4-frame causal window, MLP
face_driver                  face224 + driver448, MLP
face_driver_temporal        face224 + driver448, 4-frame causal window, MLP
face_temporal_multitask     face temporal + action/gaze/hands auxiliary heads
face_driver_temporal_multitask   all of the above

Protocol
--------
Driver-disjoint 5-fold CV with the same folds as the rest of the project.
Inner drivers are used for early stopping and for threshold selection only;
outer test labels are never used for selection.

Thresholds per fold:
    fixed 0.5        reference point used by the current final report
    inner F1         F1-optimal on inner drivers
    inner FPR <= 5%  max F1 subject to FPR <= 0.05 on inner drivers
    inner FPR <= 10% max F1 subject to FPR <= 0.10 on inner drivers

Event rule matches the 3 fps final report: a predicted event must last >= 2
samples (0.67 s); a ground-truth event or alert episode must last >= 0.8 s.
Reported: any-overlap recall, within-1-s recall, >=50% coverage recall,
false-alarm episodes, false alarms per minute, median lag.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\build_distraction_aux_labels.py
    ..\\venv-dl\\Scripts\\python.exe src\\distraction_improve.py --fold 1 --variants face_linear,face_temporal
    ..\\venv-dl\\Scripts\\python.exe src\\distraction_improve.py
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

from wfml_config import FOLDS_PATH, RESULTS_DIR, SMOOTH_SECONDS, SAMPLE_FPS, THRESHOLD_GRID
from wfml_data import load_dense_features, load_manifest
from wfml_metrics import auroc, average_precision, binary_metrics, smooth_by_session

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = RESULTS_DIR / "distraction_improve"
AUX_PATH = OUT_DIR / "aux_labels.csv"
FOLDS = (1, 2, 3, 4, 5)
WINDOW = max(1, int(round(SMOOTH_SECONDS * SAMPLE_FPS)))
EVENT_MIN_EVENT_SECONDS = 0.8
EVENT_MIN_PRED_FRAMES = 2

VARIANTS = {
    "face_linear": dict(views=("face224",), temporal=1, hidden=0, multitask=False),
    "face_mlp": dict(views=("face224",), temporal=1, hidden=128, multitask=False),
    "face_temporal": dict(views=("face224",), temporal=4, hidden=128, multitask=False),
    "face_driver": dict(views=("face224", "driver448"), temporal=1, hidden=128,
                        multitask=False),
    "face_driver_temporal": dict(views=("face224", "driver448"), temporal=4,
                                 hidden=128, multitask=False),
    "face_temporal_multitask": dict(views=("face224",), temporal=4, hidden=128,
                                    multitask=True),
    "face_driver_temporal_multitask": dict(views=("face224", "driver448"),
                                           temporal=4, hidden=128, multitask=True),
}
OPERATING_POINTS = ("fixed_0.5", "inner_f1", "inner_fpr05", "inner_fpr10")
PREDICTION_FIELDS = [
    "variant", "seed", "fold", "driver", "session", "frame_index", "timestamp",
    "split", "y_distracted", "p_raw", "p_smooth",
    "threshold_inner_f1", "threshold_inner_fpr05", "threshold_inner_fpr10",
]


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        if hidden <= 0:
            self.net = nn.Linear(input_dim, 2)
        else:
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 2),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiTaskMLP(nn.Module):
    def __init__(self, input_dim: int, hidden: int, dropout: float,
                 num_aux: int = 3) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.binary = nn.Linear(hidden, 2)
        self.aux = nn.Linear(hidden, num_aux)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(x)
        return self.binary(hidden), self.aux(hidden)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", type=str, default=",".join(VARIANTS))
    parser.add_argument("--fold", type=int, default=0, help="Train one fold only (debug).")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--aux-weight", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# data


def load_rows_and_features(views: tuple[str, ...]):
    rows = load_manifest()
    matrices = []
    has = None
    for view in views:
        features, has_view = load_dense_features(view, len(rows))
        matrices.append(features)
        has = has_view if has is None else (has & has_view)
    keep = np.array([
        bool(row["m_distracted"]) and bool(has[i])
        for i, row in enumerate(rows)
    ])
    index = np.where(keep)[0]
    selected = [rows[i] for i in index]
    selected_features = [matrix[index].astype(np.float32) for matrix in matrices]
    return selected, selected_features


def l2_normalize_blocks(blocks: list[np.ndarray]) -> list[np.ndarray]:
    output = []
    for block in blocks:
        norm = np.linalg.norm(block, axis=1, keepdims=True)
        output.append(block / np.maximum(norm, 1e-6))
    return output


def build_base(blocks: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(blocks, axis=1)


def build_temporal(x: np.ndarray, rows: list[dict], window: int) -> np.ndarray:
    if window <= 1:
        return x
    n, dimension = x.shape
    output = np.zeros((n, window * dimension), dtype=np.float32)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["session"]].append(index)
    for indices in groups.values():
        indices.sort(key=lambda i: int(rows[i]["frame_index"]))
        for position, index in enumerate(indices):
            for slot in range(window):
                source = indices[max(0, position - (window - 1 - slot))]
                output[index, slot * dimension:(slot + 1) * dimension] = x[source]
    return output


def load_aux(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    targets = np.zeros((len(rows), 3), dtype=np.float32)
    masks = np.zeros((len(rows), 3), dtype=np.float32)
    if not AUX_PATH.is_file():
        print(f"WARNING: missing {AUX_PATH}; multitask variants will have no aux signal")
        return targets, masks
    lookup = {}
    with AUX_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            lookup[(row["session"], int(row["frame_index"]))] = (
                float(row["y_action"]), float(row["y_gaze"]), float(row["y_hands"]),
                float(row["m_action"]), float(row["m_gaze"]), float(row["m_hands"]),
            )
    for index, row in enumerate(rows):
        values = lookup.get((row["session"], int(row["frame_index"])))
        if values is None:
            continue
        targets[index] = values[:3]
        masks[index] = values[3:]
    return targets, masks


def class_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels.astype(np.int64), minlength=2).astype(np.float64)
    weights = counts.sum() / np.maximum(counts, 1.0) / 2.0
    if weights.mean() > 0:
        weights = weights / weights.mean()
    return weights.astype(np.float32)


# ---------------------------------------------------------------------------
# model


def predict_scores(model: nn.Module, x: torch.Tensor, device: torch.device,
                   batch_size: int = 4096) -> np.ndarray:
    model.eval()
    output = np.empty(len(x), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            block = x[start:start + batch_size].to(device)
            logits = model(block)
            if isinstance(logits, tuple):
                logits = logits[0]
            output[start:start + len(block)] = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    return output


def train_model(
    model: nn.Module,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    inner_x: torch.Tensor,
    inner_y: np.ndarray,
    train_aux: torch.Tensor,
    train_mask: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    multitask: bool,
    fold: int,
) -> tuple[nn.Module, dict]:
    model = model.to(device)
    weights = torch.tensor(class_weights(train_y.numpy()), dtype=torch.float32,
                           device=device)
    ce = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed + fold)
    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    stale = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_x), generator=generator)
        total_loss = 0.0
        for start in range(0, len(train_x), args.batch_size):
            batch = order[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            if multitask:
                logits, aux_logits = model(train_x[batch].to(device))
                loss = ce(logits, train_y[batch].to(device))
                aux_loss = bce(aux_logits, train_aux[batch].to(device))
                mask = train_mask[batch].to(device)
                loss = loss + args.aux_weight * (aux_loss * mask).sum() / mask.sum().clamp(min=1.0)
            else:
                logits = model(train_x[batch].to(device))
                loss = ce(logits, train_y[batch].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch)

        inner_scores = predict_scores(model, inner_x, device)
        auc = auroc(inner_y, inner_scores)
        history.append({"epoch": epoch, "loss": total_loss / max(len(train_x), 1),
                        "inner_auc": float(auc)})
        print(f"  fold {fold} epoch {epoch:02d}/{args.epochs:02d} "
              f"loss {total_loss / max(len(train_x), 1):.4f} inner AUC {auc:.4f}",
              flush=True)
        if auc > best_auc + 1e-5:
            best_auc = float(auc)
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_epoch, "inner_auc": float(best_auc),
                   "epochs_run": len(history)}


# ---------------------------------------------------------------------------
# thresholds and metrics


def choose_threshold(y: np.ndarray, scores: np.ndarray,
                     budget: float | None = None) -> tuple[float, dict]:
    best = None
    for cut in THRESHOLD_GRID:
        report = binary_metrics(y, scores, cut)
        matrix = np.asarray(report["confusion_matrix"], dtype=np.int64)
        tn, fp = int(matrix[0, 0]), int(matrix[0, 1])
        fpr = fp / max(fp + tn, 1)
        if budget is not None and fpr > budget:
            continue
        key = (float(report["f1"]), -fpr)
        if best is None or key > best[0]:
            best = (key, float(cut), report)
    if best is None:
        return 1.0, {"f1": 0.0, "note": "no threshold meets budget"}
    return best[1], best[2]


def frame_report(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    report = binary_metrics(y, scores, threshold)
    matrix = np.asarray(report["confusion_matrix"], dtype=np.int64)
    tn, fp = int(matrix[0, 0]), int(matrix[0, 1])
    fn, tp = int(matrix[1, 0]), int(matrix[1, 1])
    f1_negative = 2 * tn / max(2 * tn + fp + fn, 1)
    return {
        "accuracy": float(report["accuracy"]),
        "macro_f1": 0.5 * (float(report["f1"]) + f1_negative),
        "precision": float(report["precision"]),
        "recall": float(report["recall"]),
        "fpr": float(fp / max(fp + tn, 1)),
        "auc": float(auroc(y, scores)),
        "ap": float(average_precision(y, scores)),
    }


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


def sustained_mask(prediction: np.ndarray, min_frames: int) -> np.ndarray:
    mask = np.zeros(len(prediction), dtype=bool)
    for start, end in runs(prediction):
        if end - start + 1 >= min_frames:
            mask[start:end + 1] = True
    return mask


def event_report(rows: list[dict], scores: np.ndarray, threshold: float) -> dict:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["session"]].append(index)

    events = detected = within = coverage = episodes = false_alarms = 0
    lags: list[float] = []
    alert_seconds = 0.0
    for indices in groups.values():
        indices.sort(key=lambda i: int(rows[i]["frame_index"]))
        times = np.asarray([float(rows[i]["timestamp"]) for i in indices])
        truth = np.asarray([int(rows[i]["y_distracted"]) == 1 for i in indices])
        pred = sustained_mask(np.asarray(scores[indices]) >= threshold,
                              EVENT_MIN_PRED_FRAMES)
        alert_seconds += float((~truth).sum()) / SAMPLE_FPS
        for start, end in runs(truth):
            if times[end] - times[start] < EVENT_MIN_EVENT_SECONDS:
                continue
            events += 1
            inside = pred[start:end + 1]
            if inside.any():
                detected += 1
                first = start + int(np.argmax(inside))
                lags.append(float(times[first] - times[start]))
                if times[first] <= times[start] + 1.0:
                    within += 1
                if inside.mean() >= 0.5:
                    coverage += 1
        for start, end in runs(~truth):
            if times[end] - times[start] < EVENT_MIN_EVENT_SECONDS:
                continue
            episodes += 1
            false_alarms += int(pred[start:end + 1].any())

    return {
        "events": events,
        "detected": detected,
        "event_recall": detected / max(events, 1),
        "within_1s": within / max(events, 1),
        "coverage_50": coverage / max(events, 1),
        "episodes": episodes,
        "false_alarms": false_alarms,
        "false_alarm_rate": false_alarms / max(episodes, 1),
        "false_alarms_per_min": false_alarms / max(alert_seconds / 60.0, 1e-9),
        "median_lag": float(np.median(lags)) if lags else float("nan"),
    }


def mean_sd(values: list[float]) -> tuple[float, float]:
    clean = [value for value in values if math.isfinite(value)]
    if not clean:
        return float("nan"), float("nan")
    if len(clean) == 1:
        return clean[0], 0.0
    return float(stats.mean(clean)), float(stats.stdev(clean))


# ---------------------------------------------------------------------------
# main


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    variant_names = [name.strip() for name in args.variants.split(",") if name.strip()]
    unknown = [name for name in variant_names if name not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variants: {unknown}")

    all_views = tuple(sorted({view for name in variant_names
                              for view in VARIANTS[name]["views"]}))
    print(f"views: {all_views}")
    rows, blocks = load_rows_and_features(all_views)
    blocks = l2_normalize_blocks(blocks)
    indices = {view: all_views.index(view) for view in all_views}
    print(f"distraction rows: {len(rows)} (positive rate "
          f"{np.mean([row['y_distracted'] for row in rows]):.3f})")

    aux_targets, aux_masks = load_aux(rows)

    # cache (views, temporal) matrices only for the variants requested
    matrix_cache: dict[tuple[tuple[str, ...], int], np.ndarray] = {}
    for name in variant_names:
        config = VARIANTS[name]
        key = (tuple(config["views"]), int(config["temporal"]))
        if key in matrix_cache:
            continue
        base = build_base([blocks[indices[view]] for view in key[0]])
        matrix = build_temporal(base, rows, key[1])
        matrix_cache[key] = matrix
        print(f"matrix {key}: {matrix.shape}")

    fold_doc = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    folds = fold_doc["folds"]
    all_drivers = list(fold_doc["drivers"])
    fold_numbers = [args.fold] if args.fold else list(FOLDS)

    prediction_rows: list[dict] = []
    summary_rows: list[dict] = []
    training: dict = {"variants": {}, "args": vars(args) | {"out": str(args.out)}}

    for name in variant_names:
        config = VARIANTS[name]
        views = tuple(config["views"])
        matrix = matrix_cache[(views, int(config["temporal"]))]
        y = np.asarray([int(row["y_distracted"]) for row in rows], dtype=np.int64)
        print(f"\n=== {name} | views={views} temporal={config['temporal']} "
              f"hidden={args.hidden if config['hidden'] else 0} "
              f"multitask={config['multitask']} ===")
        training["variants"][name] = {"config": {key: list(value) if isinstance(value, tuple)
                                                 else value
                                                 for key, value in config.items()},
                                      "folds": {}}

        fold_results = []
        for fold in fold_numbers:
            info = folds[str(fold)]
            train_drivers = set(all_drivers) - set(info["test_drivers"]) - set(info["inner_val_drivers"])
            train_idx = np.array([i for i, row in enumerate(rows) if row["driver"] in train_drivers])
            inner_idx = np.array([i for i, row in enumerate(rows)
                                  if row["driver"] in info["inner_val_drivers"]])
            test_idx = np.array([i for i, row in enumerate(rows)
                                 if row["driver"] in info["test_drivers"]])

            train_x = torch.from_numpy(matrix[train_idx].astype(np.float32, copy=False))
            inner_x = torch.from_numpy(matrix[inner_idx].astype(np.float32, copy=False))
            test_x = torch.from_numpy(matrix[test_idx].astype(np.float32, copy=False))
            train_y = torch.from_numpy(y[train_idx])
            inner_y = y[inner_idx]

            if config["multitask"]:
                model = MultiTaskMLP(matrix.shape[1], args.hidden, args.dropout)
            else:
                hidden = args.hidden if config["hidden"] else 0
                model = MLP(matrix.shape[1], hidden, args.dropout)

            model, model_info = train_model(
                model, train_x, train_y, inner_x, inner_y,
                torch.from_numpy(aux_targets[train_idx]),
                torch.from_numpy(aux_masks[train_idx]),
                args, device, bool(config["multitask"]), fold,
            )

            inner_rows = [rows[i] for i in inner_idx]
            test_rows = [rows[i] for i in test_idx]
            inner_raw = predict_scores(model, inner_x, device)
            test_raw = predict_scores(model, test_x, device)
            inner_smooth = smooth_by_session(inner_rows, inner_raw, WINDOW)
            test_smooth = smooth_by_session(test_rows, test_raw, WINDOW)
            inner_truth = np.asarray([row["y_distracted"] for row in inner_rows], dtype=np.int64)
            test_truth = np.asarray([row["y_distracted"] for row in test_rows], dtype=np.int64)

            threshold_f1, _ = choose_threshold(inner_truth, inner_smooth)
            threshold_fpr05, _ = choose_threshold(inner_truth, inner_smooth, 0.05)
            threshold_fpr10, _ = choose_threshold(inner_truth, inner_smooth, 0.10)
            thresholds = {
                "fixed_0.5": 0.5,
                "inner_f1": threshold_f1,
                "inner_fpr05": threshold_fpr05,
                "inner_fpr10": threshold_fpr10,
            }

            result = {
                "variant": name,
                "fold": fold,
                "thresholds": thresholds,
                "frame": {},
                "event": {},
                "model": model_info,
            }
            for operating_point in OPERATING_POINTS:
                cut = thresholds[operating_point]
                result["frame"][operating_point] = frame_report(test_truth, test_smooth, cut)
                result["event"][operating_point] = event_report(test_rows, test_smooth, cut)
                summary_rows.append({
                    "variant": name,
                    "fold": fold,
                    "operating_point": operating_point,
                    "threshold": cut,
                    "frame_accuracy": result["frame"][operating_point]["accuracy"],
                    "frame_macro_f1": result["frame"][operating_point]["macro_f1"],
                    "frame_precision": result["frame"][operating_point]["precision"],
                    "frame_recall": result["frame"][operating_point]["recall"],
                    "frame_fpr": result["frame"][operating_point]["fpr"],
                    "frame_auc": result["frame"][operating_point]["auc"],
                    "frame_ap": result["frame"][operating_point]["ap"],
                    "event_recall": result["event"][operating_point]["event_recall"],
                    "event_within_1s": result["event"][operating_point]["within_1s"],
                    "event_coverage_50": result["event"][operating_point]["coverage_50"],
                    "event_false_alarm_rate": result["event"][operating_point]["false_alarm_rate"],
                    "event_false_alarms_per_min": result["event"][operating_point]["false_alarms_per_min"],
                    "event_median_lag": result["event"][operating_point]["median_lag"],
                })

            fold_results.append(result)
            training["variants"][name]["folds"][str(fold)] = {
                "train_drivers": sorted(train_drivers),
                "inner_val_drivers": list(info["inner_val_drivers"]),
                "test_drivers": list(info["test_drivers"]),
                "rows": {"train": len(train_idx), "inner": len(inner_idx),
                         "test": len(test_idx)},
                "model": model_info,
                "thresholds": thresholds,
            }
            print(f"  fold {fold}: thr f1={threshold_f1:.2f} "
                  f"fpr05={threshold_fpr05:.2f} fpr10={threshold_fpr10:.2f} | "
                  f"frame F1@fpr05={result['frame']['inner_fpr05']['macro_f1']:.3f} "
                  f"recall={result['frame']['inner_fpr05']['recall']:.3f} "
                  f"FPR={result['frame']['inner_fpr05']['fpr']:.3f} | "
                  f"event rec={result['event']['inner_fpr05']['event_recall']:.3f} "
                  f"FA={result['event']['inner_fpr05']['false_alarm_rate']:.3f}",
                  flush=True)

            for split, split_rows, raw, smooth in (
                ("inner", inner_rows, inner_raw, inner_smooth),
                ("test", test_rows, test_raw, test_smooth),
            ):
                for position, row in enumerate(split_rows):
                    prediction_rows.append({
                        "variant": name,
                        "seed": args.seed,
                        "fold": fold,
                        "driver": row["driver"],
                        "session": row["session"],
                        "frame_index": row["frame_index"],
                        "timestamp": row["timestamp"],
                        "split": split,
                        "y_distracted": row["y_distracted"],
                        "p_raw": round(float(raw[position]), 6),
                        "p_smooth": round(float(smooth[position]), 6),
                        "threshold_inner_f1": round(float(threshold_f1), 4),
                        "threshold_inner_fpr05": round(float(threshold_fpr05), 4),
                        "threshold_inner_fpr10": round(float(threshold_fpr10), 4),
                    })

        training["variants"][name]["results"] = fold_results

    # summary.csv: per fold
    summary_path = args.out / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    predictions_path = args.out / "predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(prediction_rows)

    (args.out / "training.json").write_text(
        json.dumps(training, indent=2, default=float), encoding="utf-8")

    # summary.md: per-variant mean +/- SD across folds, plus pooled event counts
    lines = [
        "# Frozen-feature distraction improvements (3 fps)",
        "",
        "No backbone fine-tuning and no EAR/MAR. Driver-disjoint 5-fold CV; "
        "thresholds selected on inner drivers only.",
        "",
        f"Event rule: predicted >= {EVENT_MIN_PRED_FRAMES} frames "
        f"({EVENT_MIN_PRED_FRAMES / SAMPLE_FPS:.2f} s); truth >= "
        f"{EVENT_MIN_EVENT_SECONDS:.1f} s. Values are mean +/- sample SD across folds.",
        "",
        "## Frame level",
        "",
        "| Variant | Operating point | Threshold | Macro-F1 | Recall | FPR | AUC | AP |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in variant_names:
        for operating_point in OPERATING_POINTS:
            subset = [row for row in summary_rows
                      if row["variant"] == name and row["operating_point"] == operating_point]
            if not subset:
                continue
            def pair(key):
                mean, sd = mean_sd([float(row[key]) for row in subset])
                return f"{mean:.3f} +/- {sd:.3f}"
            lines.append(
                f"| {name} | {operating_point} | "
                f"{stats.mean([float(row['threshold']) for row in subset]):.2f} | "
                f"{pair('frame_macro_f1')} | {pair('frame_recall')} | "
                f"{pair('frame_fpr')} | {pair('frame_auc')} | {pair('frame_ap')} |")

    lines += [
        "",
        "## Event level",
        "",
        "| Variant | Operating point | Recall | Within 1 s | Coverage >=50% | FA rate | FA/min | Median lag (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in variant_names:
        for operating_point in OPERATING_POINTS:
            subset = [row for row in summary_rows
                      if row["variant"] == name and row["operating_point"] == operating_point]
            if not subset:
                continue
            def pair(key):
                mean, sd = mean_sd([float(row[key]) for row in subset])
                return f"{mean:.3f} +/- {sd:.3f}"
            lines.append(
                f"| {name} | {operating_point} | {pair('event_recall')} | "
                f"{pair('event_within_1s')} | {pair('event_coverage_50')} | "
                f"{pair('event_false_alarm_rate')} | "
                f"{pair('event_false_alarms_per_min')} | {pair('event_median_lag')} |")

    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
