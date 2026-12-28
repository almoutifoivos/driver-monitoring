"""Distraction diagnosis: train the frozen-feature target/capacity probes.

Implements stages E1 (target ablation) and E3a (nonlinear head) of
``C:\\Users\\almou\\.opencode\\plan\\distraction_capacity_calibration_plan.md``.

The training protocol is the existing driver-disjoint 5-fold split, frozen
``face224`` features and the scoped observable-only evaluation.  Unlike
``distraction_improve.py`` this script can train on ``y_observable`` and mask
unobservable-only positive frames out of the loss, which is the target ablation
(B2).  It also retrains the full-label linear baseline with the same code and
early-stopping metric (B1), so the target comparison is paired and fair.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_diagnosis.py --variants B1_linear_full,B2_linear_obs,B3_mlp_obs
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

from distraction_improve import MLP, WINDOW
from distraction_observable_eval import frame_metrics, scoped_event_metrics
from distraction_scoped_threshold_eval import (
    OPERATING_POINTS,
    evaluate,
    global_inner,
    select_thresholds,
)
from wfml_config import FOLDS_PATH, RESULTS_DIR, SAMPLE_FPS
from wfml_data import load_dense_features, load_manifest
from wfml_metrics import auroc, smooth_by_session

OUT_DIR = RESULTS_DIR / "distraction_diagnosis"
AUX_PATH = RESULTS_DIR / "distraction_improve" / "aux_labels.csv"

VARIANTS = {
    "B1_linear_full": dict(target="full", hidden=0),
    "B2_linear_obs": dict(target="observable", hidden=0),
    "B3_mlp_obs": dict(target="observable", hidden=128),
}

PREDICTION_FIELDS = [
    "model", "target", "fold", "driver", "session", "frame_index", "timestamp",
    "split", "y_distracted", "y_observable", "m_scorable", "y_unobservable",
    "y_action", "y_gaze", "p_raw", "p_smooth", "threshold_inner_f1",
    "threshold_inner_fpr05", "threshold_inner_fpr10",
]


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


def load_dataset() -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray,
                            np.ndarray, np.ndarray, np.ndarray]:
    """Return rows, normalised features, full/observable targets and masks."""
    manifest = load_manifest()
    features, has_row = load_dense_features("face224", len(manifest))
    aux = load_aux()

    keep = np.array([
        bool(row["m_distracted"]) and bool(has_row[i])
        for i, row in enumerate(manifest)
    ])
    index = np.where(keep)[0]
    rows = [manifest[i] for i in index]
    x = features[index].astype(np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norm, 1e-6)

    y_full = np.zeros(len(rows), dtype=np.int64)
    y_obs = np.zeros(len(rows), dtype=np.int64)
    m_scorable = np.zeros(len(rows), dtype=np.int64)
    y_unobs = np.zeros(len(rows), dtype=np.int64)
    y_action = np.zeros(len(rows), dtype=np.int64)
    y_gaze = np.zeros(len(rows), dtype=np.int64)
    missing_aux = 0
    for i, row in enumerate(rows):
        values = aux.get((row["session"], int(row["frame_index"])))
        if values is None:
            missing_aux += 1
            # Keep the full label but treat the row as unscorable.
            m_scorable[i] = int(row["y_distracted"] == 0)
            continue
        y_full[i] = int(row["y_distracted"])
        y_obs[i] = values["y_observable"]
        m_scorable[i] = values["m_scorable"]
        y_unobs[i] = values["y_unobservable"]
        y_action[i] = values["y_action"]
        y_gaze[i] = values["y_gaze"]

    print(f"rows: {len(rows)} | full positives: {y_full.sum()} | "
          f"observable positives: {y_obs.sum()} | scorable: {m_scorable.sum()} | "
          f"missing aux: {missing_aux}")
    return rows, x, y_full, y_obs, m_scorable, y_unobs, y_action, y_gaze


def fold_indices(rows: list[dict], fold_doc: dict, fold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    info = fold_doc["folds"][str(fold)]
    all_drivers = set(fold_doc["drivers"])
    train_drivers = all_drivers - set(info["test_drivers"]) - set(info["inner_val_drivers"])
    train_idx = np.array([i for i, row in enumerate(rows)
                          if row["driver"] in train_drivers])
    inner_idx = np.array([i for i, row in enumerate(rows)
                          if row["driver"] in info["inner_val_drivers"]])
    test_idx = np.array([i for i, row in enumerate(rows)
                         if row["driver"] in info["test_drivers"]])
    return train_idx, inner_idx, test_idx


def class_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels.astype(np.int64), minlength=2).astype(np.float64)
    weights = counts.sum() / np.maximum(counts, 1.0) / 2.0
    if weights.mean() > 0:
        weights = weights / weights.mean()
    return weights.astype(np.float32)


def predict(model: nn.Module, x: torch.Tensor, device: torch.device,
            batch_size: int = 4096) -> np.ndarray:
    model.eval()
    output = np.empty(len(x), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            block = x[start:start + batch_size].to(device)
            logits = model(block)
            output[start:start + len(block)] = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    return output


def train_model(
    x: np.ndarray,
    y_target: np.ndarray,
    loss_mask: np.ndarray,
    rows: list[dict],
    fold_doc: dict,
    fold: int,
    hidden: int,
    args: argparse.Namespace,
    device: torch.device,
    train_drivers_override: set[str] | None = None,
    train_indices_override: np.ndarray | None = None,
) -> tuple[nn.Module, dict, list[dict]]:
    train_idx, inner_idx, _ = fold_indices(rows, fold_doc, fold)
    if train_indices_override is not None:
        train_idx = np.asarray(train_indices_override, dtype=np.int64)
    if train_drivers_override is not None:
        train_idx = np.array([i for i in train_idx
                              if rows[i]["driver"] in train_drivers_override])
    train_idx = train_idx[loss_mask[train_idx] == 1]
    # Early stopping uses the strict scoped inner frames: scorable and without
    # any unobservable-only cue.  y_full equals y_observable there.
    inner_mask = (m_scorable_global[inner_idx] == 1) & (y_unobs_global[inner_idx] == 0)
    inner_idx = inner_idx[inner_mask]
    if len(train_idx) == 0 or len(inner_idx) == 0:
        raise SystemExit(f"empty split in fold {fold}")

    model = MLP(x.shape[1], hidden, args.dropout).to(device)
    train_x = torch.from_numpy(x[train_idx])
    train_y = torch.from_numpy(y_target[train_idx])
    inner_x = torch.from_numpy(x[inner_idx])
    inner_y = y_full_global[inner_idx]
    weights = torch.tensor(class_weights(y_target[train_idx]), dtype=torch.float32,
                           device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed + fold)

    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    stale = 0
    history: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_x), generator=generator)
        total_loss = 0.0
        for start in range(0, len(train_x), args.batch_size):
            batch = order[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_x[batch].to(device))
            loss = criterion(logits, train_y[batch].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch)
        inner_scores = predict(model, inner_x, device)
        auc = float(auroc(inner_y, inner_scores))
        history.append({"epoch": epoch, "loss": total_loss / max(len(train_x), 1),
                        "inner_auc": auc})
        print(f"  fold {fold} epoch {epoch:02d}/{args.epochs:02d} "
              f"loss {total_loss / max(len(train_x), 1):.4f} inner AUC {auc:.4f}",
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
    info = {"best_epoch": best_epoch, "inner_auc": best_auc,
            "epochs_run": len(history), "train_rows": int(len(train_idx)),
            "inner_rows": int(len(inner_idx)), "history": history}
    return model, info, history


# These globals are set in main() so train_model can stay compact.
m_scorable_global: np.ndarray
y_unobs_global: np.ndarray
y_full_global: np.ndarray


def records_from_scores(
    rows: list[dict], indices: np.ndarray, scores_raw: np.ndarray,
    split: str, model_name: str, target: str, fold: int,
) -> list[dict]:
    selected = [rows[i] for i in indices]
    smooth = smooth_by_session(selected, scores_raw, WINDOW)
    output = []
    for position, i in enumerate(indices):
        row = rows[i]
        output.append({
            "model": model_name,
            "target": target,
            "fold": fold,
            "driver": row["driver"],
            "session": row["session"],
            "frame_index": int(row["frame_index"]),
            "timestamp": float(row["timestamp"]),
            "split": split,
            "y_distracted": int(row["y_distracted"]),
            "y_observable": int(y_obs_global[i]),
            "m_scorable": int(m_scorable_global[i]),
            "y_unobservable": int(y_unobs_global[i]),
            "y_action": int(y_action_global[i]),
            "y_gaze": int(y_gaze_global[i]),
            "p_raw": float(scores_raw[position]),
            "p_smooth": float(smooth[position]),
        })
    return output


y_obs_global: np.ndarray
y_action_global: np.ndarray
y_gaze_global: np.ndarray


def run_variant(name: str, config: dict, rows: list[dict], x: np.ndarray,
                fold_doc: dict, args: argparse.Namespace, device: torch.device):
    target = config["target"]
    target_y = y_full_global if target == "full" else y_obs_global
    loss_mask = np.ones(len(rows), dtype=np.int64) if target == "full" else m_scorable_global

    inner_records: dict[int, list[dict]] = {}
    test_records: list[dict] = []
    training: dict = {"config": config, "folds": {}}
    for fold in args.folds:
        print(f"\n=== {name} fold {fold} target={target} hidden={config['hidden']} ===")
        model, info, _ = train_model(
            x, target_y, loss_mask, rows, fold_doc, fold,
            int(config["hidden"]), args, device,
        )
        train_idx, inner_idx, test_idx = fold_indices(rows, fold_doc, fold)
        inner_raw = predict(model, torch.from_numpy(x[inner_idx]), device)
        test_raw = predict(model, torch.from_numpy(x[test_idx]), device)
        inner_part = records_from_scores(
            rows, inner_idx, inner_raw, "inner", name, target, fold)
        test_part = records_from_scores(
            rows, test_idx, test_raw, "test", name, target, fold)
        inner_records[fold] = inner_part
        test_records.extend(test_part)
        training["folds"][str(fold)] = info
        print(f"  fold {fold}: best epoch {info['best_epoch']} "
              f"inner AUC {info['inner_auc']:.4f} | "
              f"inner rows {info['inner_rows']} train rows {info['train_rows']}")

    scorable = {
        (row["session"], int(row["frame_index"])): (
            int(m_scorable_global[i]), int(y_unobs_global[i]))
        for i, row in enumerate(rows)
    }
    per_fold = {fold: select_thresholds(inner, scorable)
                for fold, inner in inner_records.items()}
    global_thresholds = select_thresholds(global_inner(inner_records), scorable)
    thresholds = {"per_fold": per_fold, "global": global_thresholds}

    summary: list[dict] = []
    for fold in sorted(per_fold):
        fold_test = [row for row in test_records if row["fold"] == fold]
        summary += evaluate(fold_test, scorable, per_fold[fold], "per_fold", name)
    summary += evaluate(test_records, scorable, global_thresholds, "global", name)

    # Attach the selected thresholds to every prediction row.
    for row in inner_records.values():
        for record in row:
            fold = record["fold"]
            record["threshold_inner_f1"] = per_fold[fold]["scoped_f1"]
            record["threshold_inner_fpr05"] = per_fold[fold]["scoped_fpr05"]
            record["threshold_inner_fpr10"] = per_fold[fold]["scoped_fpr10"]
    for record in test_records:
        fold = record["fold"]
        record["threshold_inner_f1"] = per_fold[fold]["scoped_f1"]
        record["threshold_inner_fpr05"] = per_fold[fold]["scoped_fpr05"]
        record["threshold_inner_fpr10"] = per_fold[fold]["scoped_fpr10"]

    predictions = [record for fold in sorted(inner_records)
                   for record in inner_records[fold]] + test_records
    return predictions, summary, thresholds, training


def main() -> None:
    global m_scorable_global, y_unobs_global, y_full_global
    global y_obs_global, y_action_global, y_gaze_global

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", type=str, default=",".join(VARIANTS))
    parser.add_argument("--folds", type=str, default="1,2,3,4,5")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.folds = [int(value) for value in args.folds.split(",") if value.strip()]

    rows, x, y_full, y_obs, m_scorable, y_unobs, y_action, y_gaze = load_dataset()
    y_full_global = y_full
    y_obs_global = y_obs
    m_scorable_global = m_scorable
    y_unobs_global = y_unobs
    y_action_global = y_action
    y_gaze_global = y_gaze

    fold_doc = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    names = [name.strip() for name in args.variants.split(",") if name.strip()]
    unknown = [name for name in names if name not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variants: {unknown}")

    all_predictions: list[dict] = []
    all_summary: list[dict] = []
    all_thresholds: dict = {}
    all_training: dict = {}
    for name in names:
        predictions, summary, thresholds, training = run_variant(
            name, VARIANTS[name], rows, x, fold_doc, args, device)
        all_predictions.extend(predictions)
        all_summary.extend(summary)
        all_thresholds[name] = thresholds
        all_training[name] = training

    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_predictions)
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_summary[0].keys()))
        writer.writeheader()
        writer.writerows(all_summary)
    (args.out / "thresholds.json").write_text(
        json.dumps(all_thresholds, indent=2, default=float), encoding="utf-8")
    (args.out / "training.json").write_text(
        json.dumps(all_training, indent=2, default=float), encoding="utf-8")

    lines = [
        "# Distraction diagnosis: target and capacity probes",
        "",
        "Frozen `face224` features, driver-disjoint 5-fold CV. `B1_linear_full` "
        "is a reproduction of the existing full-label linear baseline with the "
        "same scoped early-stopping metric. `B2_linear_obs` trains on "
        "`y_observable` with unobservable-only positives masked out of the loss. "
        "`B3_mlp_obs` is the same target with one 128-unit hidden layer.",
        "",
        "Thresholds are selected on inner drivers against the scoped observable "
        "target. `global` pools one fold per driver; `per_fold` uses each fold's "
        "inner drivers. No outer-test labels are used for selection.",
        "",
        "| Model | Threshold scope | Operating point | Threshold | Frame macro-F1 | Frame recall | Frame FPR | Event recall | Within 1 s | FA rate | Scored events | All events |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    pairs = []
    for row in all_summary:
        key = (row["model"], row["threshold_scope"])
        if key not in pairs:
            pairs.append(key)
    for model, threshold_scope in pairs:
        for operating_point in OPERATING_POINTS:
            subset = [row for row in all_summary
                      if row["model"] == model and row["threshold_scope"] == threshold_scope
                      and row["operating_point"] == operating_point]
            if not subset:
                continue
            def pair(key: str) -> str:
                clean = [float(row[key]) for row in subset
                         if math.isfinite(float(row[key]))]
                if not clean:
                    return "nan"
                mean = stats.mean(clean)
                sd = stats.stdev(clean) if len(clean) > 1 else 0.0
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
    (args.out / "train_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
