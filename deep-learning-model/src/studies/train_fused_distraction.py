"""Train a regularized fused-feature distraction head on cached CNN features.

This does NOT fine-tune the backbone. It trains a small head (linear or shallow
MLP) on the frozen ``face224`` / ``whole448`` / ``driver448`` features with the
same driver-disjoint folds used everywhere else. Inner-validation drivers are
held out from training and used only for early stopping.

Outputs
-------
``experiments/whole_frame_multilabel/checkpoints/fused_distraction/fold_k.pt``
``experiments/whole_frame_multilabel/results/fused_distraction/predictions.csv``
``experiments/whole_frame_multilabel/results/fused_distraction/summary.md``
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import math
import statistics as stats
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from wfml_config import CHECKPOINT_DIR, FEATURES_DIR, FOLDS_PATH
from wfml_data import load_dense_features, load_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
OUT_DIR = RESULTS / "fused_distraction"
CKPT_DIR = CHECKPOINT_DIR / "fused_distraction"
FOLDS = (1, 2, 3, 4, 5)
PREDICTION_FIELDS = [
    "arm", "fold", "driver", "session", "frame_index", "timestamp", "task",
    "y_distracted", "m_distracted", "split", "p_distracted",
]


def auroc(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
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
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="mergesort")
    truth = y[order]
    tp = np.cumsum(truth)
    precision = tp / np.arange(1, len(truth) + 1)
    return float((precision * truth).sum() / max(truth.sum(), 1))


class Head(nn.Module):
    def __init__(self, feature_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        if hidden <= 0:
            self.net = nn.Linear(feature_dim, 2)
        else:
            self.net = nn.Sequential(
                nn.Linear(feature_dim, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 2),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def predict(model: nn.Module, features: np.ndarray, device: torch.device,
            batch_size: int = 4096) -> np.ndarray:
    model.eval()
    out = np.empty(len(features), dtype=np.float64)
    for start in range(0, len(features), batch_size):
        block = torch.from_numpy(features[start:start + batch_size]).to(device)
        logits = model(block)
        out[start:start + len(block)] = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    return out


def pose_temporal_features(dense: np.ndarray, rows: list[dict]) -> np.ndarray:
    """Causal pose dynamics per session: baseline deviation, velocity, rolling std."""
    n_rows = len(rows)
    output = np.zeros((n_rows, 10), dtype=np.float32)
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["session"], []).append(index)
    for indices in groups.values():
        indices.sort(key=lambda i: int(rows[i]["frame_index"]))
        for column, offset in ((16, 0), (17, 1), (18, 2)):
            values = dense[indices, column].astype(np.float64)
            count = 0
            baseline = 0.0
            for position, index in enumerate(indices):
                value = float(values[position])
                if count == 0:
                    baseline = value
                deviation = value - baseline
                baseline = (baseline * count + value) / (count + 1)
                count += 1
                output[index, offset] = deviation
                output[index, 3 + offset] = 0.0 if position == 0 else value - float(values[position - 1])
        for column, slots in ((16, (6, 8)), (17, (7, 9))):
            values = dense[indices, column].astype(np.float64)
            for position, index in enumerate(indices):
                for window, slot in ((3, slots[0]), (10, slots[1])):
                    start = max(0, position - window + 1)
                    output[index, slot] = float(values[start:position + 1].std())
    return output


def load_features(views: list[str], extras: list[str]) -> tuple[np.ndarray, np.ndarray, list[dict], list[tuple[int, int, str]]]:
    rows = load_manifest()
    matrices = []
    has = None
    for view in views:
        features, has_view = load_dense_features(view, len(rows))
        matrices.append(features)
        has = has_view if has is None else (has & has_view)
        print(f"loaded {view}: {features.shape}")

    extra_blocks = []
    if "pose" in extras:
        feature_path = FEATURES_DIR / "pose_features.npy"
        index_path = FEATURES_DIR / "pose_indices.npy"
        if not feature_path.is_file() or not index_path.is_file():
            raise SystemExit(f"missing pose features in {FEATURES_DIR}; run extract_pose_features.py")
        sparse = np.load(feature_path)
        indices = np.load(index_path)
        dense = np.zeros((len(rows), sparse.shape[1]), dtype=np.float32)
        dense[indices] = sparse.astype(np.float32)
        has_pose = np.zeros(len(rows), dtype=np.float32)
        has_pose[indices] = 1.0
        dynamics = pose_temporal_features(dense, rows)
        extra_blocks.append((np.column_stack([dense, dynamics, has_pose]), "pose"))
        print(f"loaded pose: {dense.shape} + dynamics {dynamics.shape} found={len(indices)}")
    if "meta" in extras:
        values = []
        for row in rows:
            try:
                ear = float(row["ear"])
            except (TypeError, ValueError):
                ear = 0.0
            if not math.isfinite(ear):
                ear = 0.0
            try:
                mar = float(row["mar"])
            except (TypeError, ValueError):
                mar = 0.0
            if not math.isfinite(mar):
                mar = 0.0
            values.append([ear, mar, float(bool(row["glasses"]))])
        extra_blocks.append((np.asarray(values, dtype=np.float32), "meta"))
        print(f"loaded meta: (ear, mar, glasses) {len(values)}")

    blocks: list[tuple[int, int, str]] = []
    offset = 0
    for features in matrices:
        blocks.append((offset, offset + features.shape[1], "cnn"))
        offset += features.shape[1]
    for block, _ in extra_blocks:
        blocks.append((offset, offset + block.shape[1], "extra"))
        offset += block.shape[1]
    all_features = [features for features in matrices] + [block for block, _ in extra_blocks]
    return np.concatenate(all_features, axis=1), has, rows, blocks


def normalize_features(x: np.ndarray, train_idx: np.ndarray, mode: str,
                       blocks: list[tuple[int, int, str]]) -> np.ndarray:
    if mode == "none":
        return x
    if mode == "l2_whole":
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.maximum(norm, 1e-6)
    if mode == "l2":
        output = x.astype(np.float32, copy=True)
        for start, end, kind in blocks:
            block = output[:, start:end]
            if kind == "extra":
                mu = block[train_idx].mean(axis=0)
                sd = block[train_idx].std(axis=0) + 1e-6
                block = np.clip((block - mu) / sd, -8.0, 8.0)
            norm = np.linalg.norm(block, axis=1, keepdims=True)
            output[:, start:end] = block / np.maximum(norm, 1e-6)
        return output
    if mode == "standard":
        mu = x[train_idx].mean(axis=0)
        sd = x[train_idx].std(axis=0) + 1e-6
        return np.clip((x - mu) / sd, -8.0, 8.0)
    raise SystemExit(f"unknown normalize mode: {mode}")


def train_fold(
    x: np.ndarray, y: np.ndarray, rows: list[dict], fold: int, fold_info: dict,
    all_drivers: list[str], args: argparse.Namespace, device: torch.device,
    blocks: list[tuple[int, int, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    train_drivers = sorted(set(all_drivers) - set(fold_info["test_drivers"])
                           - set(fold_info["inner_val_drivers"]))
    train_idx = np.array([i for i, row in enumerate(rows) if row["driver"] in train_drivers])
    inner_idx = np.array([i for i, row in enumerate(rows)
                          if row["driver"] in fold_info["inner_val_drivers"]])
    test_idx = np.array([i for i, row in enumerate(rows)
                         if row["driver"] in fold_info["test_drivers"]])
    if not len(train_idx) or not len(inner_idx) or not len(test_idx):
        raise SystemExit(f"fold {fold}: empty split")

    x = normalize_features(x, train_idx, args.normalize, blocks)
    train_x = torch.from_numpy(x[train_idx].astype(np.float32, copy=False))
    train_y = torch.from_numpy(y[train_idx].astype(np.int64))
    inner_x = torch.from_numpy(x[inner_idx].astype(np.float32, copy=False))
    inner_y = y[inner_idx]
    test_x = torch.from_numpy(x[test_idx].astype(np.float32, copy=False))
    test_y = y[test_idx]

    model = Head(x.shape[1], args.hidden, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(42 + fold)
    best_auc = -1.0
    best_state = None
    best_epoch = 0
    stale = 0
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(train_x), generator=generator)
        total = 0.0
        for start in range(0, len(train_x), args.batch_size):
            batch = order[start:start + args.batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(train_x[batch]), train_y[batch])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        with torch.no_grad():
            inner_scores = torch.softmax(model(inner_x), dim=1)[:, 1].numpy()
        auc = auroc(inner_y, inner_scores)
        if auc > best_auc + 1e-5:
            best_auc = auc
            best_state = {key: value.detach().clone()
                          for key, value in model.state_dict().items()}
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f"  fold {fold} epoch {epoch:02d} loss {total / len(train_x):.4f} "
                  f"inner AUC {auc:.4f} best {best_auc:.4f}")
        if stale >= args.patience:
            break

    model.load_state_dict(best_state)
    inner_scores = predict(model, x[inner_idx], device)
    test_scores = predict(model, x[test_idx], device)
    info = {
        "fold": fold,
        "train_drivers": train_drivers,
        "inner_val_drivers": list(fold_info["inner_val_drivers"]),
        "test_drivers": list(fold_info["test_drivers"]),
        "rows": {"train": len(train_idx), "inner": len(inner_idx), "test": len(test_idx)},
        "best_epoch": best_epoch,
        "inner_auc": float(auroc(inner_y, inner_scores)),
        "inner_ap": float(average_precision(inner_y, inner_scores)),
        "test_auc": float(auroc(test_y, test_scores)),
        "test_ap": float(average_precision(test_y, test_scores)),
        "epochs_run": epoch + 1,
    }
    print(f"  fold {fold}: inner AUC {info['inner_auc']:.4f} "
          f"test AUC {info['test_auc']:.4f} AP {info['test_ap']:.4f}")
    return inner_idx, inner_scores, test_idx, test_scores, info, best_state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=str, default="face224,whole448,driver448")
    parser.add_argument("--extra", type=str, default="", help="Comma list: pose,meta")
    parser.add_argument("--hidden", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--normalize", choices=["standard", "l2", "l2_whole", "none"],
                        default="standard")
    parser.add_argument("--fold", type=int, default=0, help="Train one fold only (debug).")
    parser.add_argument("--tag", type=str, default="fused")
    parser.add_argument("--ckpt-tag", type=str, default="")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(0)
    views = [view.strip() for view in args.views.split(",") if view.strip()]
    extras = [item.strip() for item in args.extra.split(",") if item.strip()]
    ckpt_tag = args.ckpt_tag or args.tag
    ckpt_dir = CHECKPOINT_DIR / ckpt_tag
    fold_doc = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    folds = fold_doc["folds"]
    all_drivers = list(fold_doc["drivers"])

    features, has_row, manifest, blocks = load_features(views, extras)
    keep = np.array([
        bool(row["m_distracted"]) and bool(has_row[i])
        for i, row in enumerate(manifest)
    ])
    index = np.where(keep)[0]
    rows = [manifest[i] for i in index]
    x = features[index]
    y = np.array([int(row["y_distracted"]) for row in rows], dtype=np.int64)
    del features
    print(f"distraction rows: {len(rows)} (positive rate {y.mean():.3f})")

    args.out.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fold_numbers = [args.fold] if args.fold else list(FOLDS)
    records = []
    infos = []
    for fold in fold_numbers:
        inner_idx, inner_scores, test_idx, test_scores, info, best_state = train_fold(
            x, y, rows, fold, folds[str(fold)], all_drivers, args, device, blocks)
        infos.append(info)
        torch.save({
            "model_name": "fused_frozen_features",
            "views": views,
            "extras": extras,
            "feature_dim": int(x.shape[1]),
            "hidden": int(args.hidden),
            "dropout": float(args.dropout),
            "normalize": args.normalize,
            "blocks": blocks,
            "state_dict": best_state,
            "fold": fold,
            **info,
        }, ckpt_dir / f"fold_{fold}.pt")
        for split, split_idx, scores in (
            ("inner", inner_idx, inner_scores),
            ("test", test_idx, test_scores),
        ):
            for position, value in zip(split_idx, scores):
                row = rows[position]
                records.append({
                    "arm": args.tag, "fold": fold, "driver": row["driver"],
                    "session": row["session"], "frame_index": row["frame_index"],
                    "timestamp": row["timestamp"], "task": "distraction",
                    "y_distracted": row["y_distracted"],
                    "m_distracted": row["m_distracted"], "split": split,
                    "p_distracted": round(float(value), 6),
                })

    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerows(records)

    def mean_sd(key: str) -> str:
        values = [float(info[key]) for info in infos]
        spread = stats.stdev(values) if len(values) > 1 else 0.0
        return f"{stats.mean(values):.3f} \u00b1 {spread:.3f}"

    lines = [
        f"# Fused distraction head ({args.tag})",
        "",
        f"Views: `{', '.join(views)}`; extras: `{', '.join(extras) or 'none'}`; "
        f"hidden={args.hidden}; dropout={args.dropout}; "
        f"normalize={args.normalize}; weight_decay={args.weight_decay}.",
        "Pose extras include MediaPipe rotation/translation, face bbox, Euler angles "
        "and causal pose dynamics (baseline deviation, velocity, rolling std). "
        "Metadata extras are EAR, MAR and glasses.",
        "Backbone is frozen; only this head is trained. Inner drivers are held out "
        "from training and used for early stopping.",
        "",
        "| Metric | Inner | Outer test |",
        "|---|---:|---:|",
        f"| AUC | {mean_sd('inner_auc')} | {mean_sd('test_auc')} |",
        f"| AP | {mean_sd('inner_ap')} | {mean_sd('test_ap')} |",
        "",
        "| Fold | Best epoch | Inner AUC | Test AUC | Test AP |",
        "|---:|---:|---:|---:|---:|",
    ]
    for info in infos:
        lines.append(
            f"| {info['fold']} | {info['best_epoch']} | {info['inner_auc']:.3f} | "
            f"{info['test_auc']:.3f} | {info['test_ap']:.3f} |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
