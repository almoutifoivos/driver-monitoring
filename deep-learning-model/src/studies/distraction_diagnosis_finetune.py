"""E3b: fine-tune the last MobileNetV4 blocks on the observable target.

This is the decisive capacity probe from the diagnosis plan.  It uses raw
``face224`` crops, the frozen driver-disjoint folds, the observable target with
unobservable-only positives masked out, and the same scoped inner-threshold
protocol as the frozen-feature probes.

CPU-only fallback: the script accepts a row cap per fold.  The plan explicitly
allows a subset when no GPU is available, provided the limitation is reported
rather than silently skipped.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_diagnosis_finetune.py --folds 1,2,3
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
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import distraction_diagnosis as dd
from distraction_scoped_threshold_eval import evaluate, global_inner, select_thresholds
from wfml_config import (
    BACKBONE_LR,
    BATCH_SIZE,
    DROPOUT,
    FOLDS_PATH,
    HEAD_LR,
    RESULTS_DIR,
    SEED,
)
from wfml_data import ManifestImageDataset
from wfml_metrics import auroc
from wfml_model import (
    build_model,
    build_param_groups,
    keep_frozen_norm_layers_in_eval,
    unfreeze_last_blocks,
)

OUT_DIR = RESULTS_DIR / "distraction_diagnosis"
out_pred = OUT_DIR / "finetune_predictions.csv"
out_summary = OUT_DIR / "finetune_summary.csv"
out_md = OUT_DIR / "finetune_summary.md"
out_training = OUT_DIR / "finetune_training.json"


class CropDataset(Dataset):
    def __init__(self, rows: list[dict], labels: np.ndarray, transform=None):
        self.base = ManifestImageDataset(rows, "face224")
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image = self.base[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])


def stratified_sample(rows: list[dict], labels: np.ndarray, max_n: int,
                      seed: int) -> np.ndarray:
    if max_n <= 0 or max_n >= len(rows):
        return np.arange(len(rows))
    rng = np.random.default_rng(seed)
    by_driver: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_driver[row["driver"]].append(index)
    chosen: list[int] = []
    for driver, indices in by_driver.items():
        n_driver = min(len(indices),
                       max(1, int(round(max_n * len(indices) / len(rows)))))
        positives = [i for i in indices if labels[i] == 1]
        negatives = [i for i in indices if labels[i] == 0]
        n_pos = min(len(positives),
                    int(round(n_driver * len(positives) / max(len(indices), 1))))
        n_neg = min(len(negatives), n_driver - n_pos)
        n_pos = min(len(positives), n_driver - n_neg)
        if n_pos:
            chosen.extend(rng.choice(positives, size=n_pos, replace=False).tolist())
        if n_neg:
            chosen.extend(rng.choice(negatives, size=n_neg, replace=False).tolist())
    chosen = sorted(set(chosen))
    remaining = [i for i in range(len(rows)) if i not in set(chosen)]
    if len(chosen) < max_n and remaining:
        extra = min(max_n - len(chosen), len(remaining))
        chosen.extend(rng.choice(remaining, size=extra, replace=False).tolist())
    if len(chosen) > max_n:
        chosen = sorted(rng.choice(chosen, size=max_n, replace=False).tolist())
    return np.asarray(sorted(chosen), dtype=np.int64)


def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    output = []
    with torch.no_grad():
        for images, _ in loader:
            logits = model(images.to(device))
            output.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(output) if output else np.zeros(0, dtype=np.float64)


def evaluate_inner(model: nn.Module, loader: DataLoader, device: torch.device,
                   labels: np.ndarray) -> float:
    scores = predict_loader(model, loader, device)
    return float(auroc(labels, scores))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", type=str, default="1,2,3,4,5")
    parser.add_argument("--max-train", type=int, default=6000,
                        help="Cap on training rows per fold (0 = all).")
    parser.add_argument("--max-inner", type=int, default=2500,
                        help="Cap on inner rows per fold (0 = all).")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-lr", type=float, default=HEAD_LR)
    parser.add_argument("--backbone-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    folds = [int(value) for value in args.folds.split(",") if value.strip()]
    out_dir = args.out
    out_pred = out_dir / "finetune_predictions.csv"
    out_summary = out_dir / "finetune_summary.csv"
    out_md = out_dir / "finetune_summary.md"
    out_training = out_dir / "finetune_training.json"

    rows, x, y_full, y_obs, m_scorable, y_unobs, y_action, y_gaze = dd.load_dataset()
    dd.y_full_global = y_full
    dd.y_obs_global = y_obs
    dd.m_scorable_global = m_scorable
    dd.y_unobs_global = y_unobs
    dd.y_action_global = y_action
    dd.y_gaze_global = y_gaze
    fold_doc = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    scorable = {
        (row["session"], int(row["frame_index"])): (
            int(m_scorable[i]), int(y_unobs[i]))
        for i, row in enumerate(rows)
    }

    train_transform = transforms.Compose([
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05),
                                scale=(0.95, 1.05), fill=0),
        transforms.ColorJitter(brightness=0.2, contrast=0.2,
                               saturation=0.2, hue=0.02),
    ])

    inner_records: dict[int, list[dict]] = {}
    test_records: list[dict] = []
    training: dict = {"args": vars(args), "folds": {}}
    for fold in folds:
        print(f"\n=== fine-tune fold {fold} ===", flush=True)
        train_idx, inner_idx, test_idx = dd.fold_indices(rows, fold_doc, fold)
        train_idx = train_idx[m_scorable[train_idx] == 1]
        inner_idx = inner_idx[(m_scorable[inner_idx] == 1) & (y_unobs[inner_idx] == 0)]

        train_pool = dd.fold_indices(rows, fold_doc, fold)[0]
        train_pool = train_pool[m_scorable[train_pool] == 1]
        sample_pos = stratified_sample([rows[i] for i in train_pool], y_obs[train_pool],
                                       args.max_train, args.seed + fold)
        train_idx = train_pool[sample_pos]

        inner_pool = inner_idx
        inner_pos = stratified_sample([rows[i] for i in inner_pool], y_full[inner_pool],
                                      args.max_inner, args.seed + 100 + fold)
        inner_idx = inner_pool[inner_pos]
        inner_labels = y_full[inner_idx]

        train_rows = [rows[i] for i in train_idx]
        inner_rows = [rows[i] for i in inner_idx]
        test_rows = [rows[i] for i in test_idx]
        print(f"  rows train={len(train_rows)} inner={len(inner_rows)} test={len(test_rows)} | "
              f"train positives={y_obs[train_idx].mean():.3f} | "
              f"inner positives={inner_labels.mean():.3f}", flush=True)

        train_dataset = CropDataset(train_rows, y_obs[train_idx], train_transform)
        inner_dataset = CropDataset(inner_rows, inner_labels)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                                  num_workers=0, drop_last=False)
        inner_loader = DataLoader(inner_dataset, batch_size=args.batch_size, shuffle=False,
                                  num_workers=0)

        model = build_model(num_labels=2, freeze_base=True, dropout=DROPOUT)
        unfreeze_last_blocks(model, args.blocks)
        keep_frozen_norm_layers_in_eval(model)
        model.to(device)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"  trainable parameters: {trainable:,} / {total:,} "
              f"({100 * trainable / total:.1f}%)", flush=True)

        counts = np.bincount(y_obs[train_idx], minlength=2).astype(np.float64)
        weights = counts.sum() / np.maximum(counts, 1.0) / 2.0
        weights = weights / weights.mean()
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=device),
            label_smoothing=0.1,
        )
        optimizer = torch.optim.AdamW(
            build_param_groups(model, args.head_lr, args.backbone_lr),
            lr=args.head_lr, weight_decay=args.weight_decay,
        )

        best_auc = -1.0
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = 0
        stale = 0
        history = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            keep_frozen_norm_layers_in_eval(model)
            total_loss = 0.0
            for step, (images, labels) in enumerate(train_loader, 1):
                optimizer.zero_grad(set_to_none=True)
                logits = model(images.to(device))
                loss = criterion(logits, labels.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 5.0)
                optimizer.step()
                total_loss += float(loss.item()) * len(images)
                if step % 50 == 0:
                    print(f"    epoch {epoch} step {step}/{len(train_loader)} "
                          f"loss {total_loss / (step * args.batch_size):.4f}", flush=True)
            inner_auc = evaluate_inner(model, inner_loader, device, inner_labels)
            history.append({"epoch": epoch, "loss": total_loss / max(len(train_rows), 1),
                            "inner_auc": inner_auc})
            print(f"  epoch {epoch:02d}/{args.epochs:02d} "
                  f"loss {total_loss / max(len(train_rows), 1):.4f} "
                  f"inner AUC {inner_auc:.4f}", flush=True)
            if inner_auc > best_auc + 1e-5:
                best_auc = inner_auc
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= args.patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        inner_raw = predict_loader(model, inner_loader, device)
        test_dataset = CropDataset(test_rows, np.zeros(len(test_rows), dtype=np.int64))
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                 num_workers=0)
        test_raw = predict_loader(model, test_loader, device)
        test_idx_orig = np.array([i for i, row in enumerate(rows)
                                  if row["driver"] in fold_doc["folds"][str(fold)]["test_drivers"]])
        inner_part = dd.records_from_scores(
            rows, inner_idx, inner_raw, "inner", "B4_finetune_obs", "observable", fold)
        test_part = dd.records_from_scores(
            rows, test_idx_orig, test_raw, "test", "B4_finetune_obs", "observable", fold)
        inner_records[fold] = inner_part
        test_records.extend(test_part)
        training["folds"][str(fold)] = {
            "best_epoch": best_epoch,
            "inner_auc": best_auc,
            "epochs_run": len(history),
            "train_rows": len(train_rows),
            "inner_rows": len(inner_rows),
            "train_row_indices": [int(i) for i in train_idx],
            "history": history,
        }
        print(f"  fold {fold}: best epoch {best_epoch} inner AUC {best_auc:.4f}", flush=True)

    global_thresholds = select_thresholds(global_inner(inner_records), scorable)
    summary = evaluate(test_records, scorable, global_thresholds, "global",
                       "B4_finetune_obs")

    # Attach per-fold thresholds for completeness.
    per_fold = {fold: select_thresholds(inner, scorable)
                for fold, inner in inner_records.items()}
    for record in test_records:
        record["threshold_inner_f1"] = per_fold[record["fold"]]["scoped_f1"]
        record["threshold_inner_fpr05"] = per_fold[record["fold"]]["scoped_fpr05"]
        record["threshold_inner_fpr10"] = per_fold[record["fold"]]["scoped_fpr10"]

    with out_pred.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["model", "target", "fold", "driver", "session", "frame_index",
                      "timestamp", "split", "y_distracted", "y_observable",
                      "m_scorable", "y_unobservable", "y_action", "y_gaze",
                      "p_raw", "p_smooth", "threshold_inner_f1",
                      "threshold_inner_fpr05", "threshold_inner_fpr10"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([record for fold in sorted(inner_records)
                          for record in inner_records[fold]] + test_records)
    with out_summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    (out_training).write_text(json.dumps(training, indent=2, default=str),
                              encoding="utf-8")

    lines = [
        "# Fine-tune capacity probe (B4)",
        "",
        f"Last {args.blocks} MobileNetV4 blocks + binary head, observable target, "
        f"`max_train={args.max_train}` rows and `max_inner={args.max_inner}` rows "
        "per fold. The row caps are a CPU fallback; the full split is not "
        "fine-tuned. Inner AUC is the early-stopping metric and thresholds are "
        "selected on inner drivers only.",
        "",
        "| Operating point | Threshold | Frame macro-F1 | Frame recall | Frame FPR | Event recall | Within 1 s | FA rate | Scored events |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['operating_point']} | {float(row['threshold']):.2f} | "
            f"{float(row['frame_macro_f1']):.3f} | {float(row['frame_recall']):.3f} | "
            f"{float(row['frame_fpr']):.3f} | {float(row['event_event_recall']):.3f} | "
            f"{float(row['event_within_1s']):.3f} | "
            f"{float(row['event_false_alarm_rate']):.3f} | {row['event_events']} |")
    (out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out_md}")


if __name__ == "__main__":
    main()
