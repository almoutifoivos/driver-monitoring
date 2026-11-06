"""Train the MobileNetV4 classification head on driver facial states.

Two modes:

1. **End-to-end head training** (default) — frozen backbone, augmented images,
   new head trained for ``--epochs``. Best on a GPU.
2. **Cached frozen features** (``--cache-features``) — run the frozen backbone
   once over the dataset, then train the head on the 1280-d features. This is
   the practical option on CPU: extraction takes minutes, head training seconds.

The class list is read from the dataset folders, so 3-class training works
today and adding ``yawning`` later requires no code change.

Run from ``deep-learning-model/``::

    python src/train.py --cache-features
    python src/train.py --epochs 50 --unfreeze-blocks 2
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from config import (
    BACKBONE_LR,
    BATCH_SIZE,
    CHECKPOINT_DIR,
    CLASS_NAMES,
    CROP_MARGIN,
    DROPOUT,
    EARLY_STOP_PATIENCE,
    EPOCHS,
    GRAD_CLIP_NORM,
    HFLIP,
    IMG_SIZE,
    LABEL_SMOOTHING,
    LR,
    MODEL_NAME,
    NUM_WORKERS,
    OUTPUT_DIR,
    SEED,
    TRAIN_DIR,
    USE_CLASS_WEIGHTS,
    VAL_DIR,
    WARMUP_EPOCHS,
    WEIGHT_DECAY,
)
from data import build_dataloaders
from metrics import classification_report, plot_confusion_matrix
from model import (
    build_model,
    build_param_groups,
    keep_frozen_norm_layers_in_eval,
    print_parameter_summary,
    save_checkpoint,
    unfreeze_last_blocks,
)
from utils import Timer, describe_device, format_duration, get_device, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a frozen MobileNetV4 feature extractor + linear head.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--val-dir", type=Path, default=VAL_DIR)
    parser.add_argument("--model", type=str, default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR, help="Learning rate for the new head.")
    parser.add_argument("--backbone-lr", type=float, default=BACKBONE_LR,
                        help="Learning rate for unfrozen backbone blocks (if any).")
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--crop-margin", type=float, default=CROP_MARGIN,
                        help="Crop margin stored in the checkpoint for inference.")
    parser.add_argument("--label-smoothing", type=float, default=LABEL_SMOOTHING)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    parser.add_argument("--warmup-epochs", type=int, default=WARMUP_EPOCHS)
    parser.add_argument("--unfreeze-blocks", type=int, default=0,
                        help="Unfreeze the last N backbone stages (0 = frozen base).")
    parser.add_argument("--class-weights", action="store_true", default=USE_CLASS_WEIGHTS,
                        help="Weight the loss by inverse class frequency.")
    parser.add_argument("--cache-features", action="store_true",
                        help="Extract frozen-backbone features once, then train only the head.")
    parser.add_argument("--feature-views", type=int, default=1,
                        help="With --cache-features: number of augmented views per training image.")
    parser.add_argument("--no-hflip", action="store_true", help="Disable horizontal flips.")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Random init instead of ImageNet weights (sanity checks only).")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, cuda:0, mps")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    return parser.parse_args()


def build_scheduler(optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int):
    """Linear warmup followed by cosine decay (per param group)."""
    warmup_epochs = max(0, min(warmup_epochs, epochs))

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def write_history(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_history(rows: list[dict], output_dir: Path) -> None:
    if not rows:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, [row["train_loss"] for row in rows], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in rows], label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [row["train_f1"] for row in rows], label="train macro-F1")
    axes[1].plot(epochs, [row["val_f1"] for row in rows], label="val macro-F1")
    axes[1].plot(epochs, [row["val_accuracy"] for row in rows], "--", label="val accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Accuracy / F1")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def make_optimizer(model, args) -> torch.optim.Optimizer:
    if args.cache_features:
        params = [{"params": [p for p in model.head.parameters() if p.requires_grad], "lr": args.lr}]
    else:
        params = build_param_groups(model, head_lr=args.lr, backbone_lr=args.backbone_lr)
    return torch.optim.AdamW(params, weight_decay=args.weight_decay)


@torch.no_grad()
def extract_features(model, loader, device, name: str):
    """Run the frozen backbone once and return pooled features + labels."""
    model.eval()
    features, labels = [], []
    total = len(loader.dataset)
    done = 0
    start = time.perf_counter()

    for images, targets in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        features.append(model.backbone(images).float().cpu())
        labels.append(targets.cpu())
        done += images.size(0)

        if done % (10 * loader.batch_size) < loader.batch_size or done >= total:
            rate = done / max(time.perf_counter() - start, 1e-6)
            print(f"  {name}: {done}/{total} images ({rate:.1f} img/s)", flush=True)

    return torch.cat(features), torch.cat(labels)


@torch.no_grad()
def evaluate_features(model, features, labels, criterion, device, class_names):
    model.head.eval()
    logits = model.head(features.to(device))
    loss = criterion(logits, labels.to(device)).item()
    report = classification_report(labels.tolist(), logits.argmax(dim=1).cpu().tolist(), class_names)
    return loss, report


def train_on_features(model, train_features, train_labels, val_features, val_labels, *,
                      criterion, optimizer, scheduler, device, args, class_names):
    """Fast head-only training on precomputed features."""
    history: list[dict] = []
    best_f1 = -1.0
    best_report = None
    epochs_without_improvement = 0
    n = train_features.size(0)
    start = Timer()

    for epoch in range(1, args.epochs + 1):
        with Timer() as epoch_timer:
            model.head.train()
            permutation = torch.randperm(n)
            running_loss = 0.0
            y_true, y_pred = [], []

            for offset in range(0, n, args.batch_size):
                index = permutation[offset:offset + args.batch_size]
                batch_features = train_features[index].to(device)
                batch_labels = train_labels[index].to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model.head(batch_features)
                loss = criterion(logits, batch_labels)
                loss.backward()
                if GRAD_CLIP_NORM:
                    torch.nn.utils.clip_grad_norm_(model.head.parameters(), GRAD_CLIP_NORM)
                optimizer.step()

                running_loss += loss.item() * batch_labels.size(0)
                y_true.extend(batch_labels.cpu().tolist())
                y_pred.extend(logits.detach().argmax(dim=1).cpu().tolist())

        scheduler.step()
        train_loss = running_loss / max(n, 1)
        train_report = classification_report(y_true, y_pred, class_names)
        val_loss, val_report = evaluate_features(model, val_features, val_labels, criterion, device, class_names)

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_accuracy": round(train_report["accuracy"], 5),
            "train_f1": round(train_report["macro_f1"], 5),
            "val_loss": round(val_loss, 5),
            "val_accuracy": round(val_report["accuracy"], 5),
            "val_f1": round(val_report["macro_f1"], 5),
            "lr_head": float(optimizer.param_groups[0]["lr"]),
            "seconds": round(epoch_timer.elapsed, 1),
        }
        history.append(row)
        write_history(args.output_dir / "history.csv", history)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train loss {train_loss:.4f} acc {train_report['accuracy']:.4f} f1 {train_report['macro_f1']:.4f} | "
            f"val loss {val_loss:.4f} acc {val_report['accuracy']:.4f} f1 {val_report['macro_f1']:.4f} | "
            f"lr {row['lr_head']:.2e} | {format_duration(epoch_timer.elapsed)}"
        )

        metrics = {
            "accuracy": float(val_report["accuracy"]),
            "macro_f1": float(val_report["macro_f1"]),
            "loss": float(val_loss),
        }

        save_checkpoint(
            args.checkpoint_dir / "last.pt", model,
            class_names=class_names, model_name=args.model, img_size=args.img_size,
            dropout=args.dropout, crop_margin=args.crop_margin, epoch=epoch, metrics=metrics,
            unfreeze_blocks=0,
        )

        if val_report["macro_f1"] > best_f1:
            best_f1 = float(val_report["macro_f1"])
            best_report = val_report
            epochs_without_improvement = 0
            save_checkpoint(
                args.checkpoint_dir / "best.pt", model,
                class_names=class_names, model_name=args.model, img_size=args.img_size,
                dropout=args.dropout, crop_margin=args.crop_margin, epoch=epoch, metrics=metrics,
                unfreeze_blocks=0,
            )
            print(f"  -> new best checkpoint (val macro-F1 {best_f1:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping: no val improvement for {args.patience} epochs.")
                break

    plot_history(history, args.output_dir)
    return best_f1, best_report, start.elapsed


def run_epoch(model, loader, criterion, optimizer, device, use_amp, scaler, train):
    model.train(train)
    if train:
        keep_frozen_norm_layers_in_eval(model)
    else:
        model.eval()

    total_loss, total = 0.0, 0
    y_true, y_pred = [], []

    for images, targets in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        targets = targets.to(device, non_blocking=device.type == "cuda")

        with torch.set_grad_enabled(train):
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if GRAD_CLIP_NORM:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if GRAD_CLIP_NORM:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                    optimizer.step()

        total_loss += loss.item() * targets.size(0)
        total += targets.size(0)
        y_true.extend(targets.detach().cpu().tolist())
        y_pred.extend(logits.detach().argmax(dim=1).cpu().tolist())

    return total_loss / max(total, 1), classification_report(y_true, y_pred, model.class_names)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if args.cache_features and args.unfreeze_blocks > 0:
        raise SystemExit("--unfreeze-blocks cannot be combined with --cache-features "
                         "(features are cached from a frozen backbone).")

    device = get_device(args.device)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    print(f"Device: {describe_device(device)}")
    if device.type == "cpu":
        print("NOTE: training on CPU. Use --cache-features for practical run times.")
    print(f"Model: {args.model} (pretrained={not args.no_pretrained})")

    train_loader, val_loader, class_weights, class_names = build_dataloaders(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        batch_size=args.batch_size,
        num_workers=args.workers,
        img_size=args.img_size,
        hflip=not args.no_hflip,
        pin_memory=device.type == "cuda",
        augment_train=(not args.cache_features) or args.feature_views > 1,
    )
    class_names = list(class_names)
    if class_names != list(CLASS_NAMES):
        print(f"NOTE: training on {len(class_names)} classes from disk: {class_names} "
              f"(config CLASS_NAMES: {list(CLASS_NAMES)})")

    model = build_model(
        num_classes=len(class_names),
        model_name=args.model,
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
        freeze_base=True,
    )
    model.class_names = class_names
    if args.unfreeze_blocks > 0:
        unlocked = unfreeze_last_blocks(model, args.unfreeze_blocks)
        print(f"Unfroze backbone stages: {unlocked} (LR={args.backbone_lr:g})")

    model.to(device)
    print_parameter_summary(model)

    weights = class_weights.to(device) if args.class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    optimizer = make_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args.epochs, args.warmup_epochs)

    if args.cache_features:
        print(f"Extracting frozen MobileNetV4 features "
              f"({max(1, args.feature_views)} view(s) per training image)...")
        with Timer() as extraction_timer:
            feature_parts, label_parts = [], []
            for view in range(max(1, args.feature_views)):
                suffix = f" view {view + 1}/{args.feature_views}" if args.feature_views > 1 else ""
                part_features, part_labels = extract_features(model, train_loader, device, "train" + suffix)
                feature_parts.append(part_features)
                label_parts.append(part_labels)
            train_features = torch.cat(feature_parts)
            train_labels = torch.cat(label_parts)

            val_features, val_labels = extract_features(model, val_loader, device, "val")
        print(f"Feature extraction: {format_duration(extraction_timer.elapsed)} "
              f"({train_features.shape[0]}x{train_features.shape[1]} train features)")

        best_f1, best_report, elapsed = train_on_features(
            model, train_features, train_labels, val_features, val_labels,
            criterion=criterion, optimizer=optimizer, scheduler=scheduler,
            device=device, args=args, class_names=class_names,
        )
    else:
        best_f1 = -1.0
        best_report = None
        epochs_without_improvement = 0
        history: list[dict] = []
        with Timer() as total_timer:
            for epoch in range(1, args.epochs + 1):
                with Timer() as epoch_timer:
                    train_loss, train_report = run_epoch(
                        model, train_loader, criterion, optimizer, device,
                        use_amp=use_amp, scaler=scaler, train=True,
                    )
                    val_loss, val_report = run_epoch(
                        model, val_loader, criterion, optimizer, device,
                        use_amp=use_amp, scaler=scaler, train=False,
                    )
                scheduler.step()

                row = {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 5),
                    "train_accuracy": round(train_report["accuracy"], 5),
                    "train_f1": round(train_report["macro_f1"], 5),
                    "val_loss": round(val_loss, 5),
                    "val_accuracy": round(val_report["accuracy"], 5),
                    "val_f1": round(val_report["macro_f1"], 5),
                    "lr_head": float(optimizer.param_groups[0]["lr"]),
                    "seconds": round(epoch_timer.elapsed, 1),
                }
                history.append(row)
                write_history(args.output_dir / "history.csv", history)

                print(
                    f"Epoch {epoch:02d}/{args.epochs:02d} | "
                    f"train loss {train_loss:.4f} acc {train_report['accuracy']:.4f} f1 {train_report['macro_f1']:.4f} | "
                    f"val loss {val_loss:.4f} acc {val_report['accuracy']:.4f} f1 {val_report['macro_f1']:.4f} | "
                    f"lr {row['lr_head']:.2e} | {format_duration(epoch_timer.elapsed)}"
                )

                metrics = {
                    "accuracy": float(val_report["accuracy"]),
                    "macro_f1": float(val_report["macro_f1"]),
                    "loss": float(val_loss),
                }
                save_checkpoint(
                    args.checkpoint_dir / "last.pt", model,
                    class_names=class_names, model_name=args.model, img_size=args.img_size,
                    dropout=args.dropout, crop_margin=args.crop_margin, epoch=epoch, metrics=metrics,
                    unfreeze_blocks=args.unfreeze_blocks,
                )

                if val_report["macro_f1"] > best_f1:
                    best_f1 = float(val_report["macro_f1"])
                    best_report = val_report
                    epochs_without_improvement = 0
                    save_checkpoint(
                        args.checkpoint_dir / "best.pt", model,
                        class_names=class_names, model_name=args.model, img_size=args.img_size,
                        dropout=args.dropout, crop_margin=args.crop_margin, epoch=epoch, metrics=metrics,
                        unfreeze_blocks=args.unfreeze_blocks,
                    )
                    print(f"  -> new best checkpoint (val macro-F1 {best_f1:.4f})")
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= args.patience:
                        print(f"Early stopping: no val improvement for {args.patience} epochs.")
                        break
        elapsed = total_timer.elapsed
        plot_history(history, args.output_dir)

    if best_report is not None:
        import numpy as np

        plot_confusion_matrix(
            np.asarray(best_report["confusion_matrix"]),
            class_names,
            args.output_dir / "confusion_matrix.png",
            title=f"Validation confusion matrix (best epoch, F1={best_f1:.3f})",
        )
        print(f"\nBest validation macro-F1: {best_f1:.4f}")
        print(f"Total training time: {format_duration(elapsed)}")
        print(f"Checkpoints: {args.checkpoint_dir / 'best.pt'}")
        print(f"History / plots: {args.output_dir}")


if __name__ == "__main__":
    main()
