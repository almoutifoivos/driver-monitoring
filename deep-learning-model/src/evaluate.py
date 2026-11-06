"""Evaluate a trained checkpoint on a labelled split.

Example::

    python src/evaluate.py --checkpoint checkpoints/best.pt --data-dir data/val
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import BATCH_SIZE, IMG_SIZE, NUM_WORKERS, OUTPUT_DIR, VAL_DIR
from data import build_transforms, load_image_dataset
from metrics import (
    classification_report,
    format_report,
    plot_confusion_matrix,
)
from model import load_checkpoint
from utils import describe_device, get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the driver-state classifier on a labelled split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=VAL_DIR)
    parser.add_argument("--split-name", type=str, default=None,
                        help="Label used in titles/filenames (defaults to the folder name).")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")

    model, checkpoint = load_checkpoint(args.checkpoint, device=device)
    class_names = list(checkpoint["class_names"])
    img_size = int(checkpoint.get("img_size", IMG_SIZE))
    print(f"Checkpoint: {args.checkpoint} (epoch {checkpoint.get('epoch')}, "
          f"{checkpoint.get('model_name')}, {img_size}px)")

    _, val_transform = build_transforms(img_size=img_size)
    dataset = load_image_dataset(args.data_dir, val_transform, "evaluation")
    if list(dataset.classes) != class_names:
        raise ValueError(
            f"Dataset classes {dataset.classes} != checkpoint classes {class_names}"
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    y_true, y_pred = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        logits = model(images)
        y_true.extend(targets.tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    report = classification_report(y_true, y_pred, class_names)
    print()
    print(format_report(report))
    print()

    split_name = args.split_name or Path(args.data_dir).name
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / f"report_{split_name}.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump({"checkpoint": str(args.checkpoint), "split": split_name, **report}, handle, indent=2)

    matrix = np.asarray(report["confusion_matrix"])
    plot_confusion_matrix(
        matrix,
        class_names,
        args.output_dir / f"confusion_matrix_{split_name}.png",
        title=f"{split_name} confusion matrix (acc={report['accuracy']:.3f})",
    )

    print(f"Report saved to: {report_path}")
    print(f"Confusion matrix: {args.output_dir / f'confusion_matrix_{split_name}.png'}")


if __name__ == "__main__":
    main()
