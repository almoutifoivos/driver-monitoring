from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from typing import Tuple

from torchvision import transforms

from config import HFLIP, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE


def build_transforms(
    img_size: int = IMG_SIZE,
    hflip: bool = HFLIP,
) -> Tuple[transforms.Compose, transforms.Compose]:
    resize_to = int(round(img_size * 1.14))

    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5 if hflip else 0.0),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize(resize_to),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return train_transform, val_transform
