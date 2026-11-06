"""Dataset and DataLoader construction.

Expected layout (ImageFolder / torchvision convention)::

    data/
      train/
        alert/*.jpg
        distracted/*.jpg
        drowsy/*.jpg
        yawning/*.jpg          # optional; the class list is read from disk
      val/ ...
      test/ ...                # optional

Keeping ``train``/``val``/``test`` as real folders lets you split by
*subject / video* and avoid frame-level leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import (
    BATCH_SIZE,
    HFLIP,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    NUM_WORKERS,
    TRAIN_DIR,
    VAL_DIR,
)


def build_transforms(
    img_size: int = IMG_SIZE,
    hflip: bool = HFLIP,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Train / validation transforms matching the ImageNet pretraining recipe."""
    resize_to = int(round(img_size * 1.14))  # 256 for 224, same as timm

    train_transform = transforms.Compose(
        [
            # scale>1.0 keeps the full face, mild zoom keeps some context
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


def _check_class_folder(
    dataset: datasets.ImageFolder,
    split_name: str,
    expected: Optional[Sequence[str]] = None,
) -> None:
    if expected is not None and list(dataset.classes) != list(expected):
        raise ValueError(
            f"{split_name} class folders {dataset.classes} do not match the expected "
            f"classes {list(expected)}."
        )


def load_image_dataset(
    directory: Path,
    transform,
    split_name: str,
    expected_classes: Optional[Sequence[str]] = None,
) -> datasets.ImageFolder:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {directory}\n"
            "Run src/prepare_data.py first (see README.md)."
        )

    try:
        dataset = datasets.ImageFolder(directory, transform=transform, allow_empty=True)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"No usable images found in {directory}: {error}\n"
            "Put image files (jpg/png) inside the class sub-folders."
        ) from error

    # Scaffolded-but-empty class folders (e.g. yawning before YawDD is added)
    # must not become part of the class list.
    empty = [
        name for name, index in dataset.class_to_idx.items()
        if dataset.targets.count(index) == 0
    ]
    if empty:
        print(f"WARNING: ignoring empty class folder(s) in {split_name}: {empty}")
        kept = sorted(
            ((name, index) for name, index in dataset.class_to_idx.items() if dataset.targets.count(index) > 0),
            key=lambda pair: pair[1],
        )
        remap = {old_index: new_index for new_index, (_, old_index) in enumerate(kept)}
        dataset.classes = [name for name, _ in kept]
        dataset.class_to_idx = {name: index for index, (name, _) in enumerate(kept)}
        dataset.samples = [(path, remap[target]) for path, target in dataset.samples]
        dataset.targets = [remap[target] for target in dataset.targets]

    if len(dataset) == 0:
        raise FileNotFoundError(f"No images found in {directory}.")

    _check_class_folder(dataset, split_name, expected_classes)

    for index, name in enumerate(dataset.classes):
        if dataset.targets.count(index) == 0:
            print(f"WARNING: class '{name}' has no images in {split_name}.")
    return dataset


def compute_class_weights(dataset: datasets.ImageFolder) -> torch.Tensor:
    """Inverse-frequency weights (balanced loss), normalised to mean 1."""
    counts = torch.bincount(
        torch.tensor(dataset.targets, dtype=torch.long),
        minlength=len(dataset.classes),
    ).float()
    weights = counts.sum() / (len(counts) * counts.clamp(min=1.0))
    return weights / weights.mean()


def describe_dataset(dataset: datasets.ImageFolder, split_name: str) -> Dict[str, int]:
    counts = {
        name: dataset.targets.count(index)
        for index, name in enumerate(dataset.classes)
    }
    print(f"{split_name}: {len(dataset)} images -> " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return counts


def build_dataloaders(
    train_dir: Path = TRAIN_DIR,
    val_dir: Path = VAL_DIR,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    img_size: int = IMG_SIZE,
    hflip: bool = HFLIP,
    pin_memory: bool = False,
    classes: Optional[Sequence[str]] = None,
    augment_train: bool = True,
) -> Tuple[DataLoader, DataLoader, torch.Tensor, Sequence[str]]:
    """Return ``(train_loader, val_loader, class_weights, class_names)``.

    ``classes`` defaults to whatever class folders exist on disk, so a 3-class
    model can be trained before the yawning data is available and extended to
    4 classes later without code changes.
    """
    train_transform, val_transform = build_transforms(img_size=img_size, hflip=hflip)
    if not augment_train:
        # Used by feature-caching: one deterministic view per image.
        train_transform = val_transform

    train_dataset = load_image_dataset(
        train_dir, train_transform, "train", expected_classes=classes
    )
    val_dataset = load_image_dataset(
        val_dir, val_transform, "val", expected_classes=classes
    )

    if list(train_dataset.classes) != list(val_dataset.classes):
        raise ValueError(
            f"train classes {train_dataset.classes} != val classes {val_dataset.classes}"
        )

    describe_dataset(train_dataset, "train")
    describe_dataset(val_dataset, "val")

    class_weights = compute_class_weights(train_dataset)

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=False, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, drop_last=False, **loader_kwargs)

    return train_loader, val_loader, class_weights, train_dataset.classes
