
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from pathlib import Path
from typing import Dict, List, Optional, Sequence

from config import (
    BACKBONE_LR,
    CLASS_NAMES,
    CROP_MARGIN,
    DROPOUT,
    IMG_SIZE,
    MODEL_NAME,
    PRETRAINED,
)

import timm
import torch
import torch.nn as nn


class DriverStateClassifier(nn.Module):

    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_dim = _infer_feature_dim(backbone)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.feature_dim, num_classes),
        )
        nn.init.trunc_normal_(self.head[1].weight, std=0.01)
        nn.init.zeros_(self.head[1].bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.backbone(images)
        return self.head(features)


@torch.no_grad()
def _infer_feature_dim(backbone: nn.Module, size: int = IMG_SIZE) -> int:
    was_training = backbone.training
    backbone.eval()
    output = backbone(torch.zeros(1, 3, size, size))
    backbone.train(was_training)
    return int(output.shape[1])


def build_model(
    num_classes: int = len(CLASS_NAMES),
    model_name: str = MODEL_NAME,
    pretrained: bool = PRETRAINED,
    dropout: float = DROPOUT,
    freeze_base: bool = True,
    **_unused,
) -> DriverStateClassifier:
    backbone = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=0,
    )
    model = DriverStateClassifier(backbone, num_classes=num_classes, dropout=dropout)

    if freeze_base:
        freeze_backbone(model)
    return model


def freeze_backbone(model: DriverStateClassifier) -> None:
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    model.backbone.eval()


def unfreeze_last_blocks(model: DriverStateClassifier, num_blocks: int) -> List[int]:
    if num_blocks <= 0:
        return []

    blocks = getattr(model.backbone, "blocks", None)
    if blocks is None:
        raise AttributeError(f"{type(model.backbone).__name__} has no .blocks to unfreeze.")

    total = len(blocks)
    num_blocks = min(num_blocks, total)
    start = total - num_blocks

    for stage in list(blocks)[start:]:
        for parameter in stage.parameters():
            parameter.requires_grad = True

    for name in ("conv_head", "norm_head", "act2"):
        module = getattr(model.backbone, name, None)
        if isinstance(module, nn.Module):
            for parameter in module.parameters():
                parameter.requires_grad = True

    return list(range(start, total))


def build_param_groups(
    model: DriverStateClassifier,
    head_lr: float,
    backbone_lr: float = BACKBONE_LR,
) -> List[Dict[str, object]]:
    head_params = [p for p in model.head.parameters() if p.requires_grad]
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]

    groups: List[Dict[str, object]] = [{"params": head_params, "lr": head_lr, "name": "head"}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr, "name": "backbone"})
    return groups


def keep_frozen_norm_layers_in_eval(model: DriverStateClassifier) -> None:
    for module in model.backbone.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def parameter_summary(model: nn.Module) -> Dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "trainable_percent": 100.0 * trainable / total if total else 0.0,
    }


def print_parameter_summary(model: nn.Module) -> Dict[str, float]:
    summary = parameter_summary(model)
    print(
        "Parameters: "
        f"{summary['total'] / 1e6:.2f}M total | "
        f"{summary['trainable'] / 1e3:.1f}K trainable "
        f"({summary['trainable_percent']:.2f}%) | "
        f"{summary['frozen'] / 1e6:.2f}M frozen"
    )
    return summary


def save_checkpoint(
    path: Path,
    model: DriverStateClassifier,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    model_name: str = MODEL_NAME,
    img_size: int = IMG_SIZE,
    dropout: float = DROPOUT,
    crop_margin: float = CROP_MARGIN,
    epoch: Optional[int] = None,
    metrics: Optional[Dict[str, object]] = None,
    unfreeze_blocks: int = 0,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "class_names": list(class_names),
            "num_classes": len(class_names),
            "img_size": img_size,
            "dropout": dropout,
            "crop_margin": crop_margin,
            "feature_dim": model.feature_dim,
            "unfreeze_blocks": unfreeze_blocks,
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "metrics": metrics or {},
        },
        path,
    )
    return path


def load_checkpoint(
    path: Path,
    device: torch.device | str = "cpu",
) -> tuple[DriverStateClassifier, Dict[str, object]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}. Train a model first.")

    checkpoint = torch.load(path, map_location=device, weights_only=False)

    model = build_model(
        num_classes=int(checkpoint["num_classes"]),
        model_name=checkpoint.get("model_name", MODEL_NAME),
        pretrained=False,
        dropout=float(checkpoint.get("dropout", DROPOUT)),
        freeze_base=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint
