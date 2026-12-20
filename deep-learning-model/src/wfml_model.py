"""WF-ML model, masked loss and checkpoint helpers.

The Phase-1 model is a frozen MobileNetV4-ConvSmall backbone plus a linear
multi-label head. The same module supports fine-tuning later through
``unfreeze_last_blocks``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from wfml_config import DROPOUT, LABEL_NAMES, MODEL_NAME, PRETRAINED


def build_head(feature_dim: int = 1280, num_labels: int = 3, dropout: float = DROPOUT) -> nn.Sequential:
    head = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(feature_dim, num_labels),
    )
    nn.init.trunc_normal_(head[1].weight, std=0.01)
    nn.init.zeros_(head[1].bias)
    return head


def build_binary_head(feature_dim: int = 1280, num_classes: int = 2,
                      dropout: float = DROPOUT) -> nn.Sequential:
    head = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(feature_dim, num_classes),
    )
    nn.init.trunc_normal_(head[1].weight, std=0.01)
    nn.init.zeros_(head[1].bias)
    return head


class MultiLabelClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, feature_dim: int,
                 num_labels: int = 3, dropout: float = DROPOUT) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_dim = feature_dim
        self.head = build_head(feature_dim, num_labels=num_labels, dropout=dropout)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(images))


@torch.no_grad()
def infer_feature_dim(backbone: nn.Module, size: int = 448) -> int:
    was_training = backbone.training
    backbone.eval()
    output = backbone(torch.zeros(1, 3, size, size))
    backbone.train(was_training)
    return int(output.shape[1])


def build_model(
    num_labels: int = 3,
    model_name: str = MODEL_NAME,
    pretrained: bool = PRETRAINED,
    dropout: float = DROPOUT,
    freeze_base: bool = True,
) -> MultiLabelClassifier:
    backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
    feature_dim = infer_feature_dim(backbone)
    model = MultiLabelClassifier(backbone, feature_dim, num_labels=num_labels, dropout=dropout)
    if freeze_base:
        freeze_backbone(model)
    return model


def freeze_backbone(model: MultiLabelClassifier) -> None:
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    model.backbone.eval()


def unfreeze_last_blocks(model: MultiLabelClassifier, num_blocks: int) -> List[int]:
    if num_blocks <= 0:
        return []
    blocks = getattr(model.backbone, "blocks", None)
    if blocks is None:
        raise AttributeError(f"{type(model.backbone).__name__} has no .blocks")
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


def keep_frozen_norm_layers_in_eval(model: MultiLabelClassifier) -> None:
    for module in model.backbone.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def build_param_groups(model: MultiLabelClassifier, head_lr: float,
                       backbone_lr: float) -> List[Dict[str, object]]:
    head_params = [p for p in model.head.parameters() if p.requires_grad]
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    groups: List[Dict[str, object]] = [{"params": head_params, "lr": head_lr, "name": "head"}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr, "name": "backbone"})
    return groups


def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none", pos_weight=pos_weight,
    )
    masked = loss * masks
    denominator = masks.sum()
    if denominator <= 0:
        return logits.sum() * 0.0
    return masked.sum() / denominator


def parameter_summary(model: nn.Module) -> Dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "trainable_percent": 100.0 * trainable / total if total else 0.0,
    }


def save_head_checkpoint(
    path: Path,
    head: nn.Module,
    *,
    feature_dim: int,
    label_names: Sequence[str] = LABEL_NAMES,
    feature_view: str = "whole448",
    img_size: int = 448,
    dropout: float = DROPOUT,
    thresholds: Optional[Dict[str, float]] = None,
    fold: Optional[int] = None,
    train_drivers: Optional[Sequence[str]] = None,
    inner_val_drivers: Optional[Sequence[str]] = None,
    test_drivers: Optional[Sequence[str]] = None,
    pos_weight: Optional[Sequence[float]] = None,
    best_epoch: Optional[int] = None,
    metrics: Optional[Dict[str, object]] = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": MODEL_NAME,
        "feature_dim": int(feature_dim),
        "label_names": list(label_names),
        "num_labels": len(label_names),
        "feature_view": feature_view,
        "img_size": int(img_size),
        "dropout": float(dropout),
        "state_dict": head.state_dict(),
        "thresholds": thresholds or {},
        "fold": fold,
        "train_drivers": list(train_drivers or []),
        "inner_val_drivers": list(inner_val_drivers or []),
        "test_drivers": list(test_drivers or []),
        "pos_weight": list(pos_weight or []),
        "best_epoch": best_epoch,
        "metrics": metrics or {},
    }, path)
    return path


def load_head_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    head = build_head(
        feature_dim=int(checkpoint["feature_dim"]),
        num_labels=int(checkpoint.get("num_labels", 3)),
        dropout=float(checkpoint.get("dropout", DROPOUT)),
    )
    head.load_state_dict(checkpoint["state_dict"])
    head.to(device)
    head.eval()
    return head, checkpoint


def save_binary_head_checkpoint(
    path: Path,
    head: nn.Module,
    *,
    feature_dim: int,
    label_names: Sequence[str],
    feature_view: str,
    img_size: int = 224,
    thresholds: Optional[Dict[str, float]] = None,
    fold: Optional[int] = None,
    train_drivers: Optional[Sequence[str]] = None,
    inner_val_drivers: Optional[Sequence[str]] = None,
    test_drivers: Optional[Sequence[str]] = None,
    best_epoch: Optional[int] = None,
    metrics: Optional[Dict[str, object]] = None,
    aux_meta: Optional[Dict[str, object]] = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": MODEL_NAME,
        "feature_dim": int(feature_dim),
        "label_names": list(label_names),
        "feature_view": feature_view,
        "img_size": int(img_size),
        "state_dict": head.state_dict(),
        "thresholds": thresholds or {},
        "fold": fold,
        "train_drivers": list(train_drivers or []),
        "inner_val_drivers": list(inner_val_drivers or []),
        "test_drivers": list(test_drivers or []),
        "best_epoch": best_epoch,
        "metrics": metrics or {},
    }
    if aux_meta:
        payload.update({
            "aux_names": list(aux_meta["aux_names"]),
            "aux_medians": list(aux_meta["aux_medians"]),
            "aux_mean": list(aux_meta["aux_mean"]),
            "aux_std": list(aux_meta["aux_std"]),
        })
    torch.save(payload, path)
    return path


def load_binary_head_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    head = build_binary_head(
        feature_dim=int(checkpoint["feature_dim"]),
        num_classes=len(checkpoint.get("label_names", ["negative", "positive"])),
        dropout=float(checkpoint.get("dropout", DROPOUT)),
    )
    head.load_state_dict(checkpoint["state_dict"])
    head.to(device)
    head.eval()
    return head, checkpoint
