"""Unified driver-state model: one shared backbone, two task branches.

The drowsiness branch (V2 eye/mouth heads) and the distraction branch
(F6 gated face/eye/mouth fusion) were trained separately, but they use the
same frozen MobileNetV4-ConvSmall backbone and the same 224x224 crops.
This module packs both branches into one ``nn.Module``:

    face, eye, mouth crops
        -> shared frozen backbone (one forward call per batch)
        -> raw eye/mouth features -> drowsiness eye/mouth heads
        -> L2-normalised face/eye/mouth features -> gated distraction head

The eye and mouth embeddings are computed once and reused by both branches.
No weights or outputs change relative to the original checkpoints.

A merged checkpoint stores only the trained heads and deployment configs;
the backbone stays the frozen pretrained timm model.
"""

from __future__ import annotations

import json
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from distraction_multicrop_fusion import GatedLinearFusion
from wfml_config import (
    CHECKPOINT_DIR,
    DROPOUT,
    MODEL_NAME,
    PROFILE_SUFFIX,
    PROJECT_ROOT,
)
from wfml_model import build_binary_head

FORMAT_VERSION = "unified_driver_model_v1"
DISTRACTION_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "distraction_final" / "f6_gated_ebsqrt.pt"
)
MERGED_DIR = PROJECT_ROOT / "checkpoints" / "unified"
DEFAULT_DROWSINESS_CONFIG = (
    PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
    / f"drowsiness_realtime{PROFILE_SUFFIX}" / "deploy_config.json"
)
DISTRACTION_VIEWS = ["face224", "eye224", "mouth224"]
DISTRACTION_DROPOUT = 0.3


def _build_backbone(device: torch.device, pretrained: bool = True) -> nn.Module:
    backbone = timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=0)
    backbone.to(device)
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    return backbone


def _load_drowsiness_config(path: Path, fold: int) -> dict:
    if not path.is_file():
        raise SystemExit(f"missing drowsiness deploy config: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    folds = data.get("folds", {})
    if str(fold) not in folds:
        raise SystemExit(f"fold {fold} not in {path}")
    config = dict(data)
    config.pop("folds", None)
    config.update(folds[str(fold)])
    return config


class UnifiedDriverModel(nn.Module):
    """Shared frozen backbone with drowsiness and distraction heads."""

    def __init__(
        self,
        backbone: nn.Module,
        drowsiness_eye_head: nn.Module,
        drowsiness_mouth_head: nn.Module,
        distraction_head: GatedLinearFusion,
        *,
        fold: int,
        drowsiness_config: dict,
        distraction_threshold: float,
        distraction_views: list[str] | None = None,
        l2_normalize_views: bool = True,
        feature_dim: int = 1280,
        eye_input_dim: int | None = None,
        eye_aux_meta: dict | None = None,
        model_name: str = MODEL_NAME,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.drowsiness_eye_head = drowsiness_eye_head
        self.drowsiness_mouth_head = drowsiness_mouth_head
        self.distraction_head = distraction_head
        self.fold = int(fold)
        self.drowsiness_config = dict(drowsiness_config)
        self.distraction_threshold = float(distraction_threshold)
        self.distraction_views = list(distraction_views or DISTRACTION_VIEWS)
        if self.distraction_views != DISTRACTION_VIEWS:
            raise ValueError(
                "unexpected distraction view order: "
                f"{self.distraction_views} (expected {DISTRACTION_VIEWS})"
            )
        self.l2_normalize_views = bool(l2_normalize_views)
        self.feature_dim = int(feature_dim)
        self.eye_input_dim = int(eye_input_dim or feature_dim)
        self.eye_aux_meta = dict(eye_aux_meta) if eye_aux_meta else None
        self.model_name = str(model_name)
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.backbone.eval()

    @property
    def distraction_gates(self) -> list[float]:
        return self.distraction_head.gate_values()

    def _normalise(self, features: torch.Tensor) -> torch.Tensor:
        if not self.l2_normalize_views:
            return features
        return features / features.norm(p=2, dim=1, keepdim=True).clamp_min(1e-6)

    @staticmethod
    def _positive_probability(head: nn.Module, features: torch.Tensor) -> torch.Tensor:
        return torch.softmax(head(features), dim=1)[:, 1]

    def forward_features(
        self,
        face: torch.Tensor | None = None,
        eye: torch.Tensor | None = None,
        mouth: torch.Tensor | None = None,
        eye_aux: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Run task heads on raw backbone feature tensors (no L2 normalisation yet)."""
        p_drowsy = None
        if eye is not None:
            eye_input = eye
            if self.eye_input_dim > int(eye.shape[1]):
                if eye_aux is None:
                    raise ValueError("eye_aux tensor is required for the aux eye-state head")
                eye_input = torch.cat([eye, eye_aux.to(eye.dtype)], dim=1)
            p_drowsy = self._positive_probability(self.drowsiness_eye_head, eye_input)
        p_yawning = (
            self._positive_probability(self.drowsiness_mouth_head, mouth)
            if mouth is not None else None
        )
        p_distracted = None
        if face is not None and eye is not None and mouth is not None:
            views = [self._normalise(face), self._normalise(eye), self._normalise(mouth)]
            fused_logits = self.distraction_head(views)
            p_distracted = torch.softmax(fused_logits, dim=1)[:, 1]
        return {
            "p_drowsy": p_drowsy,
            "p_yawning": p_yawning,
            "p_distracted": p_distracted,
        }

    def forward(
        self,
        face: torch.Tensor | None = None,
        eye: torch.Tensor | None = None,
        mouth: torch.Tensor | None = None,
        eye_aux: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Run the shared backbone once and score both branches.

        Each input is a preprocessed image batch ``[B, 3, 224, 224]`` (or
        ``None`` when that crop is unavailable).
        """
        named = {"face": face, "eye": eye, "mouth": mouth}
        present = [(name, tensor) for name, tensor in named.items() if tensor is not None]
        if not present:
            raise ValueError("at least one crop tensor is required")
        batch_sizes = {int(tensor.shape[0]) for _, tensor in present}
        if len(batch_sizes) != 1:
            raise ValueError(f"crop batch sizes differ: {sorted(batch_sizes)}")
        stacked = torch.cat([tensor for _, tensor in present], dim=0)
        features = self.backbone(stacked)
        chunks = torch.chunk(features, len(present), dim=0)
        embeddings = {name: chunk for (name, _), chunk in zip(present, chunks)}
        return self.forward_features(
            face=embeddings.get("face"),
            eye=embeddings.get("eye"),
            mouth=embeddings.get("mouth"),
            eye_aux=eye_aux,
        )

    @classmethod
    def from_checkpoints(
        cls,
        fold: int,
        device: str | torch.device = "cpu",
        *,
        config_path: Path | None = None,
        distraction_checkpoint: Path = DISTRACTION_CHECKPOINT,
        pretrained: bool = True,
    ) -> "UnifiedDriverModel":
        device = torch.device(device)
        fold_dir = CHECKPOINT_DIR / "v2" / f"fold_{fold}"
        eye_ckpt = torch.load(
            fold_dir / "eye_state.pt", map_location=device, weights_only=False)
        mouth_ckpt = torch.load(
            fold_dir / "mouth_yawn.pt", map_location=device, weights_only=False)
        distraction_ckpt = torch.load(
            distraction_checkpoint, map_location=device, weights_only=False)

        eye_feature_dim = int(eye_ckpt["feature_dim"])
        backbone_dim = int(mouth_ckpt["feature_dim"])
        eye_head = build_binary_head(
            feature_dim=eye_feature_dim,
            num_classes=2,
            dropout=float(eye_ckpt.get("dropout", DROPOUT)),
        ).to(device)
        eye_head.load_state_dict(eye_ckpt["state_dict"])
        mouth_head = build_binary_head(
            feature_dim=backbone_dim,
            num_classes=2,
            dropout=float(mouth_ckpt.get("dropout", DROPOUT)),
        ).to(device)
        mouth_head.load_state_dict(mouth_ckpt["state_dict"])

        distraction_head = GatedLinearFusion(
            [int(dim) for dim in distraction_ckpt["dims"]],
            dropout=DISTRACTION_DROPOUT,
        ).to(device)
        distraction_head.load_state_dict(distraction_ckpt["state_dict"])

        drowsiness_config = _load_drowsiness_config(
            Path(config_path) if config_path is not None else DEFAULT_DROWSINESS_CONFIG,
            fold,
        )
        backbone = _build_backbone(device, pretrained=pretrained)
        model = cls(
            backbone,
            eye_head,
            mouth_head,
            distraction_head,
            fold=fold,
            drowsiness_config=drowsiness_config,
            distraction_threshold=float(distraction_ckpt["threshold"]),
            distraction_views=list(distraction_ckpt.get("views", DISTRACTION_VIEWS)),
            l2_normalize_views=bool(distraction_ckpt.get("l2_normalize_views", True)),
            feature_dim=backbone_dim,
            eye_input_dim=eye_feature_dim,
            eye_aux_meta=(
                {
                    "aux_names": list(eye_ckpt["aux_names"]),
                    "aux_medians": [float(v) for v in eye_ckpt["aux_medians"]],
                    "aux_mean": [float(v) for v in eye_ckpt["aux_mean"]],
                    "aux_std": [float(v) for v in eye_ckpt["aux_std"]],
                } if eye_ckpt.get("aux_names") else None
            ),
            model_name=str(eye_ckpt.get("model_name", MODEL_NAME)),
        )
        model.to(device)
        model.eval()
        return model

    def save_merged_checkpoint(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": FORMAT_VERSION,
            "model_name": self.model_name,
            "feature_dim": self.feature_dim,
            "eye_input_dim": self.eye_input_dim,
            "eye_aux_meta": self.eye_aux_meta,
            "fold": self.fold,
            "backbone": "frozen_pretrained",
            "distraction_views": self.distraction_views,
            "l2_normalize_views": self.l2_normalize_views,
            "distraction_threshold": self.distraction_threshold,
            "distraction_gates": self.distraction_gates,
            "drowsiness_config": self.drowsiness_config,
            "states": {
                "drowsiness_eye": self.drowsiness_eye_head.state_dict(),
                "drowsiness_mouth": self.drowsiness_mouth_head.state_dict(),
                "distraction": self.distraction_head.state_dict(),
            },
        }
        torch.save(payload, path)
        return path

    @classmethod
    def from_merged_checkpoint(
        cls,
        path: Path,
        device: str | torch.device = "cpu",
        *,
        drowsiness_config: dict | None = None,
        pretrained: bool = True,
    ) -> "UnifiedDriverModel":
        device = torch.device(device)
        payload = torch.load(path, map_location=device, weights_only=False)
        if payload.get("format") != FORMAT_VERSION:
            raise ValueError(f"unsupported merged checkpoint format: {payload.get('format')}")

        feature_dim = int(payload["feature_dim"])
        eye_input_dim = int(payload.get("eye_input_dim", feature_dim))
        eye_head = build_binary_head(eye_input_dim, num_classes=2, dropout=DROPOUT).to(device)
        eye_head.load_state_dict(payload["states"]["drowsiness_eye"])
        mouth_head = build_binary_head(feature_dim, num_classes=2, dropout=DROPOUT).to(device)
        mouth_head.load_state_dict(payload["states"]["drowsiness_mouth"])
        dims = [feature_dim] * len(payload.get("distraction_views", DISTRACTION_VIEWS))
        distraction_head = GatedLinearFusion(dims, dropout=DISTRACTION_DROPOUT).to(device)
        distraction_head.load_state_dict(payload["states"]["distraction"])

        config = dict(payload["drowsiness_config"])
        if drowsiness_config is not None:
            config = dict(drowsiness_config)
        backbone = _build_backbone(device, pretrained=pretrained)
        model = cls(
            backbone,
            eye_head,
            mouth_head,
            distraction_head,
            fold=int(payload.get("fold", 1)),
            drowsiness_config=config,
            distraction_threshold=float(payload["distraction_threshold"]),
            distraction_views=payload.get("distraction_views", DISTRACTION_VIEWS),
            l2_normalize_views=bool(payload.get("l2_normalize_views", True)),
            feature_dim=feature_dim,
            eye_input_dim=eye_input_dim,
            eye_aux_meta=payload.get("eye_aux_meta"),
            model_name=str(payload.get("model_name", MODEL_NAME)),
        )
        model.to(device)
        model.eval()
        return model

    @classmethod
    def load(
        cls,
        fold: int,
        device: str | torch.device = "cpu",
        *,
        merged_checkpoint: Path | None = None,
        config_path: Path | None = None,
        drowsiness_config: dict | None = None,
        pretrained: bool = True,
    ) -> "UnifiedDriverModel":
        """Load a merged checkpoint when available, else pack source checkpoints."""
        path = (
            Path(merged_checkpoint)
            if merged_checkpoint is not None
            else MERGED_DIR / f"fold_{fold}.pt"
        )
        if path.is_file():
            if drowsiness_config is None and config_path is not None:
                drowsiness_config = _load_drowsiness_config(Path(config_path), fold)
            return cls.from_merged_checkpoint(
                path, device,
                drowsiness_config=drowsiness_config,
                pretrained=pretrained,
            )
        model = cls.from_checkpoints(
            fold, device, config_path=config_path, pretrained=pretrained)
        if drowsiness_config is not None:
            model.drowsiness_config = dict(drowsiness_config)
        return model
