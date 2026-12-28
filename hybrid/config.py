"""Frozen configuration for the reliability-gated hybrid (RGH).

The config keeps the previously selected rule thresholds (unchanged) and adds
the per-fold RGH artefacts: calibrated rule experts, CNN calibration, logistic
reliability gates, final fusion calibration and temporal decoder parameters.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from .features import (
    DistractionRuleFeatureExtractor,
    DrowsinessRuleFeatureExtractor,
)
from .monitor import (
    DISTRACTION_GRACE_FRAMES,
    FPS_DEFAULT,
    GRACE_FRAMES,
    YAWN_GRACE_FRAMES,
    DistractionMonitor,
    DistractionThresholds,
    DrowsinessMonitor,
    DrowsinessThresholds,
)
from .rgh import RGHFoldConfig, RGHHeadRunner


@dataclass(frozen=True)
class DrowsinessRuleSpec:
    thresholds: DrowsinessThresholds
    fps: float = FPS_DEFAULT
    grace_frames: int = GRACE_FRAMES
    yawn_grace_frames: int = YAWN_GRACE_FRAMES


@dataclass(frozen=True)
class DistractionRuleSpec:
    thresholds: DistractionThresholds
    grace_frames: int = DISTRACTION_GRACE_FRAMES


@dataclass(frozen=True)
class HybridConfig:
    drowsiness_folds: Mapping[int, DrowsinessRuleSpec]
    distraction: DistractionRuleSpec
    rgh_folds: Mapping[int, RGHFoldConfig] = field(default_factory=dict)
    document: dict = field(default_factory=dict, repr=False, compare=False)

    def drowsiness_spec(self, fold: int) -> DrowsinessRuleSpec:
        try:
            return self.drowsiness_folds[int(fold)]
        except KeyError as error:
            available = sorted(self.drowsiness_folds)
            raise KeyError(
                f"fold {fold} not in hybrid config (available: {available})"
            ) from error

    def new_drowsiness_monitor(
        self, fold: int, *, fps: float | None = None
    ) -> DrowsinessMonitor:
        spec = self.drowsiness_spec(fold)
        return DrowsinessMonitor(
            spec.thresholds,
            fps=spec.fps if fps is None else fps,
            grace_frames=spec.grace_frames,
            yawn_grace_frames=spec.yawn_grace_frames,
        )

    def new_distraction_monitor(self) -> DistractionMonitor:
        return DistractionMonitor(
            self.distraction.thresholds,
            grace_frames=self.distraction.grace_frames,
        )

    def new_drowsiness_extractor(
        self, fold: int, *, fps: float | None = None, sample_every: int = 1
    ) -> DrowsinessRuleFeatureExtractor:
        """``sample_every=10`` keeps the grace time when 1 frame in 10 is used."""
        spec = self.drowsiness_spec(fold)
        return DrowsinessRuleFeatureExtractor(
            spec.thresholds,
            fps=(spec.fps if fps is None else fps) / sample_every,
            grace_frames=max(1, round(spec.grace_frames / sample_every)),
            yawn_grace_frames=max(1, round(spec.yawn_grace_frames / sample_every)),
        )

    def new_distraction_extractor(
        self, *, sample_every: int = 1
    ) -> DistractionRuleFeatureExtractor:
        return DistractionRuleFeatureExtractor(
            self.distraction.thresholds,
            grace_frames=max(1, round(self.distraction.grace_frames / sample_every)),
        )

    def rgh_spec(self, fold: int) -> RGHFoldConfig:
        try:
            return self.rgh_folds[int(fold)]
        except KeyError as error:
            available = sorted(self.rgh_folds)
            raise KeyError(
                f"RGH fold {fold} not in hybrid config (available: {available})"
            ) from error

    def new_rgh_runner(self, fold: int, head: str) -> RGHHeadRunner:
        return self.rgh_spec(fold).new_runner(head)


def load_config(path: Path | str) -> HybridConfig:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing hybrid config: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))

    drowsiness = document.get("drowsiness") or {}
    folds_doc = drowsiness.get("folds") or {}
    if not folds_doc:
        raise ValueError(f"hybrid config has no drowsiness folds: {path}")
    fps = float(drowsiness.get("fps", FPS_DEFAULT))
    grace = int(drowsiness.get("grace_frames", GRACE_FRAMES))
    yawn_grace = int(drowsiness.get("yawn_grace_frames", YAWN_GRACE_FRAMES))
    folds: dict[int, DrowsinessRuleSpec] = {}
    for key, values in folds_doc.items():
        folds[int(key)] = DrowsinessRuleSpec(
            thresholds=DrowsinessThresholds.from_mapping(values),
            fps=fps,
            grace_frames=grace,
            yawn_grace_frames=yawn_grace,
        )

    distraction_doc = document.get("distraction") or {}
    distraction = DistractionRuleSpec(
        thresholds=DistractionThresholds.from_mapping(distraction_doc),
        grace_frames=int(
            distraction_doc.get("grace_frames", DISTRACTION_GRACE_FRAMES)
        ),
    )

    rgh_folds: dict[int, RGHFoldConfig] = {}
    rgh_doc = document.get("rgh") or {}
    rgh_fold_docs = rgh_doc.get("folds") or {}
    for key, values in rgh_fold_docs.items():
        rgh_folds[int(key)] = RGHFoldConfig.from_dict(int(key), values)

    return HybridConfig(
        drowsiness_folds=folds,
        distraction=distraction,
        rgh_folds=rgh_folds,
        document=document,
    )
