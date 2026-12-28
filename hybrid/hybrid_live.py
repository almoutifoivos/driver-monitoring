"""Streaming reliability-gated hybrid (CNN + live rule system).

``HybridSystem`` is the CNN + rules counterpart of
:class:`hybrid.rule_live.RuleBasedSystem`.  It holds everything except the
detector and the network, so the live script and the tests run the same code:

* the rule side is the live rule system: its head-pose cues are inputs of the
  distraction rule expert, and its parameters are checked against the ones the
  fusion was trained with.  Like that system's distraction branch, the expert
  uses head pose only: no mouth, eye or gaze input;
* CNN and rules available: both are combined, with the reliability gate for
  drowsy and yawning and one fixed CNN weight for distraction;
* CNN missing (for example no mouth crop): the rules decide alone;
* rules missing: the CNN decides alone;
* both missing: the alarms are released, and losing the face is reported as
  distraction, as the live rule system does.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from .alarm import AlarmRule, Alarms
from .config import HybridConfig
from .features import DISTRACTION_LIVE_RULE_FEATURES
from .rgh import HEADS, drowsiness_state_from_alarms
from .rule_live import (
    DEFAULT_FOLD,
    DISTRACTION_CONFIG,
    RuleBasedSystem,
    RuleOutput,
    fold_for_video,
)

NAN = float("nan")


def resolve_fold(video: str | Path | None, requested: int | None = None) -> int:
    """Requested fold, else the fold that held this DMD driver out, else 4."""
    if requested is not None:
        return int(requested)
    held_out = fold_for_video(video) if video is not None else None
    return DEFAULT_FOLD if held_out is None else held_out


def live_distraction_params(fold: int) -> dict[str, float]:
    """Head-pose parameters of the live rule system for one fold."""
    document = json.loads(DISTRACTION_CONFIG.read_text(encoding="utf-8"))
    params = document["folds"][str(int(fold))]["params"]
    return {name: float(value) for name, value in params.items()}


def live_rule_features(output: RuleOutput) -> dict[str, float]:
    """Live rule cues in the form used by the distraction rule expert."""
    values = (output.pose_active, output.distracted)
    return {
        name: float(bool(value))
        for name, value in zip(DISTRACTION_LIVE_RULE_FEATURES, values)
    }


def check_rule_sync(config: HybridConfig, fold: int) -> None:
    """Stop if the live rules changed after the fusion was trained on them."""
    document = config.document["rgh"]["folds"][str(int(fold))]
    trained_with = document.get("live_rule_params")
    if trained_with is None:
        return  # archived configs from before the live rules were an input
    if trained_with != live_distraction_params(fold):
        raise ValueError(
            f"fold {fold}: the live rule parameters changed since the hybrid "
            "was trained; rerun src/rgh_build_features.py and "
            "src/rgh_select.py --apply"
        )


# The gate sees "score - reference" and was trained with this reference in every
# fold.  The CNN's own per-fold threshold must not replace it: that would shift
# the gate's input.
DISTRACTION_MARGIN_REFERENCE = 0.59


@dataclass(frozen=True)
class CnnScore:
    """One head's CNN output at a sampled frame."""

    raw_prob: float
    smooth_prob: float
    score: float
    threshold: float


@dataclass(frozen=True)
class HybridOutput:
    state: str  # alert / drowsy / yawning
    distracted: bool
    face_lost: bool
    cnn_available: bool
    heads: Mapping[str, Mapping[str, object]]
    rule: RuleOutput
    alarms: Alarms  # shared alarm rule on the final decisions


class HybridSystem:
    """CNN + live rules for one video stream.

    With ``sample_every=10`` only every 10th frame is passed to ``update``, so the
    rules see the same 3 frames per second as the CNN.  The fusion was trained
    with rules on every frame.
    """

    def __init__(
        self,
        config: HybridConfig,
        fold: int = DEFAULT_FOLD,
        *,
        fps: float = 29.76,
        sample_every: int = 1,
        view_gates: Sequence[float] | None = None,
    ) -> None:
        check_rule_sync(config, fold)
        self.fold = int(fold)
        self.view_gates = list(view_gates) if view_gates is not None else None
        self.rules = RuleBasedSystem(
            self.fold, fps=fps, sample_every=sample_every)
        self.drowsiness = config.new_drowsiness_extractor(
            self.fold, fps=fps, sample_every=sample_every)
        self.distraction = config.new_distraction_extractor(sample_every=sample_every)
        self.runners = {
            head: config.new_rgh_runner(self.fold, head) for head in HEADS
        }
        self.last_rule: RuleOutput | None = None
        self._alarm_rule = AlarmRule()

    def update(
        self,
        time_s: float,
        *,
        face_found: bool,
        ear: float = NAN,
        mar: float = NAN,
        yaw: float = NAN,
        pitch: float = NAN,
        gaze_x: float = NAN,
        gaze_y: float = NAN,
        sample: bool = False,
        cnn: Mapping[str, CnnScore] | None = None,
        has_eye: bool = True,
        has_mouth: bool = True,
        has_face: bool = True,
    ) -> HybridOutput | None:
        """Feed one native frame; returns a decision on sampled frames only."""
        time_s = float(time_s)
        if not face_found:
            ear = mar = yaw = pitch = gaze_x = gaze_y = NAN
        rule = self.rules.update(
            time_s, face_found=face_found, ear=ear, mar=mar, yaw=yaw, pitch=pitch,
        )
        self.last_rule = rule
        drowsy_features = self.drowsiness.update(time_s, ear, mar, emit=sample)
        distraction_features = self.distraction.update(
            time_s, face_found, yaw, pitch, ear=ear, mar=mar, emit=sample,
            gaze_x=gaze_x, gaze_y=gaze_y,
        )
        if not sample:
            return None

        features = {
            "drowsy": drowsy_features,
            "yawning": drowsy_features,
            "distracted": {**distraction_features, **live_rule_features(rule)},
        }
        heads = {}
        for head, runner in self.runners.items():
            score = cnn[head] if cnn is not None else CnnScore(NAN, NAN, NAN, NAN)
            heads[head] = runner.step(
                time_s,
                raw_prob=score.raw_prob,
                smooth_prob=score.smooth_prob,
                score=score.score,
                threshold=(DISTRACTION_MARGIN_REFERENCE if head == "distracted"
                           else score.threshold),
                rule_features=features[head],
                has_eye=has_eye,
                has_mouth=has_mouth,
                has_face=has_face,
                view_gates=self.view_gates if head == "distracted" else None,
                cnn_available=cnn is not None,
            )
        # A CNN score means the face was found, so it is not lost.
        face_lost = bool(rule.face_lost and cnn is None)
        state = drowsiness_state_from_alarms(
            bool(heads["drowsy"]["alarm"]), bool(heads["yawning"]["alarm"])
        )
        distracted = bool(heads["distracted"]["alarm"]) or face_lost
        return HybridOutput(
            state=state,
            distracted=distracted,
            face_lost=face_lost,
            cnn_available=cnn is not None,
            heads=heads,
            rule=rule,
            alarms=self._alarm_rule.update(
                state, distracted, face_found=face_found or cnn is not None),
        )


__all__ = [
    "CnnScore",
    "HybridOutput",
    "HybridSystem",
    "check_rule_sync",
    "live_distraction_params",
    "live_rule_features",
    "resolve_fold",
]
