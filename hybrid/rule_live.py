"""Streaming version of the final rule-based system, for live use.

Runs the two frozen branches that are reported in the thesis, frame by frame:

* drowsiness: causal EAR/MAR features -> two logistic rule experts -> decoder,
  stepped at the 3 fps rate it was tuned on;
* distraction: head-pose rule (yaw and pitch from solvePnP) OR face lost,
  stepped at the native frame rate.  The mouth is not used.

``mouth_cue=True`` gives the earlier distraction rule, head pose OR mouth
activity, with its own thresholds.  No current system uses it; it only
reproduces the earlier results (``src/rule_pose_mouth.py``).  There a yawn also opens the mouth, so the mouth cue
is ignored once the yawning alarm has lasted ``YAWN_SUPPRESS_AFTER_S``. The delay
matters: talking sets off short yawning alarms, and ignoring the mouth at once
loses far more real detections. It was fixed during development, not selected
per fold; ``suppress_yawns=False`` turns it off.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from .alarm import AlarmRule, Alarms
from .config import load_config
from .features import CausalScalarCalibrator, DrowsinessRuleFeatureExtractor
from .monitor import (
    DISTRACTION_GRACE_FRAMES,
    DistractionMonitor,
    DistractionThresholds,
)
from .policy import DistractionSignal, DrowsinessSignal
from .rgh import (
    BinaryDecoder,
    DecoderParams,
    RuleExpertModel,
    drowsiness_state_from_alarms,
    rule_valid_from_features,
)

EXPERIMENTS = Path(__file__).resolve().parents[1] / "deep-learning-model" / "experiments"
HYBRID_CONFIG = EXPERIMENTS / "hybrid" / "config.json"
DROWSINESS_CONFIG = EXPERIMENTS / "rule_based_cv" / "rule_features" / "selected_config.json"
DISTRACTION_CONFIG = EXPERIMENTS / "rule_based_cv" / "distraction" / "head_pose_rule.json"
# Earlier head pose OR mouth rule, kept to reproduce its results.
POSE_MOUTH_CONFIG = EXPERIMENTS / "rule_based_cv" / "distraction" / "pose_mouth_rule.json"
FOLDS_PATH = EXPERIMENTS / "whole_frame_multilabel" / "folds.json"

DEFAULT_FOLD = 4  # same deployment fold as the hybrid
DECISION_FPS = 3.0
YAWN_SUPPRESS_AFTER_S = 1.0
NAN = float("nan")


def fold_for_video(path: str | Path) -> int | None:
    """Fold that held this DMD driver out, or None for any other video."""
    match = re.match(r"(g[A-Z]_\d+)_s\d+_", Path(path).name)
    if match is None:
        return None
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))["folds"]
    for fold, split in folds.items():
        if match.group(1) in split["test_drivers"]:
            return int(fold)
    return None


class MouthActivityMonitor:
    """Mouth opening relative to the driver's own neutral, with a hold."""

    def __init__(self, threshold: float, hold_s: float, min_duration_s: float) -> None:
        self.threshold = float(threshold)
        self.hold_s = float(hold_s)
        self.min_duration_s = float(min_duration_s)
        self.calibrator = CausalScalarCalibrator(
            warmup_s=10.0, min_samples=30, scale_floor=0.05
        )
        self.mar_z = NAN
        self._last_high: float | None = None
        self._start: float | None = None

    def clear(self) -> None:
        """Drop the active state but keep the driver's calibration."""
        self._last_high = self._start = None

    def update(self, time_s: float, mar: float) -> bool:
        self.calibrator.update(time_s, mar)
        self.mar_z = NAN
        if not math.isfinite(mar):
            self.clear()
            return False
        state = self.calibrator.snapshot(time_s)
        self.mar_z = (mar - state["center"]) / state["scale"]
        if self.mar_z > self.threshold:
            self._last_high = time_s
        if self._last_high is None or time_s - self._last_high > self.hold_s + 1e-9:
            self._start = None
            return False
        if self._start is None:
            self._start = time_s
        return time_s - self._start >= self.min_duration_s - 1e-9


@dataclass(frozen=True)
class RuleOutput:
    state: str  # alert / drowsy / yawning
    p_drowsy: float
    p_yawning: float
    distracted: bool
    pose_active: bool
    mouth_active: bool  # always False without the mouth cue
    face_lost: bool
    mar_z: float  # NaN without the mouth cue
    cues: DrowsinessSignal
    pose: DistractionSignal
    alarms: Alarms  # shared alarm rule, counted on the 3 fps decision frames


class RuleBasedSystem:
    """Both frozen rule branches for one video stream.

    ``fps`` is the frame rate of the video.  With ``sample_every=10`` only every
    10th frame is passed to ``update``; the grace periods are counted in frames,
    so they are shortened to last equally long.  The reported detection results
    use every frame.
    """

    def __init__(
        self,
        fold: int = DEFAULT_FOLD,
        *,
        fps: float = 29.76,
        sample_every: int = 1,
        mouth_cue: bool = False,
        suppress_yawns: bool = True,
    ) -> None:
        self.fold = int(fold)
        self.suppress_yawns = bool(suppress_yawns)
        self._stride = max(1, round(float(fps) / sample_every / DECISION_FPS))
        self._frame = 0

        heads = json.loads(DROWSINESS_CONFIG.read_text(encoding="utf-8"))[
            "drowsiness"]["folds"][str(self.fold)]
        self.extractor: DrowsinessRuleFeatureExtractor = load_config(
            HYBRID_CONFIG
        ).new_drowsiness_extractor(self.fold, fps=fps, sample_every=sample_every)
        self._heads = {
            name: (
                RuleExpertModel.from_dict(heads[name]["rule_expert"]),
                BinaryDecoder(DecoderParams.from_dict(heads[name]["decoder"])),
                heads[name]["rule_expert"]["validity_feature"],
            )
            for name in ("drowsy", "yawning")
        }
        self._probability = {"drowsy": 0.0, "yawning": 0.0}
        self._alarm = {"drowsy": False, "yawning": False}

        source = POSE_MOUTH_CONFIG if mouth_cue else DISTRACTION_CONFIG
        self.params = json.loads(source.read_text(encoding="utf-8"))[
            "folds"][str(self.fold)]["params"]
        self.pose = DistractionMonitor(DistractionThresholds(
            yaw=self.params["yaw_threshold"],
            pitch=self.params["pitch_threshold"],
            duration_s=self.params["pose_dwell_s"],
            hold_s=self.params["pose_hold_s"],
        ), grace_frames=max(1, round(DISTRACTION_GRACE_FRAMES / sample_every)))
        self.mouth = MouthActivityMonitor(
            self.params["mouth_z_threshold"],
            self.params["mouth_hold_s"],
            self.params["mouth_min_duration_s"],
        ) if mouth_cue else None
        self._yawn_start: float | None = None
        self._alarm_rule = AlarmRule()
        self._alarms = Alarms()

    def update(
        self,
        time_s: float,
        *,
        face_found: bool,
        ear: float = NAN,
        mar: float = NAN,
        yaw: float = NAN,
        pitch: float = NAN,
    ) -> RuleOutput:
        time_s = float(time_s)
        if not face_found:
            ear = mar = yaw = pitch = NAN

        decide = self._frame % self._stride == 0
        self._frame += 1
        features = self.extractor.update(time_s, ear, mar, emit=decide)
        if features is not None:
            for name, (expert, decoder, validity) in self._heads.items():
                valid = rule_valid_from_features(name, features, validity)
                probability = expert.predict(features)[0] if valid else 0.0
                self._probability[name] = probability
                self._alarm[name] = decoder.update(probability)[0]

        pose = self.pose.update(time_s, face_found, yaw, pitch)
        mouth_active = (
            self.mouth is not None and self.mouth.update(time_s, float(mar)))
        if not self._alarm["yawning"]:
            self._yawn_start = None
        elif self._yawn_start is None:
            self._yawn_start = time_s
        if (
            self.mouth is not None
            and self.suppress_yawns
            and self._yawn_start is not None
            and time_s - self._yawn_start >= YAWN_SUPPRESS_AFTER_S
        ):
            self.mouth.clear()
            mouth_active = False

        state = drowsiness_state_from_alarms(
            self._alarm["drowsy"], self._alarm["yawning"]
        )
        distracted = bool(pose.raw_state or mouth_active)
        if decide:
            self._alarms = self._alarm_rule.update(
                state, distracted, face_found=face_found)

        return RuleOutput(
            state=state,
            p_drowsy=self._probability["drowsy"],
            p_yawning=self._probability["yawning"],
            distracted=distracted,
            pose_active=bool(pose.pose_distracted),
            mouth_active=bool(mouth_active),
            face_lost=bool(pose.no_face_distracted),
            mar_z=NAN if self.mouth is None else self.mouth.mar_z,
            cues=self.extractor.last_signal,
            pose=pose,
            alarms=self._alarms,
        )
