"""Streaming rule monitors with exact parity to the existing rule code.

``DrowsinessMonitor.update`` reproduces ``src.rule_engine.simulate_arrays`` and
``DistractionMonitor.update`` reproduces ``simulate_distraction`` from
``src.rule_distraction_cv``. The only addition is that each frame's raw state
is accompanied by a ``valid`` flag and, for distraction, the pose-dwell
evidence is separated from the no-face fallback.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass
from typing import Mapping

from .policy import DistractionSignal, DrowsinessSignal

FPS_DEFAULT = 29.76
GRACE_FRAMES = 5
YAWN_GRACE_FRAMES = 5
DISTRACTION_GRACE_FRAMES = 10


def _nan_to_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")


@dataclass(frozen=True)
class DrowsinessThresholds:
    ear: float = 0.30
    mar: float = 0.60
    yawn_duration_s: float = 1.0
    microsleep_duration_s: float = 0.40
    perclos: float = 0.15
    perclos_window_s: float = 10.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> "DrowsinessThresholds":
        return cls(
            ear=float(values["ear"]),
            mar=float(values["mar"]),
            yawn_duration_s=float(values["yawn_duration_s"]),
            microsleep_duration_s=float(values["microsleep_duration_s"]),
            perclos=float(values["perclos"]),
            perclos_window_s=float(values.get("perclos_window_s", 10.0)),
        )


@dataclass(frozen=True)
class DistractionThresholds:
    yaw: float = 20.0
    pitch: float = 18.0
    duration_s: float = 1.0
    hold_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> "DistractionThresholds":
        return cls(
            yaw=float(values["yaw_threshold"]),
            pitch=float(values["pitch_threshold"]),
            duration_s=float(values["duration_s"]),
            hold_s=float(values.get("hold_s", 0.0)),
        )


class DrowsinessMonitor:
    """Causal EAR/MAR/PERCLOS/yawn monitor, one sample at a time."""

    def __init__(
        self,
        thresholds: DrowsinessThresholds,
        *,
        fps: float = FPS_DEFAULT,
        grace_frames: int = GRACE_FRAMES,
        yawn_grace_frames: int = YAWN_GRACE_FRAMES,
    ) -> None:
        self.thresholds = thresholds
        self.fps = float(fps)
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError(f"fps must be positive, got {fps!r}")
        self.grace_frames = max(1, int(grace_frames))
        self.yawn_grace_frames = max(1, int(yawn_grace_frames))
        self._dt = 1.0 / self.fps

        self._closed_start: float | None = None
        self._closed_duration = 0.0
        self._consecutive_open = 0

        self._yawn_start: float | None = None
        self._yawn_duration = 0.0
        self._consecutive_non_yawn = 0

        self._history: deque[tuple[float, bool, float]] = deque()
        self._closed_time = 0.0
        self._total_time = 0.0

    def update(self, time_s: float, ear: float, mar: float) -> DrowsinessSignal:
        thresholds = self.thresholds
        time_s = float(time_s)
        ear = _nan_to_float(ear)
        mar = _nan_to_float(mar)
        valid = not (math.isnan(ear) or math.isnan(mar))

        eyes_closed = False
        is_yawning = False

        if valid:
            eyes_closed = ear < thresholds.ear

            if eyes_closed:
                self._consecutive_open = 0
                if self._closed_start is None:
                    self._closed_start = time_s
                self._closed_duration = time_s - self._closed_start
            else:
                self._consecutive_open += 1
                if self._consecutive_open >= self.grace_frames:
                    self._closed_start = None
                    self._closed_duration = 0.0
                elif self._closed_start is not None:
                    self._closed_duration = time_s - self._closed_start

            if mar > thresholds.mar:
                self._consecutive_non_yawn = 0
                if self._yawn_start is None:
                    self._yawn_start = time_s
                self._yawn_duration = time_s - self._yawn_start
                is_yawning = self._yawn_duration > thresholds.yawn_duration_s
            else:
                self._consecutive_non_yawn += 1
                if self._consecutive_non_yawn >= self.yawn_grace_frames:
                    self._yawn_start = None
                    self._yawn_duration = 0.0
                    is_yawning = False
                elif self._yawn_start is not None:
                    self._yawn_duration = time_s - self._yawn_start
                    is_yawning = self._yawn_duration > thresholds.yawn_duration_s

            self._history.append((time_s, eyes_closed, self._dt))
            self._total_time += self._dt
            if eyes_closed:
                self._closed_time += self._dt
        else:
            self._closed_start = None
            self._closed_duration = 0.0
            self._consecutive_open = self.grace_frames
            self._yawn_start = None
            self._yawn_duration = 0.0
            self._consecutive_non_yawn = self.yawn_grace_frames
            is_yawning = False

        cutoff = time_s - thresholds.perclos_window_s
        while self._history and self._history[0][0] < cutoff:
            _, was_closed, duration = self._history.popleft()
            self._total_time -= duration
            if was_closed:
                self._closed_time -= duration

        perclos = (
            self._closed_time / self._total_time
            if self._total_time > 1e-12
            else 0.0
        )
        microsleep = self._closed_duration > thresholds.microsleep_duration_s
        drowsy_perclos = perclos >= thresholds.perclos

        if is_yawning:
            state = "yawning"
        elif microsleep or drowsy_perclos:
            state = "drowsy"
        else:
            state = "alert"

        reasons: list[str] = []
        if state != "alert":
            if state == "yawning":
                reasons.append("yawn")
            if microsleep:
                reasons.append("microsleep")
            if drowsy_perclos:
                reasons.append("perclos")

        return DrowsinessSignal(
            valid=valid,
            state=state,
            microsleep=bool(microsleep),
            drowsy_perclos=bool(drowsy_perclos),
            yawning=bool(is_yawning),
            eyes_closed=bool(eyes_closed),
            perclos=float(perclos),
            reasons=tuple(reasons),
        )


class DistractionMonitor:
    """Causal yaw/pitch dwell monitor, one native frame at a time."""

    def __init__(
        self,
        thresholds: DistractionThresholds,
        *,
        grace_frames: int = DISTRACTION_GRACE_FRAMES,
    ) -> None:
        self.thresholds = thresholds
        self.grace_frames = max(1, int(grace_frames))
        self._start: float | None = None
        self._consecutive_non = self.grace_frames
        self._face_lost_start: float | None = None
        self._triggered = False
        self._last_high_time: float | None = None

    def update(
        self,
        time_s: float,
        face_found: bool,
        yaw: float = float("nan"),
        pitch: float = float("nan"),
    ) -> DistractionSignal:
        thresholds = self.thresholds
        time_s = float(time_s)
        face_found = bool(face_found)
        pose_distracted = False
        no_face_distracted = False
        yaw_high = False
        pitch_high = False
        valid = False
        yaw_value = _nan_to_float(yaw)
        pitch_value = _nan_to_float(pitch)
        hold_s = max(0.0, float(getattr(thresholds, "hold_s", 0.0)))

        if face_found:
            self._face_lost_start = None
            pose_ok = not (math.isnan(yaw_value) or math.isnan(pitch_value))
            valid = pose_ok
            if pose_ok:
                yaw_high = abs(yaw_value) > thresholds.yaw
                pitch_high = abs(pitch_value) > thresholds.pitch
            high = bool(pose_ok and (yaw_high or pitch_high))
            if high:
                self._consecutive_non = 0
                self._last_high_time = time_s
                if self._start is None:
                    self._start = time_s
                pose_distracted = (time_s - self._start) > thresholds.duration_s
                if pose_distracted:
                    self._triggered = True
            else:
                self._consecutive_non += 1
                if self._consecutive_non >= self.grace_frames:
                    self._start = None
                    pose_distracted = False
                elif self._start is not None:
                    pose_distracted = (time_s - self._start) > thresholds.duration_s
                    if pose_distracted:
                        self._triggered = True
                if (
                    hold_s > 0.0
                    and self._triggered
                    and self._last_high_time is not None
                    and (time_s - self._last_high_time) <= hold_s
                ):
                    pose_distracted = True
                if (
                    self._start is None
                    and (
                        hold_s <= 0.0
                        or self._last_high_time is None
                        or (time_s - self._last_high_time) > hold_s
                    )
                ):
                    self._triggered = False
        else:
            if self._face_lost_start is None:
                self._face_lost_start = time_s
            else:
                no_face_distracted = (
                    time_s - self._face_lost_start
                ) > thresholds.duration_s
            self._start = None
            self._consecutive_non = self.grace_frames
            pose_distracted = False
            valid = False
            self._triggered = False
            self._last_high_time = None

        if not pose_distracted:
            reasons: tuple[str, ...] = ()
        elif yaw_high or pitch_high:
            reasons = tuple(
                name for name, active in (("yaw", yaw_high), ("pitch", pitch_high))
                if active
            )
        else:
            reasons = ("dwell_grace",)

        return DistractionSignal(
            valid=valid,
            face_found=face_found,
            pose_distracted=bool(pose_distracted),
            no_face_distracted=bool(no_face_distracted),
            raw_state=bool(pose_distracted or no_face_distracted),
            yaw_high=bool(yaw_high),
            pitch_high=bool(pitch_high),
            reasons=reasons,
        )


class RelativeDistractionMonitor:
    """Causal calibrated relative-pose dwell monitor, one frame at a time.

    Uses the shared :class:`hybrid.features.CausalPoseCalibrator`: the rule
    compares ``|yaw - baseline_yaw|`` and ``|pitch - baseline_pitch|`` against
    the thresholds, preserving the absolute monitor's grace/dwell logic and
    no-face fallback.  During warm-up the expanding median is used; after
    warm-up the neutral center/scale are frozen (with slow quiet-frame drift).
    """

    def __init__(
        self,
        thresholds: DistractionThresholds,
        *,
        grace_frames: int = DISTRACTION_GRACE_FRAMES,
        calibrator=None,
        baseline_warmup_s: float = 10.0,
        baseline_min_samples: int = 30,
        calibration_fallback=None,
    ) -> None:
        self.thresholds = thresholds
        self.grace_frames = max(1, int(grace_frames))
        if calibrator is None:
            from .features import CausalPoseCalibrator
            calibrator = CausalPoseCalibrator(
                warmup_s=baseline_warmup_s,
                min_samples=baseline_min_samples,
                fallback=calibration_fallback,
            )
        self.calibrator = calibrator
        self._start: float | None = None
        self._consecutive_non = self.grace_frames
        self._face_lost_start: float | None = None
        self._triggered = False
        self._last_high_time: float | None = None

    def calibration_state(self, time_s: float) -> dict:
        state = self.calibrator.snapshot(float(time_s))
        return {
            "calibration_ready": bool(state["ready"]),
            "calibration_progress": float(state["calibration_progress"]),
            "yaw_center": state["yaw_center"],
            "pitch_center": state["pitch_center"],
            "yaw_scale": state["yaw_scale"],
            "pitch_scale": state["pitch_scale"],
        }

    def update(
        self,
        time_s: float,
        face_found: bool,
        yaw: float = float("nan"),
        pitch: float = float("nan"),
    ) -> DistractionSignal:
        thresholds = self.thresholds
        time_s = float(time_s)
        face_found = bool(face_found)
        yaw_value = _nan_to_float(yaw)
        pitch_value = _nan_to_float(pitch)
        self.calibrator.update(time_s, face_found, yaw_value, pitch_value)
        state = self.calibrator.snapshot(time_s)
        center_yaw = state["yaw_center"]
        center_pitch = state["pitch_center"]
        yaw_scale = state["yaw_scale"]
        pitch_scale = state["pitch_scale"]

        pose_distracted = False
        no_face_distracted = False
        yaw_high = False
        pitch_high = False
        valid = False
        yaw_rel = float("nan")
        pitch_rel = float("nan")
        hold_s = max(0.0, float(getattr(thresholds, "hold_s", 0.0)))

        if face_found:
            self._face_lost_start = None
            pose_ok = math.isfinite(yaw_value) and math.isfinite(pitch_value)
            valid = pose_ok
            if (
                pose_ok
                and center_yaw is not None
                and center_pitch is not None
            ):
                yaw_rel = yaw_value - float(center_yaw)
                pitch_rel = pitch_value - float(center_pitch)
                yaw_high = abs(yaw_rel) > thresholds.yaw
                pitch_high = abs(pitch_rel) > thresholds.pitch
            high = bool(pose_ok and (yaw_high or pitch_high))
            if high:
                self._consecutive_non = 0
                self._last_high_time = time_s
                if self._start is None:
                    self._start = time_s
                pose_distracted = (time_s - self._start) > thresholds.duration_s
                if pose_distracted:
                    self._triggered = True
            else:
                self._consecutive_non += 1
                if self._consecutive_non >= self.grace_frames:
                    self._start = None
                    pose_distracted = False
                elif self._start is not None:
                    pose_distracted = (time_s - self._start) > thresholds.duration_s
                    if pose_distracted:
                        self._triggered = True
                if (
                    hold_s > 0.0
                    and self._triggered
                    and self._last_high_time is not None
                    and (time_s - self._last_high_time) <= hold_s
                ):
                    pose_distracted = True
                if (
                    self._start is None
                    and (
                        hold_s <= 0.0
                        or self._last_high_time is None
                        or (time_s - self._last_high_time) > hold_s
                    )
                ):
                    self._triggered = False
        else:
            if self._face_lost_start is None:
                self._face_lost_start = time_s
            else:
                no_face_distracted = (
                    time_s - self._face_lost_start
                ) > thresholds.duration_s
            self._start = None
            self._consecutive_non = self.grace_frames
            pose_distracted = False
            valid = False
            self._triggered = False
            self._last_high_time = None

        if not pose_distracted:
            reasons: tuple[str, ...] = ()
        elif yaw_high or pitch_high:
            reasons = tuple(
                name for name, active in (("yaw", yaw_high), ("pitch", pitch_high))
                if active
            )
        else:
            reasons = ("dwell_grace",)

        def _as_float(value) -> float:
            return float(value) if value is not None else float("nan")

        return DistractionSignal(
            valid=valid,
            face_found=face_found,
            pose_distracted=bool(pose_distracted),
            no_face_distracted=bool(no_face_distracted),
            raw_state=bool(pose_distracted or no_face_distracted),
            yaw_high=bool(yaw_high),
            pitch_high=bool(pitch_high),
            reasons=reasons,
            calibration_ready=bool(state["ready"]),
            calibration_progress=float(state["calibration_progress"]),
            yaw_relative=yaw_rel,
            pitch_relative=pitch_rel,
            yaw_center=_as_float(center_yaw),
            pitch_center=_as_float(center_pitch),
            yaw_scale=_as_float(yaw_scale),
            pitch_scale=_as_float(pitch_scale),
        )
