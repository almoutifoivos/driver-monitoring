"""Rule-stream signal types used by the streaming rule monitors.

The reliability-gated hybrid replaces the previous hard-override arbiter:
rule monitors remain deterministic feature generators and the RGH fuses the
calibrated CNN and rule-expert probabilities in :mod:`hybrid.rgh`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DrowsinessSignal:
    """Output of :class:`hybrid.monitor.DrowsinessMonitor` at one frame."""

    valid: bool = False
    state: str = "alert"
    microsleep: bool = False
    drowsy_perclos: bool = False
    yawning: bool = False
    eyes_closed: bool = False
    perclos: float = 0.0
    reasons: tuple[str, ...] = ()

    @property
    def confirmed(self) -> bool:
        return self.valid and self.state != "alert"


@dataclass(frozen=True)
class DistractionSignal:
    """Output of :class:`hybrid.monitor.DistractionMonitor` at one frame."""

    valid: bool = False
    face_found: bool = False
    pose_distracted: bool = False
    no_face_distracted: bool = False
    raw_state: bool = False
    yaw_high: bool = False
    pitch_high: bool = False
    reasons: tuple[str, ...] = ()
    calibration_ready: bool = False
    calibration_progress: float = 0.0
    yaw_relative: float = float("nan")
    pitch_relative: float = float("nan")
    yaw_center: float = float("nan")
    pitch_center: float = float("nan")
    yaw_scale: float = float("nan")
    pitch_scale: float = float("nan")

    @property
    def confirmed(self) -> bool:
        return self.valid and self.pose_distracted
