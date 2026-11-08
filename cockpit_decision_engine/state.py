"""Strongly typed schemas and the LangGraph state definition."""

from __future__ import annotations

import operator
from enum import Enum
from typing import Annotated, Literal, Optional, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class PrimaryCause(str, Enum):
    DISTRACTION = "DISTRACTION"
    MICROSLEEP = "MICROSLEEP"
    FATIGUE = "FATIGUE"
    NOMINAL = "NOMINAL"


class DriverState(str, Enum):
    ALERT = "ALERT"
    DISTRACTED = "DISTRACTED"
    DROWSY = "DROWSY"
    YAWNING = "YAWNING"


class HudVisualAlert(str, Enum):
    NONE = "NONE"
    INFO_YELLOW = "INFO_YELLOW"
    WARNING_RED = "WARNING_RED"
    CRITICAL_FLASH = "CRITICAL_FLASH"


class AudioWarning(str, Enum):
    NONE = "NONE"
    CHIME_LOW = "CHIME_LOW"
    CHIME_HIGH = "CHIME_HIGH"
    CONTINUOUS_ALARM = "CONTINUOUS_ALARM"


class DMSMetrics(BaseModel):
    """One decision tick of driver-monitoring signals.

    ``head_pose_yaw`` is the calibrated deviation from the session's forward
    baseline (degrees).  ``raw_head_pose_yaw`` keeps the camera reading for
    traceability.  ``cnn_face_state`` is the fused state used by the decision
    layer; ``cnn_state_raw`` is the untouched four-class prediction.
    """

    model_config = ConfigDict(extra="ignore")

    ear: float = Field(ge=0.0, le=2.0)
    mar: float = Field(ge=0.0, le=5.0)
    perclos: float = Field(ge=0.0, le=1.0)
    microsleep_duration_sec: float = Field(ge=0.0)
    head_pose_yaw: float
    cnn_face_state: Literal[
        "alert", "distracted", "drowsy", "yawning", "no_face", "unknown"
    ] = "alert"
    cnn_eye_closed_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    cnn_mouth_yawn_prob: float = Field(default=0.0, ge=0.0, le=1.0)

    # Diagnostics that make the real-video fusion explicit.
    cnn_drowsy_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    cnn_distracted_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    geometry_distracted: bool = False
    raw_head_pose_yaw: Optional[float] = None
    cnn_state_raw: Optional[str] = None

    @field_validator("cnn_face_state", mode="before")
    @classmethod
    def normalise_face_state(cls, value: object) -> str:
        text = str(value or "unknown").strip().lower()
        return text if text in {
            "alert", "distracted", "drowsy", "yawning", "no_face", "unknown"
        } else "unknown"


class VehicleTelemetry(BaseModel):
    model_config = ConfigDict(extra="ignore")

    vehicle_speed_kmh: float = Field(ge=0.0, le=400.0)
    lane_departure_warning: bool = False
    time_of_day: str = "daytime"


class RiskAssessment(BaseModel):
    """Structured output of the driver-risk agent.

    ``driver_state`` is the agent's determination of the driver's state, using
    the same vocabulary as the CNN and EAR/MAR pipelines, so all three methods
    can be compared on the same held-out frames.
    """

    model_config = ConfigDict(extra="ignore")

    driver_state: DriverState
    risk_level: RiskLevel
    primary_cause: PrimaryCause
    reasoning: str = Field(min_length=1, max_length=600)


class HMIActions(BaseModel):
    """Structured output of the cockpit HMI agent."""

    model_config = ConfigDict(extra="ignore")

    hud_visual_alert: HudVisualAlert
    audio_warning: AudioWarning
    ui_suppression_active: bool
    ambient_light_color: str = Field(min_length=1, max_length=40)
    haptic_seat_vibration: bool


class SafetyEvaluation(BaseModel):
    hard_safety_override: bool
    safety_flags: list[str]
    deterministic_band: RiskLevel
    override_cause: Optional[PrimaryCause] = None
    override_reason: Optional[str] = None


class NodeTrace(TypedDict):
    node: str
    status: str
    latency_ms: float
    note: str


class CockpitState(TypedDict, total=False):
    scenario_name: str
    source: str
    provenance: dict

    dms: dict
    telemetry: dict

    hard_safety_override: bool
    safety_flags: list[str]
    deterministic_band: str
    override_reason: str
    risk_assessment: dict
    hmi_actions: dict

    trace: Annotated[list[NodeTrace], operator.add]
    llm_calls: Annotated[int, operator.add]
    llm_parse_retries: Annotated[int, operator.add]
    llm_failures: Annotated[int, operator.add]
    llm_last_raw: str


RISK_ORDER = {
    RiskLevel.LOW: 0,
    RiskLevel.MEDIUM: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}


def max_risk(left: RiskLevel, right: RiskLevel) -> RiskLevel:
    return left if RISK_ORDER[left] >= RISK_ORDER[right] else right
