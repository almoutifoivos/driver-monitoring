"""Deterministic safety policy and HMI guardrails.

The LLM agents provide reasoning, but they are never the last line of defence.
Everything in this module is pure Python and unit-testable without Ollama.
"""

from __future__ import annotations

from . import config
from .state import (
    AudioWarning,
    DMSMetrics,
    DriverState,
    HMIActions,
    HudVisualAlert,
    PrimaryCause,
    RiskAssessment,
    RiskLevel,
    SafetyEvaluation,
    VehicleTelemetry,
    max_risk,
)


# --------------------------------------------------------------------------- #
# Hard safety override
# --------------------------------------------------------------------------- #
def evaluate_safety(
    dms: DMSMetrics, telemetry: VehicleTelemetry
) -> SafetyEvaluation:
    """Check the three non-negotiable emergency clauses.

    The override path must never wait for an LLM.  It returns everything the
    graph needs to jump straight to ``END``.
    """

    flags: list[str] = []
    override_cause: PrimaryCause | None = None

    if dms.microsleep_duration_sec >= config.MICROSLEEP_OVERRIDE_SEC:
        flags.append(
            f"MICROSLEEP {dms.microsleep_duration_sec:.2f}s >= "
            f"{config.MICROSLEEP_OVERRIDE_SEC:.2f}s"
        )
        override_cause = PrimaryCause.MICROSLEEP

    if dms.perclos > config.PERCLOS_OVERRIDE:
        flags.append(
            f"PERCLOS {dms.perclos:.2f} > {config.PERCLOS_OVERRIDE:.2f}"
        )
        if override_cause is None:
            override_cause = PrimaryCause.FATIGUE

    if (
        dms.cnn_eye_closed_prob >= config.EYE_CLOSED_OVERRIDE_PROB
        and telemetry.lane_departure_warning
    ):
        flags.append(
            f"EYES_CLOSED {dms.cnn_eye_closed_prob:.2f} >= "
            f"{config.EYE_CLOSED_OVERRIDE_PROB:.2f} + LANE_DEPARTURE"
        )
        if override_cause is None:
            override_cause = PrimaryCause.MICROSLEEP

    override = bool(flags)
    band = RiskLevel.CRITICAL if override else deterministic_band(dms, telemetry)

    return SafetyEvaluation(
        hard_safety_override=override,
        safety_flags=flags,
        deterministic_band=band,
        override_cause=override_cause,
        override_reason="; ".join(flags) if flags else None,
    )


def deterministic_band(
    dms: DMSMetrics, telemetry: VehicleTelemetry
) -> RiskLevel:
    """A conservative risk floor derived only from sensor values."""

    abs_yaw = abs(dms.head_pose_yaw)

    high = (
        abs_yaw >= config.YAW_HIGH_DEG
        or dms.perclos >= config.PERCLOS_HIGH
        or dms.microsleep_duration_sec >= config.MICROSLEEP_HIGH_SEC
        or (
            dms.cnn_drowsy_prob >= config.CNN_DROWSY_HIGH
            and telemetry.vehicle_speed_kmh >= config.HIGH_SPEED_KMH
        )
    )
    if high:
        return RiskLevel.HIGH

    medium = (
        abs_yaw >= config.YAW_DISTRACTION_DEG
        or dms.perclos >= config.PERCLOS_MEDIUM
        or dms.microsleep_duration_sec >= config.MICROSLEEP_MEDIUM_SEC
        or dms.cnn_drowsy_prob >= config.CNN_DROWSY_MEDIUM
        or dms.cnn_mouth_yawn_prob >= config.CNN_YAWN_MEDIUM
        or dms.mar >= config.MAR_YAWN_MEDIUM
        or dms.geometry_distracted
        or dms.cnn_face_state == "distracted"
    )
    if medium:
        return RiskLevel.MEDIUM

    return RiskLevel.LOW


def is_nominal(dms: DMSMetrics, telemetry: VehicleTelemetry) -> bool:
    """True when every signal is comfortably below every alert threshold."""

    return (
        dms.ear >= config.NOMINAL_EAR_MIN
        and dms.mar < config.MAR_YAWN_MEDIUM
        and dms.perclos < config.NOMINAL_PERCLOS_MAX
        and abs(dms.head_pose_yaw) < config.NOMINAL_YAW_MAX
        and dms.microsleep_duration_sec < config.NOMINAL_MICROSLEEP_MAX
        and dms.cnn_eye_closed_prob < config.NOMINAL_EYE_CLOSED_MAX
        and dms.cnn_drowsy_prob < config.NOMINAL_DROWSY_MAX
        and dms.cnn_mouth_yawn_prob < config.CNN_YAWN_MEDIUM
        and dms.cnn_distracted_prob < config.CNN_DISTRACTED_MEDIUM
        and not telemetry.lane_departure_warning
        and not dms.geometry_distracted
        and dms.cnn_face_state in {"alert", "unknown"}
    )


# --------------------------------------------------------------------------- #
# Risk guardrails
# --------------------------------------------------------------------------- #
def _infer_cause(
    dms: DMSMetrics, telemetry: VehicleTelemetry, llm_cause: PrimaryCause
) -> PrimaryCause:
    abs_yaw = abs(dms.head_pose_yaw)

    if dms.microsleep_duration_sec >= config.MICROSLEEP_OVERRIDE_SEC:
        return PrimaryCause.MICROSLEEP
    if dms.microsleep_duration_sec >= config.MICROSLEEP_HIGH_SEC:
        return PrimaryCause.MICROSLEEP
    # A severe head turn is an acute distraction cue.  It takes precedence
    # over a moderately elevated PERCLOS value, which is often contaminated by
    # the eye model during a turned-face segment.
    if abs_yaw >= config.YAW_HIGH_DEG and dms.perclos < config.PERCLOS_OVERRIDE:
        return PrimaryCause.DISTRACTION
    if dms.perclos >= config.PERCLOS_HIGH or dms.cnn_drowsy_prob >= config.CNN_DROWSY_HIGH:
        return PrimaryCause.FATIGUE
    if dms.perclos >= config.PERCLOS_MEDIUM and abs_yaw < config.YAW_DISTRACTION_DEG:
        return PrimaryCause.FATIGUE
    if (
        dms.cnn_mouth_yawn_prob >= config.CNN_YAWN_MEDIUM
        or dms.mar >= config.MAR_YAWN_MEDIUM
    ):
        return PrimaryCause.FATIGUE
    if (
        abs_yaw >= config.YAW_DISTRACTION_DEG
        or dms.geometry_distracted
        or dms.cnn_face_state == "distracted"
    ):
        return PrimaryCause.DISTRACTION
    return llm_cause


def infer_driver_state(
    dms: DMSMetrics,
    telemetry: VehicleTelemetry,
    llm_state: DriverState,
    final_risk: RiskLevel,
    cause: PrimaryCause,
) -> DriverState:
    """Resolve the 4-class driver state from the LLM and sensor evidence.

    The LLM is the state determiner.  This function only intervenes for a
    true emergency or a clear sensor contradiction, so it does not turn every
    noisy PERCLOS sample into a drowsy prediction.
    """

    if final_risk == RiskLevel.LOW and is_nominal(dms, telemetry):
        return DriverState.ALERT

    # Deterministic emergency has priority over everything.
    if (
        dms.microsleep_duration_sec >= config.MICROSLEEP_OVERRIDE_SEC
        or dms.perclos > config.PERCLOS_OVERRIDE
        or (
            dms.cnn_eye_closed_prob >= config.EYE_CLOSED_OVERRIDE_PROB
            and telemetry.lane_departure_warning
        )
    ):
        return DriverState.DROWSY

    # DMD labels a yawn as YAWNING even if the head is turned; strong mouth
    # evidence must not be lost to a distraction prediction.
    if (
        dms.cnn_mouth_yawn_prob >= config.CNN_YAWN_MEDIUM
        or dms.mar >= config.MAR_YAWN_MEDIUM
    ):
        return DriverState.YAWNING

    # Otherwise trust the LLM's non-alert state.
    if llm_state in {DriverState.DROWSY, DriverState.YAWNING}:
        return llm_state
    if llm_state == DriverState.DISTRACTED:
        if (
            abs(dms.head_pose_yaw) >= config.YAW_DISTRACTION_DEG
            or dms.geometry_distracted
            or dms.cnn_face_state == "distracted"
            or dms.cnn_distracted_prob >= 0.50
        ):
            return DriverState.DISTRACTED
        return DriverState.ALERT

    # The LLM said ALERT: correct only strong contradictions.
    if (
        abs(dms.head_pose_yaw) >= config.YAW_HIGH_DEG
        or dms.geometry_distracted
        or dms.cnn_face_state == "distracted"
    ):
        return DriverState.DISTRACTED
    if dms.cnn_drowsy_prob >= config.CNN_DROWSY_HIGH or dms.microsleep_duration_sec >= config.MICROSLEEP_HIGH_SEC:
        return DriverState.DROWSY
    return DriverState.ALERT


def apply_risk_guardrails(
    llm_risk: RiskAssessment,
    dms: DMSMetrics,
    telemetry: VehicleTelemetry,
    safety: SafetyEvaluation,
) -> RiskAssessment:
    """Reconcile the LLM assessment with deterministic sensor evidence."""

    if safety.hard_safety_override:
        return emergency_risk(dms, safety)

    band = safety.deterministic_band
    final = max_risk(llm_risk.risk_level, band)

    # A non-override path may be HIGH, but CRITICAL is reserved for the
    # deterministic emergency bypass.
    if final == RiskLevel.CRITICAL:
        final = RiskLevel.HIGH

    notes: list[str] = []
    if final != llm_risk.risk_level:
        notes.append(
            f"guardrail raised {llm_risk.risk_level.value} to {final.value} "
            f"(sensor band {band.value})"
        )

    if is_nominal(dms, telemetry) and final != RiskLevel.LOW:
        notes.append("nominal signal envelope clamped to LOW")
        final = RiskLevel.LOW

    if final == RiskLevel.LOW:
        cause = PrimaryCause.NOMINAL
    else:
        cause = _infer_cause(dms, telemetry, llm_risk.primary_cause)
        if cause != llm_risk.primary_cause:
            notes.append(
                f"cause corrected {llm_risk.primary_cause.value} -> {cause.value}"
            )

    state = infer_driver_state(dms, telemetry, llm_risk.driver_state, final, cause)
    if state != llm_risk.driver_state:
        notes.append(
            f"state corrected {llm_risk.driver_state.value} -> {state.value}"
        )

    reasoning = llm_risk.reasoning.strip()
    if notes:
        reasoning = f"{reasoning} | Safety guardrail: {'; '.join(notes)}."
    if len(reasoning) > 600:
        reasoning = reasoning[:597] + "..."

    return RiskAssessment(
        driver_state=state,
        risk_level=final,
        primary_cause=cause,
        reasoning=reasoning,
    )


# --------------------------------------------------------------------------- #
# Emergency pre-computed outputs
# --------------------------------------------------------------------------- #
def emergency_risk(dms: DMSMetrics, safety: SafetyEvaluation) -> RiskAssessment:
    cause = safety.override_cause or PrimaryCause.MICROSLEEP
    reason = safety.override_reason or "deterministic hard safety threshold"
    state = (
        DriverState.DISTRACTED
        if cause == PrimaryCause.DISTRACTION
        else DriverState.DROWSY
    )
    return RiskAssessment(
        driver_state=state,
        risk_level=RiskLevel.CRITICAL,
        primary_cause=cause,
        reasoning=(
            "Hard safety override triggered by deterministic thresholds: "
            f"{reason}. The LLM risk and HMI agents were bypassed."
        ),
    )


def emergency_hmi() -> HMIActions:
    return HMIActions(
        hud_visual_alert=HudVisualAlert.CRITICAL_FLASH,
        audio_warning=AudioWarning.CONTINUOUS_ALARM,
        ui_suppression_active=True,
        ambient_light_color=config.AMBIENT_BRIGHT_RED,
        haptic_seat_vibration=True,
    )


# --------------------------------------------------------------------------- #
# HMI policy
# --------------------------------------------------------------------------- #
def enforce_hmi_policy(
    risk: RiskAssessment,
    llm_actions: HMIActions | None,
    override: bool,
) -> HMIActions:
    """Apply the cockpit UX policy as a minimum contract.

    The LLM can choose a stronger response, but it cannot under-alert.  The
    distraction branch deliberately uses amber rather than red: a glance at
    the centre console is urgent, but it is not the same as an unresponsive
    driver.
    """

    if override or risk.risk_level == RiskLevel.CRITICAL:
        return emergency_hmi()

    if risk.risk_level == RiskLevel.LOW:
        return HMIActions(
            hud_visual_alert=HudVisualAlert.NONE,
            audio_warning=AudioWarning.NONE,
            ui_suppression_active=False,
            ambient_light_color=config.AMBIENT_CALM,
            haptic_seat_vibration=False,
        )

    if risk.risk_level == RiskLevel.MEDIUM:
        # Medium is the "attention advisory" tier: amber, never red.  This is
        # also what keeps a moderate distraction consistent with the cockpit
        # UX contract even if the LLM proposes a stronger alert.
        return HMIActions(
            hud_visual_alert=HudVisualAlert.INFO_YELLOW,
            audio_warning=AudioWarning.CHIME_LOW,
            ui_suppression_active=True,
            ambient_light_color=config.AMBIENT_AMBER,
            haptic_seat_vibration=False,
        )

    # HIGH (CRITICAL is handled above).
    if risk.primary_cause == PrimaryCause.DISTRACTION:
        return HMIActions(
            hud_visual_alert=HudVisualAlert.INFO_YELLOW,
            audio_warning=AudioWarning.CHIME_HIGH,
            ui_suppression_active=True,
            ambient_light_color=config.AMBIENT_AMBER,
            haptic_seat_vibration=True,
        )

    return HMIActions(
        hud_visual_alert=HudVisualAlert.WARNING_RED,
        audio_warning=AudioWarning.CHIME_HIGH,
        ui_suppression_active=True,
        ambient_light_color=config.AMBIENT_RED,
        haptic_seat_vibration=True,
    )
