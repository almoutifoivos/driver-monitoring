"""Node 2 - local Ollama driver-risk agent."""

from __future__ import annotations

import json

from .. import config, policy
from ..llm import StructuredClient, StructuredLLMError
from ..state import (
    DMSMetrics,
    DriverState,
    PrimaryCause,
    RiskAssessment,
    RiskLevel,
    RiskAssessment as RiskAssessmentSchema,
    SafetyEvaluation,
    VehicleTelemetry,
)
from ..tracing import stopwatch, trace_entry

RISK_SYSTEM = """You are the Driver State and Risk Agent in a production automotive cockpit.
You receive driver-monitoring metrics from a CNN and geometric fatigue pipeline,
plus vehicle telemetry. Return exactly one JSON object matching the required schema.

Driver-state guidance (driver_state), apply in this priority order:
1. DROWSY if microsleep_duration_sec >= 1.5, PERCLOS > 0.50, or cnn_drowsy_prob >= 0.70.
2. YAWNING if cnn_mouth_yawn_prob >= 0.60 or mar >= 0.50.  Yawning must win
   over DISTRACTED even when the head is turned.
3. DISTRACTED if |head_pose_yaw| >= 20 deg, geometry_distracted is true, or
   cnn_face_state is "distracted".
4. DROWSY if PERCLOS >= 0.50 or microsleep_duration_sec >= 0.8.
5. ALERT otherwise.

Do not invent evidence. Use the numeric signals above; when two states are
plausible, follow the priority order.

Risk guidance:
- LOW: alert driver, all fatigue/distraction signals low.
- MEDIUM: early fatigue (PERCLOS 0.30-0.49), sustained yawn, or head yaw 20-44 deg.
- HIGH: strong fatigue (PERCLOS >= 0.50), microsleep >= 0.8 s, or head yaw >= 45 deg.
- CRITICAL is reserved for the deterministic emergency path; do not select it here.

Primary cause guidance:
- DISTRACTION for head turn / off-road glance while eyes are open.
- FATIGUE for elevated PERCLOS or repeated yawning.
- MICROSLEEP for sustained eye closure.
- NOMINAL only when the driver is alert.

The calibrated head yaw is the deviation from the session's forward baseline.
Be concise and evidence-based. Never invent sensor values."""


def _fallback_risk(
    band: RiskLevel, dms: DMSMetrics, telemetry: VehicleTelemetry
) -> RiskAssessment:
    if band == RiskLevel.LOW:
        cause = PrimaryCause.NOMINAL
        state = DriverState.ALERT
    elif abs(dms.head_pose_yaw) >= config.YAW_DISTRACTION_DEG or dms.geometry_distracted:
        cause = PrimaryCause.DISTRACTION
        state = DriverState.DISTRACTED
    elif dms.microsleep_duration_sec >= config.MICROSLEEP_HIGH_SEC:
        cause = PrimaryCause.MICROSLEEP
        state = DriverState.DROWSY
    elif dms.cnn_mouth_yawn_prob >= config.CNN_YAWN_MEDIUM:
        cause = PrimaryCause.FATIGUE
        state = DriverState.YAWNING
    else:
        cause = PrimaryCause.FATIGUE
        state = DriverState.DROWSY
    return RiskAssessment(
        driver_state=state,
        risk_level=band,
        primary_cause=cause,
        reasoning=(
            "Deterministic fallback: Ollama was unavailable or returned invalid "
            f"JSON. Sensor band={band.value}; speed={telemetry.vehicle_speed_kmh:.0f} km/h."
        ),
    )


def make_risk_node(client: StructuredClient):
    def risk_evaluator(state: dict) -> dict:
        with stopwatch() as elapsed:
            dms = DMSMetrics.model_validate(state["dms"])
            telemetry = VehicleTelemetry.model_validate(state["telemetry"])
            safety = SafetyEvaluation(
                hard_safety_override=bool(state.get("hard_safety_override")),
                safety_flags=list(state.get("safety_flags", [])),
                deterministic_band=RiskLevel(state.get("deterministic_band", "LOW")),
                override_cause=None,
                override_reason=state.get("override_reason") or None,
            )

            # Defensive guard: the conditional edge should have prevented this.
            if safety.hard_safety_override:
                risk = policy.emergency_risk(dms, safety)
                return {
                    "risk_assessment": risk.model_dump(mode="json"),
                    "llm_calls": 0,
                    "llm_parse_retries": 0,
                    "llm_failures": 0,
                    "trace": [
                        trace_entry(
                            "risk_evaluator",
                            elapsed(),
                            "skipped",
                            "hard_safety_override was set; LLM not called",
                        )
                    ],
                }

            context = {
                "dms": dms.model_dump(mode="json"),
                "vehicle": telemetry.model_dump(mode="json"),
                "deterministic_sensor_band": safety.deterministic_band.value,
                "safety_flags": safety.safety_flags,
            }
            user = (
                "Evaluate this tick.\n"
                + json.dumps(context, indent=2)
                + "\n\nReturn JSON with keys: driver_state, risk_level, "
                "primary_cause, reasoning."
            )

            calls = 1
            retries = 0
            failures = 0
            last_raw = ""
            status = "ok"
            try:
                result = client.structured(RiskAssessmentSchema, RISK_SYSTEM, user)
                llm_risk = RiskAssessment.model_validate(result.value.model_dump())
                retries = result.retries
                last_raw = result.raw
                note = (
                    f"Ollama {client.model_name}: {llm_risk.risk_level.value}/"
                    f"{llm_risk.primary_cause.value}; retries={retries}"
                )
            except StructuredLLMError as error:
                failures = 1
                status = "fallback"
                llm_risk = _fallback_risk(safety.deterministic_band, dms, telemetry)
                note = f"LLM fallback ({error}); band={safety.deterministic_band.value}"

            risk = policy.apply_risk_guardrails(llm_risk, dms, telemetry, safety)
            if risk.risk_level != llm_risk.risk_level or risk.primary_cause != llm_risk.primary_cause:
                note += (
                    f"; guardrail -> {risk.risk_level.value}/"
                    f"{risk.primary_cause.value}"
                )

            update: dict = {
                "risk_assessment": risk.model_dump(mode="json"),
                "llm_calls": calls,
                "llm_parse_retries": retries,
                "llm_failures": failures,
                "llm_last_raw": last_raw,
                "trace": [trace_entry("risk_evaluator", elapsed(), status, note)],
            }
            return update

    return risk_evaluator
