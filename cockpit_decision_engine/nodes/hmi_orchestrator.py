"""Node 3 - local Ollama cockpit HMI agent."""

from __future__ import annotations

import json

from .. import policy
from ..llm import StructuredClient, StructuredLLMError
from ..state import (
    DMSMetrics,
    HMIActions,
    HMIActions as HMIActionsSchema,
    RiskAssessment,
    RiskLevel,
    VehicleTelemetry,
)
from ..tracing import stopwatch, trace_entry

HMI_SYSTEM = """You are the Cockpit HMI Agent in a production automotive cockpit.
Given the driver risk assessment and sensor context, choose digital-cockpit actions.
Return exactly one JSON object matching the required schema.

Policy:
- LOW: no HUD alert, no audio, no UI suppression, calm ambient light, no haptics.
- MEDIUM: INFO_YELLOW HUD, CHIME_LOW, suppress incoming call/navigation popups,
  amber ambient light, no haptics.
- HIGH distraction: INFO_YELLOW HUD, CHIME_HIGH, suppression ON, amber ambient,
  seat haptics ON.
- HIGH fatigue/microsleep: WARNING_RED HUD, CHIME_HIGH, suppression ON, red ambient,
  seat haptics ON.
- CRITICAL: CRITICAL_FLASH, CONTINUOUS_ALARM, suppression ON, bright red ambient,
  haptics ON. The deterministic path normally sets this before you are called.

Never reduce a critical alert. Keep ambient_light_color short (CALM_BLUE, AMBER,
RED, BRIGHT_RED)."""


def _fallback_hmi(risk: RiskAssessment) -> HMIActions:
    return policy.enforce_hmi_policy(risk, None, override=False)


def make_hmi_node(client: StructuredClient):
    def hmi_orchestrator(state: dict) -> dict:
        with stopwatch() as elapsed:
            risk = RiskAssessment.model_validate(state["risk_assessment"])
            dms = DMSMetrics.model_validate(state["dms"])
            telemetry = VehicleTelemetry.model_validate(state["telemetry"])
            override = bool(state.get("hard_safety_override"))

            # Defensive guard: the conditional edge should have prevented this.
            if override or risk.risk_level == RiskLevel.CRITICAL:
                hmi = policy.emergency_hmi()
                return {
                    "hmi_actions": hmi.model_dump(mode="json"),
                    "llm_calls": 0,
                    "llm_parse_retries": 0,
                    "llm_failures": 0,
                    "trace": [
                        trace_entry(
                            "hmi_orchestrator",
                            elapsed(),
                            "skipped",
                            "hard_safety_override was set; LLM not called",
                        )
                    ],
                }

            context = {
                "risk_assessment": risk.model_dump(mode="json"),
                "dms": dms.model_dump(mode="json"),
                "vehicle": telemetry.model_dump(mode="json"),
            }
            user = (
                "Select cockpit HMI actions for this decision tick.\n"
                + json.dumps(context, indent=2)
                + "\n\nReturn JSON with keys: hud_visual_alert, audio_warning, "
                "ui_suppression_active, ambient_light_color, haptic_seat_vibration."
            )

            calls = 1
            retries = 0
            failures = 0
            last_raw = ""
            status = "ok"
            try:
                result = client.structured(HMIActionsSchema, HMI_SYSTEM, user)
                llm_actions = HMIActions.model_validate(result.value.model_dump())
                retries = result.retries
                last_raw = result.raw
                note = (
                    f"Ollama {client.model_name}: {llm_actions.hud_visual_alert.value}/"
                    f"{llm_actions.audio_warning.value}; retries={retries}"
                )
            except StructuredLLMError as error:
                failures = 1
                status = "fallback"
                llm_actions = None
                note = f"LLM fallback ({error}); deterministic HMI policy"

            hmi = policy.enforce_hmi_policy(risk, llm_actions, override=False)
            if llm_actions is not None and hmi.model_dump() != llm_actions.model_dump():
                note += f"; guardrail -> {hmi.hud_visual_alert.value}/{hmi.audio_warning.value}"

            update: dict = {
                "hmi_actions": hmi.model_dump(mode="json"),
                "llm_calls": calls,
                "llm_parse_retries": retries,
                "llm_failures": failures,
                "llm_last_raw": last_raw,
                "trace": [trace_entry("hmi_orchestrator", elapsed(), status, note)],
            }
            return update

    return hmi_orchestrator
