"""Node 1 - deterministic sensor and context aggregator.

No LLM is involved here.  This node is the zero-latency emergency path: when a
hard threshold is crossed it fills the complete CRITICAL risk and HMI payload,
then the graph routes directly to END.
"""

from __future__ import annotations

from .. import policy
from ..state import (
    DMSMetrics,
    VehicleTelemetry,
)
from ..tracing import stopwatch, trace_entry


def make_aggregator_node():
    def aggregator(state: dict) -> dict:
        with stopwatch() as elapsed:
            dms = DMSMetrics.model_validate(state["dms"])
            telemetry = VehicleTelemetry.model_validate(state["telemetry"])
            safety = policy.evaluate_safety(dms, telemetry)

            update: dict = {
                "hard_safety_override": safety.hard_safety_override,
                "safety_flags": list(safety.safety_flags),
                "deterministic_band": safety.deterministic_band.value,
                "override_reason": safety.override_reason or "",
            }

            if safety.hard_safety_override:
                risk = policy.emergency_risk(dms, safety)
                hmi = policy.emergency_hmi()
                update["risk_assessment"] = risk.model_dump(mode="json")
                update["hmi_actions"] = hmi.model_dump(mode="json")
                update["trace"] = [
                    trace_entry(
                        "aggregator",
                        elapsed(),
                        "override",
                        f"OVERRIDE: {safety.override_reason}. "
                        "LLM risk + HMI nodes bypassed.",
                    )
                ]
            else:
                update["trace"] = [
                    trace_entry(
                        "aggregator",
                        elapsed(),
                        "ok",
                        f"deterministic band {safety.deterministic_band.value}; "
                        f"flags: {', '.join(safety.safety_flags) or 'none'}",
                    )
                ]
            return update

    return aggregator
