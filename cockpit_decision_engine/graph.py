"""LangGraph workflow assembly and the conditional emergency bypass."""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from .llm import StructuredClient
from .nodes import make_aggregator_node, make_hmi_node, make_risk_node
from .state import CockpitState
from .tracing import trace_entry


def route_after_aggregator(state: CockpitState) -> str:
    """The safety-critical edge.

    A hard override goes straight to END.  The risk and HMI nodes are not
    entered, so no Ollama client is constructed or invoked.
    """

    return "emergency_end" if state.get("hard_safety_override") else "risk_evaluator"


def build_graph(client: StructuredClient):
    graph = StateGraph(CockpitState)
    graph.add_node("aggregator", make_aggregator_node())
    graph.add_node("risk_evaluator", make_risk_node(client))
    graph.add_node("hmi_orchestrator", make_hmi_node(client))

    graph.set_entry_point("aggregator")
    graph.add_conditional_edges(
        "aggregator",
        route_after_aggregator,
        {
            "emergency_end": END,
            "risk_evaluator": "risk_evaluator",
        },
    )
    graph.add_edge("risk_evaluator", "hmi_orchestrator")
    graph.add_edge("hmi_orchestrator", END)
    return graph.compile()


def run_graph(
    compiled,
    *,
    scenario_name: str,
    source: str,
    dms: dict,
    telemetry: dict,
    provenance: dict | None = None,
) -> dict:
    """Execute one decision tick and normalise the trace for reporting."""

    initial: CockpitState = {
        "scenario_name": scenario_name,
        "source": source,
        "provenance": provenance or {},
        "dms": dms,
        "telemetry": telemetry,
        "trace": [],
        "llm_calls": 0,
        "llm_parse_retries": 0,
        "llm_failures": 0,
    }
    result = compiled.invoke(initial)

    override = bool(result.get("hard_safety_override"))
    seen = {entry["node"] for entry in result.get("trace", [])}

    if override:
        if "risk_evaluator" not in seen:
            result.setdefault("trace", []).append(
                trace_entry(
                    "risk_evaluator",
                    0.0,
                    "skipped",
                    "bypassed by hard_safety_override (no LLM call)",
                )
            )
        if "hmi_orchestrator" not in seen:
            result.setdefault("trace", []).append(
                trace_entry(
                    "hmi_orchestrator",
                    0.0,
                    "skipped",
                    "bypassed by hard_safety_override (no LLM call)",
                )
            )

    # Keep a stable display order regardless of the reducer merge order.
    order = {"aggregator": 0, "risk_evaluator": 1, "hmi_orchestrator": 2}
    result["trace"] = sorted(
        result.get("trace", []), key=lambda entry: order.get(entry["node"], 99)
    )
    result["graph_path"] = (
        ["aggregator", "END (hard safety bypass)"]
        if override
        else ["aggregator", "risk_evaluator", "hmi_orchestrator", "END"]
    )
    result["_override"] = override
    return result


def trace_timings(result: dict) -> dict:
    latency = {"aggregator": 0.0, "risk_evaluator": 0.0, "hmi_orchestrator": 0.0}
    for entry in result.get("trace", []):
        node = entry["node"]
        if node in latency and entry["status"] != "skipped":
            latency[node] = float(entry["latency_ms"])
    total = sum(latency.values())
    return {
        "aggregator_ms": round(latency["aggregator"], 3),
        "risk_evaluator_ms": round(latency["risk_evaluator"], 3),
        "hmi_orchestrator_ms": round(latency["hmi_orchestrator"], 3),
        "total_ms": round(total, 3),
    }
