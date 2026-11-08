"""Entrypoint for the cockpit decision engine.

Examples::

    venv-agents\\Scripts\\python.exe -m cockpit_decision_engine.main --source both
    venv-agents\\Scripts\\python.exe -m cockpit_decision_engine.main --source real --refresh
    venv-agents\\Scripts\\python.exe -m cockpit_decision_engine.main --source both --no-llm
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from . import config
from .graph import build_graph, run_graph, trace_timings
from .ingest.real_video import (
    ensure_real_data,
    get_real_scenario,
    timeline_ticks,
)
from .ingest.synthetic import get_synthetic_scenario
from .llm import (
    FakeStructuredClient,
    OllamaStructuredClient,
    StructuredClient,
    check_ollama,
)
from .state import (
    AudioWarning,
    DriverState,
    HMIActions,
    HudVisualAlert,
    PrimaryCause,
    RiskAssessment,
    RiskLevel,
)
from .tracing import (
    evaluate_expectations,
    render_scenario,
    render_summary,
    utc_now,
    write_json_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=["both", "synthetic", "real"],
        default="both",
        help="Which scenario family to run.",
    )
    parser.add_argument(
        "--scenario", choices=["all", "A", "B", "C"], default="all"
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Use the deterministic guardrail client instead of Ollama.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-run the real CNN/MediaPipe extraction for all windows.",
    )
    parser.add_argument(
        "--no-timeline",
        action="store_true",
        help="Skip the real-video 1 s timeline (fewer LLM calls).",
    )
    parser.add_argument("--model", default=None, help="Override the Ollama model name.")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Report path (default: outputs/cockpit_decision_engine/report_<time>.json)",
    )
    return parser.parse_args()


def _heuristic_client() -> StructuredClient:
    """Offline client: emits LOW/NONE and lets the guardrails do the work."""

    return FakeStructuredClient(
        responses={
            RiskAssessment: RiskAssessment(
                driver_state=DriverState.ALERT,
                risk_level=RiskLevel.LOW,
                primary_cause=PrimaryCause.NOMINAL,
                reasoning="Offline heuristic baseline; deterministic guardrails apply.",
            ),
            HMIActions: HMIActions(
                hud_visual_alert=HudVisualAlert.NONE,
                audio_warning=AudioWarning.NONE,
                ui_suppression_active=False,
                ambient_light_color=config.AMBIENT_CALM,
                haptic_seat_vibration=False,
            ),
        }
    )


def _record(
    *,
    key: str,
    scenario: dict,
    result: dict,
    timeline: list[dict] | None = None,
) -> dict:
    timings = trace_timings(result)
    return {
        "key": key,
        "name": scenario["name"],
        "source": scenario["source"],
        "provenance": scenario.get("provenance", {}),
        "input": {
            "dms": scenario["dms"],
            "telemetry": scenario["telemetry"],
            "derived": {
                "deterministic_band": result.get("deterministic_band"),
                "safety_flags": result.get("safety_flags", []),
                "override_reason": result.get("override_reason", ""),
            },
        },
        "output": {
            "hard_safety_override": bool(result.get("hard_safety_override")),
            "risk_assessment": result.get("risk_assessment"),
            "hmi_actions": result.get("hmi_actions"),
            "safety_flags": result.get("safety_flags", []),
            "deterministic_band": result.get("deterministic_band"),
        },
        "trace": result.get("trace", []),
        "graph_path": result.get("graph_path", []),
        "timings": timings,
        "llm": {
            "calls": int(result.get("llm_calls", 0)),
            "retries": int(result.get("llm_parse_retries", 0)),
            "failures": int(result.get("llm_failures", 0)),
        },
        "expected": scenario["expected"],
        "timeline": timeline or [],
    }


def _run_one(compiled, scenario: dict, key: str) -> tuple[dict, dict]:
    result = run_graph(
        compiled,
        scenario_name=scenario["name"],
        source=scenario["source"],
        dms=scenario["dms"],
        telemetry=scenario["telemetry"],
        provenance=scenario.get("provenance"),
    )
    return result, _record(key=key, scenario=scenario, result=result)


def _timeline_for(compiled, scenario: dict) -> list[dict]:
    entries: list[dict] = []
    cache: dict[int, dict] = {}
    for tick in timeline_ticks(scenario):
        frame = tick["frame"]
        if frame not in cache:
            cache[frame] = run_graph(
                compiled,
                scenario_name=scenario["name"],
                source=scenario["source"],
                dms=tick["dms"],
                telemetry=tick["telemetry"],
                provenance={**scenario.get("provenance", {}), "tick_s": tick["time_s"]},
            )
        result = cache[frame]
        timings = trace_timings(result)
        entries.append(
            {
                "time_s": tick["time_s"],
                "frame": frame,
                "risk_assessment": result["risk_assessment"],
                "hmi_actions": result["hmi_actions"],
                "hard_safety_override": bool(result.get("hard_safety_override")),
                "total_latency_ms": timings["total_ms"],
                "llm_calls": int(result.get("llm_calls", 0)),
                "llm_retries": int(result.get("llm_parse_retries", 0)),
                "llm_failures": int(result.get("llm_failures", 0)),
            }
        )
    return entries


def _build_report(console: Console, records: list[dict], model: str, ollama_detail: str) -> dict:
    expectations: dict[str, bool] = {}
    for record in records:
        ok, problems = evaluate_expectations(record)
        expectations[record["key"]] = ok
        if problems:
            console.print(
                f"[yellow]Scenario {record['key']} expectation check:[/yellow] "
                + "; ".join(problems)
            )

    all_passed = all(expectations.values())
    anchor_calls = sum(record["llm"]["calls"] for record in records)
    anchor_retries = sum(record["llm"]["retries"] for record in records)
    anchor_failures = sum(record["llm"]["failures"] for record in records)
    anchor_overrides = sum(
        1 for record in records if record["output"]["hard_safety_override"]
    )
    anchor_latency = sum(record["timings"]["total_ms"] for record in records)

    timeline_ticks = [
        tick for record in records for tick in record.get("timeline", [])
    ]
    timeline_calls = sum(tick["llm_calls"] for tick in timeline_ticks)
    timeline_retries = sum(tick["llm_retries"] for tick in timeline_ticks)
    timeline_failures = sum(tick["llm_failures"] for tick in timeline_ticks)
    timeline_overrides = sum(
        1 for tick in timeline_ticks if tick["hard_safety_override"]
    )
    timeline_latency = sum(tick["total_latency_ms"] for tick in timeline_ticks)

    summary = {
        "scenario_count": len(records),
        "anchor_llm_calls": anchor_calls,
        "timeline_llm_calls": timeline_calls,
        "total_llm_calls": anchor_calls + timeline_calls,
        "total_parse_retries": anchor_retries + timeline_retries,
        "schema_failures": anchor_failures + timeline_failures,
        "anchor_override_bypasses": anchor_overrides,
        "timeline_override_ticks": timeline_overrides,
        "override_bypasses": anchor_overrides + timeline_overrides,
        "timeline_ticks": len(timeline_ticks),
        "anchor_latency_ms": round(anchor_latency, 3),
        "timeline_latency_ms": round(timeline_latency, 3),
        "total_latency_ms": round(anchor_latency + timeline_latency, 3),
        "all_passed": all_passed,
        "expectations": expectations,
    }
    return {
        "generated_at": utc_now(),
        "model": model,
        "ollama": ollama_detail,
        "summary": summary,
        "scenarios": records,
    }


def main() -> int:
    args = parse_args()
    console = Console(width=150)

    if args.model:
        config.MODEL_NAME = args.model

    console.print(
        Panel(
            Text("LOCAL LANGGRAPH AUTOMOTIVE COCKPIT DECISION ENGINE", style="bold white"),
            subtitle="DMS + vehicle telemetry -> risk -> HMI",
            border_style="bright_cyan",
        )
    )

    reachable, ollama_detail = check_ollama()
    if args.no_llm:
        client: StructuredClient = _heuristic_client()
        client_label = "heuristic offline client (--no-llm)"
    else:
        if not reachable:
            console.print(
                f"[bold red]Ollama is not reachable:[/bold red] {ollama_detail}\n"
                "Start it, or rerun with --no-llm for the offline contract tests."
            )
            return 2
        client = OllamaStructuredClient(model_name=config.MODEL_NAME)
        client_label = f"{config.MODEL_NAME} @ {config.OLLAMA_BASE_URL}"
        if "not in" in ollama_detail:
            console.print(f"[yellow]{ollama_detail}[/yellow]")

    console.print(
        f"[dim]LLM: {client_label} | Ollama: {ollama_detail}[/dim]"
    )
    compiled = build_graph(client)

    keys = list("ABC") if args.scenario == "all" else [args.scenario]
    records: list[dict] = []
    expectations: dict[str, bool] = {}

    if args.source in {"both", "synthetic"}:
        console.print("\n[bold cyan]SYNTHETIC CONTRACT SCENARIOS[/bold cyan]")
        for key in keys:
            scenario = get_synthetic_scenario(key)
            result, record = _run_one(compiled, scenario, key)
            records.append(record)
            render_scenario(console, record)

    if args.source in {"both", "real"}:
        console.print("\n[bold cyan]REAL DMD VIDEO SCENARIOS[/bold cyan]")
        if args.refresh:
            ensure_real_data(force=True)
        else:
            ensure_real_data(force=False)
        for key in keys:
            scenario = get_real_scenario(key)
            timeline = [] if args.no_timeline else _timeline_for(compiled, scenario)
            result = run_graph(
                compiled,
                scenario_name=scenario["name"],
                source=scenario["source"],
                dms=scenario["dms"],
                telemetry=scenario["telemetry"],
                provenance=scenario.get("provenance"),
            )
            record = _record(
                key=f"real_{key}", scenario=scenario, result=result, timeline=timeline
            )
            # Keep short keys for expectations; display uses the real_ prefix.
            record["expected"] = scenario["expected"]
            records.append(record)
            render_scenario(console, record)

    report = _build_report(console, records, config.MODEL_NAME, ollama_detail)
    # Align summary expectation keys with display keys.
    for record in records:
        report["summary"]["expectations"][record["key"]] = evaluate_expectations(record)[0]
    report["summary"]["all_passed"] = all(report["summary"]["expectations"].values())

    render_summary(console, report, report["summary"]["expectations"])

    json_path = args.json_out or (
        config.OUTPUT_DIR / f"report_{report['generated_at'].replace(':', '-')}.json"
    )
    write_json_report(report, json_path)
    console.print(f"\n[dim]Structured report: {json_path}[/dim]")

    if report["summary"]["schema_failures"]:
        console.print(
            f"[bold red]{report['summary']['schema_failures']} schema fallback(s) "
            "occurred; see the report for details.[/bold red]"
        )
    return 0 if report["summary"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
