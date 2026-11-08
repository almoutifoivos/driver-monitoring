"""Latency tracing and console/JSON reporting."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .state import NodeTrace


def trace_entry(
    node: str, latency_ms: float, status: str, note: str
) -> NodeTrace:
    return NodeTrace(
        node=node,
        status=status,
        latency_ms=round(float(latency_ms), 3),
        note=note,
    )


@contextmanager
def stopwatch() -> Iterator[callable]:
    started = time.perf_counter()

    def elapsed_ms() -> float:
        return (time.perf_counter() - started) * 1000.0

    yield elapsed_ms


def format_ms(value: float) -> str:
    if value < 1.0:
        return f"{value * 1000:.0f} us"
    if value < 1000.0:
        return f"{value:.1f} ms"
    return f"{value / 1000.0:.2f} s"


def _input_table(record: dict) -> Table:
    dms = record["input"]["dms"]
    telemetry = record["input"]["telemetry"]
    derived = record["input"].get("derived", {})
    table = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
    table.add_column("Signal", style="cyan", no_wrap=True)
    table.add_column("Value", style="white")
    table.add_row("EAR / MAR", f"{dms['ear']:.3f} / {dms['mar']:.3f}")
    table.add_row(
        "PERCLOS / microsleep",
        f"{dms['perclos']:.3f} / {dms['microsleep_duration_sec']:.2f} s",
    )
    table.add_row(
        "Head yaw (calibrated)",
        f"{dms['head_pose_yaw']:.1f} deg"
        + (
            f"  (raw {dms['raw_head_pose_yaw']:.1f})"
            if dms.get("raw_head_pose_yaw") is not None
            else ""
        ),
    )
    table.add_row(
        "CNN face / eyes / yawn",
        f"{dms['cnn_face_state']} / {dms['cnn_eye_closed_prob']:.2f} / "
        f"{dms['cnn_mouth_yawn_prob']:.2f}",
    )
    if dms.get("cnn_state_raw"):
        table.add_row("Raw CNN state", str(dms["cnn_state_raw"]))
    table.add_row(
        "Vehicle",
        f"{telemetry['vehicle_speed_kmh']:.0f} km/h | lane departure="
        f"{telemetry['lane_departure_warning']} | {telemetry['time_of_day']}",
    )
    if derived:
        table.add_row(
            "Deterministic band", str(derived.get("deterministic_band", "-"))
        )
        table.add_row(
            "Safety flags", ", ".join(derived.get("safety_flags", [])) or "none"
        )
    return table


def _trace_table(record: dict) -> Table:
    table = Table(
        box=box.SIMPLE_HEAVY,
        show_header=True,
        header_style="bold magenta",
        pad_edge=False,
    )
    table.add_column("Node", style="cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Latency", justify="right", no_wrap=True)
    table.add_column("Note", overflow="fold")
    for entry in record["trace"]:
        status = entry["status"]
        style = {
            "ok": "green",
            "override": "bold red",
            "skipped": "yellow",
            "fallback": "yellow",
            "error": "red",
        }.get(status, "white")
        table.add_row(
            entry["node"],
            Text(status, style=style),
            format_ms(float(entry["latency_ms"])),
            entry["note"],
        )
    return table


def _output_table(record: dict) -> Table:
    output = record["output"]
    risk = output.get("risk_assessment") or {}
    hmi = output.get("hmi_actions") or {}
    table = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
    table.add_column("Output", style="cyan", no_wrap=True)
    table.add_column("Value", style="white", overflow="fold")
    table.add_row(
        "Hard safety override",
        Text(
            str(output.get("hard_safety_override")),
            style="bold red" if output.get("hard_safety_override") else "green",
        ),
    )
    table.add_row("Driver state", str(risk.get("driver_state", "-")))
    table.add_row("Risk / cause", f"{risk.get('risk_level', '-')} / {risk.get('primary_cause', '-')}")
    table.add_row("Reasoning", str(risk.get("reasoning", "-")))
    table.add_row("HUD", str(hmi.get("hud_visual_alert", "-")))
    table.add_row("Audio", str(hmi.get("audio_warning", "-")))
    table.add_row("UI suppression", str(hmi.get("ui_suppression_active", "-")))
    table.add_row("Ambient / haptics", f"{hmi.get('ambient_light_color', '-')} / {hmi.get('haptic_seat_vibration', '-')}")
    return table


def _timeline_table(record: dict) -> Table | None:
    timeline = record.get("timeline") or []
    if not timeline:
        return None
    table = Table(
        box=box.SIMPLE_HEAVY,
        show_header=True,
        header_style="bold blue",
        title="Real-video timeline (1 s decision ticks)",
    )
    table.add_column("t (s)", justify="right", no_wrap=True)
    table.add_column("State", no_wrap=True)
    table.add_column("Risk", no_wrap=True)
    table.add_column("Cause", no_wrap=True)
    table.add_column("HUD", no_wrap=True)
    table.add_column("Audio", no_wrap=True)
    table.add_column("Sup.", justify="center", no_wrap=True)
    table.add_column("Latency", justify="right", no_wrap=True)
    for tick in timeline:
        risk = tick["risk_assessment"]
        hmi = tick["hmi_actions"]
        table.add_row(
            f"{tick['time_s']:.1f}",
            risk.get("driver_state", "-"),
            risk["risk_level"],
            risk["primary_cause"],
            hmi["hud_visual_alert"],
            hmi["audio_warning"],
            "Y" if hmi["ui_suppression_active"] else "N",
            format_ms(float(tick["total_latency_ms"])),
        )
    return table


def render_scenario(console: Console, record: dict) -> None:
    title = record["name"]
    source = record["source"]
    console.print()
    console.print(
        Panel(
            Text(title, style="bold white"),
            subtitle=f"source: {source}",
            border_style="bright_blue",
            box=box.ROUNDED,
        )
    )
    if record.get("provenance"):
        provenance = record["provenance"]
        bits = []
        if provenance.get("video"):
            bits.append(str(provenance["video"]))
        if provenance.get("anchor_s") is not None:
            bits.append(f"anchor {provenance['anchor_s']:.3f}s")
        if provenance.get("frame") is not None:
            bits.append(f"frame {provenance['frame']}")
        if bits:
            console.print(f"[dim]Provenance: {' | '.join(bits)}[/dim]")

    console.print("[bold]Inputs[/bold]")
    console.print(_input_table(record))
    console.print("[bold]Graph trace[/bold]")
    console.print(_trace_table(record))
    timeline = _timeline_table(record)
    if timeline is not None:
        console.print(timeline)
    console.print("[bold]Decision[/bold]")
    console.print(_output_table(record))

    timings = record["timings"]
    console.print(
        "[bold]Latency[/bold] "
        f"aggregator={format_ms(timings['aggregator_ms'])}  "
        f"risk={format_ms(timings['risk_evaluator_ms'])}  "
        f"hmi={format_ms(timings['hmi_orchestrator_ms'])}  "
        f"[bold]total={format_ms(timings['total_ms'])}[/bold]  "
        f"LLM calls={record['llm']['calls']}  "
        f"retries={record['llm']['retries']}  "
        f"failures={record['llm']['failures']}"
    )


def evaluate_expectations(record: dict) -> tuple[bool, list[str]]:
    """Compare a scenario result with the configured expectations."""

    expected = record.get("expected", {})
    output = record["output"]
    risk = output.get("risk_assessment") or {}
    hmi = output.get("hmi_actions") or {}
    problems: list[str] = []

    if expected.get("risk") and risk.get("risk_level") not in expected["risk"]:
        problems.append(f"risk {risk.get('risk_level')} not in {expected['risk']}")
    if expected.get("hud") and hmi.get("hud_visual_alert") not in expected["hud"]:
        problems.append(f"HUD {hmi.get('hud_visual_alert')} not in {expected['hud']}")
    if "suppression" in expected and bool(hmi.get("ui_suppression_active")) != expected["suppression"]:
        problems.append(
            f"suppression {hmi.get('ui_suppression_active')} != {expected['suppression']}"
        )
    if expected.get("audio") and hmi.get("audio_warning") not in expected["audio"]:
        problems.append(f"audio {hmi.get('audio_warning')} not in {expected['audio']}")
    if "hard_override" in expected and bool(output.get("hard_safety_override")) != expected["hard_override"]:
        problems.append(
            f"override {output.get('hard_safety_override')} != {expected['hard_override']}"
        )
    return not problems, problems


def render_summary(
    console: Console, report: dict, expectations: dict[str, bool]
) -> None:
    table = Table(
        box=box.DOUBLE_EDGE,
        show_header=True,
        header_style="bold white on dark_blue",
        title="Execution summary",
    )
    table.add_column("Scenario", no_wrap=True)
    table.add_column("Source", no_wrap=True)
    table.add_column("State", no_wrap=True)
    table.add_column("Risk", no_wrap=True)
    table.add_column("Cause", no_wrap=True)
    table.add_column("HUD", no_wrap=True)
    table.add_column("Audio", no_wrap=True)
    table.add_column("Sup.", justify="center", no_wrap=True)
    table.add_column("LLM", justify="right", no_wrap=True)
    table.add_column("Total", justify="right", no_wrap=True)
    table.add_column("Result", no_wrap=True)

    for record in report["scenarios"]:
        risk = record["output"].get("risk_assessment") or {}
        hmi = record["output"].get("hmi_actions") or {}
        ok = expectations.get(record["key"], True)
        table.add_row(
            record["key"],
            "real" if record["source"] == "real_video" else "synth",
            str(risk.get("driver_state", "-")),
            str(risk.get("risk_level", "-")),
            str(risk.get("primary_cause", "-")),
            str(hmi.get("hud_visual_alert", "-")),
            str(hmi.get("audio_warning", "-")),
            "Y" if hmi.get("ui_suppression_active") else "N",
            str(record["llm"]["calls"]),
            format_ms(float(record["timings"]["total_ms"])),
            Text("PASS", style="bold green") if ok else Text("CHECK", style="bold yellow"),
        )
    console.print(table)

    summary = report["summary"]
    console.print(
        Panel(
            f"Anchor decisions: {summary['scenario_count']} | "
            f"timeline ticks: {summary.get('timeline_ticks', 0)} | "
            f"LLM calls: anchor {summary.get('anchor_llm_calls', 0)} + "
            f"timeline {summary.get('timeline_llm_calls', 0)} = "
            f"{summary['total_llm_calls']} | "
            f"parse retries: {summary['total_parse_retries']} | "
            f"unhandled schema errors: {summary['schema_failures']} | "
            f"override bypasses: {summary['override_bypasses']} | "
            f"total decision time: {format_ms(summary['total_latency_ms'])}",
            title="Structured verification",
            border_style="green" if summary["all_passed"] else "yellow",
            box=box.ROUNDED,
        )
    )


def write_json_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
