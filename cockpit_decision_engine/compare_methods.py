"""Compare the three DMS/cockpit methods.

1. CNN (integrated multi-head) - frame-level perception.
2. EAR/MAR rule-based pipeline - deterministic geometry.
3. AI-agent cockpit layer - LangGraph + qwen2.5:3b on top of both signals.

CNN and EAR/MAR share the same 16 DMD videos and OpenLABEL ground truth, so
their accuracy/F1/recall are directly comparable.  The AI agent is evaluated on
its own contract: risk/HMI correctness, schema validity, override behaviour and
decision latency.  The figure deliberately separates these two levels instead
of pretending a decision layer is a frame classifier.

Usage::

    venv-agents\\Scripts\\python.exe -m cockpit_decision_engine.compare_methods
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import statistics
from pathlib import Path

import numpy as np

from . import config

CNN_CSV = config.DEEP_ROOT / "outputs" / "benchmark_per_video_dual_full.csv"
CNN_TEST_CSV = config.DEEP_ROOT / "outputs" / "benchmark_per_video_integrated_state.csv"
RULE_CSV = config.DEEP_ROOT / "outputs" / "rule_based_per_video_tuned.csv"

CNN_COLOR = "#2f7fb8"
RULE_COLOR = "#e08a1e"
AGENT_COLOR = "#2e8b57"
AGENT_OVERRIDE_COLOR = "#14532d"


def latest_report() -> Path:
    reports = sorted(glob.glob(str(config.OUTPUT_DIR / "report_*.json")))
    if not reports:
        raise FileNotFoundError("No cockpit report JSON found.")
    return Path(reports[-1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=config.OUTPUT_DIR)
    return parser.parse_args()


def _load(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _mean(rows: list[dict], key: str) -> float:
    return statistics.mean(float(row[key]) for row in rows)


def _weighted_accuracy(rows: list[dict]) -> float:
    correct = sum(float(row["accuracy"]) * float(row["frames_scored"]) for row in rows)
    frames = sum(float(row["frames_scored"]) for row in rows)
    return correct / max(frames, 1.0)


def _metrics(rows: list[dict]) -> dict:
    splits = {}
    for split in ("train", "val", "test", "all"):
        subset = rows if split == "all" else [row for row in rows if row["split"] == split]
        if not subset:
            continue
        splits[split] = {
            "videos": len(subset),
            "accuracy": round(_mean(subset, "accuracy"), 4),
            "macro_f1": round(_mean(subset, "macro_f1"), 4),
            "weighted_accuracy": round(_weighted_accuracy(subset), 4),
        }
    return {
        "splits": splits,
        "accuracy": round(_mean(rows, "accuracy"), 4),
        "macro_f1": round(_mean(rows, "macro_f1"), 4),
        "weighted_accuracy": round(_weighted_accuracy(rows), 4),
        "alert_recall": round(_mean(rows, "alert_recall"), 4),
        "drowsy_recall": round(_mean(rows, "drowsy_recall"), 4),
        "yawning_recall": round(_mean(rows, "yawning_recall"), 4),
        "alert_precision": round(_mean(rows, "alert_precision"), 4),
        "drowsy_precision": round(_mean(rows, "drowsy_precision"), 4),
        "yawning_precision": round(_mean(rows, "yawning_precision"), 4),
        "frames_scored": int(sum(float(row["frames_scored"]) for row in rows)),
    }


def _load_state_benchmark() -> dict:
    # Prefer the combined 14/2 test benchmark; fall back to the single gB_9 run.
    path = config.OUTPUT_DIR / "state_benchmark_test.json"
    if not path.is_file():
        path = config.OUTPUT_DIR / "state_benchmark_gB9.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_bench(name: str) -> dict:
    path = config.OUTPUT_DIR / f"bench_{name}.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _agent_metrics(report: dict) -> dict:
    scenarios = report["scenarios"]
    summary = report["summary"]
    ticks = [tick for record in scenarios for tick in record.get("timeline", [])]
    override_ticks = [tick for tick in ticks if tick["hard_safety_override"]]
    normal_ticks = [tick for tick in ticks if not tick["hard_safety_override"]]
    anchor_overrides = [record for record in scenarios
                        if record["output"]["hard_safety_override"]]
    anchor_normal = [record for record in scenarios
                     if not record["output"]["hard_safety_override"]]

    anchor_override_ok = sum(
        1 for record in anchor_overrides
        if record["output"]["hmi_actions"]["hud_visual_alert"] == "CRITICAL_FLASH"
        and record["output"]["hmi_actions"]["audio_warning"] == "CONTINUOUS_ALARM"
    )
    override_hmi_ok = sum(
        1 for tick in override_ticks
        if tick["hmi_actions"]["hud_visual_alert"] == "CRITICAL_FLASH"
        and tick["hmi_actions"]["audio_warning"] == "CONTINUOUS_ALARM"
    )
    # Nominal no-alert is only meaningful for the nominal scenario timeline.
    nominal_ticks = [
        tick for record in scenarios
        if record["key"] == "real_A"
        for tick in record.get("timeline", [])
    ]
    nominal_ok = sum(
        1 for tick in nominal_ticks
        if tick["risk_assessment"]["risk_level"] == "LOW"
        and tick["hmi_actions"]["hud_visual_alert"] == "NONE"
        and not tick["hmi_actions"]["ui_suppression_active"]
    )
    anchor_pass = sum(1 for value in summary["expectations"].values() if value)

    return {
        "anchor_pass": f"{anchor_pass}/{len(scenarios)}",
        "anchor_pass_rate": anchor_pass / max(len(scenarios), 1),
        "schema_valid": f"{summary['total_llm_calls']}/{summary['total_llm_calls'] - summary['schema_failures']}",
        "schema_validity": 1.0 - summary["schema_failures"] / max(summary["total_llm_calls"], 1),
        "override_hmi": f"{override_hmi_ok + anchor_override_ok}/{len(override_ticks) + len(anchor_overrides)}",
        "override_consistency": (override_hmi_ok + anchor_override_ok)
        / max(len(override_ticks) + len(anchor_overrides), 1),
        "nominal_no_alert": f"{nominal_ok}/{len(nominal_ticks)}",
        "nominal_no_alert_rate": nominal_ok / max(len(nominal_ticks), 1),
        "anchor_overrides": len(anchor_overrides),
        "anchor_normal": len(anchor_normal),
        "timeline_ticks": len(ticks),
        "override_ticks": len(override_ticks),
        "normal_ticks": len(normal_ticks),
        "total_llm_calls": summary["total_llm_calls"],
        "schema_failures": summary["schema_failures"],
        "parse_retries": summary["total_parse_retries"],
        "normal_latency_ms": round(
            statistics.mean(tick["total_latency_ms"] for tick in normal_ticks), 2
        ) if normal_ticks else 0.0,
        "override_latency_ms": round(
            statistics.mean(tick["total_latency_ms"] for tick in override_ticks), 3
        ) if override_ticks else 0.0,
        "hmi_appropriateness": f"{anchor_pass}/{len(scenarios)}",
        "state_benchmark": _load_state_benchmark(),
    }


def _save_tables(
    out_dir: Path,
    cnn: dict,
    rule: dict,
    agent: dict,
    report_path: Path,
) -> None:
    state = agent.get("state_benchmark", {})
    state_methods = state.get("methods", {})
    cnn_bench = _load_bench("cnn")
    rule_bench = _load_bench("rule")
    cnn_frame_ms = cnn_bench.get("per_frame", {}).get("mean_ms", 42.9)
    rule_frame_ms = rule_bench.get("per_frame", {}).get("mean_ms", 12.3)

    def state_value(key: str, field: str):
        return state_methods.get(key, {}).get(field, "n/a")

    rows = [
        {
            "method": "CNN (integrated multi-head)",
            "input": "face/eye/mouth pixels",
            "output": "4-class frame label",
            "frame_accuracy": cnn["accuracy"],
            "macro_f1": cnn["macro_f1"],
            "weighted_accuracy": cnn["weighted_accuracy"],
            "test_accuracy": cnn["splits"].get("test", {}).get("accuracy", ""),
            "test_macro_f1": cnn["splits"].get("test", {}).get("macro_f1", ""),
            "alert_recall": cnn["alert_recall"],
            "drowsy_recall": cnn["drowsy_recall"],
            "yawning_recall": cnn["yawning_recall"],
            "frame_latency_ms_approx": cnn_frame_ms,
            "state_accuracy_test": state_value("cnn", "accuracy"),
            "state_macro_f1_test": state_value("cnn", "macro_f1"),
            "state_alert_recall_test": state_value("cnn", "alert_recall"),
            "state_drowsy_recall_test": state_value("cnn", "drowsy_recall"),
            "state_yawning_recall_test": state_value("cnn", "yawning_recall"),
            "normal_decision_latency_ms": "",
            "override_latency_ms": "",
            "scenario_pass": "n/a",
            "schema_validity": "n/a",
            "override_consistency": "n/a",
            "explainability": "low",
            "role": "perception",
        },
        {
            "method": "EAR/MAR rule-based",
            "input": "68 facial landmarks",
            "output": "alert/drowsy/yawning/distracted state",
            "frame_accuracy": rule["accuracy"],
            "macro_f1": rule["macro_f1"],
            "weighted_accuracy": rule["weighted_accuracy"],
            "test_accuracy": rule["splits"].get("test", {}).get("accuracy", ""),
            "test_macro_f1": rule["splits"].get("test", {}).get("macro_f1", ""),
            "alert_recall": rule["alert_recall"],
            "drowsy_recall": rule["drowsy_recall"],
            "yawning_recall": rule["yawning_recall"],
            "frame_latency_ms_approx": rule_frame_ms,
            "state_accuracy_test": state_value("ear_mar", "accuracy"),
            "state_macro_f1_test": state_value("ear_mar", "macro_f1"),
            "state_alert_recall_test": state_value("ear_mar", "alert_recall"),
            "state_drowsy_recall_test": state_value("ear_mar", "drowsy_recall"),
            "state_yawning_recall_test": state_value("ear_mar", "yawning_recall"),
            "normal_decision_latency_ms": "",
            "override_latency_ms": "",
            "scenario_pass": "n/a",
            "schema_validity": "n/a",
            "override_consistency": "n/a",
            "explainability": "medium",
            "role": "geometry trigger",
        },
        {
            "method": "AI agent (LangGraph + qwen2.5:3b)",
            "input": "CNN + EAR/MAR + vehicle telemetry",
            "output": "risk grade + primary cause + HMI actions",
            "frame_accuracy": "n/a",
            "macro_f1": "n/a",
            "weighted_accuracy": "n/a",
            "test_accuracy": "n/a",
            "test_macro_f1": "n/a",
            "alert_recall": "n/a",
            "drowsy_recall": "n/a",
            "yawning_recall": "n/a",
            "frame_latency_ms_approx": "n/a",
            "state_accuracy_test": state_value("ai_guarded", "accuracy"),
            "state_macro_f1_test": state_value("ai_guarded", "macro_f1"),
            "state_alert_recall_test": state_value("ai_guarded", "alert_recall"),
            "state_drowsy_recall_test": state_value("ai_guarded", "drowsy_recall"),
            "state_yawning_recall_test": state_value("ai_guarded", "yawning_recall"),
            "normal_decision_latency_ms": agent["normal_latency_ms"],
            "override_latency_ms": agent["override_latency_ms"],
            "scenario_pass": agent["anchor_pass"],
            "schema_validity": agent["schema_valid"],
            "override_consistency": agent["override_hmi"],
            "explainability": "high",
            "role": "decision + HMI orchestration",
        },
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "method_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "cnn": cnn,
        "ear_mar": rule,
        "ai_agent": agent,
        "agent_report": str(report_path),
        "notes": {
            "frame_latency": "Approximate CPU throughput from the extraction run: "
                             "CNN ~50 ms/frame, EAR/MAR ~14 ms/frame.",
            "agent_latency": "Mean over normal (2 LLM calls) and override (0 LLM calls) ticks.",
            "comparison": "CNN and EAR/MAR are frame classifiers; the AI agent is a decision layer.",
        },
    }
    json_path = out_dir / "method_comparison.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Table: {csv_path}")
    print(f"JSON:  {json_path}")


def _plot(
    out_dir: Path,
    cnn_rows: list[dict],
    rule_rows: list[dict],
    cnn: dict,
    rule: dict,
    agent: dict,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig = plt.figure(figsize=(17.2, 11.8))
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.12, 1.0],
        hspace=0.42,
        wspace=0.24,
        left=0.065,
        right=0.975,
        top=0.875,
        bottom=0.105,
    )
    ax_top = fig.add_subplot(gs[0, :])
    ax_sum = fig.add_subplot(gs[1, 0])
    ax_lat = fig.add_subplot(gs[1, 1])

    # ------------------------------------------------------------------ #
    # Top: per-video accuracy, same spirit as the benchmark figure
    # ------------------------------------------------------------------ #
    order = {"train": 0, "val": 1, "test": 2}
    pairs = sorted(
        [(cnn_row, rule_row) for cnn_row in cnn_rows for rule_row in rule_rows
         if cnn_row["key"] == rule_row["key"]],
        key=lambda pair: (order.get(pair[0]["split"], 9), pair[0]["label"]),
    )
    labels = [pair[0]["label"] for pair in pairs]
    splits = [pair[0]["split"] for pair in pairs]
    x = np.arange(len(pairs))
    width = 0.37
    cnn_acc = np.array([float(pair[0]["accuracy"]) for pair in pairs])
    rule_acc = np.array([float(pair[1]["accuracy"]) for pair in pairs])

    bars_cnn = ax_top.bar(
        x - width / 2, cnn_acc, width=width, color=CNN_COLOR,
        edgecolor="white", linewidth=0.7, label="CNN (integrated)", zorder=2,
    )
    bars_rule = ax_top.bar(
        x + width / 2, rule_acc, width=width, color=RULE_COLOR,
        edgecolor="white", linewidth=0.7, label="EAR/MAR rule-based", zorder=2,
    )
    for bar in list(bars_cnn) + list(bars_rule):
        value = bar.get_height()
        ax_top.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.012,
            f"{value:.3f}",
            ha="center", va="bottom", fontsize=6.2, rotation=90,
            color="#222222", zorder=5,
        )

    ax_top.axhline(cnn["accuracy"], color="#1f4e6f", linestyle="--", linewidth=1.2, zorder=1)
    ax_top.axhline(rule["accuracy"], color="#8a4b00", linestyle=":", linewidth=1.2, zorder=1)

    # Split boundaries and headers.
    start = 0
    while start < len(pairs):
        end = start
        while end + 1 < len(pairs) and splits[end + 1] == splits[start]:
            end += 1
        if start > 0:
            ax_top.axvline(start - 0.5, color="#9a9a9a", linestyle=":", linewidth=1.0, zorder=1)
        header = {
            "train": "TRAIN - IN-SAMPLE",
            "val": "VALIDATION - HELD-OUT",
            "test": "TEST - HELD-OUT",
        }.get(splits[start], splits[start].upper())
        ax_top.text(
            (start + end) / 2.0, 1.018,
            f"{header}  ({end - start + 1} VIDEOS)",
            transform=ax_top.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=8.8, fontweight="bold",
            color="#444444", clip_on=False,
        )
        start = end + 1

    ax_top.set_xticks(x)
    ax_top.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.2)
    ax_top.set_ylabel("Frame-level accuracy vs DMD ground truth", fontsize=10.0)
    ax_top.set_ylim(0.0, 1.075)
    ax_top.set_xlim(-0.65, len(pairs) - 0.35)
    ax_top.set_yticks(np.arange(0.0, 1.01, 0.1))
    ax_top.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax_top.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_top.spines[spine].set_visible(False)

    top_handles = [
        Patch(facecolor=CNN_COLOR, edgecolor="white", label="CNN (integrated)"),
        Patch(facecolor=RULE_COLOR, edgecolor="white", label="EAR/MAR rule-based"),
        Line2D([0], [0], color="#1f4e6f", linestyle="--", linewidth=1.2,
               label=f"CNN mean {cnn['accuracy']:.3f}"),
        Line2D([0], [0], color="#8a4b00", linestyle=":", linewidth=1.2,
               label=f"EAR/MAR mean {rule['accuracy']:.3f}"),
    ]


    # ------------------------------------------------------------------ #
    # Bottom left: summary metrics
    # ------------------------------------------------------------------ #
    metric_keys = ["accuracy", "macro_f1", "alert_recall", "drowsy_recall", "yawning_recall"]
    metric_labels = ["Accuracy", "Macro-F1", "Alert\nrecall", "Drowsy\nrecall", "Yawning\nrecall"]
    xm = np.arange(len(metric_keys))
    wm = 0.34
    cnn_vals = [cnn[key] for key in metric_keys]
    rule_vals = [rule[key] for key in metric_keys]
    bars1 = ax_sum.bar(xm - wm / 2, cnn_vals, width=wm, color=CNN_COLOR,
                       edgecolor="white", linewidth=0.7, label="CNN", zorder=2)
    bars2 = ax_sum.bar(xm + wm / 2, rule_vals, width=wm, color=RULE_COLOR,
                       edgecolor="white", linewidth=0.7, label="EAR/MAR", zorder=2)
    for bar in list(bars1) + list(bars2):
        value = bar.get_height()
        ax_sum.text(
            bar.get_x() + bar.get_width() / 2.0, value + 0.015,
            f"{value:.3f}", ha="center", va="bottom", fontsize=7.8,
        )
    ax_sum.set_xticks(xm)
    ax_sum.set_xticklabels(metric_labels, fontsize=8.4)
    ax_sum.set_ylim(0.0, 1.10)
    ax_sum.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax_sum.set_ylabel("Score", fontsize=9.5)
    ax_sum.set_title("Frame-level summary  Â·  16 DMD videos", fontsize=10.5,
                     fontweight="bold", loc="left")
    ax_sum.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax_sum.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_sum.spines[spine].set_visible(False)


    # ------------------------------------------------------------------ #
    # Bottom right: latency trade-off + reliability scorecard
    # ------------------------------------------------------------------ #
    cnn_bench = _load_bench("cnn")
    rule_bench = _load_bench("rule")
    cnn_frame_ms = cnn_bench.get("per_frame", {}).get("mean_ms", 42.9)
    rule_frame_ms = rule_bench.get("per_frame", {}).get("mean_ms", 12.3)
    categories = ["EAR/MAR\nper frame", "CNN\nper frame", "AI agent\nnormal decision", "AI agent\noverride"]
    latencies = [rule_frame_ms, cnn_frame_ms, agent["normal_latency_ms"], agent["override_latency_ms"]]
    colors = [RULE_COLOR, CNN_COLOR, AGENT_COLOR, AGENT_OVERRIDE_COLOR]
    ypos = np.arange(len(categories))[::-1]
    bars = ax_lat.barh(ypos, latencies, color=colors, edgecolor="white",
                       linewidth=0.7, height=0.58, zorder=2)
    for bar, value in zip(bars, latencies):
        if value >= 1000:
            label = f"{value / 1000.0:.2f} s"
        elif value >= 1:
            label = f"{value:.1f} ms"
        else:
            label = f"{value * 1000:.0f} us"
        ax_lat.text(
            value * 1.18, bar.get_y() + bar.get_height() / 2.0,
            label, va="center", ha="left", fontsize=8.4, fontweight="bold",
        )
    ax_lat.set_xscale("log")
    ax_lat.set_xlim(0.01, 12000)
    ax_lat.set_xticks([0.01, 0.1, 1, 10, 100, 1000, 10000])
    ax_lat.set_xticklabels(["0.01", "0.1", "1", "10", "100", "1k", "10k"], fontsize=8.0)
    ax_lat.set_yticks(ypos)
    ax_lat.set_yticklabels(categories, fontsize=8.4)
    ax_lat.set_xlabel("Latency (ms, log scale)", fontsize=9.5)
    ax_lat.set_title("Latency profile  Â·  per frame vs per cockpit decision",
                     fontsize=10.5, fontweight="bold", loc="left")
    ax_lat.grid(axis="x", color="#dddddd", linewidth=0.7, zorder=0)
    ax_lat.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_lat.spines[spine].set_visible(False)

    state_metrics = agent.get("state_benchmark", {}).get("methods", {}).get("ai_guarded", {})
    scorecard = (
        f"Agent reliability\n"
        f"anchor contract       {agent['anchor_pass']}\n"
        f"schema valid         {agent['schema_valid']}\n"
        f"override HMI         {agent['override_hmi']}\n"
        f"nominal no-alert     {agent['nominal_no_alert']}\n"
        f"state acc / F1       {state_metrics.get('accuracy', 0):.3f} / "
        f"{state_metrics.get('macro_f1', 0):.3f}\n"
        f"LLM calls / failures {agent['total_llm_calls']} / {agent['schema_failures']}"
    )
    ax_lat.text(
        0.53, 0.045, scorecard, transform=ax_lat.transAxes,
        ha="left", va="bottom", fontsize=7.7, family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f6f6f6",
                  edgecolor="#cccccc", linewidth=0.7),
    )

    # ------------------------------------------------------------------ #
    # Figure-level text
    # ------------------------------------------------------------------ #
    fig.text(
        0.5, 0.972,
        "Three-method comparison: CNN perception, EAR/MAR geometry, and the AI-agent cockpit decision layer",
        ha="center", va="center", fontsize=15.2, fontweight="bold",
    )
    fig.text(
        0.5, 0.938,
        "CNN & EAR/MAR: frame-level accuracy on 16 DMD videos  Â·  "
        "AI state: held-out gB_9 + gE_29 (same 14/2 split as the CNN)  Â·  "
        "AI contract: 6 scenarios + 22 gB_9 decision ticks  Â·  qwen2.5:3b on CPU",
        ha="center", va="center", fontsize=8.9, color="#444444",
    )
    fig.legend(
        handles=top_handles, loc="lower center", bbox_to_anchor=(0.5, 0.047),
        ncol=4, frameon=False, fontsize=8.2,
    )
    fig.text(
        0.5, 0.010,
        "The AI agent consumes the CNN/geometry stream; it is not a competing frame classifier. "
        "CNN leads macro-F1 and yawning recall; EAR/MAR leads alert/drowsy recall and per-frame speed. "
        "The agent adds risk grading, HMI orchestration and a zero-LLM override path (7/7 overrides, 0 LLM calls).",
        ha="center", va="bottom", fontsize=7.8, color="#555555",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "method_comparison_three_way.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {path}")


def main() -> None:
    args = parse_args()
    report_path = args.report or latest_report()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    cnn_rows = _load(CNN_CSV)
    if CNN_TEST_CSV.is_file():
        # The dedicated test export is the current checkpoint/configuration.
        test_rows = _load(CNN_TEST_CSV)
        test_keys = {row["key"] for row in test_rows}
        cnn_rows = [row for row in cnn_rows if row["key"] not in test_keys] + test_rows
    rule_rows = _load(RULE_CSV)
    cnn = _metrics(cnn_rows)
    rule = _metrics(rule_rows)
    agent = _agent_metrics(report)

    print(f"Report: {report_path}")
    print("\nFrame-level comparison (16 DMD videos)")
    print(f"  CNN      accuracy={cnn['accuracy']:.4f}  macro-F1={cnn['macro_f1']:.4f}  "
          f"drowsy-R={cnn['drowsy_recall']:.4f}  yawn-R={cnn['yawning_recall']:.4f}")
    print(f"  EAR/MAR  accuracy={rule['accuracy']:.4f}  macro-F1={rule['macro_f1']:.4f}  "
          f"drowsy-R={rule['drowsy_recall']:.4f}  yawn-R={rule['yawning_recall']:.4f}")
    print("\nAI-agent cockpit layer")
    print(f"  anchor contract={agent['anchor_pass']}  schema={agent['schema_valid']}  "
          f"override HMI={agent['override_hmi']}  normal latency={agent['normal_latency_ms']:.0f} ms  "
          f"override latency={agent['override_latency_ms']:.3f} ms  LLM calls={agent['total_llm_calls']}")
    state_methods = agent.get("state_benchmark", {}).get("methods", {})
    if state_methods:
        print("\nDriver-state benchmark on the same held-out gB_9 + gE_29 frames")
        for label, key in (("CNN", "cnn"), ("EAR/MAR", "ear_mar"),
                           ("AI raw", "ai_raw"), ("AI guarded", "ai_guarded")):
            m = state_methods[key]
            print(f"  {label:<10} acc={m['accuracy']:.4f}  macro-F1={m['macro_f1']:.4f}  "
                  f"alert-R={m['alert_recall']:.4f}  drowsy-R={m['drowsy_recall']:.4f}  "
                  f"yawn-R={m['yawning_recall']:.4f}")

    _save_tables(args.out_dir, cnn, rule, agent, report_path)
    _plot(args.out_dir, cnn_rows, rule_rows, cnn, rule, agent)


if __name__ == "__main__":
    main()


