from __future__ import annotations
import argparse
import csv
import json
import statistics
from pathlib import Path
import numpy as np
from . import config
from .evaluate_chapter4 import (
    COLORS,
    EVENT_KEYS,
    OUT_DIR,
    _bar_labels,
    _binary_from_predictions,
    _pairs_metrics,
    _style,
    _trigger_summary,
    as_float,
    drowsiness_metrics,
    edge_resources,
    load_json,
    ollama_manifest_bytes,
    per_driver_ear_mar,
    per_video_drowsiness,
    recovery_latency,
    summarise,
    trigger_lag_per_driver,
)
from .evaluate_detection_split import event_rows
METHOD_KEYS = ("ear_mar", "ear_mar_opt", "cnn", "llm", "llm_7b")
METHOD_LABELS = {
    "ear_mar": "EAR/MAR rule (global)",
    "ear_mar_opt": "EAR/MAR per-driver (oracle)",
    "cnn": "CNN-V2 integrated",
    "llm": "LLM 3B (fair, measurement-only)",
    "llm_7b": "LLM 7B (fair, measurement-only)",
}
DISTRACTION_KEYS = ("ear_mar", "cnn", "llm", "llm_7b")
LLM_COLORS = {"llm": "#2e8b57", "llm_7b": "#6a4c93"}
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    return parser.parse_args()
def load_d1_payload() -> tuple[dict, dict, dict]:
    base = load_json(config.OUTPUT_DIR / "state_benchmark_test.json")
    fair_3b = load_json(config.OUTPUT_DIR / "fair_state_benchmark.json")
    fair_7b = load_json(config.OUTPUT_DIR / "fair_state_benchmark_qwen7b.json")
    methods = {
        "cnn": base["methods"]["cnn"],
        "ear_mar": base["methods"]["ear_mar"],
        "llm": fair_3b["methods"]["llm_fair"],
        "llm_7b": fair_7b["methods"]["llm_fair"],
    }
    per_target = {}
    for target, block in base.get("per_target", {}).items():
        per_target[target] = {
            "methods": {
                "cnn": block["methods"]["cnn"],
                "ear_mar": block["methods"]["ear_mar"],
                "llm": fair_3b["per_target"][target]["methods"]["llm_fair"],
                "llm_7b": fair_7b["per_target"][target]["methods"]["llm_fair"],
            }
        }
    payload = {
        "samples": base["samples"],
        "class_counts": base["class_counts"],
        "methods": methods,
        "per_target": per_target,
        "rows": fair_3b["rows"],
    }
    return payload, fair_3b, fair_7b
def _augment_binary(metrics: dict) -> dict:
    result = dict(metrics)
    per_class = result["per_class"]
    result["balanced_accuracy"] = round(
        (per_class["alert"]["recall"] + per_class["distracted"]["recall"]) / 2.0, 4
    )
    result["false_alarm_rate"] = round(1.0 - per_class["alert"]["recall"], 4)
    return result
def load_d2_payload() -> tuple[dict, dict, dict]:
    base = load_json(config.OUTPUT_DIR / "distraction_model_comparison.json")
    fair_3b = load_json(config.OUTPUT_DIR / "fair_distraction_benchmark.json")
    fair_7b = load_json(config.OUTPUT_DIR / "fair_distraction_benchmark_qwen7b.json")
    methods = {
        "ear_mar": _augment_binary(base["methods"]["ear_mar"]),
        "cnn": _augment_binary(base["methods"]["cnn"]),
        "llm": fair_3b["llm"],
        "llm_7b": fair_7b["llm"],
    }
    payload = {
        "samples": fair_3b["samples"],
        "class_counts": fair_3b["class_counts"],
        "methods": methods,
        "rows": fair_3b["rows"],
        "sample_seconds": fair_3b.get("sample_seconds", 5.0),
    }
    return payload, fair_3b, fair_7b
def fair_detection_payload(
    detection: dict,
    fair: dict,
    latency_s: float,
    method: str = "AI state",
) -> dict:
    streams: dict[str, list[dict]] = {}
    for row in fair["rows"]:
        streams.setdefault(row["target"], []).append(row)
    for rows in streams.values():
        rows.sort(key=lambda row: float(row["time_s"]))
    fair_rows = []
    for event in (row for row in detection["rows"] if row["method"] == "CNN"):
        target = event["target"]
        detection_time = None
        for row in streams.get(target, []):
            time_s = float(row["time_s"])
            if event["onset_s"] <= time_s <= event["event_end_s"]:
                if str(row["llm_fair"]).upper() == event["event_type"]:
                    detection_time = time_s
                    break
        row = event_rows(
            event_type=event["event_type"],
            onset_s=float(event["onset_s"]),
            end_s=float(event["event_end_s"]),
            duration_s=float(event["duration_s"]),
            method=method,
            detection_time_s=detection_time,
            latency_s=latency_s,
            deadline_s=float(detection["deadline_s"]),
        )
        row["target"] = target
        fair_rows.append(row)
    combined = [
        row for row in detection["rows"]
        if row["method"] in ("CNN", "EAR/MAR")
    ] + fair_rows
    return {
        "deadline_s": detection["deadline_s"],
        "rows": combined,
    }
def fair_streams(fair: dict) -> dict:
    by_target: dict[str, list[dict]] = {}
    for row in fair["rows"]:
        by_target.setdefault(row["target"], []).append(row)
    streams = {}
    for target, rows in by_target.items():
        rows.sort(key=lambda row: int(row["frame"]))
        streams[target] = {
            "frames": [int(row["frame"]) for row in rows],
            "times": [float(row["time_s"]) for row in rows],
            "states": [str(row["llm_fair"]).lower() for row in rows],
        }
    return streams
def fair_resources(fair_3b: dict, fair_7b: dict) -> dict:
    resources = edge_resources()
    old = resources["methods"]["ai_state"]
    latency_3b = float(fair_3b["llm_fair"]["latency_ms"]["mean"])
    latency_7b = float(fair_7b["llm_fair"]["latency_ms"]["mean"])
    manifest_7b = ollama_manifest_bytes("7b")
    artifact_7b = (
        round(manifest_7b / 1_000_000.0, 1) if manifest_7b else None
    )
    resources["methods"]["llm"] = {
        **old,
        "latency_ms": round(latency_3b, 2),
        "throughput_per_s": round(1000.0 / latency_3b, 3),
    }
    resources["methods"]["llm_7b"] = {
        **old,
        "latency_ms": round(latency_7b, 2),
        "throughput_per_s": round(1000.0 / latency_7b, 3),
        "peak_memory_mb": 4755.4,
        "artifact_mb": artifact_7b,
    }
    resources["methods"].pop("ai_state", None)
    resources["methods"].pop("ai_decision", None)
    resources["methods"]["override"] = resources["methods"].pop("ai_override")
    resources["notes"]["ai"] = (
        f"{latency_3b / 1000.0:.2f} s (3B) and {latency_7b / 1000.0:.2f} s (7B) "
        "are one fair measurement-only state call. "
        "The deterministic override is a separate, LLM-free path."
    )
    resources["notes"]["ai_memory_7b"] = (
        "Measured with Ollama /api/ps on the same machine while qwen2.5:7b was "
        "loaded: 4,755 MB in VRAM (100% GPU). The 3B value is the existing "
        "2.2 GB GPU measurement. Artifact sizes are read from the local Ollama "
        "manifests."
    )
    return resources
def normalise_d3(d3: dict) -> dict:
    result = {}
    for event, methods in d3.items():
        if not isinstance(methods, dict):
            result[event] = methods
            continue
        entry = dict(methods)
        if "ai_state" in entry:
            entry["llm"] = entry.pop("ai_state")
        if "ai_decision" in entry:
            entry["llm_7b"] = entry.pop("ai_decision")
        result[event] = entry
    return result
def merge_d4(d4_3b: dict, d4_7b: dict) -> dict:
    summary = {}
    for event, methods in d4_3b["summary"].items():
        entry = dict(methods)
        if "ai_guarded" in entry:
            entry["llm"] = entry.pop("ai_guarded")
        source_7b = d4_7b["summary"].get(event, {})
        if "ai_guarded" in source_7b:
            entry["llm_7b"] = source_7b["ai_guarded"]
        summary[event] = entry
    rows = []
    for row in d4_3b.get("rows", []):
        row = dict(row)
        if row.get("method") == "ai_guarded":
            row["method"] = "llm"
        rows.append(row)
    for row in d4_7b.get("rows", []):
        if row.get("method") != "ai_guarded":
            continue
        row = dict(row)
        row["method"] = "llm_7b"
        rows.append(row)
    return {"summary": summary, "rows": rows}
def write_tables(out_dir: Path, d1, d1_video, d2, d2_session, d3, d4,
                 resources, per_driver) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in METHOD_KEYS:
        m = d1[key]
        row = {
            "method": METHOD_LABELS[key],
            "samples": m["samples"],
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "balanced_accuracy": m["balanced_accuracy"],
            "alert_false_alarm_rate": m["alert_false_alarm_rate"],
        }
        for cls in ("alert", "drowsy", "yawning"):
            row[f"{cls}_precision"] = m["per_class"][cls]["precision"]
            row[f"{cls}_recall"] = m["per_class"][cls]["recall"]
            row[f"{cls}_fpr"] = m["per_class"][cls]["fpr"]
        rows.append(row)
    _write_csv(out_dir / "ch4_d1_drowsiness.csv", rows)
    per_driver_rows = []
    for target, metrics in per_driver["per_video"].items():
        thresholds = metrics["thresholds"]
        per_driver_rows.append({
            "target": target,
            "ear": thresholds["ear"],
            "mar": thresholds["mar"],
            "yawn_duration_s": thresholds["yawn_duration_s"],
            "microsleep_duration_s": thresholds["microsleep_duration_s"],
            "perclos": thresholds["perclos"],
            "sample_accuracy": metrics["accuracy"],
            "sample_macro_f1": metrics["macro_f1"],
            "full_video_accuracy": metrics["full_video_accuracy"],
            "full_video_macro_f1": metrics["full_video_macro_f1"],
        })
    _write_csv(out_dir / "ch4_d1_ear_mar_per_driver.csv", per_driver_rows)
    rows = []
    for key in DISTRACTION_KEYS:
        m = d2[key]
        rows.append({
            "method": {
                "ear_mar": "EAR/MAR", "cnn": "CNN-V2",
                "llm": "LLM 3B (fair, measurement-only)",
                "llm_7b": "LLM 7B (fair, measurement-only)",
            }[key],
            "samples": m["samples"],
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "balanced_accuracy": m["balanced_accuracy"],
            "false_alarm_rate": m["false_alarm_rate"],
            "alert_precision": m["per_class"]["alert"]["precision"],
            "alert_recall": m["per_class"]["alert"]["recall"],
            "distracted_precision": m["per_class"]["distracted"]["precision"],
            "distracted_recall": m["per_class"]["distracted"]["recall"],
        })
    _write_csv(out_dir / "ch4_d2_distraction.csv", rows)
    rows = []
    for event in EVENT_KEYS:
        for key in METHOD_KEYS:
            source_key = "llm" if key == "llm" else key
            m = d3[event][source_key]
            rows.append({
                "event_type": event,
                "method": METHOD_LABELS[key],
                "events": m["events"],
                "detected": m["detected"],
                "detection_rate": m["detection_rate"],
                "effective_before_end": m["effective_before_end"],
                "effective_rate": m["effective_rate"],
                "within_deadline": m["within_deadline"],
                "within_deadline_rate": m["within_deadline_rate"],
                "median_s": m["median_s"],
                "mean_s": m["mean_s"],
                "q1_s": m["q1_s"],
                "q3_s": m["q3_s"],
                "p90_s": m["p90_s"],
            })
    _write_csv(out_dir / "ch4_d3_trigger_lag.csv", rows)
    rows = []
    for event in EVENT_KEYS:
        for key in METHOD_KEYS:
            source_key = "llm" if key == "llm" else key
            m = d4["summary"][event][source_key]
            rows.append({
                "event_type": event,
                "method": METHOD_LABELS[key],
                "detected": m["detected"],
                "active_at_end": m["active_at_end"],
                "already_alert_at_end": m["already_alert_at_end"],
                "not_active_at_end": m["not_active_at_end"],
                "not_detected": m["not_detected"],
                "recovered": m["recovered"],
                "recovery_rate": m["recovery_rate"],
                "censored": m["censored"],
                "median_s": m["median_s"],
                "mean_s": m["mean_s"],
                "q1_s": m["q1_s"],
                "q3_s": m["q3_s"],
                "p90_s": m["p90_s"],
                "sustain_s": m["sustain_s"],
            })
    _write_csv(out_dir / "ch4_d4_recovery.csv", rows)
    rows = []
    for key, m in resources["methods"].items():
        rows.append({
            "method": {
                "ear_mar": "EAR/MAR", "cnn": "CNN-V2 integrated",
                "llm": "LLM 3B (fair, measurement-only)",
                "llm_7b": "LLM 7B (fair, measurement-only)",
                "override": "Deterministic override (no LLM)",
            }[key],
            "latency_ms": m["latency_ms"],
            "throughput_per_s": m["throughput_per_s"],
            "peak_memory_mb": m["peak_memory_mb"],
            "artifact_mb": m["artifact_mb"],
            "cpu_ms_per_frame": m["cpu_ms_per_frame"],
            "setup_ms": m["setup_ms"],
        })
    _write_csv(out_dir / "ch4_d5_resources.csv", rows)
    compact = {
        "protocol": {
            "llm": "Arm A only: threshold-free 10 s window, rubric-free prompt, "
                   "for both qwen2.5:3b and qwen2.5:7b. Arms B/C are excluded "
                   "from chapter 4.",
            "override": "not applied to any classification or event-level score",
        },
        "d1_drowsiness": d1,
        "d1_per_video": d1_video,
        "d1_ear_mar_per_driver": per_driver,
        "d2_distraction": d2,
        "d2_per_session": d2_session,
        "d3_trigger_lag": d3,
        "d4_recovery": d4,
        "d5_resources": resources,
        "source_files": {
            "drowsiness_llm_3b": "outputs/cockpit_decision_engine/fair_state_benchmark.json",
            "drowsiness_llm_7b": "outputs/cockpit_decision_engine/fair_state_benchmark_qwen7b.json",
            "drowsiness_reference": "outputs/cockpit_decision_engine/state_benchmark_test.json",
            "distraction_llm_3b": "outputs/cockpit_decision_engine/fair_distraction_benchmark.json",
            "distraction_llm_7b": "outputs/cockpit_decision_engine/fair_distraction_benchmark_qwen7b.json",
            "distraction_reference": "outputs/cockpit_decision_engine/distraction_model_comparison.json",
            "trigger_lag": "outputs/cockpit_decision_engine/detection_benchmark_test.json",
            "recovery": "fair_state_benchmark.json stream + detection events",
            "resources": "bench_cnn.json, bench_rule.json, method_comparison.json",
        },
    }
    path = out_dir / "ch4_metrics.json"
    path.write_text(json.dumps(compact, indent=2), encoding="utf-8")
    print(f"JSON: {path}")
def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Table: {path}")
def plot_d1(d1: dict, per_video: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 9.6))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()
    series = [
        ("ear_mar", "EAR/MAR global", COLORS["ear_mar"]),
        ("ear_mar_opt", "EAR/MAR per-driver", COLORS["ear_mar_opt"]),
        ("cnn", "CNN-V2", COLORS["cnn"]),
        ("llm", "LLM 3B (fair)", LLM_COLORS["llm"]),
        ("llm_7b", "LLM 7B (fair)", LLM_COLORS["llm_7b"]),
    ]
    width = 0.8 / len(series)
    groups = [
        ("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"),
        ("balanced_accuracy", "Balanced\naccuracy"),
        ("alert_recall", "Alert\nrecall"), ("drowsy_recall", "Drowsy\nrecall"),
        ("yawning_recall", "Yawning\nrecall"),
    ]
    x = np.arange(len(groups))
    for index, (key, label, color) in enumerate(series):
        values = [
            d1[key]["per_class"][metric.replace("_recall", "")]["recall"]
            if metric.endswith("_recall") else d1[key][metric]
            for metric, _ in groups
        ]
        bars = ax_a.bar(x + (index - (len(series) - 1) / 2.0) * width, values, width=width,
                        color=color, edgecolor="white", linewidth=0.7,
                        label=label, zorder=2)
        _bar_labels(ax_a, bars, fontsize=5.8)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([label for _, label in groups], fontsize=8.0)
    _style(ax_a, "D1a  Overall accuracy and class recall", "Score", (0.0, 1.12))
    groups_b = [
        ("alert_precision", "Alert\nprecision"), ("drowsy_precision", "Drowsy\nprecision"),
        ("yawning_precision", "Yawning\nprecision"), ("alert_far", "Alert false\nalarm rate"),
        ("drowsy_fpr", "Drowsy\nFPR"), ("yawning_fpr", "Yawning\nFPR"),
    ]
    for index, (key, label, color) in enumerate(series):
        values = []
        for metric, _ in groups_b:
            if metric == "alert_far":
                values.append(d1[key]["alert_false_alarm_rate"])
            elif metric.endswith("_precision"):
                values.append(d1[key]["per_class"][metric.replace("_precision", "")]["precision"])
            else:
                values.append(d1[key]["per_class"][metric.replace("_fpr", "")]["fpr"])
        bars = ax_b.bar(x + (index - (len(series) - 1) / 2.0) * width, values, width=width,
                        color=color, edgecolor="white", linewidth=0.7, zorder=2)
        _bar_labels(ax_b, bars, fontsize=5.8)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([label for _, label in groups_b], fontsize=7.4)
    _style(ax_b, "D1b  Precision and false-alarm rates (FPR lower is better)", "Score", (0.0, 1.12))
    targets = list(per_video.keys())
    xv = np.arange(len(targets))
    for ax, metric_key, title in (
        (ax_c, "macro_f1", "D1c  Per-video macro-F1"),
        (ax_d, "accuracy", "D1d  Per-video accuracy"),
    ):
        for index, (key, label, color) in enumerate(series):
            values = [per_video[target][key][metric_key] for target in targets]
            bars = ax.bar(xv + (index - (len(series) - 1) / 2.0) * width, values, width=width,
                          color=color, edgecolor="white", linewidth=0.7, zorder=2)
            _bar_labels(ax, bars, fontsize=6.0)
        ax.set_xticks(xv)
        ax.set_xticklabels([{"gB9": "gB_9", "gE29": "gE_29"}.get(t, t) for t in targets], fontsize=8.4)
        _style(ax, title, "Score", (0.0, 1.10))
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="white", label=l)
               for _, l, c in series]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.012),
               ncol=len(series), frameon=False, fontsize=8.4)
    fig.suptitle("D1  Drowsiness classification with the fair measurement-only LLMs (3B vs 7B)",
                 fontsize=15.0, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.945,
        f"{d1['cnn']['samples']} one-second samples, same frames and DMD labels for every method. "
        "Both LLMs receive a threshold-free 10 s window and the same rubric-free prompt; "
        "no PERCLOS, durations, CNN output or rule thresholds.",
        ha="center", va="top", fontsize=8.2, color="#444444", linespacing=1.25,
    )
    fig.tight_layout(rect=(0.0, 0.055, 1.0, 0.905))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")
def plot_d2(d2: dict, per_session: dict, payload: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.6),
                             gridspec_kw={"width_ratios": [1.2, 1.0]})
    ax_a, ax_b = axes
    series = [
        ("ear_mar", "EAR/MAR", COLORS["ear_mar"]),
        ("cnn", "CNN-V2", COLORS["cnn"]),
        ("llm", "LLM 3B (fair)", LLM_COLORS["llm"]),
        ("llm_7b", "LLM 7B (fair)", LLM_COLORS["llm_7b"]),
    ]
    groups = [
        ("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"),
        ("balanced_accuracy", "Balanced\naccuracy"),
        ("alert_precision", "Alert\nprecision"), ("alert_recall", "Alert\nrecall"),
        ("distracted_precision", "Distracted\nprecision"),
        ("distracted_recall", "Distracted\nrecall"),
        ("false_alarm_rate", "False alarm\nrate (FPR)"),
    ]
    x = np.arange(len(groups))
    width = 0.8 / len(series)
    for index, (key, label, color) in enumerate(series):
        values = []
        for metric, _ in groups:
            if metric.endswith("_precision") or metric.endswith("_recall"):
                cls, stat = metric.split("_", 1)
                values.append(d2[key]["per_class"][cls][stat])
            else:
                values.append(d2[key][metric])
        bars = ax_a.bar(x + (index - (len(series) - 1) / 2.0) * width, values, width=width,
                        color=color, edgecolor="white", linewidth=0.7,
                        label=label, zorder=2)
        _bar_labels(ax_a, bars, fontsize=6.2)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([label for _, label in groups], fontsize=7.4)
    _style(ax_a, "D2a  Distraction classification", "Score", (0.0, 1.12))
    sessions = sorted(per_session, key=lambda k: (per_session[k]["participant"], k))
    xs = np.arange(len(sessions))
    for index, (key, label, color) in enumerate(series):
        values = [per_session[session]["accuracy"][key] for session in sessions]
        bars = ax_b.bar(xs + (index - (len(series) - 1) / 2.0) * width, values, width=width,
                        color=color, edgecolor="white", linewidth=0.7, zorder=2)
        _bar_labels(ax_b, bars, fontsize=5.8)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([per_session[s].get("label", per_session[s]["participant"]) for s in sessions],
                         rotation=35, ha="right", fontsize=7.2)
    _style(ax_b, "D2b  Per-session accuracy (8 sessions)", "Accuracy", (0.0, 1.12))
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="white", label=l)
               for _, l, c in series]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.012),
               ncol=len(series), frameon=False, fontsize=8.8)
    fig.suptitle("D2  Distraction detection with the fair measurement-only LLMs (3B vs 7B)",
                 fontsize=15.0, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.935,
        f"Same {payload['samples']} sampled frames and DMD labels for all methods "
        f"({payload['class_counts']['alert']} alert / {payload['class_counts']['distracted']} distracted). "
        "Both LLMs use the same threshold-free 10 s window; DISTRACTED is the positive class.",
        ha="center", va="top", fontsize=8.2, color="#444444", linespacing=1.25,
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.90))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")
def plot_d3(d3: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.8),
                             gridspec_kw={"width_ratios": [1.2, 1.0]})
    ax_a, ax_b = axes
    series = [
        ("ear_mar", "EAR/MAR global", COLORS["ear_mar"]),
        ("ear_mar_opt", "EAR/MAR per-driver", COLORS["ear_mar_opt"]),
        ("cnn", "CNN-V2", COLORS["cnn"]),
        ("llm", "LLM 3B (fair)", LLM_COLORS["llm"]),
        ("llm_7b", "LLM 7B (fair)", LLM_COLORS["llm_7b"]),
    ]
    width = 0.8 / len(series)
    x = np.arange(len(EVENT_KEYS))
    for index, (key, label, color) in enumerate(series):
        medians, lows, highs = [], [], []
        for event in EVENT_KEYS:
            entry = d3[event][key]
            medians.append(entry["median_s"] if entry["median_s"] is not None else 0.0)
            lows.append(entry["q1_s"] if entry["q1_s"] is not None else 0.0)
            highs.append(entry["q3_s"] if entry["q3_s"] is not None else 0.0)
        positions = x + (index - (len(series) - 1) / 2.0) * width
        bars = ax_a.bar(positions, medians, width=width, color=color,
                        edgecolor="white", linewidth=0.7, label=label, zorder=2)
        yerr = np.array([[max(0.0, m - l) for m, l in zip(medians, lows)],
                         [max(0.0, h - m) for m, h in zip(medians, highs)]])
        ax_a.errorbar(positions, medians, yerr=yerr, fmt="none", ecolor="#333333",
                      elinewidth=1.0, capsize=3, zorder=4)
        for position, value, event in zip(positions, medians, EVENT_KEYS):
            entry = d3[event][key]
            label_text = f"{value:.2f}s\n(n={entry['n']})" if entry["n"] else "n/a"
            ax_a.text(position, value + 0.08, label_text, ha="center", va="bottom",
                      fontsize=6.4, zorder=6)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(["Drowsy events", "Yawning events"], fontsize=9.0)
    ax_a.set_ylabel("Δt_alert: onset → verified state (s)", fontsize=9.2)
    ax_a.set_title("D3a  Alert trigger lag: median and IQR", fontsize=11.0,
                   fontweight="bold", loc="left")
    ax_a.set_ylim(0, max(4.2, ax_a.get_ylim()[1]))
    ax_a.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax_a.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_a.spines[spine].set_visible(False)
    ax_a.legend(loc="upper right", frameon=False, fontsize=7.2, ncol=2)
    rates = [("detection_rate", "Detected\nany"),
             ("effective_rate", "Before\nevent end"),
             ("within_deadline_rate", "Within\n1 s")]
    xr = np.arange(len(rates))
    for index, (key, _, color) in enumerate(series):
        values = []
        for metric, _ in rates:
            total = sum(d3[e][key]["events"] for e in EVENT_KEYS)
            hit = sum(
                d3[e][key]["detected"] if metric == "detection_rate"
                else d3[e][key]["effective_before_end"] if metric == "effective_rate"
                else d3[e][key]["within_deadline"]
                for e in EVENT_KEYS
            )
            values.append(100.0 * hit / max(total, 1))
        bars = ax_b.bar(xr + (index - (len(series) - 1) / 2.0) * width, values, width=width,
                        color=color, edgecolor="white", linewidth=0.7, zorder=2)
        for bar, value in zip(bars, values):
            ax_b.text(bar.get_x() + bar.get_width() / 2.0, value + 1.2,
                      f"{value:.0f}%", ha="center", va="bottom", fontsize=6.6)
    ax_b.set_xticks(xr)
    ax_b.set_xticklabels([label for _, label in rates], fontsize=8.6)
    ax_b.set_ylabel("Events (%)", fontsize=9.2)
    ax_b.set_ylim(0, 112)
    ax_b.set_title("D3b  Event coverage and deadline performance", fontsize=11.0,
                   fontweight="bold", loc="left")
    ax_b.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax_b.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_b.spines[spine].set_visible(False)
    fig.suptitle("D3  Alert trigger lag on independent DMD events (gB_9 + gE_29)",
                 fontsize=15.0, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.935,
        "Δt_alert includes the method's inference latency and is measured from the event onset. "
        "The LLM outputs are 1 Hz fair-arm state streams with 2.83 s (3B) / 3.51 s (7B) latency.\n"
        "Misses are counted in D3b; the median uses detected events only.",
        ha="center", va="top", fontsize=8.2, color="#444444", linespacing=1.25,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")
def plot_d4(d4: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.8),
                             gridspec_kw={"width_ratios": [1.2, 1.0]})
    ax_a, ax_b = axes
    series = [
        ("ear_mar", "EAR/MAR global", COLORS["ear_mar"]),
        ("ear_mar_opt", "EAR/MAR per-driver", COLORS["ear_mar_opt"]),
        ("cnn", "CNN-V2", COLORS["cnn"]),
        ("llm", "LLM 3B (fair)", LLM_COLORS["llm"]),
        ("llm_7b", "LLM 7B (fair)", LLM_COLORS["llm_7b"]),
    ]
    width = 0.8 / len(series)
    x = np.arange(len(EVENT_KEYS))
    for index, (key, label, color) in enumerate(series):
        medians, lows, highs = [], [], []
        for event in EVENT_KEYS:
            entry = d4[event][key]
            medians.append(entry["median_s"] if entry["median_s"] is not None else 0.0)
            lows.append(entry["q1_s"] if entry["q1_s"] is not None else 0.0)
            highs.append(entry["q3_s"] if entry["q3_s"] is not None else 0.0)
        positions = x + (index - (len(series) - 1) / 2.0) * width
        bars = ax_a.bar(positions, medians, width=width, color=color,
                        edgecolor="white", linewidth=0.7, label=label, zorder=2)
        yerr = np.array([[max(0.0, m - l) for m, l in zip(medians, lows)],
                         [max(0.0, h - m) for m, h in zip(medians, highs)]])
        ax_a.errorbar(positions, medians, yerr=yerr, fmt="none", ecolor="#333333",
                      elinewidth=1.0, capsize=3, zorder=4)
        for position, event in zip(positions, EVENT_KEYS):
            if d4[event][key]["median_s"] is None:
                ax_a.text(position, 0.05, "n/a", ha="center", va="bottom",
                          fontsize=6.4, color="#555555", zorder=6)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(["After drowsy events", "After yawning events"], fontsize=9.0)
    ax_a.set_ylabel("Δt_recovery: event end → sustained alert (s)", fontsize=9.2)
    ax_a.set_title("D4a  Recovery latency: median and IQR", fontsize=11.0,
                   fontweight="bold", loc="left")
    ax_a.set_ylim(0, max(3.2, ax_a.get_ylim()[1]))
    ax_a.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax_a.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_a.spines[spine].set_visible(False)
    ax_a.legend(loc="upper right", frameon=False, fontsize=7.2, ncol=2)
    cats, vals, colors = [], [], []
    for event in EVENT_KEYS:
        for key, label, color in series:
            entry = d4[event][key]
            cats.append(f"{'Drowsy' if event == 'DROWSY' else 'Yawn'} · {label}")
            vals.append(100.0 * entry["recovery_rate"])
            colors.append(color)
    ys = np.arange(len(cats))[::-1]
    bars = ax_b.barh(ys, vals, height=0.68, color=colors,
                     edgecolor="white", linewidth=0.7, zorder=2)
    for bar, value in zip(bars, vals):
        ax_b.text(value + 1.5, bar.get_y() + bar.get_height() / 2.0,
                  f"{value:.0f}%", ha="left", va="center", fontsize=7.4)
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels(cats, fontsize=7.2)
    ax_b.set_xlabel("Recovered within 10 s (%)", fontsize=9.2)
    ax_b.set_xlim(0, 112)
    ax_b.set_title("D4b  Recovery rate (active near event end)", fontsize=11.0,
                   fontweight="bold", loc="left")
    ax_b.grid(axis="x", color="#dddddd", linewidth=0.7, zorder=0)
    ax_b.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_b.spines[spine].set_visible(False)
    fig.suptitle("D4  Recovery latency with the fair measurement-only LLMs (3B vs 7B)",
                 fontsize=15.0, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.935,
        "Recovery = first sustained ALERT after the ground-truth event end; 0.5 s sustain for "
        "CNN/EAR-MAR, 1.0 s for the 1 Hz LLM streams. Scored only when the method was active near the end.",
        ha="center", va="top", fontsize=8.2, color="#444444", linespacing=1.25,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")
def plot_d5(resources: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = resources["methods"]
    order = [
        ("ear_mar", "EAR/MAR\nrule", COLORS["ear_mar"]),
        ("cnn", "CNN-V2\nintegrated", COLORS["cnn"]),
        ("llm", "LLM 3B\n(fair)", LLM_COLORS["llm"]),
        ("llm_7b", "LLM 7B\n(fair)", LLM_COLORS["llm_7b"]),
        ("override", "Override\n(no LLM)", COLORS["ai_override"]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(17.0, 5.6))
    ax_lat, ax_thr, ax_mem, ax_art = axes.ravel()
    def panel(ax, values, labels, colors, title, ylabel, fmt, log_scale=True):
        positions = np.arange(len(values))
        numeric = [float(value) for value in values if value is not None]
        top = max(numeric) if numeric else 1.0
        if log_scale:
            ax.set_yscale("log")
            bottom = min(numeric) / 2.0 if numeric else 1.0
            ax.set_ylim(bottom=bottom, top=top * 3.0)
        else:
            ax.set_ylim(0, top * 1.18)
        for position, value, color in zip(positions, values, colors):
            if value is None:
                ax.text(position, top * 0.5, "n/a", ha="center", va="center",
                        fontsize=7.0, color="#666666")
                continue
            ax.bar([position], [value], color=color, edgecolor="white",
                   linewidth=0.7, zorder=2)
            text_y = value * 1.12 if log_scale else value + top * 0.025
            ax.text(position, text_y, fmt(value), ha="center", va="bottom",
                    fontsize=7.0)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, fontsize=6.8)
        ax.set_ylabel(ylabel, fontsize=8.6)
        ax.set_title(title, fontsize=10.0, fontweight="bold", loc="left")
        ax.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    def latency_fmt(v):
        return f"{v:.3f} ms" if v < 1 else f"{v:.1f} ms" if v < 10 else f"{v:,.0f} ms"
    def throughput_fmt(v):
        return f"{v:.3f}/s" if v < 1 else f"{v:.2f}/s" if v < 10 else f"{v:,.0f}/s"
    labels = [label for _, label, _ in order]
    colors = [color for _, _, color in order]
    panel(ax_lat, [methods[k]["latency_ms"] for k, _, _ in order], labels, colors,
          "D5a  Latency (log)", "Milliseconds", latency_fmt)
    panel(ax_thr, [methods[k]["throughput_per_s"] for k, _, _ in order], labels, colors,
          "D5b  Throughput (log)", "Updates per second", throughput_fmt)
    mem_order = [("ear_mar", "EAR/MAR", COLORS["ear_mar"]),
                 ("cnn", "CNN-V2", COLORS["cnn"]),
                 ("llm", "LLM 3B\n(GPU)", LLM_COLORS["llm"]),
                 ("llm_7b", "LLM 7B\n(GPU)", LLM_COLORS["llm_7b"])]
    panel(ax_mem, [methods[k]["peak_memory_mb"] for k, _, _ in mem_order],
          [l for _, l, _ in mem_order], [c for _, _, c in mem_order],
          "D5c  Peak memory", "Megabytes", lambda v: f"{v:,.0f} MB", log_scale=False)
    art_order = [("ear_mar", "EAR/MAR", COLORS["ear_mar"]),
                 ("cnn", "CNN-V2", COLORS["cnn"]),
                 ("llm", "qwen2.5:3b", LLM_COLORS["llm"]),
                 ("llm_7b", "qwen2.5:7b", LLM_COLORS["llm_7b"])]
    panel(ax_art, [methods[k]["artifact_mb"] for k, _, _ in art_order],
          [l for _, l, _ in art_order], [c for _, _, c in art_order],
          "D5d  Model artifact", "Megabytes", lambda v: f"{v:,.1f} MB", log_scale=False)
    fig.suptitle("D5  Hardware and edge resources with the fair LLMs (3B vs 7B)",
                 fontsize=15.0, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.93,
        f"{methods['llm']['latency_ms'] / 1000.0:.2f} s (3B) and "
        f"{methods['llm_7b']['latency_ms'] / 1000.0:.2f} s (7B) are one fair "
        "measurement-only state call; the override is a separate deterministic "
        "path (0.048 ms). Memory is Ollama VRAM (3B 2.2 GB / 7B 4.8 GB).",
        ha="center", va="top", fontsize=8.2, color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.88))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")
def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    d1_payload, fair_d1_3b, fair_d1_7b = load_d1_payload()
    d2_payload, fair_d2_3b, fair_d2_7b = load_d2_payload()
    detection = load_json(config.OUTPUT_DIR / "detection_benchmark_test.json")
    fair_latency_3b = float(fair_d1_3b["llm_fair"]["latency_ms"]["mean"]) / 1000.0
    fair_latency_7b = float(fair_d1_7b["llm_fair"]["latency_ms"]["mean"]) / 1000.0
    d1 = drowsiness_metrics(d1_payload)
    d1_video = per_video_drowsiness(d1_payload)
    per_driver = per_driver_ear_mar(d1_payload)
    d1["ear_mar_opt"] = per_driver["metrics"]
    for target, video_metrics in per_driver["per_video"].items():
        d1_video.setdefault(target, {})["ear_mar_opt"] = {
            "samples": video_metrics["samples"],
            "accuracy": video_metrics["accuracy"],
            "macro_f1": video_metrics["macro_f1"],
        }
    d2 = d2_payload["methods"]
    d2_session = {}
    for row in d2_payload["rows"]:
        session = row["session"]
        bucket = d2_session.setdefault(
            session,
            {"participant": row["participant"], "n": 0, "correct": {k: 0 for k in DISTRACTION_KEYS}},
        )
        bucket["n"] += 1
        truth = row["ground_truth"]
        for key, column in (("ear_mar", "ear_mar"), ("cnn", "cnn"), ("llm", "llm_fair")):
            prediction = str(row.get(column, "")).strip().lower()
            if key == "llm" and prediction not in ("alert", "distracted"):
                prediction = "other"
            if prediction == truth:
                bucket["correct"][key] += 1
    for row in fair_d2_7b["rows"]:
        bucket = d2_session[row["session"]]
        truth = row["ground_truth"]
        prediction = str(row.get("llm_fair", "")).strip().lower()
        if prediction not in ("alert", "distracted"):
            prediction = "other"
        if prediction == truth:
            bucket["correct"]["llm_7b"] += 1
    d2_session = {
        session: {
            "participant": bucket["participant"],
            "label": bucket["participant"] + "-" + (session.split("/")[3] if "/" in session else ""),
            "samples": bucket["n"],
            "accuracy": {k: round(v / max(bucket["n"], 1), 4) for k, v in bucket["correct"].items()},
        }
        for session, bucket in d2_session.items()
    }
    fair_rows_3b = fair_detection_payload(
        detection, fair_d1_3b, fair_latency_3b, method="AI state"
    )["rows"]
    fair_rows_7b = [
        row for row in fair_detection_payload(
            detection, fair_d1_7b, fair_latency_7b, method="AI shadow"
        )["rows"]
        if row["method"] == "AI shadow"
    ]
    d3 = _trigger_summary(fair_rows_3b + fair_rows_7b)
    driver_d3 = trigger_lag_per_driver(detection, per_driver["streams"])
    for event_type, values in driver_d3.items():
        d3[event_type].update(values)
    d4_3b = recovery_latency(
        detection,
        per_driver["streams"],
        ai_streams=fair_streams(fair_d1_3b),
    )
    d4_7b = recovery_latency(
        detection,
        per_driver["streams"],
        ai_streams=fair_streams(fair_d1_7b),
    )
    d3 = normalise_d3(d3)
    d4 = merge_d4(d4_3b, d4_7b)
    per_driver.pop("streams", None)
    resources = fair_resources(fair_d1_3b, fair_d1_7b)
    write_tables(out_dir, d1, d1_video, d2, d2_session, d3, d4, resources, per_driver)
    plot_d1(d1, d1_video, out_dir / "ch4_d1_drowsiness_classification.png")
    plot_d2(d2, d2_session, d2_payload, out_dir / "ch4_d2_distraction_classification.png")
    plot_d3(d3, out_dir / "ch4_d3_alert_trigger_lag.png")
    plot_d4(d4["summary"], out_dir / "ch4_d4_recovery_latency.png")
    plot_d5(resources, out_dir / "ch4_d5_edge_resources.png")
    print("\nD1 drowsiness")
    for key in METHOD_KEYS:
        m = d1[key]
        print(f"  {METHOD_LABELS[key]:<30} acc={m['accuracy']:.4f} "
              f"F1={m['macro_f1']:.4f} alert-FAR={m['alert_false_alarm_rate']:.4f}")
    print("\nD2 distraction")
    for key in DISTRACTION_KEYS:
        m = d2[key]
        print(f"  {key:<10} acc={m['accuracy']:.4f} F1={m['macro_f1']:.4f} "
              f"FPR={m['false_alarm_rate']:.4f}")
    print("\nD3 trigger lag (LLM = fair)")
    for event in EVENT_KEYS:
        for key in ("llm", "llm_7b"):
            m = d3[event][key]
            print(f"  {event:<8} {key:<7} detected={m['detected']}/{m['events']} "
                  f"median={m['median_s']} effective={m['effective_before_end']}")
    print("\nD4 recovery (LLM = fair)")
    for event in EVENT_KEYS:
        for key in ("llm", "llm_7b"):
            m = d4["summary"][event][key]
            print(f"  {event:<8} {key:<7} active={m['active_at_end']} "
                  f"recovered={m['recovered']} median={m['median_s']} "
                  f"rate={m['recovery_rate']}")
    print("\nD5 resources")
    for key, m in resources["methods"].items():
        print(f"  {key:<12} latency={m['latency_ms']} ms mem={m['peak_memory_mb']} MB")
if __name__ == "__main__":
    main()
