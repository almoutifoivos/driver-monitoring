"""Evaluate all three methods as driver-state estimators on held-out gB_9.

The AI agent is given the same per-sample DMS metrics as the deployed system,
but no deterministic risk band or safety flags.  It must determine the driver
state itself with one qwen2.5:3b call.  CNN and EAR/MAR predictions come from
their existing per-frame outputs on the same sampled frames.

Ground truth follows the DMD OpenLABEL mapping used to build the training set:
yawning intervals -> YAWNING, long closures (>= 0.8 s) -> DROWSY, other blinks
ignored, open eyes -> ALERT.

Usage::

    venv-agents\\Scripts\\python.exe -m cockpit_decision_engine.evaluate_state
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np

from . import config
from .llm import OllamaStructuredClient, StructuredLLMError
from .nodes.risk_evaluator import RISK_SYSTEM
from .policy import apply_risk_guardrails, evaluate_safety
from .state import (
    DMSMetrics,
    DriverState,
    RiskAssessment,
    VehicleTelemetry,
)

CNN_CSV = config.FULL_CNN_CSV
RULE_CSV = config.DEEP_ROOT / "outputs" / "rule_based" / "gB_9" / "frames.csv"
ANNOTATION = (
    config.DEEP_ROOT
    / "raw"
    / "dmd"
    / "dmd"
    / "gB"
    / "9"
    / "s5"
    / "gB_9_s5_2019-03-07T16;31;48+01;00_rgb_ann_drowsiness.json"
)
VIDEO_FPS = 29.76
CLASSES = ["ALERT", "DROWSY", "YAWNING"]
PRED_CLASSES = ["ALERT", "DISTRACTED", "DROWSY", "YAWNING", "UNKNOWN"]
COLORS = {"CNN": "#2f7fb8", "EAR/MAR": "#e08a1e", "AI agent": "#2e8b57"}
RAW_COLOR = "#1b1b1b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--sample-seconds", type=float, default=1.0)
    parser.add_argument("--model", default=None)
    return parser.parse_args()


def _load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(value, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _norm_state(value: str) -> str:
    text = str(value or "UNKNOWN").strip().upper()
    if text == "DISTRACTED":
        return "DISTRACTED"
    return text if text in CLASSES else "UNKNOWN"


def build_ground_truth(annotation_path: Path, fps: float) -> np.ndarray:
    data = json.loads(annotation_path.read_text(encoding="utf-8"))["openlabel"]
    frame_end = int(data["frame_intervals"][0]["frame_end"])
    intervals = {
        action["type"]: action.get("frame_intervals", [])
        for action in data["actions"].values()
    }
    label = np.full(frame_end + 1, -1, dtype=np.int8)

    for interval in intervals.get("eyes_state/open", []):
        label[max(0, interval["frame_start"]):min(frame_end, interval["frame_end"]) + 1] = 0

    blinks = intervals.get("blinks/blinking", [])
    for interval in blinks:
        label[max(0, interval["frame_start"]):min(frame_end, interval["frame_end"]) + 1] = -1

    for interval in intervals.get("eyes_state/close", []):
        start = max(0, interval["frame_start"])
        end = min(frame_end, interval["frame_end"])
        if end < start:
            continue
        if (end - start + 1) / fps < 0.8:
            continue
        host = next(
            (blink for blink in blinks
             if blink["frame_start"] <= start and blink["frame_end"] >= end),
            None,
        )
        target = host or interval
        label[max(0, target["frame_start"]):min(frame_end, target["frame_end"]) + 1] = 1

    for name in ("yawning/Yawning with hand", "yawning/Yawning without hand"):
        for interval in intervals.get(name, []):
            label[max(0, interval["frame_start"]):min(frame_end, interval["frame_end"]) + 1] = 2
    return label


def baseline_yaw() -> float:
    rows = _load_csv(config.FULL_RULE_CSV)
    values = [_float(row.get("yaw"), float("nan")) for row in rows[:300]]
    values = [value for value in values if value == value]
    return round(statistics.median(values), 2) if values else config.DEFAULT_YAW_BASELINE_DEG


def score(preds: list[str], gts: list[str]) -> dict:
    # Failed/unparseable LLM calls are counted as wrong, not silently dropped.
    pairs = [(pred if pred in PRED_CLASSES else "UNKNOWN", gt)
             for pred, gt in zip(preds, gts)]
    if not pairs:
        return {"samples": 0, "accuracy": 0.0, "macro_f1": 0.0}
    correct = sum(1 for pred, gt in pairs if pred == gt)
    accuracy = correct / len(pairs)
    recalls, precisions, f1s = {}, {}, {}
    for cls in CLASSES:
        true_positive = sum(1 for pred, gt in pairs if gt == cls and pred == cls)
        support = sum(1 for _, gt in pairs if gt == cls)
        predicted = sum(1 for pred, _ in pairs if pred == cls)
        recalls[cls] = true_positive / support if support else 0.0
        precisions[cls] = true_positive / predicted if predicted else 0.0
        f1s[cls] = (
            2 * precisions[cls] * recalls[cls] / (precisions[cls] + recalls[cls])
            if (precisions[cls] + recalls[cls])
            else 0.0
        )
    confusion = {pred: {gt: 0 for gt in CLASSES} for pred in PRED_CLASSES}
    for pred, gt in pairs:
        confusion[pred][gt] += 1
    return {
        "samples": len(pairs),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(statistics.mean(f1s.values()), 4),
        "alert_recall": round(recalls["ALERT"], 4),
        "drowsy_recall": round(recalls["DROWSY"], 4),
        "yawning_recall": round(recalls["YAWNING"], 4),
        "alert_precision": round(precisions["ALERT"], 4),
        "drowsy_precision": round(precisions["DROWSY"], 4),
        "yawning_precision": round(precisions["YAWNING"], 4),
        "confusion": confusion,
    }


def run(args: argparse.Namespace) -> dict:
    cnn_rows = {int(row["frame"]): row for row in _load_csv(CNN_CSV)}
    rule_rows = {int(row["frame"]): row for row in _load_csv(RULE_CSV)}
    gt = build_ground_truth(ANNOTATION, VIDEO_FPS)
    baseline = baseline_yaw()

    step = max(1, int(round(VIDEO_FPS * args.sample_seconds)))
    frame_end = len(gt) - 1
    frames = [
        frame for frame in range(0, frame_end + 1, step)
        if int(gt[frame]) >= 0 and frame in cnn_rows and frame in rule_rows
    ]
    print(f"Samples: {len(frames)} | classes: "
          f"ALERT={sum(1 for f in frames if int(gt[f]) == 0)} "
          f"DROWSY={sum(1 for f in frames if int(gt[f]) == 1)} "
          f"YAWNING={sum(1 for f in frames if int(gt[f]) == 2)}")

    client = OllamaStructuredClient(model_name=args.model)
    rows = []
    failures = 0
    latencies = []
    for index, frame in enumerate(frames, start=1):
        cnn = cnn_rows[frame]
        rule = rule_rows[frame]
        raw_yaw = _float(rule.get("yaw"))
        yaw_dev = round(raw_yaw - baseline, 3)
        geometry_distracted = abs(yaw_dev) >= config.YAW_DISTRACTION_DEG
        cnn_state = str(cnn.get("cnn_state") or "unknown").lower()
        dms = DMSMetrics(
            ear=_float(rule.get("ear")),
            mar=_float(rule.get("mar")),
            perclos=_float(rule.get("perclos")),
            microsleep_duration_sec=_float(cnn.get("closed_s")),
            head_pose_yaw=yaw_dev,
            cnn_face_state=cnn_state if cnn_state in {
                "alert", "distracted", "drowsy", "yawning", "no_face", "unknown"
            } else "unknown",
            cnn_eye_closed_prob=_float(cnn.get("p_closed")),
            cnn_mouth_yawn_prob=_float(cnn.get("p_yawning")),
            cnn_drowsy_prob=_float(cnn.get("p_drowsy")),
            cnn_distracted_prob=_float(cnn.get("p_distracted")),
            geometry_distracted=geometry_distracted,
            raw_head_pose_yaw=raw_yaw,
            cnn_state_raw=cnn_state,
        )
        telemetry = VehicleTelemetry(
            vehicle_speed_kmh=100.0,
            lane_departure_warning=False,
            time_of_day=config.REAL_TIME_OF_DAY,
        )
        context = {
            "dms": dms.model_dump(mode="json"),
            "vehicle": telemetry.model_dump(mode="json"),
        }
        user = (
            "Determine the driver state for this one-second sample from the "
            "sensor evidence only. Do not assume a scenario.\n"
            + json.dumps(context, indent=2)
            + "\n\nReturn JSON with keys: driver_state, risk_level, "
            "primary_cause, reasoning."
        )

        started = time.perf_counter()
        try:
            result = client.structured(RiskAssessment, RISK_SYSTEM, user)
            ai_risk = result.value
            ai_raw = _norm_state(ai_risk.driver_state.value)
            safety = evaluate_safety(dms, telemetry)
            guarded = apply_risk_guardrails(ai_risk, dms, telemetry, safety)
            ai_guarded = _norm_state(guarded.driver_state.value)
            risk_level = guarded.risk_level.value
            cause = guarded.primary_cause.value
        except StructuredLLMError as error:
            failures += 1
            ai_raw = "UNKNOWN"
            ai_guarded = "UNKNOWN"
            risk_level = "UNKNOWN"
            cause = f"LLM_ERROR: {error}"
        latency_ms = (time.perf_counter() - started) * 1000.0
        latencies.append(latency_ms)

        gt_name = {0: "ALERT", 1: "DROWSY", 2: "YAWNING"}[int(gt[frame])]
        rows.append(
            {
                "frame": frame,
                "time_s": round(frame / VIDEO_FPS, 3),
                "ground_truth": gt_name,
                "cnn": _norm_state(cnn_state),
                "ear_mar": _norm_state(rule.get("state")),
                "ai_raw": ai_raw,
                "ai_guarded": ai_guarded,
                "risk_level": risk_level,
                "cause": cause,
                "latency_ms": round(latency_ms, 2),
            }
        )
        if index % 10 == 0 or index == len(frames):
            print(
                f"  {index}/{len(frames)} | frame {frame} | gt={gt_name} "
                f"cnn={rows[-1]['cnn']} rule={rows[-1]['ear_mar']} "
                f"ai={ai_guarded} | {latency_ms / 1000:.2f}s",
                flush=True,
            )

    gts = [row["ground_truth"] for row in rows]
    methods = {
        "cnn": score([row["cnn"] for row in rows], gts),
        "ear_mar": score([row["ear_mar"] for row in rows], gts),
        "ai_raw": score([row["ai_raw"] for row in rows], gts),
        "ai_guarded": score([row["ai_guarded"] for row in rows], gts),
    }
    payload = {
        "video": str(config.REAL_VIDEO),
        "annotation": str(ANNOTATION),
        "fps": VIDEO_FPS,
        "sample_seconds": args.sample_seconds,
        "samples": len(rows),
        "class_counts": {
            "ALERT": sum(1 for value in gts if value == "ALERT"),
            "DROWSY": sum(1 for value in gts if value == "DROWSY"),
            "YAWNING": sum(1 for value in gts if value == "YAWNING"),
        },
        "methods": methods,
        "ai_latency_ms": {
            "mean": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "median": round(statistics.median(latencies), 2) if latencies else 0.0,
            "p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2)
            if latencies else 0.0,
        },
        "llm_failures": failures,
        "rows": rows,
    }
    return payload


def plot(payload: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    methods = payload["methods"]
    metrics = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("alert_recall", "Alert\nrecall"),
        ("drowsy_recall", "Drowsy\nrecall"),
        ("yawning_recall", "Yawning\nrecall"),
    ]
    x = np.arange(len(metrics))
    width = 0.26
    series = [
        ("CNN", "cnn", COLORS["CNN"]),
        ("EAR/MAR", "ear_mar", COLORS["EAR/MAR"]),
        ("AI agent", "ai_guarded", COLORS["AI agent"]),
    ]

    fig = plt.figure(figsize=(13.8, 7.6))
    ax = fig.add_axes([0.075, 0.235, 0.895, 0.60])
    for index, (label, key, color) in enumerate(series):
        values = [methods[key][metric] for metric, _ in metrics]
        bars = ax.bar(
            x + (index - 1) * width,
            values,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            label=label,
            zorder=2,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 0.015,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                zorder=5,
            )

    raw_values = [methods["ai_raw"][metric] for metric, _ in metrics]
    ax.scatter(
        x,
        raw_values,
        marker="D",
        s=66,
        color=RAW_COLOR,
        edgecolor="white",
        linewidth=1.0,
        zorder=6,
        label="AI raw (LLM only)",
    )
    for xpos, value in zip(x, raw_values):
        above = value < 0.10
        ax.text(
            xpos,
            value + (0.025 if above else -0.045),
            f"{value:.2f}",
            ha="center",
            va="bottom" if above else "top",
            fontsize=6.8,
            color=RAW_COLOR,
            zorder=7,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=9.0)
    ax.set_ylim(-0.04, 1.10)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_ylabel("Score vs DMD frame-level ground truth", fontsize=10.0)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    handles = [
        Patch(facecolor=COLORS["CNN"], edgecolor="white", label="CNN (dual-crop)"),
        Patch(facecolor=COLORS["EAR/MAR"], edgecolor="white", label="EAR/MAR rule-based"),
        Patch(facecolor=COLORS["AI agent"], edgecolor="white", label="AI agent (guarded)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=RAW_COLOR,
               markeredgecolor="white", markersize=7, label="AI raw (LLM only)"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=8.4, ncol=2)

    fig.text(
        0.5, 0.965,
        "Driver-state determination on the held-out gB_9 test video",
        ha="center", va="center", fontsize=15.0, fontweight="bold",
    )
    counts = payload["class_counts"]
    fig.text(
        0.5, 0.925,
        f"{payload['samples']} one-second samples  ·  DMD OpenLABEL ground truth  ·  "
        f"blinks ignored  ·  ALERT={counts['ALERT']}, DROWSY={counts['DROWSY']}, "
        f"YAWNING={counts['YAWNING']}  ·  same frames for all methods",
        ha="center", va="center", fontsize=8.7, color="#444444",
    )
    latency = payload["ai_latency_ms"]
    fig.text(
        0.5, 0.012,
        f"AI raw = one qwen2.5:3b call before guardrails; AI agent = after deterministic state guardrail. "
        f"State-call latency: mean {latency['mean'] / 1000:.2f} s, median {latency['median'] / 1000:.2f} s "
        f"(one LLM call). Full cockpit decision uses two calls (~2.8 s). CNN ~42.9 ms/frame; EAR/MAR ~12.3 ms/frame.",
        ha="center", va="bottom", fontsize=7.8, color="#555555",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")


def main() -> None:
    args = parse_args()
    payload = run(args)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "state_benchmark_gB9.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(payload["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(payload["rows"])
    json_path = out_dir / "state_benchmark_gB9.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")

    print("\nDriver-state comparison (same held-out gB_9 frames)")
    for label, key in (
        ("CNN", "cnn"),
        ("EAR/MAR", "ear_mar"),
        ("AI raw", "ai_raw"),
        ("AI guarded", "ai_guarded"),
    ):
        m = payload["methods"][key]
        print(
            f"  {label:<11} acc={m['accuracy']:.4f}  macro-F1={m['macro_f1']:.4f}  "
            f"alert-R={m['alert_recall']:.4f}  drowsy-R={m['drowsy_recall']:.4f}  "
            f"yawn-R={m['yawning_recall']:.4f}"
        )
    print(
        f"  AI latency: mean {payload['ai_latency_ms']['mean'] / 1000:.2f} s  "
        f"median {payload['ai_latency_ms']['median'] / 1000:.2f} s  "
        f"failures={payload['llm_failures']}"
    )
    plot(payload, out_dir / "state_comparison_gB9.png")


if __name__ == "__main__":
    main()
