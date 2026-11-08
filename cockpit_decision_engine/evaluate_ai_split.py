"""Evaluate the AI decision layer on the same 14/2 split as the CNN.

Development set: the 14 DMD videos the CNN trains/validates on.  The AI has no
learned parameters; the rule thresholds used by its guardrail were tuned on
those 14 videos (``outputs/rule_tuning.json``).  This script evaluates the
frozen AI prompt + guardrail on the two CNN test videos:

* ``gB_9``  - male, no glasses
* ``gE_29`` - female, glasses

It writes one state benchmark per video and a combined benchmark.  The output
contains the raw LLM state before and after the deterministic guardrail, so the
guardrail intervention rate can be reported directly.

Usage::

    venv-agents\\Scripts\\python.exe -m cockpit_decision_engine.evaluate_ai_split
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
from .evaluate_state import (
    _float,
    _load_csv,
    _norm_state,
    build_ground_truth,
    score,
)
from .llm import OllamaStructuredClient, StructuredLLMError
from .nodes.risk_evaluator import RISK_SYSTEM
from .policy import apply_risk_guardrails, evaluate_safety
from .state import (
    DMSMetrics,
    RiskAssessment,
    VehicleTelemetry,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--sample-seconds", type=float, default=1.0)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--targets",
        default="gB9,gE29",
        help="Comma-separated target keys from config.AI_TEST_TARGETS.",
    )
    parser.add_argument("--limit-samples", type=int, default=0,
                        help="Smoke-test only: cap the number of samples per video.")
    parser.add_argument("--merge-existing", action="store_true",
                        help="Do not call the LLM; merge existing per-target JSONs into "
                             "state_benchmark_test.json.")
    parser.add_argument("--ignore-cnn-distraction", action="store_true",
                        help="Set cnn_distracted_prob to 0 for the drowsy/yawn state "
                             "benchmark; the DMD distraction branch is evaluated separately.")
    return parser.parse_args()


def baseline_yaw(rule_csv: Path) -> float:
    rows = _load_csv(rule_csv)
    values = [_float(row.get("yaw"), float("nan")) for row in rows[:300]]
    values = [value for value in values if value == value]
    return round(statistics.median(values), 2) if values else config.DEFAULT_YAW_BASELINE_DEG


def build_rows_for_target(
    key: str,
    *,
    sample_seconds: float,
    limit_samples: int,
    model_name: str | None,
    ignore_cnn_distraction: bool = False,
) -> list[dict]:
    target = config.AI_TEST_TARGETS[key]
    cnn_path: Path = target["cnn_csv"]
    rule_path: Path = target["rule_csv"]
    annotation: Path = target["annotation"]
    fps = float(target["fps"])

    if not cnn_path.is_file():
        raise FileNotFoundError(
            f"Missing CNN per-frame CSV for {key}: {cnn_path}\n"
            "Run deep-learning-model/src/demo_video.py for that video first."
        )
    if not rule_path.is_file():
        raise FileNotFoundError(
            f"Missing tuned rule per-frame CSV for {key}: {rule_path}\n"
            "Run src/tune_rule_thresholds.py --run-test first."
        )

    cnn_rows = {int(row["frame"]): row for row in _load_csv(cnn_path)}
    rule_rows = {int(row["frame"]): row for row in _load_csv(rule_path)}
    gt = build_ground_truth(annotation, fps)
    baseline = baseline_yaw(rule_path)

    step = max(1, int(round(fps * sample_seconds)))
    frame_end = len(gt) - 1
    frames = [
        frame for frame in range(0, frame_end + 1, step)
        if int(gt[frame]) >= 0 and frame in cnn_rows and frame in rule_rows
    ]
    if limit_samples > 0:
        frames = frames[:limit_samples]

    print(
        f"[{key}] {target['name']} | {len(frames)} samples | "
        f"baseline yaw {baseline:.2f} deg",
        flush=True,
    )

    client = OllamaStructuredClient(model_name=model_name)

    rows: list[dict] = []
    failures = 0
    latencies: list[float] = []

    for index, frame in enumerate(frames, start=1):
        cnn = cnn_rows[frame]
        rule = rule_rows[frame]
        raw_yaw = _float(rule.get("yaw"))
        yaw_deviation = round(raw_yaw - baseline, 3)
        geometry_distracted = abs(yaw_deviation) >= config.YAW_DISTRACTION_DEG
        cnn_state = str(cnn.get("cnn_state") or "unknown").lower()
        # The dual-crop export has p_mouth_yawn; the old demo export used the
        # four-class p_yawning.  Prefer the dedicated mouth branch when present.
        mouth_yawn = cnn.get("p_mouth_yawn")
        if mouth_yawn in (None, ""):
            mouth_yawn = cnn.get("p_yawning")
        distraction_prob = cnn.get("p_distraction")
        if distraction_prob in (None, ""):
            distraction_prob = cnn.get("p_distracted")

        dms = DMSMetrics(
            ear=_float(rule.get("ear")),
            mar=_float(rule.get("mar")),
            perclos=_float(rule.get("perclos")),
            microsleep_duration_sec=_float(cnn.get("closed_s")),
            head_pose_yaw=yaw_deviation,
            cnn_face_state=cnn_state if cnn_state in {
                "alert", "distracted", "drowsy", "yawning", "no_face", "unknown"
            } else "unknown",
            cnn_eye_closed_prob=_float(cnn.get("p_closed")),
            cnn_mouth_yawn_prob=_float(mouth_yawn),
            cnn_drowsy_prob=_float(cnn.get("p_drowsy")),
            cnn_distracted_prob=(
                0.0 if ignore_cnn_distraction else _float(distraction_prob)
            ),
            geometry_distracted=geometry_distracted,
            raw_head_pose_yaw=raw_yaw,
            cnn_state_raw=cnn_state,
        )
        telemetry = VehicleTelemetry(
            vehicle_speed_kmh=100.0,
            lane_departure_warning=False,
            time_of_day=str(target["time_of_day"]),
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

        changed = ai_raw != ai_guarded
        if not changed:
            direction = "unchanged"
        elif ai_raw == "ALERT" and ai_guarded != "ALERT":
            direction = "raised"
        elif ai_raw != "ALERT" and ai_guarded == "ALERT":
            direction = "lowered"
        else:
            direction = "relabelled"

        gt_name = {0: "ALERT", 1: "DROWSY", 2: "YAWNING"}[int(gt[frame])]
        rows.append(
            {
                "target": key,
                "video": str(target["video"]),
                "frame": frame,
                "time_s": round(frame / fps, 3),
                "ground_truth": gt_name,
                "cnn": _norm_state(cnn_state),
                "ear_mar": _norm_state(rule.get("state")),
                "ai_raw": ai_raw,
                "ai_guarded": ai_guarded,
                "risk_level": risk_level,
                "cause": cause,
                "latency_ms": round(latency_ms, 2),
                "guardrail_changed": int(changed),
                "guardrail_direction": direction,
            }
        )
        if index % 10 == 0 or index == len(frames):
            print(
                f"  {index}/{len(frames)} | frame {frame} | gt={gt_name} "
                f"cnn={rows[-1]['cnn']} rule={rows[-1]['ear_mar']} "
                f"ai_raw={ai_raw} ai={ai_guarded} | {latency_ms / 1000:.2f}s",
                flush=True,
            )

    return rows


def summarize(rows: list[dict]) -> dict:
    gts = [row["ground_truth"] for row in rows]
    methods = {
        "cnn": score([row["cnn"] for row in rows], gts),
        "ear_mar": score([row["ear_mar"] for row in rows], gts),
        "ai_raw": score([row["ai_raw"] for row in rows], gts),
        "ai_guarded": score([row["ai_guarded"] for row in rows], gts),
    }
    latencies = [float(row["latency_ms"]) for row in rows]
    changed = [row for row in rows if row["guardrail_changed"]]
    directions = {
        name: sum(1 for row in rows if row["guardrail_direction"] == name)
        for name in ("raised", "lowered", "relabelled", "unchanged")
    }
    counts = {
        "ALERT": sum(1 for value in gts if value == "ALERT"),
        "DROWSY": sum(1 for value in gts if value == "DROWSY"),
        "YAWNING": sum(1 for value in gts if value == "YAWNING"),
    }
    return {
        "samples": len(rows),
        "class_counts": counts,
        "methods": methods,
        "ai_latency_ms": {
            "mean": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "median": round(statistics.median(latencies), 2) if latencies else 0.0,
            "p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2)
            if latencies else 0.0,
        },
        "llm_failures": sum(1 for row in rows if row["ai_raw"] == "UNKNOWN"),
        "guardrail": {
            "changed": len(changed),
            "changed_rate": round(len(changed) / max(len(rows), 1), 4),
            **directions,
        },
    }


def write_target(
    key: str,
    rows: list[dict],
    out_dir: Path,
    sample_seconds: float,
) -> dict:
    payload = summarize(rows)
    target = config.AI_TEST_TARGETS[key]
    payload.update({
        "video": str(target["video"]),
        "annotation": str(target["annotation"]),
        "cnn_csv": str(target["cnn_csv"]),
        "rule_csv": str(target["rule_csv"]),
        "fps": float(target["fps"]),
        "sample_seconds": sample_seconds,
        "rows": rows,
    })
    csv_path = out_dir / f"state_benchmark_{key}.csv"
    json_path = out_dir / f"state_benchmark_{key}.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[{key}] CSV: {csv_path}")
    print(f"[{key}] JSON: {json_path}")
    return payload


def plot_state(payload: dict, out_path: Path) -> None:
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
        ("CNN (dual-crop)", "cnn", "#2f7fb8"),
        ("EAR/MAR (tuned)", "ear_mar", "#e08a1e"),
        ("AI + guardrail", "ai_guarded", "#2e8b57"),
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
        color="#1b1b1b",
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
            color="#1b1b1b",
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
        Patch(facecolor="#2f7fb8", edgecolor="white", label="CNN (dual-crop)"),
        Patch(facecolor="#e08a1e", edgecolor="white", label="EAR/MAR (tuned)"),
        Patch(facecolor="#2e8b57", edgecolor="white", label="AI + guardrail"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#1b1b1b",
               markeredgecolor="white", markersize=7, label="AI raw (LLM only)"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=8.4, ncol=2)

    fig.text(
        0.5, 0.965,
        "Driver-state determination on the held-out 14/2 test split",
        ha="center", va="center", fontsize=15.0, fontweight="bold",
    )
    counts = payload["class_counts"]
    fig.text(
        0.5, 0.925,
        f"{payload['samples']} one-second samples (gB_9 + gE_29)  ·  "
        f"DMD OpenLABEL ground truth  ·  blinks ignored  ·  "
        f"ALERT={counts['ALERT']}, DROWSY={counts['DROWSY']}, "
        f"YAWNING={counts['YAWNING']}  ·  same frames for all methods",
        ha="center", va="center", fontsize=8.7, color="#444444",
    )
    latency = payload["ai_latency_ms"]
    fig.text(
        0.5, 0.012,
        f"AI raw = one qwen2.5:3b call before guardrails; AI + guardrail = after deterministic state guardrail. "
        f"State-call latency: mean {latency['mean'] / 1000:.2f} s, median {latency['median'] / 1000:.2f} s. "
        f"Full cockpit decision ~2.1 s (latest contract run).",
        ha="center", va="bottom", fontsize=7.8, color="#555555",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    selected = [item.strip() for item in args.targets.split(",") if item.strip()]
    unknown = [key for key in selected if key not in config.AI_TEST_TARGETS]
    if unknown:
        raise SystemExit(f"Unknown target(s): {unknown}; choose from {list(config.AI_TEST_TARGETS)}")

    all_rows: list[dict] = []
    per_target: dict[str, dict] = {}

    for key in selected:
        if args.merge_existing:
            path = args.out_dir / f"state_benchmark_{key}.json"
            if not path.is_file():
                raise FileNotFoundError(f"Missing existing benchmark: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows = payload["rows"]
            per_target[key] = payload
        else:
            rows = build_rows_for_target(
                key,
                sample_seconds=args.sample_seconds,
                limit_samples=args.limit_samples,
                model_name=args.model,
                ignore_cnn_distraction=args.ignore_cnn_distraction,
            )
            per_target[key] = write_target(key, rows, args.out_dir, args.sample_seconds)
        all_rows.extend(rows)

    combined = summarize(all_rows)
    combined.update({
        "targets": selected,
        "per_target": per_target,
        "rows": all_rows,
        "split": {
            "development": "14 CNN train/validation videos",
            "test": selected,
            "note": "The AI prompt and guardrail are frozen; the rule thresholds "
                    "used by the guardrail were tuned on the 14-video development set.",
        },
    })
    combined_json = args.out_dir / "state_benchmark_test.json"
    combined_csv = args.out_dir / "state_benchmark_test.csv"
    combined_json.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    with combined_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print("\nAI state benchmark on the 14/2 split")
    for label, key in (
        ("CNN", "cnn"),
        ("EAR/MAR", "ear_mar"),
        ("AI raw", "ai_raw"),
        ("AI + guardrail", "ai_guarded"),
    ):
        m = combined["methods"][key]
        print(
            f"  {label:<15} acc={m['accuracy']:.4f}  macro-F1={m['macro_f1']:.4f}  "
            f"alert-R={m['alert_recall']:.4f}  drowsy-R={m['drowsy_recall']:.4f}  "
            f"yawn-R={m['yawning_recall']:.4f}"
        )
    g = combined["guardrail"]
    print(
        f"  guardrail changed {g['changed']}/{combined['samples']} "
        f"({g['changed_rate'] * 100:.1f}%): raised={g['raised']} "
        f"lowered={g['lowered']} relabelled={g['relabelled']}"
    )
    print(
        f"  AI latency mean {combined['ai_latency_ms']['mean'] / 1000:.2f}s "
        f"median {combined['ai_latency_ms']['median'] / 1000:.2f}s "
        f"failures={combined['llm_failures']}"
    )
    plot_state(combined, args.out_dir / "state_comparison_test.png")
    print(f"\nCombined JSON: {combined_json}")
    print(f"Combined CSV:  {combined_csv}")


if __name__ == "__main__":
    main()
