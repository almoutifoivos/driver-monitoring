"""Performance-cost and change-detection benchmark for the three methods.

Speed and memory come from the real measurement runs:
  * CNN / EAR/MAR: ``bench_cnn.json`` / ``bench_rule.json`` (300 frames).
  * AI: state-call latency from ``state_benchmark_gB9.json`` and full cockpit
    latency from ``method_comparison.json`` / the latest cockpit report.

Detection latency uses real events on the held-out gB_9 video:
  * eye-closure (DROWSY) events from DMD OpenLABEL,
  * yawning events from DMD OpenLABEL,
  * head-turn (DISTRACTED) events from calibrated |yaw| >= 20 deg for >= 1 s.

For each event we measure the first correct detection and add the method's
inference latency.  A miss is reported as a miss, not hidden.

Usage::

    venv-agents\\Scripts\\python.exe -m cockpit_decision_engine.evaluate_detection
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from . import config
from .evaluate_state import ANNOTATION, VIDEO_FPS, baseline_yaw, build_ground_truth

OUT = config.OUTPUT_DIR
CNN_COLOR = "#2f7fb8"
RULE_COLOR = "#e08a1e"
AI_COLOR = "#2e8b57"
AI_FULL_COLOR = "#14532d"
OVERRIDE_COLOR = "#0b2e1a"
CLASSES = ["DROWSY", "YAWNING", "DISTRACTED"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    return parser.parse_args()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        if not value and start is not None:
            if index - start >= min_len:
                out.append((start, index - 1))
            start = None
    if start is not None and len(mask) - start >= min_len:
        out.append((start, len(mask) - 1))
    return out


def _first_frame(pred, target: str, start: int, end: int):
    for frame in range(start, end + 1):
        if pred(frame) == target:
            return frame
    return None


def _first_ai(ai_rows: list[tuple[float, str]], target: str, start: float, end: float):
    for time_s, state in ai_rows:
        if start <= time_s <= end and state == target:
            return time_s
    return None


def _aggregate(rows: list[dict], method: str, event_type: str) -> dict:
    subset = [row for row in rows if row["method"] == method and row["event_type"] == event_type]
    detected = [row for row in subset if row["delay_s"] is not None]
    delays = [float(row["delay_s"]) for row in detected]
    return {
        "events": len(subset),
        "detected": len(detected),
        "detection_rate": round(len(detected) / max(len(subset), 1), 3),
        "median_delay_s": round(statistics.median(delays), 3) if delays else None,
        "mean_delay_s": round(statistics.mean(delays), 3) if delays else None,
    }


def build(args: argparse.Namespace) -> dict:
    cnn_rows = {int(row["frame"]): row for row in _load_csv(config.FULL_CNN_CSV)}
    rule_rows = {int(row["frame"]): row for row in _load_csv(
        config.DEEP_ROOT / "outputs" / "rule_based" / "gB_9" / "frames.csv"
    )}
    ai_rows = [
        (float(row["time_s"]), row["ai_guarded"])
        for row in _load_csv(OUT / "state_benchmark_gB9.csv")
    ]
    gt = build_ground_truth(ANNOTATION, VIDEO_FPS)
    baseline = baseline_yaw()
    rule_yaw = np.array([abs(float(row["yaw"]) - baseline) for row in rule_rows.values()])

    events = {
        "DROWSY": _runs(gt == 1, round(0.3 * VIDEO_FPS)),
        "YAWNING": _runs(gt == 2, round(0.3 * VIDEO_FPS)),
        "DISTRACTED": _runs(rule_yaw >= config.YAW_DISTRACTION_DEG,
                            round(1.0 * VIDEO_FPS)),
    }

    cnn_speed = _load_json(OUT / "bench_cnn.json")
    rule_speed = _load_json(OUT / "bench_rule.json")
    state_bench = _load_json(OUT / "state_benchmark_gB9.json")
    comparison = _load_json(OUT / "method_comparison.json")
    cnn_latency = cnn_speed["per_frame"]["mean_ms"] / 1000.0
    rule_latency = rule_speed["per_frame"]["mean_ms"] / 1000.0
    ai_state_ms = float(state_bench["ai_latency_ms"]["mean"])
    ai_state_latency = ai_state_ms / 1000.0
    ai_full_ms = float(comparison["ai_agent"]["normal_latency_ms"])
    ai_override_ms = float(comparison["ai_agent"]["override_latency_ms"])

    rows: list[dict] = []
    for event_type, spans in events.items():
        target = event_type
        for start, end in spans:
            onset_s = start / VIDEO_FPS
            end_s = end / VIDEO_FPS
            # CNN/SVM frame methods.
            for method, pred, latency in (
                ("CNN", lambda frame, t=target: str(cnn_rows[frame]["cnn_state"]).upper(), cnn_latency),
                (
                    "EAR/MAR",
                    lambda frame, t=target: (
                        str(rule_rows[frame]["state"]).upper()
                        if t in {"DROWSY", "YAWNING"}
                        else ("DISTRACTED" if rule_rows[frame]["distracted"] == "1" else "ALERT")
                    ),
                    rule_latency,
                ),
            ):
                frame = _first_frame(pred, target, start, end)
                delay = (frame / VIDEO_FPS - onset_s + latency) if frame is not None else None
                rows.append(
                    {
                        "event_type": event_type,
                        "method": method,
                        "onset_s": round(onset_s, 3),
                        "event_end_s": round(end_s, 3),
                        "duration_s": round(end_s - onset_s, 3),
                        "detected": frame is not None,
                        "detection_time_s": round(frame / VIDEO_FPS, 3) if frame is not None else None,
                        "delay_s": round(delay, 3) if delay is not None else None,
                        "inference_latency_s": round(latency, 4),
                    }
                )
            ai_time = _first_ai(ai_rows, target, onset_s, end_s)
            ai_delay = (
                ai_time - onset_s + ai_state_latency if ai_time is not None else None
            )
            rows.append(
                {
                    "event_type": event_type,
                    "method": "AI agent",
                    "onset_s": round(onset_s, 3),
                    "event_end_s": round(end_s, 3),
                    "duration_s": round(end_s - onset_s, 3),
                    "detected": ai_time is not None,
                    "detection_time_s": round(ai_time, 3) if ai_time is not None else None,
                    "delay_s": round(ai_delay, 3) if ai_delay is not None else None,
                    "inference_latency_s": round(ai_state_latency, 4),
                }
            )

    summary = {
        event_type: {
            method: _aggregate(rows, method, event_type)
            for method in ("CNN", "EAR/MAR", "AI agent")
        }
        for event_type in CLASSES
    }

    return {
        "video": str(config.REAL_VIDEO),
        "frames": len(gt),
        "fps": VIDEO_FPS,
        "events": {
            event_type: [
                {"onset_s": round(start / VIDEO_FPS, 3),
                 "end_s": round(end / VIDEO_FPS, 3),
                 "duration_s": round((end - start) / VIDEO_FPS, 3)}
                for start, end in spans
            ]
            for event_type, spans in events.items()
        },
        "summary": summary,
        "rows": rows,
        "speed": {
            "cnn": {
                "per_frame_ms": cnn_speed["per_frame"]["mean_ms"],
                "p95_ms": cnn_speed["per_frame"]["p95_ms"],
                "throughput_fps": round(1000.0 / cnn_speed["per_frame"]["mean_ms"], 2),
                "setup_ms": cnn_speed["setup_ms"],
                "peak_rss_mb": cnn_speed["peak_rss_mb"],
                "model_size_mb": cnn_speed["model_size_mb"],
                "cpu_ms_per_frame": cnn_speed["cpu_ms_per_frame"],
                "device": cnn_speed["device"],
            },
            "ear_mar": {
                "per_frame_ms": rule_speed["per_frame"]["mean_ms"],
                "p95_ms": rule_speed["per_frame"]["p95_ms"],
                "throughput_fps": round(1000.0 / rule_speed["per_frame"]["mean_ms"], 2),
                "setup_ms": rule_speed["setup_ms"],
                "peak_rss_mb": rule_speed["peak_rss_mb"],
                "model_size_mb": rule_speed["model_size_mb"],
                "cpu_ms_per_frame": rule_speed["cpu_ms_per_frame"],
                "device": rule_speed["device"],
            },
            "ai": {
                "state_decision_ms": round(ai_state_ms, 2),
                "full_decision_ms": round(ai_full_ms, 2),
                "override_ms": round(ai_override_ms, 4),
                "state_decisions_per_s": round(1000.0 / ai_state_ms, 3),
                "full_decisions_per_s": round(1000.0 / ai_full_ms, 3),
                "override_decisions_per_s": round(1000.0 / ai_override_ms, 1),
                "model_size_mb": 1900.0,
                "gpu_memory_mb": 2200.0,
                "device": "GPU (ollama ps: 100% GPU)",
            },
        },
        "environment": {
            "cpu": "local CPU benchmark",
            "note": "CNN/rule measured on 300 frames from gB_9; AI measured on "
                    "129 one-second state decisions and the full cockpit run.",
        },
    }


def plot(payload: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    speed = payload["speed"]
    fig = plt.figure(figsize=(16.4, 10.2))
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.0, 1.0], hspace=0.42, wspace=0.26,
        left=0.075, right=0.97, top=0.86, bottom=0.10,
    )
    ax_lat = fig.add_subplot(gs[0, :])
    ax_det = fig.add_subplot(gs[1, 0])
    ax_res = fig.add_subplot(gs[1, 1])

    # ------------------------------------------------------------------ #
    # Latency / throughput
    # ------------------------------------------------------------------ #
    labels = [
        "EAR/MAR\nper frame",
        "CNN\nper frame",
        "AI agent\nstate decision",
        "AI agent\nfull decision",
        "AI hard\noverride",
    ]
    latencies = [
        speed["ear_mar"]["per_frame_ms"],
        speed["cnn"]["per_frame_ms"],
        speed["ai"]["state_decision_ms"],
        speed["ai"]["full_decision_ms"],
        speed["ai"]["override_ms"],
    ]
    throughputs = [
        f"{speed['ear_mar']['throughput_fps']:.1f} fps",
        f"{speed['cnn']['throughput_fps']:.1f} fps",
        f"{speed['ai']['state_decisions_per_s']:.2f} dec/s",
        f"{speed['ai']['full_decisions_per_s']:.2f} dec/s",
        f"{speed['ai']['override_decisions_per_s']:.0f} dec/s",
    ]
    colors = [RULE_COLOR, CNN_COLOR, AI_COLOR, AI_FULL_COLOR, OVERRIDE_COLOR]
    y = np.arange(len(labels))[::-1]
    bars = ax_lat.barh(y, latencies, color=colors, edgecolor="white",
                       linewidth=0.8, height=0.58, zorder=2)
    for bar, value, throughput in zip(bars, latencies, throughputs):
        if value >= 1000:
            label = f"{value / 1000.0:.2f} s"
        elif value >= 1:
            label = f"{value:.1f} ms"
        else:
            label = f"{value * 1000:.0f} us"
        ax_lat.text(
            value * 1.20, bar.get_y() + bar.get_height() / 2.0,
            f"{label}   ({throughput})", va="center", ha="left",
            fontsize=8.8, fontweight="bold",
        )
    ax_lat.set_xscale("log")
    ax_lat.set_xlim(0.01, 20000)
    ax_lat.set_xticks([0.01, 0.1, 1, 10, 100, 1000, 10000])
    ax_lat.set_xticklabels(["0.01", "0.1", "1", "10", "100", "1k", "10k"], fontsize=8.2)
    ax_lat.set_yticks(y)
    ax_lat.set_yticklabels(labels, fontsize=9.0)
    ax_lat.set_xlabel("Latency (ms, log scale)", fontsize=10.0)
    ax_lat.set_title("Speed / throughput  ·  same gB_9 source frames",
                     fontsize=11.0, fontweight="bold", loc="left")
    ax_lat.grid(axis="x", color="#dddddd", linewidth=0.7, zorder=0)
    ax_lat.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_lat.spines[spine].set_visible(False)
    ax_lat.text(
        0.99, 0.04,
        "AI runs on GPU (100% GPU per ollama ps); CNN/EAR-MAR run on CPU.",
        transform=ax_lat.transAxes, ha="right", va="bottom", fontsize=7.8,
        color="#555555",
    )

    # ------------------------------------------------------------------ #
    # Detection delay
    # ------------------------------------------------------------------ #
    method_order = ["CNN", "EAR/MAR", "AI agent"]
    method_colors = [CNN_COLOR, RULE_COLOR, AI_COLOR]
    bar_width = 0.26
    x = np.arange(len(CLASSES))
    max_delay = 3.2
    for index, (method, color) in enumerate(zip(method_order, method_colors)):
        values = []
        annotations = []
        for event_type in CLASSES:
            summary = payload["summary"][event_type][method]
            delay = summary["median_delay_s"]
            values.append(delay if delay is not None else 0.0)
            annotations.append(
                f"{summary['detected']}/{summary['events']}"
                + (f"\n{delay:.2f}s" if delay is not None else "\nmiss")
            )
        bars = ax_det.bar(
            x + (index - 1) * bar_width, values, width=bar_width,
            color=color, edgecolor="white", linewidth=0.7, label=method, zorder=2,
        )
        for bar, annotation in zip(bars, annotations):
            ax_det.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(bar.get_height() + 0.08, max_delay - 0.1),
                annotation, ha="center", va="bottom", fontsize=7.8,
            )
    ax_det.set_xticks(x)
    ax_det.set_xticklabels(["Eye closure\n(DROWSY)", "Yawn\n(YAWNING)", "Head turn\n(DISTRACTED)"],
                           fontsize=8.6)
    ax_det.set_ylim(0.0, max_delay)
    ax_det.set_ylabel("Median detection delay (s)", fontsize=9.5)
    ax_det.set_title("Change detection latency  ·  lower is better",
                     fontsize=10.8, fontweight="bold", loc="left")
    ax_det.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax_det.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_det.spines[spine].set_visible(False)
    ax_det.legend(loc="upper left", frameon=False, fontsize=8.4, ncol=3)
    ax_det.text(
        0.99, 0.96,
        "labels: detected/events · median delay\nAI delay includes 1.62 s inference + 1 s sampling",
        transform=ax_det.transAxes, ha="right", va="top", fontsize=7.4,
        color="#555555",
    )

    # ------------------------------------------------------------------ #
    # Resource footprint
    # ------------------------------------------------------------------ #
    resource_labels = ["Peak memory", "Model size"]
    cnn_res = [speed["cnn"]["peak_rss_mb"], speed["cnn"]["model_size_mb"]]
    rule_res = [speed["ear_mar"]["peak_rss_mb"], speed["ear_mar"]["model_size_mb"]]
    ai_res = [speed["ai"]["gpu_memory_mb"], speed["ai"]["model_size_mb"]]
    xr = np.arange(len(resource_labels))
    width = 0.25
    series = [
        ("CNN (RAM/CPU)", cnn_res, CNN_COLOR),
        ("EAR/MAR (RAM/CPU)", rule_res, RULE_COLOR),
        ("AI (GPU)", ai_res, AI_COLOR),
    ]
    for index, (label, values, color) in enumerate(series):
        bars = ax_res.bar(
            xr + (index - 1) * width, values, width=width, color=color,
            edgecolor="white", linewidth=0.7, label=label, zorder=2,
        )
        for bar, value in zip(bars, values):
            ax_res.text(
                bar.get_x() + bar.get_width() / 2.0, value * 1.12,
                f"{value:.0f} MB", ha="center", va="bottom", fontsize=7.8,
            )
    ax_res.set_yscale("log")
    ax_res.set_ylim(1, 10000)
    ax_res.set_xticks(xr)
    ax_res.set_xticklabels(resource_labels, fontsize=9.0)
    ax_res.set_ylabel("Megabytes (log scale)", fontsize=9.5)
    ax_res.set_title("Resource footprint", fontsize=10.8, fontweight="bold", loc="left")
    ax_res.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax_res.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_res.spines[spine].set_visible(False)
    ax_res.legend(loc="upper left", frameon=False, fontsize=8.0)

    fig.text(
        0.5, 0.965,
        "Performance cost and face-change detection: CNN vs EAR/MAR vs AI agent",
        ha="center", va="center", fontsize=15.4, fontweight="bold",
    )
    fig.text(
        0.5, 0.925,
        "Same held-out gB_9 video  ·  CNN/EAR-MAR measured on 300 frames  ·  "
        "AI measured on 129 one-second state decisions  ·  video decode excluded from per-frame compute",
        ha="center", va="center", fontsize=8.9, color="#444444",
    )
    fig.text(
        0.5, 0.012,
        "Detection delay = first correct state output after event onset + method inference latency. "
        "Misses are counted as misses. The AI pays a 1.62 s state-call cost plus 1 s decision sampling; "
        "the deterministic override stays at ~57 us.",
        ha="center", va="bottom", fontsize=7.8, color="#555555",
    )
    fig.text(
        0.5, 0.002,
        f"CPU time per frame: CNN {speed['cnn']['cpu_ms_per_frame']:.1f} ms, "
        f"EAR/MAR {speed['ear_mar']['cpu_ms_per_frame']:.1f} ms. "
        "AI uses the GPU (100% GPU per ollama ps); host RSS is small, GPU memory is the cost.",
        ha="center", va="bottom", fontsize=7.4, color="#777777",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")


def main() -> None:
    args = parse_args()
    payload = build(args)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "detection_benchmark.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_path = out_dir / "detection_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(payload["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(payload["rows"])
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")

    print("\nDetection summary (median delay in seconds; detected/events)")
    for event_type in CLASSES:
        print(f"  {event_type}")
        for method in ("CNN", "EAR/MAR", "AI agent"):
            row = payload["summary"][event_type][method]
            delay = row["median_delay_s"]
            print(
                f"    {method:<9} {row['detected']}/{row['events']} "
                f"({row['detection_rate'] * 100:.0f}%) "
                f"median={delay if delay is not None else 'miss'}"
            )
    plot(payload, out_dir / "performance_cost.png")


if __name__ == "__main__":
    main()
