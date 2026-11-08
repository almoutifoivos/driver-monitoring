"""Event-level detection benchmark on the same 14/2 split.

For every ground-truth event on the two CNN test videos, measure whether each
method produced the correct state *before the event ended*.  This is stricter
than the original benchmark, which counted a decision made inside the event even
if its inference latency pushed the output past the event end.

Methods:
* CNN       - per-frame MobileNetV4 state + inference latency
* EAR/MAR   - per-frame rule state + inference latency
* AI state  - one qwen2.5:3b state call + inference latency
* AI shadow- full state + HMI decision latency (the warning the driver sees)

Usage::

    venv-agents\\Scripts\\python.exe -m cockpit_decision_engine.evaluate_detection_split
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from . import config
from .evaluate_state import _float, _load_csv, build_ground_truth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument("--targets", default="gB9,gE29")
    parser.add_argument("--deadline", type=float, default=1.0,
                        help="Fast-reaction deadline in seconds after onset.")
    parser.add_argument("--min-event-seconds", type=float, default=0.3)
    return parser.parse_args()


def runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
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


def baseline_yaw(rule_csv: Path) -> float:
    rows = _load_csv(rule_csv)
    values = [_float(row.get("yaw"), float("nan")) for row in rows[:300]]
    values = [value for value in values if value == value]
    return round(statistics.median(values), 2) if values else config.DEFAULT_YAW_BASELINE_DEG


def load_speed() -> tuple[float, float, float, float]:
    cnn = json.loads((config.OUTPUT_DIR / "bench_cnn.json").read_text(encoding="utf-8"))
    rule = json.loads((config.OUTPUT_DIR / "bench_rule.json").read_text(encoding="utf-8"))
    state = json.loads((config.OUTPUT_DIR / "state_benchmark_test.json").read_text(encoding="utf-8"))
    comp_path = config.OUTPUT_DIR / "method_comparison.json"
    full_ms = 2770.11
    if comp_path.is_file():
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        full_ms = float(comp.get("ai_agent", {}).get("normal_latency_ms", full_ms))
    return (
        cnn["per_frame"]["mean_ms"] / 1000.0,
        rule["per_frame"]["mean_ms"] / 1000.0,
        float(state["ai_latency_ms"]["mean"]) / 1000.0,
        full_ms / 1000.0,
    )


def first_frame(rows: dict[int, dict], target: str, start: int, end: int, key: str) -> int | None:
    for frame in range(start, end + 1):
        row = rows.get(frame)
        if row is not None and str(row.get(key, "")).upper() == target:
            return frame
    return None


def first_ai(ai_rows: list[dict], target: str, start: float, end: float) -> float | None:
    for row in ai_rows:
        time_s = float(row["time_s"])
        if start <= time_s <= end and str(row["ai_guarded"]).upper() == target:
            return time_s
    return None


def event_rows(
    *,
    event_type: str,
    onset_s: float,
    end_s: float,
    duration_s: float,
    method: str,
    detection_time_s: float | None,
    latency_s: float,
    deadline_s: float,
) -> dict:
    if detection_time_s is None:
        output_s = None
        delay_s = None
    else:
        output_s = detection_time_s + latency_s
        delay_s = output_s - onset_s
    return {
        "event_type": event_type,
        "method": method,
        "onset_s": round(onset_s, 3),
        "event_end_s": round(end_s, 3),
        "duration_s": round(duration_s, 3),
        "duration_bucket": (
            "short_<2s" if duration_s < 2.0
            else "medium_2_4s" if duration_s < 4.0
            else "long_>=4s"
        ),
        "detected_any": detection_time_s is not None,
        "detection_time_s": round(detection_time_s, 3) if detection_time_s is not None else None,
        "output_time_s": round(output_s, 3) if output_s is not None else None,
        "delay_s": round(delay_s, 3) if delay_s is not None else None,
        "inference_latency_s": round(latency_s, 4),
        "effective_before_end": bool(
            output_s is not None and output_s <= end_s + 1e-9
        ),
        "effective_within_deadline": bool(
            output_s is not None and output_s <= onset_s + deadline_s + 1e-9
        ),
    }


def aggregate(
    rows: list[dict],
    method: str,
    event_type: str,
    duration_bucket: str | None = None,
) -> dict:
    subset = [row for row in rows if row["method"] == method and row["event_type"] == event_type]
    if duration_bucket is not None:
        subset = [row for row in subset if row["duration_bucket"] == duration_bucket]
    detected = [row for row in subset if row["detected_any"]]
    effective = [row for row in subset if row["effective_before_end"]]
    deadline = [row for row in subset if row["effective_within_deadline"]]
    delays = [float(row["delay_s"]) for row in detected]
    effective_delays = [float(row["delay_s"]) for row in effective]
    not_applicable = len(subset) == 0
    if not_applicable and method == "CNN" and event_type == "DISTRACTED":
        reason = "state-only CNN has no head-pose/yaw input"
    elif not_applicable:
        reason = "no events in this slice"
    else:
        reason = ""

    return {
        "events": len(subset),
        "detected_any": len(detected),
        "effective_before_end": len(effective),
        "effective_rate": round(len(effective) / max(len(subset), 1), 3),
        "within_deadline": len(deadline),
        "within_deadline_rate": round(len(deadline) / max(len(subset), 1), 3),
        "median_delay_any_s": round(statistics.median(delays), 3) if delays else None,
        "median_effective_delay_s": (
            round(statistics.median(effective_delays), 3) if effective_delays else None
        ),
        "not_applicable": not_applicable,
        "reason": reason,
    }


def build_target(key: str, deadline_s: float, min_event_seconds: float) -> list[dict]:
    target = config.AI_TEST_TARGETS[key]
    fps = float(target["fps"])
    gt = build_ground_truth(target["annotation"], fps)
    cnn_rows = {int(row["frame"]): row for row in _load_csv(target["cnn_csv"])}
    rule_rows = {int(row["frame"]): row for row in _load_csv(target["rule_csv"])}
    ai_rows = _load_csv(config.OUTPUT_DIR / f"state_benchmark_{key}.csv")
    cnn_latency, rule_latency, ai_state_latency, ai_full_latency = load_speed()
    min_len = round(min_event_seconds * fps)

    # Only independent DMD OpenLABEL events are scored here. Distraction is a
    # separate DMD-labeled benchmark; the rule-yaw proxy is not a common metric
    # and is not used for cross-method comparison.
    events = {
        "DROWSY": runs(gt == 1, min_len),
        "YAWNING": runs(gt == 2, min_len),
    }

    rows: list[dict] = []
    for event_type, spans in events.items():
        for start, end in spans:
            onset_s = start / fps
            end_s = end / fps
            duration_s = end_s - onset_s

            cnn_frame = first_frame(cnn_rows, event_type, start, end, "cnn_state")
            rows.append(event_rows(
                event_type=event_type,
                onset_s=onset_s, end_s=end_s, duration_s=duration_s,
                method="CNN",
                detection_time_s=(cnn_frame / fps) if cnn_frame is not None else None,
                latency_s=cnn_latency,
                deadline_s=deadline_s,
            ))

            rule_frame = first_frame(rule_rows, event_type, start, end, "state")
            rows.append(event_rows(
                event_type=event_type,
                onset_s=onset_s, end_s=end_s, duration_s=duration_s,
                method="EAR/MAR",
                detection_time_s=(rule_frame / fps) if rule_frame is not None else None,
                latency_s=rule_latency,
                deadline_s=deadline_s,
            ))

            ai_time = first_ai(ai_rows, event_type, onset_s, end_s)
            rows.append(event_rows(
                event_type=event_type,
                onset_s=onset_s, end_s=end_s, duration_s=duration_s,
                method="AI state",
                detection_time_s=ai_time,
                latency_s=ai_state_latency,
                deadline_s=deadline_s,
            ))
            rows.append(event_rows(
                event_type=event_type,
                onset_s=onset_s, end_s=end_s, duration_s=duration_s,
                method="AI shadow",
                detection_time_s=ai_time,
                latency_s=ai_full_latency,
                deadline_s=deadline_s,
            ))

    for row in rows:
        row["target"] = key
    return rows


def plot(payload: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    event_types = ["DROWSY", "YAWNING"]
    methods = ["CNN", "EAR/MAR", "AI state", "AI shadow"]
    display = {
        "CNN": "CNN",
        "EAR/MAR": "EAR/MAR",
        "AI state": "AI state",
        "AI shadow": "AI shadow",
    }
    colors = ["#2f7fb8", "#e08a1e", "#2e8b57", "#14532d"]
    width = 0.19
    x = np.arange(len(event_types))

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    for index, (method, color) in enumerate(zip(methods, colors)):
        values = [
            100.0 * payload["summary"][event][method]["effective_rate"]
            for event in event_types
        ]
        bars = ax.bar(
            x + (index - 1.5) * width,
            values,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            label=display[method],
            zorder=2,
        )
        for bar, event, value in zip(bars, event_types, values):
            row = payload["summary"][event][method]
            rate = 100.0 * row["effective_rate"]
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.5,
                f"{rate:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        ["Drowsy\n(eye closure)", "Yawning"],
        fontsize=9.5,
    )
    ax.set_ylim(0, 125)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylabel("Effective detection before event end (%)", fontsize=10)
    ax.set_title(
        "Effective detection on common DMD labels (gB_9 + gE_29)",
        fontsize=13,
        fontweight="bold",
        loc="left",
    )
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, ncol=2)
    fig.text(
        0.01, 0.005,
        "Effective = output time (decision + inference latency) is no later than the annotated event end. "
        "Only independent DMD OpenLABEL events are scored; the rule-yaw distraction proxy is not a cross-method metric.\n"
        "Distraction is evaluated separately on DMD gaze/distraction labels: the integrated CNN branch is 0.646/0.540.\n"
        "AI shadow = LLM state + 2-call explanation path, not the emergency HMI; the deterministic override is 0.048 ms.",
        ha="left", va="bottom", fontsize=6.2, color="#555555", linespacing=1.2,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Figure: {out_path}")


def main() -> None:
    args = parse_args()
    selected = [item.strip() for item in args.targets.split(",") if item.strip()]
    all_rows: list[dict] = []
    per_target: dict[str, dict] = {}

    for key in selected:
        rows = build_target(key, args.deadline, args.min_event_seconds)
        all_rows.extend(rows)
        per_target[key] = {
            event_type: {
                method: aggregate(rows, method, event_type)
                for method in ("CNN", "EAR/MAR", "AI state", "AI shadow")
            }
            for event_type in ("DROWSY", "YAWNING")
        }
        print(f"[{key}] event rows: {len(rows)}")

    summary = {
        event_type: {
            method: aggregate(all_rows, method, event_type)
            for method in ("CNN", "EAR/MAR", "AI state", "AI shadow")
        }
        for event_type in ("DROWSY", "YAWNING")
    }
    by_duration = {
        event_type: {
            bucket: {
                method: aggregate(all_rows, method, event_type, bucket)
                for method in ("CNN", "EAR/MAR", "AI state", "AI shadow")
            }
            for bucket in ("short_<2s", "medium_2_4s", "long_>=4s")
        }
        for event_type in ("DROWSY", "YAWNING")
    }
    payload = {
        "split": {
            "development": "14 CNN train/validation videos",
            "test": selected,
        },
        "deadline_s": args.deadline,
        "min_event_seconds": args.min_event_seconds,
        "summary": summary,
        "by_duration": by_duration,
        "per_target": per_target,
        "rows": all_rows,
        "note": "effective_before_end = output time (decision time + inference latency) "
                "is no later than the annotated event end. Only independent DMD "
                "OpenLABEL DROWSY and YAWNING events are scored here. The rule-yaw "
                "distraction proxy is deliberately excluded because it is method-specific "
                "and not a common benchmark; distraction is evaluated separately on DMD "
                "gaze/distraction labels. The 'AI shadow' key is the LLM state + two-call "
                "explanation path, not the emergency HMI; the deterministic override is "
                "separate.",
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "detection_benchmark_test.json"
    csv_path = args.out_dir / "detection_benchmark_test.csv"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    display = {"AI shadow": "AI shadow"}
    print("\nEffective detection before the event ends (n / total)")
    for event_type in ("DROWSY", "YAWNING"):
        print(f"  {event_type}")
        for method in ("CNN", "EAR/MAR", "AI state", "AI shadow"):
            row = summary[event_type][method]
            if row["events"] == 0:
                print(
                    f"    {display.get(method, method):<11} N/A (no yaw input; not scored)"
                )
                continue
            print(
                f"    {display.get(method, method):<11} any={row['detected_any']}/{row['events']} "
                f"before_end={row['effective_before_end']}/{row['events']} "
                f"within_{args.deadline:g}s={row['within_deadline']}/{row['events']} "
                f"median_eff={row['median_effective_delay_s']}"
            )
    print("\nEffective detection by event duration")
    for event_type in ("DROWSY", "YAWNING"):
        print(f"  {event_type}")
        for bucket in ("short_<2s", "medium_2_4s", "long_>=4s"):
            values = []
            for method in ("CNN", "EAR/MAR", "AI state", "AI shadow"):
                row = by_duration[event_type][bucket][method]
                values.append(
                    f"{method}={row['effective_before_end']}/{row['events']}"
                )
            print(f"    {bucket:<12} " + "  ".join(values))
    figure_path = args.out_dir / "effective_detection_split.png"
    plot(payload, figure_path)
    print(f"\nJSON: {json_path}")
    print(f"CSV:  {csv_path}")


if __name__ == "__main__":
    main()


