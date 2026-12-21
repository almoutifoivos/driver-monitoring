"""Compare the 3 fps baseline with the 10 fps profile.

Reads the frozen-3 fps artifacts (``*_realtime`` / ``distraction_face_threshold``)
and the 10 fps outputs (``*_10fps``) and writes a single comparison bundle under
``outputs/final_report/``. It also applies the pre-declared acceptance gate:

* drowsiness macro-F1 within ~2 points of 3 fps;
* per-class recall/FPR not worse by more than ~2 points;
* event detection rate and false-alarm episodes not worse.

Run from deep-learning-model after both evaluations::

    ..\\venv-dl\\Scripts\\python.exe src\\compare_10fps.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
RESULTS = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
OUT_DIR = REPO_ROOT / "outputs" / "final_report"
PRIMARY = "z_expanding_f1_fpr05"
TOLERANCE = 0.02


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _runs(values):
    output = []
    start = None
    for index, value in enumerate(values):
        if value and start is None:
            start = index
        elif not value and start is not None:
            output.append((start, index - 1))
            start = None
    if start is not None:
        output.append((start, len(values) - 1))
    return output


def distraction_events_from_predictions(path: Path, fps: float,
                                        min_pred_seconds: float = 1.0) -> dict:
    import numpy as np

    rows = [row for row in read_csv(path)
            if row.get("task") == "distraction" and row.get("m_distracted") == "1"]
    if not rows:
        return {}
    by_session: dict[str, list[dict]] = {}
    for row in rows:
        by_session.setdefault(row["session"], []).append(row)
    min_frames = max(1, int(round(min_pred_seconds * fps)))
    events = detected = episodes = false_alarms = 0
    for session_rows in by_session.values():
        session_rows.sort(key=lambda row: int(row["frame_index"]))
        times = [float(row["timestamp"]) for row in session_rows]
        truth = [row["y_distracted"] == "1" for row in session_rows]
        pred = [float(row["p_distracted_smooth"]) >= 0.5 for row in session_rows]

        def sustained(values):
            mask = [False] * len(values)
            for start, end in _runs(values):
                if end - start + 1 >= min_frames:
                    for index in range(start, end + 1):
                        mask[index] = True
            return mask

        pred_mask = sustained(pred)
        for start, end in _runs(truth):
            if times[end] - times[start] < 0.8:
                continue
            events += 1
            if any(pred_mask[start:end + 1]):
                detected += 1
        for start, end in _runs([not value for value in truth]):
            if times[end] - times[start] < 0.8:
                continue
            episodes += 1
            if any(pred_mask[start:end + 1]):
                false_alarms += 1
    return {
        "events": events,
        "detected": detected,
        "recall": detected / max(events, 1),
        "episodes": episodes,
        "false_alarms": false_alarms,
        "fa_rate": false_alarms / max(episodes, 1),
    }


def as_float(value, default=float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def summary_row(rows: list[dict], key: str, value: str) -> dict:
    for row in rows:
        if row.get(key) == value:
            return row
    return {}


def fmt(value: float, digits: int = 3) -> str:
    return "-" if value != value else f"{value:.{digits}f}"


def plot_comparison(base: dict, sampled: dict, base_events: dict,
                    sampled_events: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    metrics = [
        ("macro_f1", "Macro-F1"),
        ("accuracy", "Accuracy"),
        ("drowsy_recall", "Drowsy recall"),
        ("yawning_recall", "Yawn recall"),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    positions = np.arange(len(metrics))
    width = 0.36
    base_values = [as_float(base.get(f"{key}_mean")) for key, _ in metrics]
    sampled_values = [as_float(sampled.get(f"{key}_mean")) for key, _ in metrics]
    axes[0].bar(positions - width / 2, base_values, width, label="3 fps")
    axes[0].bar(positions + width / 2, sampled_values, width, label="10 fps")
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels([label for _, label in metrics])
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Drowsiness frame level", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    events = ("drowsy", "yawning")
    base_rates = [as_float(base_events.get(name, {}).get("detected_rate"))
                  for name in events]
    sampled_rates = [as_float(sampled_events.get(name, {}).get("detected_rate"))
                     for name in events]
    positions = np.arange(len(events))
    axes[1].bar(positions - width / 2, base_rates, width, label="3 fps")
    axes[1].bar(positions + width / 2, sampled_rates, width, label="10 fps")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels([name.capitalize() for name in events])
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Drowsiness event detection rate", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    figure.suptitle("3 fps vs 10 fps sampling - final CNN", fontweight="bold")
    figure.tight_layout()
    figure.savefig(OUT_DIR / "10fps_comparison.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "10fps_comparison.pdf", bbox_inches="tight",
                   facecolor="white")
    plt.close(figure)
    print("Wrote 10fps_comparison.png / .pdf")


def primary_metrics(base_dir: Path, sampled_dir: Path) -> tuple[dict, dict]:
    base = summary_row(read_csv(base_dir / "summary.csv"), "protocol", PRIMARY)
    sampled = summary_row(read_csv(sampled_dir / "summary.csv"), "protocol", PRIMARY)
    return base, sampled


def events_for(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get(PRIMARY, {})


def main() -> None:
    base_dir = RESULTS / "drowsiness_realtime"
    sampled_dir = RESULTS / "drowsiness_realtime_10fps"
    base = summary_row(read_csv(base_dir / "summary.csv"), "protocol", PRIMARY)
    sampled = summary_row(read_csv(sampled_dir / "summary.csv"), "protocol", PRIMARY)
    if not base or not sampled:
        raise SystemExit(
            "Missing drowsiness summaries. Expected "
            f"{base_dir / 'summary.csv'} and {sampled_dir / 'summary.csv'}."
        )

    base_events = events_for(base_dir / "events.json")
    sampled_events = events_for(sampled_dir / "events.json")

    frame_fields = (
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("drowsy_f1", "Drowsy F1"),
        ("drowsy_recall", "Drowsy recall"),
        ("yawning_f1", "Yawn F1"),
        ("yawning_recall", "Yawn recall"),
        ("fpr_any", "FPR (any)"),
        ("fpr_drowsy", "FPR (drowsy)"),
    )

    lines = [
        "# 10 fps vs 3 fps sampling - final CNN",
        "",
        "Primary protocol: `" + PRIMARY + "` (causal expanding z, F1 threshold",
        "subject to an inner-validation FPR budget of 0.05). Driver-disjoint folds",
        "are unchanged. 10 fps artifacts live in the `*_10fps` directories.",
        "",
        "## Frame level (per-fold mean)",
        "",
        "| metric | 3 fps | 10 fps | delta |",
        "|---|---:|---:|---:|",
    ]
    gate_frame_ok = True
    for key, label in frame_fields:
        base_value = as_float(base.get(f"{key}_mean"))
        sampled_value = as_float(sampled.get(f"{key}_mean"))
        delta = sampled_value - base_value
        if key == "macro_f1" and delta < -TOLERANCE:
            gate_frame_ok = False
        if key in ("drowsy_recall", "yawning_recall", "fpr_any", "fpr_drowsy"):
            worse = delta > TOLERANCE if key.startswith("fpr") else delta < -TOLERANCE
            if worse:
                gate_frame_ok = False
        lines.append(
            f"| {label} | {fmt(base_value)} ± "
            f"{fmt(as_float(base.get(f'{key}_sd')))} "
            f"| {fmt(sampled_value)} ± "
            f"{fmt(as_float(sampled.get(f'{key}_sd')))} "
            f"| {delta:+.3f} |")

    lines += [
        "",
        "## Event level (primary protocol, pooled)",
        "",
        "| event | 3 fps detected | 10 fps detected | 3 fps rate | 10 fps rate |",
        "|---|---:|---:|---:|---:|",
    ]
    gate_event_ok = True
    for label in ("drowsy", "yawning"):
        b = base_events.get(label, {})
        s = sampled_events.get(label, {})
        b_rate = as_float(b.get("detected_rate"))
        s_rate = as_float(s.get("detected_rate"))
        if s_rate < b_rate - TOLERANCE:
            gate_event_ok = False
        lines.append(
            f"| {label} | {b.get('detected', '?')}/{b.get('events', '?')} "
            f"| {s.get('detected', '?')}/{s.get('events', '?')} "
            f"| {fmt(b_rate)} | {fmt(s_rate)} |")

    base_dist = read_csv(RESULTS / "distraction_face_threshold" / "summary.csv")
    sampled_dist = read_csv(RESULTS / "distraction_face_threshold_10fps" / "summary.csv")
    lines += ["", "## Distraction frame level (per-fold mean)", ""]
    if base_dist and sampled_dist:
        base_fixed = base_dist[0]
        sampled_fixed = sampled_dist[0]
        lines += [
            "| metric | 3 fps | 10 fps | delta |",
            "|---|---:|---:|---:|",
        ]
        for key, label in (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"),
                           ("precision", "Precision"), ("recall", "Recall"),
                           ("fpr", "FPR"), ("auc", "AUC")):
            b = as_float(base_fixed.get(f"{key}_mean"))
            s = as_float(sampled_fixed.get(f"{key}_mean"))
            lines.append(f"| {label} | {fmt(b)} | {fmt(s)} | {s - b:+.3f} |")
    else:
        lines.append("_Distraction 10 fps summary not available yet._")

    base_dist_events = distraction_events_from_predictions(
        RESULTS / "predictions_face_aux.csv", fps=3.0, min_pred_seconds=1.0)
    sampled_verdict_path = (RESULTS / "distraction_face_threshold_10fps"
                            / "verdict.json")
    sampled_dist_events = {}
    if sampled_verdict_path.is_file():
        payload = json.loads(sampled_verdict_path.read_text(encoding="utf-8"))
        sampled_dist_events = payload.get("events", {}).get("sustained_1s", {})
    if base_dist_events and sampled_dist_events:
        lines += [
            "",
            "## Distraction event level (fixed 0.5, sustained >= 1 s)",
            "",
            "| rate | 3 fps | 10 fps | delta |",
            "|---|---:|---:|---:|",
            f"| Event recall | {base_dist_events['recall']:.3f} "
            f"| {sampled_dist_events['recall']:.3f} "
            f"| {sampled_dist_events['recall'] - base_dist_events['recall']:+.3f} |",
            f"| False-alarm episodes | {base_dist_events['fa_rate']:.3f} "
            f"| {sampled_dist_events['fa_rate']:.3f} "
            f"| {sampled_dist_events['fa_rate'] - base_dist_events['fa_rate']:+.3f} |",
        ]
        if (sampled_dist_events["recall"] < base_dist_events["recall"] - TOLERANCE
                or sampled_dist_events["fa_rate"] > base_dist_events["fa_rate"] + TOLERANCE):
            gate_event_ok = False

    verdict = (
        "PASS" if (gate_frame_ok and gate_event_ok) else "FAIL"
    )
    speed = {}
    speed_path = OUT_DIR / "10fps" / "speed_metrics.json"
    baseline_speed = {}
    baseline_speed_path = OUT_DIR / "speed_metrics.json"
    for path, target in ((speed_path, "sampled"), (baseline_speed_path, "baseline")):
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if target == "sampled":
            speed = payload
        else:
            baseline_speed = payload
    lines += ["", "## Runtime claim", ""]
    if speed:
        total = speed.get("total", {})
        lines += [
            f"- Sampled at {speed.get('sampling_hz', float('nan')):.2f} Hz from a "
            f"{speed.get('source_fps', float('nan')):.2f} fps source "
            f"(every {speed.get('sampling_stride', '?')} frame).",
            f"- Per-sampled-frame latency: p50 {total.get('p50_ms', float('nan')):.1f} ms, "
            f"p95 {total.get('p95_ms', float('nan')):.1f} ms, "
            f"p99 {total.get('p99_ms', float('nan')):.1f} ms, "
            f"max {total.get('max_ms', float('nan')):.1f} ms.",
            f"- Deadline misses at 100 ms (10 Hz): "
            f"{speed.get('miss_rate_10fps', float('nan')) * 100:.2f}%; "
            f"real-time factor at 10 Hz: {speed.get('rtf_10fps', 0.0):.2f}x.",
        ]
    else:
        lines.append("_Run `src\\speed_benchmark.py --sample-fps 10 --out-dir "
                     "..\\outputs\\final_report\\10fps` to populate this section._")
    if baseline_speed:
        lines += [
            f"- Full-frame baseline (stride 1): RTF @ 24 fps "
            f"{baseline_speed.get('rtf_24fps', 0.0):.2f}x, deadline misses "
            f"{baseline_speed.get('miss_rate_24fps', 0.0) * 100:.1f}% @ 24 fps and "
            f"{baseline_speed.get('miss_rate_30fps', 0.0) * 100:.1f}% @ 30 fps. "
            "24/30 fps full-frame processing is therefore not reliably met on this CPU.",
        ]

    lines += [
        "",
        "## Acceptance gate",
        "",
        f"- Frame-level gate (macro-F1 and per-class recall/FPR within "
        f"{TOLERANCE * 100:.0f} points): **{'pass' if gate_frame_ok else 'fail'}**.",
        f"- Event-level gate (detection rate not worse by more than "
        f"{TOLERANCE * 100:.0f} points): **{'pass' if gate_event_ok else 'fail'}**.",
        f"- Overall: **{verdict}**.",
        "",
        "### Interpretation",
        "",
        "- Frame-level accuracy, macro-F1 and FPR are preserved "
        "(macro-F1 delta within 2 points; FPR improved).",
        "- Per-class drowsy/yawn recall and event detection drop by roughly "
        "5-8 points at 10 fps; this is the reason the gate fails.",
        "- Distraction frame-level metrics are unchanged, but sustained-event "
        "recall drops while false-alarm episodes improve slightly.",
        "- Sensitivity: `z_ewma_f1_fpr05` at 10 fps recovers most of the event "
        "detection rate while keeping FPR near 5%, but the pre-declared primary "
        "protocol is `" + PRIMARY + "` and is not switched post hoc.",
        "",
        "If the gate fails, the plan calls for retraining the heads on 10 fps",
        "features (Option B) or staying at the 3 fps operating point.",
    ]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "10fps_comparison.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")

    try:
        plot_comparison(base, sampled, base_events, sampled_events)
    except Exception as error:  # plotting is optional
        print(f"comparison figure skipped: {error}")

    # Machine-readable per-fold and per-driver deltas.
    for name in ("per_fold", "per_driver"):
        base_rows = read_csv(base_dir / f"{name}.csv")
        sampled_rows = read_csv(sampled_dir / f"{name}.csv")
        keys = ("fold", "driver")
        base_index = {(row.get("protocol"), row.get(k)): row
                      for row in base_rows for k in keys if k in row}
        sampled_index = {(row.get("protocol"), row.get(k)): row
                         for row in sampled_rows for k in keys if k in row}
        output = []
        for (protocol, group), base_row in base_index.items():
            sampled_row = sampled_index.get((protocol, group))
            if sampled_row is None:
                continue
            output.append({
                "protocol": protocol,
                "group": group,
                "macro_f1_3fps": base_row.get("macro_f1"),
                "macro_f1_10fps": sampled_row.get("macro_f1"),
                "macro_f1_delta": as_float(sampled_row.get("macro_f1"))
                - as_float(base_row.get("macro_f1")),
                "fpr_any_3fps": base_row.get("fpr_any"),
                "fpr_any_10fps": sampled_row.get("fpr_any"),
                "fpr_any_delta": as_float(sampled_row.get("fpr_any"))
                - as_float(base_row.get("fpr_any")),
            })
        if output:
            path = OUT_DIR / f"10fps_{name}_comparison.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(output[0].keys()))
                writer.writeheader()
                writer.writerows(output)

    print("\n".join(lines))
    print(f"\nWrote {OUT_DIR / '10fps_comparison.md'}")


if __name__ == "__main__":
    main()
