"""Compare CNN, EAR/MAR and AI on the same DMD distraction sessions.

This is the fair distraction benchmark requested for the thesis.  It uses the
same held-out sessions (gB_9 + gE_29), the same sampled frames and the same
DMD alert/distracted labels for all three methods.

Methods:
* CNN       - integrated DMD eye+mouth distraction branch (per-frame CSV)
* EAR/MAR   - calibrated yaw/head-pose rule state machine (1 s duration, 10-frame grace)
* AI shadow - qwen2.5:3b on the fused CNN + rule context; final guarded state

Run with the agent environment (the rule pipeline is called through venv-dl)::

    venv-agents\\Scripts\\python.exe deep-learning-model\\src\\evaluate_distraction_models.py
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
THESIS_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(THESIS_ROOT))

from gaze_distraction import (  # noqa: E402
    annotation_member,
    extract_members,
    load_catalog,
    sanitize_session,
    session_members,
)

from cockpit_decision_engine import config as cockpit_config  # noqa: E402
from cockpit_decision_engine.llm import OllamaStructuredClient, StructuredLLMError  # noqa: E402
from cockpit_decision_engine.nodes.risk_evaluator import RISK_SYSTEM  # noqa: E402
from cockpit_decision_engine.policy import apply_risk_guardrails, evaluate_safety  # noqa: E402
from cockpit_decision_engine.state import DMSMetrics, RiskAssessment, VehicleTelemetry  # noqa: E402

CATALOG = PROJECT_ROOT / "outputs" / "gaze_distraction_sessions.csv"
TEST_RESULTS = PROJECT_ROOT / "outputs" / "gaze_distraction_integrated" / "test_gB9_gE29" / "test_per_video.json"
RULE_ROOT = PROJECT_ROOT / "outputs" / "distraction_rule"
OUT_JSON = THESIS_ROOT / "outputs" / "cockpit_decision_engine" / "distraction_model_comparison.json"
OUT_CSV = THESIS_ROOT / "outputs" / "cockpit_decision_engine" / "distraction_model_comparison.csv"
OUT_PNG = THESIS_ROOT / "outputs" / "cockpit_decision_engine" / "distraction_model_comparison.png"

SAMPLE_SECONDS = 5.0
YAW_THRESHOLD_DEG = 20.0
DISTRACTION_DURATION_S = 1.0
DISTRACTION_GRACE_FRAMES = 10
CLASSES = ("alert", "distracted")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-seconds", type=float, default=SAMPLE_SECONDS)
    parser.add_argument("--skip-rule", action="store_true")
    parser.add_argument("--skip-ai", action="store_true")
    parser.add_argument("--limit-sessions", type=int, default=0)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def float_or_nan(value) -> float:
    try:
        if value in (None, ""):
            return float("nan")
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def binary_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    correct = sum(int(a == b) for a, b in zip(y_true, y_pred))
    accuracy = correct / max(len(y_true), 1)
    per_class = {}
    f1s = []
    for index, name in enumerate(CLASSES):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == index and p == index)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != index and p == index)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == index and p != index)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        f1s.append(f1)
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(1 for t in y_true if t == index),
        }
    return {
        "samples": len(y_true),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
    }


def rule_predictions(rows: list[dict], fps: float) -> list[int]:
    """Calibrated yaw/head-pose distraction state machine."""

    yaw_values = [float_or_nan(row.get("yaw")) for row in rows[:300]]
    yaw_values = [value for value in yaw_values if value == value]
    baseline = float(np.median(yaw_values)) if yaw_values else 0.0
    predictions: list[int] = []
    start_time = None
    non_distracted = 0
    for row in rows:
        time_s = float_or_nan(row.get("time_s"))
        yaw = float_or_nan(row.get("yaw"))
        if yaw != yaw:
            yaw = baseline
        is_distracted = False
        if abs(yaw - baseline) > YAW_THRESHOLD_DEG:
            non_distracted = 0
            if start_time is None:
                start_time = time_s
            is_distracted = (time_s - start_time) > DISTRACTION_DURATION_S
        else:
            non_distracted += 1
            if non_distracted >= DISTRACTION_GRACE_FRAMES:
                start_time = None
            elif start_time is not None:
                is_distracted = (time_s - start_time) > DISTRACTION_DURATION_S
        predictions.append(int(is_distracted))
    return predictions


def extract_session(row: dict, temp_root: Path) -> tuple[Path, Path]:
    archive = PROJECT_ROOT / "raw" / "dmd" / "gaze & distractions" / row["archive"]
    wanted = session_members(row)
    temp_dir = Path(tempfile.mkdtemp(prefix="distraction_", dir=str(temp_root)))
    found = extract_members(archive, wanted, temp_dir / "files")
    video = found.get(row["rgb_face"])
    annotation = found.get(annotation_member(row))
    if video is None or annotation is None:
        raise RuntimeError(f"missing archive member for {row['key']}")
    return video, annotation


def rule_file(row: dict, temp_root: Path, skip_rule: bool) -> tuple[Path, Path]:
    session_id = sanitize_session(row["key"])
    RULE_ROOT.mkdir(parents=True, exist_ok=True)
    rule_csv = RULE_ROOT / f"{session_id}.csv"
    if skip_rule and rule_csv.is_file():
        return rule_csv, Path()
    video, annotation = extract_session(row, temp_root)
    command = [
        str(THESIS_ROOT / "venv-dl" / "Scripts" / "python.exe"),
        str(THESIS_ROOT / "src" / "rule_based_eval.py"),
        "--video", str(video),
        "--out-csv", str(rule_csv),
        "--preset", "default",
    ]
    print(f"  rule: {row['key']}", flush=True)
    result = subprocess.run(command, cwd=str(THESIS_ROOT), text=True)
    if result.returncode != 0:
        raise RuntimeError(f"rule pipeline failed for {row['key']}")
    return rule_csv, video


def sample_cnn_rows(frame_rows: list[dict], sample_seconds: float) -> list[dict]:
    selected = []
    last_bucket = None
    for row in frame_rows:
        if row.get("ground_truth") not in CLASSES:
            continue
        if row.get("prediction") not in CLASSES:
            continue
        seconds = float_or_nan(row.get("seconds"))
        bucket = int(seconds // sample_seconds)
        if bucket == last_bucket:
            continue
        last_bucket = bucket
        selected.append(row)
    return selected


def main() -> None:
    args = parse_args()
    catalog = load_catalog(CATALOG)
    by_key = {row["key"]: row for row in catalog}
    results = json.loads(TEST_RESULTS.read_text(encoding="utf-8"))
    test_rows = results["per_video"]
    if args.limit_sessions > 0:
        test_rows = test_rows[:args.limit_sessions]

    client = None if args.skip_ai else OllamaStructuredClient()
    rows: list[dict] = []
    failures = 0
    temp_root = Path(tempfile.mkdtemp(prefix="distraction_models_", dir=str(THESIS_ROOT)))
    started = time.perf_counter()
    try:
        for index, result_row in enumerate(test_rows, start=1):
            key = result_row["key"]
            catalog_row = by_key[key]
            frame_csv = Path(result_row["frame_csv"])
            frame_rows = read_csv(frame_csv)
            sampled = sample_cnn_rows(frame_rows, args.sample_seconds)
            if not sampled:
                continue
            rule_csv, _ = rule_file(catalog_row, temp_root, args.skip_rule)
            rule_rows = {int(row["frame"]): row for row in read_csv(rule_csv)}

            print(
                f"[{index}/{len(test_rows)}] {key} | {len(sampled)} samples",
                flush=True,
            )
            for sample in sampled:
                frame = int(sample["frame"])
                rule = rule_rows.get(frame)
                if rule is None:
                    continue
                truth = 1 if sample["ground_truth"] == "distracted" else 0
                cnn_pred = 1 if sample.get("prediction") == "distracted" else 0
                rule_pred = 1 if rule.get("distracted") == "1" else 0

                if client is None:
                    ai_raw = ai_guarded = "SKIPPED"
                    latency_ms = 0.0
                else:
                    yaw = float_or_nan(rule.get("yaw"))
                    yaw_baseline_values = [
                        float_or_nan(r.get("yaw")) for r in list(rule_rows.values())[:300]
                    ]
                    yaw_baseline_values = [v for v in yaw_baseline_values if v == v]
                    baseline = (
                        float(np.median(yaw_baseline_values))
                        if yaw_baseline_values else 0.0
                    )
                    yaw_dev = yaw - baseline if yaw == yaw else 0.0
                    cnn_state = str(sample.get("prediction") or "alert").lower()
                    dms = DMSMetrics(
                        ear=max(0.0, min(2.0, float_or_nan(rule.get("ear")) if rule.get("ear") else 0.0)),
                        mar=max(0.0, min(5.0, float_or_nan(rule.get("mar")) if rule.get("mar") else 0.0)),
                        perclos=max(0.0, min(1.0, float_or_nan(rule.get("perclos")) if rule.get("perclos") else 0.0)),
                        microsleep_duration_sec=0.0,
                        head_pose_yaw=round(yaw_dev, 3),
                        cnn_face_state=cnn_state if cnn_state in {
                            "alert", "distracted", "drowsy", "yawning", "no_face", "unknown"
                        } else "unknown",
                        cnn_eye_closed_prob=0.0,
                        cnn_mouth_yawn_prob=0.0,
                        cnn_drowsy_prob=0.0,
                        cnn_distracted_prob=float_or_nan(sample.get("fused_p_distracted")) if sample.get("fused_p_distracted") else 0.0,
                        geometry_distracted=abs(yaw_dev) >= YAW_THRESHOLD_DEG,
                        raw_head_pose_yaw=yaw if yaw == yaw else 0.0,
                        cnn_state_raw=cnn_state,
                    )
                    telemetry = VehicleTelemetry(
                        vehicle_speed_kmh=100.0,
                        lane_departure_warning=False,
                        time_of_day="daytime",
                    )
                    user = (
                        "Determine the driver state for this sample from the sensor evidence. "
                        "The task is distraction detection.\n"
                        + json.dumps(
                            {"dms": dms.model_dump(mode="json"),
                             "vehicle": telemetry.model_dump(mode="json")},
                            indent=2,
                        )
                        + "\n\nReturn JSON with keys: driver_state, risk_level, "
                          "primary_cause, reasoning."
                    )
                    started_ai = time.perf_counter()
                    try:
                        ai_result = client.structured(RiskAssessment, RISK_SYSTEM, user)
                        ai_raw = ai_result.value.driver_state.value
                        safety = evaluate_safety(dms, telemetry)
                        guarded = apply_risk_guardrails(
                            ai_result.value, dms, telemetry, safety
                        )
                        ai_guarded = guarded.driver_state.value
                    except StructuredLLMError:
                        failures += 1
                        ai_raw = ai_guarded = "UNKNOWN"
                    latency_ms = (time.perf_counter() - started_ai) * 1000.0

                rows.append({
                    "session": key,
                    "participant": result_row["participant"],
                    "frame": frame,
                    "seconds": sample.get("seconds"),
                    "ground_truth": "distracted" if truth else "alert",
                    "cnn": "distracted" if cnn_pred else "alert",
                    "ear_mar": "distracted" if rule_pred else "alert",
                    "ai_raw": ai_raw,
                    "ai_guarded": ai_guarded,
                    "ai_latency_ms": round(latency_ms, 2),
                })
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)

    y_true = [1 if row["ground_truth"] == "distracted" else 0 for row in rows]
    methods = {
        "cnn": [1 if row["cnn"] == "distracted" else 0 for row in rows],
        "ear_mar": [1 if row["ear_mar"] == "distracted" else 0 for row in rows],
        "ai_shadow": [
            1 if row["ai_guarded"] == "DISTRACTED" else 0
            for row in rows
        ],
    }
    summary = {name: binary_metrics(y_true, pred) for name, pred in methods.items()}
    payload = {
        "description": "Distraction detection on held-out DMD gB_9 + gE_29 sessions; "
                       "same sampled frames and DMD alert/distracted labels.",
        "sample_seconds": args.sample_seconds,
        "samples": len(rows),
        "class_counts": {
            "alert": sum(1 for value in y_true if value == 0),
            "distracted": sum(1 for value in y_true if value == 1),
        },
        "methods": summary,
        "llm_failures": failures,
        "rows": rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    plot(payload, OUT_PNG)
    print(f"\nSamples: {len(rows)} | alert={payload['class_counts']['alert']} "
          f"distracted={payload['class_counts']['distracted']}")
    for name, label in (("cnn", "CNN"), ("ear_mar", "EAR/MAR"), ("ai_shadow", "AI shadow")):
        m = summary[name]
        print(f"  {label:<10} accuracy={m['accuracy'] * 100:.1f}%  "
              f"macro-F1={m['macro_f1'] * 100:.1f}%  "
              f"alert-R={m['per_class']['alert']['recall'] * 100:.1f}%  "
              f"distracted-R={m['per_class']['distracted']['recall'] * 100:.1f}%")
    print(f"JSON: {OUT_JSON}")
    print(f"CSV:  {OUT_CSV}")
    print(f"PNG:  {OUT_PNG}")
    print(f"Elapsed: {time.perf_counter() - started:.1f}s")


def plot(payload: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("alert_recall", "Alert\nrecall"),
        ("distracted_recall", "Distracted\nrecall"),
    ]
    series = [
        ("CNN", "cnn", "#2f7fb8"),
        ("EAR/MAR", "ear_mar", "#e08a1e"),
        ("AI shadow", "ai_shadow", "#2e8b57"),
    ]
    x = np.arange(len(metrics))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12.2, 6.4))
    for index, (label, key, color) in enumerate(series):
        values = []
        for metric, _ in metrics:
            if metric == "alert_recall":
                value = payload["methods"][key]["per_class"]["alert"]["recall"]
            elif metric == "distracted_recall":
                value = payload["methods"][key]["per_class"]["distracted"]["recall"]
            else:
                value = payload["methods"][key][metric]
            values.append(value * 100.0)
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
                value + 1.5,
                f"{value:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=9.5)
    ax.set_ylim(0, 108)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylabel("Score vs DMD distraction labels (%)", fontsize=10)
    ax.set_title(
        "Distraction detection on held-out DMD sessions (gB_9 + gE_29)",
        fontsize=13,
        fontweight="bold",
        loc="left",
    )
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=8.6, ncol=3)
    fig.text(
        0.01, 0.01,
        f"Same {payload['samples']} sampled frames and DMD labels for all methods "
        f"({payload['class_counts']['alert']} alert / {payload['class_counts']['distracted']} distracted). "
        "CNN = learned eye+mouth branch; EAR/MAR = calibrated yaw/head-pose rule; "
        "AI shadow = LLM on fused CNN/rule context. Sampling interval "
        f"{payload['sample_seconds']:.0f}s.",
        ha="left", va="bottom", fontsize=7.2, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
