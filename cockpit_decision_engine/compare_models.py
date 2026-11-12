from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from . import config
from .evaluate_chapter4 import (
    _trigger_summary,
    per_driver_ear_mar,
    recovery_latency,
)
from .evaluate_chapter4_fair import fair_detection_payload, fair_streams
D1_SOURCES = (
    ("LLM 3B", "semantics", "fair_state_benchmark.json"),
    ("LLM 3B", "minimal", "fair_state_benchmark_minimal.json"),
    ("LLM 7B", "semantics", "fair_state_benchmark_qwen7b.json"),
    ("LLM 7B", "minimal", "fair_state_benchmark_minimal_qwen7b.json"),
)
D2_SOURCES = (
    ("LLM 3B", "binary", "fair_distraction_benchmark.json"),
    ("LLM 3B", "four-class", "fair_distraction_benchmark_state.json"),
    ("LLM 7B", "binary", "fair_distraction_benchmark_qwen7b.json"),
    ("LLM 7B", "four-class", "fair_distraction_benchmark_state_qwen7b.json"),
)
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=config.OUTPUT_DIR)
    return parser.parse_args()
def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
def _d1_row(label: str, prompt: str, metrics: dict) -> dict:
    per_class = metrics["per_class"]
    def f1(cls: str) -> float:
        precision = per_class[cls]["precision"]
        recall = per_class[cls]["recall"]
        return round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0
    return {
        "task": "D1",
        "model": label,
        "prompt": prompt,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "alert_far": metrics.get("alert_false_alarm_rate"),
        "alert_recall": per_class["alert"]["recall"],
        "drowsy_precision": per_class["drowsy"]["precision"],
        "drowsy_recall": per_class["drowsy"]["recall"],
        "drowsy_f1": f1("drowsy"),
        "yawning_precision": per_class["yawning"]["precision"],
        "yawning_recall": per_class["yawning"]["recall"],
        "yawning_f1": f1("yawning"),
        "distracted_recall": None,
        "false_alarm_rate": None,
    }
def _d2_row(label: str, prompt: str, metrics: dict) -> dict:
    per_class = metrics["per_class"]
    return {
        "task": "D2",
        "model": label,
        "prompt": prompt,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "alert_far": None,
        "alert_recall": per_class["alert"]["recall"],
        "drowsy_precision": None,
        "drowsy_recall": None,
        "drowsy_f1": None,
        "yawning_precision": None,
        "yawning_recall": None,
        "yawning_f1": None,
        "distracted_recall": per_class["distracted"]["recall"],
        "false_alarm_rate": metrics.get("false_alarm_rate"),
    }
def _event_row(label: str, prompt: str, payload: dict, detection: dict, oracle: dict) -> dict:
    latency = float(payload["llm_fair"]["latency_ms"]["mean"]) / 1000.0
    det = fair_detection_payload(detection, payload, latency)
    d3 = _trigger_summary(det["rows"])
    d4 = recovery_latency(detection, oracle, ai_streams=fair_streams(payload))
    row = {
        "model": label,
        "prompt": prompt,
        "latency_s": round(latency, 2),
        "throughput_per_s": round(1.0 / latency, 3) if latency else None,
    }
    for event, prefix in (("DROWSY", "drowsy"), ("YAWNING", "yawn")):
        m3 = d3[event]["ai_state"]
        m4 = d4["summary"][event]["ai_guarded"]
        row.update({
            f"{prefix}_detected": m3["detected"],
            f"{prefix}_before_end": m3["effective_before_end"],
            f"{prefix}_within_1s": m3["within_deadline"],
            f"{prefix}_median_s": m3["median_s"],
            f"{prefix}_recovery_rate": m4["recovery_rate"],
        })
    return row
def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    event_rows: list[dict] = []
    d1_payloads: list[tuple[str, str, dict]] = []
    missing: list[str] = []
    from .evaluate_chapter4 import drowsiness_metrics
    from .evaluate_chapter4_fair import _augment_binary
    state = _load(config.OUTPUT_DIR / "state_benchmark_test.json")
    if state:
        reference = drowsiness_metrics(state)
        rows.append(_d1_row("CNN-V2", "-", reference["cnn"]))
        rows.append(_d1_row("EAR/MAR", "-", reference["ear_mar"]))
    distraction = _load(config.OUTPUT_DIR / "distraction_model_comparison.json")
    if distraction:
        rows.append(_d2_row("CNN-V2", "-", _augment_binary(distraction["methods"]["cnn"])))
        rows.append(_d2_row("EAR/MAR", "-", _augment_binary(distraction["methods"]["ear_mar"])))
    for label, prompt, filename in D1_SOURCES:
        payload = _load(args.out_dir / filename)
        if not payload:
            missing.append(filename)
            continue
        fair_metrics = drowsiness_metrics({"methods": {"llm": payload["methods"]["llm_fair"]}})
        rows.append(_d1_row(label, prompt, fair_metrics["llm"]))
        d1_payloads.append((label, prompt, payload))
    for label, prompt, filename in D2_SOURCES:
        payload = _load(args.out_dir / filename)
        if not payload or not payload.get("llm"):
            missing.append(filename)
            continue
        rows.append(_d2_row(label, prompt, payload["llm"]))
    detection = _load(config.OUTPUT_DIR / "detection_benchmark_test.json")
    primary = _load(config.OUTPUT_DIR / "fair_state_benchmark.json")
    if detection and primary:
        oracle = per_driver_ear_mar(primary)["streams"]
        for label, prompt, payload in d1_payloads:
            event_rows.append(_event_row(label, prompt, payload, detection, oracle))
    csv_path = args.out_dir / "cross_model_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path = args.out_dir / "cross_model_results.json"
    json_path.write_text(json.dumps({"rows": rows, "missing": missing}, indent=2), encoding="utf-8")
    event_csv = args.out_dir / "cross_model_events.csv"
    event_json = args.out_dir / "cross_model_events.json"
    if event_rows:
        with event_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(event_rows[0].keys()))
            writer.writeheader()
            writer.writerows(event_rows)
    event_json.write_text(json.dumps({"rows": event_rows}, indent=2), encoding="utf-8")
    print("\nD1  driver state (four classes)")
    print(f"  {'model':<8}{'prompt':<12}{'acc':>8}{'F1':>8}{'alertR':>8}{'drowsyR':>9}{'yawnR':>8}")
    for row in rows:
        if row["task"] != "D1":
            continue
        print(
            f"  {row['model']:<8}{row['prompt']:<12}"
            f"{row['accuracy']:>8.3f}{row['macro_f1']:>8.3f}"
            f"{row['alert_recall']:>8.3f}{row['drowsy_recall']:>9.3f}"
            f"{row['yawning_recall']:>8.3f}"
        )
    print("\nD2  distraction (binary)")
    print(f"  {'model':<8}{'prompt':<12}{'acc':>8}{'F1':>8}{'alertR':>8}{'distR':>8}{'FPR':>8}")
    for row in rows:
        if row["task"] != "D2":
            continue
        print(
            f"  {row['model']:<8}{row['prompt']:<12}"
            f"{row['accuracy']:>8.3f}{row['macro_f1']:>8.3f}"
            f"{row['alert_recall']:>8.3f}{row['distracted_recall']:>8.3f}"
            f"{row['false_alarm_rate']:>8.3f}"
        )
    print("\nD3/D4/D5  event level and latency")
    print(f"  {'model':<8}{'prompt':<12}{'lat_s':>7}{'dDet':>6}{'dBefore':>8}"
          f"{'d1s':>5}{'dMed':>7}{'yDet':>6}{'recD':>7}{'recY':>7}")
    for row in event_rows:
        def fmt(value):
            return "  -  " if value is None else f"{value:>5.2f}" if isinstance(value, float) else f"{value:>5}"
        print(
            f"  {row['model']:<8}{row['prompt']:<12}{row['latency_s']:>7.2f}"
            f"{row['drowsy_detected']:>6}{row['drowsy_before_end']:>8}"
            f"{row['drowsy_within_1s']:>5}{fmt(row['drowsy_median_s']):>7}"
            f"{row['yawn_detected']:>6}{row['drowsy_recovery_rate']:>7.2f}"
            f"{row['yawn_recovery_rate']:>7.2f}"
        )
    if missing:
        print("\nMissing (run still in progress?): " + ", ".join(missing))
    print(f"\nCSV:  {csv_path}")
    print(f"JSON: {json_path}")
if __name__ == "__main__":
    main()
