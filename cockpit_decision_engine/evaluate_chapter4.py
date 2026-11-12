from __future__ import annotations
import argparse
import csv
import itertools
import json
import re
import statistics
import sys
from pathlib import Path
import numpy as np
from . import config
sys.path.insert(0, str(config.THESIS_ROOT / "src"))
import rule_engine
OUT_DIR = config.THESIS_ROOT / "outputs" / "chapter4"
OUT_JSON = OUT_DIR / "ch4_metrics.json"
AI_PEAK_MEMORY_MB = 2200.0
AI_PEAK_MEMORY_SOURCE = "existing Ollama GPU run (READMECockpit.md section 5.3)"
METHOD_KEYS = ("ear_mar", "ear_mar_opt", "cnn", "ai_raw", "ai_guarded")
METHOD_LABELS = {
    "ear_mar": "EAR/MAR rule (global)",
    "ear_mar_opt": "EAR/MAR per-driver (oracle)",
    "cnn": "CNN-V2 integrated",
    "ai_raw": "AI raw (LLM only)",
    "ai_guarded": "AI guarded",
}
EVENT_KEYS = ("DROWSY", "YAWNING")
RECOVERY_SUSTAIN_S = {
    "cnn": 0.5,
    "ear_mar": 0.5,
    "ear_mar_opt": 0.5,
    "ai_guarded": 1.0,
    "ai_raw": 1.0,
}
RECOVERY_ACTIVE_LOOKBACK_S = {
    "cnn": 0.5,
    "ear_mar": 0.5,
    "ear_mar_opt": 0.5,
    "ai_guarded": 1.5,
    "ai_raw": 1.5,
}
RECOVERY_HORIZON_S = 10.0
RECOVERY_MIN_ACTIVE_GAP_S = 0.05
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    return parser.parse_args()
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
def as_float(value, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default
def mean(values: list[float]) -> float:
    return float(statistics.mean(values)) if values else 0.0
def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, q))
def summarise(values: list[float]) -> dict:
    if not values:
        return {
            "n": 0,
            "mean_s": None,
            "median_s": None,
            "q1_s": None,
            "q3_s": None,
            "p90_s": None,
            "min_s": None,
            "max_s": None,
        }
    return {
        "n": len(values),
        "mean_s": round(mean(values), 3),
        "median_s": round(float(statistics.median(values)), 3),
        "q1_s": round(percentile(values, 25), 3),
        "q3_s": round(percentile(values, 75), 3),
        "p90_s": round(percentile(values, 90), 3),
        "min_s": round(min(values), 3),
        "max_s": round(max(values), 3),
    }
def one_vs_rest(confusion: dict, support: dict, cls: str) -> dict:
    predicted = sum(confusion.get(cls, {}).get(gt, 0) for gt in support)
    tp = confusion.get(cls, {}).get(cls, 0)
    gt_support = support[cls]
    fp = predicted - tp
    fn = gt_support - tp
    tn = sum(support.values()) - gt_support - fp
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fpr": round(fpr, 4),
    }
def drowsiness_metrics(payload: dict) -> dict:
    classes = ("ALERT", "DROWSY", "YAWNING")
    result = {}
    for key, metrics in payload["methods"].items():
        confusion = metrics["confusion"]
        support = {
            cls: sum(confusion.get(pred, {}).get(cls, 0) for pred in confusion)
            for cls in classes
        }
        recalls = [metrics[f"{cls.lower()}_recall"] for cls in classes]
        per_class = {}
        for cls in classes:
            ovr = one_vs_rest(confusion, support, cls)
            per_class[cls.lower()] = {
                "precision": metrics[f"{cls.lower()}_precision"],
                "recall": metrics[f"{cls.lower()}_recall"],
                "support": support[cls],
                "fpr": ovr["fpr"],
                "fp": ovr["fp"],
                "fn": ovr["fn"],
                "tn": ovr["tn"],
            }
        result[key] = {
            "samples": metrics["samples"],
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "balanced_accuracy": round(mean(recalls), 4),
            "alert_false_alarm_rate": round(1.0 - metrics["alert_recall"], 4),
            "per_class": per_class,
        }
    return result
def per_video_drowsiness(payload: dict) -> dict:
    result = {}
    for target, target_payload in payload.get("per_target", {}).items():
        result[target] = {
            key: {
                "samples": metrics["samples"],
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
            }
            for key, metrics in target_payload["methods"].items()
        }
    return result
def _pairs_metrics(pairs: list[tuple[str, str]]) -> dict:
    classes = ("ALERT", "DROWSY", "YAWNING")
    n = len(pairs)
    correct = sum(1 for truth, pred in pairs if truth == pred)
    per_class = {}
    f1s = []
    for cls in classes:
        tp = sum(1 for truth, pred in pairs if truth == cls and pred == cls)
        fp = sum(1 for truth, pred in pairs if truth != cls and pred == cls)
        fn = sum(1 for truth, pred in pairs if truth == cls and pred != cls)
        support = sum(1 for truth, _ in pairs if truth == cls)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        f1s.append(f1)
        tn = n - support - fp
        per_class[cls.lower()] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "support": support,
            "fpr": round(fp / max(fp + tn, 1), 4),
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
    return {
        "samples": n,
        "accuracy": round(correct / max(n, 1), 4),
        "macro_f1": round(mean(f1s), 4),
        "balanced_accuracy": round(
            mean([per_class[cls.lower()]["recall"] for cls in classes]), 4
        ),
        "alert_false_alarm_rate": round(
            1.0 - per_class["alert"]["recall"], 4
        ),
        "per_class": per_class,
    }
def per_driver_ear_mar(payload: dict) -> dict:
    tuning = load_json(config.DEEP_ROOT / "outputs" / "rule_tuning.json")
    global_thresholds = tuning["best_thresholds"]
    ear_grid = [round(float(value), 2) for value in np.arange(0.10, 0.301, 0.02)]
    mar_grid = [0.50, 0.55, 0.60, 0.65, 0.70]
    sample_rows: dict[str, list[dict]] = {}
    for row in payload["rows"]:
        sample_rows.setdefault(row["target"], []).append(row)
    per_video = {}
    thresholds = {}
    full_video = {}
    streams = {}
    pooled_pairs: list[tuple[str, str]] = []
    for target, target_payload in sample_rows.items():
        target_cfg = config.AI_TEST_TARGETS[target]
        rows = load_csv(target_cfg["rule_csv"])
        frames = [int(row["frame"]) for row in rows]
        times = [as_float(row["time_s"]) for row in rows]
        ears = [as_float(row.get("ear"), float("nan")) for row in rows]
        mars = [as_float(row.get("mar"), float("nan")) for row in rows]
        gt = rule_engine.build_ground_truth(
            target_cfg["annotation"], fps=float(target_cfg["fps"])
        )
        best = None
        for ear, mar in itertools.product(ear_grid, mar_grid):
            rule_thresholds = rule_engine.RuleThresholds(
                ear=float(ear),
                mar=float(mar),
                yawn_duration_s=float(global_thresholds["yawn_duration_s"]),
                microsleep_duration_s=float(global_thresholds["microsleep_duration_s"]),
                perclos=float(global_thresholds["perclos"]),
                perclos_window_s=float(global_thresholds.get("perclos_window_s", 10.0)),
            )
            states = rule_engine.simulate_arrays(
                frames, times, ears, mars, rule_thresholds,
                fps=float(target_cfg["fps"]),
            )
            counts = rule_engine.score_counts(frames, states, gt)
            metrics = rule_engine.metrics_from_counts(counts)
            key = (metrics["macro_f1"], metrics["accuracy"])
            if best is None or key > best[0]:
                best = (key, rule_thresholds, metrics, states)
        _, best_thresholds, full_metrics, best_states = best
        streams[target] = {
            "frames": frames,
            "times": times,
            "states": [str(state).lower() for state in best_states],
        }
        frame_state = {frame: str(state).upper()
                       for frame, state in zip(frames, best_states)}
        pairs = [
            (row["ground_truth"], frame_state[int(row["frame"])])
            for row in target_payload
            if int(row["frame"]) in frame_state
        ]
        pooled_pairs.extend(pairs)
        per_video[target] = {
            **_pairs_metrics(pairs),
            "thresholds": best_thresholds.to_dict(),
            "full_video_accuracy": round(float(full_metrics["accuracy"]), 4),
            "full_video_macro_f1": round(float(full_metrics["macro_f1"]), 4),
        }
        thresholds[target] = best_thresholds.to_dict()
        full_video[target] = {
            "accuracy": round(float(full_metrics["accuracy"]), 4),
            "macro_f1": round(float(full_metrics["macro_f1"]), 4),
            "per_class": {
                cls: {
                    "precision": round(float(value["precision"]), 4),
                    "recall": round(float(value["recall"]), 4),
                    "support": int(value["support"]),
                }
                for cls, value in full_metrics["per_class"].items()
            },
        }
    pooled = _pairs_metrics(pooled_pairs)
    return {
        "metrics": pooled,
        "per_video": per_video,
        "thresholds": thresholds,
        "full_video": full_video,
        "global_thresholds": {
            "ear": float(global_thresholds["ear"]),
            "mar": float(global_thresholds["mar"]),
            "yawn_duration_s": float(global_thresholds["yawn_duration_s"]),
            "microsleep_duration_s": float(global_thresholds["microsleep_duration_s"]),
            "perclos": float(global_thresholds["perclos"]),
        },
        "protocol": "EAR and MAR selected per video on the full labelled stream; "
                    "yawn/microsleep/PERCLOS frozen at the global tuning values. "
                    "Oracle upper bound, not a deployable field result.",
        "streams": streams,
    }
def _binary_from_predictions(y_true: list[int], y_pred: list[int]) -> dict:
    per_class = {}
    f1s = []
    for index, name in enumerate(("alert", "distracted")):
        tp = sum(1 for truth, pred in zip(y_true, y_pred)
                 if truth == index and pred == index)
        fp = sum(1 for truth, pred in zip(y_true, y_pred)
                 if truth != index and pred == index)
        fn = sum(1 for truth, pred in zip(y_true, y_pred)
                 if truth == index and pred != index)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        f1s.append(f1)
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(1 for truth in y_true if truth == index),
        }
    accuracy = sum(1 for truth, pred in zip(y_true, y_pred) if truth == pred) / max(len(y_true), 1)
    return {
        "samples": len(y_true),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(mean(f1s), 4),
        "balanced_accuracy": round(
            mean([per_class["alert"]["recall"], per_class["distracted"]["recall"]]), 4
        ),
        "false_alarm_rate": round(1.0 - per_class["alert"]["recall"], 4),
        "per_class": per_class,
    }
def distraction_metrics(payload: dict) -> dict:
    result = {}
    for key, metrics in payload["methods"].items():
        per_class = metrics["per_class"]
        alert_recall = per_class["alert"]["recall"]
        result[key] = {
            "samples": metrics["samples"],
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "balanced_accuracy": round(
                mean([alert_recall, per_class["distracted"]["recall"]]), 4
            ),
            "false_alarm_rate": round(1.0 - alert_recall, 4),
            "per_class": per_class,
        }
    rows = payload["rows"]
    y_true = [1 if row["ground_truth"] == "distracted" else 0 for row in rows]
    y_raw = [1 if str(row.get("ai_raw", "")).upper() == "DISTRACTED" else 0
             for row in rows]
    result["ai_raw"] = _binary_from_predictions(y_true, y_raw)
    return result
def per_session_distraction(payload: dict) -> dict:
    sessions: dict[str, dict] = {}
    for row in payload["rows"]:
        session = row["session"]
        bucket = sessions.setdefault(
            session,
            {
                "participant": row["participant"],
                "n": 0,
                "alert": 0,
                "distracted": 0,
                "correct": {"cnn": 0, "ear_mar": 0, "ai_shadow": 0, "ai_raw": 0},
            },
        )
        bucket["n"] += 1
        truth = row["ground_truth"]
        if truth == "alert":
            bucket["alert"] += 1
        else:
            bucket["distracted"] += 1
        for method, column in (
            ("cnn", "cnn"),
            ("ear_mar", "ear_mar"),
            ("ai_shadow", "ai_guarded"),
            ("ai_raw", "ai_raw"),
        ):
            prediction = str(row[column]).strip().lower()
            if column in ("ai_guarded", "ai_raw"):
                prediction = prediction if prediction in ("alert", "distracted") else "other"
            if prediction == truth:
                bucket["correct"][method] += 1
    result = {}
    for session, bucket in sessions.items():
        result[session] = {
            "participant": bucket["participant"],
            "samples": bucket["n"],
            "class_counts": {"alert": bucket["alert"], "distracted": bucket["distracted"]},
            "accuracy": {
                method: round(bucket["correct"][method] / max(bucket["n"], 1), 4)
                for method in ("cnn", "ear_mar", "ai_shadow", "ai_raw")
            },
        }
    return result
DETECTION_METHOD_MAP = {
    "EAR/MAR": "ear_mar",
    "CNN": "cnn",
    "AI state": "ai_state",
    "AI shadow": "ai_decision",
}
def _trigger_summary(rows: list[dict]) -> dict:
    result = {}
    for event_type in EVENT_KEYS:
        result[event_type] = {}
        for method in ("EAR/MAR", "CNN", "AI state", "AI shadow"):
            subset = [
                row for row in rows
                if row["event_type"] == event_type and row["method"] == method
            ]
            detected = [row for row in subset if row["detected_any"]]
            lags = [float(row["delay_s"]) for row in detected]
            key = DETECTION_METHOD_MAP[method]
            entry = summarise(lags)
            entry.update(
                {
                    "events": len(subset),
                    "detected": len(detected),
                    "detection_rate": round(len(detected) / max(len(subset), 1), 4),
                    "effective_before_end": sum(
                        1 for row in subset if row["effective_before_end"]
                    ),
                    "effective_rate": round(
                        sum(1 for row in subset if row["effective_before_end"])
                        / max(len(subset), 1),
                        4,
                    ),
                    "within_deadline": sum(
                        1 for row in subset if row["effective_within_deadline"]
                    ),
                    "within_deadline_rate": round(
                        sum(1 for row in subset if row["effective_within_deadline"])
                        / max(len(subset), 1),
                        4,
                    ),
                    "lags_s": [round(value, 3) for value in lags],
                }
            )
            result[event_type][key] = entry
    return result
def trigger_lag(payload: dict) -> dict:
    rows = payload["rows"]
    result = _trigger_summary(rows)
    result["per_target"] = {
        target: _trigger_summary(
            [row for row in rows if row["target"] == target]
        )
        for target in sorted({row["target"] for row in rows})
    }
    return result
def trigger_lag_per_driver(payload: dict, streams: dict) -> dict:
    rule_latency = (
        float(load_json(config.OUTPUT_DIR / "bench_rule.json")["per_frame"]["mean_ms"])
        / 1000.0
    )
    unique = {}
    for row in payload["rows"]:
        key = (row["target"], row["event_type"], row["onset_s"], row["event_end_s"])
        unique[key] = {
            "target": row["target"],
            "event_type": row["event_type"],
            "onset_s": float(row["onset_s"]),
            "event_end_s": float(row["event_end_s"]),
        }
    events = sorted(unique.values(), key=lambda item: (item["target"], item["onset_s"]))
    result = {}
    for event_type in EVENT_KEYS:
        lags = []
        effective = 0
        within = 0
        detected = 0
        total = 0
        expected = event_type.lower()
        for event in events:
            if event["event_type"] != event_type:
                continue
            total += 1
            target = event["target"]
            fps = float(config.AI_TEST_TARGETS[target]["fps"])
            data = streams[target]
            start = int(round(event["onset_s"] * fps))
            end = int(round(event["event_end_s"] * fps))
            detection_time = None
            for frame, state in zip(data["frames"], data["states"]):
                if frame < start:
                    continue
                if frame > end:
                    break
                if state == expected:
                    detection_time = frame / fps
                    break
            if detection_time is None:
                continue
            detected += 1
            output_time = detection_time + rule_latency
            delay = output_time - event["onset_s"]
            lags.append(delay)
            if output_time <= event["event_end_s"] + 1e-9:
                effective += 1
            if output_time <= event["onset_s"] + 1.0 + 1e-9:
                within += 1
        entry = summarise(lags)
        entry.update({
            "events": total,
            "detected": detected,
            "detection_rate": round(detected / max(total, 1), 4),
            "effective_before_end": effective,
            "effective_rate": round(effective / max(total, 1), 4),
            "within_deadline": within,
            "within_deadline_rate": round(within / max(total, 1), 4),
            "lags_s": [round(value, 3) for value in lags],
        })
        result[event_type] = {"ear_mar_opt": entry}
    return result
METHOD_STREAM = {
    "cnn": ("cnn_csv", "cnn_state", "DROWSY", "YAWNING"),
    "ear_mar": ("rule_csv", "state", "drowsy", "yawning"),
}
def load_stream(
    target: str,
    method: str,
    extra_streams: dict | None = None,
) -> tuple[list[float], list[str]]:
    if method == "ear_mar_opt":
        data = (extra_streams or {})[target]
        return list(data["times"]), list(data["states"])
    if method == "ai_guarded":
        path = config.OUTPUT_DIR / f"state_benchmark_{target}.csv"
        rows = load_csv(path)
        times = [as_float(row["time_s"]) for row in rows]
        states = [str(row.get("ai_guarded", "")).lower() for row in rows]
    else:
        path_key, state_key, _, _ = METHOD_STREAM[method]
        path = config.AI_TEST_TARGETS[target][path_key]
        rows = load_csv(path)
        times = [as_float(row["time_s"]) for row in rows]
        states = [str(row.get(state_key, "")).lower() for row in rows]
    order = sorted(range(len(times)), key=lambda index: times[index])
    return [times[index] for index in order], [states[index] for index in order]
def first_sustained_alert(
    times: list[float],
    states: list[str],
    start_s: float,
    stop_s: float,
    sustain_s: float,
) -> tuple[float | None, float | None]:
    first_alert = None
    run_start = None
    last_time = None
    for time_s, state in zip(times, states):
        if time_s < start_s - 1e-9:
            continue
        if time_s > stop_s + 1e-9:
            break
        last_time = time_s
        if state != "alert":
            run_start = None
            continue
        if first_alert is None:
            first_alert = time_s
        if run_start is None:
            run_start = time_s
        if time_s - run_start >= sustain_s - 1e-9:
            return first_alert, run_start
    if run_start is not None and last_time is not None:
        if last_time - run_start >= sustain_s - 1e-9:
            return first_alert, run_start
    return first_alert, None
def recovery_latency(
    payload: dict,
    extra_streams: dict | None = None,
    ai_streams: dict | None = None,
) -> dict:
    targets = sorted({row["target"] for row in payload["rows"]})
    events: dict[str, list[dict]] = {}
    for target in targets:
        unique = {}
        for row in payload["rows"]:
            if row["target"] != target:
                continue
            key = (row["event_type"], row["onset_s"], row["event_end_s"])
            unique[key] = {
                "event_type": row["event_type"],
                "onset_s": float(row["onset_s"]),
                "event_end_s": float(row["event_end_s"]),
            }
        events[target] = sorted(unique.values(), key=lambda item: item["onset_s"])
    def _load(target: str, method: str) -> tuple[list[float], list[str]]:
        if method == "ai_guarded" and ai_streams and target in ai_streams:
            data = ai_streams[target]
            return list(data["times"]), list(data["states"])
        return load_stream(target, method, extra_streams)
    streams = {
        (target, method): _load(target, method)
        for target in events
        for method in ("cnn", "ear_mar", "ear_mar_opt", "ai_guarded")
    }
    result = {}
    detail_rows = []
    for event_type in EVENT_KEYS:
        result[event_type] = {}
        for method in ("ear_mar", "ear_mar_opt", "cnn", "ai_guarded"):
            latencies: list[float] = []
            first_alert_latencies: list[float] = []
            active_at_end = 0
            already_alert_at_end = 0
            detected = 0
            censored = 0
            not_active = 0
            not_detected = 0
            for target, target_events in events.items():
                times, states = streams[(target, method)]
                for index, event in enumerate(target_events):
                    if event["event_type"] != event_type:
                        continue
                    if method == "ear_mar_opt":
                        fps = float(config.AI_TEST_TARGETS[target]["fps"])
                        start_frame = int(round(event["onset_s"] * fps))
                        end_frame = int(round(event["event_end_s"] * fps))
                        expected = event_type.lower()
                        data = (extra_streams or {})[target]
                        found = any(
                            state == expected
                            for frame, state in zip(data["frames"], data["states"])
                            if start_frame <= frame <= end_frame
                        )
                    elif method == "ai_guarded" and ai_streams and target in ai_streams:
                        fps = float(config.AI_TEST_TARGETS[target]["fps"])
                        start_frame = int(round(event["onset_s"] * fps))
                        end_frame = int(round(event["event_end_s"] * fps))
                        expected = event_type.lower()
                        data = ai_streams[target]
                        found = any(
                            state == expected
                            for frame, state in zip(data["frames"], data["states"])
                            if start_frame <= frame <= end_frame
                        )
                    else:
                        method_rows = [
                            row for row in payload["rows"]
                            if row["target"] == target
                            and row["event_type"] == event_type
                            and abs(float(row["onset_s"]) - event["onset_s"]) < 1e-6
                            and row["method"] == {
                                "ear_mar": "EAR/MAR", "cnn": "CNN",
                                "ai_guarded": "AI shadow",
                            }[method]
                        ]
                        found = bool(method_rows and method_rows[0]["detected_any"])
                    if not found:
                        not_detected += 1
                        detail_rows.append({
                            "target": target,
                            "event_type": event_type,
                            "method": method,
                            "onset_s": event["onset_s"],
                            "event_end_s": event["event_end_s"],
                            "status": "not_detected",
                        })
                        continue
                    detected += 1
                    if event_type == "DROWSY":
                        expected_states = {"drowsy"}
                    else:
                        expected_states = {"yawning"}
                    lookback = RECOVERY_ACTIVE_LOOKBACK_S[method]
                    recent = [
                        (time_s, state)
                        for time_s, state in zip(times, states)
                        if event["event_end_s"] - lookback <= time_s <= event["event_end_s"] + 1e-9
                    ]
                    if not recent:
                        not_active += 1
                        detail_rows.append({
                            "target": target,
                            "event_type": event_type,
                            "method": method,
                            "onset_s": event["onset_s"],
                            "event_end_s": event["event_end_s"],
                            "status": "no_observation_near_end",
                        })
                        continue
                    end_time, end_state = recent[-1]
                    if not any(state in expected_states for _, state in recent):
                        not_active += 1
                        detail_rows.append({
                            "target": target,
                            "event_type": event_type,
                            "method": method,
                            "onset_s": event["onset_s"],
                            "event_end_s": event["event_end_s"],
                            "status": "not_active_near_end",
                            "end_state": end_state,
                            "last_state_time_s": round(end_time, 3),
                            "lookback_s": lookback,
                        })
                        continue
                    active_at_end += 1
                    if str(end_state).lower() == "alert":
                        already_alert_at_end += 1
                    next_onset = None
                    for later in target_events[index + 1:]:
                        next_onset = later["onset_s"]
                        break
                    stop_s = min(
                        event["event_end_s"] + RECOVERY_HORIZON_S,
                        next_onset - RECOVERY_MIN_ACTIVE_GAP_S
                        if next_onset is not None else float("inf"),
                        times[-1] if times else event["event_end_s"],
                    )
                    if stop_s < event["event_end_s"]:
                        stop_s = event["event_end_s"]
                    first_alert, sustained = first_sustained_alert(
                        times,
                        states,
                        event["event_end_s"],
                        stop_s,
                        RECOVERY_SUSTAIN_S[method],
                    )
                    if first_alert is not None:
                        first_alert_latencies.append(first_alert - event["event_end_s"])
                    if sustained is None:
                        censored += 1
                        detail_rows.append({
                            "target": target,
                            "event_type": event_type,
                            "method": method,
                            "onset_s": event["onset_s"],
                            "event_end_s": event["event_end_s"],
                            "status": "censored",
                            "search_stop_s": round(stop_s, 3),
                            "first_alert_latency_s": (
                                round(first_alert - event["event_end_s"], 3)
                                if first_alert is not None else None
                            ),
                        })
                        continue
                    latency = sustained - event["event_end_s"]
                    latencies.append(latency)
                    detail_rows.append({
                        "target": target,
                        "event_type": event_type,
                        "method": method,
                        "onset_s": event["onset_s"],
                        "event_end_s": event["event_end_s"],
                        "status": "recovered",
                        "recovery_latency_s": round(latency, 3),
                        "first_alert_latency_s": (
                            round(first_alert - event["event_end_s"], 3)
                            if first_alert is not None else None
                        ),
                        "sustain_s": RECOVERY_SUSTAIN_S[method],
                    })
            entry = summarise(latencies)
            entry.update({
                "detected": detected,
                "active_at_end": active_at_end,
                "active_lookback_s": RECOVERY_ACTIVE_LOOKBACK_S[method],
                "already_alert_at_end": already_alert_at_end,
                "not_active_at_end": not_active,
                "not_detected": not_detected,
                "recovered": len(latencies),
                "censored": censored,
                "recovery_rate": round(
                    len(latencies) / max(active_at_end, 1), 4
                ),
                "sustain_s": RECOVERY_SUSTAIN_S[method],
                "first_alert_latencies_s": [
                    round(value, 3) for value in first_alert_latencies
                ],
            })
            result[event_type][method] = entry
    return {"summary": result, "rows": detail_rows}
def checkpoint_bytes() -> int:
    paths = [
        config.DEEP_ROOT / "checkpoints" / "best.pt",
        config.DEEP_ROOT / "checkpoints" / "eyes" / "best.pt",
        config.DEEP_ROOT / "checkpoints" / "mouth" / "best.pt",
        config.DEEP_ROOT / "checkpoints" / "integrated_gaze" / "gaze_eye" / "best.pt",
        config.DEEP_ROOT / "checkpoints" / "integrated_gaze" / "gaze_mouth" / "best.pt",
        config.THESIS_ROOT / "models" / "face_landmarker.task",
        config.THESIS_ROOT / "models" / "face_detection_yunet_2023mar.onnx",
    ]
    return sum(path.stat().st_size for path in paths if path.is_file())
def ollama_manifest_bytes(tag: str = "3b") -> int:
    path = (
        Path.home()
        / ".ollama"
        / "models"
        / "manifests"
        / "registry.ollama.ai"
        / "library"
        / "qwen2.5"
        / tag
    )
    if not path.is_file():
        return 0
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return int(sum(layer.get("size", 0) for layer in payload.get("layers", [])))
    except (json.JSONDecodeError, OSError):
        return 0
def edge_resources() -> dict:
    cnn_bench = load_json(config.OUTPUT_DIR / "bench_cnn.json")
    rule_bench = load_json(config.OUTPUT_DIR / "bench_rule.json")
    comparison = load_json(config.OUTPUT_DIR / "method_comparison.json")
    state_bench = load_json(config.OUTPUT_DIR / "state_benchmark_test.json")
    cnn_mean_ms = float(cnn_bench["per_frame"]["mean_ms"])
    rule_mean_ms = float(rule_bench["per_frame"]["mean_ms"])
    ai_state_ms = float(state_bench["ai_latency_ms"]["mean"])
    ai_full_ms = float(comparison["ai_agent"]["normal_latency_ms"])
    ai_override_ms = float(comparison["ai_agent"]["override_latency_ms"])
    integrated_fps = 13.5
    integrated_ms = 1000.0 / integrated_fps
    integrated_artifact_mb = checkpoint_bytes() / 1_000_000.0
    ai_artifact_bytes = ollama_manifest_bytes()
    ai_artifact_mb = (
        ai_artifact_bytes / 1_000_000.0 if ai_artifact_bytes else 1929.9
    )
    return {
        "notes": {
            "per_frame": "Video decode excluded; rule/CNN measured on the same 300 frames at 1280x720 CPU.",
            "cnn_integrated": "13.5 processed frames/s at stride 3 is the existing integrated five-head export. "
                              "Peak RSS 590.9 MB was measured on the state path and is reported as a lower bound.",
            "ai": "1.46 s is one qwen2.5:3b state call; 2.15 s is the full two-call explanation path. "
                  "The deterministic override is a separate, LLM-free path.",
            "ai_memory_source": AI_PEAK_MEMORY_SOURCE,
        },
        "methods": {
            "ear_mar": {
                "latency_ms": round(rule_mean_ms, 3),
                "throughput_per_s": round(1000.0 / rule_mean_ms, 2),
                "peak_memory_mb": float(rule_bench["peak_rss_mb"]),
                "artifact_mb": float(rule_bench["model_size_mb"]),
                "cpu_ms_per_frame": float(rule_bench["cpu_ms_per_frame"]),
                "setup_ms": float(rule_bench["setup_ms"]),
            },
            "cnn": {
                "latency_ms": round(integrated_ms, 2),
                "throughput_per_s": round(integrated_fps, 2),
                "peak_memory_mb": float(cnn_bench["peak_rss_mb"]),
                "peak_memory_is_lower_bound": True,
                "artifact_mb": round(integrated_artifact_mb, 2),
                "cpu_ms_per_frame": float(cnn_bench["cpu_ms_per_frame"]),
                "setup_ms": float(cnn_bench["setup_ms"]),
                "state_path_latency_ms": round(cnn_mean_ms, 3),
                "state_path_throughput_per_s": round(1000.0 / cnn_mean_ms, 2),
            },
            "ai_state": {
                "latency_ms": round(ai_state_ms, 2),
                "throughput_per_s": round(1000.0 / ai_state_ms, 3),
                "peak_memory_mb": AI_PEAK_MEMORY_MB,
                "artifact_mb": round(ai_artifact_mb, 1),
                "cpu_ms_per_frame": None,
                "setup_ms": None,
            },
            "ai_decision": {
                "latency_ms": round(ai_full_ms, 2),
                "throughput_per_s": round(1000.0 / ai_full_ms, 3),
                "peak_memory_mb": AI_PEAK_MEMORY_MB,
                "artifact_mb": round(ai_artifact_mb, 1),
                "cpu_ms_per_frame": None,
                "setup_ms": None,
            },
            "ai_override": {
                "latency_ms": round(ai_override_ms, 3),
                "throughput_per_s": round(1000.0 / ai_override_ms, 0),
                "peak_memory_mb": None,
                "artifact_mb": None,
                "cpu_ms_per_frame": None,
                "setup_ms": None,
            },
        },
    }
def _style(ax, title: str, ylabel: str, ylim: tuple[float, float] = (0.0, 1.08)) -> None:
    ax.set_title(title, fontsize=11.0, fontweight="bold", loc="left")
    ax.set_ylabel(ylabel, fontsize=9.2)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
def _bar_labels(ax, bars, fmt: str = "{:.3f}", fontsize: float = 7.2) -> None:
    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.012,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            rotation=90,
            zorder=5,
        )
COLORS = {
    "ear_mar": "#e08a1e",
    "ear_mar_opt": "#f6c177",
    "cnn": "#2f7fb8",
    "ai_raw": "#8a8a8a",
    "ai_guarded": "#2e8b57",
    "ai_state": "#2e8b57",
    "ai_decision": "#14532d",
    "ai_override": "#0b2e1a",
}
def plot_drowsiness(metrics: dict, per_video: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.0))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()
    groups_a = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("balanced_accuracy", "Balanced\naccuracy"),
        ("alert_recall", "Alert\nrecall"),
        ("drowsy_recall", "Drowsy\nrecall"),
        ("yawning_recall", "Yawning\nrecall"),
    ]
    x = np.arange(len(groups_a))
    width = 0.20
    series = [("ear_mar", "EAR/MAR global", COLORS["ear_mar"]),
              ("ear_mar_opt", "EAR/MAR per-driver", COLORS["ear_mar_opt"]),
              ("cnn", "CNN-V2", COLORS["cnn"]),
              ("ai_guarded", "AI guarded", COLORS["ai_guarded"])]
    for index, (key, label, color) in enumerate(series):
        values = []
        for metric, _ in groups_a:
            if metric == "alert_recall":
                values.append(metrics[key]["per_class"]["alert"]["recall"])
            elif metric == "drowsy_recall":
                values.append(metrics[key]["per_class"]["drowsy"]["recall"])
            elif metric == "yawning_recall":
                values.append(metrics[key]["per_class"]["yawning"]["recall"])
            else:
                values.append(metrics[key][metric])
        bars = ax_a.bar(x + (index - 1.5) * width, values, width=width, color=color,
                        edgecolor="white", linewidth=0.7, label=label, zorder=2)
        _bar_labels(ax_a, bars, fontsize=5.8)
    raw_values = []
    for metric, _ in groups_a:
        if metric == "alert_recall":
            raw_values.append(metrics["ai_raw"]["per_class"]["alert"]["recall"])
        elif metric == "drowsy_recall":
            raw_values.append(metrics["ai_raw"]["per_class"]["drowsy"]["recall"])
        elif metric == "yawning_recall":
            raw_values.append(metrics["ai_raw"]["per_class"]["yawning"]["recall"])
        else:
            raw_values.append(metrics["ai_raw"][metric])
    ax_a.scatter(x, raw_values, marker="D", s=44, color=COLORS["ai_raw"],
                 edgecolor="white", linewidth=0.8, zorder=6, label="AI raw (LLM only)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([label for _, label in groups_a], fontsize=8.4)
    _style(ax_a, "D1a  Overall accuracy and class recall (higher is better)",
           "Score", (0.0, 1.12))
    groups_b = [
        ("alert_precision", "Alert\nprecision"),
        ("drowsy_precision", "Drowsy\nprecision"),
        ("yawning_precision", "Yawning\nprecision"),
        ("alert_far", "Alert false\nalarm rate"),
        ("drowsy_fpr", "Drowsy\nFPR"),
        ("yawning_fpr", "Yawning\nFPR"),
    ]
    for index, (key, label, color) in enumerate(series):
        values = []
        for metric, _ in groups_b:
            if metric == "alert_precision":
                values.append(metrics[key]["per_class"]["alert"]["precision"])
            elif metric == "drowsy_precision":
                values.append(metrics[key]["per_class"]["drowsy"]["precision"])
            elif metric == "yawning_precision":
                values.append(metrics[key]["per_class"]["yawning"]["precision"])
            elif metric == "alert_far":
                values.append(metrics[key]["alert_false_alarm_rate"])
            elif metric == "drowsy_fpr":
                values.append(metrics[key]["per_class"]["drowsy"]["fpr"])
            else:
                values.append(metrics[key]["per_class"]["yawning"]["fpr"])
        bars = ax_b.bar(x + (index - 1.5) * width, values, width=width, color=color,
                        edgecolor="white", linewidth=0.7, zorder=2)
        _bar_labels(ax_b, bars, fontsize=5.8)
    raw_values = []
    for metric, _ in groups_b:
        if metric == "alert_precision":
            raw_values.append(metrics["ai_raw"]["per_class"]["alert"]["precision"])
        elif metric == "drowsy_precision":
            raw_values.append(metrics["ai_raw"]["per_class"]["drowsy"]["precision"])
        elif metric == "yawning_precision":
            raw_values.append(metrics["ai_raw"]["per_class"]["yawning"]["precision"])
        elif metric == "alert_far":
            raw_values.append(metrics["ai_raw"]["alert_false_alarm_rate"])
        elif metric == "drowsy_fpr":
            raw_values.append(metrics["ai_raw"]["per_class"]["drowsy"]["fpr"])
        else:
            raw_values.append(metrics["ai_raw"]["per_class"]["yawning"]["fpr"])
    ax_b.scatter(x, raw_values, marker="D", s=44, color=COLORS["ai_raw"],
                 edgecolor="white", linewidth=0.8, zorder=6)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([label for _, label in groups_b], fontsize=7.8)
    _style(ax_b, "D1b  Precision and false-alarm/false-positive rates (FPR lower is better)",
           "Score", (0.0, 1.12))
    targets = list(per_video.keys())
    xv = np.arange(len(targets))
    for ax, metric_key, title in (
        (ax_c, "macro_f1", "D1c  Per-video macro-F1"),
        (ax_d, "accuracy", "D1d  Per-video accuracy"),
    ):
        for index, (key, label, color) in enumerate(series):
            values = [per_video[target][key][metric_key] for target in targets]
            bars = ax.bar(xv + (index - 1.5) * width, values, width=width, color=color,
                          edgecolor="white", linewidth=0.7, label=label, zorder=2)
            _bar_labels(ax, bars, fontsize=6.2)
        raw_values = [per_video[target]["ai_raw"][metric_key] for target in targets]
        ax.scatter(xv, raw_values, marker="D", s=44, color=COLORS["ai_raw"],
                   edgecolor="white", linewidth=0.8, zorder=6)
        ax.set_xticks(xv)
        ax.set_xticklabels([{"gB9": "gB_9", "gE29": "gE_29"}.get(target, target)
                            for target in targets], fontsize=8.6)
        _style(ax, title, "Score", (0.0, 1.10))
    handles = [
        Patch(facecolor=COLORS["ear_mar"], edgecolor="white", label="EAR/MAR global"),
        Patch(facecolor=COLORS["ear_mar_opt"], edgecolor="white", label="EAR/MAR per-driver"),
        Patch(facecolor=COLORS["cnn"], edgecolor="white", label="CNN-V2 integrated"),
        Patch(facecolor=COLORS["ai_guarded"], edgecolor="white", label="AI guarded"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=COLORS["ai_raw"],
               markeredgecolor="white", markersize=6.5, label="AI raw (LLM only)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.012),
               ncol=5, frameon=False, fontsize=8.2)
    payload = metrics["cnn"]
    fig.suptitle(
        "D1  Drowsiness classification on the held-out gB_9 + gE_29 samples",
        fontsize=15.0, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.945,
        f"{payload['samples']} one-second samples, same frames and DMD OpenLABEL labels for every method. "
        "Alert false-alarm rate = P(non-alert output | ground truth alert); FPR is one-vs-rest.\n"
        "EAR/MAR per-driver is an oracle per-video calibration (upper bound, not a deployable field result). "
        "AI raw is a marker; the deployed AI is guarded.",
        ha="center", va="top", fontsize=8.2, color="#444444", linespacing=1.25,
    )
    fig.tight_layout(rect=(0.0, 0.055, 1.0, 0.905))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")
def plot_distraction(metrics: dict, per_session: dict, payload: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax_a, ax_b = axes
    groups = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("balanced_accuracy", "Balanced\naccuracy"),
        ("alert_precision", "Alert\nprecision"),
        ("alert_recall", "Alert\nrecall"),
        ("distracted_precision", "Distracted\nprecision"),
        ("distracted_recall", "Distracted\nrecall"),
        ("false_alarm_rate", "False alarm\nrate (FPR)"),
    ]
    x = np.arange(len(groups))
    width = 0.26
    series = [("ear_mar", "EAR/MAR", COLORS["ear_mar"]),
              ("cnn", "CNN-V2", COLORS["cnn"]),
              ("ai_shadow", "AI guarded", COLORS["ai_guarded"])]
    for index, (key, label, color) in enumerate(series):
        values = []
        for metric, _ in groups:
            if metric == "alert_precision":
                values.append(metrics[key]["per_class"]["alert"]["precision"])
            elif metric == "alert_recall":
                values.append(metrics[key]["per_class"]["alert"]["recall"])
            elif metric == "distracted_precision":
                values.append(metrics[key]["per_class"]["distracted"]["precision"])
            elif metric == "distracted_recall":
                values.append(metrics[key]["per_class"]["distracted"]["recall"])
            else:
                values.append(metrics[key][metric])
        bars = ax_a.bar(x + (index - 1) * width, values, width=width, color=color,
                        edgecolor="white", linewidth=0.7, label=label, zorder=2)
        _bar_labels(ax_a, bars, fontsize=6.4)
    raw_values = []
    for metric, _ in groups:
        if metric == "alert_precision":
            raw_values.append(metrics["ai_raw"]["per_class"]["alert"]["precision"])
        elif metric == "alert_recall":
            raw_values.append(metrics["ai_raw"]["per_class"]["alert"]["recall"])
        elif metric == "distracted_precision":
            raw_values.append(metrics["ai_raw"]["per_class"]["distracted"]["precision"])
        elif metric == "distracted_recall":
            raw_values.append(metrics["ai_raw"]["per_class"]["distracted"]["recall"])
        else:
            raw_values.append(metrics["ai_raw"][metric])
    ax_a.scatter(x, raw_values, marker="D", s=44, color=COLORS["ai_raw"],
                 edgecolor="white", linewidth=0.8, zorder=6,
                 label="AI raw (LLM only)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([label for _, label in groups], fontsize=7.6)
    _style(ax_a, "D2a  Distraction classification (higher is better except FPR)",
           "Score", (0.0, 1.12))
    sessions = sorted(per_session, key=lambda key: (per_session[key]["participant"], key))
    labels = []
    for session in sessions:
        participant = per_session[session]["participant"]
        match = re.search(r"/s(\d+)/", session)
        suffix = f"-s{match.group(1)}" if match else ""
        labels.append(participant + suffix)
    xs = np.arange(len(sessions))
    for index, (key, label, color) in enumerate(series):
        values = [per_session[session]["accuracy"][key] for session in sessions]
        bars = ax_b.bar(xs + (index - 1) * width, values, width=width, color=color,
                        edgecolor="white", linewidth=0.7, label=label, zorder=2)
        _bar_labels(ax_b, bars, fontsize=6.4)
    ax_b.scatter(xs, [per_session[session]["accuracy"]["ai_raw"] for session in sessions],
                 marker="D", s=38, color=COLORS["ai_raw"], edgecolor="white",
                 linewidth=0.8, zorder=6)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(labels, rotation=35, ha="right", fontsize=7.4)
    _style(ax_b, "D2b  Per-session accuracy on the eight held-out DMD sessions",
           "Accuracy", (0.0, 1.12))
    handles = [
        Patch(facecolor=COLORS["ear_mar"], edgecolor="white", label="EAR/MAR rule"),
        Patch(facecolor=COLORS["cnn"], edgecolor="white", label="CNN-V2 integrated"),
        Patch(facecolor=COLORS["ai_guarded"], edgecolor="white", label="AI guarded"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=COLORS["ai_raw"],
               markeredgecolor="white", markersize=6.5, label="AI raw (LLM only)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.012),
               ncol=4, frameon=False, fontsize=8.6)
    fig.suptitle(
        "D2  Distraction detection on held-out DMD sessions (gB_9 + gE_29)",
        fontsize=15.0, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.935,
        f"Same {payload['samples']} sampled frames and DMD labels for all methods "
        f"({payload['class_counts']['alert']} alert / {payload['class_counts']['distracted']} distracted). "
        "Binary FPR = P(distracted output | ground truth alert).\n"
        f"Sampling interval {payload['sample_seconds']:.0f} s. "
        "EAR/MAR uses a calibrated yaw/head-pose proxy, not an independent distraction sensor.",
        ha="center", va="top", fontsize=8.2, color="#444444", linespacing=1.25,
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.895))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")
def plot_trigger_lag(metrics: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.8), gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax_a, ax_b = axes
    methods = [("ear_mar", "EAR/MAR global", COLORS["ear_mar"]),
               ("ear_mar_opt", "EAR/MAR per-driver", COLORS["ear_mar_opt"]),
               ("cnn", "CNN-V2", COLORS["cnn"]),
               ("ai_state", "AI state (1 call)", COLORS["ai_state"]),
               ("ai_decision", "AI decision (2 calls)", COLORS["ai_decision"])]
    width = 0.15
    x = np.arange(len(EVENT_KEYS))
    for index, (key, label, color) in enumerate(methods):
        medians = []
        q1s = []
        q3s = []
        for event in EVENT_KEYS:
            entry = metrics[event][key]
            medians.append(entry["median_s"] if entry["median_s"] is not None else 0.0)
            q1s.append(entry["q1_s"] if entry["q1_s"] is not None else 0.0)
            q3s.append(entry["q3_s"] if entry["q3_s"] is not None else 0.0)
        positions = x + (index - 2.0) * width
        bars = ax_a.bar(positions, medians, width=width, color=color,
                        edgecolor="white", linewidth=0.7, label=label, zorder=2)
        yerr = np.array([[max(0.0, med - low) for med, low in zip(medians, q1s)],
                         [max(0.0, high - med) for med, high in zip(medians, q3s)]])
        ax_a.errorbar(positions, medians, yerr=yerr, fmt="none", ecolor="#333333",
                      elinewidth=1.0, capsize=3, zorder=4)
        for position, median_value, entry in zip(positions, medians, [metrics[e][key] for e in EVENT_KEYS]):
            if entry["n"] == 0:
                ax_a.text(position, 0.05, "n/a", ha="center", va="bottom",
                          fontsize=7.0, color="#666666", rotation=90)
                continue
            ax_a.text(position, median_value + 0.08, f"{median_value:.2f}s\n(n={entry['n']})",
                      ha="center", va="bottom", fontsize=6.6, zorder=6)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(["Drowsy events\n(eye closure)", "Yawning events"], fontsize=9.0)
    ax_a.set_ylabel("Δt_alert: onset → verified state (s)", fontsize=9.4)
    ax_a.set_title("D3a  Alert trigger lag: median and interquartile range",
                   fontsize=11.0, fontweight="bold", loc="left")
    ax_a.set_ylim(0, max(4.2, ax_a.get_ylim()[1]))
    ax_a.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax_a.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_a.spines[spine].set_visible(False)
    ax_a.legend(loc="upper right", frameon=False, fontsize=6.8, ncol=3)
    rates = [
        ("detection_rate", "Detected\nany"),
        ("effective_rate", "Before\nevent end"),
        ("within_deadline_rate", "Within\n1 s"),
    ]
    xr = np.arange(len(rates))
    for index, (key, label, color) in enumerate(methods):
        values = []
        for metric, _ in rates:
            total = 0
            hit = 0
            for event in EVENT_KEYS:
                entry = metrics[event][key]
                total += entry["events"]
                if metric == "detection_rate":
                    hit += entry["detected"]
                elif metric == "effective_rate":
                    hit += entry["effective_before_end"]
                else:
                    hit += entry["within_deadline"]
            values.append(100.0 * hit / max(total, 1))
        bars = ax_b.bar(xr + (index - 2.0) * width, values, width=width, color=color,
                        edgecolor="white", linewidth=0.7, zorder=2)
        for bar, value in zip(bars, values):
            ax_b.text(bar.get_x() + bar.get_width() / 2.0, value + 1.2,
                      f"{value:.0f}%", ha="center", va="bottom", fontsize=6.8)
    ax_b.set_xticks(xr)
    ax_b.set_xticklabels([label for _, label in rates], fontsize=8.6)
    ax_b.set_ylabel("Events (%)", fontsize=9.4)
    ax_b.set_ylim(0, 112)
    ax_b.set_title("D3b  Event coverage and deadline performance (30 events)",
                   fontsize=11.0, fontweight="bold", loc="left")
    ax_b.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax_b.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_b.spines[spine].set_visible(False)
    fig.suptitle("D3  Alert trigger lag on independent DMD events (gB_9 + gE_29)",
                 fontsize=15.0, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.935,
        "Δt_alert includes the method's inference latency and is measured from the annotated event onset. "
        "Bars are medians over detected events; whiskers are Q1–Q3.\n"
        "Misses are excluded from the median but counted in D3b. EAR/MAR per-driver is the oracle "
        "per-video EAR/MAR calibration (upper bound).\n"
        "AI state = one LLM state call; AI decision = full two-call explanation path. The deterministic "
        "override (0.048 ms, no LLM) is the emergency HMI, not the AI decision path.",
        ha="center", va="top", fontsize=8.0, color="#444444", linespacing=1.25,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.885))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")
def plot_recovery(metrics: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.8), gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax_a, ax_b = axes
    methods = [("ear_mar", "EAR/MAR global", COLORS["ear_mar"]),
               ("ear_mar_opt", "EAR/MAR per-driver", COLORS["ear_mar_opt"]),
               ("cnn", "CNN-V2", COLORS["cnn"]),
               ("ai_guarded", "AI guarded", COLORS["ai_guarded"])]
    width = 0.20
    x = np.arange(len(EVENT_KEYS))
    for index, (key, label, color) in enumerate(methods):
        medians = []
        q1s = []
        q3s = []
        for event in EVENT_KEYS:
            entry = metrics[event][key]
            medians.append(entry["median_s"] if entry["median_s"] is not None else 0.0)
            q1s.append(entry["q1_s"] if entry["q1_s"] is not None else 0.0)
            q3s.append(entry["q3_s"] if entry["q3_s"] is not None else 0.0)
        positions = x + (index - 1.5) * width
        bars = ax_a.bar(positions, medians, width=width, color=color,
                        edgecolor="white", linewidth=0.7, label=label, zorder=2)
        yerr = np.array([[max(0.0, med - low) for med, low in zip(medians, q1s)],
                         [max(0.0, high - med) for med, high in zip(medians, q3s)]])
        ax_a.errorbar(positions, medians, yerr=yerr, fmt="none", ecolor="#333333",
                      elinewidth=1.0, capsize=3, zorder=4)
        for position, median_value, entry in zip(positions, medians, [metrics[e][key] for e in EVENT_KEYS]):
            if entry["n"] == 0:
                ax_a.text(position, 0.05, "n/a", ha="center", va="bottom",
                          fontsize=7.0, color="#666666", rotation=90)
                continue
            ax_a.text(position, median_value + 0.04, f"{median_value:.2f}s\n(n={entry['n']})",
                      ha="center", va="bottom", fontsize=6.8, zorder=6)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(["After drowsy events", "After yawning events"], fontsize=9.0)
    ax_a.set_ylabel("Δt_recovery: event end → sustained alert (s)", fontsize=9.2)
    ax_a.set_title("D4a  Recovery latency: median and interquartile range",
                   fontsize=11.0, fontweight="bold", loc="left")
    ax_a.set_ylim(0, max(3.2, ax_a.get_ylim()[1]))
    ax_a.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax_a.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_a.spines[spine].set_visible(False)
    ax_a.legend(loc="upper right", frameon=False, fontsize=7.4, ncol=1)
    cats = []
    vals = []
    cat_colors = []
    for event in EVENT_KEYS:
        for key, label, color in methods:
            entry = metrics[event][key]
            cats.append(f"{'Drowsy' if event == 'DROWSY' else 'Yawn'} · {label}")
            vals.append(100.0 * entry["recovery_rate"])
            cat_colors.append(color)
    ys = np.arange(len(cats))[::-1]
    bars = ax_b.barh(ys, vals, height=0.68, color=cat_colors,
                     edgecolor="white", linewidth=0.7, zorder=2)
    for bar, value in zip(bars, vals):
        ax_b.text(value + 1.5, bar.get_y() + bar.get_height() / 2.0,
                  f"{value:.0f}%", ha="left", va="center", fontsize=7.6)
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels(cats, fontsize=7.8)
    ax_b.set_xlabel("Recovered within 10 s (%)", fontsize=9.2)
    ax_b.set_xlim(0, 112)
    ax_b.set_title("D4b  Recovery rate, conditioned on an active alarm near event end",
                   fontsize=11.0, fontweight="bold", loc="left")
    ax_b.grid(axis="x", color="#dddddd", linewidth=0.7, zorder=0)
    ax_b.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_b.spines[spine].set_visible(False)
    fig.suptitle("D4  Recovery latency after the annotated event ends (gB_9 + gE_29)",
                 fontsize=15.0, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.935,
        "Recovery = first sustained ALERT output after the ground-truth event end; 0.5 s sustain for "
        "CNN/EAR-MAR, 1.0 s (two samples) for the 1 Hz AI stream.\n"
        "Scored only when the method signalled the event within the last 0.5 s (frame methods) or 1.5 s "
        "(1 Hz AI) of its end; complete misses are not rewarded with 0 s.\n"
        "EAR/MAR per-driver uses the oracle per-video EAR/MAR calibration (upper bound). "
        "Events where the model was already alert at the end contribute 0 s. Horizon 10 s; the window is "
        "censored at the next event onset.",
        ha="center", va="top", fontsize=8.0, color="#444444", linespacing=1.25,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.885))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")
def plot_resources(resources: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = resources["methods"]
    order = [
        ("ear_mar", "EAR/MAR\nrule", COLORS["ear_mar"]),
        ("cnn", "CNN-V2\nintegrated", COLORS["cnn"]),
        ("ai_state", "AI state\n(1 call)", COLORS["ai_state"]),
        ("ai_decision", "AI decision\n(2 calls)", COLORS["ai_decision"]),
        ("ai_override", "AI override\n(no LLM)", COLORS["ai_override"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16.6, 9.8))
    ax_lat, ax_thr, ax_mem, ax_art = axes.ravel()
    def panel(ax, values, labels, colors, title, ylabel, fmt, log_scale=True):
        positions = np.arange(len(values))
        bars = ax.bar(positions, values, color=colors, edgecolor="white",
                      linewidth=0.7, zorder=2)
        if log_scale:
            ax.set_yscale("log")
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, fontsize=7.4)
        ax.set_ylabel(ylabel, fontsize=9.0)
        ax.set_title(title, fontsize=11.0, fontweight="bold", loc="left")
        ax.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        top = max(values)
        if log_scale:
            ax.set_ylim(top=top * 2.8)
            offset = 1.10
        else:
            ax.set_ylim(0, top * 1.18)
            offset = top * 0.025
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + offset,
                fmt(value),
                ha="center", va="bottom", fontsize=7.4,
            )
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    def latency_fmt(value: float) -> str:
        if value < 1:
            return f"{value:.3f} ms"
        if value < 10:
            return f"{value:.1f} ms"
        return f"{value:,.0f} ms"
    def throughput_fmt(value: float) -> str:
        if value < 1:
            return f"{value:.3f}/s"
        if value < 10:
            return f"{value:.2f}/s"
        return f"{value:,.0f}/s"
    labels = [label for _, label, _ in order]
    colors = [color for _, _, color in order]
    panel(
        ax_lat,
        [methods[key]["latency_ms"] for key, _, _ in order],
        labels, colors,
        "D5a  Latency per input or decision (log scale)", "Milliseconds",
        latency_fmt, log_scale=True,
    )
    panel(
        ax_thr,
        [methods[key]["throughput_per_s"] for key, _, _ in order],
        labels, colors,
        "D5b  Throughput (log scale)", "Updates per second",
        throughput_fmt, log_scale=True,
    )
    mem_order = [
        ("ear_mar", "EAR/MAR\nrule", COLORS["ear_mar"]),
        ("cnn", "CNN-V2\n(lower bound)", COLORS["cnn"]),
        ("ai_decision", "AI (GPU)\nresident", COLORS["ai_decision"]),
    ]
    panel(
        ax_mem,
        [methods[key]["peak_memory_mb"] for key, _, _ in mem_order],
        [label for _, label, _ in mem_order], [color for _, _, color in mem_order],
        "D5c  Peak memory", "Megabytes",
        lambda value: f"{value:,.0f} MB", log_scale=False,
    )
    art_order = [
        ("ear_mar", "EAR/MAR\nrule", COLORS["ear_mar"]),
        ("cnn", "CNN-V2\n5 heads", COLORS["cnn"]),
        ("ai_decision", "qwen2.5:3b\nOllama", COLORS["ai_decision"]),
    ]
    panel(
        ax_art,
        [methods[key]["artifact_mb"] for key, _, _ in art_order],
        [label for _, label, _ in art_order], [color for _, _, color in art_order],
        "D5d  Model artifact size", "Megabytes",
        lambda value: f"{value:,.1f} MB", log_scale=False,
    )
    fig.suptitle("D5  Hardware and edge resource consumption",
                 fontsize=15.0, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.948,
        "Rule and CNN measured on CPU on the same 300 frames (video decode excluded). "
        "CNN-V2 is the integrated five-head pipeline at stride 3; its memory bar is a lower bound\n"
        "measured on the state path. AI runs on GPU through Ollama; 1.46 s is one state call, "
        "2.15 s the full explanation path. The 0.048 ms override is a separate deterministic path.",
        ha="center", va="top", fontsize=7.9, color="#444444", linespacing=1.25,
    )
    fig.text(
        0.5, 0.012,
        "Read as: EAR/MAR is the only method comfortably inside an embedded CPU budget; CNN-V2 is real-time only with "
        "temporal subsampling;\nthe 3B LLM does not fit a real-time control loop on this hardware and is appropriate as an "
        "event-triggered explanation/orchestration layer,\nwith the deterministic override reserved for the emergency path.",
        ha="center", va="bottom", fontsize=7.8, color="#555555", linespacing=1.25,
    )
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 0.918))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")
def write_tables(out_dir: Path, payload: dict, d1: dict, d1_video: dict,
                 d2: dict, d2_session: dict, d3: dict, d4: dict,
                 resources: dict, per_driver: dict) -> None:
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
    for key in ("ear_mar", "cnn", "ai_shadow", "ai_raw"):
        m = d2[key]
        rows.append({
            "method": {
                "ear_mar": "EAR/MAR", "cnn": "CNN-V2",
                "ai_shadow": "AI guarded", "ai_raw": "AI raw (LLM only)",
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
        for key in ("ear_mar", "ear_mar_opt", "cnn", "ai_state", "ai_decision"):
            m = d3[event][key]
            rows.append({
                "event_type": event,
                "method": {
                    "ear_mar": "EAR/MAR global",
                    "ear_mar_opt": "EAR/MAR per-driver",
                    "cnn": "CNN-V2",
                    "ai_state": "AI state (1 call)",
                    "ai_decision": "AI decision (2 calls)",
                }[key],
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
        for key in ("ear_mar", "ear_mar_opt", "cnn", "ai_guarded"):
            m = d4["summary"][event][key]
            rows.append({
                "event_type": event,
                "method": {
                    "ear_mar": "EAR/MAR global",
                    "ear_mar_opt": "EAR/MAR per-driver",
                    "cnn": "CNN-V2",
                    "ai_guarded": "AI guarded",
                }[key],
                "detected": m["detected"],
                "active_at_end": m["active_at_end"],
                "active_lookback_s": m["active_lookback_s"],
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
                "ai_state": "AI state (1 call)", "ai_decision": "AI decision (2 calls)",
                "ai_override": "AI deterministic override",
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
        "d1_drowsiness": d1,
        "d1_per_video": d1_video,
        "d1_ear_mar_per_driver": per_driver,
        "d2_distraction": d2,
        "d2_per_session": d2_session,
        "d3_trigger_lag": d3,
        "d4_recovery": d4,
        "d5_resources": resources,
        "source_files": {
            "drowsiness": "outputs/cockpit_decision_engine/state_benchmark_test.json",
            "distraction": "outputs/cockpit_decision_engine/distraction_model_comparison.json",
            "trigger_lag": "outputs/cockpit_decision_engine/detection_benchmark_test.json",
            "recovery": "derived from the existing per-frame state streams",
            "resources": "bench_cnn.json, bench_rule.json, state_benchmark_test.json, method_comparison.json",
        },
    }
    OUT_JSON.write_text(json.dumps(compact, indent=2), encoding="utf-8")
    print(f"JSON: {OUT_JSON}")
def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Table: {path}")
def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    state_payload = load_json(config.OUTPUT_DIR / "state_benchmark_test.json")
    distraction_payload = load_json(config.OUTPUT_DIR / "distraction_model_comparison.json")
    detection_payload = load_json(config.OUTPUT_DIR / "detection_benchmark_test.json")
    d1 = drowsiness_metrics(state_payload)
    d1_video = per_video_drowsiness(state_payload)
    per_driver = per_driver_ear_mar(state_payload)
    d1["ear_mar_opt"] = per_driver["metrics"]
    for target, video_metrics in per_driver["per_video"].items():
        d1_video.setdefault(target, {})["ear_mar_opt"] = {
            "samples": video_metrics["samples"],
            "accuracy": video_metrics["accuracy"],
            "macro_f1": video_metrics["macro_f1"],
        }
    d2 = distraction_metrics(distraction_payload)
    d2_session = per_session_distraction(distraction_payload)
    d3 = trigger_lag(detection_payload)
    driver_d3 = trigger_lag_per_driver(detection_payload, per_driver["streams"])
    for event_type, values in driver_d3.items():
        d3[event_type].update(values)
    d4 = recovery_latency(detection_payload, per_driver["streams"])
    per_driver.pop("streams", None)
    resources = edge_resources()
    write_tables(out_dir, state_payload, d1, d1_video, d2, d2_session,
                 d3, d4, resources, per_driver)
    plot_drowsiness(d1, d1_video, out_dir / "ch4_d1_drowsiness_classification.png")
    plot_distraction(d2, d2_session, distraction_payload,
                     out_dir / "ch4_d2_distraction_classification.png")
    plot_trigger_lag(d3, out_dir / "ch4_d3_alert_trigger_lag.png")
    plot_recovery(d4["summary"], out_dir / "ch4_d4_recovery_latency.png")
    plot_resources(resources, out_dir / "ch4_d5_edge_resources.png")
    print("\nD1 drowsiness")
    for key in METHOD_KEYS:
        m = d1[key]
        print(f"  {METHOD_LABELS[key]:<20} acc={m['accuracy']:.4f} F1={m['macro_f1']:.4f} "
              f"bal={m['balanced_accuracy']:.4f} alert-FAR={m['alert_false_alarm_rate']:.4f}")
    print("\nD2 distraction")
    for key in ("ear_mar", "cnn", "ai_shadow"):
        m = d2[key]
        print(f"  {key:<10} acc={m['accuracy']:.4f} F1={m['macro_f1']:.4f} "
              f"FPR={m['false_alarm_rate']:.4f}")
    print("\nD3 trigger lag")
    for event in EVENT_KEYS:
        for key in ("ear_mar", "ear_mar_opt", "cnn", "ai_state", "ai_decision"):
            m = d3[event][key]
            print(f"  {event:<8} {key:<12} detected={m['detected']}/{m['events']} "
                  f"median={m['median_s']} p90={m['p90_s']}")
    print("\nD4 recovery")
    for event in EVENT_KEYS:
        for key in ("ear_mar", "ear_mar_opt", "cnn", "ai_guarded"):
            m = d4["summary"][event][key]
            print(f"  {event:<8} {key:<11} active={m['active_at_end']} "
                  f"recovered={m['recovered']} median={m['median_s']} "
                  f"rate={m['recovery_rate']}")
    print("\nD5 resources")
    for key, m in resources["methods"].items():
        print(f"  {key:<12} latency={m['latency_ms']} ms  throughput={m['throughput_per_s']}/s "
              f"mem={m['peak_memory_mb']} MB  artifact={m['artifact_mb']} MB")
if __name__ == "__main__":
    main()
