from __future__ import annotations
import csv
import json
import statistics
from pathlib import Path
import numpy as np
CLASSES = ["ALERT", "DROWSY", "YAWNING"]
PRED_CLASSES = ["ALERT", "DISTRACTED", "DROWSY", "YAWNING", "UNKNOWN"]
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
def score(preds: list[str], gts: list[str]) -> dict:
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
