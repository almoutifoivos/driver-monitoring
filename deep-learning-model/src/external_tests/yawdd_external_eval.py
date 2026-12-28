"""Zero-shot external yawning validation on the YawDD Dash subset.

Protocol
--------
* No target training, no target threshold tuning. All 29 Dash videos are held out.
* The DMD 5-fold V2 heads are evaluated one fold at a time with the same
  real-time decision layer used for the final DMD numbers:
  trailing 0.5 s smoothing, causal expanding per-session z-score, 10 s warm-up,
  fold-specific fallback statistics and thresholds from
  ``results/drowsiness_realtime/deploy_config.json``.
* YawDD+ frame-level labels (1 = yawn, 0 = no-yawn) are used as ground truth.
  Only frames sampled by the pipeline (3 fps by default) are scored.
* Prediction for the yawn task is ``state == "yawning"``.

Outputs
-------
``experiments/yawdd_external/``:
* per_video_fold.csv, per_video.csv, per_fold.csv, summary.csv, summary.md
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import re
import statistics as stats
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import timm
import torch

from drowsiness_realtime_eval import causal_expanding, causal_smooth
from face import FaceLocator
from regions import eye_region, mouth_region
from utils import get_device, describe_device
from wfml_config import CHECKPOINT_DIR, MODEL_NAME, RESULTS_DIR
from wfml_data import to_tensor
from wfml_model import load_binary_head_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VIDEOS = Path(r"C:\Users\almou\AppData\Local\Temp\opencode\yawdd_dash\YawDD dataset\Dash")
DEFAULT_LABELS = Path(r"C:\Users\almou\AppData\Local\Temp\opencode\yawdd_plus\Dash")
DEFAULT_OUT = PROJECT_ROOT / "experiments" / "yawdd_external"

IMG_SIZE = 224
TARGET_FPS = 3.0
BATCH_SIZE = 64

DROWSY_LABEL = 1
YAWN_LABEL = 1


# ---------------------------------------------------------------------------
# File / label loading
# ---------------------------------------------------------------------------

def normalize_video_stem(name: str) -> str:
    stem = Path(name).name
    while stem.lower().endswith(".avi"):
        stem = stem[:-4]
    return stem.strip()


def load_frame_labels(labels_dir: Path) -> dict[int, int]:
    labels: dict[int, int] = {}
    for path in labels_dir.glob("*.txt"):
        match = re.match(r"^(\d+)_[01]$", path.stem)
        if not match:
            continue
        try:
            first = path.read_text(encoding="utf-8").strip().split()[0]
            labels[int(match.group(1))] = int(first)
        except (OSError, ValueError, IndexError):
            continue
    return labels


def discover_videos(video_root: Path, label_root: Path):
    pairs = []
    missing = []
    for path in sorted(video_root.rglob("*.avi*")):
        stem = normalize_video_stem(path.name)
        labels_dir = label_root / stem / "labels"
        if labels_dir.is_dir():
            pairs.append((stem, path, labels_dir))
        else:
            missing.append((stem, str(path)))
    return pairs, missing


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def crop_tensor(crop: np.ndarray) -> torch.Tensor:
    image = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return to_tensor(image)


def extract_video(
    video_path: Path,
    locator: FaceLocator,
    backbone: torch.nn.Module,
    device: torch.device,
    target_fps: float,
    batch_size: int,
) -> list[dict]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SystemExit(f"cannot open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps / target_fps)))
    records: list[dict] = []
    pending_eye: list[torch.Tensor] = []
    pending_mouth: list[torch.Tensor] = []
    pending_records: list[dict] = []

    def flush() -> None:
        if not pending_eye:
            return
        eye_batch = torch.stack(pending_eye).to(device)
        mouth_batch = torch.stack(pending_mouth).to(device)
        with torch.inference_mode():
            batch = torch.cat([eye_batch, mouth_batch], dim=0)
            features = backbone(batch)
        count = len(pending_eye)
        eye_features = features[:count].detach().cpu().numpy()
        mouth_features = features[count:].detach().cpu().numpy()
        for record, eye_feat, mouth_feat in zip(pending_records, eye_features, mouth_features):
            record["eye_feature"] = eye_feat
            record["mouth_feature"] = mouth_feat
        pending_eye.clear()
        pending_mouth.clear()
        pending_records.clear()

    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % stride:
            index += 1
            continue

        timestamp = index / max(fps, 1e-6)
        locator.largest_face(frame)
        crop_eye = crop_mouth = None
        if locator.last_landmarks is not None:
            crop_eye = eye_region(frame, locator.last_landmarks)
            crop_mouth = mouth_region(frame, locator.last_landmarks)

        record = {
            "session": normalize_video_stem(video_path.name),
            "frame_index": index,
            "timestamp": timestamp,
            "eye_feature": None,
            "mouth_feature": None,
        }
        records.append(record)

        if crop_eye is not None and crop_mouth is not None and crop_eye.size and crop_mouth.size:
            pending_eye.append(crop_tensor(crop_eye))
            pending_mouth.append(crop_tensor(crop_mouth))
            pending_records.append(record)
            if len(pending_eye) >= batch_size:
                flush()

        index += 1

    flush()
    capture.release()
    return records


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def binary_metrics(y: Sequence[int], p: Sequence[int]) -> dict:
    tp = sum(1 for a, b in zip(y, p) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y, p) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y, p) if a == 1 and b == 0)
    tn = sum(1 for a, b in zip(y, p) if a == 0 and b == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    precision0 = tn / (tn + fn) if tn + fn else 0.0
    recall0 = tn / (tn + fp) if tn + fp else 0.0
    f10 = 2 * precision0 * recall0 / (precision0 + recall0) if precision0 + recall0 else 0.0
    return {
        "n": len(y),
        "label_pos": int(sum(y)),
        "pred_pos": int(sum(p)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / max(len(y), 1),
        "macro_f1": (f1 + f10) / 2.0,
        "yawn_f1": f1,
        "precision": precision,
        "recall": recall,
    }


def segments(values: Sequence[int]) -> list[tuple[int, int]]:
    output: list[tuple[int, int]] = []
    start = None
    for index, value in enumerate(values):
        if value and start is None:
            start = index
        if not value and start is not None:
            output.append((start, index - 1))
            start = None
    if start is not None:
        output.append((start, len(values) - 1))
    return output


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])


def event_metrics(y: Sequence[int], p: Sequence[int]) -> dict:
    label_segments = segments(y)
    pred_segments = segments(p)
    detected = sum(1 for seg in label_segments if any(overlaps(seg, other) for other in pred_segments))
    false_segments = sum(1 for seg in pred_segments if not any(overlaps(seg, other) for other in label_segments))
    return {
        "label_events": len(label_segments),
        "pred_events": len(pred_segments),
        "detected_events": detected,
        "false_events": false_segments,
        "event_recall": detected / len(label_segments) if label_segments else 0.0,
    }


# ---------------------------------------------------------------------------
# Per-fold evaluation
# ---------------------------------------------------------------------------

def evaluate_fold(
    fold: int,
    video_records: dict[str, list[dict]],
    labels_by_video: dict[str, dict[int, int]],
    config: dict,
) -> tuple[list[dict], dict]:
    fold_config = config["folds"][str(fold)]
    threshold_drowsy = float(fold_config["threshold_drowsy"])
    threshold_yawning = float(fold_config["threshold_yawning"])
    fallback_drowsy = (float(fold_config["fallback_mean_drowsy"]),
                       float(fold_config["fallback_std_drowsy"]))
    fallback_yawning = (float(fold_config["fallback_mean_yawning"]),
                        float(fold_config["fallback_std_yawning"]))
    window = max(1, int(config.get("window_frames", 2)))
    warmup = max(1, int(config.get("warmup_frames", 30)))

    eye_head, _ = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "eye_state.pt", "cpu")
    mouth_head, _ = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "mouth_yawn.pt", "cpu")
    eye_head.eval()
    mouth_head.eval()

    per_video: list[dict] = []
    pooled_y: list[int] = []
    pooled_p: list[int] = []

    for video, records in video_records.items():
        valid = [r for r in records if r["eye_feature"] is not None and r["mouth_feature"] is not None]
        if not valid:
            per_video.append({"video": video, "fold": fold, "n": 0})
            continue

        eye_features = torch.from_numpy(np.stack([r["eye_feature"] for r in valid])).float()
        mouth_features = torch.from_numpy(np.stack([r["mouth_feature"] for r in valid])).float()
        with torch.inference_mode():
            eye_logits = eye_head(eye_features)
            mouth_logits = mouth_head(mouth_features)
            p_drowsy = torch.softmax(eye_logits, dim=1)[:, 1].numpy()
            p_yawning = torch.softmax(mouth_logits, dim=1)[:, 1].numpy()

        rows = [{"session": video, "frame_index": r["frame_index"]} for r in valid]
        smooth_d = causal_smooth(rows, p_drowsy, window)
        smooth_y = causal_smooth(rows, p_yawning, window)
        if config.get("drowsy_transform", "z_expanding") == "raw":
            z_d = smooth_d
        else:
            z_d = causal_expanding(rows, smooth_d, *fallback_drowsy, warmup)
        z_y = causal_expanding(rows, smooth_y, *fallback_yawning, warmup)

        y_true: list[int] = []
        y_pred: list[int] = []
        for position, record in enumerate(valid):
            label = labels_by_video[video].get(record["frame_index"])
            if label is None:
                continue
            state = "yawning" if z_y[position] >= threshold_yawning else (
                "drowsy" if z_d[position] >= threshold_drowsy else "alert")
            y_true.append(label)
            y_pred.append(1 if state == "yawning" else 0)

        if not y_true:
            per_video.append({"video": video, "fold": fold, "n": 0})
            continue

        metrics = binary_metrics(y_true, y_pred)
        metrics.update(event_metrics(y_true, y_pred))
        metrics.update({"video": video, "fold": fold})
        per_video.append(metrics)
        pooled_y.extend(y_true)
        pooled_p.extend(y_pred)

    pooled = binary_metrics(pooled_y, pooled_p)
    pooled.update(event_metrics(pooled_y, pooled_p))
    pooled.update({"fold": fold, "n": len(pooled_y)})
    return per_video, pooled


# ---------------------------------------------------------------------------
# Aggregation / output
# ---------------------------------------------------------------------------

def mean_sd(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(stats.mean(values)), float(stats.stdev(values))


def fmt(pair: tuple[float, float], digits: int = 3) -> str:
    return f"{pair[0]:.{digits}f} ± {pair[1]:.{digits}f}"


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=DEFAULT_VIDEOS)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--folds", type=str, default="1,2,3,4,5")
    parser.add_argument("--target-fps", type=float, default=TARGET_FPS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    pairs, missing = discover_videos(args.videos, args.labels)
    if missing:
        print("Videos without annotation folder:")
        for stem, path in missing:
            print(f"  {stem}: {path}")
    print(f"Videos with labels: {len(pairs)}")

    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")
    locator = FaceLocator()
    backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0)
    backbone.to(device)
    backbone.eval()

    labels_by_video: dict[str, dict[int, int]] = {}
    video_records: dict[str, list[dict]] = {}
    for stem, path, labels_dir in pairs:
        labels = load_frame_labels(labels_dir)
        labels_by_video[stem] = labels
        print(f"  extracting {stem}  ({len(labels)} labelled frames)")
        records = extract_video(path, locator, backbone, device, args.target_fps, args.batch_size)
        video_records[stem] = records
        valid = sum(1 for r in records if r["eye_feature"] is not None)
        print(f"    sampled={len(records)} valid_face={valid} ({valid/max(len(records),1):.1%})")

    config = json.loads((RESULTS_DIR / "drowsiness_realtime" / "deploy_config.json")
                        .read_text(encoding="utf-8"))
    folds = [int(value) for value in args.folds.split(",") if value.strip()]

    per_video_fold: list[dict] = []
    per_fold: list[dict] = []
    for fold in folds:
        print(f"evaluating fold {fold}")
        videos, pooled = evaluate_fold(fold, video_records, labels_by_video, config)
        per_video_fold.extend(videos)
        per_fold.append(pooled)

    # Per-video mean ± SD across folds.
    per_video: list[dict] = []
    for video in sorted(video_records):
        rows = [r for r in per_video_fold if r["video"] == video and r.get("n", 0) > 0]
        if not rows:
            continue
        entry = {"video": video, "folds": len(rows)}
        for field in ("accuracy", "macro_f1", "yawn_f1", "precision", "recall",
                      "event_recall"):
            entry[f"{field}_mean"], entry[f"{field}_sd"] = mean_sd(
                [float(r[field]) for r in rows])
        entry["n"] = int(stats.mean([r["n"] for r in rows]))
        entry["label_pos"] = int(stats.mean([r["label_pos"] for r in rows]))
        entry["pred_pos"] = int(stats.mean([r["pred_pos"] for r in rows]))
        entry["label_events"] = int(stats.mean([r["label_events"] for r in rows]))
        per_video.append(entry)

    # Pooled mean ± SD across folds.
    summary = {"folds": len(per_fold)}
    for field in ("accuracy", "macro_f1", "yawn_f1", "precision", "recall",
                  "event_recall"):
        summary[f"{field}_mean"], summary[f"{field}_sd"] = mean_sd(
            [float(r[field]) for r in per_fold])
    summary["n"] = int(stats.mean([r["n"] for r in per_fold]))
    summary["label_pos"] = int(stats.mean([r["label_pos"] for r in per_fold]))
    summary["pred_pos"] = int(stats.mean([r["pred_pos"] for r in per_fold]))

    write_csv(args.out / "per_video_fold.csv", per_video_fold, [
        "video", "fold", "n", "label_pos", "pred_pos", "tp", "fp", "fn", "tn",
        "accuracy", "macro_f1", "yawn_f1", "precision", "recall",
        "label_events", "pred_events", "detected_events", "false_events", "event_recall",
    ])
    write_csv(args.out / "per_video.csv", per_video, [
        "video", "folds", "n", "label_pos", "pred_pos",
        "accuracy_mean", "accuracy_sd", "macro_f1_mean", "macro_f1_sd",
        "yawn_f1_mean", "yawn_f1_sd", "precision_mean", "precision_sd",
        "recall_mean", "recall_sd", "event_recall_mean", "event_recall_sd",
        "label_events",
    ])
    write_csv(args.out / "per_fold.csv", per_fold, [
        "fold", "n", "label_pos", "pred_pos", "tp", "fp", "fn", "tn",
        "accuracy", "macro_f1", "yawn_f1", "precision", "recall",
        "label_events", "pred_events", "detected_events", "false_events", "event_recall",
    ])
    write_csv(args.out / "summary.csv", [summary], [
        "folds", "n", "label_pos", "pred_pos",
        "accuracy_mean", "accuracy_sd", "macro_f1_mean", "macro_f1_sd",
        "yawn_f1_mean", "yawn_f1_sd", "precision_mean", "precision_sd",
        "recall_mean", "recall_sd", "event_recall_mean", "event_recall_sd",
    ])

    lines = [
        "# YawDD Dash external yawn validation",
        "",
        "Zero-shot: no target training, no target threshold tuning. All 29 Dash videos",
        "are held out. YawDD+ frame-level labels; 3 fps sampling; DMD 5-fold heads and",
        "the DMD real-time decision layer.",
        "",
        f"Videos: {len(per_video)} | folds: {len(per_fold)} | frames per fold: {summary['n']}",
        "",
        "## Pooled across videos (mean ± sample SD across folds)",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| Accuracy | {fmt((summary['accuracy_mean'], summary['accuracy_sd']))} |",
        f"| Macro-F1 | {fmt((summary['macro_f1_mean'], summary['macro_f1_sd']))} |",
        f"| Yawn F1 | {fmt((summary['yawn_f1_mean'], summary['yawn_f1_sd']))} |",
        f"| Precision | {fmt((summary['precision_mean'], summary['precision_sd']))} |",
        f"| Recall | {fmt((summary['recall_mean'], summary['recall_sd']))} |",
        f"| Event recall | {fmt((summary['event_recall_mean'], summary['event_recall_sd']))} |",
        "",
        "## Per video (mean across folds)",
        "",
        "| video | frames | yawn rate | accuracy | macro-F1 | yawn F1 | precision | recall | event recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(per_video, key=lambda r: r["video"]):
        rate = row["label_pos"] / row["n"] if row["n"] else 0.0
        lines.append(
            f"| {row['video']} | {row['n']} | {rate:.3f} | "
            f"{row['accuracy_mean']:.3f} | {row['macro_f1_mean']:.3f} | "
            f"{row['yawn_f1_mean']:.3f} | {row['precision_mean']:.3f} | "
            f"{row['recall_mean']:.3f} | {row['event_recall_mean']:.3f} |"
        )
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== YawDD external yawn validation (pooled, mean ± SD across folds) ===")
    print(f"accuracy   {fmt((summary['accuracy_mean'], summary['accuracy_sd']))}")
    print(f"macro-F1   {fmt((summary['macro_f1_mean'], summary['macro_f1_sd']))}")
    print(f"yawn F1    {fmt((summary['yawn_f1_mean'], summary['yawn_f1_sd']))}")
    print(f"precision  {fmt((summary['precision_mean'], summary['precision_sd']))}")
    print(f"recall     {fmt((summary['recall_mean'], summary['recall_sd']))}")
    print(f"event rec. {fmt((summary['event_recall_mean'], summary['event_recall_sd']))}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
