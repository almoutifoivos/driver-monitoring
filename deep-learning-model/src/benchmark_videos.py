"""Benchmark the driver-state CNN per DMD video against frame-level ground truth.

Every DMD drowsiness recording ships with an RGB face camera and an OpenLABEL
annotation. This script runs the trained four-class classifier over each video,
applies the same 0.5 s probability smoothing as ``demo_video.py``, and scores the
predicted state against the annotation using the exact label mapping of
``prepare_data.py`` (the mapping the model was trained with):

* open eyes outside closures -> ``alert``
* a fully-closed eye interval >= 0.8 s -> ``drowsy`` (expanded to the enclosing
  blink event)
* shorter blinks -> ignored (not scored)
* yawn intervals -> ``yawning`` (highest priority)

Outputs (written after every video, so a long run is resumable):

* ``outputs/benchmark_per_video.csv``  - one row per video
* ``outputs/benchmark_per_video.json`` - same metrics plus run metadata
* ``outputs/benchmark_per_video_accuracy.png`` - the final graph

Example::

    python src/benchmark_videos.py
    python src/benchmark_videos.py --resume
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from config import (
    BEST_CHECKPOINT,
    CROP_MARGIN,
    IMG_SIZE,
    OUTPUT_DIR,
    PROJECT_ROOT,
)
from data import build_transforms
from face import FaceLocator
from model import load_checkpoint
from predict import face_region, to_pil_rgb
from regions import (
    eye_region,
    eye_region_from_box,
    mouth_region,
    mouth_region_from_box,
)
from utils import describe_device, get_device

# Ground-truth classes present in the DMD drowsiness annotations. The four-class
# model may also answer "distracted"; that cannot match a DMD drowsiness label,
# so such predictions are counted as errors (and reported separately).
GT_NAMES = ("alert", "drowsy", "yawning")
ALL_NAMES = ("alert", "distracted", "drowsy", "yawning")
SPLIT_ORDER = ("train", "val", "test", "unknown")
SPLIT_LABELS = {
    "train": "train - in-sample",
    "val": "validation",
    "test": "test",
    "unknown": "unknown split",
}
SPLIT_COLORS = {
    "train": "#8fb8d8",
    "val": "#f0a234",
    "test": "#d1495b",
    "unknown": "#b0b0b0",
}
# Darker variants used for the group headers (the bar colours are too light for text).
SPLIT_HEADER_COLORS = {
    "train": "#2f5f86",
    "val": "#a05a00",
    "test": "#7a1020",
    "unknown": "#555555",
}
LEGEND_LABELS = {
    "train": "train - in-sample",
    "val": "validation - held-out",
    "test": "test - held-out",
    "unknown": "unknown split",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Per-video accuracy benchmark of the CNN vs DMD ground truth.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, default=BEST_CHECKPOINT)
    parser.add_argument("--dmd-dir", type=Path, default=PROJECT_ROOT / "raw" / "dmd" / "dmd")
    parser.add_argument("--manifest", type=Path,
                        default=OUTPUT_DIR / "dataset_manifest.csv",
                        help="Dataset manifest used to recover each participant's split.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame.")
    parser.add_argument("--smooth-window", type=float, default=0.5,
                        help="Rolling probability window in seconds (0 = per-frame).")
    parser.add_argument("--margin", type=float, default=None,
                        help="Face-crop margin override (default: value in the checkpoint).")
    parser.add_argument("--detect-size", type=int, default=960,
                        help="Downscale frames to this width for detection (0 = full size).")
    parser.add_argument("--no-face-crop", action="store_true",
                        help="Classify the whole frame instead of a face crop.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Only score the first N frames of each video (0 = all).")
    parser.add_argument("--limit-videos", type=int, default=0,
                        help="Only process the first N videos (0 = all).")
    parser.add_argument("--resume", action="store_true",
                        help="Skip videos already present in the output CSV.")
    parser.add_argument("--force", action="store_true",
                        help="Ignore an existing CSV and start from scratch.")
    parser.add_argument("--dual-crop", action="store_true",
                        help="Fuse the 4-class face model with the eye and mouth branches.")
    parser.add_argument("--mouth-checkpoint", type=Path,
                        default=PROJECT_ROOT / "checkpoints" / "mouth" / "best.pt")
    parser.add_argument("--eye-checkpoint", type=Path,
                        default=PROJECT_ROOT / "checkpoints" / "eyes" / "best.pt")
    parser.add_argument("--mouth-threshold", type=float, default=0.5,
                        help="Smoothed yawn probability that switches the state to yawning.")
    parser.add_argument("--eye-threshold", type=float, default=0.6,
                        help="Smoothed closed-eye probability that counts as a closure.")
    parser.add_argument("--drowsy-seconds", type=float, default=0.5,
                        help="Sustained closure (seconds) that switches the state to drowsy.")
    parser.add_argument("--distraction-eye-checkpoint", type=Path,
                        default=PROJECT_ROOT / "checkpoints" / "integrated_gaze" / "gaze_eye" / "best.pt")
    parser.add_argument("--distraction-mouth-checkpoint", type=Path,
                        default=PROJECT_ROOT / "checkpoints" / "integrated_gaze" / "gaze_mouth" / "best.pt")
    parser.add_argument("--distraction-fusion", type=Path, default=None,
                        help="fusion.json from benchmark_gaze_distraction; supplies weight and threshold.")
    parser.add_argument("--distraction-weight", type=float, default=0.5,
                        help="w_eye for the integrated distraction branch (if no fusion JSON).")
    parser.add_argument("--distraction-threshold", type=float, default=0.5,
                        help="Fused distraction probability threshold.")
    parser.add_argument("--no-distraction-branch", action="store_true",
                        help="Disable the DMD distraction branch and use the old 4-class fallback.")
    parser.add_argument("--only-participants", type=str, default="",
                        help="Comma-separated participant IDs (e.g. gE_29,gB_9).")
    parser.add_argument("--out-tag", type=str, default="",
                        help="Suffix for the CSV/JSON/PNG filenames.")
    parser.add_argument("--frames-dir", type=Path, default=None,
                        help="Optional directory for per-frame state/probability CSVs.")
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# Ground truth
# --------------------------------------------------------------------------- #
def build_ground_truth(annotation_path: Path, fps: float) -> np.ndarray:
    """Frame-level labels exactly as ``prepare_data.iter_dmd`` builds them.

    Returns an array of labels (0 alert, 1 drowsy, 2 yawning, -1 ignore) whose
    index is the original video frame index.
    """
    data = json.loads(annotation_path.read_text(encoding="utf-8"))["openlabel"]
    frame_end = int(data["frame_intervals"][0]["frame_end"])
    intervals = {action["type"]: action.get("frame_intervals", [])
                 for action in data["actions"].values()}

    labels = np.full(frame_end + 1, -1, dtype=np.int8)  # -1 = ignore

    for interval in intervals.get("eyes_state/open", []):
        labels[max(0, interval["frame_start"]):min(frame_end, interval["frame_end"]) + 1] = 0

    blinks = intervals.get("blinks/blinking", [])
    for interval in blinks:
        labels[max(0, interval["frame_start"]):min(frame_end, interval["frame_end"]) + 1] = -1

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
        labels[max(0, target["frame_start"]):min(frame_end, target["frame_end"]) + 1] = 1

    for name in ("yawning/Yawning with hand", "yawning/Yawning without hand"):
        for interval in intervals.get(name, []):
            labels[max(0, interval["frame_start"]):min(frame_end, interval["frame_end"]) + 1] = 2

    return labels


def load_split_map(manifest_path: Path) -> Dict[str, str]:
    """group (e.g. ``dmd_gB_9``) -> split, from the dataset manifest."""
    if not manifest_path.is_file():
        print(f"WARNING: manifest not found ({manifest_path}); splits will be 'unknown'.")
        return {}
    splits: Dict[str, str] = {}
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            group = row.get("group", "")
            if group.startswith("dmd_"):
                splits[group] = row.get("split", "unknown")
    return splits


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def discover_videos(dmd_dir: Path, split_map: Dict[str, str]) -> List[Dict[str, object]]:
    """Find each face video + annotation pair and label it with participant/split."""
    entries: List[Dict[str, object]] = []
    paths = sorted(dmd_dir.rglob("*_rgb_face.mp4"))
    if not paths:
        raise FileNotFoundError(f"No *_rgb_face.mp4 videos under {dmd_dir}")

    for video_path in paths:
        annotation = video_path.with_name(
            video_path.name.replace("_rgb_face.mp4", "_rgb_ann_drowsiness.json")
        )
        if not annotation.is_file():
            print(f"  WARNING: no annotation for {video_path.name}; skipping.")
            continue

        relative = video_path.relative_to(dmd_dir).parts
        participant = "_".join(relative[:2]) if len(relative) >= 2 else video_path.stem
        group = f"dmd_{participant}"
        entries.append(
            {
                "key": str(video_path.relative_to(dmd_dir)).replace("\\", "/"),
                "video": video_path,
                "annotation": annotation,
                "participant": participant,
                "date": video_path.name.split("_")[2] if "_" in video_path.name else "",
                "split": split_map.get(group, "unknown"),
                "group": group,
            }
        )

    # Disambiguate participants with several recording sessions.
    counts: Dict[str, int] = {}
    for entry in entries:
        participant = str(entry["participant"])
        counts[participant] = counts.get(participant, 0) + 1
        index = counts[participant]
        entry["session_index"] = index
    for entry in entries:
        participant = str(entry["participant"])
        label = participant
        if counts[participant] > 1:
            label = f"{participant} #{entry['session_index']}"
        entry["label"] = label

    return entries


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict[str, object]:
    """Accuracy + per-class P/R/F1 + macro-F1 over the three DMD classes."""
    total = len(y_true)
    correct = sum(1 for truth, prediction in zip(y_true, y_pred) if truth == prediction)
    accuracy = correct / total if total else 0.0

    per_class = []
    f1_scores = []
    for name in GT_NAMES:
        true_positive = sum(1 for t, p in zip(y_true, y_pred) if t == name and p == name)
        false_positive = sum(1 for t, p in zip(y_true, y_pred) if t != name and p == name)
        false_negative = sum(1 for t, p in zip(y_true, y_pred) if t == name and p != name)
        support = sum(1 for t in y_true if t == name)

        precision = true_positive / (true_positive + false_positive) \
            if (true_positive + false_positive) else 0.0
        recall = true_positive / (true_positive + false_negative) \
            if (true_positive + false_negative) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        per_class.append({
            "class": name,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(support),
        })
        f1_scores.append(float(f1))

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "per_class": per_class,
        "support": total,
        "correct": int(correct),
    }


def benchmark_video(
    entry: Dict[str, object],
    model: torch.nn.Module,
    class_names: Sequence[str],
    transform,
    locator: Optional[FaceLocator],
    device: torch.device,
    stride: int,
    smooth_window: float,
    detect_size: int,
    max_frames: int,
    dual_crop: bool = False,
    mouth_model: Optional[torch.nn.Module] = None,
    mouth_transform=None,
    mouth_yawn_index: int = 1,
    eye_model: Optional[torch.nn.Module] = None,
    eye_transform=None,
    eye_closed_index: int = 0,
    mouth_threshold: float = 0.5,
    eye_threshold: float = 0.6,
    drowsy_seconds: float = 0.5,
    frames_csv: Optional[Path] = None,
    distraction_eye_model: Optional[torch.nn.Module] = None,
    distraction_mouth_model: Optional[torch.nn.Module] = None,
    distraction_eye_transform=None,
    distraction_mouth_transform=None,
    distraction_eye_index: int = 1,
    distraction_mouth_index: int = 1,
    distraction_weight: float = 0.5,
    distraction_threshold: float = 0.5,
) -> Dict[str, object]:
    """Run the model over one video and return its per-video metrics."""
    video_path: Path = entry["video"]  # type: ignore[assignment]
    annotation_path: Path = entry["annotation"]  # type: ignore[assignment]

    frame_handle = None
    frame_writer = None
    if frames_csv is not None:
        frames_csv.parent.mkdir(parents=True, exist_ok=True)
        frame_handle = frames_csv.open("w", newline="", encoding="utf-8")
        frame_writer = csv.DictWriter(
            frame_handle,
            fieldnames=[
                "frame", "time_s", "cnn_state", "base_state", "confidence",
                "p_alert", "p_distracted", "p_drowsy", "p_yawning",
                "p_mouth_yawn", "p_closed", "closed_s",
                "p_distraction_eye", "p_distraction_mouth", "p_distraction",
                "cnn_distracted",
            ],
        )
        frame_writer.writeheader()

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 29.76
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    labels = build_ground_truth(annotation_path, fps)
    frame_end = len(labels) - 1
    if max_frames > 0:
        frame_end = min(frame_end, max_frames - 1)

    buffer_length = max(1, int(round(smooth_window * fps / max(1, stride))))
    buffer: List[np.ndarray] = []
    mouth_buffer: List[np.ndarray] = []
    distraction_eye_buffer: List[float] = []
    distraction_mouth_buffer: List[float] = []
    closed_started: Optional[float] = None
    closed_seconds = 0.0
    closed_prob: Optional[float] = None
    yawn_prob = 0.0
    distraction_eye_prob = 0.0
    distraction_mouth_prob = 0.0
    distraction_prob = 0.0
    mouth_yawn_frames = 0
    eye_closed_frames = 0
    distraction_frames = 0

    y_true: List[str] = []
    y_pred: List[str] = []
    prediction_counts: Dict[str, int] = {name: 0 for name in ALL_NAMES}
    prediction_counts["no_face"] = 0
    processed = 0
    no_face = 0
    start = time.perf_counter()

    try:
        frame_index = 0
        while frame_index <= frame_end:
            success, frame = capture.read()
            if not success:
                break

            if frame_index % max(1, stride) != 0:
                frame_index += 1
                continue

            box = None
            if locator is not None:
                detect_frame = frame
                detect_scale = 1.0
                if detect_size > 0 and width > detect_size:
                    detect_scale = detect_size / float(width)
                    detect_frame = cv2.resize(
                        frame,
                        (int(width * detect_scale), int(height * detect_scale)),
                        interpolation=cv2.INTER_AREA,
                    )
                box = locator.largest_face(detect_frame)
                if box is not None and detect_scale != 1.0:
                    box = tuple(int(value / detect_scale) for value in box)

            if locator is not None and box is None:
                state = "no_face"
                base_state = "no_face"
                probabilities = np.zeros(len(class_names), dtype=np.float32)
                yawn_prob = 0.0
                closed_prob = None
                closed_seconds = 0.0
                distraction_eye_prob = 0.0
                distraction_mouth_prob = 0.0
                distraction_prob = 0.0
                no_face += 1
            else:
                region = face_region(frame, box) if locator is not None else frame
                tensor = transform(to_pil_rgb(region)).unsqueeze(0).to(device)
                with torch.no_grad():
                    probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
                buffer.append(probabilities)
                if len(buffer) > buffer_length:
                    buffer.pop(0)
                base_state = class_names[int(np.mean(buffer, axis=0).argmax())]
                state = base_state

                if dual_crop:
                    now = frame_index / fps
                    landmarks = locator.last_landmarks if locator is not None else None

                    yawn_prob = 0.0
                    closed_prob = None
                    distraction_eye_prob = 0.0
                    distraction_mouth_prob = 0.0
                    distraction_prob = 0.0
                    if mouth_model is not None:
                        if landmarks is not None:
                            mouth = mouth_region(frame, landmarks)
                        elif box is not None:
                            mouth = mouth_region_from_box(frame, box)
                        else:
                            mouth = None
                        if mouth is not None and mouth.size:
                            mouth_tensor = mouth_transform(to_pil_rgb(mouth)).unsqueeze(0).to(device)
                            with torch.no_grad():
                                mouth_probs = torch.softmax(
                                    mouth_model(mouth_tensor), dim=1
                                )[0].cpu().numpy()
                            mouth_buffer.append(mouth_probs)
                            if len(mouth_buffer) > buffer_length:
                                mouth_buffer.pop(0)
                            yawn_prob = float(np.mean(mouth_buffer, axis=0)[mouth_yawn_index])

                    if eye_model is not None:
                        if landmarks is not None:
                            eye = eye_region(frame, landmarks)
                        elif box is not None:
                            eye = eye_region_from_box(frame, box)
                        else:
                            eye = None
                        if eye is not None and eye.size:
                            eye_tensor = eye_transform(to_pil_rgb(eye)).unsqueeze(0).to(device)
                            with torch.no_grad():
                                eye_probs = torch.softmax(
                                    eye_model(eye_tensor), dim=1
                                )[0].cpu().numpy()
                            closed_prob = float(eye_probs[eye_closed_index])
                            if closed_prob >= eye_threshold:
                                if closed_started is None:
                                    closed_started = now
                                closed_seconds = now - closed_started
                            else:
                                closed_started = None
                                closed_seconds = 0.0

                    # DMD distraction branch: eye + mouth late fusion.  This
                    # replaces the StateFarm `distracted` class, which is out
                    # of domain for DMD face crops.
                    if distraction_mouth_model is not None and distraction_mouth_transform is not None:
                        dist_mouth = None
                        if landmarks is not None:
                            dist_mouth = mouth_region(frame, landmarks)
                        elif box is not None:
                            dist_mouth = mouth_region_from_box(frame, box)
                        if dist_mouth is not None and dist_mouth.size:
                            dist_mouth_tensor = distraction_mouth_transform(
                                to_pil_rgb(dist_mouth)
                            ).unsqueeze(0).to(device)
                            with torch.no_grad():
                                dist_mouth_probs = torch.softmax(
                                    distraction_mouth_model(dist_mouth_tensor), dim=1
                                )[0].cpu().numpy()
                            distraction_mouth_buffer.append(
                                float(dist_mouth_probs[distraction_mouth_index])
                            )
                            if len(distraction_mouth_buffer) > buffer_length:
                                distraction_mouth_buffer.pop(0)
                            distraction_mouth_prob = float(
                                np.mean(distraction_mouth_buffer)
                            )

                    if distraction_eye_model is not None and distraction_eye_transform is not None:
                        dist_eye = None
                        if landmarks is not None:
                            dist_eye = eye_region(frame, landmarks)
                        elif box is not None:
                            dist_eye = eye_region_from_box(frame, box)
                        if dist_eye is not None and dist_eye.size:
                            dist_eye_tensor = distraction_eye_transform(
                                to_pil_rgb(dist_eye)
                            ).unsqueeze(0).to(device)
                            with torch.no_grad():
                                dist_eye_probs = torch.softmax(
                                    distraction_eye_model(dist_eye_tensor), dim=1
                                )[0].cpu().numpy()
                            distraction_eye_buffer.append(
                                float(dist_eye_probs[distraction_eye_index])
                            )
                            if len(distraction_eye_buffer) > buffer_length:
                                distraction_eye_buffer.pop(0)
                            distraction_eye_prob = float(
                                np.mean(distraction_eye_buffer)
                            )

                    if (
                        distraction_eye_model is not None
                        and distraction_mouth_model is not None
                    ):
                        distraction_prob = (
                            distraction_weight * distraction_eye_prob
                            + (1.0 - distraction_weight) * distraction_mouth_prob
                        )

                    # Multi-label late fusion: the state heads output
                    # alert/drowsy/yawning; the DMD eye+mouth branch outputs a
                    # separate distraction flag.  Forcing distraction into the
                    # state label makes drowsiness sessions collapse because a
                    # drowsy/yawn face can also look "distracted" to the branch.
                    if yawn_prob >= mouth_threshold:
                        state = "yawning"
                    elif closed_seconds >= drowsy_seconds:
                        state = "drowsy"
                    else:
                        state = "alert"

                    mouth_yawn_frames += int(state == "yawning")
                    eye_closed_frames += int(closed_seconds >= drowsy_seconds)
                    distraction_frames += int(
                        distraction_prob >= distraction_threshold
                    )

            if frame_writer is not None:
                prob_map = {
                    name: float(probabilities[i])
                    for i, name in enumerate(class_names)
                }
                frame_writer.writerow({
                    "frame": frame_index,
                    "time_s": round(frame_index / fps, 3),
                    "cnn_state": state,
                    "base_state": base_state,
                    "confidence": round(max(prob_map.values(), default=0.0), 4),
                    "p_alert": round(prob_map.get("alert", 0.0), 4),
                    "p_distracted": round(prob_map.get("distracted", 0.0), 4),
                    "p_drowsy": round(prob_map.get("drowsy", 0.0), 4),
                    "p_yawning": round(prob_map.get("yawning", 0.0), 4),
                    "p_mouth_yawn": round(float(yawn_prob), 4),
                    "p_closed": round(float(closed_prob), 4) if closed_prob is not None else 0.0,
                    "closed_s": round(float(closed_seconds), 3),
                    "p_distraction_eye": round(float(distraction_eye_prob), 4),
                    "p_distraction_mouth": round(float(distraction_mouth_prob), 4),
                    "p_distraction": round(float(distraction_prob), 4),
                    "cnn_distracted": int(
                        distraction_prob >= distraction_threshold
                    ),
                })

            prediction_counts[state] = prediction_counts.get(state, 0) + 1
            truth_index = int(labels[frame_index])
            if truth_index >= 0:
                y_true.append(GT_NAMES[truth_index])
                y_pred.append(state)

            processed += 1
            frame_index += 1

            if processed % 1000 == 0:
                elapsed = time.perf_counter() - start
                print(
                    f"    {processed:5d} frames | {processed / max(elapsed, 1e-6):5.1f} fps "
                    f"| last={state}",
                    flush=True,
                )
    finally:
        capture.release()
        if frame_handle is not None:
            frame_handle.close()

    elapsed = time.perf_counter() - start
    report = score(y_true, y_pred)
    gt_counts = {name: sum(1 for value in y_true if value == name) for name in GT_NAMES}

    return {
        "key": entry["key"],
        "label": entry["label"],
        "participant": entry["participant"],
        "split": entry["split"],
        "date": entry["date"],
        "video": str(video_path),
        "annotation": str(annotation_path),
        "frames_processed": processed,
        "frames_scored": report["support"],
        "frames_ignored": processed - report["support"],
        "no_face_frames": no_face,
        "duration_s": round(elapsed, 2),
        "accuracy": report["accuracy"],
        "macro_f1": report["macro_f1"],
        "correct_frames": report["correct"],
        "gt_counts": gt_counts,
        "prediction_counts": prediction_counts,
        "mouth_yawn_frames": mouth_yawn_frames,
        "eye_closed_frames": eye_closed_frames,
        "distraction_frames": distraction_frames,
        "per_class": report["per_class"],
    }


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def write_outputs(results: List[Dict[str, object]], output_dir: Path,
                  metadata: Dict[str, object], tag: str = "") -> Tuple[Path, Path, Path]:
    """Persist CSV/JSON (cheap, called after every video) and the final graph."""
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    csv_path = output_dir / f"benchmark_per_video{suffix}.csv"
    json_path = output_dir / f"benchmark_per_video{suffix}.json"
    png_path = output_dir / f"benchmark_per_video{suffix}_accuracy.png"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "label", "participant", "split", "date", "frames_processed",
            "frames_scored", "frames_ignored", "no_face_frames", "accuracy",
            "macro_f1", "correct_frames",
            "alert_f1", "drowsy_f1", "yawning_f1", "distraction_frames",
            "alert_recall", "drowsy_recall", "yawning_recall",
            "alert_precision", "drowsy_precision", "yawning_precision",
            "gt_alert", "gt_drowsy", "gt_yawning",
            "pred_alert", "pred_distracted", "pred_drowsy", "pred_yawning",
            "pred_no_face", "key", "video",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            per_class = {item["class"]: item for item in row["per_class"]}
            writer.writerow({
                "label": row["label"],
                "participant": row["participant"],
                "split": row["split"],
                "date": row["date"],
                "frames_processed": row["frames_processed"],
                "frames_scored": row["frames_scored"],
                "frames_ignored": row["frames_ignored"],
                "no_face_frames": row["no_face_frames"],
                "accuracy": f"{row['accuracy']:.6f}",
                "macro_f1": f"{row['macro_f1']:.6f}",
                "correct_frames": row["correct_frames"],
                "alert_f1": f"{per_class['alert']['f1']:.6f}",
                "drowsy_f1": f"{per_class['drowsy']['f1']:.6f}",
                "yawning_f1": f"{per_class['yawning']['f1']:.6f}",
                "alert_recall": f"{per_class['alert']['recall']:.6f}",
                "drowsy_recall": f"{per_class['drowsy']['recall']:.6f}",
                "yawning_recall": f"{per_class['yawning']['recall']:.6f}",
                "alert_precision": f"{per_class['alert']['precision']:.6f}",
                "drowsy_precision": f"{per_class['drowsy']['precision']:.6f}",
                "yawning_precision": f"{per_class['yawning']['precision']:.6f}",
                "distraction_frames": row.get("distraction_frames", 0),
                "gt_alert": row["gt_counts"]["alert"],
                "gt_drowsy": row["gt_counts"]["drowsy"],
                "gt_yawning": row["gt_counts"]["yawning"],
                "pred_alert": row["prediction_counts"].get("alert", 0),
                "pred_distracted": row["prediction_counts"].get("distracted", 0),
                "pred_drowsy": row["prediction_counts"].get("drowsy", 0),
                "pred_yawning": row["prediction_counts"].get("yawning", 0),
                "pred_no_face": row["prediction_counts"].get("no_face", 0),
                "key": row["key"],
                "video": row["video"],
            })

    payload = {"metadata": metadata, "videos": results}
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    plot_results(results, png_path, metadata)
    return csv_path, json_path, png_path


def aggregate(results: List[Dict[str, object]]) -> Dict[str, object]:
    """Unweighted means per split and a frame-weighted overall accuracy."""
    summary: Dict[str, object] = {}
    for split in SPLIT_ORDER:
        rows = [row for row in results if row["split"] == split]
        if not rows:
            continue
        summary[split] = {
            "videos": len(rows),
            "accuracy_mean": float(np.mean([row["accuracy"] for row in rows])),
            "macro_f1_mean": float(np.mean([row["macro_f1"] for row in rows])),
        }

    total_frames = sum(int(row["frames_scored"]) for row in results)
    correct = sum(int(row["correct_frames"]) for row in results)
    summary["overall"] = {
        "videos": len(results),
        "frames_scored": total_frames,
        "accuracy_weighted": float(correct / total_frames) if total_frames else 0.0,
    }
    return summary


def plot_results(results: List[Dict[str, object]], output_path: Path,
                 metadata: Dict[str, object]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    order = {split: index for index, split in enumerate(SPLIT_ORDER)}
    rows = sorted(results, key=lambda row: (order.get(str(row["split"]), 99),
                                            str(row["label"])))
    x = np.arange(len(rows))
    accuracy = np.array([row["accuracy"] for row in rows])
    macro_f1 = np.array([row["macro_f1"] for row in rows])
    colors = [SPLIT_COLORS.get(str(row["split"]), SPLIT_COLORS["unknown"]) for row in rows]

    summary = aggregate(results)
    train_rows = [row for row in rows if row["split"] == "train"]
    heldout_rows = [row for row in rows if row["split"] in ("val", "test")]
    train_acc = float(np.mean([row["accuracy"] for row in train_rows])) if train_rows else float("nan")
    train_f1 = float(np.mean([row["macro_f1"] for row in train_rows])) if train_rows else float("nan")
    held_acc = float(np.mean([row["accuracy"] for row in heldout_rows])) if heldout_rows else float("nan")
    held_f1 = float(np.mean([row["macro_f1"] for row in heldout_rows])) if heldout_rows else float("nan")

    fig = plt.figure(figsize=(15.5, 7.4))
    ax = fig.add_axes([0.065, 0.30, 0.92, 0.50])

    bars = ax.bar(x, accuracy, width=0.72, color=colors, edgecolor="white", linewidth=0.8,
                  zorder=2)
    ax.scatter(x, macro_f1, marker="D", s=46, color="#1b1b1b", edgecolor="white",
               linewidth=1.0, zorder=4, label="macro-F1")

    for bar, value in zip(bars, accuracy):
        ax.text(bar.get_x() + bar.get_width() / 2.0, value + 0.010,
                f"{value:.3f}", ha="center", va="bottom", fontsize=8.2, zorder=5)

    if not np.isnan(held_acc):
        ax.axhline(held_acc, color="#7a1020", linestyle="--", linewidth=1.3, zorder=3)
    if not np.isnan(train_acc):
        ax.axhline(train_acc, color="#2f5f86", linestyle=":", linewidth=1.3, zorder=3)

    # Split bands: vertical separators + headers.
    boundaries: List[int] = []
    for index in range(1, len(rows)):
        if rows[index]["split"] != rows[index - 1]["split"]:
            boundaries.append(index)
    for boundary in boundaries:
        ax.axvline(boundary - 0.5, color="#9a9a9a", linestyle=":", linewidth=1.0, zorder=1)

    start = 0
    for split in SPLIT_ORDER:
        indices = [index for index, row in enumerate(rows) if row["split"] == split]
        if not indices:
            continue
        center = (min(indices) + max(indices)) / 2.0
        count = len(indices)
        ax.text(center, 1.01,
                f"{SPLIT_LABELS[split].upper()}  ({count} video{'s' if count != 1 else ''})",
                transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=9.0, fontweight="bold",
                color=SPLIT_HEADER_COLORS[split], clip_on=False)
        start = max(indices) + 1

    ax.set_xticks(x)
    ax.set_xticklabels([str(row["label"]) for row in rows], rotation=32, ha="right",
                       fontsize=9)
    ax.set_ylabel("Score vs DMD frame-level ground truth", fontsize=10.5)
    ax.set_ylim(0.0, 1.045)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_yticks(np.arange(0.0, 1.01, 0.1))
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    handles = [Patch(facecolor=SPLIT_COLORS[split], edgecolor="white",
                     label=f"{LEGEND_LABELS[split]} ({summary.get(split, {}).get('videos', 0)})")
               for split in ("train", "val", "test") if split in summary]
    handles.append(Line2D([0], [0], marker="D", color="none", markerfacecolor="#1b1b1b",
                          markeredgecolor="white", markersize=7,
                          label=f"macro-F1 (held-out mean {held_f1:.3f})"
                                if not np.isnan(held_f1) else "macro-F1"))
    if not np.isnan(held_acc):
        handles.append(Line2D([0], [0], color="#7a1020", linestyle="--", linewidth=1.3,
                              label=f"held-out accuracy mean {held_acc:.3f}"))
    if not np.isnan(train_acc):
        handles.append(Line2D([0], [0], color="#2f5f86", linestyle=":", linewidth=1.3,
                              label=f"train accuracy mean {train_acc:.3f}"))

    variant = str(metadata.get("variant", "face-only"))
    title = ("Dual-crop (face + eye + mouth) per-video accuracy vs DMD ground truth"
             if variant == "dual-crop"
             else "CNN per-video accuracy vs DMD ground truth")
    fig.text(0.5, 0.955, title,
             ha="center", va="center", fontsize=16, fontweight="bold")
    checkpoint_name = Path(str(metadata.get("checkpoint", "best.pt"))).name
    mean_text = f"train accuracy mean {train_acc:.3f}"
    if not np.isnan(held_acc):
        mean_text += f" vs held-out {held_acc:.3f}"
    branch_text = ""
    if variant == "dual-crop":
        branch_text = (f" · mouth thr {metadata.get('mouth_threshold')}, "
                       f"eye thr {metadata.get('eye_threshold')}")
    fig.text(
        0.5, 0.917,
        f"MobileNetV4-ConvSmall + linear head ({checkpoint_name}) · "
        f"{metadata.get('smooth_window', 0.5)} s probability smoothing · "
        f"frame-level accuracy on scored frames (blinks ignored){branch_text} · {mean_text}",
        ha="center", va="center", fontsize=9.2, color="#444444",
    )
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=3, frameon=False, fontsize=9)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")

    model, checkpoint = load_checkpoint(args.checkpoint, device=device)
    class_names = list(checkpoint["class_names"])
    img_size = int(checkpoint.get("img_size", IMG_SIZE))
    margin = args.margin if args.margin is not None else float(
        checkpoint.get("crop_margin", CROP_MARGIN)
    )
    _, transform = build_transforms(img_size=img_size)
    print(f"Checkpoint: {args.checkpoint} | classes: {class_names} | margin: {margin}")

    split_map = load_split_map(args.manifest)
    entries = discover_videos(args.dmd_dir, split_map)
    if args.limit_videos > 0:
        entries = entries[:args.limit_videos]
    if args.only_participants:
        wanted = {value.strip() for value in args.only_participants.split(",") if value.strip()}
        entries = [entry for entry in entries if str(entry["participant"]) in wanted]
        if not entries:
            raise SystemExit(f"No videos for participants: {sorted(wanted)}")
        print(f"Participant filter: {sorted(wanted)} ({len(entries)} video(s))")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.frames_dir is not None:
        args.frames_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.out_tag}" if args.out_tag else ""
    csv_path = output_dir / f"benchmark_per_video{suffix}.csv"
    json_path = output_dir / f"benchmark_per_video{suffix}.json"
    png_path = output_dir / f"benchmark_per_video{suffix}_accuracy.png"

    previous: Dict[str, Dict[str, object]] = {}
    if args.resume and not args.force and csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                previous[row["key"]] = row
        print(f"Resume: {len(previous)} video(s) already scored in {csv_path.name}")

    locator = None if args.no_face_crop else FaceLocator(margin=margin)
    if locator is not None:
        print(f"Face detector: {locator.backend}")
    if args.dual_crop and locator is None:
        raise SystemExit("--dual-crop requires face detection (drop --no-face-crop).")

    mouth_model = mouth_transform = None
    mouth_yawn_index = 1
    eye_model = eye_transform = None
    eye_closed_index = 0
    distraction_eye_model = distraction_mouth_model = None
    distraction_eye_transform = distraction_mouth_transform = None
    distraction_eye_index = 1
    distraction_mouth_index = 1
    distraction_weight = args.distraction_weight
    distraction_threshold = args.distraction_threshold
    if args.dual_crop:
        mouth_model, mouth_checkpoint = load_checkpoint(args.mouth_checkpoint, device=device)
        mouth_names = list(mouth_checkpoint["class_names"])
        mouth_yawn_index = mouth_names.index("yawn") if "yawn" in mouth_names else 1
        _, mouth_transform = build_transforms(
            img_size=int(mouth_checkpoint.get("img_size", IMG_SIZE))
        )
        eye_model, eye_checkpoint = load_checkpoint(args.eye_checkpoint, device=device)
        eye_names = list(eye_checkpoint["class_names"])
        eye_closed_index = eye_names.index("closed") if "closed" in eye_names else 0
        _, eye_transform = build_transforms(
            img_size=int(eye_checkpoint.get("img_size", IMG_SIZE))
        )
        print(f"Mouth head: {args.mouth_checkpoint} | classes: {mouth_names} | "
              f"threshold {args.mouth_threshold}")
        print(f"Eye head:   {args.eye_checkpoint} | classes: {eye_names} | "
              f"threshold {args.eye_threshold}, {args.drowsy_seconds}s")

        if not args.no_distraction_branch:
            if (
                args.distraction_eye_checkpoint.is_file()
                and args.distraction_mouth_checkpoint.is_file()
            ):
                distraction_eye_model, dist_eye_checkpoint = load_checkpoint(
                    args.distraction_eye_checkpoint, device=device
                )
                distraction_mouth_model, dist_mouth_checkpoint = load_checkpoint(
                    args.distraction_mouth_checkpoint, device=device
                )
                dist_eye_names = list(dist_eye_checkpoint["class_names"])
                dist_mouth_names = list(dist_mouth_checkpoint["class_names"])
                distraction_eye_index = (
                    dist_eye_names.index("distracted")
                    if "distracted" in dist_eye_names else 1
                )
                distraction_mouth_index = (
                    dist_mouth_names.index("distracted")
                    if "distracted" in dist_mouth_names else 1
                )
                _, distraction_eye_transform = build_transforms(
                    img_size=int(dist_eye_checkpoint.get("img_size", IMG_SIZE))
                )
                _, distraction_mouth_transform = build_transforms(
                    img_size=int(dist_mouth_checkpoint.get("img_size", IMG_SIZE))
                )
                if args.distraction_fusion is not None and args.distraction_fusion.is_file():
                    fusion = json.loads(
                        args.distraction_fusion.read_text(encoding="utf-8")
                    )
                    distraction_weight = float(
                        fusion.get("weight_eye", distraction_weight)
                    )
                    distraction_threshold = float(
                        fusion.get("threshold", distraction_threshold)
                    )
                print(
                    f"Distraction head: eye={args.distraction_eye_checkpoint} "
                    f"mouth={args.distraction_mouth_checkpoint} | "
                    f"w_eye={distraction_weight:.2f}, "
                    f"threshold={distraction_threshold:.2f}"
                )
            else:
                print(
                    "WARNING: integrated distraction checkpoints missing; "
                    "falling back to the 4-class `distracted` class."
                )

    metadata: Dict[str, object] = {
        "checkpoint": str(args.checkpoint),
        "model_name": checkpoint.get("model_name"),
        "class_names": class_names,
        "img_size": img_size,
        "crop_margin": margin,
        "smooth_window": args.smooth_window,
        "stride": args.stride,
        "detect_size": args.detect_size,
        "face_crop": locator is not None,
        "dmd_dir": str(args.dmd_dir),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "scoring": "DMD OpenLABEL mapping identical to prepare_data.iter_dmd; "
                   "blinks ignored; distracted predictions count as errors",
        "variant": "dual-crop" if args.dual_crop else "face-only",
        "mouth_checkpoint": str(args.mouth_checkpoint) if args.dual_crop else None,
        "eye_checkpoint": str(args.eye_checkpoint) if args.dual_crop else None,
        "mouth_threshold": args.mouth_threshold if args.dual_crop else None,
        "eye_threshold": args.eye_threshold if args.dual_crop else None,
        "drowsy_seconds": args.drowsy_seconds if args.dual_crop else None,
        "distraction_variant": (
            "dmd_eye_mouth_late_fusion"
            if distraction_eye_model is not None and distraction_mouth_model is not None
            else "4class_fallback"
        ),
        "distraction_eye_checkpoint": (
            str(args.distraction_eye_checkpoint)
            if distraction_eye_model is not None else None
        ),
        "distraction_mouth_checkpoint": (
            str(args.distraction_mouth_checkpoint)
            if distraction_mouth_model is not None else None
        ),
        "distraction_weight_eye": distraction_weight,
        "distraction_threshold": distraction_threshold,
    }

    results: List[Dict[str, object]] = []
    try:
        for position, entry in enumerate(entries, start=1):
            print(f"\n[{position}/{len(entries)}] {entry['label']} ({entry['split']}) "
                  f"- {Path(str(entry['video'])).name}", flush=True)
            result = benchmark_video(
                entry=entry,
                model=model,
                class_names=class_names,
                transform=transform,
                locator=locator,
                device=device,
                stride=args.stride,
                smooth_window=args.smooth_window,
                detect_size=args.detect_size,
                max_frames=args.max_frames,
                dual_crop=args.dual_crop,
                mouth_model=mouth_model,
                mouth_transform=mouth_transform,
                mouth_yawn_index=mouth_yawn_index,
                eye_model=eye_model,
                eye_transform=eye_transform,
                eye_closed_index=eye_closed_index,
                mouth_threshold=args.mouth_threshold,
                eye_threshold=args.eye_threshold,
                drowsy_seconds=args.drowsy_seconds,
                frames_csv=(
                    args.frames_dir
                    / f"{str(entry['label']).replace(' ', '_').replace('#', 's')}.csv"
                    if args.frames_dir is not None
                    else None
                ),
                distraction_eye_model=distraction_eye_model,
                distraction_mouth_model=distraction_mouth_model,
                distraction_eye_transform=distraction_eye_transform,
                distraction_mouth_transform=distraction_mouth_transform,
                distraction_eye_index=distraction_eye_index,
                distraction_mouth_index=distraction_mouth_index,
                distraction_weight=distraction_weight,
                distraction_threshold=distraction_threshold,
            )
            print(
                f"    accuracy {result['accuracy']:.4f} | macro-F1 {result['macro_f1']:.4f} "
                f"| scored {result['frames_scored']} frames "
                f"(no face: {result['no_face_frames']})",
                flush=True,
            )
            results.append(result)

            # Checkpoint the CSV/JSON after every video so a long run is resumable.
            tmp_metadata = dict(metadata, updated_at=datetime.now().isoformat(timespec="seconds"))
            write_outputs(results, output_dir, tmp_metadata, tag=args.out_tag)
    finally:
        if locator is not None:
            locator.close()

    metadata["finished_at"] = datetime.now().isoformat(timespec="seconds")
    metadata["aggregate"] = aggregate(results)
    csv_path, json_path, png_path = write_outputs(
        results, output_dir, metadata, tag=args.out_tag
    )

    summary = metadata["aggregate"]
    print("\nPer-video benchmark")
    for row in sorted(results, key=lambda item: str(item["label"])):
        print(f"  {row['label']:<14} {row['split']:<5} "
              f"accuracy={row['accuracy']:.3f}  macro-F1={row['macro_f1']:.3f}  "
              f"frames={row['frames_scored']}")
    for split in ("train", "val", "test"):
        if split in summary:
            print(f"  {split:<5} mean accuracy {summary[split]['accuracy_mean']:.3f}  "
                  f"mean macro-F1 {summary[split]['macro_f1_mean']:.3f}")
    if "overall" in summary:
        print(f"  overall frame-weighted accuracy {summary['overall']['accuracy_weighted']:.3f}")

    print(f"\nCSV:   {csv_path}")
    print(f"JSON:  {json_path}")
    print(f"Graph: {png_path}")


if __name__ == "__main__":
    main()
