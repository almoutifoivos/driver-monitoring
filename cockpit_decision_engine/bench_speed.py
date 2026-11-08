"""Measure per-frame speed and resource footprint for CNN and EAR/MAR.

Run with the computer-vision environment (one method per process to avoid
module-name collisions between the two ``config`` packages)::

    venv-dl\\Scripts\\python.exe cockpit_decision_engine\\bench_speed.py --method cnn
    venv-dl\\Scripts\\python.exe cockpit_decision_engine\\bench_speed.py --method rule

Video decoding is performed outside the timer, so the reported per-frame cost
is model/detector compute, not disk I/O.  The same 300 frames and the same
1280x720 source video are used for both methods.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import psutil

THESIS_ROOT = Path(__file__).resolve().parents[1]
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
OUTPUT = THESIS_ROOT / "outputs" / "cockpit_decision_engine"
VIDEO = (
    DEEP_ROOT
    / "raw"
    / "dmd"
    / "dmd"
    / "gB"
    / "9"
    / "s5"
    / "gB_9_s5_2019-03-07T16;31;48+01;00_rgb_face.mp4"
)
DEFAULT_START = 1800
DEFAULT_FRAMES = 300
WARMUP = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["cnn", "rule"], required=True)
    parser.add_argument("--video", type=Path, default=VIDEO)
    parser.add_argument("--start", type=int, default=DEFAULT_START)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def _stats(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "mean_ms": round(sum(ordered) / len(ordered), 3),
        "median_ms": round(ordered[len(ordered) // 2], 3),
        "p95_ms": round(ordered[int(0.95 * (len(ordered) - 1))], 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
    }


def _read_frame(capture, frame_index: int):
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    return frame if ok else None


def bench_cnn(args: argparse.Namespace) -> dict:
    sys.path.insert(0, str(DEEP_ROOT / "src"))
    import numpy as np
    import torch
    from config import CROP_MARGIN, FACE_LANDMARKER_PATH, FACE_YUNET_PATH
    from data import build_transforms
    from demo_video import eye_crop
    from face import FaceLocator
    from model import load_checkpoint
    from predict import face_region, to_pil_rgb

    process = psutil.Process()
    device = torch.device("cpu")
    setup_start = time.perf_counter()
    model, checkpoint = load_checkpoint(DEEP_ROOT / "checkpoints" / "best.pt", device=device)
    class_names = list(checkpoint["class_names"])
    img_size = int(checkpoint.get("img_size", 224))
    margin = float(checkpoint.get("crop_margin", CROP_MARGIN))
    _, transform = build_transforms(img_size=img_size)
    eye_model, eye_checkpoint = load_checkpoint(
        DEEP_ROOT / "checkpoints" / "eyes" / "best.pt", device=device
    )
    eye_names = list(eye_checkpoint["class_names"])
    eye_closed_index = eye_names.index("closed") if "closed" in eye_names else 0
    _, eye_transform = build_transforms(img_size=int(eye_checkpoint.get("img_size", 224)))
    locator = FaceLocator(margin=margin)
    setup_ms = (time.perf_counter() - setup_start) * 1000.0

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {args.video}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    detect_size = 960

    def process_frame(frame):
        detect_frame = frame
        detect_scale = 1.0
        if detect_size and width > detect_size:
            detect_scale = detect_size / float(width)
            detect_frame = cv2.resize(
                frame,
                (int(width * detect_scale), int(height * detect_scale)),
                interpolation=cv2.INTER_AREA,
            )
        box = locator.largest_face(detect_frame)
        if box is not None and detect_scale != 1.0:
            box = tuple(int(value / detect_scale) for value in box)
        if box is None:
            return
        region = face_region(frame, box)
        tensor = transform(to_pil_rgb(region)).unsqueeze(0).to(device)
        with torch.no_grad():
            torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
        landmarks = locator.last_landmarks
        if landmarks:
            eye = eye_crop(frame, landmarks)
            if eye is not None:
                eye_tensor = eye_transform(to_pil_rgb(eye)).unsqueeze(0).to(device)
                with torch.no_grad():
                    torch.softmax(eye_model(eye_tensor), dim=1)[0].cpu().numpy()

    # Warm-up outside the timed set.
    for index in range(max(0, args.start - WARMUP), args.start):
        frame = _read_frame(capture, index)
        if frame is not None:
            process_frame(frame)

    latencies: list[float] = []
    rss_values: list[float] = []
    cpu_s = 0.0
    wall_start = time.perf_counter()
    for offset in range(args.frames):
        frame = _read_frame(capture, args.start + offset)
        if frame is None:
            break
        cpu_started = time.process_time()
        started = time.perf_counter()
        process_frame(frame)
        cpu_s += time.process_time() - cpu_started
        latencies.append((time.perf_counter() - started) * 1000.0)
        if offset % 50 == 0:
            rss_values.append(process.memory_info().rss / (1024 * 1024))
    wall_s = time.perf_counter() - wall_start
    capture.release()
    locator.close()

    model_size_mb = (
        (DEEP_ROOT / "checkpoints" / "best.pt").stat().st_size
        + (DEEP_ROOT / "checkpoints" / "eyes" / "best.pt").stat().st_size
        + FACE_LANDMARKER_PATH.stat().st_size
        + FACE_YUNET_PATH.stat().st_size
    ) / (1024 * 1024)
    return {
        "method": "cnn",
        "device": "cpu",
        "frames": len(latencies),
        "start_frame": args.start,
        "setup_ms": round(setup_ms, 2),
        "per_frame": _stats(latencies),
        "fps": round(len(latencies) / wall_s, 2) if wall_s else 0.0,
        "wall_s": round(wall_s, 3),
        "cpu_time_s": round(cpu_s, 3),
        "cpu_ms_per_frame": round(1000.0 * cpu_s / max(len(latencies), 1), 3),
        "peak_rss_mb": round(max(rss_values) if rss_values else 0.0, 1),
        "model_size_mb": round(model_size_mb, 1),
        "notes": "FaceLocator + MobileNetV4 + eye checkpoint; CPU; video decode excluded.",
    }


def bench_rule(args: argparse.Namespace) -> dict:
    sys.path.insert(0, str(THESIS_ROOT / "src"))
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    from config import LEFT_EYE, MODEL_PATH, MOUTH, POSE_INDICES, RIGHT_EYE
    from metrics import calculate_ear, calculate_mar, get_eye_coordinates, get_head_pose, get_mouth_coordinates

    process = psutil.Process()
    setup_start = time.perf_counter()
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(THESIS_ROOT / MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    setup_ms = (time.perf_counter() - setup_start) * 1000.0

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {args.video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 29.76
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def process_frame(frame, frame_index: int):
        timestamp_ms = int((frame_index / fps) * 1000)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect_for_video(mp_image, timestamp_ms)
        if not result.face_landmarks:
            return
        landmarks = result.face_landmarks[0]
        left = calculate_ear(get_eye_coordinates(landmarks, LEFT_EYE))
        right = calculate_ear(get_eye_coordinates(landmarks, RIGHT_EYE))
        calculate_mar(get_mouth_coordinates(landmarks, MOUTH))
        try:
            get_head_pose(landmarks, width, height)
        except Exception:
            pass

    for index in range(max(0, args.start - WARMUP), args.start):
        frame = _read_frame(capture, index)
        if frame is not None:
            process_frame(frame, index)

    latencies: list[float] = []
    rss_values: list[float] = []
    cpu_s = 0.0
    wall_start = time.perf_counter()
    for offset in range(args.frames):
        frame = _read_frame(capture, args.start + offset)
        if frame is None:
            break
        cpu_started = time.process_time()
        started = time.perf_counter()
        process_frame(frame, args.start + offset)
        cpu_s += time.process_time() - cpu_started
        latencies.append((time.perf_counter() - started) * 1000.0)
        if offset % 50 == 0:
            rss_values.append(process.memory_info().rss / (1024 * 1024))
    wall_s = time.perf_counter() - wall_start
    capture.release()
    detector.close()

    model_size_mb = (THESIS_ROOT / MODEL_PATH).stat().st_size / (1024 * 1024)
    return {
        "method": "rule",
        "device": "cpu",
        "frames": len(latencies),
        "start_frame": args.start,
        "setup_ms": round(setup_ms, 2),
        "per_frame": _stats(latencies),
        "fps": round(len(latencies) / wall_s, 2) if wall_s else 0.0,
        "wall_s": round(wall_s, 3),
        "cpu_time_s": round(cpu_s, 3),
        "cpu_ms_per_frame": round(1000.0 * cpu_s / max(len(latencies), 1), 3),
        "peak_rss_mb": round(max(rss_values) if rss_values else 0.0, 1),
        "model_size_mb": round(model_size_mb, 1),
        "notes": "MediaPipe FaceLandmarker + EAR/MAR/head pose; CPU; video decode excluded.",
    }


def main() -> None:
    args = parse_args()
    payload = bench_cnn(args) if args.method == "cnn" else bench_rule(args)
    out = args.out or (OUTPUT / f"bench_{args.method}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"JSON: {out}")


if __name__ == "__main__":
    main()
