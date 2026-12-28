"""End-to-end EAR/MAR benchmark on the same decoded video as wfml_realtime.py.

Measures the MediaPipe FaceLandmarker + EAR/MAR/head-pose path with video
decode included, so the number is comparable to the CNN real-time runs.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

THESIS_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(THESIS_ROOT / "src"))

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from config import LEFT_EYE, MODEL_PATH, MOUTH, RIGHT_EYE
from metrics import (
    calculate_ear,
    calculate_mar,
    get_eye_coordinates,
    get_head_pose,
    get_mouth_coordinates,
)

RESULTS_DIR = THESIS_ROOT / "deep-learning-model" / "experiments" / "whole_frame_multilabel" / "results"
DEFAULT_VIDEO = (
    THESIS_ROOT
    / "deep-learning-model"
    / "raw"
    / "dmd"
    / "dmd"
    / "gB"
    / "9"
    / "s5"
    / "gB_9_s5_2019-03-07T16;31;48+01;00_rgb_face.mp4"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--start", type=int, default=1800)
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "realtime_ear_mar.json")
    return parser.parse_args()


def stats(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(array)),
        "mean_ms": float(array.mean()),
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
        "max_ms": float(array.max()),
    }


def main() -> None:
    args = parse_args()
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
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 29.76)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.set(cv2.CAP_PROP_POS_FRAMES, args.start)

    def process(frame: np.ndarray, frame_index: int) -> None:
        timestamp_ms = int((frame_index / source_fps) * 1000)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect_for_video(mp_image, timestamp_ms)
        if not result.face_landmarks:
            return
        landmarks = result.face_landmarks[0]
        calculate_ear(get_eye_coordinates(landmarks, LEFT_EYE))
        calculate_ear(get_eye_coordinates(landmarks, RIGHT_EYE))
        calculate_mar(get_mouth_coordinates(landmarks, MOUTH))
        try:
            get_head_pose(landmarks, width, height)
        except Exception:
            pass

    for offset in range(args.warmup):
        ok, frame = capture.read()
        if not ok:
            break
        process(frame, args.start + offset)

    total_ms: list[float] = []
    decode_ms: list[float] = []
    process_ms: list[float] = []
    wall_start = time.perf_counter()
    for offset in range(args.frames):
        read_start = time.perf_counter()
        ok, frame = capture.read()
        read_end = time.perf_counter()
        if not ok:
            break
        process(frame, args.start + args.warmup + offset)
        end = time.perf_counter()
        decode_ms.append((read_end - read_start) * 1000.0)
        process_ms.append((end - read_end) * 1000.0)
        total_ms.append((end - read_start) * 1000.0)
    wall_s = time.perf_counter() - wall_start
    capture.release()
    detector.close()

    budget_ms = 1000.0 / source_fps
    result = {
        "method": "ear_mar",
        "frames": len(total_ms),
        "source_fps": source_fps,
        "budget_ms": budget_ms,
        "total": stats(total_ms),
        "decode": stats(decode_ms),
        "model": stats(process_ms),
        "wall_s": wall_s,
        "achieved_fps": len(total_ms) / wall_s if wall_s > 0 else 0.0,
        "real_time_factor": (len(total_ms) / wall_s / source_fps) if wall_s > 0 else float("nan"),
        "p50_within_budget": stats(total_ms)["p50_ms"] <= budget_ms,
        "p95_within_budget": stats(total_ms)["p95_ms"] <= budget_ms,
        "mean_within_budget": stats(total_ms)["mean_ms"] <= budget_ms,
        "setup_ms": setup_ms,
    }
    payload = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "mediapipe": mp.__version__,
            "device": "cpu",
        },
        "video": str(args.video),
        "start": args.start,
        "frames_requested": args.frames,
        "warmup": args.warmup,
        "results": {"ear_mar": result},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nEAR/MAR realtime -> {args.output}")


if __name__ == "__main__":
    main()
