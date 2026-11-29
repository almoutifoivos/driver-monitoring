"""End-to-end real-time benchmark on a decoded 720p video.

Unlike wfml_latency.py, this reads frames sequentially from the video and
includes video decode in the measured latency. It answers the practical
question: can the pipeline keep up with the source frame rate on this CPU?

Measured per method:
  - total per-frame latency (decode + preprocessing + model)
  - decode share and model share
  - achieved fps over the measured segment
  - p50 / p95 / max
  - whether p95 stays inside the source-frame budget (1000 / video_fps)
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import timm
import torch

from face import FaceLocator
from regions import eye_region, mouth_region
from utils import describe_device, get_device
from wfml_config import CHECKPOINT_DIR, MODEL_NAME, PROJECT_ROOT, RESULTS_DIR
from wfml_data import letterbox_rgb, to_tensor
from wfml_model import load_binary_head_checkpoint, load_head_checkpoint


DEFAULT_VIDEO = (
    PROJECT_ROOT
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
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "realtime.json")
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


def build_wfml(device: torch.device) -> Callable[[np.ndarray], None]:
    checkpoint_path = CHECKPOINT_DIR / "wfml_final" / "best.pt"
    if not checkpoint_path.is_file():
        checkpoint_path = CHECKPOINT_DIR / "wfml" / "fold_1.pt"
    head, checkpoint = load_head_checkpoint(checkpoint_path, device)
    backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0).to(device)
    backbone.eval()
    image_size = int(checkpoint.get("img_size", 448))

    def process(frame: np.ndarray) -> None:
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = letterbox_rgb(image, image_size)
        tensor = to_tensor(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            _ = head(backbone(tensor))

    return process


def build_v2(device: torch.device, fold: int = 1) -> Callable[[np.ndarray], None]:
    v2_dir = CHECKPOINT_DIR / "v2" / f"fold_{fold}"
    eye_state, _ = load_binary_head_checkpoint(v2_dir / "eye_state.pt", device)
    mouth_yawn, _ = load_binary_head_checkpoint(v2_dir / "mouth_yawn.pt", device)
    eye_dist, _ = load_binary_head_checkpoint(v2_dir / "distraction_eye.pt", device)
    mouth_dist, _ = load_binary_head_checkpoint(v2_dir / "distraction_mouth.pt", device)
    backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0).to(device)
    backbone.eval()
    locator = FaceLocator(margin=0.35)

    def process(frame: np.ndarray) -> None:
        locator.largest_face(frame)
        landmarks = locator.last_landmarks
        eye = eye_region(frame, landmarks) if landmarks else None
        mouth = mouth_region(frame, landmarks) if landmarks else None
        if eye is None or mouth is None:
            return
        eye = cv2.resize(eye, (224, 224), interpolation=cv2.INTER_AREA)
        mouth = cv2.resize(mouth, (224, 224), interpolation=cv2.INTER_AREA)
        eye_tensor = to_tensor(cv2.cvtColor(eye, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
        mouth_tensor = to_tensor(cv2.cvtColor(mouth, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
        with torch.inference_mode():
            eye_features = backbone(eye_tensor)
            mouth_features = backbone(mouth_tensor)
            _ = eye_state(eye_features)
            _ = mouth_yawn(mouth_features)
            _ = eye_dist(eye_features)
            _ = mouth_dist(mouth_features)

    return process


def measure(name: str, video: Path, start: int, frames: int, warmup: int,
            process: Callable[[np.ndarray], None]) -> dict:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {video}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 29.76)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)

    for _ in range(warmup):
        ok, frame = capture.read()
        if not ok:
            break
        process(frame)

    total_ms: list[float] = []
    decode_ms: list[float] = []
    process_ms: list[float] = []
    wall_start = time.perf_counter()
    for _ in range(frames):
        read_start = time.perf_counter()
        ok, frame = capture.read()
        read_end = time.perf_counter()
        if not ok:
            break
        process(frame)
        end = time.perf_counter()
        decode_ms.append((read_end - read_start) * 1000.0)
        process_ms.append((end - read_end) * 1000.0)
        total_ms.append((end - read_start) * 1000.0)
    wall_s = time.perf_counter() - wall_start
    capture.release()

    budget_ms = 1000.0 / source_fps
    total = stats(total_ms)
    decode = stats(decode_ms)
    model = stats(process_ms)
    achieved_fps = len(total_ms) / wall_s if wall_s > 0 else 0.0
    return {
        "method": name,
        "frames": len(total_ms),
        "source_fps": source_fps,
        "budget_ms": budget_ms,
        "total": total,
        "decode": decode,
        "model": model,
        "wall_s": wall_s,
        "achieved_fps": achieved_fps,
        "real_time_factor": achieved_fps / source_fps if source_fps else float("nan"),
        "p50_within_budget": total["p50_ms"] <= budget_ms,
        "p95_within_budget": total["p95_ms"] <= budget_ms,
        "mean_within_budget": total["mean_ms"] <= budget_ms,
    }


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"Device: {describe_device(device)} | video: {args.video}")
    print(f"Measured frames: {args.frames} | start: {args.start} | warmup: {args.warmup}")

    payload = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "device": str(device),
            "device_description": describe_device(device),
        },
        "video": str(args.video),
        "start": args.start,
        "frames_requested": args.frames,
        "warmup": args.warmup,
        "results": {},
    }

    for name, builder in (("whole_frame", build_wfml), ("multi_crop", build_v2)):
        print(f"\n=== {name} ===")
        process = builder(device)
        result = measure(name, args.video, args.start, args.frames, args.warmup, process)
        payload["results"][name] = result
        print(json.dumps(result, indent=2))
        del process
        import gc
        gc.collect()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nRealtime -> {args.output}")


if __name__ == "__main__":
    main()
