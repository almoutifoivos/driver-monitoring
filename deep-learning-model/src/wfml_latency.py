"""Latency benchmark for the WF-ML and retrained V2 pipelines (CPU/GPU)."""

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
from wfml_config import (
    CHECKPOINT_DIR,
    MODEL_NAME,
    PROJECT_ROOT,
    RESULTS_DIR,
)
from wfml_data import letterbox_rgb, load_manifest, to_tensor
from wfml_model import load_binary_head_checkpoint, load_head_checkpoint
from utils import describe_device, get_device


def measure(function: Callable[[], None], warmup: int = 5, repeats: int = 50) -> dict:
    for _ in range(warmup):
        function()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    times = np.asarray(times, dtype=np.float64)
    return {
        "mean_ms": float(times.mean() * 1000.0),
        "p50_ms": float(np.percentile(times, 50) * 1000.0),
        "p95_ms": float(np.percentile(times, 95) * 1000.0),
        "fps": float(1.0 / max(times.mean(), 1e-9)),
        "repeats": repeats,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark WF-ML and V2 latency.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--v2-fold", type=int, default=1)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "latency.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    rows = load_manifest()
    candidates = [row for row in rows if row["v2_valid"] == 1 and row["face_path"]]
    if not candidates:
        raise SystemExit("No primary rows with face/eye/mouth crops")
    step = max(1, len(candidates) // args.samples)
    sample = candidates[::step][:args.samples]

    hardware = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "device": str(device),
        "device_description": describe_device(device),
        "samples": len(sample),
    }
    print(f"Device: {describe_device(device)} | samples: {len(sample)}")

    wfml_checkpoint = CHECKPOINT_DIR / "wfml_final" / "best.pt"
    if not wfml_checkpoint.is_file():
        wfml_checkpoint = CHECKPOINT_DIR / "wfml" / "fold_1.pt"
    head, checkpoint = load_head_checkpoint(wfml_checkpoint, device)
    backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0).to(device)
    backbone.eval()
    image_size = int(checkpoint.get("img_size", 448))

    wfml_results = {}
    for name, indices in (
        ("stride1", list(range(len(sample)))),
        ("stride3", list(range(0, len(sample), 3))),
    ):
        preprocess_times = []
        backbone_times = []
        head_times = []
        for index in indices:
            path = PROJECT_ROOT / sample[index]["path"]
            start = time.perf_counter()
            image = cv2.imread(str(path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = letterbox_rgb(image, image_size)
            tensor = to_tensor(image).unsqueeze(0).to(device)
            preprocess_times.append(time.perf_counter() - start)

            with torch.inference_mode():
                start = time.perf_counter()
                features = backbone(tensor)
                backbone_times.append(time.perf_counter() - start)
                start = time.perf_counter()
                _ = head(features)
                head_times.append(time.perf_counter() - start)

        total = np.asarray(preprocess_times) + np.asarray(backbone_times) + np.asarray(head_times)
        wfml_results[name] = {
            "preprocess_ms_p50": float(np.percentile(preprocess_times, 50) * 1000),
            "backbone_ms_p50": float(np.percentile(backbone_times, 50) * 1000),
            "head_ms_p50": float(np.percentile(head_times, 50) * 1000),
            "total_ms_p50": float(np.percentile(total, 50) * 1000),
            "total_ms_p95": float(np.percentile(total, 95) * 1000),
            "processed_fps": float(1.0 / max(total.mean(), 1e-9)),
            "video_fps": float(len(indices) / max(total.sum(), 1e-9)),
        }
    wfml_results["input_size"] = image_size
    wfml_results["checkpoint"] = str(wfml_checkpoint)

    v2_dir = CHECKPOINT_DIR / "v2" / f"fold_{args.v2_fold}"
    eye_state, _ = load_binary_head_checkpoint(v2_dir / "eye_state.pt", device)
    mouth_yawn, _ = load_binary_head_checkpoint(v2_dir / "mouth_yawn.pt", device)
    eye_dist, _ = load_binary_head_checkpoint(v2_dir / "distraction_eye.pt", device)
    mouth_dist, _ = load_binary_head_checkpoint(v2_dir / "distraction_mouth.pt", device)
    v2_backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0).to(device)
    v2_backbone.eval()
    locator = FaceLocator(margin=0.35)
    eye_size = 224
    mouth_size = 224

    v2_results = {}
    for name, indices in (
        ("stride1", list(range(len(sample)))),
        ("stride3", list(range(0, len(sample), 3))),
    ):
        preprocess_times = []
        backbone_times = []
        head_times = []
        for index in indices:
            path = PROJECT_ROOT / sample[index]["path"]
            start = time.perf_counter()
            frame = cv2.imread(str(path))
            box = locator.largest_face(frame)
            landmarks = locator.last_landmarks
            eye = eye_region(frame, landmarks) if landmarks else None
            mouth = mouth_region(frame, landmarks) if landmarks else None
            if eye is None or mouth is None:
                continue
            eye = cv2.resize(eye, (eye_size, eye_size), interpolation=cv2.INTER_AREA)
            mouth = cv2.resize(mouth, (mouth_size, mouth_size), interpolation=cv2.INTER_AREA)
            eye_tensor = to_tensor(cv2.cvtColor(eye, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
            mouth_tensor = to_tensor(cv2.cvtColor(mouth, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
            preprocess_times.append(time.perf_counter() - start)

            with torch.inference_mode():
                start = time.perf_counter()
                eye_features = v2_backbone(eye_tensor)
                mouth_features = v2_backbone(mouth_tensor)
                backbone_times.append(time.perf_counter() - start)
                start = time.perf_counter()
                _ = eye_state(eye_features)
                _ = mouth_yawn(mouth_features)
                _ = eye_dist(eye_features)
                _ = mouth_dist(mouth_features)
                head_times.append(time.perf_counter() - start)

        total = np.asarray(preprocess_times) + np.asarray(backbone_times) + np.asarray(head_times)
        v2_results[name] = {
            "preprocess_ms_p50": float(np.percentile(preprocess_times, 50) * 1000),
            "backbone_ms_p50": float(np.percentile(backbone_times, 50) * 1000),
            "heads_ms_p50": float(np.percentile(head_times, 50) * 1000),
            "total_ms_p50": float(np.percentile(total, 50) * 1000),
            "total_ms_p95": float(np.percentile(total, 95) * 1000),
            "processed_fps": float(1.0 / max(total.mean(), 1e-9)),
            "video_fps": float(len(indices) / max(total.sum(), 1e-9)),
        }
    locator.close()
    v2_results["input_size"] = 224
    v2_results["checkpoint_dir"] = str(v2_dir)
    v2_results["notes"] = (
        "One shared backbone, two crop passes (eye and mouth) plus four heads. "
        "The deployment benchmark now loads the merged single-backbone checkpoint "
        "instead of four full models."
    )

    payload = {"hardware": hardware, "wfml": wfml_results, "v2": v2_results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"\nLatency -> {args.output}")


if __name__ == "__main__":
    main()
