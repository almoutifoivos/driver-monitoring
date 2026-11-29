"""Benchmark the full four-head integrated CNN on CPU.

Unlike ``bench_speed.py --method cnn``, which measures the legacy face-state +
eye-state path, this script loads every checkpoint used by the integrated
pipeline: eye state, mouth yawn, DMD distraction eye and DMD distraction
mouth.  The face-state head is disabled.  It reports peak RSS sampled
continuously during setup and inference,
wall-clock throughput, process CPU time and setup time.

The same 900 source frames (300 processed at stride 3) are used for every run.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import psutil
import torch

THESIS_ROOT = Path(__file__).resolve().parents[1]
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
sys.path.insert(0, str(DEEP_ROOT / "src"))

from benchmark_videos import benchmark_video  # noqa: E402
from config import CROP_MARGIN, IMG_SIZE  # noqa: E402
from data import build_transforms  # noqa: E402
from face import FaceLocator  # noqa: E402
from model import load_checkpoint  # noqa: E402
from utils import get_device  # noqa: E402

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
ANNOTATION = (
    DEEP_ROOT
    / "raw"
    / "dmd"
    / "dmd"
    / "gB"
    / "9"
    / "s5"
    / "gB_9_s5_2019-03-07T16;31;48+01;00_rgb_ann_drowsiness.json"
)
FUSION = (
    DEEP_ROOT
    / "outputs"
    / "gaze_distraction_integrated"
    / "test_gB9_gE29"
    / "fusion.json"
)
OUT = THESIS_ROOT / "outputs" / "cockpit_decision_engine" / "bench_cnn_integrated.json"

START_FRAME = 1800
SOURCE_FRAMES = 900
STRIDE = 3
SMOOTH_WINDOW = 0.5
DETECT_SIZE = 960


class RssSampler:
    def __init__(self, interval_s: float = 0.02) -> None:
        self.process = psutil.Process()
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.peak_mb = self.process.memory_info().rss / (1024 * 1024)

    def _run(self) -> None:
        while not self._stop.is_set():
            rss = self.process.memory_info().rss / (1024 * 1024)
            if rss > self.peak_mb:
                self.peak_mb = rss
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


def artifact_mb() -> float:
    paths = [
        DEEP_ROOT / "checkpoints" / "eyes_clean" / "best.pt",
        DEEP_ROOT / "checkpoints" / "mouth" / "best.pt",
        DEEP_ROOT / "checkpoints" / "integrated_gaze" / "gaze_eye" / "best.pt",
        DEEP_ROOT / "checkpoints" / "integrated_gaze" / "gaze_mouth" / "best.pt",
        THESIS_ROOT / "models" / "face_landmarker.task",
        THESIS_ROOT / "models" / "face_detection_yunet_2023mar.onnx",
    ]
    return sum(path.stat().st_size for path in paths if path.is_file()) / 1_000_000.0


def main() -> None:
    device = get_device("cpu")
    fusion = json.loads(FUSION.read_text(encoding="utf-8"))
    weight = float(fusion["weight_eye"])
    threshold = float(fusion["threshold"])

    sampler = RssSampler()
    baseline_mb = sampler.peak_mb
    sampler.start()

    setup_started = time.perf_counter()
    margin = CROP_MARGIN

    mouth_model, mouth_checkpoint = load_checkpoint(
        DEEP_ROOT / "checkpoints" / "mouth" / "best.pt", device=device
    )
    mouth_names = list(mouth_checkpoint["class_names"])
    mouth_yawn_index = mouth_names.index("yawn") if "yawn" in mouth_names else 1
    _, mouth_transform = build_transforms(
        img_size=int(mouth_checkpoint.get("img_size", IMG_SIZE))
    )

    eye_model, eye_checkpoint = load_checkpoint(
        DEEP_ROOT / "checkpoints" / "eyes_clean" / "best.pt", device=device
    )
    eye_names = list(eye_checkpoint["class_names"])
    eye_closed_index = eye_names.index("closed") if "closed" in eye_names else 0
    _, eye_transform = build_transforms(
        img_size=int(eye_checkpoint.get("img_size", IMG_SIZE))
    )

    dist_eye_model, dist_eye_checkpoint = load_checkpoint(
        DEEP_ROOT / "checkpoints" / "integrated_gaze" / "gaze_eye" / "best.pt",
        device=device,
    )
    dist_eye_names = list(dist_eye_checkpoint["class_names"])
    dist_eye_index = (
        dist_eye_names.index("distracted") if "distracted" in dist_eye_names else 1
    )
    _, dist_eye_transform = build_transforms(
        img_size=int(dist_eye_checkpoint.get("img_size", IMG_SIZE))
    )

    dist_mouth_model, dist_mouth_checkpoint = load_checkpoint(
        DEEP_ROOT / "checkpoints" / "integrated_gaze" / "gaze_mouth" / "best.pt",
        device=device,
    )
    dist_mouth_names = list(dist_mouth_checkpoint["class_names"])
    dist_mouth_index = (
        dist_mouth_names.index("distracted")
        if "distracted" in dist_mouth_names
        else 1
    )
    _, dist_mouth_transform = build_transforms(
        img_size=int(dist_mouth_checkpoint.get("img_size", IMG_SIZE))
    )

    locator = FaceLocator(margin=margin)
    setup_ms = (time.perf_counter() - setup_started) * 1000.0

    entry = {
        "key": "gB/9/s5/bench_integrated",
        "label": "gB_9",
        "participant": "gB_9",
        "split": "test",
        "date": "",
        "video": VIDEO,
        "annotation": ANNOTATION,
    }

    cpu_started = time.process_time()
    result = benchmark_video(
        entry,
        None,
        [],
        None,
        locator,
        device,
        stride=STRIDE,
        smooth_window=SMOOTH_WINDOW,
        detect_size=DETECT_SIZE,
        max_frames=SOURCE_FRAMES,
        start_frame=START_FRAME,
        dual_crop=True,
        mouth_model=mouth_model,
        mouth_transform=mouth_transform,
        mouth_yawn_index=mouth_yawn_index,
        eye_model=eye_model,
        eye_transform=eye_transform,
        eye_closed_index=eye_closed_index,
        mouth_threshold=0.5,
        eye_threshold=0.3,
        drowsy_seconds=0.5,
        distraction_eye_model=dist_eye_model,
        distraction_mouth_model=dist_mouth_model,
        distraction_eye_transform=dist_eye_transform,
        distraction_mouth_transform=dist_mouth_transform,
        distraction_eye_index=dist_eye_index,
        distraction_mouth_index=dist_mouth_index,
        distraction_weight=weight,
        distraction_threshold=threshold,
    )
    cpu_s = time.process_time() - cpu_started
    sampler.stop()
    locator.close()

    processed = int(result["frames_processed"])
    wall_s = float(result["duration_s"]) if result["duration_s"] else 0.0
    fps = processed / wall_s if wall_s else 0.0
    payload = {
        "method": "cnn_integrated",
        "device": "cpu",
        "stride": STRIDE,
        "frames_processed": processed,
        "source_frames": SOURCE_FRAMES,
        "start_frame": START_FRAME,
        "setup_ms": round(setup_ms, 2),
        "wall_s": round(wall_s, 3),
        "fps": round(fps, 3),
        "latency_ms": round(1000.0 / fps, 3) if fps else 0.0,
        "cpu_time_s": round(cpu_s, 3),
        "cpu_ms_per_frame": round(1000.0 * cpu_s / max(processed, 1), 3),
        "baseline_rss_mb": round(baseline_mb, 1),
        "peak_rss_mb": round(sampler.peak_mb, 1),
        "artifact_mb": round(artifact_mb(), 2),
        "notes": (
            "Four-head integrated pipeline over two crops: eye state, mouth yawn, "
            "DMD distraction eye, DMD distraction mouth; the face-state head is disabled. "
            "CPU; video decode included in wall time; RSS sampled every 20 ms."
        ),
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"JSON: {OUT}")


if __name__ == "__main__":
    main()
