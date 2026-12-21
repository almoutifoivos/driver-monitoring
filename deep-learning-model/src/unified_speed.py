"""CPU speed of the deployed merged CNN on decoded DMD video.

Times the same per-sample path as ``drowsiness_realtime_predict.py``: decode,
face detection and crops, then one shared backbone pass over the face, eye and
mouth crops with the drowsiness, yawning and distraction heads.

Writes ``results/unified_speed.json``, read by ``benchmark_dmd_full.py``.

Run from deep-learning-model::

    ..\\venv-dl\\Scripts\\python.exe src\\unified_speed.py
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from drowsiness_realtime_predict import load_models, probabilities
from face import FaceLocator
from wfml_config import PROJECT_ROOT, RESULTS_DIR

DEFAULT_VIDEO = (
    PROJECT_ROOT / "raw" / "dmd" / "dmd" / "gB" / "9" / "s5"
    / "gB_9_s5_2019-03-07T16;31;48+01;00_rgb_face.mp4"
)
OUTPUT = RESULTS_DIR / "unified_speed.json"


class TimedModel:
    """Call the model unchanged and keep the duration of each call."""

    def __init__(self, model) -> None:
        self.model = model
        self.ms: list[float] = []

    def __call__(self, **crops):
        start = time.perf_counter()
        output = self.model(**crops)
        self.ms.append((time.perf_counter() - start) * 1000.0)
        return output


def summary(values: list[float]) -> dict:
    data = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(data)),
        "mean_ms": float(data.mean()),
        "p50_ms": float(np.percentile(data, 50)),
        "p95_ms": float(np.percentile(data, 95)),
        "max_ms": float(data.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--start", type=int, default=1800)
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    model = TimedModel(load_models(args.fold, device))
    locator = FaceLocator(margin=0.35)
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.set(cv2.CAP_PROP_POS_FRAMES, args.start)

    decode, detect, total = [], [], []
    for index in range(args.warmup + args.frames):
        if index == args.warmup:
            model.ms.clear()
        start = time.perf_counter()
        ok, frame = capture.read()
        if not ok:
            break
        decoded = time.perf_counter()
        calls = len(model.ms)
        result = probabilities(model, frame, locator, device)
        end = time.perf_counter()
        if index < args.warmup:
            continue
        if np.isnan(result[0]) or len(model.ms) != calls + 1:
            continue  # no face: the CNN did not run on this frame
        decode.append((decoded - start) * 1000.0)
        detect.append((end - decoded) * 1000.0 - model.ms[-1])
        total.append((end - start) * 1000.0)
    capture.release()
    locator.close()
    if not total:
        raise SystemExit("no frame with a face was measured")

    document = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "torch": torch.__version__,
            "torch_threads": args.threads,
            "device": "cpu",
        },
        "model": "merged CNN (shared backbone; drowsiness, yawning and distraction heads)",
        "video": args.video.name,
        "start_frame": args.start,
        "frames_requested": args.frames,
        "source_fps": source_fps,
        "decode": summary(decode),
        "detect_and_crop": summary(detect),
        "model_forward": summary(model.ms),
        "total": summary(total),
        "achieved_fps": 1000.0 / float(np.mean(total)),
    }
    args.output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    main()
