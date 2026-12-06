"""Streaming drowsiness prediction with the V2 multi-crop CNN.

This applies the primary real-time protocol from ``drowsiness_realtime_eval.py``
to a video or image:

1. face -> eye/mouth crop -> frozen V2 ``eye_state`` / ``mouth_yawn`` heads;
2. trailing moving average over the last ``window_frames`` samples;
3. causal expanding per-session z-score with the fallback mean/std and warm-up
   from ``results/drowsiness_realtime/deploy_config.json``;
4. per-label thresholds from the same config;
5. optional dwell rule (N consecutive samples of the same non-alert state).

Video frames are processed every ``stride`` frames so the effective sample rate
is close to the 3 fps the checkpoints were trained on.

Example
-------
    python drowsiness_realtime_predict.py --video clip.mp4 --fold 4
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import timm
import torch

from face import FaceLocator
from regions import eye_region, mouth_region
from utils import describe_device, get_device
from wfml_config import CHECKPOINT_DIR, MODEL_NAME, PROJECT_ROOT, SAMPLE_FPS
from wfml_data import to_tensor
from wfml_model import load_binary_head_checkpoint

DEFAULT_CONFIG = (
    PROJECT_ROOT / "experiments" / "whole_frame_multilabel"
    / "results" / "drowsiness_realtime" / "deploy_config.json"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs"


class CausalZ:
    """Expanding per-session z-score with a fixed warm-up fallback."""

    def __init__(self, fallback_mean: float, fallback_std: float, warmup: int):
        self.fallback_mean = float(fallback_mean)
        self.fallback_std = max(float(fallback_std), 1e-4)
        self.warmup = max(1, int(warmup))
        self.seen = 0
        self.total = 0.0
        self.total_sq = 0.0

    def update(self, value: float) -> float:
        value = float(value)
        if self.seen >= self.warmup and self.seen >= 2:
            mean = self.total / self.seen
            variance = max(self.total_sq / self.seen - mean * mean, 0.0)
            spread = math.sqrt(variance)
            if spread < 1e-4:
                spread = self.fallback_std
            output = (value - mean) / spread
        else:
            output = (value - self.fallback_mean) / self.fallback_std
        self.total += value
        self.total_sq += value * value
        self.seen += 1
        return float(output)


class Dwell:
    """Require N consecutive samples of the same non-alert state."""

    def __init__(self, dwell: int):
        self.dwell = max(1, int(dwell))
        self.last = "alert"
        self.streak = 0

    def update(self, state: str) -> str:
        if self.dwell <= 1:
            return state
        if state != "alert" and state == self.last:
            self.streak += 1
        elif state != "alert":
            self.last = state
            self.streak = 1
        else:
            self.last = "alert"
            self.streak = 0
        return state if (state != "alert" and self.streak >= self.dwell) else "alert"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--target-fps", type=float, default=SAMPLE_FPS,
                        help="Effective processing rate; video stride is derived from it.")
    parser.add_argument("--stride", type=int, default=0,
                        help="Override the frame stride (0 = derive from target fps).")
    parser.add_argument("--dwell", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Stop after this many decoded frames (0 = all).")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def load_config(path: Path, fold: int) -> dict:
    if not path.is_file():
        raise SystemExit(f"missing deploy config: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    folds = data.get("folds", {})
    if str(fold) not in folds:
        raise SystemExit(f"fold {fold} not in {path}")
    config = dict(data)
    config.pop("folds", None)
    config.update(folds[str(fold)])
    return config


def load_models(fold: int, device: torch.device):
    folder = CHECKPOINT_DIR / "v2" / f"fold_{fold}"
    eye_head, _ = load_binary_head_checkpoint(folder / "eye_state.pt", device)
    mouth_head, _ = load_binary_head_checkpoint(folder / "mouth_yawn.pt", device)
    backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0).to(device)
    backbone.eval()
    return backbone, eye_head, mouth_head


def probabilities(backbone, eye_head, mouth_head, frame: np.ndarray,
                  locator: FaceLocator, device: torch.device) -> tuple[float, float]:
    locator.largest_face(frame)
    landmarks = locator.last_landmarks
    if landmarks is None:
        return float("nan"), float("nan")
    eye = eye_region(frame, landmarks)
    mouth = mouth_region(frame, landmarks)
    if eye is None or mouth is None:
        return float("nan"), float("nan")
    tensors = []
    for crop in (eye, mouth):
        image = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
        tensors.append(to_tensor(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device))
    with torch.inference_mode():
        eye_logits = eye_head(backbone(tensors[0]))
        mouth_logits = mouth_head(backbone(tensors[1]))
        eye_prob = torch.softmax(eye_logits, dim=1)[0, 1].item()
        mouth_prob = torch.softmax(mouth_logits, dim=1)[0, 1].item()
    return float(eye_prob), float(mouth_prob)


def derive_state(z_drowsy: float, z_yawning: float, config: dict) -> str:
    if z_yawning >= config["threshold_yawning"]:
        return "yawning"
    if z_drowsy >= config["threshold_drowsy"]:
        return "drowsy"
    return "alert"


def run(args, config: dict, backbone, eye_head, mouth_head,
        device: torch.device) -> None:
    locator = FaceLocator(margin=0.35)
    window = max(1, int(config.get("window_frames", 2)))
    warmup = max(1, int(config.get("warmup_frames", 30)))

    buffers = {"drowsy": deque(maxlen=window), "yawning": deque(maxlen=window)}
    zs = {
        "drowsy": CausalZ(config["fallback_mean_drowsy"], config["fallback_std_drowsy"], warmup),
        "yawning": CausalZ(config["fallback_mean_yawning"], config["fallback_std_yawning"], warmup),
    }
    dwell = Dwell(args.dwell)

    rows: list[dict] = []
    writer = None
    capture = None
    if args.image is not None:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise SystemExit(f"cannot read {args.image}")
        frames = [(0, 0.0, frame)]
        total = 1
        stride = 1
        fps = SAMPLE_FPS
    else:
        capture = cv2.VideoCapture(str(args.video))
        if not capture.isOpened():
            raise SystemExit(f"cannot open {args.video}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        stride = args.stride or max(1, int(round(fps / max(args.target_fps, 1e-6))))
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        frames = None

    output = args.output or (
        OUTPUT_DIR / f"drowsiness_rt_{Path(args.video or args.image).stem}.mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.video is not None:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    index = 0
    last_state = "alert"
    while True:
        if args.max_frames and index >= args.max_frames:
            break
        if frames is not None:
            if index >= len(frames):
                break
            _, timestamp, frame = frames[index]
        else:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = index / max(fps, 1e-6)
        if index % stride == 0:
            p_drowsy, p_yawning = probabilities(
                backbone, eye_head, mouth_head, frame, locator, device)
            if math.isnan(p_drowsy):
                state = "no_face"
            else:
                buffers["drowsy"].append(p_drowsy)
                buffers["yawning"].append(p_yawning)
                smooth_d = float(np.mean(buffers["drowsy"]))
                smooth_y = float(np.mean(buffers["yawning"]))
                z_d = zs["drowsy"].update(smooth_d)
                z_y = zs["yawning"].update(smooth_y)
                state = dwell.update(derive_state(z_d, z_y, config))
                last_state = state
                rows.append({
                    "frame": index, "timestamp": round(timestamp, 3), "stride": stride,
                    "p_drowsy": round(p_drowsy, 4), "p_yawning": round(p_yawning, 4),
                    "smooth_drowsy": round(smooth_d, 4),
                    "smooth_yawning": round(smooth_y, 4),
                    "z_drowsy": round(z_d, 4), "z_yawning": round(z_y, 4),
                    "state": state,
                })
        if writer is not None:
            colour = {"alert": (0, 200, 0), "drowsy": (0, 165, 255),
                      "yawning": (0, 0, 255)}.get(last_state, (180, 180, 180))
            cv2.putText(frame, f"{last_state}", (20, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2, cv2.LINE_AA)
            writer.write(frame)
        index += 1
    if capture is not None:
        capture.release()
    if writer is not None:
        writer.release()

    csv_path = output.with_suffix(".csv")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            csv_writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            csv_writer.writeheader()
            csv_writer.writerows(rows)
        print(f"Processed samples: {len(rows)} | stride {stride} | CSV: {csv_path}")
    if args.video is not None:
        print(f"Video: {output}")


def main() -> None:
    args = parse_args()
    if args.video is None and args.image is None:
        raise SystemExit("provide --video or --image")
    config = load_config(args.config, args.fold)
    device = get_device(args.device)
    print(f"Device: {describe_device(device)} | fold {args.fold}")
    print(f"thresholds drowsy={config['threshold_drowsy']:.2f} "
          f"yawning={config['threshold_yawning']:.2f} | dwell={args.dwell}")
    backbone, eye_head, mouth_head = load_models(args.fold, device)
    run(args, config, backbone, eye_head, mouth_head, device)


if __name__ == "__main__":
    main()
