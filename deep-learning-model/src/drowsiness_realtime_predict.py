"""Streaming driver-state prediction with the unified multi-crop CNN.

This runs both branches through one shared frozen backbone per sampled frame:
face, eye and mouth crops are embedded once and reused by the V2 drowsiness
heads and the final gated distraction head.

Drowsiness applies the primary real-time protocol from
``drowsiness_realtime_eval.py``:

1. face -> eye/mouth crop -> frozen V2 ``eye_state`` / ``mouth_yawn`` heads;
2. trailing moving average over the last ``window_frames`` samples;
3. per-label score transform from ``deploy_config.json``: the revised primary
   protocol requires the smoothed raw drowsy probability to exceed its inner
   threshold AND the causal expanding per-session z-score to pass
   ``drowsy_z_gate``, while yawning keeps the causal expanding per-session
   z-score with fallback mean/std and warm-up (config fields
   ``drowsy_transform``, ``yawning_transform``, ``drowsy_z_gate``);
4. per-label thresholds from the same config;
5. optional dwell rule (N consecutive samples of the same non-alert state).

Distraction uses the F6 gated face/eye/mouth fusion with the same trailing
moving average and the checkpoint threshold.

Video frames are processed every ``stride`` frames so the effective sample rate
matches the selected profile (3 fps baseline or 10 fps).

Example
-------
    python drowsiness_realtime_predict.py --video clip.mp4 --fold 4
    python drowsiness_realtime_predict.py --profile 10fps --video clip.mp4 --fold 4
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import deque
from pathlib import Path

# Apply --profile before wfml_config is imported.
def _preselect_profile() -> None:
    for index, argument in enumerate(sys.argv):
        if argument == "--profile" and index + 1 < len(sys.argv):
            os.environ["WFML_SAMPLING_PROFILE"] = sys.argv[index + 1]
        elif argument.startswith("--profile="):
            os.environ["WFML_SAMPLING_PROFILE"] = argument.split("=", 1)[1]


_preselect_profile()

import cv2
import numpy as np
import torch

from face import FaceLocator
from regions import eye_region, mouth_region
from wfml_labels import ear_mar_from_landmarks
from eye_aux import normalized_aux_from_landmarks
from unified_driver_model import UnifiedDriverModel
from utils import describe_device, get_device
from wfml_config import (
    PROFILE_SUFFIX,
    PROJECT_ROOT,
    SAMPLING_PROFILE,
    SAMPLE_FPS,
)
from wfml_data import to_tensor

DEFAULT_CONFIG = (
    PROJECT_ROOT / "experiments" / "whole_frame_multilabel"
    / "results" / f"drowsiness_realtime{PROFILE_SUFFIX}" / "deploy_config.json"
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


class CausalEWMA:
    """Causal EWMA per-session z-score with a fixed fallback."""

    def __init__(self, fallback_mean: float, fallback_std: float, half_life: float):
        self.fallback_std = max(float(fallback_std), 1e-4)
        self.alpha = 1.0 - 0.5 ** (1.0 / max(float(half_life), 1.0))
        self.mean = float(fallback_mean)
        self.variance = self.fallback_std * self.fallback_std

    def update(self, value: float) -> float:
        value = float(value)
        spread = math.sqrt(max(self.variance, 0.0))
        if spread < 1e-4:
            spread = self.fallback_std
        output = (value - self.mean) / spread
        delta = value - self.mean
        self.mean += self.alpha * delta
        self.variance = (1.0 - self.alpha) * (self.variance + self.alpha * delta * delta)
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
    parser.add_argument("--profile", type=str, default=SAMPLING_PROFILE,
                        choices=("3fps", "10fps"))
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


def load_models(fold: int, device: torch.device, *, config_path: Path | None = None,
                drowsiness_config: dict | None = None) -> UnifiedDriverModel:
    return UnifiedDriverModel.load(
        fold, device,
        config_path=config_path,
        drowsiness_config=drowsiness_config,
    )


def _crop_tensor(crop: np.ndarray, device: torch.device) -> torch.Tensor:
    image = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return to_tensor(rgb).unsqueeze(0).to(device)


def probabilities(model: UnifiedDriverModel, frame: np.ndarray,
                  locator: FaceLocator,
                  device: torch.device) -> tuple[float, float, float]:
    box = locator.largest_face(frame)
    landmarks = locator.last_landmarks
    if box is None or landmarks is None:
        return float("nan"), float("nan"), float("nan")
    eye = eye_region(frame, landmarks)
    mouth = mouth_region(frame, landmarks)
    x1, y1, x2, y2 = box
    face = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    if eye is None or mouth is None or not eye.size or not mouth.size or not face.size:
        return float("nan"), float("nan"), float("nan")
    face_tensor = _crop_tensor(face, device)
    eye_tensor = _crop_tensor(eye, device)
    mouth_tensor = _crop_tensor(mouth, device)
    height, width = frame.shape[:2]
    ear, mar = ear_mar_from_landmarks(landmarks, width, height)
    aux_np = normalized_aux_from_landmarks(ear, mar, model.eye_aux_meta)
    eye_aux = (torch.from_numpy(aux_np).to(device)
               if aux_np is not None else None)
    with torch.inference_mode():
        output = model(face=face_tensor, eye=eye_tensor, mouth=mouth_tensor,
                       eye_aux=eye_aux)
        eye_prob = output["p_drowsy"][0].item()
        mouth_prob = output["p_yawning"][0].item()
        dist_prob = output["p_distracted"][0].item()
    return float(eye_prob), float(mouth_prob), float(dist_prob)


def derive_state(z_drowsy: float, z_yawning: float, config: dict) -> str:
    if z_yawning >= config["threshold_yawning"]:
        return "yawning"
    if z_drowsy >= config["threshold_drowsy"]:
        return "drowsy"
    return "alert"


def run(args, config: dict, model: UnifiedDriverModel,
        device: torch.device) -> None:
    locator = FaceLocator(margin=0.35)
    window = max(1, int(config.get("window_frames", 2)))
    warmup = max(1, int(config.get("warmup_frames", 30)))
    drowsy_transform = str(config.get("drowsy_transform", "z_expanding"))
    yawning_transform = str(config.get("yawning_transform", "z_expanding"))
    gate_transform = str(config.get("drowsy_z_gate_transform") or "expanding")
    gate_ewma = CausalEWMA(
        config["fallback_mean_drowsy"], config["fallback_std_drowsy"],
        float(config.get("ewma_half_life_frames", 45.0)),
    ) if gate_transform == "ewma" else None

    buffers = {
        "drowsy": deque(maxlen=window),
        "yawning": deque(maxlen=window),
        "distracted": deque(maxlen=window),
    }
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
    last_distracted = False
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
            p_drowsy, p_yawning, p_distracted = probabilities(
                model, frame, locator, device)
            if (math.isnan(p_drowsy) or math.isnan(p_yawning)
                    or math.isnan(p_distracted)):
                state = "no_face"
                distracted = False
            else:
                buffers["drowsy"].append(p_drowsy)
                buffers["yawning"].append(p_yawning)
                buffers["distracted"].append(p_distracted)
                smooth_d = float(np.mean(buffers["drowsy"]))
                smooth_y = float(np.mean(buffers["yawning"]))
                smooth_pd = float(np.mean(buffers["distracted"]))
                z_d_causal = zs["drowsy"].update(smooth_d)
                z_y_causal = zs["yawning"].update(smooth_y)
                z_d = smooth_d if drowsy_transform == "raw" else z_d_causal
                z_y = smooth_y if yawning_transform == "raw" else z_y_causal
                drowsy_hit = z_d >= config["threshold_drowsy"]
                z_gate = config.get("drowsy_z_gate")
                if z_gate is not None:
                    gate_score = (gate_ewma.update(smooth_d)
                                  if gate_ewma is not None else z_d_causal)
                    drowsy_hit = drowsy_hit and (gate_score >= float(z_gate))
                yawning_hit = z_y >= config["threshold_yawning"]
                state = "yawning" if yawning_hit else ("drowsy" if drowsy_hit else "alert")
                state = dwell.update(state)
                distracted = bool(smooth_pd >= model.distraction_threshold)
                last_state = state
                last_distracted = distracted
                rows.append({
                    "frame": index, "timestamp": round(timestamp, 3), "stride": stride,
                    "p_drowsy": round(p_drowsy, 4), "p_yawning": round(p_yawning, 4),
                    "p_distracted": round(p_distracted, 4),
                    "smooth_drowsy": round(smooth_d, 4),
                    "smooth_yawning": round(smooth_y, 4),
                    "smooth_distracted": round(smooth_pd, 4),
                    "z_drowsy": round(z_d, 4), "z_yawning": round(z_y, 4),
                    "state": state, "distracted": int(distracted),
                })
        if writer is not None:
            colour = {"alert": (0, 200, 0), "drowsy": (0, 165, 255),
                      "yawning": (0, 0, 255)}.get(last_state, (180, 180, 180))
            if last_distracted:
                colour = (0, 0, 255)
            label = f"{last_state}" + (" | distracted" if last_distracted else "")
            cv2.putText(frame, label, (20, 42),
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
    model = load_models(
        args.fold, device,
        config_path=args.config,
        drowsiness_config=config,
    )
    print(f"thresholds drowsy={config['threshold_drowsy']:.2f} "
          f"yawning={config['threshold_yawning']:.2f} "
          f"distracted={model.distraction_threshold:.3f} | "
          f"transforms drowsy={config.get('drowsy_transform', 'z_expanding')} "
          f"yawning={config.get('yawning_transform', 'z_expanding')} | "
          f"drowsy_z_gate={config.get('drowsy_z_gate')} "
          f"({config.get('drowsy_z_gate_transform')}) | dwell={args.dwell}")
    run(args, config, model, device)


if __name__ == "__main__":
    main()
