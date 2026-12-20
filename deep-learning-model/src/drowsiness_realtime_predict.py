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
5. optional dwell rule (N consecutive samples of the same non-alert state);
6. the alarm rule shared with the rules and the hybrid (``hybrid/alarm.py``).

Distraction uses the F6 gated face/eye/mouth fusion with the same trailing
moving average and the checkpoint threshold.

Video frames are processed every ``stride`` frames so the effective sample rate
matches the selected profile (3 fps baseline or 10 fps).

Example
-------
    python drowsiness_realtime_predict.py --video clip.mp4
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
from typing import Iterator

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

from alarm_rule import AlarmRule, Alarms
from face import FaceLocator
from hybrid import HEADS, drowsiness_state_from_alarms
from hybrid.hybrid_live import CnnScore
from hybrid.rule_live import fold_for_video
from regions import (
    eye_region,
    eye_region_from_box,
    mouth_region,
    mouth_region_from_box,
)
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
DEFAULT_FOLD = 1
CROP_JPEG_QUALITY = 92  # as in wfml_prepare.py
SOURCE_FPS = 29.76  # DMD videos behind the saved 3 fps frames
SCORE_FIELDS = [f"{field}_{head}" for head in HEADS
                for field in ("p", "smooth", "score")]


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


class CnnStream:
    """CNN smoothing, z-scores and decision, shared with the hybrid.

    Samples without CNN scores are skipped, as in the offline tables.
    """

    def __init__(self, config: dict, distraction_threshold: float) -> None:
        self.config = config
        self.distraction_threshold = float(distraction_threshold)
        window = max(1, int(config.get("window_frames", 2)))
        warmup = max(1, int(config.get("warmup_frames", 30)))
        self._buffers = {head: deque(maxlen=window) for head in HEADS}
        self._z = {
            head: CausalZ(config[f"fallback_mean_{head}"],
                          config[f"fallback_std_{head}"], warmup)
            for head in ("drowsy", "yawning")
        }
        self._gate_ewma = CausalEWMA(
            config["fallback_mean_drowsy"], config["fallback_std_drowsy"],
            float(config.get("ewma_half_life_frames", 45.0)),
        ) if config.get("drowsy_z_gate_transform") == "ewma" else None

    def update(
        self, probabilities: dict[str, float]
    ) -> tuple[dict[str, CnnScore], str, bool]:
        """Return (score per head, CNN-only state, CNN-only distraction)."""
        smooth = {}
        for head, value in probabilities.items():
            self._buffers[head].append(value)
            smooth[head] = float(np.mean(self._buffers[head]))
        causal_z = {
            head: tracker.update(smooth[head]) for head, tracker in self._z.items()
        }
        score = {"distracted": smooth["distracted"]}
        for head in ("drowsy", "yawning"):
            raw = self.config.get(f"{head}_transform", "z_expanding") == "raw"
            score[head] = smooth[head] if raw else causal_z[head]
        threshold = {
            "drowsy": float(self.config["threshold_drowsy"]),
            "yawning": float(self.config["threshold_yawning"]),
            "distracted": self.distraction_threshold,
        }
        hit = {head: score[head] >= threshold[head] for head in HEADS}
        z_gate = self.config.get("drowsy_z_gate")
        if z_gate is not None:
            gate_score = (
                self._gate_ewma.update(smooth["drowsy"])
                if self._gate_ewma is not None else causal_z["drowsy"]
            )
            hit["drowsy"] = hit["drowsy"] and gate_score >= float(z_gate)
        scores = {
            head: CnnScore(probabilities[head], smooth[head], score[head],
                           threshold[head])
            for head in HEADS
        }
        state = drowsiness_state_from_alarms(hit["drowsy"], hit["yawning"])
        return scores, state, bool(hit["distracted"])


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
    parser.add_argument("--frames-dir", type=Path, default=None,
                        help="A session's folder of saved 3 fps frames. The crops "
                             "saved from the original video are scored.")
    parser.add_argument("--fold", type=int, default=None, choices=(1, 2, 3, 4, 5),
                        help="Default: the fold that held this DMD driver out, "
                             "or fold 1 for any other input.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--target-fps", type=float, default=SAMPLE_FPS,
                        help="Effective processing rate; video stride is derived from it.")
    parser.add_argument("--stride", type=int, default=0,
                        help="Override the frame stride (0 = derive from target fps).")
    parser.add_argument("--dwell", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Stop after this many decoded frames (0 = all).")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-video", action="store_true",
                        help="Write the CSV only.")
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


def face_crops(frame: np.ndarray, box, landmarks) -> list[np.ndarray] | None:
    """The face, eye and mouth images the CNN was trained on, or None.

    Same steps as ``wfml_prepare.py``.  Without landmarks (head turned far away)
    the eye and mouth areas come from the face box.  The JPEG step changes the
    pixels slightly; leaving it out lowers the distraction score by about 0.02.
    """
    if box is None:
        return None
    x1, y1, x2, y2 = box
    crops = [frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]]
    if landmarks:
        crops += [eye_region(frame, landmarks), mouth_region(frame, landmarks)]
    else:
        crops += [eye_region_from_box(frame, box), mouth_region_from_box(frame, box)]
    if any(crop is None or not crop.size for crop in crops):
        return None
    output = []
    for crop in crops:
        crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
        _, data = cv2.imencode(
            ".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), CROP_JPEG_QUALITY])
        output.append(cv2.imdecode(data, cv2.IMREAD_COLOR))
    return output


def score_crops(model: UnifiedDriverModel, crops: list[np.ndarray] | None,
                device: torch.device) -> tuple[float, float, float]:
    """Drowsy, yawning and distracted probability; NaN without a face."""
    if crops is None:
        return float("nan"), float("nan"), float("nan")
    face, eye, mouth = (
        to_tensor(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
        for crop in crops)
    with torch.inference_mode():
        output = model(face=face, eye=eye, mouth=mouth)
    return tuple(float(output[f"p_{head}"][0].item()) for head in HEADS)


def probabilities(model: UnifiedDriverModel, frame: np.ndarray,
                  locator: FaceLocator,
                  device: torch.device) -> tuple[float, float, float]:
    box = locator.largest_face(frame)
    return score_crops(
        model, face_crops(frame, box, locator.last_landmarks), device)


def saved_crops(frame_path: Path) -> list[np.ndarray] | None:
    """Crops cut from the original video for this saved frame."""
    root = frame_path.parents[2] / f"crops{PROFILE_SUFFIX}"
    crops = [cv2.imread(str(root / view / frame_path.parent.name / frame_path.name))
             for view in ("face", "eye", "mouth")]
    return None if any(crop is None for crop in crops) else crops


def read_frames(args) -> tuple[Iterator[tuple[int, float, np.ndarray, bool]], float]:
    """(index, time, frame, is_sample) for every input frame, and the frame rate.

    With ``--frames-dir`` the saved crops take the place of the frame.
    """
    if args.image is not None:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise SystemExit(f"cannot read {args.image}")
        return iter([(0, 0.0, frame, True)]), SAMPLE_FPS

    if args.frames_dir is not None:
        paths = sorted(args.frames_dir.glob("f*.jpg"))
        if not paths:
            raise SystemExit(f"no saved frames in {args.frames_dir}")
        fps = SOURCE_FPS

        def saved():
            for path in paths:
                index = int(path.stem[1:])
                yield index, index / fps, saved_crops(path), True
        return saved(), fps

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    stride = args.stride or max(1, int(round(fps / max(args.target_fps, 1e-6))))

    def video():
        index = 0
        while not args.max_frames or index < args.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            yield index, index / max(fps, 1e-6), frame, index % stride == 0
            index += 1
        capture.release()
    return video(), fps


def run(args, config: dict, model: UnifiedDriverModel,
        device: torch.device) -> None:
    locator = FaceLocator(margin=0.35)
    stream = CnnStream(config, model.distraction_threshold)
    dwell = Dwell(args.dwell)
    alarm_rule = AlarmRule()
    frames, fps = read_frames(args)

    source = args.video or args.image or args.frames_dir
    output = args.output or OUTPUT_DIR / f"drowsiness_rt_{source.stem}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    rows: list[dict] = []
    alarms = Alarms()
    for index, timestamp, frame, is_sample in frames:
        if is_sample:
            values = (score_crops(model, frame, device) if args.frames_dir is not None
                      else probabilities(model, frame, locator, device))
            probability = dict(zip(HEADS, values))
            row = {"frame": index, "timestamp": round(timestamp, 3)}
            if any(math.isnan(value) for value in probability.values()):
                state, distracted = "no_face", False
                alarms = alarm_rule.update(state, None, face_found=False)
                row.update(dict.fromkeys(SCORE_FIELDS, ""))
            else:
                scores, state, distracted = stream.update(probability)
                state = dwell.update(state)
                alarms = alarm_rule.update(state, distracted)
                for head in HEADS:
                    row[f"p_{head}"] = round(scores[head].raw_prob, 6)
                    row[f"smooth_{head}"] = round(scores[head].smooth_prob, 6)
                    row[f"score_{head}"] = round(scores[head].score, 6)
            rows.append({
                **row, "state": state, "distracted": int(distracted),
                **{f"{kind}_alarm": int(getattr(alarms, kind)) for kind in HEADS},
            })
        if args.video is not None and not args.no_video:
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            raised = [kind for kind in HEADS if getattr(alarms, kind)]
            cv2.putText(frame, " | ".join(raised or ["alert"]), (20, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 0, 255) if raised else (0, 200, 0), 2, cv2.LINE_AA)
            writer.write(frame)
    if writer is not None:
        writer.release()
        print(f"Video: {output}")

    if rows:
        csv_path = output.with_suffix(".csv")
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            csv_writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            csv_writer.writeheader()
            csv_writer.writerows(rows)
        print(f"Processed samples: {len(rows)} | CSV: {csv_path}")


def main() -> None:
    args = parse_args()
    if args.video is None and args.image is None and args.frames_dir is None:
        raise SystemExit("provide --video, --image or --frames-dir")
    if args.fold is None:
        source = args.video or args.image or args.frames_dir
        args.fold = fold_for_video(source) or DEFAULT_FOLD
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
