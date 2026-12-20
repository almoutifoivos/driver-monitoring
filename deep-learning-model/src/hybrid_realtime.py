"""Live reliability-gated hybrid (RGH) driver monitoring.

A single shared frozen backbone scores face/eye/mouth crops at the CNN cadence
(3 fps) and gives drowsiness, yawning and distraction probabilities.  In
parallel, the live rule system (``hybrid/rule_live.py``) and the causal rule
features run on every native decoded frame.

At each CNN sample the frozen RGH fold model

1. calibrates the CNN score -> ``p_cnn``;
2. scores the causal L2-logistic rule expert -> ``p_rule`` + validity;
3. computes the logistic reliability gate ``g`` (1 when the rule expert is
   invalid, 0 when the CNN is missing);
4. fuses the calibrated experts in log-odds space ->
   ``logit(p_final) = g*logit(p_cnn) + (1-g)*logit(p_rule) + b_final``;
5. applies the causal temporal decoder (trailing smoothing, hysteresis,
   minimum sustained run) to produce the alarms and final decisions.

If the face is lost, both experts are missing: earlier alarms end and the loss
itself is reported as distraction, as in the live rule system.

The decision layer is ``hybrid.hybrid_live.HybridSystem``; this script only adds
the detector, the network and the output files.

Without ``--fold``, a DMD video is scored by the fold that held its driver out,
and any other video by fold 4, as in the live rule system.

Only the drowsiness and yawning heads are held out this way. The CNN distraction
head is one model trained on all DMD drivers and shared by every fold, so live
distraction results on DMD videos are not held-out results.

Example
-------
    python hybrid_realtime.py --video clip.mp4
    python hybrid_realtime.py --video clip.mp4 --fold 4
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import deque
from pathlib import Path


def _preselect_profile() -> None:
    for index, argument in enumerate(sys.argv):
        if argument == "--profile" and index + 1 < len(sys.argv):
            os.environ["WFML_SAMPLING_PROFILE"] = sys.argv[index + 1]
        elif argument.startswith("--profile="):
            os.environ["WFML_SAMPLING_PROFILE"] = argument.split("=", 1)[1]


_preselect_profile()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

DEEP_SRC = Path(__file__).resolve().parent
THESIS_ROOT = DEEP_SRC.parents[1]
for _path in (str(THESIS_ROOT), str(DEEP_SRC)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from drowsiness_realtime_predict import (  # noqa: E402
    CausalEWMA,
    CausalZ,
    DEFAULT_CONFIG,
    _crop_tensor,
    load_config as load_cnn_config,
    load_models,
)
from face import FaceLocator  # noqa: E402
from wfml_labels import ear_mar_from_landmarks  # noqa: E402
from eye_aux import normalized_aux_from_landmarks  # noqa: E402
from hybrid import (  # noqa: E402
    HEADS,
    drowsiness_state_from_alarms,
    ear_from_landmarks,
    ears_from_landmarks,
    gaze_from_landmarks,
    load_config as load_rule_config,
    mar_from_landmarks,
)
from hybrid.hybrid_live import (  # noqa: E402
    CnnScore,
    HybridSystem,
    live_distraction_params,
    resolve_fold,
)
from regions import eye_region, mouth_region  # noqa: E402
from utils import describe_device, get_device  # noqa: E402
from wfml_config import PROJECT_ROOT, SAMPLING_PROFILE, SAMPLE_FPS  # noqa: E402

DEFAULT_RULE_CONFIG = PROJECT_ROOT / "experiments" / "hybrid" / "config.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

POSE_INDICES = (1, 152, 33, 263, 61, 291)
FACE_3D_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)

SAMPLE_FIELDS = [
    "frame",
    "timestamp",
    "stride",
    "cnn_available",
    "p_drowsy_raw",
    "p_yawning_raw",
    "p_distracted_raw",
    "smooth_drowsy",
    "smooth_yawning",
    "smooth_distracted",
    "z_drowsy",
    "z_yawning",
    "cnn_threshold_drowsy",
    "cnn_threshold_yawning",
    "cnn_threshold_distracted",
    "cnn_state_current",
    "cnn_distracted_current",
    "cnn_p_drowsy",
    "cnn_p_yawning",
    "cnn_p_distracted",
    "rule_p_drowsy",
    "rule_p_yawning",
    "rule_p_distracted",
    "gate_drowsy",
    "gate_yawning",
    "gate_distracted",
    "p_final_drowsy",
    "p_final_yawning",
    "p_final_distracted",
    "rule_valid_drowsy",
    "rule_valid_yawning",
    "rule_valid_distracted",
    "tau_on_drowsy",
    "tau_off_drowsy",
    "tau_on_yawning",
    "tau_off_yawning",
    "tau_on_distracted",
    "tau_off_distracted",
    "drowsy_alarm",
    "yawning_alarm",
    "distracted_alarm",
    "final_state",
    "final_distracted",
    "face_lost",
    "ear",
    "ear_left",
    "ear_right",
    "ear_mean",
    "mar",
    "perclos",
    "yaw",
    "pitch",
    "yaw_rel",
    "pitch_rel",
    "calibration_ready",
    "calibration_progress",
    "yaw_center",
    "pitch_center",
    "yaw_scale",
    "pitch_scale",
    "visible_drowsy",
    "visible_distraction",
    "no_face",
    "rule_microsleep",
    "rule_perclos",
    "rule_yawn",
    "rule_pose_distracted",
    "rule_mouth_active",
    "rule_state",
    "rule_distracted",
]
RULE_FIELDS = [
    "frame",
    "time_s",
    "is_sample",
    "face_found",
    "ear",
    "ear_left",
    "ear_right",
    "ear_mean",
    "mar",
    "yaw",
    "pitch",
    "yaw_rel",
    "pitch_rel",
    "calibration_ready",
    "calibration_progress",
    "yaw_center",
    "pitch_center",
    "yaw_scale",
    "pitch_scale",
    "visible_drowsy",
    "visible_distraction",
    "no_face",
    "drowsy_valid",
    "drowsy_state",
    "microsleep",
    "drowsy_perclos",
    "yawning",
    "perclos",
    "distraction_valid",
    "pose_distracted",
    "no_face_distracted",
    "raw_distraction",
    "yaw_high",
    "pitch_high",
    "mouth_active",
    "rule_state",
    "rule_distracted",
]


def _number(value: float | None, digits: int = 4) -> str:
    if value is None:
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(number):
        return ""
    return str(round(number, digits))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=str, default=SAMPLING_PROFILE,
                        choices=("3fps", "10fps"))
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--fold", type=int, default=None, choices=(1, 2, 3, 4, 5),
                        help="Default: the fold that held this DMD driver out, "
                             "or fold 4 for any other video.")
    parser.add_argument("--config", type=Path, default=None,
                        help="CNN drowsiness deploy config (default: profile config).")
    parser.add_argument("--rule-config", type=Path, default=DEFAULT_RULE_CONFIG,
                        help="Frozen hybrid RGH config.")
    parser.add_argument("--target-fps", type=float, default=SAMPLE_FPS,
                        help="CNN sample rate; video stride is derived from it.")
    parser.add_argument("--stride", type=int, default=0,
                        help="Override the CNN frame stride (0 = derive from target fps).")
    parser.add_argument("--dwell", type=int, default=1,
                        help="Deprecated (kept for CLI compatibility); RGH decoders come from config.")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Stop after this many decoded frames (0 = all).")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--rule-log", type=Path, default=None,
                        help="Optional CSV log of rule monitor values on every native frame.")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def head_pose_from_landmarks(
    landmarks: list[tuple[float, float]], width: int, height: int
) -> tuple[float, float]:
    """Pitch/yaw in degrees, matching src/metrics/head_pose.py."""
    if not landmarks or len(landmarks) <= max(POSE_INDICES):
        return float("nan"), float("nan")
    image_points = np.array(
        [
            (landmarks[index][0] * width, landmarks[index][1] * height)
            for index in POSE_INDICES
        ],
        dtype=np.float64,
    )
    focal_length = float(width)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, width / 2.0],
            [0.0, focal_length, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    success, rotation_vec, translation_vec = cv2.solvePnP(
        FACE_3D_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return float("nan"), float("nan")
    pose_mat = np.hstack((cv2.Rodrigues(rotation_vec)[0], translation_vec))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
    pitch = float(euler_angles[0][0])
    yaw = float(euler_angles[1][0])
    if pitch > 0:
        pitch -= 180.0
    else:
        pitch += 180.0
    return pitch, yaw


def cnn_probabilities_from_face(
    model,
    frame: np.ndarray,
    box: tuple[int, int, int, int] | None,
    landmarks: list[tuple[float, float]] | None,
    device: torch.device,
) -> tuple[float, float, float, bool, bool, bool]:
    """Score both CNN branches using an already-located face."""
    if box is None or landmarks is None:
        return (float("nan"), float("nan"), float("nan"), False, False, False)
    eye = eye_region(frame, landmarks)
    mouth = mouth_region(frame, landmarks)
    x1, y1, x2, y2 = box
    face = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
    has_eye = eye is not None and bool(eye.size)
    has_mouth = mouth is not None and bool(mouth.size)
    has_face = bool(face.size)
    if not has_eye or not has_mouth or not has_face:
        return (float("nan"), float("nan"), float("nan"),
                has_eye, has_mouth, has_face)
    face_tensor = _crop_tensor(face, device)
    eye_tensor = _crop_tensor(eye, device)
    mouth_tensor = _crop_tensor(mouth, device)
    height, width = frame.shape[:2]
    ear, mar = ear_mar_from_landmarks(landmarks, width, height)
    aux_np = normalized_aux_from_landmarks(ear, mar, getattr(model, "eye_aux_meta", None))
    eye_aux = (torch.from_numpy(aux_np).to(device)
               if aux_np is not None else None)
    with torch.inference_mode():
        output = model(face=face_tensor, eye=eye_tensor, mouth=mouth_tensor,
                       eye_aux=eye_aux)
        eye_prob = output["p_drowsy"][0].item()
        mouth_prob = output["p_yawning"][0].item()
        dist_prob = output["p_distracted"][0].item()
    return (float(eye_prob), float(mouth_prob), float(dist_prob),
            has_eye, has_mouth, has_face)


def _draw_overlay(
    frame: np.ndarray,
    box: tuple[int, int, int, int] | None,
    row: dict | None,
    *,
    ear: float,
    mar: float,
    perclos: float,
    yaw: float,
    pitch: float,
) -> None:
    if box is not None:
        colour = (0, 200, 0)
        if row is not None and (
            row.get("final_distracted") or row.get("final_state", "alert") != "alert"
        ):
            colour = (0, 0, 255)
        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), colour, 2)
    if row is None:
        cv2.putText(frame, "RGH | waiting for first CNN sample", (20, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (200, 200, 200), 2, cv2.LINE_AA)
        return
    if row.get("final_distracted") or row.get("final_state") in ("drowsy", "yawning"):
        colour = (0, 0, 255)
    elif not row.get("cnn_available"):
        colour = (0, 165, 255)
    else:
        colour = (0, 200, 0)
    status = str(row.get("final_state", "alert")) + (
        " | distracted" if row.get("final_distracted") else ""
    ) + (" | no face" if row.get("no_face") else "")
    cv2.putText(frame, status.upper(), (20, 42), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, colour, 2, cv2.LINE_AA)
    notes = (
        f"drowsy p_cnn {row.get('cnn_p_drowsy', '')} p_rule {row.get('rule_p_drowsy', '')} "
        f"g {row.get('gate_drowsy', '')} p_final {row.get('p_final_drowsy', '')} | "
        f"distract p_cnn {row.get('cnn_p_distracted', '')} "
        f"p_rule {row.get('rule_p_distracted', '')} "
        f"g {row.get('gate_distracted', '')} p_final {row.get('p_final_distracted', '')}"
    )
    cv2.putText(frame, notes, (20, 72), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, colour, 1, cv2.LINE_AA)
    metrics = (
        f"EAR {ear:.2f}  MAR {mar:.2f}  PERCLOS {perclos:.2f}  "
        f"yaw {yaw:.1f}  pitch {pitch:.1f}"
    )
    cv2.putText(frame, metrics, (20, 98), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (230, 230, 230), 1, cv2.LINE_AA)


class CnnStream:
    """CNN smoothing, z-scores and CNN-only decision.

    Same steps as ``drowsiness_realtime_predict.run``.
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

    def clear(self) -> None:
        """Forget the smoothing window, so scores never mix across a gap."""
        for buffer in self._buffers.values():
            buffer.clear()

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


def run(args, config: dict, model, device: torch.device, rule_config) -> None:
    if args.fold not in rule_config.rgh_folds:
        raise SystemExit(
            f"RGH fold {args.fold} not found in {args.rule_config}. "
            "Run src/rgh_select.py --apply after inner criteria pass."
        )
    locator = FaceLocator(margin=0.35)
    cnn_stream = CnnStream(config, model.distraction_threshold)
    decoders = {
        head: rule_config.rgh_spec(args.fold).heads[head].decoder for head in HEADS
    }

    rows: list[dict] = []
    writer = None
    capture = None
    if args.image is not None:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise SystemExit(f"cannot read {args.image}")
        frames = [(0, 0.0, frame)]
        stride = 1
        fps = SAMPLE_FPS
    else:
        capture = cv2.VideoCapture(str(args.video))
        if not capture.isOpened():
            raise SystemExit(f"cannot open {args.video}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        stride = args.stride or max(1, int(round(fps / max(args.target_fps, 1e-6))))
        frames = None

    system = HybridSystem(
        rule_config, args.fold, fps=fps,
        view_gates=getattr(model, "distraction_gates", None),
    )

    output = args.output or (
        OUTPUT_DIR / f"hybrid_rt_{Path(args.video or args.image).stem}.mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.video is not None:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    rule_handle = None
    rule_writer = None
    if args.rule_log is not None:
        args.rule_log.parent.mkdir(parents=True, exist_ok=True)
        rule_handle = args.rule_log.open("w", newline="", encoding="utf-8")
        rule_writer = csv.DictWriter(rule_handle, fieldnames=RULE_FIELDS)
        rule_writer.writeheader()

    index = 0
    last_row = None
    last_rule_view = {
        "ear": float("nan"), "mar": float("nan"), "perclos": 0.0,
        "yaw": float("nan"), "pitch": float("nan"),
    }
    try:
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

            height, width = frame.shape[:2]
            box = locator.largest_face(frame)
            landmarks = locator.last_landmarks
            face_found = landmarks is not None
            if face_found:
                ear_left, ear_right = ears_from_landmarks(landmarks)
                ear = ear_from_landmarks(landmarks)
                mar = mar_from_landmarks(landmarks)
                try:
                    pitch, yaw = head_pose_from_landmarks(landmarks, width, height)
                except Exception:
                    pitch = yaw = float("nan")
            else:
                ear = ear_left = ear_right = mar = pitch = yaw = float("nan")

            is_sample = (index % stride == 0)
            gaze_x = gaze_y = float("nan")
            if face_found and is_sample and landmarks is not None:
                gaze_x, gaze_y = gaze_from_landmarks(landmarks, width, height)
            cnn_scores = None
            cnn_state = "no_face" if not face_found else "missing"
            cnn_distracted = False
            probabilities = dict.fromkeys(HEADS, float("nan"))
            has_eye = has_mouth = has_face = False
            if is_sample:
                (probabilities["drowsy"], probabilities["yawning"],
                 probabilities["distracted"],
                 has_eye, has_mouth, has_face) = cnn_probabilities_from_face(
                    model, frame, box, landmarks, device)
                if all(math.isfinite(value) for value in probabilities.values()):
                    cnn_scores, cnn_state, cnn_distracted = cnn_stream.update(
                        probabilities)
                else:
                    cnn_stream.clear()
            output_now = system.update(
                timestamp, face_found=face_found, ear=ear, mar=mar,
                yaw=yaw, pitch=pitch, gaze_x=gaze_x, gaze_y=gaze_y,
                sample=is_sample, cnn=cnn_scores,
                has_eye=has_eye, has_mouth=has_mouth, has_face=has_face,
            )
            rule = system.last_rule
            drowsy_signal = rule.cues
            dist_signal = rule.pose
            perclos = drowsy_signal.perclos
            calibration = system.distraction.calibrator.snapshot(timestamp)
            center_yaw = calibration["yaw_center"]
            center_pitch = calibration["pitch_center"]
            yaw_scale = calibration["yaw_scale"]
            pitch_scale = calibration["pitch_scale"]
            pose_visible = bool(
                face_found and math.isfinite(yaw) and math.isfinite(pitch)
            )
            yaw_rel = (
                yaw - float(center_yaw)
                if pose_visible and center_yaw is not None
                else float("nan")
            )
            pitch_rel = (
                pitch - float(center_pitch)
                if pose_visible and center_pitch is not None
                else float("nan")
            )
            drowsy_visible = bool(
                face_found and math.isfinite(ear) and math.isfinite(mar)
            )
            no_face = not face_found
            last_rule_view = {
                "ear": ear, "mar": mar, "perclos": perclos,
                "yaw": yaw, "pitch": pitch,
            }
            rule_common = {
                "ear": _number(ear),
                "ear_left": _number(ear_left),
                "ear_right": _number(ear_right),
                "ear_mean": _number(ear),
                "mar": _number(mar),
                "yaw": _number(yaw, 2),
                "pitch": _number(pitch, 2),
                "yaw_rel": _number(yaw_rel, 2),
                "pitch_rel": _number(pitch_rel, 2),
                "calibration_ready": int(bool(calibration["ready"])),
                "calibration_progress": _number(calibration["calibration_progress"]),
                "yaw_center": _number(center_yaw, 2),
                "pitch_center": _number(center_pitch, 2),
                "yaw_scale": _number(yaw_scale, 2),
                "pitch_scale": _number(pitch_scale, 2),
                "visible_drowsy": int(drowsy_visible),
                "visible_distraction": int(pose_visible),
                "no_face": int(no_face),
            }
            if rule_writer is not None:
                rule_writer.writerow({
                    "frame": index,
                    "time_s": _number(timestamp),
                    "is_sample": int(is_sample),
                    "face_found": int(face_found),
                    **rule_common,
                    "drowsy_valid": int(drowsy_signal.valid),
                    "drowsy_state": drowsy_signal.state,
                    "microsleep": int(drowsy_signal.microsleep),
                    "drowsy_perclos": int(drowsy_signal.drowsy_perclos),
                    "yawning": int(drowsy_signal.yawning),
                    "perclos": _number(drowsy_signal.perclos),
                    "distraction_valid": int(dist_signal.valid),
                    "pose_distracted": int(dist_signal.pose_distracted),
                    "no_face_distracted": int(dist_signal.no_face_distracted),
                    "raw_distraction": int(dist_signal.raw_state),
                    "yaw_high": int(dist_signal.yaw_high),
                    "pitch_high": int(dist_signal.pitch_high),
                    "mouth_active": int(rule.mouth_active),
                    "rule_state": rule.state,
                    "rule_distracted": int(rule.distracted),
                })

            if output_now is not None:
                row = {
                    "frame": index,
                    "timestamp": _number(timestamp, 3),
                    "stride": stride,
                    "cnn_available": int(output_now.cnn_available),
                    "cnn_state_current": cnn_state,
                    "cnn_distracted_current": int(cnn_distracted),
                    "final_state": output_now.state,
                    "final_distracted": int(output_now.distracted),
                    "face_lost": int(output_now.face_lost),
                }
                for head in HEADS:
                    out = output_now.heads[head]
                    row.update({
                        f"p_{head}_raw": _number(probabilities[head]),
                        f"cnn_p_{head}": _number(out["p_cnn"]),
                        f"rule_p_{head}": _number(out["p_rule"]),
                        f"gate_{head}": _number(out["gate"]),
                        f"p_final_{head}": _number(out["p_final"]),
                        f"rule_valid_{head}": int(out["rule_valid"]),
                        f"{head}_alarm": int(out["alarm"]),
                        f"tau_on_{head}": _number(decoders[head].tau_on),
                        f"tau_off_{head}": _number(decoders[head].tau_off),
                    })
                    if cnn_scores is not None:
                        row[f"smooth_{head}"] = _number(cnn_scores[head].smooth_prob)
                        if head != "distracted":
                            row[f"z_{head}"] = _number(cnn_scores[head].score)
                row.update({
                    "cnn_threshold_drowsy": _number(config["threshold_drowsy"]),
                    "cnn_threshold_yawning": _number(config["threshold_yawning"]),
                    "cnn_threshold_distracted": _number(model.distraction_threshold),
                    **rule_common,
                    "perclos": _number(perclos),
                    "rule_microsleep": int(drowsy_signal.microsleep),
                    "rule_perclos": int(drowsy_signal.drowsy_perclos),
                    "rule_yawn": int(drowsy_signal.yawning),
                    "rule_pose_distracted": int(rule.pose_active),
                    "rule_mouth_active": int(rule.mouth_active),
                    "rule_state": rule.state,
                    "rule_distracted": int(rule.distracted),
                })
                rows.append(row)
                last_row = row

            if writer is not None:
                _draw_overlay(frame, box, last_row, **last_rule_view)
                writer.write(frame)
            index += 1
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if rule_handle is not None:
            rule_handle.close()

    csv_path = output.with_suffix(".csv")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            csv_writer = csv.DictWriter(handle, fieldnames=SAMPLE_FIELDS)
            csv_writer.writeheader()
            csv_writer.writerows(rows)
        final_alerts = sum(
            1 for row in rows
            if row["final_distracted"] or row["final_state"] in ("drowsy", "yawning")
        )
        print(f"Processed CNN samples: {len(rows)} | native frames: {index} | "
              f"stride {stride} | final alerts: {final_alerts}")
        print(f"CSV: {csv_path}")
    if args.video is not None:
        print(f"Video: {output}")
    if args.rule_log is not None:
        print(f"Rule log: {args.rule_log}")


def main() -> None:
    args = parse_args()
    if args.video is None and args.image is None:
        raise SystemExit("provide --video or --image")
    requested_fold = args.fold
    args.fold = resolve_fold(args.video or args.image, requested_fold)
    if SAMPLING_PROFILE != "3fps" or args.stride or args.target_fps != 3.0:
        print("Warning: the hybrid was trained and tested at 3 CNN samples per "
              "second only; other rates are untested.")
    cnn_config_path = args.config or DEFAULT_CONFIG
    cnn_config = load_cnn_config(cnn_config_path, args.fold)
    rule_config = load_rule_config(args.rule_config)
    device = get_device(args.device)
    print(f"Device: {describe_device(device)} | fold {args.fold} "
          f"({'requested' if requested_fold else 'chosen automatically'}) | "
          f"profile {SAMPLING_PROFILE}")
    print(f"CNN config: {cnn_config_path}")
    print(f"RGH config: {args.rule_config}")
    model = load_models(
        args.fold, device,
        config_path=cnn_config_path,
        drowsiness_config=cnn_config,
    )
    spec = rule_config.drowsiness_spec(args.fold)
    live = live_distraction_params(args.fold)
    print(
        "Rule features (fold "
        f"{args.fold}): EAR<{spec.thresholds.ear:.2f} MAR>{spec.thresholds.mar:.2f} "
        f"yawn>{spec.thresholds.yawn_duration_s:.2f}s "
        f"microsleep>{spec.thresholds.microsleep_duration_s:.2f}s "
        f"PERCLOS>={spec.thresholds.perclos:.2f} | "
        f"yaw>{live['yaw_threshold']:.0f} pitch>{live['pitch_threshold']:.0f} "
        f"dwell>{live['pose_dwell_s']:.2f}s mouth z>{live['mouth_z_threshold']:.0f}"
    )
    for head in HEADS:
        head_config = rule_config.rgh_spec(args.fold).heads[head]
        print(
            f"RGH {head}: decoder window={head_config.decoder.window} "
            f"min_run={head_config.decoder.min_run} "
            f"tau_on={head_config.decoder.tau_on:.2f} "
            f"tau_off={head_config.decoder.tau_off:.2f}"
        )
    run(args, cnn_config, model, device, rule_config)


if __name__ == "__main__":
    main()
