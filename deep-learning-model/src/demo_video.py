"""Annotated video demo for the trained MobileNetV4 driver-state model.

Shows the four-class model (alert, distracted, drowsy, yawning) plus an optional
auxiliary eyes-closed model: sustained closure (>= ``--drowsy-seconds``) overrides
a non-yawning prediction with ``drowsy``. Yawning always keeps priority.

Example::

    python src/demo_video.py --video ../driver_including_yawning.mp4
    python src/demo_video.py --video ../driver_including_yawning.mp4 --display
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter, deque
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import torch

from config import CROP_MARGIN, IMG_SIZE, OUTPUT_DIR
from data import build_transforms
from face import FaceLocator
from model import load_checkpoint
from predict import face_region, to_pil_rgb
from utils import describe_device, get_device

STATE_COLORS = {
    "alert": (80, 220, 80),
    "drowsy": (40, 150, 255),
    "distracted": (255, 170, 40),
    "yawning": (0, 230, 255),
}
WHITE = (245, 245, 245)
GREY = (160, 160, 160)
RED = (60, 60, 240)

# MediaPipe eye landmarks used by the auxiliary eye-state crop.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the MobileNetV4 driver-state classifier on a video with an annotated HUD.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video", type=Path, default=Path("../driver_including_yawning.mp4"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.add_argument("--output", type=Path, default=None,
                        help="Annotated video path (default: outputs/demo_<name>.mp4).")
    parser.add_argument("--csv", type=Path, default=None,
                        help="Per-frame predictions CSV (default: outputs/demo_<name>.csv).")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--smooth-window", type=float, default=0.5,
                        help="Rolling average window in seconds (0 = per-frame, no smoothing).")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame.")
    parser.add_argument("--limit-seconds", type=float, default=0.0,
                        help="Only process the first N seconds (0 = full video).")
    parser.add_argument("--start-seconds", type=float, default=0.0,
                        help="Start processing at this timestamp.")
    parser.add_argument("--margin", type=float, default=None,
                        help="Face-crop margin override (default: value stored in the checkpoint).")
    parser.add_argument("--display", action="store_true", help="Show a live preview window.")
    parser.add_argument("--eye-checkpoint", type=Path, default=Path("checkpoints/eyes/best.pt"),
                        help="Auxiliary eyes-open/closed model (skip if missing).")
    parser.add_argument("--eye-threshold", type=float, default=0.60,
                        help="Probability of 'closed' counted as an eye closure.")
    parser.add_argument("--drowsy-seconds", type=float, default=0.5,
                        help="Sustained closure that overrides the state with drowsy.")
    parser.add_argument("--detect-size", type=int, default=960,
                        help="Downscale frames to this width before face detection (0 = full size).")
    parser.add_argument("--no-face-crop", action="store_true",
                        help="Classify the whole frame instead of a face crop.")
    return parser.parse_args()


def _text(frame, text, origin, scale, color=WHITE, thickness=1) -> None:
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_panel(
    frame: np.ndarray,
    state: str,
    confidence: float,
    probabilities: np.ndarray,
    class_names: Sequence[str],
    frame_index: int,
    fps: float,
    scale: float,
    closed_seconds: float = 0.0,
    closed_prob: Optional[float] = None,
) -> None:
    height, width = frame.shape[:2]
    panel_width = int(360 * scale)
    panel_height = int(232 * scale)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_width, panel_height), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)

    x = int(18 * scale)
    y = int(32 * scale)
    _text(frame, "MobileNetV4 driver state", (x, y), 0.6 * scale, GREY, max(1, int(scale)))
    y += int(40 * scale)
    _text(frame, state.upper(), (x, y), 1.1 * scale, STATE_COLORS.get(state, WHITE), max(2, int(2 * scale)))
    _text(frame, f"{confidence * 100:5.1f}%", (x + int(215 * scale), y), 0.85 * scale, WHITE, max(1, int(scale)))

    y += int(32 * scale)
    bar_width = int(190 * scale)
    bar_height = int(12 * scale)
    for index, name in enumerate(class_names):
        probability = float(probabilities[index]) if index < len(probabilities) else 0.0
        _text(frame, name, (x, y + int(10 * scale)), 0.46 * scale, GREY, max(1, int(scale)))
        left = x + int(100 * scale)
        cv2.rectangle(frame, (left, y), (left + bar_width, y + bar_height), (60, 60, 60), -1)
        cv2.rectangle(
            frame,
            (left, y),
            (left + int(bar_width * probability), y + bar_height),
            STATE_COLORS.get(name, WHITE),
            -1,
        )
        _text(frame, f"{probability * 100:4.1f}", (left + bar_width + int(8 * scale), y + int(11 * scale)),
              0.42 * scale, WHITE, max(1, int(scale)))
        y += int(20 * scale)

    seconds = frame_index / max(fps, 1e-6)
    _text(frame, f"{seconds:5.1f}s", (width - int(90 * scale), int(30 * scale)), 0.55 * scale, GREY, max(1, int(scale)))

    if closed_prob is not None:
        eye_text = f"Eyes closed {closed_seconds:.1f}s" if closed_seconds > 0 else "Eyes open"
        eye_color = RED if closed_seconds > 0 else STATE_COLORS["alert"]
        eye_text += f"  (p={closed_prob:.2f})"
        _text(frame, eye_text, (x, int(205 * scale)), 0.48 * scale, eye_color, max(1, int(scale)))


def eye_crop(frame_bgr: np.ndarray, landmarks) -> Optional[np.ndarray]:
    """Crop both eyes using the same geometry as the eye-state training data."""
    if not landmarks or len(landmarks) <= max(RIGHT_EYE):
        return None
    height, width = frame_bgr.shape[:2]
    points = [(landmarks[i][0] * width, landmarks[i][1] * height) for i in LEFT_EYE + RIGHT_EYE]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, (y2 - y1) * 4.0, 64.0) * 1.25

    left = int(max(0, cx - side / 2.0))
    top = int(max(0, cy - side / 2.0))
    right = int(min(width, cx + side / 2.0))
    bottom = int(min(height, cy + side / 2.0))
    if right - left < 16 or bottom - top < 16:
        return None
    return frame_bgr[top:bottom, left:right]


def draw_timeline(frame: np.ndarray, history: deque, scale: float) -> None:
    if not history:
        return
    height, width = frame.shape[:2]
    strip_height = int(14 * scale)
    cell = max(2, int(width * 0.45 / max(len(history), 1)))
    x0 = int(18 * scale)
    y0 = height - int(28 * scale)
    cv2.rectangle(frame, (x0 - 2, y0 - 2), (x0 + cell * len(history) + 2, y0 + strip_height + 2), (20, 20, 20), -1)
    for index, state in enumerate(history):
        cv2.rectangle(
            frame,
            (x0 + index * cell, y0),
            (x0 + (index + 1) * cell - 1, y0 + strip_height),
            STATE_COLORS.get(state, WHITE),
            -1,
        )


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")

    model, checkpoint = load_checkpoint(args.checkpoint, device=device)
    class_names = list(checkpoint["class_names"])
    img_size = int(checkpoint.get("img_size", IMG_SIZE))
    margin = args.margin if args.margin is not None else float(checkpoint.get("crop_margin", CROP_MARGIN))
    _, transform = build_transforms(img_size=img_size)
    print(f"Checkpoint: {args.checkpoint} | classes: {class_names} | margin: {margin}")

    eye_model = None
    eye_transform = None
    eye_closed_index = 0
    if args.eye_checkpoint.is_file():
        eye_model, eye_checkpoint = load_checkpoint(args.eye_checkpoint, device=device)
        eye_names = list(eye_checkpoint["class_names"])
        eye_closed_index = eye_names.index("closed") if "closed" in eye_names else 0
        _, eye_transform = build_transforms(img_size=int(eye_checkpoint.get("img_size", IMG_SIZE)))
        print(f"Eye model: {args.eye_checkpoint} | classes: {eye_names}")
    else:
        print(f"Eye model not found at {args.eye_checkpoint} — using four-class model only.")

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = max(0, int(args.start_seconds * fps))
    if start_frame:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    max_frames = frames_total
    if args.limit_seconds > 0:
        max_frames = min(frames_total, start_frame + int(args.limit_seconds * fps))

    output_path = args.output or (OUTPUT_DIR / f"demo_{args.video.stem}.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps / max(1, args.stride), (width, height)
    )
    if not writer.isOpened():
        output_path = output_path.with_suffix(".avi")
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*"MJPG"), fps / max(1, args.stride), (width, height)
        )
    if not writer.isOpened():
        raise SystemExit("Could not create the output video writer.")

    csv_path = args.csv or (OUTPUT_DIR / f"demo_{args.video.stem}.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    fieldnames = ["frame", "time_s", "cnn_state", "base_state", "confidence"] + \
                 [f"p_{name}" for name in class_names] + ["p_closed", "closed_s"]
    csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    csv_writer.writeheader()

    locator = None if args.no_face_crop else FaceLocator(margin=margin)
    probability_buffer: deque = deque(maxlen=max(1, int(round(args.smooth_window * fps / max(1, args.stride)))))
    history: deque = deque(maxlen=300)  # ~5s at 60 fps
    state_counts: Counter = Counter()
    processed = 0
    no_face = 0
    closed_started: Optional[float] = None
    start_time = time.perf_counter()
    scale = max(0.6, width / 1280.0)

    try:
        frame_index = start_frame
        while frame_index < max_frames:
            success, frame = capture.read()
            if not success:
                break
            now = frame_index / fps

            if frame_index % max(1, args.stride) != 0:
                frame_index += 1
                continue

            box = None
            if locator is not None:
                detect_frame = frame
                detect_scale = 1.0
                if args.detect_size > 0 and width > args.detect_size:
                    detect_scale = args.detect_size / float(width)
                    detect_frame = cv2.resize(
                        frame,
                        (int(width * detect_scale), int(height * detect_scale)),
                        interpolation=cv2.INTER_AREA,
                    )
                box = locator.largest_face(detect_frame)
                if box is not None and detect_scale != 1.0:
                    box = tuple(int(value / detect_scale) for value in box)
            if locator is not None and box is None:
                no_face += 1
                _text(frame, "No face detected", (int(30 * scale), int(height * 0.5)),
                      1.0 * scale, RED, max(2, int(2 * scale)))
                writer.write(frame)
                csv_writer.writerow({"frame": frame_index, "time_s": round(now, 3), "cnn_state": "no_face",
                                     "base_state": "no_face", "confidence": 0.0,
                                     "p_closed": 0.0, "closed_s": 0.0,
                                     **{f"p_{name}": 0.0 for name in class_names}})
                if args.display:
                    preview = frame
                    if width > 1400:
                        preview = cv2.resize(frame, (1400, int(height * 1400 / width)))
                    cv2.imshow("MobileNetV4 driver state (q to quit)", preview)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                frame_index += 1
                continue

            region = face_region(frame, box) if locator is not None else frame
            tensor = transform(to_pil_rgb(region)).unsqueeze(0).to(device)
            with torch.no_grad():
                probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()

            probability_buffer.append(probabilities)
            probability_state = np.mean(probability_buffer, axis=0)

            state_index = int(probability_state.argmax())
            base_state = class_names[state_index]
            state = base_state
            confidence = float(probability_state[state_index])

            landmarks = locator.last_landmarks if locator is not None else None
            closed_prob: Optional[float] = None
            closed_seconds = 0.0
            if eye_model is not None and landmarks:
                eye = eye_crop(frame, landmarks)
                if eye is not None:
                    eye_tensor = eye_transform(to_pil_rgb(eye)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        eye_prob = torch.softmax(eye_model(eye_tensor), dim=1)[0].cpu().numpy()
                    closed_prob = float(eye_prob[eye_closed_index])
                    if closed_prob >= args.eye_threshold:
                        if closed_started is None:
                            closed_started = now
                        closed_seconds = now - closed_started
                    else:
                        closed_started = None

            if eye_model is not None and state != "yawning" and closed_seconds >= args.drowsy_seconds:
                state = "drowsy"
                confidence = closed_prob if closed_prob is not None else confidence

            state_counts[state] += 1
            history.append(state)
            processed += 1

            color = STATE_COLORS.get(state, WHITE)
            if box is not None:
                cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, max(2, int(3 * scale)))
                label = f"{state} {confidence * 100:.1f}%"
                label_y = max(int(30 * scale), box[1] - int(10 * scale))
                _text(frame, label, (box[0], label_y), 0.7 * scale, color, max(2, int(2 * scale)))

            draw_panel(frame, state, confidence, probability_state, class_names,
                       frame_index, fps, scale, closed_seconds, closed_prob)
            draw_timeline(frame, history, scale)

            csv_writer.writerow(
                {
                    "frame": frame_index,
                    "time_s": round(now, 3),
                    "cnn_state": state,
                    "base_state": base_state,
                    "confidence": round(confidence, 4),
                    "p_closed": None if closed_prob is None else round(closed_prob, 4),
                    "closed_s": round(closed_seconds, 2),
                    **{f"p_{name}": round(float(probability_state[i]), 4)
                       for i, name in enumerate(class_names)},
                }
            )
            writer.write(frame)

            if args.display:
                preview = frame
                if width > 1400:
                    preview = cv2.resize(frame, (1400, int(height * 1400 / width)))
                cv2.imshow("MobileNetV4 driver state (q to quit)", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if processed % 60 == 0:
                elapsed = time.perf_counter() - start_time
                print(
                    f"  {processed} processed, {frame_index}/{max_frames} frames, "
                    f"{processed / max(elapsed, 1e-6):.1f} fps, state={state} ({confidence * 100:.1f}%)",
                    flush=True,
                )

            frame_index += 1
    finally:
        capture.release()
        writer.release()
        csv_file.close()
        cv2.destroyAllWindows()
        if locator is not None:
            locator.close()

    elapsed = time.perf_counter() - start_time
    print("\nDone.")
    print(f"  output video: {output_path}")
    print(f"  per-frame CSV: {csv_path}")
    print(f"  processed frames: {processed} in {elapsed:.1f}s ({processed / max(elapsed, 1e-6):.1f} fps)")
    print("  CNN state distribution:")
    for state, count in state_counts.most_common():
        print(f"    {state:<12} {count:5d}  ({100.0 * count / max(processed, 1):5.1f}%)")
    if no_face:
        print(f"  frames without a detected face: {no_face}")


if __name__ == "__main__":
    main()
