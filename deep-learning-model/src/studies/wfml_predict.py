"""Run the final WF-ML checkpoint on an image or video.

The model takes the whole frame (no face detector). Outputs a per-frame CSV and,
for video, an annotated MP4.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import timm
import torch

from wfml_config import CHECKPOINT_DIR, MODEL_NAME, PROJECT_ROOT, RESULTS_DIR, SMOOTH_SECONDS
from wfml_data import letterbox_rgb, to_tensor
from wfml_model import build_head
from utils import describe_device, get_device


OUTPUT_DIR = PROJECT_ROOT / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the final WF-ML model on an image or video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path,
                        default=CHECKPOINT_DIR / "wfml_final" / "best.pt")
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--smooth-seconds", type=float, default=SMOOTH_SECONDS)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def load_model(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    head = build_head(
        feature_dim=int(checkpoint["feature_dim"]),
        num_labels=int(checkpoint.get("num_labels", 3)),
        dropout=float(checkpoint.get("dropout", 0.2)),
    )
    head.load_state_dict(checkpoint["state_dict"])
    head.to(device).eval()
    backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0).to(device)
    backbone.eval()
    return backbone, head, checkpoint


def predict_frame(backbone, head, frame_bgr: np.ndarray, size: int,
                  device: torch.device) -> tuple[float, float, float]:
    image = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = letterbox_rgb(image, size)
    tensor = to_tensor(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = head(backbone(tensor))
        probs = torch.sigmoid(logits)[0].cpu().numpy()
    return float(probs[0]), float(probs[1]), float(probs[2])


def derive_state(p_drowsy: float, p_yawning: float, thresholds: dict) -> str:
    if p_yawning >= thresholds.get("yawning", 0.5):
        return "yawning"
    if p_drowsy >= thresholds.get("drowsy", 0.5):
        return "drowsy"
    return "alert"


def run_image(args, backbone, head, size, thresholds, device) -> None:
    frame = cv2.imread(str(args.image))
    if frame is None:
        raise SystemExit(f"cannot read {args.image}")
    p_drowsy, p_yawning, p_distracted = predict_frame(
        backbone, head, frame, size, device)
    state = derive_state(p_drowsy, p_yawning, thresholds)
    distracted = p_distracted >= thresholds.get("distracted", 0.5)
    print(json.dumps({
        "image": str(args.image),
        "p_drowsy": round(p_drowsy, 4),
        "p_yawning": round(p_yawning, 4),
        "p_distracted": round(p_distracted, 4),
        "state": state,
        "distracted": bool(distracted),
        "thresholds": thresholds,
    }, indent=2))


def run_video(args, backbone, head, size, thresholds, device) -> None:
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    output = args.output or (OUTPUT_DIR / f"wfml_{Path(args.video).stem}.mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output.with_suffix(".csv")
    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    window = max(1, int(round(args.smooth_seconds * fps / max(args.stride, 1))))
    buffers = [deque(maxlen=window) for _ in range(3)]
    rows = []
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % max(args.stride, 1) == 0:
                probs = predict_frame(backbone, head, frame, size, device)
                for buffer, value in zip(buffers, probs):
                    buffer.append(value)
                smoothed = tuple(float(np.mean(buffer)) for buffer in buffers)
                state = derive_state(smoothed[0], smoothed[1], thresholds)
                distracted = smoothed[2] >= thresholds.get("distracted", 0.5)
                rows.append({
                    "frame": index,
                    "timestamp": round(index / max(fps, 1e-6), 3),
                    "p_drowsy": round(probs[0], 4),
                    "p_yawning": round(probs[1], 4),
                    "p_distracted": round(probs[2], 4),
                    "p_drowsy_smooth": round(smoothed[0], 4),
                    "p_yawning_smooth": round(smoothed[1], 4),
                    "p_distracted_smooth": round(smoothed[2], 4),
                    "state": state,
                    "distracted": int(distracted),
                })
                if writer is not None:
                    colour = (0, 200, 0) if state == "alert" else (
                        (0, 165, 255) if state == "drowsy" else (0, 0, 255))
                    cv2.rectangle(frame, (10, 10), (430, 105), (20, 20, 20), -1)
                    cv2.putText(frame, f"WF-ML: {state}", (20, 42),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2, cv2.LINE_AA)
                    cv2.putText(
                        frame,
                        f"drowsy {smoothed[0]:.2f}  yawn {smoothed[1]:.2f}  "
                        f"distract {smoothed[2]:.2f}",
                        (20, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (230, 230, 230), 1, cv2.LINE_AA,
                    )
                    cv2.putText(frame, f"distracted={int(distracted)}", (20, 98),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 0, 255) if distracted else (180, 180, 180),
                                1, cv2.LINE_AA)
                if rows and len(rows) % 300 == 0:
                    print(f"  {index}/{total} frames | state={state}", flush=True)
            if writer is not None:
                writer.write(frame)
            index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer_csv.writeheader()
        writer_csv.writerows(rows)
    print(f"Frames: {len(rows)} | CSV: {csv_path}")
    if not args.no_video:
        print(f"Video: {output}")


def main() -> None:
    args = parse_args()
    if not args.image and not args.video:
        raise SystemExit("Provide --image or --video")
    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")
    backbone, head, checkpoint = load_model(args.checkpoint, device)
    size = int(checkpoint.get("img_size", 448))
    thresholds = checkpoint.get("thresholds", {})
    print(f"Checkpoint: {args.checkpoint} | thresholds: {thresholds}")
    if args.image:
        run_image(args, backbone, head, size, thresholds, device)
    if args.video:
        run_video(args, backbone, head, size, thresholds, device)


if __name__ == "__main__":
    main()
