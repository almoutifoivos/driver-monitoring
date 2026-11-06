"""Run the trained driver-state classifier on an image, video or webcam.

The driver's face is located with MediaPipe FaceLandmarker (YuNet fallback),
cropped with a small margin, and classified as one of the learned states. On
video input the class probabilities are smoothed over time to avoid flicker.

Examples::

    python src/predict.py --image data/val/drowsy/example.jpg
    python src/predict.py --camera
    python src/predict.py --video driver.mp4 --no-face-crop
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from config import CROP_MARGIN, IMG_SIZE, OUTPUT_DIR
from face import create_face_locator
from data import build_transforms
from model import load_checkpoint
from utils import describe_device, get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify driver facial states with a trained MobileNetV4 head.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="Classify a single image file.")
    source.add_argument("--camera", nargs="?", const=0, type=int, metavar="INDEX",
                        help="Use a webcam (default index 0).")
    source.add_argument("--video", type=Path, help="Classify every frame of a video file.")
    parser.add_argument("--no-face-crop", action="store_true",
                        help="Classify the whole frame instead of a detected face crop.")
    parser.add_argument("--margin", type=float, default=None,
                        help="Face-crop margin override (default: the value stored in the checkpoint).")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--smooth", type=float, default=0.6,
                        help="EMA weight for new predictions on video (0 = off).")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="Only display predictions above this confidence.")
    parser.add_argument("--save-dir", type=Path, default=OUTPUT_DIR / "predictions")
    return parser.parse_args()


def crop_square(frame_bgr: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return frame_bgr[y1:y2, x1:x2]


def face_region(frame_bgr: np.ndarray, box) -> np.ndarray:
    """Crop the detected face, unless it already fills most of the frame.

    Dataset images and webcam close-ups are often pre-cropped; running the
    detector again on them would zoom in a second time and shift the input away
    from the training distribution.
    """
    if box is None:
        return frame_bgr
    height, width = frame_bgr.shape[:2]
    box_width, box_height = box[2] - box[0], box[3] - box[1]
    if box_width < 16 or box_height < 16:
        return frame_bgr
    coverage = box_width * box_height / float(width * height)
    return frame_bgr if coverage >= 0.65 else crop_square(frame_bgr, box)


def to_pil_rgb(image_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


@torch.no_grad()
def predict_frame(
    model: torch.nn.Module,
    transform,
    image_bgr: np.ndarray,
    class_names: Sequence[str],
    device: torch.device,
) -> Tuple[str, float, np.ndarray]:
    tensor = transform(to_pil_rgb(image_bgr)).unsqueeze(0).to(device)
    probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    index = int(probabilities.argmax())
    return class_names[index], float(probabilities[index]), probabilities


class ProbabilitySmoother:
    """Exponential moving average over per-frame class probabilities."""

    def __init__(self, alpha: float, num_classes: int) -> None:
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self.state: Optional[np.ndarray] = None
        self.num_classes = num_classes

    def update(self, probabilities: np.ndarray) -> np.ndarray:
        if self.state is None or self.alpha <= 0.0:
            self.state = probabilities.astype(np.float32).copy()
        else:
            self.state = self.alpha * probabilities + (1.0 - self.alpha) * self.state
        return self.state

    def reset(self) -> None:
        self.state = None


def annotate(frame_bgr: np.ndarray, box, label: str, confidence: float, color) -> np.ndarray:
    if box is not None:
        cv2.rectangle(frame_bgr, (box[0], box[1]), (box[2], box[3]), color, 2)

    text = f"{label} ({confidence * 100:.1f}%)"
    origin_y = box[1] - 10 if box is not None and box[1] > 30 else 30
    origin_x = box[0] if box is not None else 20
    cv2.putText(frame_bgr, text, (origin_x, origin_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2, cv2.LINE_AA)
    return frame_bgr


def main() -> None:
    args = parse_args()
    if args.image is None and args.camera is None and args.video is None:
        raise SystemExit("Choose one input: --image PATH, --camera [INDEX] or --video PATH")

    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")

    model, checkpoint = load_checkpoint(args.checkpoint, device=device)
    class_names = list(checkpoint["class_names"])
    img_size = int(checkpoint.get("img_size", IMG_SIZE))
    margin = args.margin if args.margin is not None else float(checkpoint.get("crop_margin", CROP_MARGIN))
    _, transform = build_transforms(img_size=img_size)

    locator = None if args.no_face_crop else create_face_locator(margin=margin)

    if args.image is not None:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")

        box = locator.largest_face(frame) if locator else None
        if box is None and locator is not None:
            print("No face detected, classifying the whole image.")
        region = face_region(frame, box)

        label, confidence, probabilities = predict_frame(model, transform, region, class_names, device)
        print(f"Input: {args.image}")
        print(f"Prediction: {label} ({confidence * 100:.2f}%)")
        print("Top classes:")
        for index in np.argsort(probabilities)[::-1]:
            print(f"  {class_names[index]:<12} {probabilities[index] * 100:6.2f}%")

        if box is not None and confidence >= args.threshold:
            frame = annotate(frame, box, label, confidence, (0, 200, 0))
        args.save_dir.mkdir(parents=True, exist_ok=True)
        output_path = args.save_dir / f"{args.image.stem}_prediction.jpg"
        cv2.imwrite(str(output_path), frame)
        print(f"Annotated image saved to: {output_path}")
        if locator is not None:
            locator.close()
        return

    if args.camera is not None:
        source = args.camera
        window_title = f"Driver state - camera {args.camera} (q to quit)"
    else:
        source = str(args.video)
        window_title = f"Driver state - {args.video.name} (q to quit)"

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Could not open video source: {source}")

    smoother = ProbabilitySmoother(args.smooth, len(class_names))
    frame_count = 0

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frame_count += 1

            box = locator.largest_face(frame) if locator else None
            if box is None and locator is not None:
                smoother.reset()
                frame = annotate(frame, None, "no face", 0.0, (0, 0, 255))
            else:
                region = face_region(frame, box)
                _, _, probabilities = predict_frame(model, transform, region, class_names, device)
                smoothed = smoother.update(probabilities)
                index = int(smoothed.argmax())
                label, confidence = class_names[index], float(smoothed[index])
                color = (0, 200, 0) if label == "alert" else (0, 165, 255)
                frame = annotate(frame, box, label, confidence, color)

            cv2.imshow(window_title, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        if locator is not None:
            locator.close()

    print(f"Processed {frame_count} frames.")


if __name__ == "__main__":
    main()
