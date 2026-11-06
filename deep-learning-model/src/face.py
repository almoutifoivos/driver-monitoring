"""Face localisation shared by data preparation, training crops and inference.

Detection cascade:

1. **MediaPipe FaceLandmarker** (primary) — same detector as the rule-based
   pipeline in ``../src``, gives precise landmarks for a tight square crop.
2. **YuNet** (OpenCV DNN detector) — second chance for turned/occluded heads,
   where the landmark model returns nothing. This matters a lot for the
   StateFarm distraction images.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from config import CROP_MARGIN, FACE_LANDMARKER_PATH, FACE_YUNET_PATH


def square_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
    margin: float = 0.18,
) -> Optional[Tuple[int, int, int, int]]:
    """Turn a tight face box into a clipped square crop with a margin."""
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * margin)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

    left = int(max(0, cx - side / 2.0))
    top = int(max(0, cy - side / 2.0))
    right = int(min(width, cx + side / 2.0))
    bottom = int(min(height, cy + side / 2.0))

    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


class FaceLocator:
    """MediaPipe landmarker with a YuNet fallback."""

    def __init__(
        self,
        model_path: Path = FACE_LANDMARKER_PATH,
        yunet_path: Path = FACE_YUNET_PATH,
        margin: float = CROP_MARGIN,
    ) -> None:
        self.margin = float(margin)
        self._landmarker = None
        self.last_landmarks: Optional[list] = None
        self._mp = None
        self._yunet = None
        self._mediapipe_error: Optional[Exception] = None

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            model_path = Path(model_path)
            if not model_path.is_file():
                raise FileNotFoundError(f"MediaPipe model not found: {model_path}")

            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            self._mp = mp
        except Exception as error:  # noqa: BLE001 - YuNet may still work
            self._mediapipe_error = error

        yunet_path = Path(yunet_path)
        if yunet_path.is_file() and hasattr(cv2, "FaceDetectorYN"):
            self._yunet = cv2.FaceDetectorYN.create(
                str(yunet_path),
                "",
                (320, 320),
                score_threshold=0.6,
                nms_threshold=0.3,
                top_k=50,
            )

        if self._landmarker is None and self._yunet is None:
            raise RuntimeError(
                "no face detector available "
                f"(MediaPipe: {self._mediapipe_error}; YuNet model: {yunet_path})"
            )

        self.backend = "mediapipe" if self._landmarker is not None else "yunet"

    def largest_face(self, frame_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        height, width = frame_bgr.shape[:2]
        self.last_landmarks = None

        if self._landmarker is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect(mp_image)
            if result.face_landmarks:
                landmarks = result.face_landmarks[0]
                self.last_landmarks = [(landmark.x, landmark.y) for landmark in landmarks]
                xs = [x * width for x, _ in self.last_landmarks]
                ys = [y * height for _, y in self.last_landmarks]
                box = square_box(min(xs), min(ys), max(xs), max(ys), width, height, self.margin)
                if box is not None:
                    return box
                # Degenerate landmark box: fall through to YuNet.
                self.last_landmarks = None

        if self._yunet is not None:
            return self._largest_yunet_face(frame_bgr, width, height)

        return None

    def _largest_yunet_face(
        self,
        frame_bgr: np.ndarray,
        width: int,
        height: int,
    ) -> Optional[Tuple[int, int, int, int]]:
        self._yunet.setInputSize((width, height))
        _, faces = self._yunet.detect(frame_bgr)
        if faces is None or len(faces) == 0:
            return None

        # Reject degenerate detections (seen on very tight face crops).
        faces = [face for face in faces if face[2] >= 16 and face[3] >= 16]
        if not faces:
            return None

        x, y, w, h = max(faces, key=lambda face: face[2] * face[3])[:4]
        return square_box(float(x), float(y), float(x + w), float(y + h), width, height, self.margin)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


def create_face_locator(margin: float = CROP_MARGIN) -> Optional[FaceLocator]:
    try:
        return FaceLocator(margin=margin)
    except RuntimeError as error:
        print(f"WARNING: face detection unavailable ({error}). Classifying whole frames.")
        return None
