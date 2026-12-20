"""Live crops must equal the crops the CNN was trained on.

Run with the deep-learning environment:
    venv-dl\\Scripts\\python.exe -m unittest tests.test_face_crops
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "deep-learning-model" / "src"
try:
    import cv2
    import torch  # noqa: F401
except ImportError:
    cv2 = None


@unittest.skipIf(cv2 is None, "needs the deep-learning environment")
class FaceCropTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # The rules and the CNN both have a config.py. Load the CNN's files here
        # and put the others back, so all tests can run together.
        names = {path.stem for path in SRC.glob("*.py")}
        before = {name: sys.modules.pop(name)
                  for name in names if name in sys.modules}
        old_path = list(sys.path)
        sys.path.insert(0, str(SRC))
        try:
            from drowsiness_realtime_predict import face_crops
            cls.face_crops = staticmethod(face_crops)
        finally:
            sys.path[:] = old_path
            for name in names:
                sys.modules.pop(name, None)
            sys.modules.update(before)

    def setUp(self) -> None:
        self.frame = np.random.default_rng(0).integers(
            0, 255, (720, 1280, 3), dtype=np.uint8)
        self.box = (400, 100, 900, 600)

    def test_no_face_gives_no_crops(self) -> None:
        self.assertIsNone(self.face_crops(self.frame, None, None))

    def test_face_without_landmarks_is_still_scored(self) -> None:
        crops = self.face_crops(self.frame, self.box, None)
        self.assertEqual([crop.shape for crop in crops], [(224, 224, 3)] * 3)

    def test_crops_go_through_the_training_jpeg_step(self) -> None:
        x1, y1, x2, y2 = self.box
        plain = cv2.resize(self.frame[y1:y2, x1:x2], (224, 224),
                           interpolation=cv2.INTER_AREA)
        _, data = cv2.imencode(".jpg", plain, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        np.testing.assert_array_equal(
            self.face_crops(self.frame, self.box, None)[0], cv2.imdecode(data, 1))


if __name__ == "__main__":
    unittest.main()
