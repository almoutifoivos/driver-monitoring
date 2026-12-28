"""Extract head-pose and face-geometry features from the whole-frame JPEGs.

Uses the MediaPipe Tasks FaceLandmarker (the legacy ``mp.solutions`` API is not
available in the installed mediapipe 1.x). The cached array is aligned to the
manifest in the same way as the other feature caches:

``features/pose_features.npy`` + ``features/pose_indices.npy``

Each found row stores: 3x3 rotation (row-major), translation (3), normalised
face bounding box (cx, cy, w, h), and derived Euler yaw/pitch/roll.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
import math
import multiprocessing as mp_engine
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
MANIFEST = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "manifest.csv"
FEATURES_DIR = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "features"
MODEL = REPO_ROOT / "models" / "face_landmarker.task"
FEATURE_DIM = 19

_LANDMARKER = None


def _init_worker(model_path: str) -> None:
    global _LANDMARKER
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=model_path),
        output_facial_transformation_matrixes=True,
        num_faces=1,
        running_mode=vision.RunningMode.IMAGE,
    )
    _LANDMARKER = vision.FaceLandmarker.create_from_options(options)
    _LANDMARKER._mp = mp  # keep the module alive in the worker


def _process_chunk(chunk: list[tuple[int, str]]) -> list[tuple[int, list[float]]]:
    import mediapipe as mp

    output = []
    for index, path in chunk:
        try:
            image = mp.Image.create_from_file(path)
            result = _LANDMARKER.detect(image)
        except Exception:
            continue
        if not result.face_landmarks:
            continue
        landmarks = result.face_landmarks[0]
        width = image.width
        height = image.height
        xs = [point.x for point in landmarks]
        ys = [point.y for point in landmarks]
        cx = (min(xs) + max(xs)) / 2.0
        cy = (min(ys) + max(ys)) / 2.0
        box_w = max(xs) - min(xs)
        box_h = max(ys) - min(ys)
        if result.facial_transformation_matrixes:
            matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
            rotation = matrix[:3, :3]
            translation = matrix[:3, 3]
        else:
            rotation = np.eye(3)
            translation = np.zeros(3)
        sy = math.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
        pitch = math.atan2(-rotation[2, 0], sy) if sy > 1e-8 else 0.0
        yaw = math.atan2(rotation[1, 0], rotation[0, 0]) if sy > 1e-8 else 0.0
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        values = (
            list(rotation.reshape(-1))
            + list(translation)
            + [cx, cy, box_w, box_h]
            + [yaw, pitch, roll]
        )
        output.append((index, [float(value) for value in values]))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0, help="Debug: only first N rows.")
    args = parser.parse_args()

    import csv

    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit:
        rows = rows[:args.limit]
    tasks = []
    for index, row in enumerate(rows):
        path = PROJECT_ROOT / row["path"]
        if path.is_file():
            tasks.append((index, str(path)))
    print(f"rows={len(rows)} images={len(tasks)} model={MODEL}")
    if not MODEL.is_file():
        raise SystemExit(f"missing model: {MODEL}")

    chunks = [tasks[start:start + args.chunk] for start in range(0, len(tasks), args.chunk)]
    indices: list[int] = []
    features: list[list[float]] = []
    with mp_engine.Pool(processes=args.workers, initializer=_init_worker,
                        initargs=(str(MODEL),)) as pool:
        for done, result in enumerate(pool.imap_unordered(_process_chunk, chunks), 1):
            for index, values in result:
                indices.append(index)
                features.append(values)
            if done % 20 == 0 or done == len(chunks):
                print(f"  chunks {done}/{len(chunks)} found={len(indices)}", flush=True)

    order = np.argsort(indices)
    indices_array = np.asarray(indices, dtype=np.int64)[order]
    features_array = np.asarray(features, dtype=np.float32)[order]
    suffix = "_debug" if args.limit else ""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(FEATURES_DIR / f"pose_features{suffix}.npy", features_array)
    np.save(FEATURES_DIR / f"pose_indices{suffix}.npy", indices_array)
    (FEATURES_DIR / f"pose_meta{suffix}.json").write_text(json.dumps({
        "view": "pose",
        "source": "mediapipe.tasks FaceLandmarker",
        "model": str(MODEL),
        "feature_dim": FEATURE_DIM,
        "rows": int(len(indices_array)),
        "manifest_rows": len(rows),
        "layout": [
            "rotation_00", "rotation_01", "rotation_02",
            "rotation_10", "rotation_11", "rotation_12",
            "rotation_20", "rotation_21", "rotation_22",
            "translation_x", "translation_y", "translation_z",
            "bbox_cx", "bbox_cy", "bbox_w", "bbox_h",
            "yaw", "pitch", "roll",
        ],
    }, indent=2), encoding="utf-8")
    print(f"wrote {FEATURES_DIR / f'pose_features{suffix}.npy'} shape={features_array.shape}")


if __name__ == "__main__":
    main()
