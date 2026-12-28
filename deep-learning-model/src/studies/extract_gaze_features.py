"""Extract causal iris/gaze coordinates from distraction manifest JPEGs.

Uses the MediaPipe FaceLandmarker (478 landmarks including iris centres) and
writes an aligned cache consumed by ``src/rgh_build_features.py``:

``experiments/whole_frame_multilabel/features/gaze_features.npy``
``experiments/whole_frame_multilabel/features/gaze_indices.npy``

Each row stores the average normalised iris offset from the two eye centres:
``[gaze_x, gaze_y]``, in eye-width units.  Only manifest rows used by the
distraction rule feature store (``m_distracted == 1`` and ``v2_valid == 1``)
are processed; rows without a face / valid iris are omitted and yield NaN
features downstream.

Run from the repository root with the deep-learning environment::

    .\\venv-dl\\Scripts\\python.exe deep-learning-model\\src\\studies\\extract_gaze_features.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import math
import multiprocessing as mp_engine
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybrid.landmarks import gaze_from_landmarks  # noqa: E402

MANIFEST = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "manifest.csv"
FEATURES_DIR = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "features"
MODEL = REPO_ROOT / "models" / "face_landmarker.task"
FEATURE_DIM = 2

_LANDMARKER = None


def _init_worker(model_path: str) -> None:
    global _LANDMARKER
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=model_path),
        num_faces=1,
        running_mode=vision.RunningMode.IMAGE,
    )
    _LANDMARKER = vision.FaceLandmarker.create_from_options(options)
    _LANDMARKER._mp = mp  # keep the module alive in the worker


def _process_chunk(chunk: list[tuple[int, str]]) -> list[tuple[int, list[float]]]:
    import mediapipe as mp

    output: list[tuple[int, list[float]]] = []
    for index, path in chunk:
        try:
            image = mp.Image.create_from_file(path)
            result = _LANDMARKER.detect(image)
        except Exception:
            continue
        if not result.face_landmarks:
            continue
        landmarks = result.face_landmarks[0]
        if len(landmarks) < 478:
            continue
        points = [(float(lm.x), float(lm.y)) for lm in landmarks]
        gaze_x, gaze_y = gaze_from_landmarks(
            points, float(image.width), float(image.height)
        )
        if not (math.isfinite(gaze_x) and math.isfinite(gaze_y)):
            continue
        output.append((index, [float(gaze_x), float(gaze_y)]))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0,
                        help="Debug: only first N selected rows.")
    args = parser.parse_args()

    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        (index, row) for index, row in enumerate(rows)
        if int(float(row.get("m_distracted", 0) or 0)) == 1
        and int(float(row.get("v2_valid", 0) or 0)) == 1
    ]
    if args.limit:
        selected = selected[:args.limit]
    tasks = []
    for index, row in selected:
        path = PROJECT_ROOT / row["path"]
        if path.is_file():
            tasks.append((index, str(path)))
    print(f"manifest rows={len(rows)} selected={len(selected)} "
          f"images={len(tasks)} model={MODEL}", flush=True)
    if not MODEL.is_file():
        raise SystemExit(f"missing model: {MODEL}")

    chunks = [
        tasks[start:start + args.chunk]
        for start in range(0, len(tasks), args.chunk)
    ]
    indices: list[int] = []
    features: list[list[float]] = []
    with mp_engine.Pool(
        processes=max(1, int(args.workers)),
        initializer=_init_worker,
        initargs=(str(MODEL),),
    ) as pool:
        for done, result in enumerate(
            pool.imap_unordered(_process_chunk, chunks), 1
        ):
            for index, values in result:
                indices.append(index)
                features.append(values)
            if done % 20 == 0 or done == len(chunks):
                print(
                    f"  chunks {done}/{len(chunks)} found={len(indices)}",
                    flush=True,
                )

    order = np.argsort(indices)
    indices_array = np.asarray(indices, dtype=np.int64)[order]
    features_array = np.asarray(features, dtype=np.float32)[order]
    suffix = "_debug" if args.limit else ""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(FEATURES_DIR / f"gaze_features{suffix}.npy", features_array)
    np.save(FEATURES_DIR / f"gaze_indices{suffix}.npy", indices_array)
    (FEATURES_DIR / f"gaze_meta{suffix}.json").write_text(
        json.dumps({
            "view": "gaze",
            "source": "mediapipe.tasks FaceLandmarker iris landmarks",
            "model": str(MODEL),
            "feature_dim": FEATURE_DIM,
            "rows": int(len(indices_array)),
            "manifest_rows": len(rows),
            "layout": ["gaze_x", "gaze_y"],
        }, indent=2),
        encoding="utf-8",
    )
    print(
        f"wrote {FEATURES_DIR / f'gaze_features{suffix}.npy'} "
        f"shape={features_array.shape}"
    )


if __name__ == "__main__":
    main()
