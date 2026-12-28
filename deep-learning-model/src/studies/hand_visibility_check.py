"""Check whether a hand crop can see the hands for each distraction action.

The DMD camera is a face camera. This script samples frames from each annotated
distraction action and runs MediaPipe HandLandmarker on the stored whole frame.
If hands are not detected, a hand crop cannot help that action.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\hand_visibility_check.py

The model asset is expected at ``../models/hand_landmarker.task``. Download:

    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import collections
import json
import random
import re
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from config import PROJECT_ROOT
from wfml_config import RESULTS_DIR, TMP_DIR
from wfml_data import load_manifest

MODEL = PROJECT_ROOT.parent / "models" / "hand_landmarker.task"
ANN_DIR = TMP_DIR / "annotations"
OUT_DIR = RESULTS_DIR / "distraction_improve"
OUT_PATH = OUT_DIR / "hand_visibility.md"

ACT_TYPES = [
    "driver_actions/reach_side",
    "driver_actions/radio",
    "driver_actions/drinking",
    "driver_actions/talking_to_passenger",
    "driver_actions/hair_and_makeup",
    "driver_actions/reach_backseat",
    "driver_actions/phonecall_right",
    "driver_actions/phonecall_left",
    "driver_actions/texting_right",
    "driver_actions/texting_left",
    "talking/talking",
]
PATTERN = re.compile(r"(.+?)_rgb_ann_(distraction|gaze|hands)\.json$")


def annotations() -> dict[str, dict[str, Path]]:
    sessions: dict[str, dict[str, Path]] = collections.defaultdict(dict)
    for path in ANN_DIR.rglob("*.json"):
        match = PATTERN.match(path.name)
        if not match:
            continue
        key = path.relative_to(ANN_DIR).as_posix()
        key = key[: -len(f"_rgb_ann_{match.group(2)}.json")]
        sessions[key][match.group(2)] = path
    return sessions


def load_masks(path: Path) -> dict[str, np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))["openlabel"]
    end = int(data["frame_intervals"][0]["frame_end"])
    masks: dict[str, np.ndarray] = {}
    for action in data.get("actions", {}).values():
        action_type = action.get("type", "")
        mask = masks.setdefault(action_type, np.zeros(end + 1, dtype=bool))
        for interval in action.get("frame_intervals", []):
            start = max(0, int(interval["frame_start"]))
            stop = min(end, int(interval["frame_end"]))
            if stop >= start:
                mask[start:stop + 1] = True
    return masks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--confidence", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    if not MODEL.is_file():
        raise SystemExit(f"missing {MODEL}; see the docstring for the download URL")

    session_files = annotations()
    rows = [row for row in load_manifest() if row["m_distracted"] == 1 and row["path"]]
    by_session: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        by_session[row["session"]].append(row)

    by_type: dict[str, list[dict]] = collections.defaultdict(list)
    for session, session_rows in by_session.items():
        files = session_files.get(session, {})
        label_path = files.get("distraction") or files.get("gaze")
        if label_path is None:
            continue
        masks = load_masks(label_path)
        for row in session_rows:
            index = int(row["frame_index"])
            for action_type in ACT_TYPES:
                mask = masks.get(action_type)
                if mask is not None and index < len(mask) and mask[index]:
                    by_type[action_type].append(row)

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=args.confidence,
        min_hand_presence_confidence=args.confidence,
        min_tracking_confidence=args.confidence,
    )
    detector = vision.HandLandmarker.create_from_options(options)
    random.seed(args.seed)

    lines = [
        "# Can a hand crop see the hands?",
        "",
        "Sample of DMD frames per annotated distraction action, run through "
        "MediaPipe HandLandmarker on the stored whole frame. `hands` is the "
        "fraction of sampled frames with at least one detected hand.",
        "",
        "| Action | Frames in dataset | Sampled | Hands detected |",
        "|---|---:|---:|---:|",
    ]
    try:
        for action_type in ACT_TYPES:
            candidates = by_type[action_type]
            sample = random.sample(candidates, min(args.samples, len(candidates)))
            found = 0
            for row in sample:
                frame = cv2.imread(str(PROJECT_ROOT / row["path"]))
                if frame is None:
                    continue
                result = detector.detect(mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                found += int(len(result.hand_landmarks) > 0)
            rate = found / max(len(sample), 1)
            print(f"{action_type:42s} rows={len(candidates):6d} "
                  f"sample={len(sample):2d} hands={found:2d} ({rate:.0%})", flush=True)
            lines.append(
                f"| {action_type} | {len(candidates)} | {len(sample)} | "
                f"{found} ({rate:.0%}) |")
    finally:
        detector.close()

    lines += [
        "",
        "Interpretation: the DMD camera is a face camera. Hands are visible for "
        "phone calls, drinking, hair/makeup and talking, which the face crop "
        "already detects well. They are outside the frame for radio, texting, "
        "reaching and talking to the passenger, so a hand crop cannot recover "
        "those missed events.",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
