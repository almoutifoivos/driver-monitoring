"""Shared label and extraction helpers for the DMD gaze & distraction build.

Only the **RGB face** stream is used.  Hands, body and mosaic streams are
deliberately ignored, and the ``hands_*`` / ``moving_hands`` / ``hand_on_gear``
annotation families are not used for labels.

Binary taxonomy
---------------
``alert``
    Safe driving / looking at the road (plus normal mirror checks in the
    gaze-only recordings).
``distracted``
    A distracting driver action (phone call, texting, drinking, radio,
    reaching, hair/makeup, talking to a passenger, talking) or an off-road
    gaze zone.

Distraction annotation mappings used by the builder:

* ``driver_actions/safe_drive``, ``standstill_or_waiting``, ``change_gear``
  and ``gaze_on_road/looking_road`` -> ``alert``;
* the distracting ``driver_actions/*`` listed below,
  ``talking/talking`` and ``gaze_on_road/not_looking_road`` -> ``distracted``;
* ``driver_actions/unclassified`` is ignored unless another interval covers
  the frame;
* every ``hands_*``, ``moving_hands/*`` and ``hand_on_gear/*`` interval is
  ignored.

Gaze annotation mapping (gaze-only recordings):

* front / front-right / mirrors -> ``alert``;
* left / right / infotainment / steering-wheel -> ``distracted``;
* ``gaze_zone/not_valid`` and ``blinks/blinking`` -> ignored.
"""

from __future__ import annotations

import csv
import re
import tarfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from config import PROJECT_ROOT

CLASS_NAMES = ("alert", "distracted")  # alphabetical, matches ImageFolder

SAFE_ACTIONS = {
    "driver_actions/safe_drive",
    "driver_actions/standstill_or_waiting",
    "driver_actions/change_gear",
    "gaze_on_road/looking_road",
}

DISTRACTING_ACTIONS = {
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
    "gaze_on_road/not_looking_road",
}

GAZE_ALERT = {
    "gaze_zone/front",
    "gaze_zone/front_right",
    "gaze_zone/left_mirror",
    "gaze_zone/center_mirror",
    "gaze_zone/right_mirror",
}

GAZE_DISTRACTED = {
    "gaze_zone/left",
    "gaze_zone/right",
    "gaze_zone/infotainment",
    "gaze_zone/steering_wheel",
}

GAZE_IGNORE = {"gaze_zone/not_valid", "blinks/blinking"}


def sanitize_session(key: str) -> str:
    """Make a session key safe for filenames."""
    cleaned = re.sub(r"[^0-9A-Za-z]+", "_", key).strip("_")
    return cleaned[-80:]


def _intervals(data: dict) -> Dict[str, List[dict]]:
    intervals: Dict[str, List[dict]] = {}
    for action in data.get("actions", {}).values():
        action_type = action.get("type", "")
        intervals.setdefault(action_type, []).extend(action.get("frame_intervals", []))
    return intervals


def build_frame_labels(data: dict, frame_end: Optional[int] = None) -> np.ndarray:
    """Return per-frame labels: -1 ignore, 0 alert, 1 distracted."""
    if frame_end is None:
        frame_end = int(data["frame_intervals"][0]["frame_end"])
    label = np.full(frame_end + 1, -1, dtype=np.int8)
    alert = np.zeros(frame_end + 1, dtype=bool)
    distracted = np.zeros(frame_end + 1, dtype=bool)
    ignore = np.zeros(frame_end + 1, dtype=bool)

    for action_type, spans in _intervals(data).items():
        for span in spans:
            start = max(0, int(span["frame_start"]))
            end = min(frame_end, int(span["frame_end"]))
            if end < start:
                continue
            if action_type in SAFE_ACTIONS or action_type in GAZE_ALERT:
                alert[start:end + 1] = True
            elif action_type in DISTRACTING_ACTIONS or action_type in GAZE_DISTRACTED:
                distracted[start:end + 1] = True
            elif action_type in GAZE_IGNORE:
                ignore[start:end + 1] = True

    label[alert] = 0
    label[distracted] = 1  # distraction wins over a simultaneous safe interval
    label[ignore] = -1
    return label


def load_catalog(path: Path) -> List[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def assign_split(participant: str, val_participants: Iterable[str],
                 test_participants: Iterable[str]) -> str:
    val = set(val_participants)
    test = set(test_participants)
    if participant in test:
        return "test"
    if participant in val:
        return "val"
    return "train"


def extract_members(archive: Path, wanted: Sequence[str], out_dir: Path) -> Dict[str, Path]:
    """Extract only the named members from one tar archive."""
    wanted_set = set(wanted)
    found: Dict[str, Path] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or member.name not in wanted_set:
                continue
            destination = out_dir / Path(member.name).name
            with tar.extractfile(member) as source, destination.open("wb") as sink:  # type: ignore[arg-type]
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    sink.write(chunk)
            found[member.name] = destination
    return found


def session_members(row: dict) -> List[str]:
    members = []
    if row.get("rgb_face"):
        members.append(row["rgb_face"])
    annotation = row.get("ann_distraction") or row.get("ann_gaze")
    if annotation:
        members.append(annotation)
    return members


def annotation_member(row: dict) -> str:
    return row.get("ann_distraction") or row.get("ann_gaze") or ""


def select_test_sessions(rows: Sequence[dict], count: int = 3,
                         seed: int = 42) -> List[dict]:
    """Pick ``count`` held-out test sessions, forcing one glasses wearer."""
    import random

    candidates = [
        row for row in rows
        if row.get("split") == "test"
        and row.get("rgb_face")
        and (row.get("ann_distraction") or row.get("ann_gaze"))
    ]
    if not candidates:
        raise RuntimeError("No test sessions with a face video and annotation.")

    distraction = [row for row in candidates if row.get("ann_distraction")]
    pool = distraction if len(distraction) >= count else candidates

    glasses = [row for row in pool if str(row.get("glasses", "")).lower() == "true"]
    non_glasses = [row for row in pool if str(row.get("glasses", "")).lower() != "true"]

    rng = random.Random(seed)
    chosen: List[dict] = []
    if glasses:
        chosen.append(rng.choice(glasses))

    # Prefer non-glasses videos for the remaining slots so the test contains
    # exactly one glasses wearer when possible.
    if glasses and len(non_glasses) >= count - 1:
        remaining = [row for row in non_glasses if row not in chosen]
    else:
        remaining = [row for row in pool if row not in chosen]
    rng.shuffle(remaining)
    chosen.extend(remaining[: max(0, count - len(chosen))])
    return chosen[:count]


def project_path(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
