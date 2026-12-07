"""Build per-frame auxiliary labels for the distraction branch.

The DMD distraction annotations contain the action/gaze intervals behind the
binary ``distracted`` label. This script decomposes those intervals into three
auxiliary targets used by ``distraction_improve.py``:

    y_action     any distracting driver action on the frame
    y_gaze       any off-road gaze zone on the frame
    y_hands      hands-off-wheel (hands_on_wheel/none), where annotated

The masks ``m_action`` / ``m_gaze`` / ``m_hands`` mark whether that annotation
type exists for the session, so the auxiliary loss is only applied where the
label is defined. No EAR/MAR or pose metadata is used.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\build_distraction_aux_labels.py

The annotation JSON files are extracted once from
``raw/dmd/gaze & distractions/*.tar.gz`` into
``experiments/whole_frame_multilabel/_tmp/annotations``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from wfml_config import PROJECT_ROOT, RESULTS_DIR, TMP_DIR
from wfml_data import load_manifest

ACT_TYPES = (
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
)
GAZE_TYPES = (
    "gaze_on_road/not_looking_road",
    "gaze_zone/left",
    "gaze_zone/right",
    "gaze_zone/infotainment",
    "gaze_zone/steering_wheel",
)
# Actions whose cue is inside the face camera's field of view.
OBSERVABLE_ACTIONS = (
    "driver_actions/phonecall_right",
    "driver_actions/phonecall_left",
    "driver_actions/drinking",
    "driver_actions/hair_and_makeup",
    "driver_actions/talking_to_passenger",
    "talking/talking",
)
# Actions whose hand/object cue is outside the face camera's field of view.
# They stay in y_distracted for reference but are masked out of the scoped score.
UNOBSERVABLE_ACTIONS = (
    "driver_actions/radio",
    "driver_actions/texting_right",
    "driver_actions/texting_left",
    "driver_actions/reach_side",
    "driver_actions/reach_backseat",
)
HANDS_OFF = "hands_on_wheel/none"

ANN_DIR = TMP_DIR / "annotations"
RAW_DIR = PROJECT_ROOT / "raw" / "dmd" / "gaze & distractions"
OUT_DIR = RESULTS_DIR / "distraction_final"
OUT_PATH = OUT_DIR / "aux_labels.csv"

FIELDNAMES = [
    "session", "frame_index", "y_distracted", "y_action", "y_gaze", "y_hands",
    "y_observable", "y_unobservable", "m_scorable",
    "m_action", "m_gaze", "m_hands",
]


def extract_annotations() -> None:
    """Extract only the annotation JSONs from the raw DMD tarballs."""
    if any(ANN_DIR.rglob("*.json")):
        print(f"annotations already present: {ANN_DIR}")
        return
    ANN_DIR.mkdir(parents=True, exist_ok=True)
    tarballs = sorted(RAW_DIR.glob("*.tar.gz"))
    if not tarballs:
        raise SystemExit(f"no tarballs in {RAW_DIR}")
    print(f"extracting {len(tarballs)} tarballs -> {ANN_DIR}")
    for number, tar_path in enumerate(tarballs, 1):
        with tarfile.open(tar_path, "r|gz") as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                destination = ANN_DIR / member.name
                if destination.is_file():
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(member)
                if source is None:
                    continue
                with source, destination.open("wb") as handle:
                    handle.write(source.read())
        print(f"  [{number}/{len(tarballs)}] {tar_path.name}", flush=True)


def session_annotations() -> dict[str, dict[str, Path]]:
    sessions: dict[str, dict[str, Path]] = defaultdict(dict)
    pattern = re.compile(r"(.+?)_rgb_ann_(distraction|gaze|hands)\.json$")
    for path in ANN_DIR.rglob("*.json"):
        match = pattern.match(path.name)
        if not match:
            continue
        key = path.relative_to(ANN_DIR).as_posix()
        key = key[: -len(f"_rgb_ann_{match.group(2)}.json")]
        sessions[key][match.group(2)] = path
    return sessions


def load_masks(path: Path) -> tuple[dict[str, np.ndarray], int]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))["openlabel"]
    end = int(data["frame_intervals"][0]["frame_end"])
    n = end + 1
    masks: dict[str, np.ndarray] = {}
    for action in data.get("actions", {}).values():
        action_type = action.get("type", "")
        mask = masks.setdefault(action_type, np.zeros(n, dtype=bool))
        for interval in action.get("frame_intervals", []):
            start = max(0, int(interval["frame_start"]))
            stop = min(end, int(interval["frame_end"]))
            if stop >= start:
                mask[start:stop + 1] = True
    return masks, n


def frame_flag(masks: dict[str, np.ndarray], types: tuple[str, ...], index: int) -> int:
    return int(any(t in masks and masks[t][index] for t in types))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()

    if not args.skip_extract:
        extract_annotations()
    sessions = session_annotations()
    if not sessions:
        raise SystemExit(f"no annotations found under {ANN_DIR}")

    manifest = [row for row in load_manifest() if row["m_distracted"] == 1]
    by_session: dict[str, list[dict]] = defaultdict(list)
    for row in manifest:
        by_session[row["session"]].append(row)

    output: list[dict] = []
    mismatch = 0
    missing_sessions = 0
    for session, rows in by_session.items():
        files = sessions.get(session, {})
        label_path = files.get("distraction") or files.get("gaze")
        if label_path is None:
            missing_sessions += 1
            for row in rows:
                output.append({
                    "session": session, "frame_index": row["frame_index"],
                    "y_distracted": row["y_distracted"],
                    "y_action": 0, "y_gaze": 0, "y_hands": 0,
                    "y_observable": 0, "y_unobservable": 0,
                    "m_scorable": int(row["y_distracted"] == 0),
                    "m_action": 0, "m_gaze": 0, "m_hands": 0,
                })
            continue

        label_masks, n_label = load_masks(label_path)
        m_action = int(any(t in label_masks for t in ACT_TYPES))
        m_gaze = int(any(t in label_masks for t in GAZE_TYPES))

        hands_masks = None
        hands_path = files.get("hands")
        if hands_path is not None:
            hands_masks, n_hands = load_masks(hands_path)
            m_hands = int(HANDS_OFF in hands_masks)
        else:
            n_hands = 0
            m_hands = 0

        for row in rows:
            index = int(row["frame_index"])
            if index >= n_label:
                y_action = y_gaze = y_observable = y_unobservable = 0
            else:
                y_action = frame_flag(label_masks, ACT_TYPES, index)
                y_gaze = frame_flag(label_masks, GAZE_TYPES, index)
                y_observable = int(
                    frame_flag(label_masks, OBSERVABLE_ACTIONS, index)
                    or frame_flag(label_masks, GAZE_TYPES, index)
                )
                y_unobservable = frame_flag(label_masks, UNOBSERVABLE_ACTIONS, index)
            y_hands = 0
            if hands_masks is not None and index < n_hands:
                y_hands = int(hands_masks.get(HANDS_OFF, np.zeros(n_hands, dtype=bool))[index])
            if int(row["y_distracted"]) != int(y_action or y_gaze):
                mismatch += 1
            m_scorable = int((int(row["y_distracted"]) == 0) or y_observable == 1)
            output.append({
                "session": session, "frame_index": index,
                "y_distracted": row["y_distracted"],
                "y_action": y_action, "y_gaze": y_gaze, "y_hands": y_hands,
                "y_observable": y_observable, "y_unobservable": y_unobservable,
                "m_scorable": m_scorable,
                "m_action": m_action, "m_gaze": m_gaze, "m_hands": m_hands,
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(output)

    print(f"wrote {args.out} ({len(output)} rows)")
    print(f"sessions: {len(by_session)} | missing annotations: {missing_sessions} | "
          f"binary-label mismatches: {mismatch}")
    for field in ("y_action", "y_gaze", "y_hands", "m_action", "m_gaze", "m_hands"):
        values = np.asarray([row[field] for row in output], dtype=np.float64)
        print(f"  {field}: mean {values.mean():.3f} | positives {int(values.sum())}")


if __name__ == "__main__":
    main()
