"""Add the V2-style eye open/closed labels to the WF-ML manifest.

The current V2 eye head is trained to detect any eye closure (>= 0.05 s), while
the WF-ML drowsy label only marks closures >= 0.8 s expanded to the enclosing
blink. This post-processing step keeps both definitions without re-extracting
frames.

Columns added:
    y_eye_closed   1 = any closed interval, 0 = open, 0 if not applicable
    m_eye_closed   1 = this frame supervises the V2 eye head
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from wfml_config import DMD_DIR, MANIFEST_PATH
from wfml_labels import drowsiness_session_key, load_openlabel


def build_eye_labels(fps: float = 29.76) -> dict[str, np.ndarray]:
    labels: dict[str, np.ndarray] = {}
    for annotation in sorted(DMD_DIR.glob("g*/*/s*/*_ann_drowsiness.json")):
        data = load_openlabel(annotation)
        frame_end = int(data["frame_intervals"][0]["frame_end"])
        label = np.full(frame_end + 1, -1, dtype=np.int8)
        intervals: dict[str, list[dict]] = {}
        for action in data.get("actions", {}).values():
            intervals.setdefault(action.get("type", ""), []).extend(
                action.get("frame_intervals", []))

        for interval in intervals.get("eyes_state/open", []):
            start = max(0, int(interval["frame_start"]))
            end = min(frame_end, int(interval["frame_end"]))
            if end >= start:
                label[start:end + 1] = 0
        for interval in intervals.get("blinks/blinking", []):
            start = max(0, int(interval["frame_start"]))
            end = min(frame_end, int(interval["frame_end"]))
            if end >= start:
                label[start:end + 1] = -1
        for interval in intervals.get("eyes_state/close", []):
            start = max(0, int(interval["frame_start"]))
            end = min(frame_end, int(interval["frame_end"]))
            if end < start:
                continue
            if (end - start + 1) / max(fps, 1e-6) >= 0.05:
                label[start:end + 1] = 1

        labels[drowsiness_session_key(annotation, DMD_DIR)] = label
    return labels


def add_eye_closed_labels(manifest_path: Path = MANIFEST_PATH, fps: float = 29.76) -> dict:
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise SystemExit(f"Missing manifest: {manifest_path}")
    eye_labels = build_eye_labels(fps=fps)

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    for column in ("y_eye_closed", "m_eye_closed"):
        if column not in fieldnames:
            fieldnames.append(column)

    counts = {"valid": 0, "closed": 0, "open": 0, "ignored": 0}
    for row in rows:
        if row.get("annotation_type") != "drowsiness":
            row["y_eye_closed"] = 0
            row["m_eye_closed"] = 0
            continue
        label = eye_labels.get(row["session"])
        if label is None:
            row["y_eye_closed"] = 0
            row["m_eye_closed"] = 0
            continue
        index = int(row["frame_index"])
        if index < 0 or index >= len(label) or label[index] < 0:
            row["y_eye_closed"] = 0
            row["m_eye_closed"] = 0
            counts["ignored"] += 1
            continue
        row["m_eye_closed"] = 1
        row["y_eye_closed"] = int(label[index] == 1)
        counts["valid"] += 1
        counts["closed" if label[index] == 1 else "open"] += 1

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Eye labels added: {counts}")
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add V2-style eye open/closed labels to the manifest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    add_eye_closed_labels(args.manifest)
