"""Catalogue the DMD gaze & distraction archives without extracting videos.

Scans ``raw/dmd/gaze & distractions/*.tar.gz`` and writes one row per recording
session with the available RGB face video, annotation files and driver metadata
(in particular the ``glasses`` flag used to choose the final test videos).

Outputs ``outputs/gaze_distraction_sessions.csv`` and a short console summary.

Example::

    python src/catalog_gaze_distraction.py
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from config import OUTPUT_DIR, PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Catalogue DMD gaze/distraction tar archives.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--raw-dir", type=Path,
                        default=PROJECT_ROOT / "raw" / "dmd" / "gaze & distractions")
    parser.add_argument("--out", type=Path,
                        default=OUTPUT_DIR / "gaze_distraction_sessions.csv")
    return parser.parse_args()


def session_key(member_name: str) -> str:
    """Return the path prefix shared by all files of one recording."""
    marker = "_rgb_"
    index = member_name.find(marker)
    if index < 0:
        return member_name.rsplit("/", 1)[0]
    return member_name[:index]


def read_driver_metadata(tar: tarfile.TarFile, member: tarfile.TarInfo) -> dict:
    with tar.extractfile(member) as handle:  # type: ignore[arg-type]
        data = json.load(handle)["openlabel"]
    for obj in data.get("objects", {}).values():
        if obj.get("type") != "driver":
            continue
        metadata = obj.get("object_data", {})
        result = {}
        for item in metadata.get("boolean", []) or []:
            result[item["name"]] = item.get("val")
        for item in metadata.get("text", []) or []:
            result[item["name"]] = item.get("val")
        for item in metadata.get("num", []) or []:
            result[item["name"]] = item.get("val")
        return result
    return {}


def main() -> None:
    args = parse_args()
    archives = sorted(glob.glob(str(args.raw_dir / "*.tar.gz")))
    if not archives:
        raise SystemExit(f"No archives in {args.raw_dir}")

    sessions: dict[str, dict] = {}

    for archive_number, archive_path in enumerate(archives, start=1):
        archive = Path(archive_path)
        print(f"[{archive_number}/{len(archives)}] {archive.name}", flush=True)
        with tarfile.open(archive_path, "r:gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = member.name
                key = session_key(name)
                record = sessions.setdefault(key, {
                    "key": key,
                    "archive": archive.name,
                    "participant": "_".join(key.split("/")[1:3]),
                    "rgb_face": "",
                    "rgb_body": "",
                    "rgb_hands": "",
                    "rgb_mosaic": "",
                    "ann_gaze": "",
                    "ann_distraction": "",
                    "ann_hands": "",
                    "glasses": "",
                    "gender": "",
                    "age": "",
                })
                for camera in ("face", "body", "hands", "mosaic"):
                    if name.endswith(f"_rgb_{camera}.mp4") or name.endswith(f"_rgb_{camera}.avi"):
                        record[f"rgb_{camera}"] = name
                for annotation in ("gaze", "distraction", "hands"):
                    if name.endswith(f"_rgb_ann_{annotation}.json"):
                        record[f"ann_{annotation}"] = name
                if name.endswith(".json") and not record["glasses"]:
                    metadata = read_driver_metadata(tar, member)
                    if "glasses" in metadata:
                        record["glasses"] = metadata["glasses"]
                        record["gender"] = metadata.get("gender", "")
                        record["age"] = metadata.get("age", "")

    rows = []
    for key in sorted(sessions):
        record = sessions[key]
        if not record["rgb_face"]:
            continue
        types = []
        if record["ann_distraction"]:
            types.append("distraction")
        if record["ann_gaze"]:
            types.append("gaze")
        record["annotation_types"] = "+".join(types) if types else "none"
        rows.append(record)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "key", "archive", "participant", "annotation_types",
        "rgb_face", "rgb_body", "rgb_hands", "rgb_mosaic",
        "ann_gaze", "ann_distraction", "ann_hands",
        "glasses", "gender", "age",
    ]
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    participants = defaultdict(list)
    for row in rows:
        participants[row["participant"]].append(row)
    type_counts = Counter(row["annotation_types"] for row in rows)
    glasses = [row["key"] for row in rows if str(row["glasses"]).lower() == "true"]

    print(f"\nSessions with an RGB face video: {len(rows)}")
    print(f"Annotation types: {dict(type_counts)}")
    print(f"Participants: {len(participants)}")
    for participant, items in sorted(participants.items()):
        flags = sorted({str(item["glasses"]).lower() for item in items})
        print(f"  {participant:<8} sessions={len(items):2d} glasses={flags} "
              f"types={sorted({item['annotation_types'] for item in items})}")
    print(f"\nGlasses sessions ({len(glasses)}): {glasses}")
    print(f"Catalog: {args.out}")


if __name__ == "__main__":
    main()
