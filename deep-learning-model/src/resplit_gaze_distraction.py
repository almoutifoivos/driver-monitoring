"""Re-split the already-built DMD gaze/distraction crops onto the 14/2 split.

The original gaze/distraction dataset used ``gA_1``/``gC_13`` as test and
``gE_29``/``gZ_37`` as validation, which is incompatible with the 4-class CNN's
``gB_9``/``gE_29`` test split.  This script reuses the existing eye/mouth crops
and only reassigns participants, so no video decoding or crop extraction is
needed.

Default:
* test : gB_9, gE_29
* val  : gA_5, gC_13, gZ_36
* train: every other participant

Usage::

    python src/resplit_gaze_distraction.py --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from config import OUTPUT_DIR, PROJECT_ROOT

DEFAULT_MANIFEST = OUTPUT_DIR / "gaze_distraction_manifest.csv"
DEFAULT_OUT = PROJECT_ROOT / "data_gaze_distraction_integrated"
DEFAULT_NEW_MANIFEST = OUTPUT_DIR / "gaze_distraction_integrated_manifest.csv"
DEFAULT_SUMMARY = OUTPUT_DIR / "gaze_distraction_integrated_summary.json"
DEFAULT_VAL = "gA_5,gC_13,gZ_36"
DEFAULT_TEST = "gB_9,gE_29"
CLASS_NAMES = ("alert", "distracted")
FIELDS = [
    "session", "participant", "split", "glasses", "annotation_type",
    "frame", "class", "eye_path", "mouth_path",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--new-manifest", type=Path, default=DEFAULT_NEW_MANIFEST)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--val-participants", type=str, default=DEFAULT_VAL)
    parser.add_argument("--test-participants", type=str, default=DEFAULT_TEST)
    parser.add_argument("--train-cap", type=int, default=12000)
    parser.add_argument("--val-cap", type=int, default=3000)
    parser.add_argument("--test-cap", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def split_set(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def assign(participant: str, val: set[str], test: set[str]) -> str:
    if participant in test:
        return "test"
    if participant in val:
        return "val"
    return "train"


def link_or_copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return "existing"
    try:
        os.link(source, destination)
        return "link"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def main() -> None:
    args = parse_args()
    args.manifest = args.manifest.resolve()
    args.out = args.out.resolve()
    args.new_manifest = args.new_manifest.resolve()
    args.summary = args.summary.resolve()
    val_participants = split_set(args.val_participants)
    test_participants = split_set(args.test_participants)

    rows = list(csv.DictReader(args.manifest.open(newline="", encoding="utf-8")))
    if not rows:
        raise SystemExit(f"Empty manifest: {args.manifest}")

    for row in rows:
        row["split"] = assign(row["participant"], val_participants, test_participants)

    if args.overwrite:
        for path in (args.out, args.new_manifest, args.summary):
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)

    caps = {"train": args.train_cap, "val": args.val_cap, "test": args.test_cap}
    rng = random.Random(args.seed)
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["split"], row["class"])].append(row)

    selected: list[dict] = []
    for (split, class_name), items in sorted(grouped.items()):
        cap = caps[split]
        if cap > 0 and len(items) > cap:
            rng.shuffle(items)
            items = items[:cap]
        selected.extend(items)

    selected.sort(key=lambda row: (row["split"], row["class"], row["session"], int(row["frame"])))
    link_modes: Counter = Counter()
    out_rows: list[dict] = []
    for row in selected:
        source_eye = PROJECT_ROOT / row["eye_path"]
        source_mouth = PROJECT_ROOT / row["mouth_path"]
        if not source_eye.is_file() or not source_mouth.is_file():
            raise FileNotFoundError(f"Missing crop for {row['session']} frame {row['frame']}")
        filename = source_eye.name
        target_eye = args.out / "eye" / row["split"] / row["class"] / filename
        target_mouth = args.out / "mouth" / row["split"] / row["class"] / filename
        link_modes[f"eye/{link_or_copy(source_eye, target_eye)}"] += 1
        link_modes[f"mouth/{link_or_copy(source_mouth, target_mouth)}"] += 1
        out_rows.append({
            **row,
            "eye_path": str(target_eye.relative_to(PROJECT_ROOT)),
            "mouth_path": str(target_mouth.relative_to(PROJECT_ROOT)),
        })

    args.new_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.new_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)

    counts = Counter((row["split"], row["class"]) for row in out_rows)
    participants: dict[str, set[str]] = defaultdict(set)
    for row in out_rows:
        participants[row["split"]].add(row["participant"])
    summary = {
        "source_manifest": str(args.manifest),
        "out": str(args.out),
        "manifest": str(args.new_manifest),
        "val_participants": sorted(val_participants),
        "test_participants": sorted(test_participants),
        "counts": {
            f"{split}/{name}": counts[(split, name)]
            for split in ("train", "val", "test") for name in CLASS_NAMES
        },
        "participants": {split: sorted(values) for split, values in participants.items()},
        "rows": len(out_rows),
        "link_modes": dict(link_modes),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Re-split dataset built")
    for split in ("train", "val", "test"):
        print(f"  {split:<5} " + "  ".join(
            f"{name}={counts[(split, name)]:5d}" for name in CLASS_NAMES
        ))
    print(f"  participants: {summary['participants']}")
    print(f"  manifest: {args.new_manifest}")
    print(f"  summary:  {args.summary}")


if __name__ == "__main__":
    main()
