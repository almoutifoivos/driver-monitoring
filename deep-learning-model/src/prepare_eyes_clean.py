"""Rebuild the DMD eye dataset with the driver-state participant split.

The original ``data_eyes`` split was assigned independently of the 4-class
driver-state split, which put gE_29 in the eye **training** set. That leaked the
test participant into the eye branch. This script re-links the same crops using
the split from ``dataset_manifest.csv``:

* train: dmd train participants
* val:   dmd val participants
* test:  dmd test participants (gB_9, gE_29)

Output::

    data_eyes_clean/{train,val,test}/{closed,open}/*.jpg
    outputs/eyes_clean_manifest.csv
    outputs/eyes_clean_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from config import OUTPUT_DIR, PROJECT_ROOT

CLASS_NAMES = ("closed", "open")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild the eye dataset with the driver-state split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--eyes-manifest", type=Path,
                        default=OUTPUT_DIR / "eyes_manifest.csv")
    parser.add_argument("--dataset-manifest", type=Path,
                        default=OUTPUT_DIR / "dataset_manifest.csv")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data_eyes_clean")
    parser.add_argument("--out-manifest", type=Path,
                        default=OUTPUT_DIR / "eyes_clean_manifest.csv")
    parser.add_argument("--out-summary", type=Path,
                        default=OUTPUT_DIR / "eyes_clean_summary.json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def link_or_copy(source: Path, target: Path) -> str:
    try:
        os.link(source, target)
        return "link"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def main() -> None:
    args = parse_args()
    split_by_group: dict[str, str] = {}
    with args.dataset_manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("group", "").startswith("dmd_"):
                split_by_group[row["group"]] = row["split"]

    rows = list(csv.DictReader(open(args.eyes_manifest, newline="", encoding="utf-8")))
    if not rows:
        raise SystemExit(f"No rows in {args.eyes_manifest}")

    if args.out.exists():
        if not args.overwrite:
            raise SystemExit(f"Output exists: {args.out} (use --overwrite)")
        shutil.rmtree(args.out)
    for split in ("train", "val", "test"):
        for class_name in CLASS_NAMES:
            (args.out / split / class_name).mkdir(parents=True, exist_ok=True)

    written = []
    modes: Counter = Counter()
    counts: Counter = Counter()
    skipped = 0
    for row in rows:
        group = row["group"]  # eye_gB_9
        participant = group.replace("eye_", "", 1)
        main_group = f"dmd_{participant}"
        split = split_by_group.get(main_group)
        if split is None:
            print(f"  WARNING: no driver-state split for {group}; skipping")
            skipped += 1
            continue
        source = PROJECT_ROOT / row["path"]
        if not source.is_file():
            skipped += 1
            continue
        target = args.out / split / row["class"] / source.name
        modes[link_or_copy(source, target)] += 1
        counts[(split, row["class"])] += 1
        written.append({
            "path": str(target.relative_to(PROJECT_ROOT)),
            "class": row["class"],
            "split": split,
            "group": main_group,
            "source_path": row["path"],
        })

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.out_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(written[0].keys()))
        writer.writeheader()
        writer.writerows(written)

    summary = {
        "eyes_manifest": str(args.eyes_manifest),
        "dataset_manifest": str(args.dataset_manifest),
        "out": str(args.out),
        "rows": len(rows),
        "written": len(written),
        "skipped": skipped,
        "counts": {f"{split}/{name}": counts[(split, name)]
                   for split in ("train", "val", "test") for name in CLASS_NAMES},
        "link_modes": dict(modes),
    }
    args.out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nClean eye dataset: {args.out}")
    for split in ("train", "val", "test"):
        row = "  ".join(f"{name}={counts[(split, name)]:5d}" for name in CLASS_NAMES)
        print(f"  {split:<5} {row}")
    print(f"  files: {dict(modes)} | skipped: {skipped}")
    print(f"  manifest: {args.out_manifest}")
    print(f"  summary:  {args.out_summary}")


if __name__ == "__main__":
    main()
