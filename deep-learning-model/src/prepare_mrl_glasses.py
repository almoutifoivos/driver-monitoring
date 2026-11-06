"""Build an eyes-open/closed dataset from the MRL Eye Dataset glasses subset.

The MRL filenames encode the metadata::

    s0001_00922_0_1_0_2_0_01.png
    subject  frame  gender glasses eye_state reflections lighting sensor

* gender: 0 = man, 1 = woman
* glasses: 0 = no, 1 = yes
* eye_state: 0 = closed, 1 = open

By default only ``glasses == 1`` images are used (``--include-no-glasses`` keeps
everything), and the split is done **by subject** so no person appears in both
train and validation. Images are hard-linked into the output ImageFolder layout
so the 84k-image MRL folder is not duplicated on disk (copy fallback if the
filesystem refuses links).

Example::

    python src/prepare_mrl_glasses.py
    python src/train.py --train-dir data_mrl_glasses/train \
        --val-dir data_mrl_glasses/val --cache-features --epochs 30 \
        --class-weights --checkpoint-dir checkpoints/eyes_glasses \
        --output-dir outputs/eyes_glasses
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

from config import OUTPUT_DIR, PROJECT_ROOT

DEFAULT_SOURCE = PROJECT_ROOT / "data_eyes" / "mrlEyes_2018_01"
DEFAULT_OUT = PROJECT_ROOT / "data_mrl_glasses"
CLASS_NAMES = ("closed", "open")  # alphabetical, matches ImageFolder order


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an open/closed eye dataset from the MRL Eye Dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path,
                        default=OUTPUT_DIR / "mrl_glasses_manifest.csv")
    parser.add_argument("--summary", type=Path,
                        default=OUTPUT_DIR / "mrl_glasses_summary.json")
    parser.add_argument("--val-frac", type=float, default=0.2,
                        help="Fraction of subjects held out for validation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-no-glasses", action="store_true",
                        help="Use all MRL images instead of only glasses==1.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Delete the output folder first.")
    return parser.parse_args()


def parse_name(path: Path) -> dict | None:
    parts = path.stem.split("_")
    if len(parts) < 8:
        return None
    try:
        return {
            "subject": parts[0],
            "index": parts[1],
            "gender": int(parts[2]),
            "glasses": int(parts[3]),
            "state": int(parts[4]),
            "reflections": int(parts[5]),
            "lighting": int(parts[6]),
            "sensor": int(parts[7]),
        }
    except ValueError:
        return None


def link_or_copy(source: Path, target: Path) -> str:
    try:
        os.link(source, target)
        return "link"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def main() -> None:
    args = parse_args()
    if not args.source.is_dir():
        raise SystemExit(f"MRL folder not found: {args.source}")

    images = sorted(args.source.glob("*/*.png"))
    if not images:
        raise SystemExit(f"No PNG images under {args.source}")

    records: list[dict] = []
    skipped = 0
    for path in images:
        meta = parse_name(path)
        if meta is None or meta["state"] not in (0, 1):
            skipped += 1
            continue
        if not args.include_no_glasses and meta["glasses"] != 1:
            continue
        meta["path"] = str(path)
        meta["class"] = CLASS_NAMES[meta["state"]]  # 0 closed, 1 open
        records.append(meta)

    if not records:
        raise SystemExit("No images matched the filters.")

    subjects = sorted({record["subject"] for record in records})
    rng = random.Random(args.seed)
    rng.shuffle(subjects)
    n_val = max(1, int(round(len(subjects) * args.val_frac)))
    val_subjects = set(subjects[:n_val])

    for record in records:
        record["split"] = "val" if record["subject"] in val_subjects else "train"

    if args.out.exists():
        if not args.overwrite:
            raise SystemExit(f"Output exists: {args.out} (use --overwrite)")
        shutil.rmtree(args.out)
    for split in ("train", "val"):
        for class_name in CLASS_NAMES:
            (args.out / split / class_name).mkdir(parents=True, exist_ok=True)

    modes: Counter = Counter()
    writable: list[dict] = []
    for position, record in enumerate(records, start=1):
        source = Path(record["path"])
        target = args.out / record["split"] / record["class"] / source.name
        modes[link_or_copy(source, target)] += 1
        writable.append({
            "path": str(target),
            "class": record["class"],
            "split": record["split"],
            "subject": record["subject"],
            "gender": record["gender"],
            "glasses": record["glasses"],
        })
        if position % 5000 == 0:
            print(f"  {position}/{len(records)} images", flush=True)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(writable[0].keys()))
        writer.writeheader()
        writer.writerows(writable)

    counts = Counter((row["split"], row["class"]) for row in writable)
    gender_counts = Counter((row["gender"], row["class"]) for row in writable)
    summary = {
        "source": str(args.source),
        "out": str(args.out),
        "glasses_only": not args.include_no_glasses,
        "subjects_total": len(subjects),
        "subjects_val": sorted(val_subjects),
        "images": len(writable),
        "skipped": skipped,
        "counts": {f"{split}/{name}": counts[(split, name)]
                   for split in ("train", "val") for name in CLASS_NAMES},
        "gender_open_closed": {f"gender{gender}/{name}": count
                               for (gender, name), count in sorted(gender_counts.items())},
        "link_modes": dict(modes),
        "val_fraction": args.val_frac,
        "seed": args.seed,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nDataset: {args.out}")
    for split in ("train", "val"):
        row = "  ".join(f"{name}={counts[(split, name)]:5d}" for name in CLASS_NAMES)
        print(f"  {split:<5} {row}")
    print(f"  subjects: {len(subjects)} total, {n_val} validation")
    print(f"  files: {dict(modes)}")
    print(f"  manifest: {args.manifest}")
    print(f"  summary:  {args.summary}")


if __name__ == "__main__":
    main()
