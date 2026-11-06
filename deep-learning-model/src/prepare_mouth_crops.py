"""Build isolated mouth crops (yawn / no-yawn) from the DMD face crops.

The mouth branch of the dual-crop model only sees the lower face, so glasses and
the upper-face appearance cannot influence the yawn prediction.

Source: the already-prepared face crops in ``data/`` (``dataset_manifest.csv``,
source = dmd). Each crop is passed through MediaPipe Face Landmarker and the
mouth region is cut with the same geometry used at inference
(``regions.mouth_region``), then resized to ``--img-size``.

Labels:
* ``yawn``    = dataset class ``yawning``
* ``no_yawn`` = dataset classes ``alert`` and ``drowsy``

Output::

    data_mouth/{train,val,test}/{yawn,no_yawn}/*.jpg
    outputs/mouth_manifest.csv
    outputs/mouth_summary.json

Example::

    python src/prepare_mouth_crops.py --overwrite
    python src/train.py --train-dir data_mouth/train --val-dir data_mouth/val \
        --cache-features --epochs 30 --class-weights \
        --checkpoint-dir checkpoints/mouth --output-dir outputs/mouth
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

import cv2

from config import FACE_LANDMARKER_PATH, IMG_SIZE, OUTPUT_DIR, PROJECT_ROOT
from regions import mouth_region

CLASS_NAMES = ("no_yawn", "yawn")  # alphabetical, matches ImageFolder order


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build mouth yawn/no-yawn crops from the DMD face dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--manifest", type=Path,
                        default=OUTPUT_DIR / "dataset_manifest.csv")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data_mouth")
    parser.add_argument("--out-manifest", type=Path,
                        default=OUTPUT_DIR / "mouth_manifest.csv")
    parser.add_argument("--out-summary", type=Path,
                        default=OUTPUT_DIR / "mouth_summary.json")
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--pad", type=float, default=0.55,
                        help="Margin around the mouth landmarks.")
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--limit", type=int, default=0, help="0 = all rows.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def fallback_mouth(image):
    """Lower-centre band of an already-cropped face."""
    height, width = image.shape[:2]
    return image[int(0.52 * height):int(0.98 * height),
                 int(0.18 * width):int(0.82 * width)]


def main() -> None:
    args = parse_args()
    rows = []
    missing = 0
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("source") != "dmd":
                continue
            source = PROJECT_ROOT / row["path"]
            if not source.is_file():
                missing += 1
                continue
            row["_source"] = source
            row["_class"] = "yawn" if row["class"] == "yawning" else "no_yawn"
            rows.append(row)

    if args.limit > 0:
        rows = rows[:args.limit]
    if not rows:
        raise SystemExit("No DMD rows to process.")

    if args.out.exists():
        if not args.overwrite:
            raise SystemExit(f"Output exists: {args.out} (use --overwrite)")
        import shutil

        shutil.rmtree(args.out)
    for split in ("train", "val", "test"):
        for class_name in CLASS_NAMES:
            (args.out / split / class_name).mkdir(parents=True, exist_ok=True)

    # Delay the import so the script fails on data errors before MediaPipe.
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    written = []
    landmark_ok = 0
    fallback = 0
    unreadable = 0
    counts: Counter = Counter()
    start = time.perf_counter()

    try:
        for position, row in enumerate(rows, start=1):
            image = cv2.imread(str(row["_source"]))
            if image is None:
                unreadable += 1
                continue

            crop = None
            used_fallback = False
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = detector.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            )
            if result.face_landmarks:
                landmarks = [(lm.x, lm.y) for lm in result.face_landmarks[0]]
                crop = mouth_region(image, landmarks, pad=args.pad)
            if crop is None:
                crop = fallback_mouth(image)
                fallback += 1
                used_fallback = True
            else:
                landmark_ok += 1

            crop = cv2.resize(crop, (args.img_size, args.img_size),
                              interpolation=cv2.INTER_AREA)
            target = (args.out / row["split"] / row["_class"]
                      / f"{row['_source'].stem}.jpg")
            ok, buffer = cv2.imencode(
                ".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality]
            )
            if not ok:
                unreadable += 1
                continue
            target.write_bytes(buffer.tobytes())
            counts[(row["split"], row["_class"])] += 1
            written.append({
                "path": str(target.relative_to(PROJECT_ROOT)),
                "class": row["_class"],
                "split": row["split"],
                "group": row["group"],
                "key": row["key"],
                "source_path": row["path"],
                "landmark_ok": int(not used_fallback),
            })

            if position % 1000 == 0:
                elapsed = time.perf_counter() - start
                print(f"  {position}/{len(rows)} images "
                      f"({position / max(elapsed, 1e-6):.0f} img/s)", flush=True)
    finally:
        detector.close()

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.out_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(written[0].keys()))
        writer.writeheader()
        writer.writerows(written)

    summary = {
        "source_manifest": str(args.manifest),
        "out": str(args.out),
        "img_size": args.img_size,
        "pad": args.pad,
        "rows": len(rows),
        "written": len(written),
        "missing_source_files": missing,
        "unreadable": unreadable,
        "landmark_ok": landmark_ok,
        "fallback_crop": fallback,
        "counts": {f"{split}/{name}": counts[(split, name)]
                   for split in ("train", "val", "test") for name in CLASS_NAMES},
        "seconds": round(time.perf_counter() - start, 1),
    }
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nMouth crops: {args.out}")
    for split in ("train", "val", "test"):
        row = "  ".join(f"{name}={counts[(split, name)]:5d}" for name in CLASS_NAMES)
        print(f"  {split:<5} {row}")
    print(f"  landmarks OK: {landmark_ok}/{len(written)} | fallback: {fallback} | "
          f"missing sources: {missing} | unreadable: {unreadable}")
    print(f"  manifest: {args.out_manifest}")
    print(f"  summary:  {args.out_summary}")


if __name__ == "__main__":
    main()
