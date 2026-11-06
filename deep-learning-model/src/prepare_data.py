"""Build a driver-state dataset from public sources.

Sources supported:

* **DDD** (Driver Drowsiness Dataset) — Parquet export on Hugging Face.
  ``akahana/Driver-Drowsiness-Dataset``: Drowsy -> ``drowsy``, Non Drowsy -> ``alert``.
* **StateFarm / Kaggle Distracted Driver** — ``imgs/train/c0..c9`` inside the ZIP.
  ``c0`` -> ``alert``, ``c1..c9`` -> ``distracted``. Split by driver subject.
* **YawDD** — optional. Needs the videos extracted from the IEEE DataPort archive.
  ``*Yawning*`` videos -> ``yawning``, ``*Talking*``/``*Normal*`` -> ``alert``.
  (Dash-camera videos contain all behaviours in one file and are skipped because
  they are not frame-labelled.)

For every image the driver's face is detected with MediaPipe, cropped square with
a margin, resized to 224px, and saved. Near-duplicate frames are removed with a
64-bit difference hash, and the train/val/test split is grouped by subject/video
when that metadata exists.

Example::

    python src/prepare_data.py
    python src/prepare_data.py --max-per-class 8000 --workers 6
    python src/prepare_data.py --yawdd-dir raw/yawdd
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import multiprocessing as mp
import os
import random
import shutil
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

from config import (
    CLASS_NAMES,
    CROP_MARGIN,
    DATA_DIR,
    FACE_LANDMARKER_PATH,
    IMG_SIZE,
    OUTPUT_DIR,
    SEED,
)

# --------------------------------------------------------------------------- #
# Raw item description
# --------------------------------------------------------------------------- #


@dataclass
class Item:
    data: bytes
    class_name: str
    source: str
    key: str
    group: Optional[str] = None
    fallback_whole: bool = False
    index: int = -1


# --------------------------------------------------------------------------- #
# Source readers
# --------------------------------------------------------------------------- #


def iter_ddd(root: Path, limit: Optional[int] = None) -> Iterator[Item]:
    """Parquet export of the Driver Drowsiness Dataset (label 0=drowsy)."""
    import pyarrow.parquet as pq

    files = sorted((root / "data").glob("*.parquet"))
    if not files:
        files = sorted(root.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No DDD parquet files under {root}")

    emitted = 0
    for file in files:
        parquet = pq.ParquetFile(file)
        for batch in parquet.iter_batches(batch_size=64, columns=["image", "label"]):
            columns = batch.to_pydict()
            for image, label in zip(columns["image"], columns["label"]):
                if limit is not None and emitted >= limit:
                    return
                yield Item(
                    data=image["bytes"],
                    class_name="drowsy" if int(label) == 0 else "alert",
                    source="ddd",
                    key=f"{file.stem}:{emitted}",
                    fallback_whole=True,  # DDD images are already tight face crops
                )
                emitted += 1


def iter_statefarm(
    zip_path: Path,
    limit: Optional[int] = None,
    exclude_classes: Sequence[str] = (),
) -> Iterator[Item]:
    """StateFarm distracted-driver images from the Kaggle ZIP.

    ``c0`` (safe driving) is normally excluded: StateFarm is filmed from the
    passenger side, so its "alert" frames are side profiles and conflict with
    the frontal dashcam definition of ``alert``.
    """
    if not zip_path.is_file():
        raise FileNotFoundError(f"StateFarm ZIP not found: {zip_path}")

    excluded = {name.lower() for name in exclude_classes}

    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()

        # subject id per (class, image) when the CSV is available
        subjects: Dict[Tuple[str, str], str] = {}
        csv_name = next((n for n in names if n.endswith("driver_imgs_list.csv")), None)
        if csv_name:
            text = archive.read(csv_name).decode("utf-8")
            for row in csv.DictReader(io.StringIO(text)):
                subjects[(row["classname"], row["img"])] = row["subject"]

        emitted = 0
        for name in names:
            parts = name.split("/")
            if len(parts) < 4 or parts[-3] != "train":
                continue
            class_folder = parts[-2]
            if not (class_folder.startswith("c") and class_folder[1:].isdigit()):
                continue
            if class_folder.lower() in excluded:
                continue
            if limit is not None and emitted >= limit:
                return

            subject = subjects.get((class_folder, parts[-1]))
            yield Item(
                data=archive.read(name),
                class_name="alert" if class_folder == "c0" else "distracted",
                source="statefarm",
                key=name,
                group=f"statefarm_{subject}" if subject else None,
            )
            emitted += 1


def iter_yawdd(root: Path, frames_per_second: float = 2.0, limit: Optional[int] = None) -> Iterator[Item]:
    """YawDD videos labelled by filename (Yawning / Talking / Normal)."""
    import cv2

    if not root.is_dir():
        raise FileNotFoundError(f"YawDD directory not found: {root}")

    videos = sorted(
        path for path in root.rglob("*")
        if path.suffix.lower() in (".avi", ".mp4", ".mov", ".mkv")
    )
    if not videos:
        raise FileNotFoundError(
            f"No YawDD videos under {root}. Extract YawDD.rar.gz first "
            "(the IEEE DataPort archive contains Mirror/ and Dash/ folders)."
        )

    emitted = 0
    for video in videos:
        name = video.stem.lower()
        if "yawning" in name:
            class_name = "yawning"
        elif "talking" in name or "normal" in name:
            class_name = "alert"
        else:
            print(f"  skipping unlabelled YawDD video: {video.name}")
            continue

        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            print(f"  WARNING: could not open {video}")
            continue
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps / max(frames_per_second, 0.1))))

        frame_index = 0
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                if frame_index % step == 0:
                    if limit is not None and emitted >= limit:
                        return
                    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    if ok:
                        yield Item(
                            data=buffer.tobytes(),
                            class_name=class_name,
                            source="yawdd",
                            key=f"{video.stem}:{frame_index}",
                            group=f"yawdd_{video.stem}",
                        )
                        emitted += 1
                frame_index += 1
        finally:
            capture.release()


def iter_dmd(
    root: Path,
    fps: float = 5.0,
    closure_seconds: float = 0.8,
    limit: Optional[int] = None,
) -> Iterator[Item]:
    """DMD drowsiness subset: RGB face camera + frame-level OpenLABEL annotations.

    Mapping per frame (priority order):

    * yawning intervals -> ``yawning``
    * an eye closure whose fully-closed part lasts >= ``closure_seconds`` ->
      ``drowsy`` (the whole blink event is labelled, so closing/opening frames
      are included too)
    * other closures/blinks -> ignored (a short blink must not teach "drowsy")
    * open eyes outside closures -> ``alert``

    DMD annotates long closures inside ``blinks/blinking`` as well, so the
    duration test is applied to ``eyes_state/close`` intervals.
    """
    import cv2
    import json

    if not root.is_dir():
        raise FileNotFoundError(f"DMD directory not found: {root}")

    annotations = sorted(root.rglob("*_ann_drowsiness.json"))
    if not annotations:
        raise FileNotFoundError(f"No DMD drowsiness annotations under {root}")

    emitted = 0
    class_names = {0: "alert", 1: "drowsy", 2: "yawning"}

    for annotation_path in annotations:
        video_path = annotation_path.with_name(
            annotation_path.name.replace("_rgb_ann_drowsiness.json", "_rgb_face.mp4")
        )
        if not video_path.is_file():
            print(f"  WARNING: missing face video for {annotation_path.name}")
            continue

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            print(f"  WARNING: could not open {video_path.name}")
            continue
        video_fps = capture.get(cv2.CAP_PROP_FPS) or 29.76

        data = json.loads(annotation_path.read_text(encoding="utf-8"))["openlabel"]
        frame_end = int(data["frame_intervals"][0]["frame_end"])
        intervals = {a["type"]: a.get("frame_intervals", []) for a in data["actions"].values()}

        label = np.full(frame_end + 1, -1, dtype=np.int8)  # -1 = ignore
        for interval in intervals.get("eyes_state/open", []):
            label[max(0, interval["frame_start"]):min(frame_end, interval["frame_end"]) + 1] = 0

        blinks = intervals.get("blinks/blinking", [])
        for interval in blinks:
            label[max(0, interval["frame_start"]):min(frame_end, interval["frame_end"]) + 1] = -1

        for interval in intervals.get("eyes_state/close", []):
            start = max(0, interval["frame_start"])
            end = min(frame_end, interval["frame_end"])
            if end < start:
                continue
            duration = (end - start + 1) / video_fps
            if duration < closure_seconds:
                continue
            host = next(
                (b for b in blinks if b["frame_start"] <= start and b["frame_end"] >= end),
                None,
            )
            target = host or interval
            label[max(0, target["frame_start"]):min(frame_end, target["frame_end"]) + 1] = 1

        for name in ("yawning/Yawning with hand", "yawning/Yawning without hand"):
            for interval in intervals.get(name, []):
                label[max(0, interval["frame_start"]):min(frame_end, interval["frame_end"]) + 1] = 2

        relative = annotation_path.relative_to(root).parts
        group = "dmd_" + "_".join(relative[:2]) if len(relative) >= 2 else f"dmd_{annotation_path.stem}"
        step = max(1, int(round(video_fps / max(fps, 0.1))))

        index = 0
        try:
            while True:
                success, frame = capture.read()
                if not success or index > frame_end:
                    break
                if index % step == 0:
                    class_id = int(label[index])
                    if class_id >= 0:
                        if limit is not None and emitted >= limit:
                            return
                        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                        if ok:
                            yield Item(
                                data=buffer.tobytes(),
                                class_name=class_names[class_id],
                                source="dmd",
                                key=f"{group}:{annotation_path.stem}:{index}",
                                group=group,
                            )
                            emitted += 1
                index += 1
        finally:
            capture.release()


# --------------------------------------------------------------------------- #
# Face cropping worker
# --------------------------------------------------------------------------- #


def _dhash(image: Image.Image, hash_size: int = 8) -> int:
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
MOUTH = (61, 37, 13, 291, 14, 84)


def _eye_aspect_ratio(points: Sequence[Tuple[float, float]], indices: Sequence[int]) -> float:
    p1, p2, p3, p4, p5, p6 = (points[index] for index in indices)
    horizontal = ((p1[0] - p4[0]) ** 2 + (p1[1] - p4[1]) ** 2) ** 0.5
    vertical_1 = ((p2[0] - p6[0]) ** 2 + (p2[1] - p6[1]) ** 2) ** 0.5
    vertical_2 = ((p3[0] - p5[0]) ** 2 + (p3[1] - p5[1]) ** 2) ** 0.5
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


class _ImageProcessor:
    def __init__(self, model_path: Path, staging: Path, img_size: int, min_face: int, margin: float) -> None:
        os.environ.setdefault("GLOG_minloglevel", "2")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import cv2

        from face import FaceLocator

        self.cv2 = cv2
        self.locator = FaceLocator(model_path, margin=margin)
        self.staging = staging
        self.img_size = img_size
        self.min_face = min_face

    def process(self, item: Item) -> Dict[str, object]:
        result: Dict[str, object] = {
            "status": "error",
            "class": item.class_name,
            "source": item.source,
            "group": item.group,
            "key": item.key,
        }
        try:
            image = Image.open(io.BytesIO(item.data))
            image = ImageOps.exif_transpose(image).convert("RGB")

            bgr = self.cv2.cvtColor(np.asarray(image), self.cv2.COLOR_RGB2BGR)
            box = self.locator.largest_face(bgr)
        except Exception as error:  # noqa: BLE001 - corrupt image in a public dataset
            result["status"] = "decode_error"
            result["detail"] = str(error)[:120]
            return result

        if box is None:
            if not item.fallback_whole:
                result["status"] = "no_face"
                return result
            width, height = image.size
            side = min(width, height)
            left = (width - side) // 2
            top = (height - side) // 2
            crop = image.crop((left, top, left + side, top + side))
        else:
            crop = image.crop(box)

        if min(crop.size) < self.min_face:
            result["status"] = "too_small"
            return result

        crop = crop.resize((self.img_size, self.img_size), Image.LANCZOS)
        result["hash"] = _dhash(crop)

        landmarks = self.locator.last_landmarks
        if landmarks and len(landmarks) > max(RIGHT_EYE + MOUTH):
            # Pixel-space ratios so MAR is independent of frame aspect ratio.
            width, height = image.size
            points = [(x * width, y * height) for x, y in landmarks]
            result["ear"] = float(
                (
                    _eye_aspect_ratio(points, LEFT_EYE)
                    + _eye_aspect_ratio(points, RIGHT_EYE)
                )
                / 2.0
            )
            result["mar"] = float(_eye_aspect_ratio(points, MOUTH))

        destination = self.staging / item.class_name / f"{item.source}_{item.index:08d}.jpg"
        destination.parent.mkdir(parents=True, exist_ok=True)
        crop.save(destination, "JPEG", quality=92, optimize=True)

        result["status"] = "ok"
        result["path"] = str(destination)
        return result


_WORKER: Optional[_ImageProcessor] = None


def _init_worker(model_path: str, staging: str, img_size: int, min_face: int, margin: float) -> None:
    global _WORKER
    _WORKER = _ImageProcessor(Path(model_path), Path(staging), img_size, min_face, margin)


def _process(item: Item) -> Dict[str, object]:
    if _WORKER is None:
        raise RuntimeError("worker not initialised")
    return _WORKER.process(item)


# --------------------------------------------------------------------------- #
# Deduplication and splitting
# --------------------------------------------------------------------------- #


class Deduper:
    """Hamming-distance dedupe over 64-bit difference hashes.

    Candidates are looked up through four 16-bit buckets, so the comparison stays
    near-linear for tens of thousands of images.
    """

    def __init__(self, threshold: int = 2) -> None:
        self.threshold = threshold
        self.hashes: List[int] = []
        self.buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    def is_duplicate(self, value: int) -> bool:
        candidates = set()
        for shift in (0, 16, 32, 48):
            candidates.update(self.buckets[(shift, (value >> shift) & 0xFFFF)])
        return any((value ^ self.hashes[index]).bit_count() <= self.threshold for index in candidates)

    def add(self, value: int) -> None:
        index = len(self.hashes)
        self.hashes.append(value)
        for shift in (0, 16, 32, 48):
            self.buckets[(shift, (value >> shift) & 0xFFFF)].append(index)


def _hash_clusters(hashes: List[int], threshold: int) -> List[List[int]]:
    """Group indices whose 64-bit dHashes are within ``threshold`` bits."""
    parent = list(range(len(hashes)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for index, value in enumerate(hashes):
        candidates = set()
        for shift in (0, 16, 32, 48):
            candidates.update(buckets[(shift, (value >> shift) & 0xFFFF)])
        for other in candidates:
            if (value ^ hashes[other]).bit_count() <= threshold:
                union(index, other)
        for shift in (0, 16, 32, 48):
            buckets[(shift, (value >> shift) & 0xFFFF)].append(index)

    grouped: Dict[int, List[int]] = defaultdict(list)
    for index in range(len(hashes)):
        grouped[find(index)].append(index)
    return list(grouped.values())


def assign_splits(
    samples: List[Dict[str, object]],
    val_fraction: float,
    test_fraction: float,
    seed: int,
    cluster_threshold: int = 6,
) -> None:
    """Group-aware, per-class split assignment (mutates ``samples``).

    * Items with a ``group`` (StateFarm subject, YawDD video) are split as a unit.
    * Ungrouped items are clustered by perceptual-hash similarity first, so
      near-identical consecutive frames of the same DDD video never straddle a
      split boundary (which would leak the validation set).
    """
    rng = random.Random(seed)

    # Whole groups (participants/subjects) are assigned per source, so each
    # dataset keeps its class balance across train/val/test.
    by_source: Dict[str, Dict[str, List[Dict[str, object]]]] = defaultdict(lambda: defaultdict(list))
    for sample in samples:
        if sample.get("group"):
            by_source[str(sample.get("source", ""))][str(sample["group"])].append(sample)

    for source in sorted(by_source):
        grouped = by_source[source]
        groups = list(grouped)
        rng.shuffle(groups)
        groups.sort(key=lambda name: len(grouped[name]), reverse=True)
        group_total = sum(len(grouped[name]) for name in groups)
        group_targets = {
            "train": group_total * (1.0 - val_fraction - test_fraction),
            "val": group_total * val_fraction,
            "test": group_total * test_fraction,
        }
        group_assigned = {"train": 0, "val": 0, "test": 0}
        for name in groups:
            split = max(group_assigned, key=lambda key: group_targets[key] - group_assigned[key])
            for sample in grouped[name]:
                sample["split"] = split
            group_assigned[split] += len(grouped[name])

    ungrouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for sample in samples:
        if "split" not in sample:
            ungrouped[str(sample["class"])].append(sample)

    for class_name, members in sorted(ungrouped.items()):
        if cluster_threshold <= 0:
            clusters = [[index] for index in range(len(members))]
            rng.shuffle(clusters)
        else:
            clusters = _hash_clusters([int(sample["hash"]) for sample in members], cluster_threshold)
            rng.shuffle(clusters)
            clusters.sort(key=len, reverse=True)

        total = len(members)
        targets = {
            "train": total * (1.0 - val_fraction - test_fraction),
            "val": total * val_fraction,
            "test": total * test_fraction,
        }
        assigned = {"train": 0, "val": 0, "test": 0}
        assignments: List[Tuple[List[int], str]] = []

        for cluster in clusters:
            split = max(assigned, key=lambda name: targets[name] - assigned[name])
            assignments.append((cluster, split))
            assigned[split] += len(cluster)

        # Guarantee every split receives at least one cluster when possible.
        if cluster_threshold > 0 and len(clusters) >= 3:
            for split in ("val", "test"):
                if assigned[split] == 0:
                    for position, (cluster, owner) in enumerate(assignments):
                        if owner == "train" and len(cluster) < total:
                            assignments[position] = (cluster, split)
                            assigned["train"] -= len(cluster)
                            assigned[split] += len(cluster)
                            break

        for cluster, split in assignments:
            for index in cluster:
                members[index]["split"] = split


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def existing_files(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for path in directory.rglob("*") if path.is_file() and path.name != ".gitkeep")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the driver-state dataset from public sources.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ddd", type=Path, default=Path("raw/DDD"))
    parser.add_argument("--statefarm", type=Path,
                        default=Path("raw/statefarm/Distracted-Driver-Detection-Dataset.zip"))
    parser.add_argument("--yawdd-dir", type=Path, default=Path("raw/yawdd"))
    parser.add_argument("--dmd-dir", type=Path, default=Path("raw/dmd/dmd"))
    parser.add_argument("--no-ddd", action="store_true")
    parser.add_argument("--no-statefarm", action="store_true")
    parser.add_argument("--no-yawdd", action="store_true")
    parser.add_argument("--no-dmd", action="store_true")
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--margin", type=float, default=CROP_MARGIN,
                        help="Extra context around the detected face (fraction of face size).")
    parser.add_argument("--statefarm-exclude", type=str, default="c0",
                        help="Comma-separated StateFarm classes to skip (c0=safe driving).")
    parser.add_argument("--max-per-class", type=int, default=12000)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--split-cluster-threshold", type=int, default=6,
                        help="dHash distance for grouping near-duplicate frames into one split "
                             "(0 = plain random split).")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dedupe-threshold", type=int, default=2,
                        help="Max Hamming distance between 64-bit dHashes (0 disables dedupe).")
    parser.add_argument("--min-face", type=int, default=56,
                        help="Discard face crops smaller than this many pixels.")
    parser.add_argument("--yawdd-fps", type=float, default=2.0,
                        help="Frames per second sampled from YawDD videos.")
    parser.add_argument("--dmd-fps", type=float, default=5.0,
                        help="Frames per second sampled from DMD face videos.")
    parser.add_argument("--dmd-closure-seconds", type=float, default=0.8,
                        help="Fully-closed eye duration that makes a DMD closure 'drowsy'.")
    parser.add_argument("--dmd-yaw-min-mar", type=float, default=0.30,
                        help="Keep a DMD yawning frame only if the mouth is open (MAR above this).")
    parser.add_argument("--dmd-alert-max-mar", type=float, default=0.35,
                        help="Drop DMD alert frames with a wide-open mouth (smiling/laughing).")
    parser.add_argument("--yaw-min-mar", type=float, default=0.30,
                        help="Keep a YawDD yawning frame only if MAR exceeds this value.")
    parser.add_argument("--yawdd-alert-max-mar", type=float, default=0.30,
                        help="Drop open-mouth YawDD alert frames above this MAR (talking).")
    parser.add_argument("--limit-per-source", type=int, default=None,
                        help="Debug: cap the number of raw items read per source.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Delete existing train/val/test folders in --out first.")
    return parser.parse_args()


def iter_items(args: argparse.Namespace) -> Iterator[Item]:
    if not args.no_dmd:
        yield from iter_dmd(
            args.dmd_dir,
            fps=args.dmd_fps,
            closure_seconds=args.dmd_closure_seconds,
            limit=args.limit_per_source,
        )
    if not args.no_ddd:
        yield from iter_ddd(args.ddd, limit=args.limit_per_source)
    if not args.no_statefarm:
        excluded = [name.strip() for name in args.statefarm_exclude.split(",") if name.strip()]
        yield from iter_statefarm(args.statefarm, limit=args.limit_per_source, exclude_classes=excluded)
    if not args.no_yawdd and args.yawdd_dir.is_dir():
        video_suffixes = {".avi", ".mp4", ".mov", ".mkv"}
        if any(path.suffix.lower() in video_suffixes for path in args.yawdd_dir.rglob("*") if path.is_file()):
            yield from iter_yawdd(args.yawdd_dir, frames_per_second=args.yawdd_fps,
                                  limit=args.limit_per_source)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    for split in ("train", "val", "test"):
        if existing_files(args.out / split):
            if not args.overwrite:
                raise SystemExit(
                    f"{args.out / split} already contains images. Re-run with --overwrite to rebuild."
                )
            shutil.rmtree(args.out / split)
        (args.out / split).mkdir(parents=True, exist_ok=True)

    staging = args.out / "_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    print("Reading sources and cropping faces...")
    print(f"  device: CPU, workers: {args.workers}, image size: {args.img_size}")

    stats: Dict[str, int] = defaultdict(int)
    kept: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    seen: Dict[str, int] = defaultdict(int)
    deduper = Deduper(threshold=args.dedupe_threshold)

    def indexed_items() -> Iterator[Item]:
        for index, item in enumerate(iter_items(args)):
            item.index = index
            yield item

    pool = mp.Pool(
        processes=max(1, args.workers),
        initializer=_init_worker,
        initargs=(str(FACE_LANDMARKER_PATH), str(staging), args.img_size, args.min_face, args.margin),
    )

    start = time.perf_counter()
    try:
        for processed, result in enumerate(pool.imap_unordered(_process, indexed_items(), chunksize=4), start=1):
            status = result["status"]
            stats[str(status)] += 1
            class_name = str(result["class"])
            seen[class_name] += 1

            if status != "ok":
                continue

            # DMD yawn intervals include closed-mouth edges; keep only open-mouth
            # frames for yawning, and drop open-mouth alert frames (smiles/laughs).
            if result["source"] == "dmd" and result.get("mar") is not None:
                mar = float(result["mar"])
                if result["class"] == "yawning" and mar < args.dmd_yaw_min_mar:
                    Path(str(result["path"])).unlink(missing_ok=True)
                    stats["dmd_yawn_filtered"] += 1
                    continue
                if result["class"] == "alert" and mar > args.dmd_alert_max_mar:
                    Path(str(result["path"])).unlink(missing_ok=True)
                    stats["dmd_alert_filtered"] += 1
                    continue

            # YawDD labels are video-level: filter with the mouth-aspect ratio so
            # "yawning" only keeps open-mouth frames and "alert" drops open-mouth
            # talking frames.
            if result["source"] == "yawdd" and result.get("mar") is not None:
                mar = float(result["mar"])
                if result["class"] == "yawning" and mar < args.yaw_min_mar:
                    Path(str(result["path"])).unlink(missing_ok=True)
                    stats["yaw_filtered"] += 1
                    continue
                if result["class"] == "alert" and mar > args.yawdd_alert_max_mar:
                    Path(str(result["path"])).unlink(missing_ok=True)
                    stats["talk_filtered"] += 1
                    continue

            digest = int(result["hash"])  # type: ignore[arg-type]
            if args.dedupe_threshold > 0 and deduper.is_duplicate(digest):
                Path(str(result["path"])).unlink(missing_ok=True)
                stats["duplicate"] += 1
                continue
            if args.dedupe_threshold > 0:
                deduper.add(digest)

            bucket = kept[class_name]
            if len(bucket) < args.max_per_class:
                bucket.append(result)
            else:
                replace_at = random.randrange(seen[class_name])
                if replace_at < args.max_per_class:
                    Path(str(bucket[replace_at]["path"])).unlink(missing_ok=True)
                    bucket[replace_at] = result
                else:
                    Path(str(result["path"])).unlink(missing_ok=True)
                stats["capped"] += 1

            if processed % 500 == 0:
                print(f"  processed {processed}: " + ", ".join(f"{k}={v}" for k, v in sorted(stats.items())),
                      flush=True)
    finally:
        pool.close()
        pool.join()

    samples = [sample for members in kept.values() for sample in members]
    if not samples:
        raise SystemExit("No usable images were produced. Check the source paths and logs.")

    assign_splits(samples, args.val_frac, args.test_frac, args.seed,
                  cluster_threshold=args.split_cluster_threshold)

    for sample in samples:
        source_path = Path(str(sample["path"]))
        destination = args.out / str(sample["split"]) / str(sample["class"]) / source_path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source_path), destination)
        sample["path"] = str(destination)

    shutil.rmtree(staging, ignore_errors=True)

    # Drop scaffolded class folders that received no samples (e.g. yawning).
    for split in ("train", "val", "test"):
        for class_dir in (args.out / split).iterdir():
            if class_dir.is_dir() and not any(class_dir.glob("*.jpg")):
                shutil.rmtree(class_dir)

    manifest_path = OUTPUT_DIR / "dataset_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["path", "class", "split", "source", "group", "hash", "ear", "mar", "key"],
            extrasaction="ignore",
        )
        writer.writeheader()
        for sample in sorted(samples, key=lambda s: (str(s["split"]), str(s["class"]), str(s["path"]))):
            writer.writerow(sample)

    summary: Dict[str, object] = {
        "sources": {
            "dmd": None if args.no_dmd else str(args.dmd_dir),
            "ddd": None if args.no_ddd else str(args.ddd),
            "statefarm": None if args.no_statefarm else str(args.statefarm),
            "yawdd": None if args.no_yawdd else str(args.yawdd_dir),
        },
        "img_size": args.img_size,
        "crop_margin": args.margin,
        "statefarm_excluded": args.statefarm_exclude,
        "max_per_class": args.max_per_class,
        "classes": {
            class_name: {
                "total": sum(1 for s in samples if s["class"] == class_name),
                "train": sum(1 for s in samples if s["class"] == class_name and s["split"] == "train"),
                "val": sum(1 for s in samples if s["class"] == class_name and s["split"] == "val"),
                "test": sum(1 for s in samples if s["class"] == class_name and s["split"] == "test"),
            }
            for class_name in sorted(kept)
        },
        "stats": dict(stats),
        "samples": len(samples),
        "manifest": str(manifest_path),
    }
    summary_path = OUTPUT_DIR / "dataset_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("\nDataset built:")
    for class_name, counts in summary["classes"].items():  # type: ignore[union-attr]
        print(f"  {class_name:<12} total={counts['total']:<6} "
              f"train={counts['train']:<6} val={counts['val']:<6} test={counts['test']}")
    print(f"  skipped/filtered: " + ", ".join(
        f"{k}={v}" for k, v in sorted(stats.items()) if k != "ok"
    ))
    print(f"\nManifest: {manifest_path}")
    print(f"Summary:  {summary_path}")
    print(f"Elapsed:  {time.perf_counter() - start:.1f}s")

    missing = [name for name in CLASS_NAMES if name not in summary["classes"]]  # type: ignore[operator]
    if missing:
        print(f"\nNOTE: no data for {missing}. Training will use "
              f"{sorted(summary['classes'])} classes until those sources are added.")


if __name__ == "__main__":
    main()
