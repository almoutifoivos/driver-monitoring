"""Build an eyes-open / eyes-closed dataset from DMD drowsiness annotations.

The four-class model is kept as-is for yawning/distraction; this auxiliary model
only answers "are the eyes closed right now?", which is the signal a sustained
drowsiness detector needs.

Labels per frame:

* ``closed`` — inside an ``eyes_state/close`` interval (fully closed);
* ``open``   — inside ``eyes_state/open`` and outside all blinks/closures;
* everything else (transitions, undefined) is skipped.

Crops are centred on the two eyes (from MediaPipe landmarks), so the model sees
eyelids at high resolution instead of a whole face.

Example::

    python src/prepare_eyes.py --workers 4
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
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from config import IMG_SIZE, OUTPUT_DIR, SEED
from face import FaceLocator
from prepare_data import assign_splits

LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)


@dataclass
class EyeItem:
    data: bytes
    class_name: str
    group: str
    key: str
    index: int = -1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a DMD eyes-open/closed dataset (auxiliary drowsiness model).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dmd-dir", type=Path, default=Path("raw/dmd/dmd"))
    parser.add_argument("--out", type=Path, default=Path("data_eyes"))
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--fps", type=float, default=10.0,
                        help="Frames per second sampled from DMD face videos.")
    parser.add_argument("--max-per-class", type=int, default=8000)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _frame_labels(data: dict, fps: float) -> np.ndarray:
    frame_end = int(data["frame_intervals"][0]["frame_end"])
    intervals = {a["type"]: a.get("frame_intervals", []) for a in data["actions"].values()}
    label = np.full(frame_end + 1, -1, dtype=np.int8)  # -1 ignore, 0 open, 1 closed

    for interval in intervals.get("eyes_state/open", []):
        label[interval["frame_start"]:interval["frame_end"] + 1] = 0
    for interval in intervals.get("blinks/blinking", []):
        label[interval["frame_start"]:interval["frame_end"] + 1] = -1
    for interval in intervals.get("eyes_state/close", []):
        s, e = interval["frame_start"], interval["frame_end"]
        if (e - s + 1) / fps >= 0.05:
            label[s:e + 1] = 1
    return label


def iter_eyes(root: Path, fps: float) -> Iterator[EyeItem]:
    names = {0: "open", 1: "closed"}
    for annotation in sorted(root.rglob("*_ann_drowsiness.json")):
        video = annotation.with_name(annotation.name.replace("_rgb_ann_drowsiness.json", "_rgb_face.mp4"))
        if not video.is_file():
            continue
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            continue
        video_fps = capture.get(cv2.CAP_PROP_FPS) or 29.76
        data = json.loads(annotation.read_text(encoding="utf-8"))["openlabel"]
        label = _frame_labels(data, video_fps)
        step = max(1, int(round(video_fps / max(fps, 0.1))))
        relative = annotation.relative_to(root).parts
        group = "eye_" + "_".join(relative[:2]) if len(relative) >= 2 else f"eye_{annotation.stem}"

        index = 0
        try:
            while True:
                success, frame = capture.read()
                if not success or index >= len(label):
                    break
                if index % step == 0 and label[index] >= 0:
                    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    if ok:
                        yield EyeItem(
                            data=buffer.tobytes(),
                            class_name=names[int(label[index])],
                            group=group,
                            key=f"{group}:{annotation.stem}:{index}",
                        )
                index += 1
        finally:
            capture.release()


class _EyeProcessor:
    def __init__(self, model_path: Path, staging: Path, img_size: int) -> None:
        os.environ.setdefault("GLOG_minloglevel", "2")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        self.locator = FaceLocator(model_path)
        self.staging = staging
        self.img_size = img_size

    def process(self, item: EyeItem) -> Dict[str, object]:
        result: Dict[str, object] = {"status": "error", "class": item.class_name, "group": item.group}
        try:
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(item.data))).convert("RGB")
        except Exception:  # noqa: BLE001
            result["status"] = "decode_error"
            return result

        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        self.locator.largest_face(bgr)
        landmarks = self.locator.last_landmarks
        if not landmarks:
            result["status"] = "no_landmarks"
            return result

        width, height = image.size
        points = [(landmarks[i][0] * width, landmarks[i][1] * height) for i in LEFT_EYE + RIGHT_EYE]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        side = max(x2 - x1, (y2 - y1) * 4.0, 64.0) * 1.25

        left = int(max(0, cx - side / 2.0))
        top = int(max(0, cy - side / 2.0))
        right = int(min(width, cx + side / 2.0))
        bottom = int(min(height, cy + side / 2.0))
        if right <= left or bottom <= top:
            result["status"] = "bad_box"
            return result

        crop = image.crop((left, top, right, bottom)).resize((self.img_size, self.img_size), Image.LANCZOS)
        destination = self.staging / item.class_name / f"eye_{item.index:08d}.jpg"
        destination.parent.mkdir(parents=True, exist_ok=True)
        crop.save(destination, "JPEG", quality=92, optimize=True)

        result["status"] = "ok"
        result["path"] = str(destination)
        return result


_WORKER: Optional[_EyeProcessor] = None


def _init_worker(model_path: str, staging: str, img_size: int) -> None:
    global _WORKER
    _WORKER = _EyeProcessor(Path(model_path), Path(staging), img_size)


def _process(item: EyeItem) -> Dict[str, object]:
    if _WORKER is None:
        raise RuntimeError("worker not initialised")
    return _WORKER.process(item)


def existing_files(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for path in directory.rglob("*") if path.is_file() and path.name != ".gitkeep")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    for split in ("train", "val", "test"):
        if existing_files(args.out / split) and not args.overwrite:
            raise SystemExit(f"{args.out / split} is not empty; use --overwrite")
        if (args.out / split).is_dir():
            shutil.rmtree(args.out / split)
        (args.out / split).mkdir(parents=True, exist_ok=True)

    staging = args.out / "_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    from config import FACE_LANDMARKER_PATH

    stats = Counter()
    kept: Dict[str, List[Dict[str, object]]] = defaultdict(list)

    def indexed() -> Iterator[EyeItem]:
        for index, item in enumerate(iter_eyes(args.dmd_dir, args.fps)):
            item.index = index
            yield item

    pool = mp.Pool(
        processes=max(1, args.workers),
        initializer=_init_worker,
        initargs=(str(FACE_LANDMARKER_PATH), str(staging), args.img_size),
    )
    try:
        for processed, result in enumerate(pool.imap_unordered(_process, indexed(), chunksize=8), start=1):
            stats[str(result["status"])] += 1
            if result["status"] == "ok":
                kept[str(result["class"])].append(result)
            if processed % 2000 == 0:
                print(f"  {processed} processed: {dict(stats)}", flush=True)
    finally:
        pool.close()
        pool.join()

    rng = random.Random(args.seed)
    samples: List[Dict[str, object]] = []
    for class_name, items in kept.items():
        rng.shuffle(items)
        keep = items[: args.max_per_class]
        for result in items[args.max_per_class:]:
            Path(str(result["path"])).unlink(missing_ok=True)
        for result in keep:
            samples.append({
                "path": result["path"],
                "class": class_name,
                "source": "dmd_eyes",
                "group": result["group"],
                "hash": 0,
            })

    assign_splits(samples, args.val_frac, args.test_frac, args.seed)

    for sample in samples:
        source = Path(str(sample["path"]))
        destination = args.out / str(sample["split"]) / str(sample["class"]) / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), destination)
        sample["path"] = str(destination)

    shutil.rmtree(staging, ignore_errors=True)

    manifest = OUTPUT_DIR / "eyes_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "class", "split", "group"], extrasaction="ignore")
        writer.writeheader()
        for sample in samples:
            writer.writerow(sample)

    summary = {
        "samples": len(samples),
        "stats": dict(stats),
        "classes": {
            c: {
                "total": sum(1 for s in samples if s["class"] == c),
                "train": sum(1 for s in samples if s["class"] == c and s["split"] == "train"),
                "val": sum(1 for s in samples if s["class"] == c and s["split"] == "val"),
                "test": sum(1 for s in samples if s["class"] == c and s["split"] == "test"),
            }
            for c in sorted(kept)
        },
        "manifest": str(manifest),
    }
    json.dump(summary, open(OUTPUT_DIR / "eyes_summary.json", "w", encoding="utf-8"), indent=2)

    print("Eye-state dataset built:")
    for class_name, counts in summary["classes"].items():
        print(f"  {class_name:<8} total={counts['total']:<6} train={counts['train']:<6} "
              f"val={counts['val']:<5} test={counts['test']}")
    print(f"  filtered: {dict(stats)}")
    print(f"Ignored transitions/blinks; manifest: {manifest}")


if __name__ == "__main__":
    main()
