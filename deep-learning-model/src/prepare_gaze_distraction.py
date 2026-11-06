"""Build eye + mouth alert/distracted crops from the DMD gaze & distraction sets.

Input: the uploaded archives in ``raw/dmd/gaze & distractions``.  Only the RGB
**face** video and the gaze/distraction OpenLABEL JSON are used; hands, body and
mosaic streams are never extracted or read.  Hands annotations are ignored by
the label mapper in ``gaze_distraction.py``.

Outputs::

    data_gaze_distraction/eye/{train,val,test}/{alert,distracted}/*.jpg
    data_gaze_distraction/mouth/{train,val,test}/{alert,distracted}/*.jpg
    outputs/gaze_distraction_manifest.csv
    outputs/gaze_distraction_summary.json

The split is by participant.  Defaults put the glasses wearers in all three
splits so the final test can include one:

* test  : gA_1 (glasses), gC_13
* val   : gE_29 (glasses), gZ_37
* train : the remaining participants (includes gZ_36, glasses)

Example::

    python src/prepare_gaze_distraction.py --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from config import IMG_SIZE, OUTPUT_DIR, PROJECT_ROOT, SEED
from gaze_distraction import (
    CLASS_NAMES,
    annotation_member,
    assign_split,
    build_frame_labels,
    extract_members,
    load_catalog,
    sanitize_session,
    session_members,
)
from regions import eye_region, eye_region_from_box, mouth_region, mouth_region_from_box

DEFAULT_CATALOG = OUTPUT_DIR / "gaze_distraction_sessions.csv"
DEFAULT_OUT = PROJECT_ROOT / "data_gaze_distraction"
DEFAULT_MANIFEST = OUTPUT_DIR / "gaze_distraction_manifest.csv"
DEFAULT_SUMMARY = OUTPUT_DIR / "gaze_distraction_summary.json"
DEFAULT_VAL = "gE_29,gZ_37"
DEFAULT_TEST = "gA_1,gC_13"

MANIFEST_FIELDS = [
    "session", "participant", "split", "glasses", "annotation_type",
    "frame", "class", "eye_path", "mouth_path",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the DMD gaze/distraction eye+mouth dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE)
    parser.add_argument("--fps", type=float, default=3.0,
                        help="Frames per second sampled from each face video.")
    parser.add_argument("--max-per-session", type=int, default=1500)
    parser.add_argument("--max-alert-ratio", type=float, default=3.0,
                        help="Downsample the majority class within a session to this ratio.")
    parser.add_argument("--train-cap", type=int, default=12000,
                        help="Maximum crops per class in train (0 = no cap).")
    parser.add_argument("--val-cap", type=int, default=3000,
                        help="Maximum crops per class in val (0 = no cap).")
    parser.add_argument("--test-cap", type=int, default=4000,
                        help="Maximum crops per class in test (0 = no cap).")
    parser.add_argument("--val-participants", type=str, default=DEFAULT_VAL)
    parser.add_argument("--test-participants", type=str, default=DEFAULT_TEST)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-sessions", type=int, default=0,
                        help="Debug: stop after N sessions (0 = all).")
    return parser.parse_args()


def split_set(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def cleanup_session_files(out_root: Path, session_id: str) -> None:
    for folder in (out_root / "eye", out_root / "mouth"):
        if folder.is_dir():
            for path in folder.rglob(f"{session_id}_f*.jpg"):
                path.unlink(missing_ok=True)


def crops_for_frame(frame: np.ndarray, locator):
    """Return eye crop, mouth crop and which geometry was used."""
    box = locator.largest_face(frame)
    if box is None:
        return None, None, "no_face"

    landmarks = locator.last_landmarks
    if landmarks:
        eye = eye_region(frame, landmarks)
        mouth = mouth_region(frame, landmarks)
        geometry = "landmarks"
    else:
        eye = eye_region_from_box(frame, box)
        mouth = mouth_region_from_box(frame, box)
        geometry = "box"

    if eye is None or mouth is None or eye.size == 0 or mouth.size == 0:
        return None, None, "bad_crop"
    return eye, mouth, geometry


def balanced_indices(labels: np.ndarray, cap: int, ratio: float,
                     rng: random.Random) -> np.ndarray:
    groups = {}
    for class_index in (0, 1):
        values = np.flatnonzero(labels == class_index)
        if values.size:
            groups[class_index] = values.tolist()

    if len(groups) == 2:
        counts = {key: len(value) for key, value in groups.items()}
        minority = min(counts, key=counts.get)
        majority = 1 - minority
        if counts[majority] > ratio * max(counts[minority], 1):
            keep = max(1, int(round(ratio * counts[minority])))
            rng.shuffle(groups[majority])
            groups[majority] = groups[majority][:keep]

    chosen = [index for values in groups.values() for index in values]
    if cap > 0 and len(chosen) > cap:
        rng.shuffle(chosen)
        chosen = chosen[:cap]
    return np.asarray(sorted(chosen), dtype=np.int64)


def process_session(row: dict, video_path: Path, annotation_path: Path, *,
                    args, locator, out_root: Path, staging: Path,
                    rng: random.Random) -> tuple[list[dict], Counter]:
    statistics: Counter = Counter()
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))["openlabel"]
    labels = build_frame_labels(annotation)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 29.76
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or len(labels)
        frame_end = min(total, len(labels)) - 1
        step = max(1, int(round(fps / max(args.fps, 0.1))))
        candidates = np.arange(0, frame_end + 1, step, dtype=np.int64)
        candidates = candidates[labels[candidates] >= 0]
        statistics["labelled_candidates"] = int(candidates.size)
        statistics["alert_candidates"] = int(np.sum(labels[candidates] == 0))
        statistics["distracted_candidates"] = int(np.sum(labels[candidates] == 1))

        if candidates.size == 0:
            statistics["status"] = "no_labelled_frames"
            return [], statistics

        chosen = balanced_indices(labels, args.max_per_session,
                                  args.max_alert_ratio, rng)
        statistics["selected"] = int(chosen.size)

        session_id = sanitize_session(row["key"])
        split = row["split"]
        annotation_type = "distraction" if row.get("ann_distraction") else "gaze"

        # Clean any partial output from a previous interrupted run.
        cleanup_session_files(out_root, session_id)

        eye_stage = staging / "eye"
        mouth_stage = staging / "mouth"
        eye_stage.mkdir(parents=True, exist_ok=True)
        mouth_stage.mkdir(parents=True, exist_ok=True)

        saved: list[dict] = []
        current = 0
        processed = 0
        geometry_counts: Counter = Counter()
        start = time.perf_counter()

        for frame_index in chosen:
            frame_index = int(frame_index)
            while current < frame_index:
                if not capture.grab():
                    break
                current += 1
            success, frame = capture.read()
            if not success:
                break
            current += 1

            eye, mouth, geometry = crops_for_frame(frame, locator)
            geometry_counts[geometry] += 1
            if eye is None or mouth is None:
                continue

            eye = cv2.resize(eye, (args.img_size, args.img_size),
                             interpolation=cv2.INTER_AREA)
            mouth = cv2.resize(mouth, (args.img_size, args.img_size),
                               interpolation=cv2.INTER_AREA)
            filename = f"{session_id}_f{frame_index:06d}.jpg"
            ok_eye, eye_buffer = cv2.imencode(
                ".jpg", eye, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            ok_mouth, mouth_buffer = cv2.imencode(
                ".jpg", mouth, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not (ok_eye and ok_mouth):
                statistics["encode_error"] += 1
                continue
            (eye_stage / filename).write_bytes(eye_buffer.tobytes())
            (mouth_stage / filename).write_bytes(mouth_buffer.tobytes())

            class_name = CLASS_NAMES[int(labels[frame_index])]
            saved.append({
                "session": row["key"],
                "participant": row["participant"],
                "split": split,
                "glasses": row.get("glasses", ""),
                "annotation_type": annotation_type,
                "frame": frame_index,
                "class": class_name,
                "filename": filename,
            })
            processed += 1
            if processed % 250 == 0:
                elapsed = time.perf_counter() - start
                print(f"      {processed}/{len(chosen)} frames "
                      f"({processed / max(elapsed, 1e-6):.1f} fps)", flush=True)
    finally:
        capture.release()

    # Move staged crops into the ImageFolder tree.
    rows: list[dict] = []
    for item in saved:
        class_name = item.pop("class")
        filename = item.pop("filename")
        eye_target = out_root / "eye" / split / class_name / filename
        mouth_target = out_root / "mouth" / split / class_name / filename
        eye_target.parent.mkdir(parents=True, exist_ok=True)
        mouth_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(eye_stage / filename), str(eye_target))
        shutil.move(str(mouth_stage / filename), str(mouth_target))
        item["class"] = class_name
        item["eye_path"] = str(eye_target.relative_to(PROJECT_ROOT))
        item["mouth_path"] = str(mouth_target.relative_to(PROJECT_ROOT))
        rows.append(item)

    statistics["saved"] = len(rows)
    statistics["alert_saved"] = sum(1 for row in rows if row["class"] == "alert")
    statistics["distracted_saved"] = sum(1 for row in rows if row["class"] == "distracted")
    statistics["geometry"] = dict(geometry_counts)
    statistics["status"] = "ok"
    return rows, statistics


def append_manifest(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.is_file() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def read_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def apply_caps(rows: list[dict], caps: dict[str, int], seed: int) -> list[dict]:
    rng = random.Random(seed)
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["split"], row["class"])].append(row)

    keep: set[tuple[str, int]] = set()
    for (split, class_name), items in grouped.items():
        cap = caps.get(split, 0)
        if cap and len(items) > cap:
            rng.shuffle(items)
            items = items[:cap]
        for row in items:
            keep.add((row["session"], int(row["frame"])))

    kept = []
    dropped = 0
    for row in rows:
        if (row["session"], int(row["frame"])) in keep:
            kept.append(row)
        else:
            dropped += 1
            for field in ("eye_path", "mouth_path"):
                project_file = PROJECT_ROOT / row[field]
                project_file.unlink(missing_ok=True)
    return kept, dropped


def main() -> None:
    args = parse_args()
    args.catalog = args.catalog.resolve()
    args.out = args.out.resolve()
    args.manifest = args.manifest.resolve()
    args.summary = args.summary.resolve()
    rng = random.Random(args.seed)
    val_participants = split_set(args.val_participants)
    test_participants = split_set(args.test_participants)

    catalog = load_catalog(args.catalog)
    for row in catalog:
        row["split"] = assign_split(row["participant"], val_participants,
                                    test_participants)

    if args.overwrite:
        for folder in (args.out,):
            if folder.exists():
                shutil.rmtree(folder)
        for path in (args.manifest, args.summary):
            path.unlink(missing_ok=True)
        args.manifest.with_name(args.manifest.stem + "_done.txt").unlink(missing_ok=True)

    for split in ("train", "val", "test"):
        for branch in ("eye", "mouth"):
            for class_name in CLASS_NAMES:
                (args.out / branch / split / class_name).mkdir(parents=True, exist_ok=True)

    # Resume support: sessions already written to the manifest are skipped.
    existing_rows = read_manifest(args.manifest)
    done_path = args.manifest.with_name(args.manifest.stem + "_done.txt")
    done_sessions = set()
    if done_path.is_file():
        done_sessions = {line.strip() for line in done_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    done_sessions.update({row["session"] for row in existing_rows})

    pending = [row for row in catalog if row["key"] not in done_sessions]
    if args.limit_sessions > 0:
        pending = pending[:args.limit_sessions]
    print(f"Sessions: {len(catalog)} total, {len(done_sessions)} already done, "
          f"{len(pending)} pending")

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in pending:
        grouped[row["archive"]].append(row)

    # Keep MediaPipe quiet.
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    from config import FACE_LANDMARKER_PATH
    from face import FaceLocator

    locator = FaceLocator()
    tmp_root = args.out / "_tmp"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    all_stats: dict[str, dict] = {}
    errors: list[dict] = []
    start = time.perf_counter()

    try:
        for archive_number, (archive_name, rows) in enumerate(sorted(grouped.items()), start=1):
            archive = PROJECT_ROOT / "raw" / "dmd" / "gaze & distractions" / archive_name
            print(f"\n[{archive_number}/{len(grouped)}] {archive_name} "
                  f"({len(rows)} session(s))", flush=True)

            wanted = [member for row in rows for member in session_members(row)]
            tmp_dir = Path(tempfile.mkdtemp(prefix="archive_", dir=str(tmp_root)))
            try:
                found = extract_members(archive, wanted, tmp_dir / "files")
                for row in rows:
                    session_id = sanitize_session(row["key"])
                    annotation_name = annotation_member(row)
                    video_path = found.get(row["rgb_face"])
                    annotation_path = found.get(annotation_name)
                    if video_path is None or annotation_path is None:
                        errors.append({"session": row["key"], "error": "missing member"})
                        print(f"    SKIP {row['key']} (missing member)", flush=True)
                        continue

                    staging = Path(tempfile.mkdtemp(prefix="session_", dir=str(tmp_root)))
                    try:
                        print(f"    {row['key']} [{row['split']}, glasses={row['glasses']}]",
                              flush=True)
                        rows_out, statistics = process_session(
                            row, video_path, annotation_path,
                            args=args, locator=locator, out_root=args.out,
                            staging=staging, rng=rng,
                        )
                        append_manifest(args.manifest, rows_out)
                        with done_path.open("a", encoding="utf-8") as handle:
                            handle.write(row["key"] + "\n")
                        all_stats[row["key"]] = statistics
                        print(f"      saved {statistics.get('saved', 0)} crops | "
                              f"alert={statistics.get('alert_saved', 0)} "
                              f"distracted={statistics.get('distracted_saved', 0)} | "
                              f"geometry={statistics.get('geometry', {})}", flush=True)
                    except Exception as error:  # noqa: BLE001 - keep the run going
                        errors.append({"session": row["key"], "error": repr(error)})
                        print(f"    ERROR {row['key']}: {error}", flush=True)
                        cleanup_session_files(args.out, session_id)
                    finally:
                        shutil.rmtree(staging, ignore_errors=True)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
    finally:
        locator.close()
        shutil.rmtree(tmp_root, ignore_errors=True)

    rows = read_manifest(args.manifest)
    # De-duplicate if a previous run was interrupted between append and marker.
    unique: dict[tuple[str, int], dict] = {}
    for row in rows:
        unique[(row["session"], int(row["frame"]))] = row
    rows = list(unique.values())

    caps = {"train": args.train_cap, "val": args.val_cap, "test": args.test_cap}
    rows, dropped = apply_caps(rows, caps, args.seed)
    rows.sort(key=lambda row: (row["split"], row["class"], row["session"], int(row["frame"])))
    with args.manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    counts: Counter = Counter()
    participants = defaultdict(set)
    glasses_sessions = set()
    for row in rows:
        counts[(row["split"], row["class"])] += 1
        participants[(row["split"], row["class"])].add(row["participant"])
        if str(row.get("glasses", "")).lower() == "true":
            glasses_sessions.add(row["session"])

    summary = {
        "catalog": str(args.catalog),
        "out": str(args.out),
        "manifest": str(args.manifest),
        "img_size": args.img_size,
        "fps": args.fps,
        "max_per_session": args.max_per_session,
        "max_alert_ratio": args.max_alert_ratio,
        "caps": caps,
        "val_participants": sorted(val_participants),
        "test_participants": sorted(test_participants),
        "sessions": len({row["session"] for row in rows}),
        "rows": len(rows),
        "dropped_by_cap": dropped,
        "counts": {f"{split}/{name}": counts[(split, name)]
                   for split in ("train", "val", "test") for name in CLASS_NAMES},
        "participants": {f"{split}/{name}": sorted(participants[(split, name)])
                         for split in ("train", "val", "test") for name in CLASS_NAMES},
        "glasses_sessions": sorted(glasses_sessions),
        "session_stats": all_stats,
        "errors": errors,
        "seconds": round(time.perf_counter() - start, 1),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nDataset built:")
    for split in ("train", "val", "test"):
        row = "  ".join(f"{name}={counts[(split, name)]:5d}" for name in CLASS_NAMES)
        print(f"  {split:<5} {row}")
    print(f"  sessions: {summary['sessions']} | dropped by cap: {dropped} | "
          f"errors: {len(errors)}")
    print(f"  manifest: {args.manifest}")
    print(f"  summary:  {args.summary}")


if __name__ == "__main__":
    main()
