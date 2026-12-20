
"""Extract WF-ML frames, V2 crops and a frame-level manifest from DMD.

One pass over:
  * the 16 DMD drowsiness face videos already on disk,
  * the 65 DMD gaze/distraction sessions inside the tar.gz archives.

For every sampled frame (3 fps) it writes:
  * a whole-frame JPEG (short side 720) for WF-ML / the driver-square ablation,
  * a 224x224 face crop (arm B control),
  * 224x224 eye and mouth crops for the V2 baseline.

The manifest is written per session (resume-safe) and merged at the end.

Run from deep-learning-model:
    python src/wfml_prepare.py --smoke
    python src/wfml_prepare.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import tarfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Apply --profile before wfml_config is imported.
def _preselect_profile() -> None:
    for index, argument in enumerate(sys.argv):
        if argument == "--profile" and index + 1 < len(sys.argv):
            os.environ["WFML_SAMPLING_PROFILE"] = sys.argv[index + 1]
        elif argument.startswith("--profile="):
            os.environ["WFML_SAMPLING_PROFILE"] = argument.split("=", 1)[1]


_preselect_profile()

import cv2
import numpy as np

from face import FaceLocator
from regions import (
    eye_region,
    eye_region_from_box,
    mouth_region,
    mouth_region_from_box,
)
from wfml_config import (
    CATALOG_PATH,
    CROP_IMG_SIZE,
    CROPS_DIR,
    DMD_DIR,
    EXPERIMENT_ROOT,
    FOLDS_PATH,
    FRAMES_DIR,
    GAZE_DIR,
    MANIFEST_FIELDS,
    MANIFEST_PATH,
    PROFILE_SUFFIX,
    PROJECT_ROOT,
    RESULTS_DIR,
    SAMPLE_FPS,
    SHARDS_DIR,
    STORED_SHORT_SIDE,
    SUMMARY_PATH,
    TMP_DIR,
)
from wfml_labels import (
    driver_from_path,
    drowsiness_labels,
    drowsiness_session_key,
    distraction_labels,
    ear_mar_from_landmarks,
    load_openlabel,
    sanitize_key,
    yawn_mask_from_mar,
)


@dataclass
class Session:
    kind: str
    driver: str
    session_key: str
    session_id: str
    fold: int
    glasses: bool
    video_path: Optional[Path] = None
    annotation_path: Optional[Path] = None
    archive: Optional[Path] = None
    rgb_face_member: str = ""
    ann_member: str = ""


@dataclass
class SessionStats:
    frames_sampled: int = 0
    frames_saved: int = 0
    no_face: int = 0
    no_landmarks: int = 0
    no_crops: int = 0
    v2_valid: int = 0
    save_errors: int = 0
    seconds: float = 0.0
    status: str = "ok"


def rel(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def load_folds() -> dict:
    if not FOLDS_PATH.is_file():
        raise SystemExit(f"Missing {FOLDS_PATH}. Run src/wfml_folds.py first.")
    return json.loads(FOLDS_PATH.read_text(encoding="utf-8"))


def build_sessions(folds: dict) -> list[Session]:
    driver_to_fold = {str(k): int(v) for k, v in folds["driver_to_fold"].items()}
    metadata = folds["driver_metadata"]

    sessions: list[Session] = []

    for annotation in sorted(DMD_DIR.glob("g*/*/s*/*_ann_drowsiness.json")):
        video = annotation.with_name(
            annotation.name.replace("_rgb_ann_drowsiness.json", "_rgb_face.mp4")
        )
        if not video.is_file():
            print(f"WARNING: missing face video for {annotation.name}")
            continue
        driver = driver_from_path(annotation, DMD_DIR)
        key = drowsiness_session_key(annotation, DMD_DIR)
        sessions.append(Session(
            kind="drowsiness",
            driver=driver,
            session_key=key,
            session_id=f"{driver}__{sanitize_key(key)}",
            fold=driver_to_fold[driver],
            glasses=bool(metadata[driver]["glasses"]),
            video_path=video,
            annotation_path=annotation,
        ))

    with CATALOG_PATH.open(newline="", encoding="utf-8") as handle:
        catalog = list(csv.DictReader(handle))
    for row in catalog:
        driver = row["participant"]
        ann_member = row.get("ann_distraction") or row.get("ann_gaze") or ""
        kind = "distraction" if row.get("ann_distraction") else "gaze"
        key = row["key"]
        sessions.append(Session(
            kind=kind,
            driver=driver,
            session_key=key,
            session_id=f"{driver}__{sanitize_key(key)}",
            fold=driver_to_fold[driver],
            glasses=bool(metadata[driver]["glasses"]),
            archive=GAZE_DIR / row["archive"],
            rgb_face_member=row["rgb_face"],
            ann_member=ann_member,
        ))

    sessions.sort(key=lambda s: (s.fold, s.driver, s.kind, s.session_key))
    return sessions


def shard_path(session: Session) -> Path:
    return SHARDS_DIR / f"{session.session_id}.csv"


def shard_is_done(session: Session) -> bool:
    path = shard_path(session)
    if not path.is_file():
        return False
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            return sum(1 for _ in csv.DictReader(handle)) > 0
    except Exception:
        return False


def extract_archive_members(
    archive: Path,
    wanted: dict[str, Path],
    dest: Path,
) -> dict[str, Path]:
    """Extract only the requested members, preserving their relative paths."""
    found: dict[str, Path] = {}
    dest.mkdir(parents=True, exist_ok=True)
    normalized = {name.lstrip("./"): target for name, target in wanted.items()}

    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name.lstrip("./")
            target = wanted.get(name) or normalized.get(name)
            if target is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                continue
            with source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink, length=1024 * 1024)
            found[name] = target
            print(f"    extracted {name} ({member.size / 1e6:.1f} MB)", flush=True)

    return found


def save_jpeg(path: Path, image: np.ndarray, quality: int = 90) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return False
    path.write_bytes(buffer.tobytes())
    return True


def resize_short_side(frame: np.ndarray, short_side: int) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = short_side / max(min(height, width), 1)
    if abs(scale - 1.0) < 1e-6:
        return frame
    return cv2.resize(
        frame,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def make_masks(kind: str, eye_value: int, in_yawn: bool, mar: Optional[float]) -> dict:
    if kind == "drowsiness":
        return {
            "y_drowsy": int(eye_value == 1),
            "y_yawning": int(bool(in_yawn)),
            "y_distracted": 0,
            "m_state": 1,
            "m_distraction": 0,
            "m_drowsy": int(eye_value >= 0),
            "m_yawning": yawn_mask_from_mar(bool(in_yawn), mar),
            "m_yawning_loose": 1,
            "m_distracted": 0,
        }
    return {
        "y_drowsy": 0,
        "y_yawning": 0,
        "y_distracted": int(eye_value),
        "m_state": 0,
        "m_distraction": 1,
        "m_drowsy": 0,
        "m_yawning": 0,
        "m_yawning_loose": 0,
        "m_distracted": 1,
    }


def process_session(
    session: Session,
    locator: FaceLocator,
    max_frames: Optional[int],
    overwrite: bool,
) -> SessionStats:
    stats = SessionStats()
    if shard_is_done(session) and not overwrite:
        stats.status = "skipped"
        return stats

    annotation_path = session.annotation_path
    video_path = session.video_path
    if annotation_path is None or video_path is None or not video_path.is_file():
        stats.status = "missing_video"
        return stats

    frame_dir = FRAMES_DIR / session.session_id
    eye_dir = CROPS_DIR / "eye" / session.session_id
    mouth_dir = CROPS_DIR / "mouth" / session.session_id
    face_dir = CROPS_DIR / "face" / session.session_id
    if overwrite:
        for folder in (frame_dir, eye_dir, mouth_dir, face_dir):
            shutil.rmtree(folder, ignore_errors=True)

    data = load_openlabel(annotation_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        stats.status = "cannot_open_video"
        return stats

    fps = capture.get(cv2.CAP_PROP_FPS) or 29.76
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    step = max(1, int(round(fps / max(SAMPLE_FPS, 0.1))))

    if session.kind == "drowsiness":
        eye_label, in_yawn = drowsiness_labels(data, fps)
        labels = eye_label
        frame_end = len(eye_label) - 1
    else:
        labels = distraction_labels(data)
        eye_label = labels
        in_yawn = np.zeros(len(labels), dtype=bool)
        frame_end = len(labels) - 1
    if total_frames > 0:
        frame_end = min(frame_end, total_frames - 1)

    rows: list[dict] = []
    index = 0
    started = time.perf_counter()
    try:
        while index <= frame_end:
            grabbed = capture.grab()
            if not grabbed:
                break
            if index % step != 0:
                index += 1
                continue

            if session.kind == "drowsiness":
                candidate = (int(eye_label[index]) >= 0) or bool(in_yawn[index])
            else:
                candidate = int(labels[index]) >= 0
            if not candidate:
                index += 1
                continue

            ok, frame = capture.retrieve()
            if not ok or frame is None:
                index += 1
                continue
            stats.frames_sampled += 1

            height, width = frame.shape[:2]
            box = locator.largest_face(frame)
            landmarks = locator.last_landmarks
            face_found = box is not None
            if not face_found:
                stats.no_face += 1
            if not landmarks:
                stats.no_landmarks += 1

            ear, mar = ear_mar_from_landmarks(landmarks, width, height)
            masks = make_masks(
                session.kind,
                int(eye_label[index]),
                bool(in_yawn[index]),
                mar,
            )
            if session.kind == "drowsiness" and not (
                masks["m_drowsy"] or masks["m_yawning"] or masks["m_yawning_loose"]
            ):
                index += 1
                continue

            frame_name = f"f{index:06d}.jpg"
            whole_path = frame_dir / frame_name
            face_path = face_dir / frame_name
            eye_path = eye_dir / frame_name
            mouth_path = mouth_dir / frame_name

            if not save_jpeg(whole_path, resize_short_side(frame, STORED_SHORT_SIDE), quality=90):
                stats.save_errors += 1
                index += 1
                continue

            face_saved = False
            if box is not None:
                x1, y1, x2, y2 = box
                crop = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
                if crop.size:
                    crop = cv2.resize(crop, (CROP_IMG_SIZE, CROP_IMG_SIZE),
                                      interpolation=cv2.INTER_AREA)
                    face_saved = save_jpeg(face_path, crop, quality=92)

            eye_saved = False
            mouth_saved = False
            if landmarks:
                eye_crop = eye_region(frame, landmarks)
                mouth_crop = mouth_region(frame, landmarks)
            elif box is not None:
                eye_crop = eye_region_from_box(frame, box)
                mouth_crop = mouth_region_from_box(frame, box)
            else:
                eye_crop = None
                mouth_crop = None

            if eye_crop is not None and eye_crop.size:
                eye_crop = cv2.resize(eye_crop, (CROP_IMG_SIZE, CROP_IMG_SIZE),
                                      interpolation=cv2.INTER_AREA)
                eye_saved = save_jpeg(eye_path, eye_crop, quality=92)
            if mouth_crop is not None and mouth_crop.size:
                mouth_crop = cv2.resize(mouth_crop, (CROP_IMG_SIZE, CROP_IMG_SIZE),
                                        interpolation=cv2.INTER_AREA)
                mouth_saved = save_jpeg(mouth_path, mouth_crop, quality=92)

            v2_valid = bool(eye_saved and mouth_saved)
            if v2_valid:
                stats.v2_valid += 1
            else:
                stats.no_crops += 1

            row = {
                "path": rel(whole_path),
                "driver": session.driver,
                "session": session.session_key,
                "view": "rgb_face",
                "frame_index": index,
                "timestamp": round(index / max(fps, 1e-6), 4),
                **masks,
                "native_label": int(eye_label[index]),
                "in_yawn": int(bool(in_yawn[index])),
                "face_found": int(face_found),
                "mar_available": int(mar is not None),
                "v2_valid": int(v2_valid),
                "eye_path": rel(eye_path) if eye_saved else "",
                "mouth_path": rel(mouth_path) if mouth_saved else "",
                "face_path": rel(face_path) if face_saved else "",
                "ear": "" if ear is None else round(ear, 5),
                "mar": "" if mar is None else round(mar, 5),
                "glasses": int(session.glasses),
                "annotation_type": session.kind,
                "fold": session.fold,
            }
            rows.append(row)
            stats.frames_saved += 1

            if stats.frames_saved % 100 == 0:
                elapsed = max(time.perf_counter() - started, 1e-6)
                print(f"      {stats.frames_saved} saved | "
                      f"{stats.frames_saved / elapsed:.1f} fps | "
                      f"no_face={stats.no_face} no_crops={stats.no_crops}", flush=True)

            if max_frames is not None and stats.frames_saved >= max_frames:
                break
            index += 1
    finally:
        capture.release()

    stats.seconds = time.perf_counter() - started
    if not rows:
        stats.status = "no_rows"
        return stats

    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    target = shard_path(session)
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)
    return stats


def merge_shards() -> int:
    rows: list[dict] = []
    for path in sorted(SHARDS_DIR.glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    rows.sort(key=lambda row: (
        int(row["fold"]), row["driver"], row["session"], int(row["frame_index"])
    ))
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def measure(values) -> dict:
    values = [int(value) for value in values]
    return {"positive": int(sum(values)), "valid": int(len(values))}


def build_summary(folds: dict) -> dict:
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    per_fold: dict[str, dict] = {}
    per_driver: dict[str, dict] = {}
    per_session: dict[str, dict] = {}
    counts: dict[str, Counter] = defaultdict(Counter)

    for row in rows:
        fold = str(row["fold"])
        driver = row["driver"]
        session = row["session"]
        per_fold.setdefault(fold, Counter())
        per_driver.setdefault(driver, Counter())
        per_session.setdefault(session, Counter())
        for target, mask in (
            ("y_drowsy", "m_drowsy"),
            ("y_yawning", "m_yawning"),
            ("y_yawning", "m_yawning_loose"),
            ("y_distracted", "m_distracted"),
        ):
            if int(row[mask]) == 1:
                counts[f"{target}__{mask}"]["rows"] += 1
                counts[f"{target}__{mask}"]["positive"] += int(row[target])
                per_fold[fold][f"{target}__{mask}"] += int(row[target])
                per_driver[driver][f"{target}__{mask}"] += int(row[target])
                per_session[session][f"{target}__{mask}"] += int(row[target])
        counts["v2_valid"]["rows"] += 1
        counts["v2_valid"]["positive"] += int(row["v2_valid"])
        counts["face_found"]["rows"] += 1
        counts["face_found"]["positive"] += int(row["face_found"])
        counts["mar_available"]["rows"] += 1
        counts["mar_available"]["positive"] += int(row["mar_available"])
        per_fold[fold]["rows"] += 1
        per_fold[fold]["v2_valid"] += int(row["v2_valid"])
        per_driver[driver]["rows"] += 1
        per_driver[driver]["v2_valid"] += int(row["v2_valid"])
        per_session[session]["rows"] += 1
        per_session[session]["v2_valid"] += int(row["v2_valid"])

    def clean(counter: Counter) -> dict:
        return {key: int(value) for key, value in sorted(counter.items())}

    summary = {
        "folds_file": rel(FOLDS_PATH),
        "manifest": rel(MANIFEST_PATH),
        "rows": len(rows),
        "sessions": len({row["session"] for row in rows}),
        "drivers": len({row["driver"] for row in rows}),
        "views": sorted({row["view"] for row in rows}),
        "sampling_fps": SAMPLE_FPS,
        "stored_short_side": STORED_SHORT_SIDE,
        "counts": {key: dict(value) for key, value in sorted(counts.items())},
        "annotation_types": dict(Counter(row["annotation_type"] for row in rows)),
        "per_fold": {fold: clean(counter) for fold, counter in sorted(per_fold.items())},
        "per_driver": {drv: clean(counter) for drv, counter in sorted(per_driver.items())},
        "per_session": {sess: clean(counter) for sess, counter in sorted(per_session.items())},
        "drivers_per_fold": {
            fold: sorted({row["driver"] for row in rows if str(row["fold"]) == fold})
            for fold in sorted({str(row["fold"]) for row in rows})
        },
        "fold_metadata": folds["validation"],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _thumbnail(path: Path, size: int = 224) -> Optional[np.ndarray]:
    image = cv2.imread(str(path))
    if image is None:
        return None
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def write_sanity_grids(rows: list[dict], output_dir: Path, per_class: int = 20) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    selections = {
        "alert": [r for r in rows if r["m_state"] == "1" and r["y_drowsy"] == "0"
                  and r["y_yawning"] == "0" and r["v2_valid"] == "1"],
        "drowsy": [r for r in rows if r["m_drowsy"] == "1" and r["y_drowsy"] == "1"
                   and r["v2_valid"] == "1"],
        "yawning": [r for r in rows if r["m_yawning"] == "1" and r["y_yawning"] == "1"
                    and r["v2_valid"] == "1"],
        "distracted": [r for r in rows if r["m_distracted"] == "1"
                       and r["y_distracted"] == "1" and r["v2_valid"] == "1"],
    }
    for label, candidates in selections.items():
        if not candidates:
            print(f"WARNING: no frames for sanity grid {label}")
            continue
        rng.shuffle(candidates)
        chosen = candidates[:per_class]
        columns = 4
        rows_count = (len(chosen) + columns - 1) // columns
        canvas = np.full((rows_count * 224, columns * 224, 3), 32, dtype=np.uint8)
        for position, row in enumerate(chosen):
            image = _thumbnail(PROJECT_ROOT / row["path"])
            if image is None:
                continue
            r, c = divmod(position, columns)
            canvas[r * 224:(r + 1) * 224, c * 224:(c + 1) * 224] = image
            text = f"{row['driver']} f{row['frame_index']}"
            cv2.putText(canvas, text, (c * 224 + 4, r * 224 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(output_dir / f"sanity_{label}.png"), canvas)
        print(f"  sanity grid: {output_dir / f'sanity_{label}.png'} ({len(chosen)} frames)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract WF-ML frames and the V2 eye/mouth crops from DMD.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--profile", type=str, default=None,
                        choices=("3fps", "10fps"),
                        help="Sampling profile; 10fps writes to *_10fps paths.")
    parser.add_argument("--kind", choices=("drowsiness", "distraction", "gaze"),
                        default=None, help="Only process one session kind.")
    parser.add_argument("--driver", type=str, default=None,
                        help="Only process one driver (e.g. gA_1).")
    parser.add_argument("--session", type=str, default=None,
                        help="Only process sessions whose key contains this string.")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Stop each session after N saved frames (smoke test).")
    parser.add_argument("--smoke", action="store_true",
                        help="One drowsiness + one gaze session, 80 frames each.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Reprocess sessions that already have a shard.")
    parser.add_argument("--merge-only", action="store_true",
                        help="Only merge existing shards and rebuild the summary.")
    parser.add_argument("--no-sanity", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    folds = load_folds()
    EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
    results_dir = RESULTS_DIR / f"prepare{PROFILE_SUFFIX}" if PROFILE_SUFFIX else RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        rows_count = merge_shards()
        from wfml_eye_labels import add_eye_closed_labels
        add_eye_closed_labels(MANIFEST_PATH)
        summary = build_summary(folds)
        print(f"Merged {rows_count} rows -> {MANIFEST_PATH}")
        print(f"Summary -> {SUMMARY_PATH}")
        return

    sessions = build_sessions(folds)
    if args.driver:
        sessions = [s for s in sessions if s.driver == args.driver]
    if args.kind:
        sessions = [s for s in sessions if s.kind == args.kind]
    if args.session:
        sessions = [s for s in sessions if args.session in s.session_key]
    if args.smoke:
        drowsy = next(s for s in sessions if s.kind == "drowsiness")
        gaze = next(s for s in sessions if s.kind in ("distraction", "gaze"))
        sessions = [drowsy, gaze]
        args.max_frames = args.max_frames or 80

    pending = sessions
    if not args.overwrite:
        pending = [s for s in sessions if not shard_is_done(s)]

    print(f"Sessions: {len(sessions)} selected, {len(sessions) - len(pending)} already done, "
          f"{len(pending)} pending")
    if not pending:
        print("Nothing to do.")
        return

    locator = FaceLocator(margin=0.35)
    stats_by_session: dict[str, dict] = {}
    started = time.perf_counter()

    drowsy_pending = [s for s in pending if s.kind == "drowsiness"]
    for number, session in enumerate(drowsy_pending, start=1):
        print(f"\n[drowsiness {number}/{len(drowsy_pending)}] {session.session_key} "
              f"[fold {session.fold}, glasses={session.glasses}]", flush=True)
        stats = process_session(session, locator, args.max_frames, args.overwrite)
        stats_by_session[session.session_id] = stats.__dict__
        print(f"  {stats.status} | sampled={stats.frames_sampled} saved={stats.frames_saved} "
              f"v2_valid={stats.v2_valid} no_face={stats.no_face} "
              f"no_crops={stats.no_crops} | {stats.seconds:.1f}s", flush=True)

    gaze_pending = [s for s in pending if s.kind != "drowsiness"]
    by_archive: dict[Path, list[Session]] = defaultdict(list)
    for session in gaze_pending:
        by_archive[session.archive].append(session)

    archive_number = 0
    for archive, archive_sessions in sorted(by_archive.items(), key=lambda item: str(item[0])):
        archive_number += 1
        print(f"\n[archive {archive_number}/{len(by_archive)}] {archive.name} "
              f"({len(archive_sessions)} pending session(s))", flush=True)
        if not archive.is_file():
            for session in archive_sessions:
                stats_by_session[session.session_id] = {"status": "missing_archive"}
                print(f"  SKIP {session.session_key}: archive not found", flush=True)
            continue

        wanted: dict[str, Path] = {}
        temporary = TMP_DIR / sanitize_key(archive.stem)
        for session in archive_sessions:
            if not session.ann_member:
                continue
            wanted[session.rgb_face_member] = temporary / session.rgb_face_member
            wanted[session.ann_member] = temporary / session.ann_member

        try:
            found = extract_archive_members(archive, wanted, temporary)
            for number, session in enumerate(archive_sessions, start=1):
                video_path = found.get(session.rgb_face_member.lstrip("./"))
                annotation_path = found.get(session.ann_member.lstrip("./"))
                if video_path is None or annotation_path is None:
                    stats_by_session[session.session_id] = {"status": "missing_member"}
                    print(f"  SKIP {session.session_key}: missing member", flush=True)
                    continue
                session.video_path = video_path
                session.annotation_path = annotation_path
                print(f"\n  [gaze {number}/{len(archive_sessions)}] {session.session_key} "
                      f"[fold {session.fold}, glasses={session.glasses}]", flush=True)
                stats = process_session(session, locator, args.max_frames, args.overwrite)
                stats_by_session[session.session_id] = stats.__dict__
                print(f"    {stats.status} | sampled={stats.frames_sampled} "
                      f"saved={stats.frames_saved} v2_valid={stats.v2_valid} "
                      f"no_face={stats.no_face} no_crops={stats.no_crops} | "
                      f"{stats.seconds:.1f}s", flush=True)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)

    locator.close()

    rows_count = merge_shards()
    from wfml_eye_labels import add_eye_closed_labels
    add_eye_closed_labels(MANIFEST_PATH)
    summary = build_summary(folds)
    summary["extraction_sessions"] = stats_by_session
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not args.no_sanity:
        print("\nWriting sanity grids...")
        with MANIFEST_PATH.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        write_sanity_grids(rows, results_dir)

    statuses = Counter(info.get("status", "ok") for info in stats_by_session.values())
    print(f"\nMerged {rows_count} rows -> {MANIFEST_PATH}")
    print(f"Summary -> {SUMMARY_PATH}")
    print(f"Session statuses: {dict(statuses)}")
    print(f"Elapsed: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
