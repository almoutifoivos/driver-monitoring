"""Option A: stream DMD videos at a higher sampling rate with frozen heads.

This implements the "quick validation" path of the 10 fps plan without any
large re-extraction:

* the source videos are decoded again and every ``round(source_fps / target_fps)``
  frame is kept (every 3rd frame at 29.76 fps -> 9.92 Hz);
* eye, mouth and face crops are computed on the fly;
* the frozen MobileNetV4 backbone is run once per sampled frame;
* the already-trained per-fold heads (``v2/eye_state``, ``v2/mouth_yawn`` and
  ``face_aux/distraction``) score each frame for all five folds.

Only a compact per-frame probability table is written. No frames, crops or
feature matrices are persisted, and no head is retrained. The output feeds
``drowsiness_realtime_eval.py --probabilities`` and the 10 fps distraction
evaluation.

Run from deep-learning-model::

    ..\\venv-dl\\Scripts\\python.exe src\\stream_10fps.py --profile 10fps
    ..\\venv-dl\\Scripts\\python.exe src\\stream_10fps.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# Apply the sampling profile before importing wfml_config (which reads it at
# import time). This script defaults to the 10 fps profile.
def _preselect_profile() -> None:
    for index, argument in enumerate(sys.argv):
        if argument == "--profile" and index + 1 < len(sys.argv):
            os.environ["WFML_SAMPLING_PROFILE"] = sys.argv[index + 1]
        elif argument.startswith("--profile="):
            os.environ["WFML_SAMPLING_PROFILE"] = argument.split("=", 1)[1]
    os.environ.setdefault("WFML_SAMPLING_PROFILE", "10fps")


_preselect_profile()

import cv2
import numpy as np
import timm
import torch

from face import FaceLocator
from regions import eye_region, eye_region_from_box, mouth_region, mouth_region_from_box
from utils import describe_device, get_device
from wfml_config import (
    CHECKPOINT_DIR,
    CROP_IMG_SIZE,
    MODEL_NAME,
    PRETRAINED,
    SAMPLING_PROFILE,
    SAMPLE_FPS,
    STREAM_DIR,
    TMP_DIR,
)
from wfml_data import to_tensor
from wfml_labels import (
    distraction_labels,
    drowsiness_labels,
    ear_mar_from_landmarks,
    load_openlabel,
    sanitize_key,
)
from wfml_model import load_binary_head_checkpoint
from wfml_prepare import build_sessions, extract_archive_members, load_folds, make_masks

FOLD_NUMBERS = (1, 2, 3, 4, 5)
PROB_FIELDS = [
    f"p_{kind}_f{fold}"
    for kind in ("eye", "mouth", "dist")
    for fold in FOLD_NUMBERS
]
STREAM_FIELDS = [
    "driver", "session", "fold", "annotation_type", "frame_index", "timestamp",
    "y_drowsy", "y_yawning", "y_distracted",
    "m_state", "m_distraction", "m_drowsy", "m_yawning", "m_yawning_loose",
    "m_distracted", "native_label", "in_yawn",
    "face_found", "mar_available", "v2_valid",
    "has_eye", "has_mouth", "has_face", "ear", "mar", "glasses",
    *PROB_FIELDS,
]


@dataclass
class PendingFrame:
    row: dict
    crops: dict[str, Optional[np.ndarray]] = field(default_factory=dict)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", type=str, default=SAMPLING_PROFILE,
                        choices=("3fps", "10fps"))
    parser.add_argument("--driver", type=str, default=None)
    parser.add_argument("--session", type=str, default=None)
    parser.add_argument("--kind", type=str, default=None,
                        help="Only process a session kind (drowsiness, distraction, gaze).")
    parser.add_argument("--smoke", action="store_true",
                        help="One drowsiness and one gaze/distraction session.")
    parser.add_argument("--max-sessions", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Debug: stop each session after N sampled frames.")
    parser.add_argument("--batch-frames", type=int, default=16)
    parser.add_argument("--crop-jpeg-quality", type=int, default=92,
                        help="Match the JPEG quality of the cached 3 fps crops "
                             "so 10 fps scores are directly comparable (0 = off).")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def prepare_crop(crop: np.ndarray, quality: int) -> np.ndarray:
    """Resize to the shared crop size and optionally match cached JPEG roundtrip."""
    resized = cv2.resize(crop, (CROP_IMG_SIZE, CROP_IMG_SIZE),
                         interpolation=cv2.INTER_AREA)
    if quality > 0:
        ok, buffer = cv2.imencode(
            ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if ok:
            resized = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def load_heads(device: torch.device):
    eye_heads, mouth_heads, dist_heads = [], [], []
    for fold in FOLD_NUMBERS:
        eye_head, _ = load_binary_head_checkpoint(
            CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "eye_state.pt", device)
        mouth_head, _ = load_binary_head_checkpoint(
            CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "mouth_yawn.pt", device)
        dist_head, _ = load_binary_head_checkpoint(
            CHECKPOINT_DIR / "face_aux" / f"fold_{fold}" / "distraction.pt", device)
        eye_heads.append(eye_head)
        mouth_heads.append(mouth_head)
        dist_heads.append(dist_head)
    return eye_heads, mouth_heads, dist_heads


def load_backbone(device: torch.device):
    backbone = timm.create_model(MODEL_NAME, pretrained=PRETRAINED, num_classes=0)
    backbone.to(device)
    backbone.eval()
    return backbone


def shard_path(session_id: str) -> Path:
    return STREAM_DIR / f"{session_id}.csv"


def shard_done(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            return sum(1 for _ in csv.DictReader(handle)) > 0
    except OSError:
        return False


def flush(
    pending: list[PendingFrame],
    rows: list[dict],
    backbone,
    heads: tuple[list, list, list],
    device: torch.device,
) -> None:
    """Score a batch of sampled frames with one shared backbone pass."""
    if not pending:
        return
    slots: list[tuple[str, PendingFrame]] = []
    tensors = []
    for frame in pending:
        for kind in ("eye", "mouth", "face"):
            image = frame.crops.get(kind)
            if image is None:
                continue
            slots.append((kind, frame))
            tensors.append(to_tensor(image))

    features = None
    if tensors:
        batch = torch.stack(tensors).to(device)
        with torch.inference_mode():
            features = backbone(batch).float().cpu().numpy()

    by_kind: dict[str, list[tuple[PendingFrame, np.ndarray]]] = {
        "eye": [], "mouth": [], "face": [],
    }
    for position, (kind, frame) in enumerate(slots):
        by_kind[kind].append((frame, features[position]))

    for crop_kind, prob_prefix, kind_heads in zip(
            ("eye", "mouth", "face"),
            ("eye", "mouth", "dist"),
            heads):
        items = by_kind[crop_kind]
        if not items:
            continue
        matrix = np.stack([feature for _, feature in items]).astype(np.float32)
        for fold, head in enumerate(kind_heads, start=1):
            logits = head(torch.from_numpy(matrix).to(device))
            probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            key = f"p_{prob_prefix}_f{fold}"
            for (frame, _), prob in zip(items, probs):
                frame.row[key] = round(float(prob), 6)

    rows.extend(frame.row for frame in pending)
    pending.clear()


def process_session(
    session,
    locator: FaceLocator,
    backbone,
    heads,
    device: torch.device,
    args: argparse.Namespace,
    out_path: Path,
) -> dict:
    video_path = session.video_path
    if session.annotation_path is None or video_path is None or not Path(video_path).is_file():
        return {"status": "missing_video", "rows": 0, "seconds": 0.0}

    started = time.perf_counter()
    data = load_openlabel(session.annotation_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return {"status": "cannot_open_video", "rows": 0, "seconds": 0.0}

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

    stats = {
        "status": "ok", "rows": 0, "sampled": 0, "no_face": 0,
        "no_crops": 0, "started": started,
    }
    pending: list[PendingFrame] = []
    rows: list[dict] = []

    index = 0
    try:
        while index <= frame_end:
            if not capture.grab():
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

            stats["sampled"] += 1
            height, width = frame.shape[:2]
            box = locator.largest_face(frame)
            landmarks = locator.last_landmarks
            face_found = box is not None
            if not face_found:
                stats["no_face"] += 1
            ear, mar = ear_mar_from_landmarks(landmarks, width, height)
            masks = make_masks(
                session.kind, int(eye_label[index]), bool(in_yawn[index]), mar)

            crops: dict[str, Optional[np.ndarray]] = {"eye": None, "mouth": None, "face": None}
            if landmarks:
                eye_crop = eye_region(frame, landmarks)
                mouth_crop = mouth_region(frame, landmarks)
            elif box is not None:
                eye_crop = eye_region_from_box(frame, box)
                mouth_crop = mouth_region_from_box(frame, box)
            else:
                eye_crop = mouth_crop = None

            for kind, crop in (("eye", eye_crop), ("mouth", mouth_crop)):
                if crop is not None and crop.size:
                    crops[kind] = prepare_crop(crop, args.crop_jpeg_quality)

            if box is not None:
                x1, y1, x2, y2 = box
                face_crop = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
                if face_crop.size:
                    crops["face"] = prepare_crop(face_crop, args.crop_jpeg_quality)

            has_eye = crops["eye"] is not None
            has_mouth = crops["mouth"] is not None
            has_face = crops["face"] is not None
            v2_valid = bool(has_eye and has_mouth)
            if not v2_valid:
                stats["no_crops"] += 1

            row = {
                "driver": session.driver,
                "session": session.session_key,
                "fold": session.fold,
                "annotation_type": session.kind,
                "frame_index": index,
                "timestamp": round(index / max(fps, 1e-6), 4),
                **masks,
                "native_label": int(eye_label[index]),
                "in_yawn": int(bool(in_yawn[index])),
                "face_found": int(face_found),
                "mar_available": int(mar is not None),
                "v2_valid": int(v2_valid),
                "has_eye": int(has_eye),
                "has_mouth": int(has_mouth),
                "has_face": int(has_face),
                "ear": "" if ear is None else round(ear, 5),
                "mar": "" if mar is None else round(mar, 5),
                "glasses": int(session.glasses),
            }
            for key in PROB_FIELDS:
                row[key] = ""
            pending.append(PendingFrame(row=row, crops=crops))

            if len(pending) >= max(1, args.batch_frames):
                flush(pending, rows, backbone, heads, device)
                stats["rows"] = len(rows)
                if args.max_frames and stats["rows"] >= args.max_frames:
                    break
            index += 1
    finally:
        capture.release()
        if pending:
            flush(pending, rows, backbone, heads, device)

    stats["rows"] = len(rows)
    stats["seconds"] = time.perf_counter() - started
    if not rows:
        stats["status"] = "no_rows"
        return stats

    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=STREAM_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(out_path)
    return stats


def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(1, args.threads))
    device = get_device(args.device)
    print(f"Device: {describe_device(device)} | profile: {SAMPLING_PROFILE} "
          f"({SAMPLE_FPS:.2f} Hz) | out: {STREAM_DIR}")

    folds = load_folds()
    sessions = build_sessions(folds)
    if args.driver:
        sessions = [s for s in sessions if s.driver == args.driver]
    if args.session:
        sessions = [s for s in sessions if args.session in s.session_key]
    if args.kind:
        sessions = [s for s in sessions if s.kind == args.kind]
    if args.smoke:
        drowsy = next(s for s in sessions if s.kind == "drowsiness")
        gaze = next(s for s in sessions if s.kind in ("distraction", "gaze"))
        sessions = [drowsy, gaze]
        args.max_frames = args.max_frames or 80
    if args.max_sessions:
        sessions = sessions[: args.max_sessions]

    pending = [s for s in sessions if args.overwrite or not shard_done(shard_path(s.session_id))]
    print(f"Sessions: {len(sessions)} selected, {len(sessions) - len(pending)} done, "
          f"{len(pending)} pending")

    locator = FaceLocator(margin=0.35)
    backbone = load_backbone(device)
    heads = load_heads(device)
    started = time.perf_counter()
    statuses = defaultdict(int)

    try:
        # Direct-video drowsiness sessions first, then archive-backed gaze ones.
        ordered = ([s for s in pending if s.kind == "drowsiness"]
                   + [s for s in pending if s.kind != "drowsiness"])
        by_archive: dict[Path, list] = defaultdict(list)
        for session in ordered:
            if session.kind == "drowsiness":
                status = process_session(session, locator, backbone, heads, device,
                                         args, shard_path(session.session_id))
                statuses[status["status"]] += 1
                print(f"  {session.session_key}: {status['status']} "
                      f"rows={status['rows']} sampled={status.get('sampled', 0)} "
                      f"seconds={status['seconds']:.1f}", flush=True)
            else:
                by_archive[session.archive].append(session)

        archive_total = 0
        for archive, archive_sessions in sorted(by_archive.items(), key=lambda x: str(x[0])):
            archive_total += 1
            print(f"\n[archive {archive_total}/{len(by_archive)}] {archive.name} "
                  f"({len(archive_sessions)} session(s))", flush=True)
            if not Path(archive).is_file():
                for session in archive_sessions:
                    statuses["missing_archive"] += 1
                    print(f"  SKIP {session.session_key}: archive not found")
                continue
            temporary = TMP_DIR / sanitize_key(Path(archive).stem)
            wanted = {}
            for session in archive_sessions:
                if session.ann_member:
                    wanted[session.rgb_face_member] = temporary / session.rgb_face_member
                    wanted[session.ann_member] = temporary / session.ann_member
            try:
                found = extract_archive_members(Path(archive), wanted, temporary)
                for session in archive_sessions:
                    video = found.get(session.rgb_face_member.lstrip("./"))
                    annotation = found.get(session.ann_member.lstrip("./"))
                    if video is None or annotation is None:
                        statuses["missing_member"] += 1
                        print(f"  SKIP {session.session_key}: missing member")
                        continue
                    session.video_path = video
                    session.annotation_path = annotation
                    status = process_session(session, locator, backbone, heads, device,
                                             args, shard_path(session.session_id))
                    statuses[status["status"]] += 1
                    print(f"  {session.session_key}: {status['status']} "
                          f"rows={status['rows']} sampled={status.get('sampled', 0)} "
                          f"seconds={status['seconds']:.1f}", flush=True)
            finally:
                shutil.rmtree(temporary, ignore_errors=True)
    finally:
        locator.close()

    elapsed = time.perf_counter() - started
    manifest = STREAM_DIR / "_stream_summary.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sampling_profile": SAMPLING_PROFILE,
        "sample_fps": SAMPLE_FPS,
        "sessions": len(sessions),
        "statuses": dict(statuses),
        "seconds": round(elapsed, 1),
    }
    manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nStatuses: {dict(statuses)} | elapsed={elapsed:.1f}s")
    print(f"Shards -> {STREAM_DIR}")


if __name__ == "__main__":
    main()
