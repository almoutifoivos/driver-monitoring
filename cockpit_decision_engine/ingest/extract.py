"""Re-extract the real DMD video windows from the actual MP4.

This script is intentionally standalone: it runs under ``venv-dl`` (torch,
timm, MediaPipe) and shells out to the two existing official pipelines:

* ``deep-learning-model/src/demo_video.py`` - MobileNetV4 + eye checkpoint
* ``src/rule_based_eval.py``                - EAR/MAR/head pose/PERCLOS

A temporary clip is written for each window so both pipelines see exactly the
same frames.  Their per-frame CSVs are then merged into one file consumed by
the LangGraph engine.

Usage (from the thesis root)::

    venv-dl\\Scripts\\python.exe cockpit_decision_engine\\ingest\\extract.py --name all

The script deliberately does not import pydantic or LangGraph, so it works in
the computer-vision virtual environment.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2

THESIS_ROOT = Path(__file__).resolve().parents[2]
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
DEFAULT_VIDEO = (
    DEEP_ROOT
    / "raw"
    / "dmd"
    / "dmd"
    / "gB"
    / "9"
    / "s5"
    / "gB_9_s5_2019-03-07T16;31;48+01;00_rgb_face.mp4"
)
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "real" / "gB9"

WINDOWS = {
    "A": {"start": 17.0, "duration": 6.0, "anchor": 20.027},
    "B": {"start": 76.3, "duration": 6.8, "anchor": 79.500},
    "C": {"start": 159.8, "duration": 5.8, "anchor": 163.777},
}

# PERCLOS is a 10 s rolling statistic in the rule pipeline.  Processing only
# the short display window would truncate that history and inflate PERCLOS at
# the start of every clip.  The extractor therefore processes 12 s of
# pre-roll and crops the merged CSV back to the requested window.
PREROLL_S = 12.0

MERGED_FIELDS = [
    "frame",
    "time_s",
    "ear",
    "mar",
    "pitch",
    "yaw",
    "perclos",
    "eyes_closed",
    "microsleep",
    "sleeping",
    "drowsy_perclos",
    "yawning",
    "distracted",
    "rule_state",
    "cnn_state",
    "base_state",
    "confidence",
    "p_alert",
    "p_distracted",
    "p_drowsy",
    "p_yawning",
    "p_closed",
    "closed_s",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=["A", "B", "C", "all"], default="all")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--force", action="store_true", help="Overwrite cached windows.")
    parser.add_argument("--start", type=float, default=None, help="Custom window start (s).")
    parser.add_argument("--duration", type=float, default=None, help="Custom window length (s).")
    return parser.parse_args()


def make_clip(
    video: Path, start: float, duration: float, out: Path
) -> tuple[float, int, int, Path]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 29.76
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_frame = max(0, int(round(start * fps)))
    frame_count = max(1, int(round(duration * fps)))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    writer = cv2.VideoWriter(
        str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        writer = cv2.VideoWriter(
            str(out.with_suffix(".avi")), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
        )
        out = out.with_suffix(".avi")
    written = 0
    for _ in range(frame_count):
        ok, frame = capture.read()
        if not ok:
            break
        writer.write(frame)
        written += 1
    writer.release()
    capture.release()
    if written == 0:
        raise RuntimeError(f"No frames copied from {video} at {start}s")
    print(f"  clip: {out.name} | {written} frames | {fps:.2f} fps | start frame {start_frame}")
    return fps, written, start_frame, out


def run_cnn(clip: Path, cnn_csv: Path, out_video: Path) -> None:
    command = [
        sys.executable,
        str(DEEP_ROOT / "src" / "demo_video.py"),
        "--video",
        str(clip),
        "--checkpoint",
        str(DEEP_ROOT / "checkpoints" / "best.pt"),
        "--eye-checkpoint",
        str(DEEP_ROOT / "checkpoints" / "eyes" / "best.pt"),
        "--output",
        str(out_video),
        "--csv",
        str(cnn_csv),
        "--device",
        "cpu",
        "--smooth-window",
        "0.5",
        "--stride",
        "1",
    ]
    print("  running MobileNetV4 + eye checkpoint ...")
    started = time.perf_counter()
    result = subprocess.run(command, cwd=str(DEEP_ROOT), capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "demo_video.py failed:\n"
            + (result.stdout or "")[-2000:]
            + "\n"
            + (result.stderr or "")[-4000:]
        )
    print(f"  CNN done in {time.perf_counter() - started:.1f}s")


def run_rule(clip: Path, rule_csv: Path) -> None:
    command = [
        sys.executable,
        str(THESIS_ROOT / "src" / "rule_based_eval.py"),
        "--video",
        str(clip),
        "--out-csv",
        str(rule_csv),
        "--preset",
        "default",
    ]
    print("  running MediaPipe EAR/MAR/head-pose pipeline ...")
    started = time.perf_counter()
    result = subprocess.run(command, cwd=str(THESIS_ROOT), capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "rule_based_eval.py failed:\n"
            + (result.stdout or "")[-2000:]
            + "\n"
            + (result.stderr or "")[-4000:]
        )
    print(f"  rule pipeline done in {time.perf_counter() - started:.1f}s")


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def merge(
    cnn_csv: Path,
    rule_csv: Path,
    out_csv: Path,
    *,
    fps: float,
    start_frame: int,
    anchor: float,
    window_start: float,
    window_end: float,
    preroll_s: float,
    source_video: Path,
) -> int:
    cnn_rows = _read_csv(cnn_csv)
    rule_rows = _read_csv(rule_csv)
    cnn_by_frame = {int(row["frame"]): row for row in cnn_rows}

    merged: list[dict] = []
    for rule in rule_rows:
        frame = int(rule["frame"])
        cnn = cnn_by_frame.get(frame)
        if cnn is None:
            # Fall back to the nearest CNN frame if one pipeline dropped a frame.
            nearest = min(cnn_by_frame, key=lambda value: abs(value - frame))
            cnn = cnn_by_frame[nearest]
        absolute_frame = frame + start_frame
        absolute_time = absolute_frame / fps
        # Keep the pre-roll in the computation but not in the delivered window.
        if absolute_time < window_start - 1e-3 or absolute_time > window_end + 1e-3:
            continue
        merged.append(
            {
                "frame": absolute_frame,
                "time_s": round(absolute_time, 3),
                "ear": rule.get("ear"),
                "mar": rule.get("mar"),
                "pitch": rule.get("pitch"),
                "yaw": rule.get("yaw"),
                "perclos": rule.get("perclos"),
                "eyes_closed": rule.get("eyes_closed"),
                "microsleep": rule.get("microsleep"),
                "sleeping": rule.get("sleeping"),
                "drowsy_perclos": rule.get("drowsy_perclos"),
                "yawning": rule.get("yawning"),
                "distracted": rule.get("distracted"),
                "rule_state": rule.get("state"),
                "cnn_state": cnn.get("cnn_state"),
                "base_state": cnn.get("base_state"),
                "confidence": cnn.get("confidence"),
                "p_alert": cnn.get("p_alert"),
                "p_distracted": cnn.get("p_distracted"),
                "p_drowsy": cnn.get("p_drowsy"),
                "p_yawning": cnn.get("p_yawning"),
                "p_closed": cnn.get("p_closed"),
                "closed_s": cnn.get("closed_s"),
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MERGED_FIELDS)
        writer.writeheader()
        writer.writerows(merged)

    anchor_row = min(merged, key=lambda row: abs(float(row["time_s"]) - anchor))
    manifest = {
        "source_video": str(source_video),
        "fps": fps,
        "frames": len(merged),
        "window_start_s": window_start,
        "window_end_s": window_end,
        "preroll_s": preroll_s,
        "start_frame": start_frame,
        "anchor_s": anchor,
        "anchor_row": anchor_row,
        "cnn_checkpoint": str(DEEP_ROOT / "checkpoints" / "best.pt"),
        "eye_checkpoint": str(DEEP_ROOT / "checkpoints" / "eyes" / "best.pt"),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out_csv.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"  merged {len(merged)} frames -> {out_csv} | anchor "
        f"{anchor_row['time_s']}s cnn={anchor_row['cnn_state']} "
        f"ear={anchor_row['ear']} yaw={anchor_row['yaw']}"
    )
    return len(merged)


def extract_window(
    name: str,
    video: Path,
    out_dir: Path,
    *,
    start: float,
    duration: float,
    anchor: float,
    force: bool,
) -> None:
    out_csv = out_dir / f"{name}.csv"
    if out_csv.exists() and not force:
        print(f"[{name}] cached: {out_csv}")
        return

    print(f"[{name}] extracting window {start:.2f}s + {duration:.2f}s")
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f"cockpit_{name}_", dir=str(out_dir)))
    clip = temp_dir / f"clip_{name}.mp4"
    try:
        clip_start = max(0.0, start - PREROLL_S)
        clip_duration = duration + (start - clip_start)
        fps, _frames, start_frame, clip = make_clip(
            video, clip_start, clip_duration, clip
        )
        print(f"  context: {PREROLL_S:.1f}s pre-roll, clip starts at {clip_start:.2f}s")
        cnn_csv = temp_dir / f"cnn_{name}.csv"
        rule_csv = temp_dir / f"rule_{name}.csv"
        run_cnn(clip, cnn_csv, temp_dir / f"annotated_{name}.mp4")
        run_rule(clip, rule_csv)
        merge(
            cnn_csv,
            rule_csv,
            out_csv,
            fps=fps,
            start_frame=start_frame,
            anchor=anchor,
            window_start=start,
            window_end=start + duration,
            preroll_s=PREROLL_S,
            source_video=video,
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def main() -> None:
    args = parse_args()
    if args.name == "all":
        names = list(WINDOWS)
    else:
        names = [args.name]

    for name in names:
        window = WINDOWS[name]
        extract_window(
            name,
            args.video,
            args.out_dir,
            start=args.start if args.start is not None else window["start"],
            duration=args.duration if args.duration is not None else window["duration"],
            anchor=window["anchor"],
            force=args.force,
        )


if __name__ == "__main__":
    main()
