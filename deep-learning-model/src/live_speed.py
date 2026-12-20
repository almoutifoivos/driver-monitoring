"""Speed of the three live programs when frames arrive at camera speed.

Each program runs unchanged in its own process on a DMD video.  Only the video
reader is replaced: it hands out every frame at the moment a camera would, so a
program that is too slow falls behind and the delay is measured.

* busy time: all work for one frame, including decoding and, for the rules, the
  on-screen window.  Maximum FPS = 1000 / mean busy time.
* latency: from the arrival of a decision frame until its work is finished.
* lag: how late a frame was picked up because earlier frames took too long.

Writes ``results/live_speed.json``.  Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\live_speed.py
"""

from __future__ import annotations

import argparse
import json
import platform
import runpy
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
PROJECT_ROOT = SRC.parent
THESIS_ROOT = PROJECT_ROOT.parent
VIDEO = (PROJECT_ROOT / "raw" / "dmd" / "dmd" / "gB" / "9" / "s5"
         / "gB_9_s5_2019-03-07T16;31;48+01;00_rgb_face.mp4")
OUTPUT = (PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
          / "live_speed.json")
WARMUP = 30  # frames left out of the busy times and latencies
STRIDE = 10  # every 10th frame is a decision frame (3 per second)
SYSTEMS = {
    "cnn": ("venv-dl", SRC / "drowsiness_realtime_predict.py",
            ["--no-video", "--device", "cpu"]),
    "rules": ("venv", THESIS_ROOT / "src" / "main.py", []),
    "hybrid": ("venv-dl", SRC / "hybrid_realtime.py",
               ["--no-video", "--device", "cpu"]),
    "hybrid_saving_video": ("venv-dl", SRC / "hybrid_realtime.py",
                            ["--device", "cpu"]),
}


def child(system: str, video: str, frames: int, result: Path, folder: str) -> None:
    """Run one live program with the paced reader and save its timings."""
    import cv2

    program, options = SYSTEMS[system][1:]
    clock = time.perf_counter
    real_capture, real_wait = cv2.VideoCapture, cv2.waitKey
    log: list[dict] = []
    waited = [0.0]

    def wait_key(delay: int = 0) -> int:
        start = clock()
        key = real_wait(delay)
        # The program needs at least 1 ms here to draw its window.
        waited[0] += max(0.0, clock() - start - 0.001)
        return key

    class PacedCapture:
        def __init__(self, *args) -> None:
            self.capture = real_capture(*args)
            self.fps = self.capture.get(cv2.CAP_PROP_FPS)
            self.start = None

        def __getattr__(self, name: str):
            return getattr(self.capture, name)

        def read(self):
            now = clock()
            if log:
                done = now - waited[0]
                log[-1]["busy"] += done - log[-1].pop("given")
                log[-1]["latency"] = done - log[-1].pop("due")
            waited[0] = 0.0
            if len(log) >= frames:
                return False, None
            ok, frame = self.capture.read()
            if not ok:
                return False, None
            ready = clock()
            if self.start is None:
                self.start = ready
            due = self.start + len(log) / self.fps
            if ready < due:
                time.sleep(due - ready)
            log.append({"busy": ready - now, "lag": max(0.0, ready - due),
                        "due": due, "given": clock()})
            return ok, frame

    cv2.VideoCapture, cv2.waitKey = PacedCapture, wait_key
    sys.path = [str(program.parent)] + [p for p in sys.path if Path(p or ".") != SRC]
    sys.argv = [str(program), "--video", video, *options]
    if system != "rules":
        sys.argv += ["--output", str(Path(folder) / "out.mp4")]
    runpy.run_path(str(program), run_name="__main__")
    result.write_text(json.dumps(log), encoding="utf-8")


def summary(seconds: list[float]) -> dict:
    values = sorted(1000.0 * value for value in seconds)

    def at(share: float) -> float:
        return round(values[min(len(values) - 1, int(share * len(values)))], 2)

    return {"n": len(values), "mean_ms": round(sum(values) / len(values), 2),
            "p50_ms": at(0.50), "p95_ms": at(0.95), "p99_ms": at(0.99),
            "max_ms": round(values[-1], 2)}


def measure(system: str, video: Path, frames: int, fps: float) -> dict:
    python = THESIS_ROOT / SYSTEMS[system][0] / "Scripts" / "python.exe"
    with tempfile.TemporaryDirectory() as folder:
        result = Path(folder) / "log.json"
        run = subprocess.run(
            [str(python), str(Path(__file__).resolve()), "--child", system,
             "--video", str(video), "--frames", str(frames),
             "--result", str(result), "--folder", folder],
            cwd=THESIS_ROOT if system == "rules" else PROJECT_ROOT,
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        if run.returncode or not result.is_file():
            raise SystemExit(f"{system} failed:\n{run.stderr[-3000:]}")
        log = json.loads(result.read_text(encoding="utf-8"))
    used = log[WARMUP:]
    decisions = [row for i, row in enumerate(log) if i % STRIDE == 0 and i >= WARMUP]
    busy = summary([row["busy"] for row in used])
    return {
        "frames": len(used), "seconds": round(len(log) / fps, 1),
        "busy_per_frame": busy, "max_fps": round(1000.0 / busy["mean_ms"], 1),
        "latency_decision_frame": summary([row["latency"] for row in decisions]),
        "frames_picked_up_late": sum(row["lag"] > 0.001 for row in used),
        "max_lag_ms": round(1000 * max(row["lag"] for row in used), 1),
        "lag_at_end_ms": round(1000 * used[-1]["lag"], 1),
        "first_frame_ms": round(1000 * log[0]["busy"], 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default=str(VIDEO))
    parser.add_argument("--frames", type=int, default=1786, help="1786 = 60 seconds")
    parser.add_argument("--systems", default=",".join(SYSTEMS))
    parser.add_argument("--child")
    parser.add_argument("--result", type=Path)
    parser.add_argument("--folder")
    args = parser.parse_args()
    if args.child:
        child(args.child, args.video, args.frames, args.result, args.folder)
        return
    import cv2

    fps = cv2.VideoCapture(args.video).get(cv2.CAP_PROP_FPS)
    document = {"platform": platform.platform(), "processor": platform.processor(),
                "device": "cpu", "video": Path(args.video).name, "source_fps": fps,
                "decisions_per_second": round(fps / STRIDE, 2), "systems": {}}
    for system in args.systems.split(","):
        document["systems"][system] = measure(system, Path(args.video), args.frames, fps)
        print(system, json.dumps(document["systems"][system], indent=1), flush=True)
    if args.frames >= 1786:
        OUTPUT.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
