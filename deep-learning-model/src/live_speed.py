"""Speed of the three live programs when frames arrive at camera speed.

The rules and the hybrid are timed twice: with the rules on every frame (``rules``
and ``hybrid``, the versions behind the detection results) and on 3 frames per
second like the CNN (``rules_3fps`` and ``hybrid_3fps``).

Each program runs unchanged in its own process on a DMD video.  Only the video
reader is replaced: it hands out every frame at the moment a camera would, so a
program that is too slow falls behind and the delay is measured.

* busy time: all work for one frame, including decoding and, for the rules, the
  on-screen window.  Maximum FPS = 1000 / mean busy time.
* latency: from the arrival of a decision frame until its work is finished.
* lag: how late a frame was picked up because earlier frames took too long.

The CPU load and memory of the three programs at 3 frames per second come from
separate runs (``--parts cost``), saved under ``cost``.  These runs draw no window,
so that all three do the same kind of work.

* CPU load: CPU time of all threads / elapsed time, in % of one core.  It includes
  decoding the video.  ``as_run`` is the program as it is.  In ``no_idle_wait`` the
  PyTorch threads sleep between decisions instead of spinning (``NO_IDLE_WAIT``).
* memory: RAM in use (resident set) at the end of the run.

Writes ``results/live_speed.json``.  Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\live_speed.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import runpy
import statistics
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
    "rules_3fps": ("venv", THESIS_ROOT / "src" / "main.py", ["--target-fps", "3"]),
    "hybrid": ("venv-dl", SRC / "hybrid_realtime.py",
               ["--no-video", "--device", "cpu"]),
    "hybrid_3fps": ("venv-dl", SRC / "hybrid_realtime.py",
                    ["--rules-at-cnn-rate", "--no-video", "--device", "cpu"]),
    "hybrid_saving_video": ("venv-dl", SRC / "hybrid_realtime.py",
                            ["--device", "cpu"]),
}
COST_SYSTEMS = ("cnn", "rules_3fps", "hybrid_3fps")
COST_FRAMES = 480  # 16 seconds per run, WARMUP included
NO_IDLE_WAIT = {"KMP_BLOCKTIME": "0", "OMP_WAIT_POLICY": "PASSIVE"}
COST_MODES = {"as_run": ({}, 1), "no_idle_wait": (NO_IDLE_WAIT, 3)}  # settings, runs


def child(system: str, video: str, frames: int, result: Path, folder: str,
          cost: bool = False) -> None:
    """Run one live program with the paced reader and save its timings.

    With ``cost`` it draws no window and saves CPU load and memory instead.
    """
    import cv2

    program, options = SYSTEMS[system][1:]
    clock = time.perf_counter
    real_capture, real_wait = cv2.VideoCapture, cv2.waitKey
    log: list[dict] = []
    waited = [0.0]
    used: dict[str, float] = {}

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
            if cost and len(log) == WARMUP:
                used.update(cpu=time.process_time(), wall=clock())
            if len(log) >= frames:
                if cost and "memory_mb" not in used:
                    import psutil

                    cpu, wall = time.process_time(), clock()
                    used["cpu_percent"] = 100 * (cpu - used["cpu"]) / (wall - used["wall"])
                    used["memory_mb"] = psutil.Process().memory_info().rss / 1024 ** 2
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
    if cost:
        cv2.waitKey = lambda delay=0: -1
        for name in ("namedWindow", "resizeWindow", "imshow", "destroyAllWindows"):
            setattr(cv2, name, lambda *args, **kwargs: None)
    sys.path = [str(program.parent)] + [p for p in sys.path if Path(p or ".") != SRC]
    sys.argv = [str(program), "--video", video, *options]
    if not system.startswith("rules"):
        sys.argv += ["--output", str(Path(folder) / "out.mp4")]
    runpy.run_path(str(program), run_name="__main__")
    result.write_text(json.dumps({key: used[key] for key in ("cpu_percent", "memory_mb")}
                                 if cost else log), encoding="utf-8")


def summary(seconds: list[float]) -> dict:
    values = sorted(1000.0 * value for value in seconds)

    def at(share: float) -> float:
        return round(values[min(len(values) - 1, int(share * len(values)))], 2)

    return {"n": len(values), "mean_ms": round(sum(values) / len(values), 2),
            "p50_ms": at(0.50), "p95_ms": at(0.95), "p99_ms": at(0.99),
            "max_ms": round(values[-1], 2)}


def run_child(system: str, video: Path, frames: int, cost: bool = False,
              settings: dict[str, str] | None = None):
    environment = {key: value for key, value in os.environ.items()
                   if not cost or key not in NO_IDLE_WAIT}
    environment.update(settings or {})
    python = THESIS_ROOT / SYSTEMS[system][0] / "Scripts" / "python.exe"
    with tempfile.TemporaryDirectory() as folder:
        result = Path(folder) / "log.json"
        run = subprocess.run(
            [str(python), str(Path(__file__).resolve()), "--child", system,
             "--video", str(video), "--frames", str(frames),
             "--result", str(result), "--folder", folder,
             *(["--child-cost"] if cost else [])],
             env=environment,
            cwd=THESIS_ROOT if system.startswith("rules") else PROJECT_ROOT,
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        if run.returncode or not result.is_file():
            raise SystemExit(f"{system} failed:\n{run.stderr[-3000:]}")
        return json.loads(result.read_text(encoding="utf-8"))


def measure_cost(system: str, video: Path) -> dict:
    output: dict = {}
    memory = []
    for mode, (settings, repeats) in COST_MODES.items():
        runs = [run_child(system, video, COST_FRAMES, True, settings)
                for _ in range(repeats)]
        loads = [round(run["cpu_percent"], 1) for run in runs]
        output[f"cpu_percent_{mode}"] = round(statistics.median(loads), 1)
        output[f"cpu_percent_{mode}_runs"] = loads
        memory += [run["memory_mb"] for run in runs]
    output["memory_mb"] = round(statistics.median(memory), 1)
    output["memory_mb_runs"] = [round(value, 1) for value in memory]
    output["seconds_per_run"] = round((COST_FRAMES - WARMUP) / 29.76, 1)
    output["window"] = False
    return output


def measure(system: str, video: Path, frames: int, fps: float) -> dict:
    log = run_child(system, video, frames)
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
    parser.add_argument("--parts", default="timing,cost",
                        help="timing, cost (CPU load and memory) or both")
    parser.add_argument("--child")
    parser.add_argument("--child-cost", action="store_true")
    parser.add_argument("--result", type=Path)
    parser.add_argument("--folder")
    args = parser.parse_args()
    if args.child:
        child(args.child, args.video, args.frames, args.result, args.folder,
              args.child_cost)
        return
    import cv2

    fps = cv2.VideoCapture(args.video).get(cv2.CAP_PROP_FPS)
    document = {"platform": platform.platform(), "processor": platform.processor(),
                "device": "cpu", "video": Path(args.video).name, "source_fps": fps,
                "decisions_per_second": round(fps / STRIDE, 2), "systems": {}}
    parts, names = args.parts.split(","), args.systems.split(",")
    saved = json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.is_file() else {}
    if any(saved.get(key) != document[key] for key in ("processor", "video")):
        saved = {}
    systems = saved.get("systems", {})  # keep what is not measured again
    changed = False
    if "timing" in parts:
        for system in names:
            timing = measure(system, Path(args.video), args.frames, fps)
            print(system, json.dumps(timing, indent=1), flush=True)
            if args.frames >= 1786:
                cost = systems.get(system, {}).get("cost")
                systems[system] = {**timing, **({"cost": cost} if cost else {})}
                changed = True
    if "cost" in parts:
        for system in names:
            if system in COST_SYSTEMS:
                cost = measure_cost(system, Path(args.video))
                print(system, json.dumps(cost, indent=1), flush=True)
                systems.setdefault(system, {})["cost"] = cost
                changed = True
    if changed:
        document["systems"] = {name: systems[name] for name in SYSTEMS
                               if name in systems}
        OUTPUT.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
