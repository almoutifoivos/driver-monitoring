"""Run the 10 fps plan end to end.

Sequence (Option A):

1. ``stream_10fps.py`` - stream raw videos, score frozen heads, write the
   compact per-frame probability table;
2. ``drowsiness_realtime_eval.py --profile 10fps --probabilities ...`` -
   re-tune and evaluate the causal drowsiness decision layer;
3. ``distraction_10fps_eval.py --profile 10fps`` - re-tune/evaluate the
   face-crop distraction branch with the rescaled smoothing window;
4. ``speed_benchmark.py --sample-fps 10`` - per-sampled-frame latency and
   deadline misses at 100 ms;
5. ``compare_10fps.py`` - write the 3 fps vs 10 fps comparison and gate.

The 3 fps artifacts are never modified: all outputs are suffixed ``_10fps``.

Run from deep-learning-model::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\run_10fps_pipeline.py
    ..\\venv-dl\\Scripts\\python.exe src\\studies\\run_10fps_pipeline.py --skip-stream
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON = PROJECT_ROOT.parent / "venv-dl" / "Scripts" / "python.exe"
SRC = PROJECT_ROOT / "src"
STREAM_DIR = (PROJECT_ROOT / "experiments" / "whole_frame_multilabel"
              / "stream_10fps")


def run(script: str, *arguments: str, profile: str = "10fps") -> None:
    command = [str(PYTHON), str(SRC / script), *arguments]
    environment = dict(os.environ)
    environment["WFML_SAMPLING_PROFILE"] = profile
    print("\n=== " + " ".join(command) + " ===", flush=True)
    result = subprocess.run(command, cwd=str(PROJECT_ROOT), env=environment)
    if result.returncode != 0:
        raise SystemExit(f"{script} failed with exit code {result.returncode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-stream", action="store_true",
                        help="Reuse the existing stream_10fps shards.")
    parser.add_argument("--skip-speed", action="store_true")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-frames", type=int, default=16)
    parser.add_argument("--frames", type=int, default=600,
                        help="Sampled frames for the speed benchmark.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.skip_stream:
        run("stream_10fps.py", "--batch-frames", str(args.batch_frames),
            "--threads", str(args.threads))
    run("drowsiness_realtime_eval.py", "--profile", "10fps",
        "--probabilities", str(STREAM_DIR))
    run("studies/distraction_10fps_eval.py", "--profile", "10fps",
        "--probabilities", str(STREAM_DIR))
    if not args.skip_speed:
        run("speed_benchmark.py", "--sample-fps", "10",
            "--frames", str(args.frames), "--threads", str(args.threads),
            "--out-dir", str(PROJECT_ROOT.parent / "outputs" / "final_report" / "10fps"),
            profile="10fps")
    run("compare_10fps.py", profile="10fps")
    print("\n10 fps pipeline complete. See outputs/final_report/10fps_comparison.md")


if __name__ == "__main__":
    main()
