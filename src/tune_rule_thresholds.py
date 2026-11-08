"""Tune the EAR/MAR/PERCLOS rule thresholds on the CNN development videos.

The CNN uses 11 DMD videos for training, 3 for validation and 2 for test
(``gB_9`` and ``gE_29``).  The rule-based system is tuned on the same 14
training/validation videos and evaluated on the same 2 held-out test videos.
No test video is ever used in the search.

The raw per-frame signals (EAR, MAR, time) are read from the existing
``outputs/rule_based/<label>/frames.csv`` files, so tuning does not need to
re-run MediaPipe.  The final test run does re-run the real pipeline with the
selected thresholds.

Usage (from the thesis root)::

    venv-dl\\Scripts\\python.exe src\\tune_rule_thresholds.py --run-test
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

THESIS_ROOT = Path(__file__).resolve().parents[1]
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
AGG_CSV = DEEP_ROOT / "outputs" / "rule_based_per_video.csv"
FRAMES_ROOT = DEEP_ROOT / "outputs" / "rule_based"
OUT_JSON = DEEP_ROOT / "outputs" / "rule_tuning.json"
TEST_OUT = DEEP_ROOT / "outputs" / "rule_based_tuned"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rule_engine import (  # noqa: E402
    FPS_DEFAULT,
    RuleThresholds,
    build_ground_truth,
    merge_counts,
    metrics_from_counts,
    score_counts,
    simulate_arrays,
)

SEARCH_GRID = {
    "ear": [round(0.10 + 0.02 * i, 2) for i in range(11)],          # 0.10 .. 0.30
    "mar": [round(0.50 + 0.05 * i, 2) for i in range(7)],           # 0.50 .. 0.80
    "yawn_duration_s": [round(0.20 + 0.10 * i, 2) for i in range(7)],   # 0.2 .. 0.8
    "microsleep_duration_s": [round(0.20 + 0.10 * i, 2) for i in range(7)],
    "perclos": [round(0.20 + 0.05 * i, 2) for i in range(7)],       # 0.20 .. 0.50
}

DMD_PRESET = RuleThresholds(
    ear=0.12, mar=0.65, yawn_duration_s=0.30,
    microsleep_duration_s=0.30, perclos=0.40,
)
DEFAULT_PRESET = RuleThresholds()
PRESETS = {
    "dmd_current": DMD_PRESET,
    "default_literature": DEFAULT_PRESET,
}


@dataclass
class VideoData:
    label: str
    participant: str
    split: str
    frames: np.ndarray
    times: np.ndarray
    ears: np.ndarray
    mars: np.ndarray
    gt: np.ndarray

    @property
    def n_frames(self) -> int:
        return len(self.frames)


def label_dir(label: str) -> str:
    return label.replace(" ", "_").replace("#", "s")


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_video(row: dict) -> VideoData:
    label = str(row["label"])
    frames_csv = FRAMES_ROOT / label_dir(label) / "frames.csv"
    if not frames_csv.is_file():
        raise FileNotFoundError(f"Missing per-frame CSV: {frames_csv}")

    rows = load_csv(frames_csv)
    frames = np.asarray([int(r["frame"]) for r in rows], dtype=np.int64)
    times = np.asarray([float(r["time_s"]) for r in rows], dtype=np.float64)
    ears = np.asarray(
        [float(r["ear"]) if r.get("ear") not in (None, "") else np.nan for r in rows],
        dtype=np.float64,
    )
    mars = np.asarray(
        [float(r["mar"]) if r.get("mar") not in (None, "") else np.nan for r in rows],
        dtype=np.float64,
    )
    gt = build_ground_truth(Path(str(row["annotation"])), fps=FPS_DEFAULT)
    return VideoData(
        label=label,
        participant=str(row["participant"]),
        split=str(row["split"]),
        frames=frames,
        times=times,
        ears=ears,
        mars=mars,
        gt=gt,
    )


def evaluate(thresholds: RuleThresholds, videos: list[VideoData]) -> dict:
    total = {
        "frames_scored": 0,
        "correct": 0,
        "tp": {name: 0 for name in ("alert", "drowsy", "yawning")},
        "fp": {name: 0 for name in ("alert", "drowsy", "yawning")},
        "fn": {name: 0 for name in ("alert", "drowsy", "yawning")},
        "support": {name: 0 for name in ("alert", "drowsy", "yawning")},
        "drowsy_fp_open": 0,
        "open_support": 0,
        "drowsy_fp_yawn": 0,
        "yawn_support": 0,
    }
    per_video = []
    for video in videos:
        states = simulate_arrays(
            video.frames, video.times, video.ears, video.mars,
            thresholds, fps=FPS_DEFAULT,
        )
        counts = score_counts(video.frames, states, video.gt)
        merge_counts(total, counts)
        metrics = metrics_from_counts(counts)
        metrics["label"] = video.label
        metrics["participant"] = video.participant
        metrics["split"] = video.split
        per_video.append(metrics)

    metrics = metrics_from_counts(total)
    metrics["per_video"] = per_video
    return metrics


def objective(metrics: dict) -> float:
    # Macro-F1 is the primary objective.  Accuracy is only a tie-breaker, so a
    # method cannot win by predicting the majority class.
    return float(metrics["macro_f1"]) + 1e-6 * float(metrics["accuracy"])


def combo_key(thresholds: RuleThresholds) -> tuple:
    return (
        thresholds.ear, thresholds.mar, thresholds.yawn_duration_s,
        thresholds.microsleep_duration_s, thresholds.perclos,
    )


def random_thresholds(rng: random.Random) -> RuleThresholds:
    return RuleThresholds(
        ear=rng.choice(SEARCH_GRID["ear"]),
        mar=rng.choice(SEARCH_GRID["mar"]),
        yawn_duration_s=rng.choice(SEARCH_GRID["yawn_duration_s"]),
        microsleep_duration_s=rng.choice(SEARCH_GRID["microsleep_duration_s"]),
        perclos=rng.choice(SEARCH_GRID["perclos"]),
    )


def neighbours(thresholds: RuleThresholds) -> list[RuleThresholds]:
    """One grid step in each direction, clipped to the search space."""

    values = {
        "ear": thresholds.ear,
        "mar": thresholds.mar,
        "yawn_duration_s": thresholds.yawn_duration_s,
        "microsleep_duration_s": thresholds.microsleep_duration_s,
        "perclos": thresholds.perclos,
    }
    out: list[RuleThresholds] = []
    for name, grid in SEARCH_GRID.items():
        current = values[name]
        index = min(range(len(grid)), key=lambda i: abs(grid[i] - current))
        for offset in (-1, 1):
            j = index + offset
            if 0 <= j < len(grid):
                candidate = dict(values)
                candidate[name] = grid[j]
                out.append(RuleThresholds(**candidate))
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=240,
                        help="Random threshold combinations before local refinement.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-test", action="store_true",
                        help="Re-run the real MediaPipe pipeline on the 2 held-out test videos.")
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    return parser.parse_args()


def run_actual_test(
    thresholds: RuleThresholds,
    test_rows: list[dict],
) -> list[dict]:
    """Run src/rule_based_eval.py with the selected thresholds on the test videos."""

    results = []
    for row in test_rows:
        label = str(row["label"])
        out_dir = TEST_OUT / label_dir(label)
        out_dir.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(THESIS_ROOT / "src" / "rule_based_eval.py"),
            "--video", str(row["video"]),
            "--annotation", str(row["annotation"]),
            "--preset", "default",
            "--no-distraction",
            "--ear-threshold", str(thresholds.ear),
            "--mar-threshold", str(thresholds.mar),
            "--yawn-duration", str(thresholds.yawn_duration_s),
            "--microsleep-duration", str(thresholds.microsleep_duration_s),
            "--perclos-threshold", str(thresholds.perclos),
            "--perclos-window", str(thresholds.perclos_window_s),
            "--out-csv", str(out_dir / "frames.csv"),
            "--out-plot", str(out_dir / "diagnostic.png"),
            "--out-json", str(out_dir / "metrics.json"),
        ]
        print(f"\n[test] {label}: {' '.join(command[:4])} ...", flush=True)
        started = time.perf_counter()
        result = subprocess.run(command, cwd=str(THESIS_ROOT), text=True)
        if result.returncode != 0:
            raise RuntimeError(f"rule_based_eval.py failed for {label}")
        metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
        metrics.update({
            "label": label,
            "participant": row["participant"],
            "split": row["split"],
            "duration_s": round(time.perf_counter() - started, 1),
        })
        results.append(metrics)
        print(
            f"  {label}: accuracy {metrics['accuracy']:.3f} | "
            f"macro-F1 {metrics['macro_f1']:.3f} | "
            f"drowsy R {metrics['per_class']['drowsy']['recall']:.3f} | "
            f"yawn R {metrics['per_class']['yawning']['recall']:.3f} "
            f"({metrics['duration_s']:.0f}s)",
            flush=True,
        )
    return results


def main() -> None:
    args = parse_args()
    rows = load_csv(AGG_CSV)
    tuning_rows = [row for row in rows if row["split"] in {"train", "val"}]
    test_rows = [row for row in rows if row["split"] == "test"]

    print(f"Tuning videos ({len(tuning_rows)}):")
    for row in tuning_rows:
        print(f"  {row['label']:<12} {row['split']:<5} {row['participant']}")
    print(f"Test videos ({len(test_rows)}):")
    for row in test_rows:
        print(f"  {row['label']:<12} {row['split']:<5} {row['participant']}")

    print("\nLoading per-frame signals ...", flush=True)
    tuning = [load_video(row) for row in tuning_rows]
    test = [load_video(row) for row in test_rows]
    total_frames = sum(video.n_frames for video in tuning)
    print(f"  {len(tuning)} videos | {total_frames:,} frames")

    rng = random.Random(args.seed)
    seen: set[tuple] = set()
    candidates: list[RuleThresholds] = list(PRESETS.values())
    while len(candidates) < args.samples + len(PRESETS):
        candidate = random_thresholds(rng)
        key = combo_key(candidate)
        if key not in seen:
            seen.add(key)
            candidates.append(candidate)

    results: list[tuple[float, float, RuleThresholds, dict]] = []
    started = time.perf_counter()
    for index, thresholds in enumerate(candidates, start=1):
        metrics = evaluate(thresholds, tuning)
        results.append((objective(metrics), metrics["accuracy"], thresholds, metrics))
        if index % 25 == 0 or index == len(candidates):
            best = max(results, key=lambda item: (item[0], item[1]))
            print(
                f"  {index}/{len(candidates)} | best macro-F1 "
                f"{best[0]:.4f} | EAR<{best[2].ear:.2f} MAR>{best[2].mar:.2f} "
                f"yawn>{best[2].yawn_duration_s:.2f}s "
                f"micro>{best[2].microsleep_duration_s:.2f}s "
                f"PERCLOS>{best[2].perclos:.2f} | {time.perf_counter() - started:.0f}s",
                flush=True,
            )

    # Local refinement around the best candidates.
    results.sort(key=lambda item: (item[0], item[1]), reverse=True)
    refine_seeds = [item[2] for item in results[:5]]
    refined: set[tuple] = {combo_key(item[2]) for item in results}
    for round_index in range(2):
        new_candidates: list[RuleThresholds] = []
        for thresholds in refine_seeds:
            for candidate in neighbours(thresholds):
                key = combo_key(candidate)
                if key not in refined:
                    refined.add(key)
                    new_candidates.append(candidate)
        if not new_candidates:
            break
        print(f"  refinement round {round_index + 1}: {len(new_candidates)} candidates")
        for thresholds in new_candidates:
            metrics = evaluate(thresholds, tuning)
            results.append((objective(metrics), metrics["accuracy"], thresholds, metrics))
        results.sort(key=lambda item: (item[0], item[1]), reverse=True)
        refine_seeds = [item[2] for item in results[:3]]

    best_score, _, best, best_metrics = results[0]
    test_metrics = evaluate(best, test)

    payload = {
        "protocol": {
            "tuning_videos": [row["label"] for row in tuning_rows],
            "test_videos": [row["label"] for row in test_rows],
            "test_never_used_for_search": True,
            "note": "The rule is tuned on the 14 CNN train/validation videos and "
                    "evaluated on the 2 CNN test videos. Per-frame EAR/MAR signals "
                    "come from the existing MediaPipe runs; the final test run "
                    "re-executes the real pipeline.",
        },
        "search_space": SEARCH_GRID,
        "random_samples": args.samples,
        "seed": args.seed,
        "best_thresholds": best.to_dict(),
        "best_tuning": best_metrics,
        "test_simulated": test_metrics,
        "top": [
            {
                "thresholds": thresholds.to_dict(),
                "tuning": {
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "drowsy_recall": metrics["per_class"]["drowsy"]["recall"],
                    "yawning_recall": metrics["per_class"]["yawning"]["recall"],
                    "drowsy_fp_open_eyes": metrics["drowsy_fp_open_eyes"],
                },
            }
            for _, _, thresholds, metrics in results[:20]
        ],
    }

    print("\nBest thresholds")
    print(f"  EAR < {best.ear:.2f}")
    print(f"  MAR > {best.mar:.2f}")
    print(f"  yawn > {best.yawn_duration_s:.2f}s")
    print(f"  microsleep > {best.microsleep_duration_s:.2f}s")
    print(f"  PERCLOS >= {best.perclos:.2f}")
    print(
        f"\nTuning (14 videos): accuracy {best_metrics['accuracy']:.4f} | "
        f"macro-F1 {best_metrics['macro_f1']:.4f} | "
        f"drowsy R {best_metrics['per_class']['drowsy']['recall']:.3f} | "
        f"yawn R {best_metrics['per_class']['yawning']['recall']:.3f}"
    )
    print(
        f"Test simulated (2 videos): accuracy {test_metrics['accuracy']:.4f} | "
        f"macro-F1 {test_metrics['macro_f1']:.4f} | "
        f"drowsy R {test_metrics['per_class']['drowsy']['recall']:.3f} | "
        f"yawn R {test_metrics['per_class']['yawning']['recall']:.3f}"
    )

    if args.run_test:
        actual = run_actual_test(best, test_rows)
        payload["test_actual"] = actual
        print("\nActual held-out test (real MediaPipe pipeline)")
        for row in actual:
            print(
                f"  {row['label']:<8} accuracy {row['accuracy']:.4f} | "
                f"macro-F1 {row['macro_f1']:.4f} | "
                f"drowsy R {row['per_class']['drowsy']['recall']:.3f} | "
                f"yawn R {row['per_class']['yawning']['recall']:.3f}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nJSON: {args.out}")


if __name__ == "__main__":
    main()
