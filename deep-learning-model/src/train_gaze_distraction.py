"""Train the two late-fusion branches (eye + mouth) for gaze/distraction.

Runs the existing ``train.py`` twice with cached frozen-backbone features, then
evaluates both checkpoints on the held-out test participant crops.

Example::

    python src/train_gaze_distraction.py
    python src/train_gaze_distraction.py --epochs 30 --feature-views 1
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from config import OUTPUT_DIR, PROJECT_ROOT

DATA_ROOT = PROJECT_ROOT / "data_gaze_distraction"
OUTPUT_ROOT = OUTPUT_DIR / "gaze_distraction"
CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train eye + mouth branches for the gaze/distraction model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINT_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--feature-views", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-train", action="store_true")
    return parser.parse_args()


def run(command: list[str]) -> None:
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def best_history_row(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    return max(rows, key=lambda row: float(row["val_f1"]))


def main() -> None:
    args = parse_args()
    summary = {}

    for branch in ("eye", "mouth"):
        train_dir = args.data_root / branch / "train"
        val_dir = args.data_root / branch / "val"
        test_dir = args.data_root / branch / "test"
        checkpoint_dir = args.checkpoint_root / f"gaze_{branch}"
        output_dir = args.output_root / branch
        output_dir.mkdir(parents=True, exist_ok=True)

        if not args.skip_train:
            run([
                sys.executable, "src/train.py",
                "--train-dir", str(train_dir),
                "--val-dir", str(val_dir),
                "--cache-features",
                "--feature-views", str(args.feature_views),
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--workers", str(args.workers),
                "--class-weights",
                "--device", args.device,
                "--seed", str(args.seed),
                "--checkpoint-dir", str(checkpoint_dir),
                "--output-dir", str(output_dir),
            ])

        run([
            sys.executable, "src/evaluate.py",
            "--checkpoint", str(checkpoint_dir / "best.pt"),
            "--data-dir", str(test_dir),
            "--split-name", "test",
            "--batch-size", str(args.batch_size),
            "--workers", str(args.workers),
            "--device", args.device,
            "--output-dir", str(output_dir),
        ])

        history_path = output_dir / "history.csv"
        best = best_history_row(history_path)
        report_path = output_dir / "report_test.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        summary[branch] = {
            "checkpoint": str(checkpoint_dir / "best.pt"),
            "best_epoch": best.get("epoch"),
            "best_val_accuracy": best.get("val_accuracy"),
            "best_val_f1": best.get("val_f1"),
            "test_report": report,
        }

    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nTraining summary: {args.output_root / 'training_summary.json'}")


if __name__ == "__main__":
    main()
