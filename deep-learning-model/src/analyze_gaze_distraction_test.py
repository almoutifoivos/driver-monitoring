"""Branch-level diagnostics for the gaze/distraction 3-video test.

Reads the per-frame CSVs written by ``benchmark_gaze_distraction.py`` and
reports eye-only, mouth-only and fused metrics for each tested video.  This
makes domain-shift failures (for example, unseen glasses affecting the eye
branch) explicit instead of hiding them in one fused number.

Example::

    python src/analyze_gaze_distraction_test.py
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

from config import OUTPUT_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Branch diagnostics for the gaze/distraction test.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--test-dir", type=Path, default=OUTPUT_DIR / "gaze_distraction")
    parser.add_argument("--out", type=Path,
                        default=OUTPUT_DIR / "gaze_distraction" / "test_branch_diagnostics.json")
    return parser.parse_args()


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scores = []
    for class_index in (0, 1):
        true_positive = int(np.sum((y_true == class_index) & (y_pred == class_index)))
        false_positive = int(np.sum((y_true != class_index) & (y_pred == class_index)))
        false_negative = int(np.sum((y_true == class_index) & (y_pred != class_index)))
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        scores.append(2 * precision * recall / max(precision + recall, 1e-12))
    return float(np.mean(scores))


def best_threshold(y_true: np.ndarray, scores: np.ndarray) -> dict:
    best = (-1.0, 0.5)
    for threshold in np.linspace(0.2, 0.8, 121):
        prediction = (scores >= threshold).astype(np.int8)
        f1 = macro_f1(y_true, prediction)
        if f1 > best[0]:
            best = (f1, float(threshold))
    return {"oracle_macro_f1": best[0], "oracle_threshold": best[1]}


def metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    prediction = (scores >= threshold).astype(np.int8)
    result = {
        "accuracy": float(np.mean(prediction == y_true)),
        "macro_f1": macro_f1(y_true, prediction),
        "predicted_distracted_rate": float(np.mean(prediction)),
        "alert_mean_score": float(np.mean(scores[y_true == 0])) if np.any(y_true == 0) else 0.0,
        "distracted_mean_score": float(np.mean(scores[y_true == 1])) if np.any(y_true == 1) else 0.0,
    }
    result.update(best_threshold(y_true, scores))
    return result


def main() -> None:
    args = parse_args()
    per_video = {}
    aggregate = {"videos": 0, "frames": 0}

    for path in sorted(glob.glob(str(args.test_dir / "test_*_frames.csv"))):
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        if not rows:
            continue
        valid = [row for row in rows
                 if row["ground_truth"] != "ignore"
                 and row["eye_p_distracted"] not in ("", None)
                 and row["mouth_p_distracted"] not in ("", None)]
        if not valid:
            continue
        y_true = np.asarray([1 if row["ground_truth"] == "distracted" else 0
                             for row in valid], dtype=np.int8)
        eye = np.asarray([float(row["eye_p_distracted"]) for row in valid], dtype=np.float32)
        mouth = np.asarray([float(row["mouth_p_distracted"]) for row in valid], dtype=np.float32)
        fused = np.asarray([
            float(row["fused_p_distracted"]) if row["fused_p_distracted"] not in ("", None)
            else np.nan for row in valid
        ], dtype=np.float32)
        fused = np.nan_to_num(fused, nan=0.5)

        record = {
            "video": Path(path).name.replace("_frames.csv", ""),
            "frames": len(valid),
            "gt_distracted_rate": float(np.mean(y_true)),
            "eye": metrics(y_true, eye, 0.475),
            "mouth": metrics(y_true, mouth, 0.475),
            "fused": metrics(y_true, fused, 0.475),
        }
        per_video[record["video"]] = record
        aggregate["videos"] += 1
        aggregate["frames"] += len(valid)

    if precomputed := (args.test_dir / "test_per_video.json"):
        if precomputed.is_file():
            aggregate["official_test"] = json.loads(precomputed.read_text(encoding="utf-8")).get("aggregate")

    payload = {"threshold": 0.475, "aggregate": aggregate, "per_video": per_video}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"{'video':62s} {'GT dist':>8s} {'eye F1':>8s} {'mouth F1':>9s} {'fused F1':>9s}")
    for name, record in per_video.items():
        print(f"{name[:62]:62s} {record['gt_distracted_rate']:8.2f} "
              f"{record['eye']['macro_f1']:8.3f} {record['mouth']['macro_f1']:9.3f} "
              f"{record['fused']['macro_f1']:9.3f}")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
