"""Shared-backbone auxiliary-head arms.

These arms keep the frozen features but replace the single 3-sigmoid multi-label
head with task-specific binary heads:
    eye_state        closed vs open        (V2-style any closure)
    mouth_yawn       yawn vs no-yawn
    distraction      distracted vs alert

This tests whether the gap between the single-crop model and the V2 eye/mouth
pipeline is caused by the shared 3-output head or by the input representation.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path

import numpy as np

from wfml_baseline import (
    PREDICTION_FIELDS,
    positive_prob,
    primary_indices,
    state_from_v2,
    train_binary,
    true_state,
    write_rows,
)
from wfml_config import CHECKPOINT_DIR, FOLDS_PATH, RESULTS_DIR, SAMPLE_FPS, SMOOTH_SECONDS
from wfml_data import load_dense_features, load_manifest
from wfml_metrics import best_threshold, smooth_by_session
from wfml_config import THRESHOLD_GRID
from wfml_model import save_binary_head_checkpoint
from utils import describe_device, get_device


WINDOW = max(1, int(round(SMOOTH_SECONDS * SAMPLE_FPS)))
ARM_VIEWS = {
    "face_aux": "face224",
    "whole_aux": "whole448",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train shared-backbone auxiliary-head arms.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--arms", type=str, default=",".join(ARM_VIEWS))
    parser.add_argument("--folds", type=str, default="1,2,3,4,5")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def run_arm(arm: str, view: str, rows: list[dict], folds: dict,
            features: np.ndarray, has_view: np.ndarray,
            args: argparse.Namespace, device, fold_numbers: list[int]) -> dict:
    predictions_path = RESULTS_DIR / f"predictions_{arm}.csv"
    summary_path = RESULTS_DIR / f"training_{arm}.json"
    if predictions_path.is_file() and summary_path.is_file() and not args.overwrite:
        print(f"[{arm}] already exists; skipping")
        return json.loads(summary_path.read_text(encoding="utf-8"))

    all_predictions: list[dict] = []
    summary: dict = {"arm": arm, "view": view, "folds": {}}

    for fold in fold_numbers:
        fold_info = folds["folds"][str(fold)]
        test_drivers = list(fold_info["test_drivers"])
        inner_drivers = list(fold_info["inner_val_drivers"])
        train_drivers = sorted(
            set(folds["drivers"]) - set(test_drivers) - set(inner_drivers)
        )
        train_base = primary_indices(rows, train_drivers)
        inner_base = primary_indices(rows, inner_drivers)
        test_base = primary_indices(rows, test_drivers)

        eye_train = [i for i in train_base if rows[i]["m_eye_closed"] and has_view[i]]
        eye_inner = [i for i in inner_base if rows[i]["m_eye_closed"] and has_view[i]]
        eye_y = np.asarray([rows[i]["y_eye_closed"] for i in eye_train], dtype=np.int64)
        eye_inner_y = np.asarray([rows[i]["y_eye_closed"] for i in eye_inner], dtype=np.int64)
        eye_head, eye_history, eye_metrics = train_binary(
            features[eye_train], eye_y,
            features[eye_inner], eye_inner_y,
            args=args, device=device, negative_name="open", positive_name="closed",
        )

        mouth_train = [i for i in train_base if rows[i]["m_yawning"] and has_view[i]]
        mouth_inner = [i for i in inner_base if rows[i]["m_yawning"] and has_view[i]]
        mouth_y = np.asarray([rows[i]["y_yawning"] for i in mouth_train], dtype=np.int64)
        mouth_inner_y = np.asarray([rows[i]["y_yawning"] for i in mouth_inner], dtype=np.int64)
        mouth_head, mouth_history, mouth_metrics = train_binary(
            features[mouth_train], mouth_y,
            features[mouth_inner], mouth_inner_y,
            args=args, device=device, negative_name="no_yawn", positive_name="yawn",
        )

        dist_train = [i for i in train_base if rows[i]["m_distracted"] and has_view[i]]
        dist_inner = [i for i in inner_base if rows[i]["m_distracted"] and has_view[i]]
        dist_y = np.asarray([rows[i]["y_distracted"] for i in dist_train], dtype=np.int64)
        dist_inner_y = np.asarray([rows[i]["y_distracted"] for i in dist_inner], dtype=np.int64)
        dist_head, dist_history, dist_metrics = train_binary(
            features[dist_train], dist_y,
            features[dist_inner], dist_inner_y,
            args=args, device=device, negative_name="alert", positive_name="distracted",
        )

        inner_drowsy = [i for i in inner_base if rows[i]["m_drowsy"] and has_view[i]]
        inner_yawn = [i for i in inner_base if rows[i]["m_yawning"] and has_view[i]]
        inner_dist = [i for i in inner_base if rows[i]["m_distracted"] and has_view[i]]

        drowsy_rows = [rows[i] for i in inner_drowsy]
        yawn_rows = [rows[i] for i in inner_yawn]
        dist_rows = [rows[i] for i in inner_dist]

        p_closed_inner = positive_prob(eye_head, features[inner_drowsy], device)
        p_yawn_inner = positive_prob(mouth_head, features[inner_yawn], device)
        p_dist_inner = positive_prob(dist_head, features[inner_dist], device)

        closed_smooth = smooth_by_session(drowsy_rows, p_closed_inner, WINDOW)
        yawn_smooth = smooth_by_session(yawn_rows, p_yawn_inner, WINDOW)
        dist_smooth = smooth_by_session(dist_rows, p_dist_inner, WINDOW)

        drowsy_truth = np.asarray([r["y_drowsy"] for r in drowsy_rows], dtype=np.int64)
        yawn_truth = np.asarray([r["y_yawning"] for r in yawn_rows], dtype=np.int64)
        dist_truth = np.asarray([r["y_distracted"] for r in dist_rows], dtype=np.int64)

        eye_threshold, eye_f1 = best_threshold(drowsy_truth, closed_smooth, THRESHOLD_GRID) \
            if len(drowsy_truth) and drowsy_truth.sum() > 0 else (0.5, float("nan"))
        mouth_threshold, mouth_f1 = best_threshold(yawn_truth, yawn_smooth, THRESHOLD_GRID) \
            if len(yawn_truth) and yawn_truth.sum() > 0 else (0.5, float("nan"))
        dist_threshold, dist_f1 = best_threshold(dist_truth, dist_smooth, THRESHOLD_GRID) \
            if len(dist_truth) and dist_truth.sum() > 0 else (0.5, float("nan"))

        thresholds = {
            "drowsy": float(eye_threshold),
            "yawning": float(mouth_threshold),
            "distracted": float(dist_threshold),
        }
        print(f"  {arm} fold {fold} thresholds: drowsy={eye_threshold:.2f} "
              f"yawn={mouth_threshold:.2f} dist={dist_threshold:.2f}")

        test_rows = [rows[i] for i in test_base]
        p_closed = np.zeros(len(test_base), dtype=np.float64)
        p_yawn = np.zeros(len(test_base), dtype=np.float64)
        p_dist = np.zeros(len(test_base), dtype=np.float64)

        eye_positions = [pos for pos, i in enumerate(test_base) if has_view[i]]
        if eye_positions:
            matrix = features[[test_base[pos] for pos in eye_positions]]
            for pos, value in zip(eye_positions, positive_prob(eye_head, matrix, device)):
                p_closed[pos] = value
            for pos, value in zip(eye_positions, positive_prob(mouth_head, matrix, device)):
                p_yawn[pos] = value
            for pos, value in zip(eye_positions, positive_prob(dist_head, matrix, device)):
                p_dist[pos] = value

        p_closed_smooth = smooth_by_session(test_rows, p_closed, WINDOW)
        p_yawn_smooth = smooth_by_session(test_rows, p_yawn, WINDOW)
        p_dist_smooth = smooth_by_session(test_rows, p_dist, WINDOW)

        for pos, row in enumerate(test_rows):
            task = "distraction" if row["m_distraction"] else "state"
            state_true = true_state(row, loose=False)
            state_true_loose = true_state(row, loose=True)
            state_pred = ""
            distracted_pred = ""
            if task == "state":
                state_pred = state_from_v2(p_closed_smooth[pos], p_yawn_smooth[pos], thresholds)
            else:
                distracted_pred = int(p_dist_smooth[pos] >= thresholds["distracted"])
            all_predictions.append({
                "arm": arm,
                "seed": args.seed,
                "fold": fold,
                "driver": row["driver"],
                "session": row["session"],
                "frame_index": row["frame_index"],
                "timestamp": row["timestamp"],
                "task": task,
                "y_drowsy": row["y_drowsy"],
                "m_drowsy": row["m_drowsy"],
                "y_yawning": row["y_yawning"],
                "m_yawning": row["m_yawning"],
                "m_yawning_loose": row["m_yawning_loose"],
                "y_distracted": row["y_distracted"],
                "m_distracted": row["m_distracted"],
                "p_drowsy": round(float(p_closed[pos]), 6),
                "p_yawning": round(float(p_yawn[pos]), 6),
                "p_distracted": round(float(p_dist[pos]), 6),
                "p_drowsy_smooth": round(float(p_closed_smooth[pos]), 6),
                "p_yawning_smooth": round(float(p_yawn_smooth[pos]), 6),
                "p_distracted_smooth": round(float(p_dist_smooth[pos]), 6),
                "state_true": state_true,
                "state_true_loose": state_true_loose,
                "state_pred": state_pred,
                "distracted_pred": distracted_pred,
                "threshold_drowsy": thresholds["drowsy"],
                "threshold_yawning": thresholds["yawning"],
                "threshold_distracted": thresholds["distracted"],
                "v2_valid": row["v2_valid"],
                "mar_available": row["mar_available"],
            })

        checkpoint_dir = CHECKPOINT_DIR / arm / f"fold_{fold}"
        save_binary_head_checkpoint(
            checkpoint_dir / "eye_state.pt", eye_head,
            feature_dim=features.shape[1], label_names=["open", "closed"],
            feature_view=view, img_size=448 if view == "whole448" else 224,
            thresholds={"drowsy": thresholds["drowsy"]}, fold=fold,
            train_drivers=train_drivers, inner_val_drivers=inner_drivers,
            test_drivers=test_drivers, best_epoch=eye_metrics["best_epoch"],
            metrics=eye_metrics,
        )
        save_binary_head_checkpoint(
            checkpoint_dir / "mouth_yawn.pt", mouth_head,
            feature_dim=features.shape[1], label_names=["no_yawn", "yawn"],
            feature_view=view, img_size=448 if view == "whole448" else 224,
            thresholds={"yawning": thresholds["yawning"]}, fold=fold,
            train_drivers=train_drivers, inner_val_drivers=inner_drivers,
            test_drivers=test_drivers, best_epoch=mouth_metrics["best_epoch"],
            metrics=mouth_metrics,
        )
        save_binary_head_checkpoint(
            checkpoint_dir / "distraction.pt", dist_head,
            feature_dim=features.shape[1], label_names=["alert", "distracted"],
            feature_view=view, img_size=448 if view == "whole448" else 224,
            thresholds={"distracted": thresholds["distracted"]}, fold=fold,
            train_drivers=train_drivers, inner_val_drivers=inner_drivers,
            test_drivers=test_drivers, best_epoch=dist_metrics["best_epoch"],
            metrics=dist_metrics,
        )

        for name, history in (
            ("eye_state", eye_history), ("mouth_yawn", mouth_history),
            ("distraction", dist_history),
        ):
            write_rows(RESULTS_DIR / f"history_{arm}_{name}_fold{fold}.csv",
                       history, list(history[0].keys()))

        summary["folds"][str(fold)] = {
            "test_drivers": test_drivers,
            "inner_val_drivers": inner_drivers,
            "train_drivers": train_drivers,
            "thresholds": thresholds,
            "inner_f1": {
                "eye": float(eye_f1), "mouth": float(mouth_f1),
                "distraction": float(dist_f1),
            },
            "heads": {
                "eye": eye_metrics, "mouth": mouth_metrics,
                "distraction": dist_metrics,
            },
        }

    summary["thresholds_mean"] = {
        label: float(np.mean([summary["folds"][str(f)]["thresholds"][label]
                              for f in fold_numbers]))
        for label in ("drowsy", "yawning", "distracted")
    }
    summary["thresholds_std"] = {
        label: float(np.std([summary["folds"][str(f)]["thresholds"][label]
                             for f in fold_numbers]))
        for label in ("drowsy", "yawning", "distracted")
    }
    write_rows(predictions_path, all_predictions, PREDICTION_FIELDS)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{arm}] predictions -> {predictions_path}")
    return summary


def main() -> None:
    args = parse_args()
    arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
    unknown = [arm for arm in arms if arm not in ARM_VIEWS]
    if unknown:
        raise SystemExit(f"Unknown arms: {unknown}")
    fold_numbers = [int(v) for v in args.folds.split(",") if v.strip()]

    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")
    rows = load_manifest()
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    print(f"Manifest rows: {len(rows)}")

    for arm in arms:
        view = ARM_VIEWS[arm]
        print(f"\n=== {arm} ({view}) ===")
        features, has_view = load_dense_features(view, len(rows))
        print(f"  cached rows: {int(has_view.sum())}/{len(rows)}")
        run_arm(arm, view, rows, folds, features, has_view,
                args=args, device=device, fold_numbers=fold_numbers)


if __name__ == "__main__":
    main()
