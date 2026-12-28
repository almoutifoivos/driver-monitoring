"""Zero-shot external drowsiness validation on the SUST-DDD dataset.

SUST-DDD: 2074 ten-second clips from 19 participants during real driving, labeled
``drowsiness`` or ``not drowsiness`` (folder name). No subject IDs are available.

Protocol
--------
* No target training and no target threshold tuning.
* DMD 5-fold V2 heads; DMD fold thresholds, fallback statistics and causal
  expanding z-score from ``results/drowsiness_realtime/deploy_config.json``.
* 3 fps sampling (same as DMD). Because each clip is 10 s, the 10 s warm-up covers
  the whole clip: this measures **cold-start** clip-level performance.
* Clip score = fraction of sampled frames whose state is not ``alert``.
* Pre-declared clip rule: ``majority`` = score >= 0.5. ``any`` = score > 0.
* Threshold-free AUC is also reported for the fraction, mean p(drowsy) and max
  z(drowsy); no threshold is chosen on SUST.

Outputs: ``experiments/sust_external/``
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import statistics as stats
from pathlib import Path

import cv2
import numpy as np
import timm
import torch

from drowsiness_realtime_eval import causal_expanding, causal_smooth
from face import FaceLocator
from regions import eye_region, mouth_region
from utils import describe_device, get_device
from wfml_config import CHECKPOINT_DIR, MODEL_NAME, RESULTS_DIR
from wfml_data import to_tensor
from wfml_model import load_binary_head_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = Path(r"C:\Users\almou\Desktop\yawDD\SUST Driver Drowsiness Dataset")
DEFAULT_OUT = PROJECT_ROOT / "experiments" / "sust_external"

IMG_SIZE = 224
TARGET_FPS = 3.0
BATCH_SIZE = 64


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def crop_tensor(crop: np.ndarray) -> torch.Tensor:
    image = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return to_tensor(image)


def extract_clip(path: Path, locator: FaceLocator, backbone: torch.nn.Module,
                 device: torch.device, target_fps: float,
                 batch_size: int) -> list[dict]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return []
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps / target_fps)))
    records: list[dict] = []
    pending_eye: list[torch.Tensor] = []
    pending_mouth: list[torch.Tensor] = []
    pending: list[dict] = []

    def flush() -> None:
        if not pending:
            return
        eye = torch.stack(pending_eye).to(device)
        mouth = torch.stack(pending_mouth).to(device)
        with torch.inference_mode():
            features = backbone(torch.cat([eye, mouth], dim=0))
        count = len(pending)
        eye_features = features[:count].detach().cpu().numpy()
        mouth_features = features[count:].detach().cpu().numpy()
        for record, ef, mf in zip(pending, eye_features, mouth_features):
            record["eye_feature"] = ef
            record["mouth_feature"] = mf
        pending_eye.clear()
        pending_mouth.clear()
        pending.clear()

    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % stride:
            index += 1
            continue
        locator.largest_face(frame)
        eye = mouth = None
        if locator.last_landmarks is not None:
            eye = eye_region(frame, locator.last_landmarks)
            mouth = mouth_region(frame, locator.last_landmarks)
        record = {
            "session": path.stem,
            "frame_index": index,
            "eye_feature": None,
            "mouth_feature": None,
        }
        records.append(record)
        if eye is not None and mouth is not None and eye.size and mouth.size:
            pending_eye.append(crop_tensor(eye))
            pending_mouth.append(crop_tensor(mouth))
            pending.append(record)
            if len(pending) >= batch_size:
                flush()
        index += 1
    flush()
    capture.release()
    return records


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def clip_metrics(y: list[int], p: list[int]) -> dict:
    tp = sum(1 for a, b in zip(y, p) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y, p) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y, p) if a == 1 and b == 0)
    tn = sum(1 for a, b in zip(y, p) if a == 0 and b == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    precision0 = tn / (tn + fn) if tn + fn else 0.0
    recall0 = tn / (tn + fp) if tn + fp else 0.0
    f10 = 2 * precision0 * recall0 / (precision0 + recall0) if precision0 + recall0 else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "n": len(y), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / max(len(y), 1),
        "macro_f1": (f1 + f10) / 2.0,
        "precision": precision, "recall": recall, "specificity": specificity,
    }


def auc(y: list[int], score: list[float]) -> float:
    """Rank-based AUC with average ranks for ties."""
    order = sorted(range(len(score)), key=lambda i: score[i])
    ranks = [0.0] * len(score)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and score[order[j + 1]] == score[order[i]]:
            j += 1
        rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    positives = sum(1 for value in y if value == 1)
    negatives = len(y) - positives
    if not positives or not negatives:
        return 0.0
    rank_sum = sum(rank for rank, value in zip(ranks, y) if value == 1)
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def mean_sd(values):
    values = list(values)
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(stats.mean(values)), float(stats.stdev(values))


def fmt(pair):
    return f"{pair[0]:.3f} ± {pair[1]:.3f}"


def write_csv(path: Path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--folds", type=str, default="1,2,3,4,5")
    parser.add_argument("--target-fps", type=float, default=TARGET_FPS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--limit", type=int, default=0, help="Optional clip limit for a smoke test.")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    clips = []
    for folder, label in (("drowsiness", 1), ("not drowsiness", 0)):
        for path in sorted((args.data / folder).glob("*.mp4")):
            clips.append((path, label))
    if args.limit:
        clips = clips[: args.limit]
    print(f"Clips: {len(clips)} (drowsy={sum(l for _, l in clips)})")

    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")
    locator = FaceLocator()
    backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0)
    backbone.to(device)
    backbone.eval()

    config = json.loads((RESULTS_DIR / "drowsiness_realtime" / "deploy_config.json")
                        .read_text(encoding="utf-8"))
    folds = [int(value) for value in args.folds.split(",") if value.strip()]
    heads = {}
    for fold in folds:
        eye_head, _ = load_binary_head_checkpoint(
            CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "eye_state.pt", "cpu")
        mouth_head, _ = load_binary_head_checkpoint(
            CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "mouth_yawn.pt", "cpu")
        eye_head.eval()
        mouth_head.eval()
        heads[fold] = (eye_head, mouth_head)

    window = max(1, int(config.get("window_frames", 2)))
    warmup = max(1, int(config.get("warmup_frames", 30)))

    per_clip_fold: list[dict] = []
    coverage: list[dict] = []
    for clip_index, (path, label) in enumerate(clips, start=1):
        if clip_index % 100 == 0 or clip_index == len(clips):
            print(f"  {clip_index}/{len(clips)}  {path.name}")
        records = extract_clip(path, locator, backbone, device,
                               args.target_fps, args.batch_size)
        valid = [r for r in records if r["eye_feature"] is not None]
        coverage.append({
            "clip": path.stem,
            "label": label,
            "sampled": len(records),
            "valid": len(valid),
            "valid_fraction": len(valid) / max(len(records), 1),
        })
        if len(valid) < 3:
            continue

        eye_features = torch.from_numpy(np.stack([r["eye_feature"] for r in valid])).float()
        mouth_features = torch.from_numpy(np.stack([r["mouth_feature"] for r in valid])).float()
        rows = [{"session": path.stem, "frame_index": r["frame_index"]} for r in valid]

        for fold in folds:
            eye_head, mouth_head = heads[fold]
            with torch.inference_mode():
                p_drowsy = torch.softmax(eye_head(eye_features), dim=1)[:, 1].numpy()
                p_yawning = torch.softmax(mouth_head(mouth_features), dim=1)[:, 1].numpy()
            smooth_d = causal_smooth(rows, p_drowsy, window)
            smooth_y = causal_smooth(rows, p_yawning, window)
            fold_cfg = config["folds"][str(fold)]
            if config.get("drowsy_transform", "z_expanding") == "raw":
                z_d = smooth_d
            else:
                z_d = causal_expanding(
                    rows, smooth_d,
                    float(fold_cfg["fallback_mean_drowsy"]),
                    float(fold_cfg["fallback_std_drowsy"]), warmup)
            z_y = causal_expanding(
                rows, smooth_y,
                float(fold_cfg["fallback_mean_yawning"]),
                float(fold_cfg["fallback_std_yawning"]), warmup)
            states = [
                "yawning" if zy >= float(fold_cfg["threshold_yawning"])
                else ("drowsy" if zd >= float(fold_cfg["threshold_drowsy"]) else "alert")
                for zd, zy in zip(z_d, z_y)
            ]
            non_alert = [1 if state != "alert" else 0 for state in states]
            per_clip_fold.append({
                "clip": path.stem,
                "label": label,
                "fold": fold,
                "valid_frames": len(valid),
                "non_alert_fraction": float(np.mean(non_alert)),
                "mean_p_drowsy": float(np.mean(p_drowsy)),
                "mean_z_drowsy": float(np.mean(z_d)),
                "max_z_drowsy": float(np.max(z_d)),
                "majority_pred": 1 if np.mean(non_alert) >= 0.5 else 0,
                "any_pred": 1 if np.mean(non_alert) > 0.0 else 0,
            })

    if not per_clip_fold:
        raise SystemExit("no clips were processed")

    write_csv(args.out / "per_clip_fold.csv", per_clip_fold, [
        "clip", "label", "fold", "valid_frames", "non_alert_fraction",
        "mean_p_drowsy", "mean_z_drowsy", "max_z_drowsy",
        "majority_pred", "any_pred",
    ])
    write_csv(args.out / "coverage.csv", coverage, [
        "clip", "label", "sampled", "valid", "valid_fraction",
    ])

    fold_rows = []
    for fold in folds:
        rows = [r for r in per_clip_fold if r["fold"] == fold]
        y = [int(r["label"]) for r in rows]
        majority_pred = [int(r["majority_pred"]) for r in rows]
        any_pred = [int(r["any_pred"]) for r in rows]
        majority = clip_metrics(y, majority_pred)
        any_metrics = clip_metrics(y, any_pred)
        fold_rows.append({
            "fold": fold,
            "clips": len(rows),
            "majority_accuracy": majority["accuracy"],
            "majority_macro_f1": majority["macro_f1"],
            "majority_precision": majority["precision"],
            "majority_recall": majority["recall"],
            "majority_specificity": majority["specificity"],
            "any_accuracy": any_metrics["accuracy"],
            "any_macro_f1": any_metrics["macro_f1"],
            "any_precision": any_metrics["precision"],
            "any_recall": any_metrics["recall"],
            "any_specificity": any_metrics["specificity"],
            "auc_fraction": auc(y, [float(r["non_alert_fraction"]) for r in rows]),
            "auc_mean_p": auc(y, [float(r["mean_p_drowsy"]) for r in rows]),
            "auc_mean_z": auc(y, [float(r["mean_z_drowsy"]) for r in rows]),
            "auc_max_z": auc(y, [float(r["max_z_drowsy"]) for r in rows]),
        })
    write_csv(args.out / "per_fold.csv", fold_rows, list(fold_rows[0].keys()))

    summary = {"folds": len(fold_rows), "clips": int(stats.mean([r["clips"] for r in fold_rows]))}
    for field in fold_rows[0]:
        if field in ("fold", "clips"):
            continue
        summary[f"{field}_mean"], summary[f"{field}_sd"] = mean_sd(
            [float(r[field]) for r in fold_rows])
    write_csv(args.out / "summary.csv", [summary], list(summary.keys()))

    valid_fractions = [float(r["valid_fraction"]) for r in coverage]
    lines = [
        "# SUST-DDD external drowsiness validation",
        "",
        "Zero-shot: no target training, no target threshold tuning. All clips are",
        "held out. DMD 5-fold heads, DMD thresholds and the causal expanding z-score.",
        "Each clip is 10 s, so the 10 s warm-up covers the whole clip (cold-start).",
        "",
        f"Clips: {len(per_clip_fold)//len(folds)} (drowsy={sum(1 for r in per_clip_fold if r['fold']==folds[0] and r['label']==1)}) | "
        f"folds: {len(folds)}",
        f"Face coverage: mean {stats.mean(valid_fractions):.3f}, min {min(valid_fractions):.3f}",
        "",
        "## Clip-level results (mean ± sample SD across folds)",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| Majority rule accuracy | {fmt((summary['majority_accuracy_mean'], summary['majority_accuracy_sd']))} |",
        f"| Majority rule macro-F1 | {fmt((summary['majority_macro_f1_mean'], summary['majority_macro_f1_sd']))} |",
        f"| Majority rule precision | {fmt((summary['majority_precision_mean'], summary['majority_precision_sd']))} |",
        f"| Majority rule recall | {fmt((summary['majority_recall_mean'], summary['majority_recall_sd']))} |",
        f"| Majority rule specificity | {fmt((summary['majority_specificity_mean'], summary['majority_specificity_sd']))} |",
        f"| Any-event accuracy | {fmt((summary['any_accuracy_mean'], summary['any_accuracy_sd']))} |",
        f"| Any-event macro-F1 | {fmt((summary['any_macro_f1_mean'], summary['any_macro_f1_sd']))} |",
        f"| AUC (non-alert fraction) | {fmt((summary['auc_fraction_mean'], summary['auc_fraction_sd']))} |",
        f"| AUC (mean p drowsy) | {fmt((summary['auc_mean_p_mean'], summary['auc_mean_p_sd']))} |",
        f"| AUC (mean z drowsy) | {fmt((summary['auc_mean_z_mean'], summary['auc_mean_z_sd']))} |",
        f"| AUC (max z drowsy) | {fmt((summary['auc_max_z_mean'], summary['auc_max_z_sd']))} |",
        "",
        "Majority rule = clip is drowsy if at least 50% of sampled frames are non-alert.",
        "Any-event rule = clip is drowsy if at least one sampled frame is non-alert.",
        "No threshold was chosen on SUST.",
    ]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== SUST-DDD external drowsiness (clip level, mean ± SD across folds) ===")
    print(f"majority macro-F1 {fmt((summary['majority_macro_f1_mean'], summary['majority_macro_f1_sd']))}")
    print(f"majority accuracy {fmt((summary['majority_accuracy_mean'], summary['majority_accuracy_sd']))}")
    print(f"any-event macro-F1 {fmt((summary['any_macro_f1_mean'], summary['any_macro_f1_sd']))}")
    print(f"AUC fraction      {fmt((summary['auc_fraction_mean'], summary['auc_fraction_sd']))}")
    print(f"AUC mean p drowsy {fmt((summary['auc_mean_p_mean'], summary['auc_mean_p_sd']))}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
