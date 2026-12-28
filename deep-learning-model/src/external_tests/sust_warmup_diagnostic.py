"""Diagnostic: does the 10 s warm-up explain the SUST failure?

Compares, on a stratified SUST clip sample:
  * current: DMD fallback z, warmup = 30 frames (whole clip)
  * shorter warm-ups: 15, 10 and 5 frames, then expanding session stats
  * transductive: whole-clip mean/std (upper bound only)
  * raw: mean smoothed p(drowsy)

No target tuning. Fold 4 is used for this diagnostic.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import random
import statistics as stats
from pathlib import Path

import numpy as np
import timm
import torch

from drowsiness_realtime_eval import causal_expanding, causal_smooth
from face import FaceLocator
from sust_external_eval import extract_clip
from utils import describe_device, get_device
from wfml_config import CHECKPOINT_DIR, MODEL_NAME, RESULTS_DIR
from wfml_model import load_binary_head_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = Path(r"C:\Users\almou\Desktop\yawDD\SUST Driver Drowsiness Dataset")
DEFAULT_OUT = PROJECT_ROOT / "experiments" / "sust_warmup_diagnostic"


def auc(y, score):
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


def accuracy_at(y, score, threshold=0.5):
    pred = [1 if value >= threshold else 0 for value in score]
    return sum(1 for a, b in zip(y, pred) if a == b) / len(y)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--per-class", type=int, default=150)
    parser.add_argument("--fold", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    clips = []
    for folder, label in (("drowsiness", 1), ("not drowsiness", 0)):
        paths = sorted((args.data / folder).glob("*.mp4"))
        selected = rng.sample(paths, min(args.per_class, len(paths)))
        clips.extend((path, label) for path in selected)
    print(f"Diagnostic clips: {len(clips)}")

    device = get_device(args.device)
    locator = FaceLocator()
    backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0)
    backbone.to(device)
    backbone.eval()

    eye_head, _ = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{args.fold}" / "eye_state.pt", "cpu")
    mouth_head, _ = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{args.fold}" / "mouth_yawn.pt", "cpu")
    eye_head.eval()
    mouth_head.eval()

    config = json.loads((RESULTS_DIR / "drowsiness_realtime" / "deploy_config.json")
                        .read_text(encoding="utf-8"))
    fold_cfg = config["folds"][str(args.fold)]
    window = max(1, int(config.get("window_frames", 2)))
    fallback_d = (float(fold_cfg["fallback_mean_drowsy"]),
                  float(fold_cfg["fallback_std_drowsy"]))
    fallback_y = (float(fold_cfg["fallback_mean_yawning"]),
                  float(fold_cfg["fallback_std_yawning"]))
    threshold_d = float(fold_cfg["threshold_drowsy"])
    threshold_y = float(fold_cfg["threshold_yawning"])

    scores = {
        "raw_mean_p": [], "raw_max_p": [],
        "current_w30_max_z": [], "w15_max_z": [], "w10_max_z": [], "w5_max_z": [],
        "transductive_max_z": [],
    }
    labels = []
    rows = []

    for index, (path, label) in enumerate(clips, start=1):
        if index % 50 == 0 or index == len(clips):
            print(f"  {index}/{len(clips)}")
        records = extract_clip(path, locator, backbone, device, 3.0, 64)
        valid = [r for r in records if r["eye_feature"] is not None]
        if len(valid) < 3:
            continue
        eye_features = torch.from_numpy(np.stack([r["eye_feature"] for r in valid])).float()
        with torch.inference_mode():
            p_drowsy = torch.softmax(eye_head(eye_features), dim=1)[:, 1].numpy()
        rows_meta = [{"session": path.stem, "frame_index": r["frame_index"]} for r in valid]
        smooth = causal_smooth(rows_meta, p_drowsy, window)

        if smooth.std() < 1e-4:
            transductive = np.zeros_like(smooth)
        else:
            transductive = (smooth - smooth.mean()) / smooth.std()

        variants = {
            "current_w30": causal_expanding(rows_meta, smooth, *fallback_d, 30),
            "w15": causal_expanding(rows_meta, smooth, *fallback_d, 15),
            "w10": causal_expanding(rows_meta, smooth, *fallback_d, 10),
            "w5": causal_expanding(rows_meta, smooth, *fallback_d, 5),
            "transductive": transductive,
        }

        labels.append(label)
        scores["raw_mean_p"].append(float(smooth.mean()))
        scores["raw_max_p"].append(float(smooth.max()))
        for name, values in variants.items():
            scores[f"{name}_max_z"].append(float(np.max(values)))

    print("\nAUC by score (clip-level, stratified sample):")
    for name, values in scores.items():
        print(f"  {name:14s} AUC={auc(labels, values):.3f}  "
              f"acc@0.5={accuracy_at(labels, values):.3f}")

    with (args.out / "diagnostic.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["score", "auc", "accuracy_at_0.5"])
        for name, values in scores.items():
            writer.writerow([name, f"{auc(labels, values):.6f}",
                             f"{accuracy_at(labels, values):.6f}"])
    print(f"\nWrote {args.out / 'diagnostic.csv'}")


if __name__ == "__main__":
    main()
