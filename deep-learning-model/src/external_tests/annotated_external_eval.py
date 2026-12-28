"""Frame-level external check on the annotated in-car dataset.

The dataset is an Edge Impulse export with per-frame eye/mouth bounding boxes:
  mata_terbuka / mata_terpejam = open / closed eyes
  tidak_menguap / menguap       = no yawn / yawn

Two conditions are evaluated with the DMD 5-fold heads:
  1. full pipeline: face detector + DMD eye/mouth crops;
  2. annotated crops: the dataset's own eye/mouth boxes.

No target training or threshold tuning.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import json
import statistics as stats
import zipfile
from pathlib import Path

import cv2
import numpy as np
import timm
import torch

from face import FaceLocator
from regions import eye_region, mouth_region
from utils import describe_device, get_device
from wfml_config import CHECKPOINT_DIR, MODEL_NAME, RESULTS_DIR
from wfml_data import to_tensor
from wfml_model import load_binary_head_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(r"C:\Users\almou\Desktop\yawDD\Annotated Drowsiness Detection Dataset Captured Us")
OUT_DIR = PROJECT_ROOT / "experiments" / "annotated_external"
IMG_SIZE = 224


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


def metrics(y, p):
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
    return {
        "n": len(y), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / max(len(y), 1),
        "macro_f1": (f1 + f10) / 2.0,
        "f1": f1, "precision": precision, "recall": recall,
    }


def mean_sd(values):
    values = list(values)
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(stats.mean(values)), float(stats.stdev(values))


def fmt(pair):
    return f"{pair[0]:.3f} ± {pair[1]:.3f}"


def crop_array(image, box, pad=0.20):
    x, y, w, h = [int(round(v)) for v in box]
    px = int(round(w * pad)); py = int(round(h * pad))
    x0 = max(0, x - px); y0 = max(0, y - py)
    x1 = min(image.shape[1], x + w + px); y1 = min(image.shape[0], y + h + py)
    if x1 <= x0 or y1 <= y0:
        return None
    return image[y0:y1, x0:x1]


def tensorize(crop):
    if crop is None or crop.size == 0:
        return None
    image = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return to_tensor(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries = json.loads((DATA_ROOT / "modelling" / "info.labels").read_text(encoding="utf-8"))["files"]
    zips = {
        "training": zipfile.ZipFile(DATA_ROOT / "modelling" / "training.zip"),
        "testing": zipfile.ZipFile(DATA_ROOT / "modelling" / "testing.zip"),
    }

    device = get_device("cpu")
    locator = FaceLocator()
    backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0)
    backbone.to(device)
    backbone.eval()

    config = json.loads((RESULTS_DIR / "drowsiness_realtime" / "deploy_config.json")
                        .read_text(encoding="utf-8"))
    folds = [1, 2, 3, 4, 5]
    heads = {}
    for fold in folds:
        eye_head, _ = load_binary_head_checkpoint(
            CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "eye_state.pt", "cpu")
        mouth_head, _ = load_binary_head_checkpoint(
            CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "mouth_yawn.pt", "cpu")
        eye_head.eval(); mouth_head.eval()
        heads[fold] = (eye_head, mouth_head)

    rows = []
    coverage = []
    for index, entry in enumerate(entries, start=1):
        if index % 100 == 0:
            print(f"  {index}/{len(entries)}")
        category = entry["category"]
        zip_handle = zips.get(category)
        if zip_handle is None:
            continue
        try:
            data = zip_handle.read(entry["path"])
        except KeyError:
            continue
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            continue

        boxes = entry.get("boundingBoxes", [])
        eye_boxes = [b for b in boxes if b["label"] in ("mata_terbuka", "mata_terpejam")]
        mouth_boxes = [b for b in boxes if b["label"] in ("menguap", "tidak_menguap")]
        eye_label = None
        if any(b["label"] == "mata_terpejam" for b in eye_boxes):
            eye_label = 1
        elif any(b["label"] == "mata_terbuka" for b in eye_boxes):
            eye_label = 0
        mouth_label = None
        if any(b["label"] == "menguap" for b in mouth_boxes):
            mouth_label = 1
        elif any(b["label"] == "tidak_menguap" for b in mouth_boxes):
            mouth_label = 0
        if eye_label is None and mouth_label is None:
            continue

        # Full pipeline.
        locator.largest_face(image)
        full_eye = full_mouth = None
        if locator.last_landmarks is not None:
            full_eye = eye_region(image, locator.last_landmarks)
            full_mouth = mouth_region(image, locator.last_landmarks)
        full_eye_t = tensorize(full_eye)
        full_mouth_t = tensorize(full_mouth)
        coverage.append({
            "file": entry["name"], "eye": eye_label, "mouth": mouth_label,
            "face": int(full_eye_t is not None and full_mouth_t is not None),
        })
        if full_eye_t is None or full_mouth_t is None:
            continue

        # Annotated boxes.
        box_eye = box_mouth = None
        if eye_boxes:
            x0 = min(b["x"] for b in eye_boxes); y0 = min(b["y"] for b in eye_boxes)
            x1 = max(b["x"] + b["width"] for b in eye_boxes)
            y1 = max(b["y"] + b["height"] for b in eye_boxes)
            box_eye = crop_array(image, (x0, y0, x1 - x0, y1 - y0))
        if mouth_boxes:
            b = mouth_boxes[0]
            box_mouth = crop_array(image, (b["x"], b["y"], b["width"], b["height"]))
        box_eye_t = tensorize(box_eye)
        box_mouth_t = tensorize(box_mouth)

        with torch.inference_mode():
            full_eye_feat = backbone(full_eye_t.unsqueeze(0))
            full_mouth_feat = backbone(full_mouth_t.unsqueeze(0))
            box_eye_feat = backbone(box_eye_t.unsqueeze(0)) if box_eye_t is not None else None
            box_mouth_feat = backbone(box_mouth_t.unsqueeze(0)) if box_mouth_t is not None else None

            for fold in folds:
                eye_head, mouth_head = heads[fold]
                cfg = config["folds"][str(fold)]
                p_full_eye = float(torch.softmax(eye_head(full_eye_feat), dim=1)[0, 1])
                p_full_mouth = float(torch.softmax(mouth_head(full_mouth_feat), dim=1)[0, 1])
                p_box_eye = (float(torch.softmax(eye_head(box_eye_feat), dim=1)[0, 1])
                             if box_eye_feat is not None else float("nan"))
                p_box_mouth = (float(torch.softmax(mouth_head(box_mouth_feat), dim=1)[0, 1])
                               if box_mouth_feat is not None else float("nan"))

                def z(value, mean, std):
                    return (value - float(mean)) / max(float(std), 1e-4)

                rows.append({
                    "file": entry["name"], "fold": fold,
                    "eye_label": eye_label, "mouth_label": mouth_label,
                    "p_full_eye": p_full_eye, "p_full_mouth": p_full_mouth,
                    "p_box_eye": p_box_eye, "p_box_mouth": p_box_mouth,
                    "z_full_eye": z(p_full_eye, cfg["fallback_mean_drowsy"], cfg["fallback_std_drowsy"]),
                    "z_full_mouth": z(p_full_mouth, cfg["fallback_mean_yawning"], cfg["fallback_std_yawning"]),
                    "z_box_eye": z(p_box_eye, cfg["fallback_mean_drowsy"], cfg["fallback_std_drowsy"]),
                    "z_box_mouth": z(p_box_mouth, cfg["fallback_mean_yawning"], cfg["fallback_std_yawning"]),
                    "pred_full_eye": int((p_full_eye if config.get("drowsy_transform", "z_expanding") == "raw" else z(p_full_eye, cfg["fallback_mean_drowsy"], cfg["fallback_std_drowsy"])) >= float(cfg["threshold_drowsy"])),
                    "pred_full_mouth": int(z(p_full_mouth, cfg["fallback_mean_yawning"], cfg["fallback_std_yawning"]) >= float(cfg["threshold_yawning"])),
                    "pred_box_eye": int(z(p_box_eye, cfg["fallback_mean_drowsy"], cfg["fallback_std_drowsy"]) >= float(cfg["threshold_drowsy"])) if np.isfinite(p_box_eye) else -1,
                    "pred_box_mouth": int(z(p_box_mouth, cfg["fallback_mean_yawning"], cfg["fallback_std_yawning"]) >= float(cfg["threshold_yawning"])) if np.isfinite(p_box_mouth) else -1,
                })

    for handle in zips.values():
        handle.close()

    fields = list(rows[0].keys())
    with (OUT_DIR / "per_frame.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    with (OUT_DIR / "coverage.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(coverage[0].keys()))
        writer.writeheader(); writer.writerows(coverage)

    summary = {}
    for task, label_field, spec in (
        ("eye_full", "eye_label", ("p_full_eye", "pred_full_eye")),
        ("eye_box", "eye_label", ("p_box_eye", "pred_box_eye")),
        ("mouth_full", "mouth_label", ("p_full_mouth", "pred_full_mouth")),
        ("mouth_box", "mouth_label", ("p_box_mouth", "pred_box_mouth")),
    ):
        fold_metrics = []
        for fold in folds:
            subset = [r for r in rows if r["fold"] == fold and r[label_field] is not None]
            subset = [r for r in subset if np.isfinite(float(r[spec[0]])) and int(r[spec[1]]) >= 0]
            y = [int(r[label_field]) for r in subset]
            score = [float(r[spec[0]]) for r in subset]
            pred = [int(r[spec[1]]) for r in subset]
            m = metrics(y, pred)
            m["auc"] = auc(y, score)
            fold_metrics.append(m)
        summary[task] = {
            field: mean_sd([m[field] for m in fold_metrics])
            for field in ("accuracy", "macro_f1", "f1", "precision", "recall", "auc")
        }

    lines = [
        "# Annotated in-car dataset: frame-level eye/mouth check",
        "",
        "DMD 5-fold heads, no target training, no threshold tuning. Per-frame labels",
        "from the dataset's bounding boxes. `full` = face detector + DMD crops;",
        "`box` = the dataset's own eye/mouth boxes. Thresholded predictions use the",
        "fold fallback z-score and the DMD threshold.",
        "",
        "| task | accuracy | macro-F1 | F1 (positive) | precision | recall | AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task, values in summary.items():
        lines.append(
            f"| {task} | {fmt(values['accuracy'])} | {fmt(values['macro_f1'])} | "
            f"{fmt(values['f1'])} | {fmt(values['precision'])} | {fmt(values['recall'])} | "
            f"{fmt(values['auc'])} |"
        )
    face_rate = sum(r["face"] for r in coverage) / max(len(coverage), 1)
    lines += ["", f"Face coverage (full pipeline): {face_rate:.3f} ({len(coverage)} frames)."]
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== Annotated in-car dataset (frame level) ===")
    for task, values in summary.items():
        print(f"{task:10s} AUC={fmt(values['auc'])}  macro-F1={fmt(values['macro_f1'])}  "
              f"acc={fmt(values['accuracy'])}")
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
