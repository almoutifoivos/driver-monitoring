"""Evaluate the DMD eye/mouth heads on all annotated frames in the local
"Annotated Drowsiness Detection Dataset Captured Us" export.

Sources
-------
* modelling/training.zip + testing.zip  (700 annotated frames)
* other_testing.zip, extracted           (16,842 annotated frames, 47 sequences)

Per frame: full DMD pipeline (face detector + eye/mouth crops) and the dataset's
own annotated boxes. Five DMD folds, no target training or threshold tuning.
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
import zipfile
from pathlib import Path

import cv2
import numpy as np
import timm
import torch

from annotated_external_eval import auc, crop_array, metrics, mean_sd, tensorize
from face import FaceLocator
from regions import eye_region, mouth_region
from utils import describe_device, get_device
from wfml_config import CHECKPOINT_DIR, MODEL_NAME, RESULTS_DIR
from wfml_model import load_binary_head_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(r"C:\Users\almou\Desktop\yawDD\Annotated Drowsiness Detection Dataset Captured Us")
OTHER_ROOT = Path(r"C:\Users\almou\AppData\Local\Temp\opencode\annotated_other\other_testing")
OUT_DIR = PROJECT_ROOT / "experiments" / "annotated_all"
FOLDS = [1, 2, 3, 4, 5]


def eye_label(boxes):
    labels = [b["label"].strip().lower() for b in boxes]
    if any("terpejam" in value for value in labels):
        return 1
    if any("terbuk" in value for value in labels):
        return 0
    return None


def mouth_label(boxes):
    labels = [b["label"].strip().lower() for b in boxes]
    if any("menguap" in value and "tidak" not in value for value in labels):
        return 1
    if any("tidak" in value and "menguap" in value for value in labels):
        return 0
    return None


def iter_modelling():
    entries = json.loads(
        (DATA_ROOT / "modelling" / "info.labels").read_text(encoding="utf-8")
    )["files"]
    zips = {
        "training": zipfile.ZipFile(DATA_ROOT / "modelling" / "training.zip"),
        "testing": zipfile.ZipFile(DATA_ROOT / "modelling" / "testing.zip"),
    }
    for entry in entries:
        handle = zips.get(entry["category"])
        if handle is None:
            continue
        try:
            data = handle.read(entry["path"])
        except KeyError:
            continue
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            continue
        boxes = entry.get("boundingBoxes", [])
        yield "modelling", entry["name"], entry["name"], image, eye_label(boxes), mouth_label(boxes), boxes
    for handle in zips.values():
        handle.close()


def iter_other():
    for folder in sorted(OTHER_ROOT.iterdir()):
        labels_path = folder / "output.labels"
        if not labels_path.is_file():
            continue
        payload = json.loads(labels_path.read_text(encoding="utf-8"))
        for entry in payload["files"]:
            image_path = folder / entry["name"]
            if not image_path.is_file():
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            boxes = entry.get("boundingBoxes", [])
            yield "other_testing", folder.name, entry["name"], image, eye_label(boxes), mouth_label(boxes), boxes


def fmt(value):
    return f"{value[0]:.3f} ± {value[1]:.3f}"


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--max-modelling", type=int, default=0)
    parser.add_argument("--max-other", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device = get_device("cpu")
    locator = FaceLocator()
    backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0)
    backbone.to(device); backbone.eval()

    config = json.loads((RESULTS_DIR / "drowsiness_realtime" / "deploy_config.json")
                        .read_text(encoding="utf-8"))
    heads = {}
    for fold in FOLDS:
        eye_head, _ = load_binary_head_checkpoint(
            CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "eye_state.pt", "cpu")
        mouth_head, _ = load_binary_head_checkpoint(
            CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "mouth_yawn.pt", "cpu")
        eye_head.eval(); mouth_head.eval()
        heads[fold] = (eye_head, mouth_head)

    rows = []
    coverage = []
    counters = {"modelling": 0, "other_testing": 0}
    sources = [("modelling", iter_modelling(), args.max_modelling),
               ("other_testing", iter_other(), args.max_other)]
    for source, generator, limit in sources:
        for item_index, (_, video, name, image, e_label, m_label, boxes) in enumerate(generator, start=1):
            if limit and item_index > limit:
                break
            if e_label is None and m_label is None:
                continue
            counters[source] += 1
            if counters[source] % 500 == 0:
                print(f"  {source}: {counters[source]}")

            locator.largest_face(image)
            full_eye = full_mouth = None
            if locator.last_landmarks is not None:
                full_eye = eye_region(image, locator.last_landmarks)
                full_mouth = mouth_region(image, locator.last_landmarks)
            full_eye_t = tensorize(full_eye)
            full_mouth_t = tensorize(full_mouth)
            coverage.append({
                "source": source, "video": video, "file": name,
                "eye_label": e_label, "mouth_label": m_label,
                "face": int(full_eye_t is not None and full_mouth_t is not None),
            })
            if full_eye_t is None or full_mouth_t is None:
                continue

            eye_boxes = [b for b in boxes if b["label"].strip().lower().startswith("mata")]
            mouth_boxes = [b for b in boxes
                           if "menguap" in b["label"].strip().lower()
                           or "tidak" in b["label"].strip().lower()]
            box_eye_t = box_mouth_t = None
            if eye_boxes:
                x0 = min(b["x"] for b in eye_boxes); y0 = min(b["y"] for b in eye_boxes)
                x1 = max(b["x"] + b["width"] for b in eye_boxes)
                y1 = max(b["y"] + b["height"] for b in eye_boxes)
                box_eye_t = tensorize(crop_array(image, (x0, y0, x1 - x0, y1 - y0)))
            if mouth_boxes:
                b = mouth_boxes[0]
                box_mouth_t = tensorize(crop_array(image, (b["x"], b["y"], b["width"], b["height"])))

            with torch.inference_mode():
                full_eye_feat = backbone(full_eye_t.unsqueeze(0))
                full_mouth_feat = backbone(full_mouth_t.unsqueeze(0))
                box_eye_feat = backbone(box_eye_t.unsqueeze(0)) if box_eye_t is not None else None
                box_mouth_feat = backbone(box_mouth_t.unsqueeze(0)) if box_mouth_t is not None else None

                for fold in FOLDS:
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

                    z_full_eye = z(p_full_eye, cfg["fallback_mean_drowsy"], cfg["fallback_std_drowsy"])
                    z_full_mouth = z(p_full_mouth, cfg["fallback_mean_yawning"], cfg["fallback_std_yawning"])
                    z_box_eye = z(p_box_eye, cfg["fallback_mean_drowsy"], cfg["fallback_std_drowsy"])
                    z_box_mouth = z(p_box_mouth, cfg["fallback_mean_yawning"], cfg["fallback_std_yawning"])
                    rows.append({
                        "source": source, "video": video, "file": name, "fold": fold,
                        "eye_label": e_label, "mouth_label": m_label,
                        "p_full_eye": p_full_eye, "p_full_mouth": p_full_mouth,
                        "p_box_eye": p_box_eye, "p_box_mouth": p_box_mouth,
                        "z_full_eye": z_full_eye, "z_full_mouth": z_full_mouth,
                        "z_box_eye": z_box_eye, "z_box_mouth": z_box_mouth,
                        "pred_full_eye": int((p_full_eye if config.get("drowsy_transform", "z_expanding") == "raw" else z_full_eye) >= float(cfg["threshold_drowsy"])),
                        "pred_full_mouth": int(z_full_mouth >= float(cfg["threshold_yawning"])),
                        "pred_box_eye": int((p_box_eye if config.get("drowsy_transform", "z_expanding") == "raw" else z_box_eye) >= float(cfg["threshold_drowsy"])) if np.isfinite(p_box_eye) else -1,
                        "pred_box_mouth": int(z_box_mouth >= float(cfg["threshold_yawning"])) if np.isfinite(p_box_mouth) else -1,
                    })

    fields = list(rows[0].keys())
    write_csv(args.out / "per_frame.csv", rows, fields)
    write_csv(args.out / "coverage.csv", coverage, list(coverage[0].keys()))

    summary_rows = []
    for source in ("modelling", "other_testing", "all"):
        for task, label_field, score_field, pred_field in (
            ("eye_full", "eye_label", "p_full_eye", "pred_full_eye"),
            ("eye_box", "eye_label", "p_box_eye", "pred_box_eye"),
            ("mouth_full", "mouth_label", "p_full_mouth", "pred_full_mouth"),
            ("mouth_box", "mouth_label", "p_box_mouth", "pred_box_mouth"),
        ):
            fold_metrics = []
            for fold in FOLDS:
                subset = [
                    row for row in rows
                    if row["fold"] == fold
                    and row[label_field] is not None
                    and (source == "all" or row["source"] == source)
                    and np.isfinite(float(row[score_field]))
                    and int(row[pred_field]) >= 0
                ]
                y = [int(row[label_field]) for row in subset]
                score = [float(row[score_field]) for row in subset]
                pred = [int(row[pred_field]) for row in subset]
                if not y:
                    continue
                metrics_row = metrics(y, pred)
                metrics_row["auc"] = auc(y, score)
                metrics_row["n_frames"] = len(y)
                fold_metrics.append(metrics_row)
            if not fold_metrics:
                continue
            entry = {"source": source, "task": task}
            for field in ("accuracy", "macro_f1", "f1", "precision", "recall", "auc"):
                entry[f"{field}_mean"], entry[f"{field}_sd"] = mean_sd(
                    [m[field] for m in fold_metrics])
            entry["n_frames"] = int(stats.mean([m["n_frames"] for m in fold_metrics]))
            summary_rows.append(entry)
    write_csv(args.out / "summary.csv", summary_rows, list(summary_rows[0].keys()))

    # Per-video summary for other_testing (full pipeline).
    per_video = []
    for video in sorted({row["video"] for row in rows if row["source"] == "other_testing"}):
        for task, label_field, score_field, pred_field in (
            ("eye_full", "eye_label", "p_full_eye", "pred_full_eye"),
            ("mouth_full", "mouth_label", "p_full_mouth", "pred_full_mouth"),
        ):
            fold_auc = []
            fold_f1 = []
            for fold in FOLDS:
                subset = [
                    row for row in rows
                    if row["fold"] == fold and row["source"] == "other_testing"
                    and row["video"] == video and row[label_field] is not None
                    and np.isfinite(float(row[score_field]))
                    and int(row[pred_field]) >= 0
                ]
                y = [int(row[label_field]) for row in subset]
                score = [float(row[score_field]) for row in subset]
                pred = [int(row[pred_field]) for row in subset]
                if len(y) < 2:
                    continue
                fold_auc.append(auc(y, score))
                fold_f1.append(metrics(y, pred)["macro_f1"])
            if fold_auc:
                per_video.append({
                    "video": video, "task": task,
                    "n_frames": int(np.mean([
                        sum(1 for row in rows
                            if row["fold"] == 1 and row["source"] == "other_testing"
                            and row["video"] == video and row[label_field] is not None)
                    ])),
                    "auc_mean": float(np.mean(fold_auc)),
                    "auc_sd": float(np.std(fold_auc, ddof=1)) if len(fold_auc) > 1 else 0.0,
                    "macro_f1_mean": float(np.mean(fold_f1)),
                    "macro_f1_sd": float(np.std(fold_f1, ddof=1)) if len(fold_f1) > 1 else 0.0,
                })
    write_csv(args.out / "per_video.csv", per_video, list(per_video[0].keys()))

    lines = [
        "# Annotated in-car dataset: all annotated frames",
        "",
        "DMD 5-fold heads, no target training, no threshold tuning. Per-frame",
        "eye/mouth labels from the dataset bounding boxes. `full` = face detector +",
        "DMD crops; `box` = the dataset's annotated boxes. Thresholded predictions",
        "use the DMD fold fallback z-score and the DMD threshold.",
        "",
        f"Frames: modelling={counters['modelling']}, other_testing={counters['other_testing']}",
        "",
        "| source | task | frames | accuracy | macro-F1 | F1 | precision | recall | AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['source']} | {row['task']} | {row['n_frames']} | "
            f"{fmt((row['accuracy_mean'], row['accuracy_sd']))} | "
            f"{fmt((row['macro_f1_mean'], row['macro_f1_sd']))} | "
            f"{fmt((row['f1_mean'], row['f1_sd']))} | "
            f"{fmt((row['precision_mean'], row['precision_sd']))} | "
            f"{fmt((row['recall_mean'], row['recall_sd']))} | "
            f"{fmt((row['auc_mean'], row['auc_sd']))} |"
        )
    face_rate = sum(row["face"] for row in coverage) / max(len(coverage), 1)
    lines += ["", f"Face coverage: {face_rate:.3f} ({len(coverage)} frames)."]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== All annotated frames ===")
    for row in summary_rows:
        if row["source"] == "all":
            print(f"{row['task']:10s} AUC={fmt((row['auc_mean'], row['auc_sd']))} "
                  f"macro-F1={fmt((row['macro_f1_mean'], row['macro_f1_sd']))}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
