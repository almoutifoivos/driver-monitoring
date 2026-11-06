"""Late-fusion distraction test for the DMD gaze & distraction model.

Loads the two trained branches (eye + mouth), tunes the fusion weight on the
validation participant crops, then runs a held-out distraction test on three
RGB face videos.  One of the three videos is forced to be a glasses wearer.

Fusion is a late (decision-level) weighted average of the two branch
probabilities::

    p_distracted = w * p_eye + (1 - w) * p_mouth

``w`` and the decision threshold are selected on the validation crops by
macro-F1.  At video level the probabilities are averaged over a short rolling
window before thresholding.

Example::

    python src/benchmark_gaze_distraction.py \
        --eye-checkpoint checkpoints/gaze_eye/best.pt \
        --mouth-checkpoint checkpoints/gaze_mouth/best.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config import OUTPUT_DIR, PROJECT_ROOT, SEED
from data import build_transforms
from gaze_distraction import (
    annotation_member,
    assign_split,
    build_frame_labels,
    extract_members,
    load_catalog,
    sanitize_session,
    select_test_sessions,
    session_members,
)
from model import load_checkpoint
from regions import eye_region, eye_region_from_box, mouth_region, mouth_region_from_box
from utils import describe_device, get_device

DEFAULT_CATALOG = OUTPUT_DIR / "gaze_distraction_sessions.csv"
DEFAULT_MANIFEST = OUTPUT_DIR / "gaze_distraction_manifest.csv"
DEFAULT_OUTPUT = OUTPUT_DIR / "gaze_distraction"
DEFAULT_EYE = PROJECT_ROOT / "checkpoints" / "gaze_eye" / "best.pt"
DEFAULT_MOUTH = PROJECT_ROOT / "checkpoints" / "gaze_mouth" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Late-fusion distraction test on held-out DMD face videos.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--eye-checkpoint", type=Path, default=DEFAULT_EYE)
    parser.add_argument("--mouth-checkpoint", type=Path, default=DEFAULT_MOUTH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--videos", type=str, default="",
                        help="Comma-separated session keys; default = 3 random test videos.")
    parser.add_argument("--num-videos", type=int, default=3)
    parser.add_argument("--val-participants", type=str, default="gE_29,gZ_37",
                        help="Participant split used when building the dataset.")
    parser.add_argument("--test-participants", type=str, default="gA_1,gC_13",
                        help="Participant split used when building the dataset.")
    parser.add_argument("--stride", type=int, default=3,
                        help="Process every Nth video frame.")
    parser.add_argument("--smooth-window", type=float, default=0.5,
                        help="Rolling-average window in seconds.")
    parser.add_argument("--threshold", type=float, default=-1.0,
                        help="Fixed distracted threshold; <0 = tune on validation.")
    parser.add_argument("--fusion", choices=["weighted", "mean"], default="weighted")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Debug: cap processed frames per video (0 = all).")
    return parser.parse_args()


class ManifestCrops(Dataset):
    def __init__(self, rows: List[dict], path_field: str, transform):
        self.rows = rows
        self.path_field = path_field
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = Image.open(PROJECT_ROOT / row[self.path_field]).convert("RGB")
        label = 1 if row["class"] == "distracted" else 0
        return self.transform(image), label


@torch.no_grad()
def score_manifest(model, rows: List[dict], path_field: str, transform,
                   device: torch.device, batch_size: int,
                   distracted_index: int) -> np.ndarray:
    dataset = ManifestCrops(rows, path_field, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    scores = []
    for images, _ in loader:
        images = images.to(device)
        probabilities = torch.softmax(model(images), dim=1)
        scores.append(probabilities[:, distracted_index].cpu().numpy())
    return np.concatenate(scores) if scores else np.zeros(0, dtype=np.float32)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1_scores = []
    for class_index in (0, 1):
        true_positive = int(np.sum((y_true == class_index) & (y_pred == class_index)))
        false_positive = int(np.sum((y_true != class_index) & (y_pred == class_index)))
        false_negative = int(np.sum((y_true == class_index) & (y_pred != class_index)))
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1_scores.append(2 * precision * recall / max(precision + recall, 1e-12))
    return float(np.mean(f1_scores))


def tune_fusion(eye_scores: np.ndarray, mouth_scores: np.ndarray,
                labels: np.ndarray, mode: str, fixed_threshold: float
                ) -> Tuple[float, float, Dict[str, float]]:
    if mode == "mean":
        weights = [0.5]
    else:
        weights = np.linspace(0.0, 1.0, 21)
    thresholds = [fixed_threshold] if fixed_threshold >= 0 else np.linspace(0.25, 0.75, 21)

    best = (-1.0, 0.5, 0.5)
    for weight in weights:
        fused = weight * eye_scores + (1.0 - weight) * mouth_scores
        for threshold in thresholds:
            prediction = (fused >= threshold).astype(np.int8)
            f1 = macro_f1(labels, prediction)
            if f1 > best[0]:
                best = (f1, float(weight), float(threshold))

    f1, weight, threshold = best
    fused = weight * eye_scores + (1.0 - weight) * mouth_scores
    prediction = (fused >= threshold).astype(np.int8)
    details = {
        "val_macro_f1": f1,
        "val_accuracy": float(np.mean(prediction == labels)),
        "val_alert_recall": float(np.mean(prediction[labels == 0] == 0)) if np.any(labels == 0) else 0.0,
        "val_distracted_recall": float(np.mean(prediction[labels == 1] == 1)) if np.any(labels == 1) else 0.0,
    }
    return weight, threshold, details


def crops_for_frame(frame: np.ndarray, locator):
    box = locator.largest_face(frame)
    if box is None:
        return None, None, "no_face"
    landmarks = locator.last_landmarks
    if landmarks:
        eye = eye_region(frame, landmarks)
        mouth = mouth_region(frame, landmarks)
        geometry = "landmarks"
    else:
        eye = eye_region_from_box(frame, box)
        mouth = mouth_region_from_box(frame, box)
        geometry = "box"
    if eye is None or mouth is None or eye.size == 0 or mouth.size == 0:
        return None, None, "bad_crop"
    return eye, mouth, geometry


@torch.no_grad()
def run_video(row: dict, video_path: Path, annotation_path: Path, *,
              eye_model, mouth_model, eye_transform, mouth_transform,
              eye_distracted_index: int, mouth_distracted_index: int,
              locator, device: torch.device, args, weight: float,
              threshold: float, output_dir: Path) -> Dict[str, object]:
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))["openlabel"]
    labels = build_frame_labels(annotation)
    session_id = sanitize_session(row["key"])

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 29.76
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or len(labels)
    frame_end = min(total, len(labels)) - 1
    stride = max(1, args.stride)
    buffer_length = max(1, int(round(args.smooth_window * fps / stride)))
    eye_buffer: List[float] = []
    mouth_buffer: List[float] = []

    y_true: List[int] = []
    y_pred: List[int] = []
    frame_rows: List[dict] = []
    prediction_counts: Counter = Counter()
    processed = 0
    no_face = 0
    ignored = 0
    start = time.perf_counter()

    try:
        for frame_index in range(0, frame_end + 1, stride):
            if args.max_frames > 0 and processed >= args.max_frames:
                break
            success, frame = capture.read()
            if not success:
                break
            # read() consumes every frame; skip the rest of the stride quickly.
            for _ in range(stride - 1):
                if not capture.grab():
                    break

            truth = int(labels[frame_index]) if frame_index < len(labels) else -1
            eye, mouth, geometry = crops_for_frame(frame, locator)
            if eye is None or mouth is None:
                no_face += 1
                state = "no_face"
                eye_probability = float("nan")
                mouth_probability = float("nan")
                fused_probability = float("nan")
            else:
                eye_tensor = eye_transform(Image.fromarray(cv2.cvtColor(eye, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
                mouth_tensor = mouth_transform(Image.fromarray(cv2.cvtColor(mouth, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
                eye_probability = float(torch.softmax(eye_model(eye_tensor), dim=1)[0, eye_distracted_index])
                mouth_probability = float(torch.softmax(mouth_model(mouth_tensor), dim=1)[0, mouth_distracted_index])

                eye_buffer.append(eye_probability)
                mouth_buffer.append(mouth_probability)
                if len(eye_buffer) > buffer_length:
                    eye_buffer.pop(0)
                if len(mouth_buffer) > buffer_length:
                    mouth_buffer.pop(0)
                smoothed_eye = float(np.mean(eye_buffer))
                smoothed_mouth = float(np.mean(mouth_buffer))
                fused_probability = weight * smoothed_eye + (1.0 - weight) * smoothed_mouth
                state = "distracted" if fused_probability >= threshold else "alert"

            prediction_counts[state] += 1
            if truth < 0:
                ignored += 1
            else:
                y_true.append(truth)
                y_pred.append(int(round(fused_probability >= threshold)) if state != "no_face" else -1)
            frame_rows.append({
                "frame": frame_index,
                "seconds": round(frame_index / fps, 3),
                "ground_truth": "ignore" if truth < 0 else ("distracted" if truth == 1 else "alert"),
                "prediction": state,
                "eye_p_distracted": None if np.isnan(eye_probability) else round(eye_probability, 6),
                "mouth_p_distracted": None if np.isnan(mouth_probability) else round(mouth_probability, 6),
                "fused_p_distracted": None if np.isnan(fused_probability) else round(fused_probability, 6),
                "geometry": geometry,
            })
            processed += 1
            if processed % 500 == 0:
                elapsed = time.perf_counter() - start
                print(f"    {processed} frames ({processed / max(elapsed, 1e-6):.1f} fps)",
                      flush=True)
    finally:
        capture.release()

    y_true_array = np.asarray(y_true, dtype=np.int8)
    y_pred_array = np.asarray(y_pred, dtype=np.int8)
    valid = y_pred_array >= 0
    accuracy = float(np.mean(y_true_array[valid] == y_pred_array[valid])) if np.any(valid) else 0.0
    f1 = macro_f1(y_true_array[valid], y_pred_array[valid]) if np.any(valid) else 0.0

    per_class = {}
    for class_index, class_name in ((0, "alert"), (1, "distracted")):
        true_positive = int(np.sum((y_true_array == class_index) & (y_pred_array == class_index)))
        false_positive = int(np.sum((y_true_array != class_index) & (y_pred_array == class_index)))
        false_negative = int(np.sum((y_true_array == class_index) & (y_pred_array != class_index)))
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        per_class[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
            "support": int(np.sum(y_true_array == class_index)),
        }

    frame_csv = output_dir / f"test_{session_id}_frames.csv"
    with frame_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(frame_rows[0].keys()))
        writer.writeheader()
        writer.writerows(frame_rows)

    plot_path = output_dir / f"test_{session_id}.png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        seconds = [item["seconds"] for item in frame_rows]
        truth = [np.nan if item["ground_truth"] == "ignore"
                 else (1 if item["ground_truth"] == "distracted" else 0)
                 for item in frame_rows]
        fused = [np.nan if item["fused_p_distracted"] is None
                 else item["fused_p_distracted"] for item in frame_rows]
        fig, axes = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
        axes[0].fill_between(seconds, truth, step="post", alpha=0.25, color="#c0392b",
                             label="ground truth distracted")
        axes[0].set_ylabel("GT")
        axes[0].set_yticks([0, 1])
        axes[0].set_yticklabels(["alert", "distracted"])
        axes[0].legend(loc="upper right")
        axes[0].grid(alpha=0.3)
        axes[1].plot(seconds, fused, color="#1f77b4", linewidth=1, label="fused p(distracted)")
        axes[1].axhline(threshold, color="#7a1020", linestyle="--", linewidth=1,
                        label=f"threshold {threshold:.2f}")
        axes[1].set_ylim(0, 1)
        axes[1].set_xlabel("seconds")
        axes[1].set_ylabel("probability")
        axes[1].legend(loc="upper right")
        axes[1].grid(alpha=0.3)
        fig.suptitle(f"{row['participant']} | glasses={row['glasses']} | "
                     f"eye+mouth late fusion")
        fig.tight_layout()
        fig.savefig(plot_path, dpi=140)
        plt.close(fig)
    except Exception as error:  # noqa: BLE001 - plots are optional
        print(f"    plot skipped: {error}")

    return {
        "key": row["key"],
        "participant": row["participant"],
        "split": row["split"],
        "glasses": row["glasses"],
        "annotation_type": "distraction" if row.get("ann_distraction") else "gaze",
        "video": row.get("rgb_face", str(video_path)),
        "source_member": row.get("rgb_face", ""),
        "frames_processed": processed,
        "frames_scored": int(valid.sum()),
        "frames_ignored": ignored,
        "no_face_frames": no_face,
        "gt_alert": int(np.sum(y_true_array == 0)),
        "gt_distracted": int(np.sum(y_true_array == 1)),
        "pred_alert": prediction_counts.get("alert", 0),
        "pred_distracted": prediction_counts.get("distracted", 0),
        "pred_no_face": prediction_counts.get("no_face", 0),
        "accuracy": accuracy,
        "macro_f1": f1,
        "per_class": per_class,
        "frame_csv": str(frame_csv),
        "plot": str(plot_path),
    }


def main() -> None:
    args = parse_args()
    args.catalog = args.catalog.resolve()
    args.manifest = args.manifest.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")

    eye_model, eye_checkpoint = load_checkpoint(args.eye_checkpoint, device=device)
    mouth_model, mouth_checkpoint = load_checkpoint(args.mouth_checkpoint, device=device)
    eye_names = list(eye_checkpoint["class_names"])
    mouth_names = list(mouth_checkpoint["class_names"])
    eye_distracted_index = eye_names.index("distracted")
    mouth_distracted_index = mouth_names.index("distracted")
    eye_transform = build_transforms(img_size=int(eye_checkpoint.get("img_size", 224)))[1]
    mouth_transform = build_transforms(img_size=int(mouth_checkpoint.get("img_size", 224)))[1]
    print(f"Eye checkpoint:   {args.eye_checkpoint} | classes: {eye_names}")
    print(f"Mouth checkpoint: {args.mouth_checkpoint} | classes: {mouth_names}")

    # Tune late fusion on validation crops.
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))
    val_rows = [row for row in manifest_rows if row["split"] == "val"]
    if not val_rows:
        raise SystemExit("No validation rows in the manifest; cannot tune fusion.")

    print(f"Scoring {len(val_rows)} validation crops with both branches...")
    eye_scores = score_manifest(eye_model, val_rows, "eye_path", eye_transform,
                                device, args.batch_size, eye_distracted_index)
    mouth_scores = score_manifest(mouth_model, val_rows, "mouth_path", mouth_transform,
                                  device, args.batch_size, mouth_distracted_index)
    labels = np.asarray([1 if row["class"] == "distracted" else 0 for row in val_rows],
                        dtype=np.int8)
    weight, threshold, fusion_details = tune_fusion(
        eye_scores, mouth_scores, labels, args.fusion, args.threshold)
    print(f"Late fusion: w_eye={weight:.2f}, w_mouth={1 - weight:.2f}, "
          f"threshold={threshold:.2f} (val macro-F1 {fusion_details['val_macro_f1']:.4f})")

    fusion_info = {
        "fusion": args.fusion,
        "weight_eye": weight,
        "weight_mouth": 1.0 - weight,
        "threshold": threshold,
        "val_rows": len(val_rows),
        **fusion_details,
    }
    (args.output_dir / "fusion.json").write_text(
        json.dumps(fusion_info, indent=2), encoding="utf-8")

    # Choose 3 held-out test videos, forcing one glasses wearer.
    catalog = load_catalog(args.catalog)
    val_participants = {item.strip() for item in args.val_participants.split(",") if item.strip()}
    test_participants = {item.strip() for item in args.test_participants.split(",") if item.strip()}
    for row in catalog:
        row["split"] = assign_split(row["participant"], val_participants, test_participants)
    if args.videos:
        wanted = {item.strip() for item in args.videos.split(",") if item.strip()}
        selected = [row for row in catalog if row["key"] in wanted]
        if len(selected) != len(wanted):
            missing = wanted - {row["key"] for row in selected}
            raise SystemExit(f"Unknown video key(s): {sorted(missing)}")
    else:
        selected = select_test_sessions(catalog, count=args.num_videos, seed=args.seed)
    if not selected:
        raise SystemExit("No test videos selected.")

    print("\nSelected test videos:")
    for row in selected:
        print(f"  - {row['key']} | {row['participant']} | glasses={row['glasses']} | "
              f"{'distraction' if row.get('ann_distraction') else 'gaze'}")

    from face import FaceLocator

    locator = FaceLocator()
    tmp_root = args.output_dir / "_tmp"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, object]] = []
    try:
        # Extract only the selected face videos + annotations, one archive at a time.
        grouped: Dict[str, List[dict]] = {}
        for row in selected:
            grouped.setdefault(row["archive"], []).append(row)

        extracted: Dict[str, Path] = {}
        for archive_name, rows in grouped.items():
            archive = PROJECT_ROOT / "raw" / "dmd" / "gaze & distractions" / archive_name
            wanted = [member for row in rows for member in session_members(row)]
            tmp_dir = Path(tempfile.mkdtemp(prefix="test_", dir=str(tmp_root)))
            found = extract_members(archive, wanted, tmp_dir / "files")
            extracted.update(found)

        for position, row in enumerate(selected, start=1):
            print(f"\n[{position}/{len(selected)}] {row['key']} "
                  f"(glasses={row['glasses']})", flush=True)
            video_path = extracted.get(row["rgb_face"])
            annotation_path = extracted.get(annotation_member(row))
            if video_path is None or annotation_path is None:
                print("  SKIP: missing extracted member")
                continue
            result = run_video(
                row, video_path, annotation_path,
                eye_model=eye_model, mouth_model=mouth_model,
                eye_transform=eye_transform, mouth_transform=mouth_transform,
                eye_distracted_index=eye_distracted_index,
                mouth_distracted_index=mouth_distracted_index,
                locator=locator, device=device, args=args,
                weight=weight, threshold=threshold, output_dir=args.output_dir,
            )
            print(f"  accuracy {result['accuracy']:.4f} | macro-F1 {result['macro_f1']:.4f} | "
                  f"scored {result['frames_scored']} frames | no face {result['no_face_frames']}")
            results.append(result)
    finally:
        locator.close()
        shutil.rmtree(tmp_root, ignore_errors=True)

    if not results:
        raise SystemExit("No videos were evaluated.")

    # Aggregate across the selected videos.
    total_scored = sum(int(result["frames_scored"]) for result in results)
    weighted_accuracy = sum(result["accuracy"] * result["frames_scored"]
                            for result in results) / max(total_scored, 1)
    aggregate = {
        "videos": len(results),
        "frames_scored": total_scored,
        "accuracy_mean_over_videos": float(np.mean([r["accuracy"] for r in results])),
        "accuracy_weighted_by_frames": float(weighted_accuracy),
        "macro_f1_mean_over_videos": float(np.mean([r["macro_f1"] for r in results])),
        "videos_with_glasses": sum(1 for r in results
                                   if str(r["glasses"]).lower() == "true"),
    }

    csv_path = args.output_dir / "test_per_video.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["key", "participant", "glasses", "annotation_type", "frames_processed",
                  "frames_scored", "frames_ignored", "no_face_frames", "gt_alert",
                  "gt_distracted", "pred_alert", "pred_distracted", "pred_no_face",
                  "accuracy", "macro_f1", "frame_csv", "plot"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    payload = {
        "fusion": fusion_info,
        "selected_videos": [row["key"] for row in selected],
        "aggregate": aggregate,
        "per_video": results,
    }
    (args.output_dir / "test_per_video.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")

    print("\nAggregate:")
    print(f"  videos: {aggregate['videos']} "
          f"(glasses: {aggregate['videos_with_glasses']})")
    print(f"  accuracy: mean {aggregate['accuracy_mean_over_videos']:.4f} | "
          f"frame-weighted {aggregate['accuracy_weighted_by_frames']:.4f}")
    print(f"  macro-F1: mean {aggregate['macro_f1_mean_over_videos']:.4f}")
    print(f"  results: {csv_path}")
    print(f"  details: {args.output_dir / 'test_per_video.json'}")


if __name__ == "__main__":
    main()
