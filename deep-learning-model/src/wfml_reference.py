"""Reference evaluation of the existing (frozen) V2 checkpoints on gB_9/gE_29.

These checkpoints were trained with the old participant split, where gB_9 and
gE_29 are both held out. They are scored on the same sampled frames as WF-ML so
the thesis can quote a direct reference in addition to the retrained V2 baseline.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import build_transforms
from model import load_checkpoint
from wfml_config import RESULTS_DIR, PROJECT_ROOT, SAMPLE_FPS, SMOOTH_SECONDS
from wfml_data import load_manifest
from wfml_evaluate import distraction_metrics, label_report, state_report
from wfml_metrics import smooth_by_session
from utils import describe_device, get_device


WINDOW = max(1, int(round(SMOOTH_SECONDS * SAMPLE_FPS)))
EYE_THRESHOLD = 0.3
MOUTH_THRESHOLD = 0.5
FUSION_WEIGHT = 0.55
DISTRACTION_THRESHOLD = 0.45


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score the frozen V2 checkpoints on gB_9/gE_29 manifest frames.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--drivers", type=str, default="gB_9,gE_29")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=Path,
                        default=RESULTS_DIR / "reference_existing_checkpoints.json")
    return parser.parse_args()


def predict(model, transform, path: Path, device: torch.device, index: int) -> float:
    image = Image.open(path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    return float(probs[index])


def true_state(row: dict, loose: bool = False) -> str:
    yawn_mask = row["m_yawning_loose"] if loose else row["m_yawning"]
    if yawn_mask and row["y_yawning"]:
        return "yawning"
    if row["m_drowsy"]:
        return "drowsy" if row["y_drowsy"] else "alert"
    return ""


def main() -> None:
    args = parse_args()
    drivers = [driver.strip() for driver in args.drivers.split(",") if driver.strip()]
    device = get_device(args.device)
    print(f"Device: {describe_device(device)} | drivers: {drivers}")

    rows = [row for row in load_manifest()
            if row["driver"] in drivers and row["v2_valid"] == 1 and row["face_path"]]

    eye_model, eye_checkpoint = load_checkpoint(
        PROJECT_ROOT / "checkpoints" / "eyes_clean" / "best.pt", device=device)
    mouth_model, mouth_checkpoint = load_checkpoint(
        PROJECT_ROOT / "checkpoints" / "mouth" / "best.pt", device=device)
    deye_model, deye_checkpoint = load_checkpoint(
        PROJECT_ROOT / "checkpoints" / "integrated_gaze" / "gaze_eye" / "best.pt",
        device=device)
    dmouth_model, dmouth_checkpoint = load_checkpoint(
        PROJECT_ROOT / "checkpoints" / "integrated_gaze" / "gaze_mouth" / "best.pt",
        device=device)

    _, eye_transform = build_transforms(img_size=int(eye_checkpoint.get("img_size", 224)))
    _, mouth_transform = build_transforms(img_size=int(mouth_checkpoint.get("img_size", 224)))
    _, deye_transform = build_transforms(img_size=int(deye_checkpoint.get("img_size", 224)))
    _, dmouth_transform = build_transforms(img_size=int(dmouth_checkpoint.get("img_size", 224)))

    eye_closed_index = list(eye_checkpoint["class_names"]).index("closed")
    mouth_yawn_index = list(mouth_checkpoint["class_names"]).index("yawn")
    deye_index = list(deye_checkpoint["class_names"]).index("distracted")
    dmouth_index = list(dmouth_checkpoint["class_names"]).index("distracted")

    p_closed = np.zeros(len(rows), dtype=np.float64)
    p_yawn = np.zeros(len(rows), dtype=np.float64)
    p_deye = np.zeros(len(rows), dtype=np.float64)
    p_dmouth = np.zeros(len(rows), dtype=np.float64)
    for index, row in enumerate(rows):
        if row["m_state"]:
            p_closed[index] = predict(
                eye_model, eye_transform, PROJECT_ROOT / row["eye_path"], device,
                eye_closed_index)
            p_yawn[index] = predict(
                mouth_model, mouth_transform, PROJECT_ROOT / row["mouth_path"], device,
                mouth_yawn_index)
        else:
            p_deye[index] = predict(
                deye_model, deye_transform, PROJECT_ROOT / row["eye_path"], device,
                deye_index)
            p_dmouth[index] = predict(
                dmouth_model, dmouth_transform, PROJECT_ROOT / row["mouth_path"], device,
                dmouth_index)
        if (index + 1) % 500 == 0:
            print(f"  {index + 1}/{len(rows)}", flush=True)

    p_closed_smooth = smooth_by_session(rows, p_closed, WINDOW)
    p_yawn_smooth = smooth_by_session(rows, p_yawn, WINDOW)
    p_deye_smooth = smooth_by_session(rows, p_deye, WINDOW)
    p_dmouth_smooth = smooth_by_session(rows, p_dmouth, WINDOW)
    p_dist_smooth = FUSION_WEIGHT * p_deye_smooth + (1.0 - FUSION_WEIGHT) * p_dmouth_smooth

    predictions: list[dict] = []
    for index, row in enumerate(rows):
        task = "distraction" if row["m_distraction"] else "state"
        state_pred = ""
        distracted_pred = ""
        if task == "state":
            if p_yawn_smooth[index] >= MOUTH_THRESHOLD:
                state_pred = "yawning"
            elif p_closed_smooth[index] >= EYE_THRESHOLD:
                state_pred = "drowsy"
            else:
                state_pred = "alert"
        else:
            distracted_pred = int(p_dist_smooth[index] >= DISTRACTION_THRESHOLD)
        predictions.append({
            **row,
            "task": task,
            "state_true": true_state(row, loose=False),
            "state_true_loose": true_state(row, loose=True),
            "state_pred": state_pred,
            "distracted_pred": distracted_pred,
            "p_drowsy_smooth": float(p_closed_smooth[index]),
            "p_yawning_smooth": float(p_yawn_smooth[index]),
            "p_distracted_smooth": float(p_dist_smooth[index]),
            "threshold_drowsy": EYE_THRESHOLD,
            "threshold_yawning": MOUTH_THRESHOLD,
            "threshold_distracted": DISTRACTION_THRESHOLD,
        })

    metrics = {
        "drivers": drivers,
        "rows": len(rows),
        "protocol": {
            "eye_threshold": EYE_THRESHOLD,
            "mouth_threshold": MOUTH_THRESHOLD,
            "fusion_weight_eye": FUSION_WEIGHT,
            "distraction_threshold": DISTRACTION_THRESHOLD,
            "smoothing": SMOOTH_SECONDS,
            "note": "Frozen checkpoints; no retraining. Same sampled frames as WF-ML.",
        },
        "state": state_report(predictions, "state_true"),
        "state_loose": state_report(predictions, "state_true_loose"),
        "distraction": distraction_metrics(predictions),
        "drowsy": label_report(predictions, "drowsy", "m_drowsy"),
        "yawning": label_report(predictions, "yawning", "m_yawning"),
        "distracted": label_report(predictions, "distracted", "m_distracted"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({
        "state_macro_f1": metrics["state"]["pooled"].get("macro_f1"),
        "distraction_macro_f1": metrics["distraction"].get("macro_f1"),
        "drowsy_f1": metrics["drowsy"]["pooled"].get("f1"),
        "yawning_f1": metrics["yawning"]["pooled"].get("f1"),
        "distracted_f1": metrics["distracted"]["pooled"].get("f1"),
    }, indent=2))
    print(f"Reference metrics -> {args.output}")


if __name__ == "__main__":
    main()
