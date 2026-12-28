"""Annotated demo videos for the whole-frame vs eye/mouth comparison.

Produces three synchronized videos for one driver:
  * whole-frame WF-ML with live probabilities/state,
  * the V2 eye/mouth crops with per-crop outputs,
  * a side-by-side comparison.

Uses the fold-specific checkpoints where the selected driver is an outer test
driver, so the demo matches the reported cross-validation setup.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from PIL import Image

from data import build_transforms
from face import FaceLocator
from regions import LEFT_EYE, MOUTH, RIGHT_EYE
from wfml_config import CHECKPOINT_DIR, MODEL_NAME, PROJECT_ROOT, RESULTS_DIR
from wfml_data import letterbox_rgb, to_tensor
from wfml_model import load_binary_head_checkpoint, load_head_checkpoint
from utils import describe_device, get_device


DRIVER_FOLDS = {
    "gB_9": {
        "fold": 4,
        "video": PROJECT_ROOT / "raw" / "dmd" / "dmd" / "gB" / "9" / "s5"
        / "gB_9_s5_2019-03-07T16;31;48+01;00_rgb_face.mp4",
    },
    "gB_10": {
        "fold": 3,
        "video": PROJECT_ROOT / "raw" / "dmd" / "dmd" / "gB" / "10" / "s5"
        / "gB_10_s5_2019-03-12T10;35;20+01;00_rgb_face.mp4",
    },
    "gE_29": {
        "fold": 3,
        "video": PROJECT_ROOT / "raw" / "dmd" / "dmd" / "gE" / "29" / "s5"
        / "gE_29_s5_2019-03-15T13;51;09+01;00_rgb_face.mp4",
    },
}

ALERT = (0, 200, 0)
DROWSY = (0, 165, 255)
YAWNING = (0, 0, 255)
GREY = (190, 190, 190)
WHITE = (245, 245, 245)
PANEL_BG = (28, 28, 28)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create synchronized whole-frame and crop demo videos.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--driver", choices=sorted(DRIVER_FOLDS), default="gB_9")
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--limit-seconds", type=float, default=75.0)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def state_colour(state: str) -> tuple[int, int, int]:
    return {"alert": ALERT, "drowsy": DROWSY, "yawning": YAWNING}.get(state, GREY)


def draw_text(frame, text, origin, scale=0.6, colour=WHITE, thickness=1):
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale,
                colour, thickness, cv2.LINE_AA)


def draw_bar(frame, x, y, width, height, label, value, colour):
    draw_text(frame, label, (x, y - 6), 0.48, GREY, 1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (65, 65, 65), -1)
    filled = int(max(0.0, min(1.0, value)) * width)
    cv2.rectangle(frame, (x, y), (x + filled, y + height), colour, -1)
    draw_text(frame, f"{value:.2f}", (x + width + 8, y + height - 1), 0.45, WHITE, 1)


def eye_box(landmarks, width, height):
    points = [(landmarks[i][0] * width, landmarks[i][1] * height)
              for i in LEFT_EYE + RIGHT_EYE]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, (y2 - y1) * 4.0, 64.0) * 1.25
    return (int(max(0, cx - side / 2)), int(max(0, cy - side / 2)),
            int(min(width, cx + side / 2)), int(min(height, cy + side / 2)))


def mouth_box(landmarks, width, height, pad=0.55):
    points = [(landmarks[i][0] * width, landmarks[i][1] * height) for i in MOUTH]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * pad)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return (int(max(0, cx - side / 2)), int(max(0, cy - side / 2)),
            int(min(width, cx + side / 2)), int(min(height, cy + side / 2)))


def scale_box(box, sx, sy):
    x1, y1, x2, y2 = box
    return int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)


def main() -> None:
    args = parse_args()
    driver = args.driver
    fold = args.fold or DRIVER_FOLDS[driver]["fold"]
    video_path = args.video or DRIVER_FOLDS[driver]["video"]
    if not video_path.is_file():
        raise SystemExit(f"Missing video: {video_path}")

    device = get_device(args.device)
    print(f"Device: {describe_device(device)} | driver {driver} | fold {fold}")

    wfml_head, wfml_ckpt = load_head_checkpoint(
        CHECKPOINT_DIR / "wfml" / f"fold_{fold}.pt", device)
    backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0).to(device)
    backbone.eval()
    wfml_size = int(wfml_ckpt.get("img_size", 448))
    wfml_thresholds = wfml_ckpt.get("thresholds", {})

    v2_dir = CHECKPOINT_DIR / "v2" / f"fold_{fold}"
    eye_head, eye_ckpt = load_binary_head_checkpoint(v2_dir / "eye_state.pt", device)
    mouth_head, mouth_ckpt = load_binary_head_checkpoint(v2_dir / "mouth_yawn.pt", device)
    deye_head, _ = load_binary_head_checkpoint(v2_dir / "distraction_eye.pt", device)
    dmouth_head, _ = load_binary_head_checkpoint(v2_dir / "distraction_mouth.pt", device)
    _, eye_transform = build_transforms(img_size=int(eye_ckpt.get("img_size", 224)))
    _, mouth_transform = build_transforms(img_size=int(mouth_ckpt.get("img_size", 224)))
    v2_backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0).to(device)
    v2_backbone.eval()

    v2_summary = json.loads((RESULTS_DIR / "training_v2.json").read_text(encoding="utf-8"))
    v2_fold = v2_summary["folds"][str(fold)]["thresholds"]
    v2_thresholds = {
        "drowsy": float(v2_fold["drowsy"]),
        "yawning": float(v2_fold["yawning"]),
        "distracted": float(v2_fold["distracted"]),
        "fusion_weight": float(v2_fold["fusion_weight"]),
    }

    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 29.76
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frame_limit = int(round(args.limit_seconds * fps)) if args.limit_seconds > 0 else total
    output_fps = max(fps / max(args.stride, 1), 1.0)
    smooth_window = max(1, int(round(0.5 * fps / max(args.stride, 1))))

    left_w, left_h = 1240, 698
    right_w, canvas_h = 360, 850
    canvas_w = left_w + right_w

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{driver}_fold{fold}"
    whole_path = args.output_dir / f"wfml_whole_{stem}.mp4"
    crops_path = args.output_dir / f"v2_crops_{stem}.mp4"
    compare_path = args.output_dir / f"compare_whole_vs_crops_{stem}.mp4"
    csv_path = args.output_dir / f"compare_whole_vs_crops_{stem}.csv"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    whole_writer = cv2.VideoWriter(str(whole_path), fourcc, output_fps, (left_w, left_h))
    crops_writer = cv2.VideoWriter(str(crops_path), fourcc, output_fps, (canvas_w, canvas_h))
    compare_writer = cv2.VideoWriter(str(compare_path), fourcc, output_fps, (canvas_w, canvas_h))

    locator = FaceLocator(margin=0.35)
    buffers = {name: deque(maxlen=smooth_window) for name in (
        "wfml_drowsy", "wfml_yawning", "wfml_distracted",
        "p_closed", "p_yawn", "p_deye", "p_dmouth",
    )}
    rows = []
    index = 0
    written = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok or index > frame_limit:
                break
            if index % max(args.stride, 1) != 0:
                index += 1
                continue

            # Whole-frame WF-ML.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor = to_tensor(letterbox_rgb(rgb, wfml_size)).unsqueeze(0).to(device)
            with torch.inference_mode():
                wfml_probs = torch.sigmoid(wfml_head(backbone(tensor)))[0].cpu().numpy()
            for name, value in zip(
                ("wfml_drowsy", "wfml_yawning", "wfml_distracted"), wfml_probs):
                buffers[name].append(float(value))

            # V2 crops.
            box = locator.largest_face(frame)
            landmarks = locator.last_landmarks
            p_closed = p_yawn = p_deye = p_dmouth = 0.0
            eye_crop = mouth_crop = None
            ebox = mbox = None
            if landmarks:
                ebox = eye_box(landmarks, width, height)
                mbox = mouth_box(landmarks, width, height)
                if ebox[2] > ebox[0] and ebox[3] > ebox[1]:
                    eye_crop = frame[ebox[1]:ebox[3], ebox[0]:ebox[2]]
                if mbox[2] > mbox[0] and mbox[3] > mbox[1]:
                    mouth_crop = frame[mbox[1]:mbox[3], mbox[0]:mbox[2]]

            if eye_crop is not None and eye_crop.size:
                eye_input = eye_transform(
                    Image.fromarray(cv2.cvtColor(eye_crop, cv2.COLOR_BGR2RGB))
                ).unsqueeze(0).to(device)
                with torch.inference_mode():
                    eye_features = v2_backbone(eye_input)
                    p_closed = float(torch.softmax(eye_head(eye_features), 1)[0, 1])
                    p_deye = float(torch.softmax(deye_head(eye_features), 1)[0, 1])
                buffers["p_closed"].append(p_closed)
                buffers["p_deye"].append(p_deye)
            if mouth_crop is not None and mouth_crop.size:
                mouth_input = mouth_transform(
                    Image.fromarray(cv2.cvtColor(mouth_crop, cv2.COLOR_BGR2RGB))
                ).unsqueeze(0).to(device)
                with torch.inference_mode():
                    mouth_features = v2_backbone(mouth_input)
                    p_yawn = float(torch.softmax(mouth_head(mouth_features), 1)[0, 1])
                    p_dmouth = float(torch.softmax(dmouth_head(mouth_features), 1)[0, 1])
                buffers["p_yawn"].append(p_yawn)
                buffers["p_dmouth"].append(p_dmouth)

            mean = {name: float(np.mean(values)) if values else 0.0
                    for name, values in buffers.items()}
            wfml_state = (
                "yawning" if mean["wfml_yawning"] >= wfml_thresholds.get("yawning", 0.5)
                else "drowsy" if mean["wfml_drowsy"] >= wfml_thresholds.get("drowsy", 0.5)
                else "alert"
            )
            v2_state = (
                "yawning" if mean["p_yawn"] >= v2_thresholds["yawning"]
                else "drowsy" if mean["p_closed"] >= v2_thresholds["drowsy"]
                else "alert"
            )
            weight = v2_thresholds["fusion_weight"]
            p_dist = weight * mean["p_deye"] + (1.0 - weight) * mean["p_dmouth"]
            v2_distracted = int(p_dist >= v2_thresholds["distracted"])
            wfml_distracted = int(
                mean["wfml_distracted"] >= wfml_thresholds.get("distracted", 0.5))

            # Left plain frame with the crop boxes.
            left_plain = cv2.resize(frame, (left_w, left_h), interpolation=cv2.INTER_AREA)
            sx, sy = left_w / width, left_h / height
            if box is not None:
                fb = scale_box(box, sx, sy)
                cv2.rectangle(left_plain, (fb[0], fb[1]), (fb[2], fb[3]), (255, 220, 0), 2)
                draw_text(left_plain, "face", (fb[0] + 4, max(18, fb[1] - 6)),
                          0.45, (255, 220, 0), 1)
            if ebox is not None:
                eb = scale_box(ebox, sx, sy)
                cv2.rectangle(left_plain, (eb[0], eb[1]), (eb[2], eb[3]), (0, 200, 255), 2)
                draw_text(left_plain, "eye crop", (eb[0] + 4, max(18, eb[1] - 6)),
                          0.42, (0, 200, 255), 1)
            if mbox is not None:
                mb = scale_box(mbox, sx, sy)
                cv2.rectangle(left_plain, (mb[0], mb[1]), (mb[2], mb[3]), (255, 0, 200), 2)
                draw_text(left_plain, "mouth crop", (mb[0] + 4, max(18, mb[1] - 6)),
                          0.42, (255, 0, 200), 1)

            # Whole-frame overlay.
            left_whole = left_plain.copy()
            cv2.rectangle(left_whole, (0, 0), (left_w, 150), PANEL_BG, -1)
            draw_text(left_whole, "WHOLE-FRAME WF-ML", (16, 28), 0.65, WHITE, 2)
            draw_text(left_whole, f"state: {wfml_state.upper()}", (16, 58), 0.62,
                      state_colour(wfml_state), 2)
            draw_bar(left_whole, 330, 36, 250, 16, "p_drowsy",
                     mean["wfml_drowsy"], DROWSY)
            draw_bar(left_whole, 330, 68, 250, 16, "p_yawning",
                     mean["wfml_yawning"], YAWNING)
            draw_bar(left_whole, 330, 100, 250, 16, "p_distracted",
                     mean["wfml_distracted"], (255, 140, 0))
            draw_text(left_whole, f"distracted flag: {wfml_distracted}", (900, 50),
                      0.5, (0, 0, 255) if wfml_distracted else GREY, 1)
            draw_text(left_whole,
                      f"thresholds: drowsy {wfml_thresholds.get('drowsy', 0.5):.2f} | "
                      f"yawn {wfml_thresholds.get('yawning', 0.5):.2f} | "
                      f"distract {wfml_thresholds.get('distracted', 0.5):.2f}",
                      (330, 136), 0.42, GREY, 1)

            # Right crop panel.
            right = np.full((canvas_h, right_w, 3), PANEL_BG, dtype=np.uint8)
            draw_text(right, "V2 EYE / MOUTH", (12, 24), 0.55, WHITE, 2)
            if eye_crop is not None and eye_crop.size:
                eye_view = cv2.resize(eye_crop, (300, 300), interpolation=cv2.INTER_AREA)
                right[40:340, 30:330] = eye_view
                draw_text(right, "EYE CROP", (30, 370), 0.5, GREY, 1)
                draw_text(right, f"p_closed={mean['p_closed']:.2f} (thr {v2_thresholds['drowsy']:.2f})",
                          (30, 395), 0.5,
                          DROWSY if mean["p_closed"] >= v2_thresholds["drowsy"] else WHITE, 1)
                draw_text(right, f"-> {'closed' if mean['p_closed'] >= v2_thresholds['drowsy'] else 'open'}",
                          (30, 418), 0.5, WHITE, 1)
            if mouth_crop is not None and mouth_crop.size:
                mouth_view = cv2.resize(mouth_crop, (300, 300), interpolation=cv2.INTER_AREA)
                right[430:730, 30:330] = mouth_view
                draw_text(right, "MOUTH CROP", (30, 755), 0.5, GREY, 1)
                draw_text(right, f"p_yawn={mean['p_yawn']:.2f} (thr {v2_thresholds['yawning']:.2f})",
                          (30, 778), 0.5,
                          YAWNING if mean["p_yawn"] >= v2_thresholds["yawning"] else WHITE, 1)
                draw_text(right, f"-> {'yawn' if mean['p_yawn'] >= v2_thresholds['yawning'] else 'no-yawn'}",
                          (30, 800), 0.5, WHITE, 1)
            draw_text(right, f"V2 state: {v2_state.upper()}", (30, 825), 0.52,
                      state_colour(v2_state), 2)

            # Full canvases.
            canvas_crops = np.full((canvas_h, canvas_w, 3), PANEL_BG, dtype=np.uint8)
            canvas_crops[:left_h, :left_w] = left_plain
            canvas_crops[:, left_w:] = right
            draw_text(canvas_crops, "whole frame with crop boxes", (16, left_h - 18),
                      0.55, GREY, 1)
            draw_text(canvas_crops, f"p_dist_eye={mean['p_deye']:.2f}  "
                                    f"p_dist_mouth={mean['p_dmouth']:.2f}",
                      (16, 735), 0.5, GREY, 1)
            draw_text(canvas_crops, f"fused distraction={p_dist:.2f} -> {v2_distracted}",
                      (16, 765), 0.5,
                      (0, 0, 255) if v2_distracted else GREY, 1)

            canvas_compare = canvas_crops.copy()
            canvas_compare[:left_h, :left_w] = left_whole

            whole_writer.write(left_whole)
            crops_writer.write(canvas_crops)
            compare_writer.write(canvas_compare)
            rows.append({
                "frame": index,
                "timestamp": round(index / max(fps, 1e-6), 3),
                "wfml_p_drowsy": round(mean["wfml_drowsy"], 4),
                "wfml_p_yawning": round(mean["wfml_yawning"], 4),
                "wfml_p_distracted": round(mean["wfml_distracted"], 4),
                "wfml_state": wfml_state,
                "wfml_distracted": wfml_distracted,
                "v2_p_closed": round(mean["p_closed"], 4),
                "v2_p_yawn": round(mean["p_yawn"], 4),
                "v2_p_dist_eye": round(mean["p_deye"], 4),
                "v2_p_dist_mouth": round(mean["p_dmouth"], 4),
                "v2_p_distracted": round(p_dist, 4),
                "v2_state": v2_state,
                "v2_distracted": v2_distracted,
            })
            written += 1
            if written % 100 == 0:
                print(f"  {index}/{frame_limit} | WF-ML={wfml_state} | V2={v2_state}",
                      flush=True)
            index += 1
    finally:
        capture.release()
        locator.close()
        whole_writer.release()
        crops_writer.release()
        compare_writer.release()

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWhole-frame video: {whole_path}")
    print(f"Crops video:       {crops_path}")
    print(f"Comparison video:  {compare_path}")
    print(f"CSV:               {csv_path}")
    print(f"Frames written:    {written}")


if __name__ == "__main__":
    main()
