
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from config import (
    DISTRACTION_HOLD_S,
    DISTRACTION_TIME_THRESHOLD,
    EAR_THRESHOLD,
    LEFT_EYE,
    MAR_THRESHOLD,
    MAX_BLINK_DURATION,
    MODEL_PATH,
    MOUTH,
    PERCLOS_THRESHOLD,
    PERCLOS_WINDOW,
    PITCH_THRESHOLD,
    RIGHT_EYE,
    YAWN_DURATION_THRESHOLD,
    YAW_THRESHOLD,
)
from metrics import (
    calculate_ear,
    calculate_mar,
    eyes_closed_from_ear,
    get_eye_coordinates,
    get_head_pose,
    get_mouth_coordinates,
    mean_ear,
)

FPS_DEFAULT = 29.76


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Headless run of the rule-based driver-monitoring pipeline.")
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("deep-learning-model/raw/dmd/dmd/gB/9/s5/gB_9_s5_2019-03-07T16;31;48+01;00_rgb_face.mp4"),
    )
    parser.add_argument("--annotation", type=Path, default=None,
                        help="DMD OpenLABEL JSON; enables the GT-vs-prediction plot.")
    parser.add_argument("--out-csv", type=Path,
                        default=Path("deep-learning-model/outputs/demo_dmd_gB9_rule.csv"))
    parser.add_argument("--out-plot", type=Path,
                        default=Path("deep-learning-model/outputs/diagnostic_gB9_rule.png"))
    parser.add_argument("--out-json", type=Path, default=None,
                        help="Write the ground-truth metrics for this video as JSON.")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Only process the first N frames (0 = all; smoke tests).")
    parser.add_argument("--model", type=Path, default=Path(MODEL_PATH))
    parser.add_argument("--preset", choices=["default", "dmd"], default="default",
                        help="'dmd' applies thresholds tuned on the DMD face camera.")
    parser.add_argument("--ear-threshold", type=float, default=None)
    parser.add_argument("--mar-threshold", type=float, default=None)
    parser.add_argument("--yawn-duration", type=float, default=None)
    parser.add_argument("--microsleep-duration", type=float, default=None)
    parser.add_argument("--perclos-threshold", type=float, default=None)
    parser.add_argument("--perclos-window", type=float, default=None)
    parser.add_argument("--yaw-threshold", type=float, default=None)
    parser.add_argument("--pitch-threshold", type=float, default=None)
    parser.add_argument("--distraction-duration", type=float, default=None)
    parser.add_argument("--hold-s", type=float, default=None,
                        help="Post-trigger alarm hold in seconds (temporal rule).")
    parser.add_argument("--no-distraction", action="store_true",
                        help="Ignore distraction in the state (DMD drowsiness has no distraction labels).")
    return parser.parse_args()


DMD_PRESET = {
    "ear_threshold": 0.12,
    "microsleep_duration": 0.30,
    "perclos_threshold": 0.40,
    "mar_threshold": 0.65,
    "yawn_duration": 0.30,
    # Inner-selected temporal-fixed distraction rule (main DMD rule).
    "yaw_threshold": 40.0,
    "pitch_threshold": 25.0,
    "distraction_duration": 0.25,
    "hold_s": 0.35,
}


def main() -> None:
    args = parse_args()
    preset = DMD_PRESET if args.preset == "dmd" else {}

    def pick(name: str, fallback):
        value = getattr(args, name)
        return value if value is not None else preset.get(name, fallback)

    ear_thr = pick("ear_threshold", EAR_THRESHOLD)
    mar_thr = pick("mar_threshold", MAR_THRESHOLD)
    yawn_threshold = pick("yawn_duration", YAWN_DURATION_THRESHOLD)
    microsleep_duration = pick("microsleep_duration", MAX_BLINK_DURATION)
    perclos_thr = pick("perclos_threshold", PERCLOS_THRESHOLD)
    perclos_window = pick("perclos_window", PERCLOS_WINDOW)
    yaw_thr = pick("yaw_threshold", YAW_THRESHOLD)
    pitch_thr = pick("pitch_threshold", PITCH_THRESHOLD)
    distraction_threshold = pick("distraction_duration", DISTRACTION_TIME_THRESHOLD)
    hold_s = pick("hold_s", DISTRACTION_HOLD_S)
    print(f"Thresholds: EAR<{ear_thr:.2f} MAR>{mar_thr:.2f} yawn>{yawn_threshold:.2f}s "
          f"microsleep>{microsleep_duration:.2f}s PERCLOS>{perclos_thr:.2f} "
          f"yaw>{yaw_thr:.0f} pitch>{pitch_thr:.0f} dwell>{distraction_threshold:.2f}s "
          f"hold={hold_s:.2f}s")

    base_options = python.BaseOptions(model_asset_path=str(args.model))
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or FPS_DEFAULT
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {args.video} | {fps:.2f} fps | {total} frames")

    closed_start_time = None
    closed_duration = 0.0
    consecutive_open_frames = 0
    GRACE_FRAMES = 5

    yawn_start_time = None
    yawn_duration = 0.0
    consecutive_non_yawn_frames = 0
    YAWN_GRACE_FRAMES = 5

    distraction_start_time = None
    distraction_duration = 0.0
    consecutive_non_distracted_frames = 0
    DISTRACTION_GRACE_FRAMES = 10
    distraction_triggered = False
    distraction_last_high_time = None
    hold_s = max(0.0, float(hold_s))
    face_lost_start_time = None

    eye_history: List[Tuple[float, bool, float]] = []
    frame_index = 0
    rows = []

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            if args.max_frames > 0 and frame_index >= args.max_frames:
                break

            current_time = frame_index / fps
            frame_duration = 1.0 / fps
            timestamp_ms = int(current_time * 1000)
            frame_index += 1

            height, width, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(mp_image, timestamp_ms)

            is_yawning = False
            is_distracted = False
            no_face_distracted = False
            eyes_closed = False
            face_found = 0
            perclos = 0.0
            ear_value = float("nan")
            ear_left_value = float("nan")
            ear_right_value = float("nan")
            mar_value = float("nan")
            pitch = float("nan")
            yaw = float("nan")

            if result.face_landmarks:
                face_found = 1
                face_landmarks = result.face_landmarks[0]
                face_lost_start_time = None

                left_ear = calculate_ear(get_eye_coordinates(face_landmarks, LEFT_EYE))
                right_ear = calculate_ear(get_eye_coordinates(face_landmarks, RIGHT_EYE))
                ear_left_value = float(left_ear)
                ear_right_value = float(right_ear)
                ear_value = mean_ear(left_ear, right_ear)
                mar_value = calculate_mar(get_mouth_coordinates(face_landmarks, MOUTH))

                try:
                    pitch, yaw, _roll, _rvec, _tvec, _cam, _dist = get_head_pose(face_landmarks, width, height)
                except Exception:
                    pitch = yaw = float("nan")

                pose_ok = math.isfinite(yaw) and math.isfinite(pitch)
                pose_high = bool(
                    pose_ok
                    and (abs(yaw) > yaw_thr or abs(pitch) > pitch_thr)
                )
                if pose_high:
                    consecutive_non_distracted_frames = 0
                    distraction_last_high_time = current_time
                    if distraction_start_time is None:
                        distraction_start_time = current_time
                    distraction_duration = current_time - distraction_start_time
                    is_distracted = distraction_duration > distraction_threshold
                    if is_distracted:
                        distraction_triggered = True
                else:
                    consecutive_non_distracted_frames += 1
                    if consecutive_non_distracted_frames >= DISTRACTION_GRACE_FRAMES:
                        distraction_start_time = None
                        distraction_duration = 0.0
                        is_distracted = False
                    elif distraction_start_time is not None:
                        distraction_duration = current_time - distraction_start_time
                        is_distracted = distraction_duration > distraction_threshold
                        if is_distracted:
                            distraction_triggered = True
                    if (
                        hold_s > 0.0
                        and distraction_triggered
                        and distraction_last_high_time is not None
                        and (current_time - distraction_last_high_time) <= hold_s
                    ):
                        is_distracted = True
                    if (
                        distraction_start_time is None
                        and (
                            hold_s <= 0.0
                            or distraction_last_high_time is None
                            or (current_time - distraction_last_high_time) > hold_s
                        )
                    ):
                        distraction_triggered = False

                if mar_value > mar_thr:
                    consecutive_non_yawn_frames = 0
                    if yawn_start_time is None:
                        yawn_start_time = current_time
                    yawn_duration = current_time - yawn_start_time
                    is_yawning = (current_time - yawn_start_time) > yawn_threshold
                else:
                    consecutive_non_yawn_frames += 1
                    if consecutive_non_yawn_frames >= YAWN_GRACE_FRAMES:
                        yawn_start_time = None
                        yawn_duration = 0.0
                        is_yawning = False
                    elif yawn_start_time is not None:
                        yawn_duration = current_time - yawn_start_time
                        is_yawning = (current_time - yawn_start_time) > yawn_threshold

                # Canonical definition shared with offline replay/RGH: mean EAR.
                eyes_closed = eyes_closed_from_ear(ear_value, ear_thr)
                if eyes_closed:
                    consecutive_open_frames = 0
                    if closed_start_time is None:
                        closed_start_time = current_time
                    closed_duration = current_time - closed_start_time
                else:
                    consecutive_open_frames += 1
                    if consecutive_open_frames >= GRACE_FRAMES:
                        closed_start_time = None
                        closed_duration = 0.0
                    elif closed_start_time is not None:
                        closed_duration = current_time - closed_start_time

                eye_history.append((current_time, eyes_closed, frame_duration))
            else:
                if face_lost_start_time is None:
                    face_lost_start_time = current_time
                else:
                    no_face_distracted = (current_time - face_lost_start_time) > distraction_threshold
                closed_start_time = None
                closed_duration = 0.0
                consecutive_open_frames = GRACE_FRAMES
                yawn_start_time = None
                yawn_duration = 0.0
                consecutive_non_yawn_frames = YAWN_GRACE_FRAMES
                distraction_start_time = None
                distraction_duration = 0.0
                consecutive_non_distracted_frames = DISTRACTION_GRACE_FRAMES
                distraction_triggered = False
                distraction_last_high_time = None
                is_distracted = False

            cutoff = current_time - perclos_window
            eye_history = [entry for entry in eye_history if entry[0] >= cutoff]
            closed_time = sum(duration for _, closed, duration in eye_history if closed)
            total_time = sum(duration for _, _, duration in eye_history)
            perclos = closed_time / total_time if total_time > 0 else 0.0

            microsleep = closed_duration > microsleep_duration
            sleeping = closed_duration > 2.0
            drowsy_perclos = perclos >= perclos_thr

            if is_yawning:
                state = "yawning"
            elif microsleep or drowsy_perclos:
                state = "drowsy"
            elif (is_distracted or no_face_distracted) and not args.no_distraction:
                state = "distracted"
            else:
                state = "alert"

            rows.append({
                "frame": frame_index - 1,
                "time_s": round(current_time, 3),
                "face_found": face_found,
                "ear": None if np.isnan(ear_value) else round(float(ear_value), 4),
                "ear_left": None if np.isnan(ear_left_value) else round(float(ear_left_value), 4),
                "ear_right": None if np.isnan(ear_right_value) else round(float(ear_right_value), 4),
                "ear_mean": None if np.isnan(ear_value) else round(float(ear_value), 4),
                "eyes_closed_mean": int(eyes_closed),
                "mar": None if np.isnan(mar_value) else round(float(mar_value), 4),
                "pitch": None if np.isnan(pitch) else round(float(pitch), 2),
                "yaw": None if np.isnan(yaw) else round(float(yaw), 2),
                "eyes_closed": int(eyes_closed),
                "microsleep": int(microsleep),
                "sleeping": int(sleeping),
                "drowsy_perclos": int(drowsy_perclos),
                "perclos": round(perclos, 4),
                "yawning": int(is_yawning),
                "distracted": int(is_distracted or no_face_distracted),
                "state": state,
            })

            if frame_index % 500 == 0:
                print(f"  {frame_index}/{total} frames | state={state}")
    finally:
        capture.release()
        detector.close()

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV: {args.out_csv} ({len(rows)} frames)")

    if args.annotation and args.annotation.is_file():
        plot_and_score(args.annotation, args.out_csv, args.out_plot, ear_thr, mar_thr,
                       out_json=args.out_json)
        if args.out_json:
            print(f"JSON: {args.out_json}")


def plot_and_score(annotation_path: Path, csv_path: Path, out_plot: Path, ear_thr: float, mar_thr: float,
                   note: str = "", out_json: Path | None = None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fps = FPS_DEFAULT
    data = json.load(open(annotation_path, encoding="utf-8"))["openlabel"]
    frame_end = int(data["frame_intervals"][0]["frame_end"])
    n = frame_end + 1
    intervals = {a["type"]: a.get("frame_intervals", []) for a in data["actions"].values()}

    gt = np.full(n, "ignore", dtype=object)
    for iv in intervals.get("eyes_state/open", []):
        gt[iv["frame_start"]:iv["frame_end"] + 1] = "alert"
    blinks = intervals.get("blinks/blinking", [])
    for iv in blinks:
        gt[iv["frame_start"]:iv["frame_end"] + 1] = "ignore"
    closed_gt = np.zeros(n, bool)
    for iv in intervals.get("eyes_state/close", []):
        s, e = iv["frame_start"], iv["frame_end"]
        if (e - s + 1) / fps >= 0.8:
            closed_gt[s:e + 1] = True
            host = next((b for b in blinks if b["frame_start"] <= s and b["frame_end"] >= e), None)
            target = host or iv
            gt[target["frame_start"]:target["frame_end"] + 1] = "drowsy"
    yawn_gt = np.zeros(n, bool)
    for name in ("yawning/Yawning with hand", "yawning/Yawning without hand"):
        for iv in intervals.get(name, []):
            gt[iv["frame_start"]:iv["frame_end"] + 1] = "yawning"
            yawn_gt[iv["frame_start"]:iv["frame_end"] + 1] = True
    alert_gt = np.array([g == "alert" for g in gt])
    drowsy_gt = np.array([g == "drowsy" for g in gt])

    rows = list(csv.DictReader(open(csv_path)))
    pred_map = {int(r["frame"]): r["state"] for r in rows}
    ear = {int(r["frame"]): (float(r["ear"]) if r["ear"] else np.nan) for r in rows}
    mar = {int(r["frame"]): (float(r["mar"]) if r["mar"] else np.nan) for r in rows}

    valid = [f for f in pred_map if f < n and gt[f] != "ignore"]
    y_true = [gt[f] for f in valid]
    y_pred = [pred_map[f] for f in valid]

    classes = ["alert", "drowsy", "yawning", "distracted"]
    print("\nRule-based vs DMD ground truth")
    print(f"  frames scored: {len(valid)}")
    print(f"  accuracy: {sum(a == b for a, b in zip(y_true, y_pred)) / max(len(valid), 1):.3f}")
    for name in classes:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == name and b == name)
        total = sum(1 for a in y_true if a == name)
        pred_total = sum(1 for b in y_pred if b == name)
        recall = tp / total if total else 0.0
        precision = tp / pred_total if pred_total else 0.0
        print(f"  {name:<10} n={total:5d} recall={recall:.2f} precision={precision:.2f}")
    fp_open = sum(1 for f in valid if pred_map[f] == "drowsy" and alert_gt[f]) / max(int(alert_gt[valid].sum()), 1)
    fp_yawn = sum(1 for f in valid if pred_map[f] == "drowsy" and yawn_gt[f]) / max(int(yawn_gt[valid].sum()), 1)
    print(f"  drowsy FP on open eyes: {fp_open:.3f} | on yawns: {fp_yawn:.3f}")

    colors = {"alert": "#2ecc71", "drowsy": "#e67e22", "yawning": "#f1c40f",
              "distracted": "#3498db", "ignore": "#d5d5d5"}
    index = {c: i for i, c in enumerate(colors)}
    cmap = ListedColormap([colors[c] for c in colors])
    gt_strip = np.array([[index[gt[f]] for f in range(n)]])
    pred_strip = np.array([[index.get(pred_map.get(f), index["ignore"]) for f in range(n)]])

    fig, axes = plt.subplots(3, 1, figsize=(13, 7), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 2.2]})
    for ax, strip, label in ((axes[0], gt_strip, "Ground truth"), (axes[1], pred_strip, "Rule-based pipeline")):
        ax.imshow(strip, aspect="auto", cmap=cmap, vmin=0, vmax=len(colors) - 1,
                  extent=[0, n / fps, 0, 1], interpolation="nearest")
        ax.set_yticks([])
        ax.set_title(label, loc="left", fontsize=11)
        ax.set_xlim(0, 180)

    frames = np.array(sorted(ear))
    axes[2].plot(frames / fps, [ear[f] for f in frames], color="#2ecc71", label="EAR")
    axes[2].plot(frames / fps, [mar[f] for f in frames], color="#f1c40f", label="MAR")
    axes[2].axhline(ear_thr, color="#2ecc71", linestyle="--", linewidth=1, label="EAR threshold")
    axes[2].axhline(mar_thr, color="#f1c40f", linestyle="--", linewidth=1, label="MAR threshold")
    for iv in intervals.get("eyes_state/close", []):
        s, e = iv["frame_start"], iv["frame_end"]
        if (e - s + 1) / fps >= 0.8:
            axes[2].axvspan(s / fps, e / fps, color="#e67e22", alpha=0.10)
    axes[2].set_ylim(0, 1.1)
    axes[2].set_ylabel("value")
    axes[2].set_xlabel("time (s)")
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="upper right", ncol=2, fontsize=8)
    fig.suptitle(f"{csv_path.stem.replace('demo_', '').replace('_rule_tuned', '').replace('_rule', '')} "
                 f"— rule-based pipeline (src/main.py) vs DMD ground truth", fontsize=11, y=0.995)
    accuracy = sum(a == b for a, b in zip(y_true, y_pred)) / max(len(valid), 1)
    macro = float(np.mean([f1 for f1 in [
        2 * (sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c) /
             max(sum(1 for b in y_pred if b == c), 1)) *
        (sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c) /
         max(sum(1 for a in y_true if a == c), 1))
        / max(
            (sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c) /
             max(sum(1 for b in y_pred if b == c), 1)) +
            (sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c) /
             max(sum(1 for a in y_true if a == c), 1)), 1e-9)
        for c in ("alert", "drowsy", "yawning")]]))
    recall = {c: sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c) / max(sum(1 for a in y_true if a == c), 1)
              for c in ("alert", "drowsy", "yawning")}
    precision = {c: sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c) / max(sum(1 for b in y_pred if b == c), 1)
                 for c in ("alert", "drowsy", "yawning")}
    fig.text(0.5, 0.950, f"{note + ' — ' if note else ''}accuracy {accuracy:.3f}  ·  macro-F1 {macro:.3f}",
             ha="center", fontsize=9.5)
    fig.text(0.5, 0.918,
             f"alert R/P {recall['alert']:.2f}/{precision['alert']:.2f}  ·  "
             f"drowsy {recall['drowsy']:.2f}/{precision['drowsy']:.2f}  ·  "
             f"yawning {recall['yawning']:.2f}/{precision['yawning']:.2f}  ·  "
             f"thresholds EAR<{ear_thr:.2f}, MAR>{mar_thr:.2f}, yawn>0.30 s",
             ha="center", fontsize=8.2)
    fig.tight_layout(rect=[0, 0, 1, 0.895])
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=150)
    plt.close(fig)
    print(f"Plot: {out_plot}")

    support = {c: sum(1 for value in y_true if value == c)
               for c in ("alert", "drowsy", "yawning")}
    report = {
        "csv": str(csv_path),
        "annotation": str(annotation_path),
        "frames_scored": len(valid),
        "accuracy": float(accuracy),
        "macro_f1": float(macro),
        "per_class": {
            c: {
                "recall": float(recall[c]),
                "precision": float(precision[c]),
                "support": int(support[c]),
            }
            for c in ("alert", "drowsy", "yawning")
        },
        "drowsy_fp_open_eyes": float(fp_open),
        "drowsy_fp_yawns": float(fp_yawn),
        "thresholds": {"ear": float(ear_thr), "mar": float(mar_thr)},
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
