import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

_THESIS_ROOT = Path(__file__).resolve().parents[1]
if str(_THESIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_THESIS_ROOT))
from hybrid import (  # noqa: E402
    DistractionMonitor,
    DistractionThresholds,
    RelativeDistractionMonitor,
)
from hybrid.rule_live import (  # noqa: E402
    DEFAULT_FOLD,
    RuleBasedSystem,
    fold_for_video,
)

from config import (
    MODEL_PATH,
    LEFT_EYE,
    RIGHT_EYE,
    MOUTH,
    POSE_INDICES,
    EAR_THRESHOLD,
    MAR_THRESHOLD,
    MAX_BLINK_DURATION,
    YAWN_DURATION_THRESHOLD,
    PERCLOS_WINDOW,
    PERCLOS_THRESHOLD,
    BLINK_WINDOW,
    YAW_THRESHOLD,
    PITCH_THRESHOLD,
    DISTRACTION_TIME_THRESHOLD,
    DISTRACTION_HOLD_S,
    YAW_OFFSET,
    PITCH_OFFSET,
)
from metrics import (
    get_eye_coordinates,
    calculate_ear,
    mean_ear,
    eyes_closed_from_ear,
    get_mouth_coordinates,
    calculate_mar,
    get_head_pose,
    draw_pose_axes,
)


def get_yawn_status(yawn_start_time, current_time):
    if yawn_start_time is None:
        yawn_start_time = current_time
    yawn_duration = current_time - yawn_start_time
    return yawn_start_time, yawn_duration, yawn_duration > YAWN_DURATION_THRESHOLD


def get_distraction_status(distraction_start_time, current_time):
    if distraction_start_time is None:
        distraction_start_time = current_time
    distraction_duration = current_time - distraction_start_time
    return (
        distraction_start_time,
        distraction_duration,
        distraction_duration > DISTRACTION_TIME_THRESHOLD,
    )


def draw_features(frame, landmarks, width, height):
    feature_groups = [
        (POSE_INDICES, (0, 255, 0), 2),
        (LEFT_EYE, (255, 255, 0), 1),
        (RIGHT_EYE, (255, 255, 0), 1),
        (MOUTH, (0, 255, 255), 1),
    ]
    for indices, color, radius in feature_groups:
        for index in indices:
            landmark = landmarks[index]
            cv2.circle(
                frame,
                (int(landmark.x * width), int(landmark.y * height)),
                radius,
                color,
                -1,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None,
                        help="Input video path (required).")
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=None,
                        help="Frozen parameters to use. Default: for a DMD video, "
                             "the fold that held the driver out; otherwise fold "
                             f"{DEFAULT_FOLD}.")
    parser.add_argument("--preset", choices=["default", "dmd"], default=None,
                        help="Run the older plain-threshold rules instead of the "
                             "final system; 'dmd' uses thresholds tuned on the DMD "
                             "face camera.")
    parser.add_argument(
        "--relative-pose", action="store_true",
        help="Use the causal calibrated relative-pose rule instead of the "
             "published absolute rule (diagnostic; native inner CV did not "
             "improve over absolute).",
    )
    parser.add_argument(
        "--target-fps", type=float, default=0.0,
        help="Analyse only this many frames per second, e.g. 3 like the CNN. "
             "Default: every frame, as in the reported detection results.",
    )
    args = parser.parse_args()
    if not args.video:
        parser.error("--video is required")
    if args.relative_pose and args.preset is None:
        parser.error("--relative-pose needs --preset")
    if args.fold is not None and args.preset is not None:
        parser.error("--fold applies to the final system, not to --preset")
    if args.target_fps < 0:
        parser.error("--target-fps must be positive")
    if args.target_fps and args.preset is not None:
        parser.error("--target-fps applies to the final system, not to --preset")

    if args.preset == "dmd":
        globals().update(
            EAR_THRESHOLD=0.12,
            MAR_THRESHOLD=0.65,
            YAWN_DURATION_THRESHOLD=0.30,
            MAX_BLINK_DURATION=0.30,
            PERCLOS_THRESHOLD=0.40,
            YAW_THRESHOLD=40.0,
            PITCH_THRESHOLD=25.0,
            DISTRACTION_TIME_THRESHOLD=0.25,
            DISTRACTION_HOLD_S=0.35,
        )
        print("Using DMD-tuned thresholds: EAR<0.12, MAR>0.65, yawn>0.30s, "
              "microsleep>0.30s, PERCLOS>0.40, yaw>40, pitch>25, "
              "dwell>0.25s, hold=0.35s")

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    camera = cv2.VideoCapture(args.video)

    if not camera.isOpened():
        print(f"ERROR: Could not open video file '{args.video}'.")
        return

    fps = camera.get(cv2.CAP_PROP_FPS)
    fps = fps if (fps and fps > 0) else 30.0
    # Same stride rule as the CNN: 10 for 3 FPS on a 29.76 FPS video.
    stride = max(1, round(fps / args.target_fps)) if args.target_fps else 1

    rules = None
    if args.preset is None:
        fold = args.fold or fold_for_video(args.video) or DEFAULT_FOLD
        rules = RuleBasedSystem(fold, fps=fps, sample_every=stride)
        print(f"Using the final rule-based system, fold {fold}: "
              f"yaw>{rules.params['yaw_threshold']:.0f}, "
              f"pitch>{rules.params['pitch_threshold']:.0f}, "
              f"dwell>{rules.params['pose_dwell_s']:.2f}s, "
              f"hold={rules.params['pose_hold_s']:.2f}s")
        if stride > 1:
            print(f"Analysing every {stride}th frame ({fps / stride:.2f} FPS)")

    closed_start_time = None
    closed_duration = 0.0
    consecutive_open_frames = 0
    GRACE_FRAMES = 5

    yawn_start_time = None
    yawn_duration = 0.0
    consecutive_non_yawn_frames = 0
    YAWN_GRACE_FRAMES = 5

    DISTRACTION_GRACE_FRAMES = 10
    distraction_thresholds = DistractionThresholds(
        yaw=YAW_THRESHOLD,
        pitch=PITCH_THRESHOLD,
        duration_s=DISTRACTION_TIME_THRESHOLD,
        hold_s=DISTRACTION_HOLD_S,
    )
    if args.relative_pose:
        # Optional calibrated relative-pose rule (shares the causal calibrator).
        distraction_monitor = RelativeDistractionMonitor(
            distraction_thresholds,
            grace_frames=DISTRACTION_GRACE_FRAMES,
        )
    else:
        # Published absolute-pose rule is the default (native inner CV kept
        # absolute over relative on the pre-declared acceptance criteria).
        distraction_monitor = DistractionMonitor(
            distraction_thresholds,
            grace_frames=DISTRACTION_GRACE_FRAMES,
        )
    face_lost_start_time = None

    eye_history = []
    blink_history = []

    is_blinking = False
    blink_start_time = None

    frame_count = 0

    WINDOW_NAME = "Driver Monitoring System"
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    max_width, max_height = 1280, 720
    frame_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if frame_width > max_width or frame_height > max_height:
        scaling_factor = min(max_width / frame_width, max_height / frame_height)
        display_w = int(frame_width * scaling_factor)
        display_h = int(frame_height * scaling_factor)
    else:
        display_w, display_h = frame_width, frame_height

    cv2.resizeWindow(WINDOW_NAME, display_w, display_h)

    playback_start = time.perf_counter()

    def wait_for_next_frame() -> bool:
        """Wait until the next frame is due; False if q was pressed."""
        next_due = playback_start + frame_count / fps
        delay = max(1, int(1000 * (next_due - time.perf_counter())))
        return cv2.waitKey(delay) & 0xFF != ord("q")

    while True:
        success, frame = camera.read()
        if not success:
            break

        current_frame_time = frame_count / fps
        frame_duration = stride / fps
        frame_timestamp_ms = int(current_frame_time * 1000)
        frame_count += 1

        if (frame_count - 1) % stride:  # not sampled: the window keeps the last one
            if not wait_for_next_frame():
                break
            continue

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = detector.detect_for_video(mp_image, frame_timestamp_ms)

        is_yawning = False
        is_distracted = False
        no_face_distracted = False
        eyes_closed = False
        perclos = 0.0
        bpm = 0
        calibrated_pitch = 0.0
        calibrated_yaw = 0.0
        ear_value = float("nan")
        mar_value = float("nan")
        raw_pitch = float("nan")
        raw_yaw = float("nan")
        calibration_ready = False
        calibration_progress = 0.0

        if result.face_landmarks:
            face_lost_start_time = None
            face_landmarks = result.face_landmarks[0]
            height, width, _ = frame.shape

            draw_features(frame, face_landmarks, width, height)

            raw_pitch, raw_yaw, roll, r_vec, t_vec, cam_mat, dist_coeff = get_head_pose(
                face_landmarks, width, height
            )
            frame = draw_pose_axes(frame, r_vec, t_vec, cam_mat, dist_coeff)

            calibrated_pitch = raw_pitch - PITCH_OFFSET
            calibrated_yaw = raw_yaw - YAW_OFFSET

            left_eye_ear = calculate_ear(get_eye_coordinates(face_landmarks, LEFT_EYE))
            right_eye_ear = calculate_ear(
                get_eye_coordinates(face_landmarks, RIGHT_EYE)
            )
            ear_value = mean_ear(left_eye_ear, right_eye_ear)
            mar_value = calculate_mar(get_mouth_coordinates(face_landmarks, MOUTH))

            if mar_value > MAR_THRESHOLD:
                consecutive_non_yawn_frames = 0
                yawn_start_time, yawn_duration, is_yawning = get_yawn_status(
                    yawn_start_time, current_frame_time
                )
            else:
                consecutive_non_yawn_frames += 1
                if consecutive_non_yawn_frames >= YAWN_GRACE_FRAMES:
                    yawn_start_time = None
                    yawn_duration = 0.0
                    is_yawning = False
                else:
                    if yawn_start_time is not None:
                        _, yawn_duration, is_yawning = get_yawn_status(
                            yawn_start_time, current_frame_time
                        )

            # Canonical definition shared with offline replay/RGH: mean EAR.
            eyes_closed = eyes_closed_from_ear(ear_value, EAR_THRESHOLD)

            if eyes_closed:
                consecutive_open_frames = 0
                if closed_start_time is None:
                    closed_start_time = current_frame_time
                closed_duration = current_frame_time - closed_start_time

                if not is_blinking:
                    is_blinking = True
                    blink_start_time = current_frame_time
            else:
                consecutive_open_frames += 1
                if consecutive_open_frames >= GRACE_FRAMES:
                    if is_blinking:
                        is_blinking = False
                        blink_duration = current_frame_time - blink_start_time
                        if blink_duration < MAX_BLINK_DURATION:
                            blink_history.append(current_frame_time)

                    closed_start_time = None
                    closed_duration = 0.0
                else:
                    if closed_start_time is not None:
                        closed_duration = current_frame_time - closed_start_time

            eye_history.append((current_frame_time, eyes_closed, frame_duration))

        else:
            if face_lost_start_time is None:
                face_lost_start_time = current_frame_time
            closed_start_time = None
            closed_duration = 0.0
            consecutive_open_frames = GRACE_FRAMES
            yawn_start_time = None
            yawn_duration = 0.0
            consecutive_non_yawn_frames = YAWN_GRACE_FRAMES

        distraction_signal = distraction_monitor.update(
            current_frame_time, bool(result.face_landmarks), raw_yaw, raw_pitch
        )
        is_distracted = bool(distraction_signal.pose_distracted)
        no_face_distracted = bool(distraction_signal.no_face_distracted)
        calibration_ready = bool(distraction_signal.calibration_ready)
        calibration_progress = float(distraction_signal.calibration_progress)
        if getattr(distraction_signal, "yaw_relative", None) is not None and math.isfinite(
            distraction_signal.yaw_relative
        ):
            calibrated_yaw = float(distraction_signal.yaw_relative)
        elif raw_yaw == raw_yaw:
            calibrated_yaw = raw_yaw - YAW_OFFSET
        if getattr(distraction_signal, "pitch_relative", None) is not None and math.isfinite(
            distraction_signal.pitch_relative
        ):
            calibrated_pitch = float(distraction_signal.pitch_relative)
        elif raw_pitch == raw_pitch:
            calibrated_pitch = raw_pitch - PITCH_OFFSET

        perclos_cutoff = current_frame_time - PERCLOS_WINDOW
        eye_history = [entry for entry in eye_history if entry[0] >= perclos_cutoff]

        closed_time = sum(duration for _, closed, duration in eye_history if closed)
        total_time = sum(duration for _, _, duration in eye_history)

        if total_time > 0:
            perclos = closed_time / total_time

        blink_cutoff = current_frame_time - BLINK_WINDOW
        blink_history = [entry for entry in blink_history if entry >= blink_cutoff]
        bpm = len(blink_history)

        events = {
            "Driver Not Visible": no_face_distracted,
            "Eyes Closed": eyes_closed,
            "Microsleep": closed_duration > MAX_BLINK_DURATION,
            "Sleeping (>2s)": closed_duration > 2.0,
            "Drowsy (PERCLOS)": perclos >= PERCLOS_THRESHOLD,
            "Yawning": is_yawning,
            "Distracted": is_distracted,
            "Early Fatigue (BPM>40)": bpm > 40,
        }

        status = ""
        if rules is not None:
            output = rules.update(
                current_frame_time, face_found=bool(result.face_landmarks),
                ear=ear_value, mar=mar_value, yaw=raw_yaw, pitch=raw_pitch,
            )
            events = {
                "Drowsy": output.alarms.drowsy,
                "Yawning": output.alarms.yawning,
                "Distracted": output.alarms.distracted,
                "  Head turned": output.pose_active,
                "  Face not visible": output.face_lost,
            }
            status = (
                f"P(drowsy): {output.p_drowsy:.2f}  P(yawning): "
                f"{output.p_yawning:.2f}"
            )

        y_offset = 35
        for event_name, is_active in events.items():
            text = f"{event_name}: {is_active}"
            color = (0, 0, 255) if is_active else (0, 255, 0)
            cv2.putText(
                frame,
                text,
                (30, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
            y_offset += 25

        if result.face_landmarks:
            cv2.putText(
                frame,
                f"EAR(mean): {ear_value:.2f}  Pitch: {calibrated_pitch:.1f}  "
                f"Yaw: {calibrated_yaw:.1f}"
                # Blinks are too short to count at a lower rate.
                + (f"  Blinks/min: {bpm}" if stride == 1 else "")
                + (
                    f"  Calib: {'ready' if calibration_ready else f'{calibration_progress:.0%}'}"
                    if args.relative_pose else ""
                ),
                (30, y_offset + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

            if status:
                cv2.putText(
                    frame, status, (30, y_offset + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
                )

        cv2.imshow(WINDOW_NAME, frame)

        if not wait_for_next_frame():
            break

    camera.release()
    cv2.destroyAllWindows()
    detector.close()


if __name__ == "__main__":
    main()
