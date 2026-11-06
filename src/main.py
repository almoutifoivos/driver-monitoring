import argparse
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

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
    YAW_OFFSET,
    PITCH_OFFSET,
)
from metrics import (
    get_eye_coordinates,
    calculate_ear,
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
    parser.add_argument("--video", type=str, default="driver_including_yawning.mp4")
    parser.add_argument("--preset", choices=["default", "dmd"], default="default",
                        help="'dmd' applies thresholds tuned on the DMD face camera.")
    args = parser.parse_args()

    if args.preset == "dmd":
        globals().update(
            EAR_THRESHOLD=0.12,
            MAR_THRESHOLD=0.65,
            YAWN_DURATION_THRESHOLD=0.30,
            MAX_BLINK_DURATION=0.30,
            PERCLOS_THRESHOLD=0.40,
        )
        print("Using DMD-tuned thresholds: EAR<0.12, MAR>0.65, yawn>0.30s, "
              "microsleep>0.30s, PERCLOS>0.40")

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

    # Eye tracking states & grace buffers
    closed_start_time = None
    closed_duration = 0.0
    consecutive_open_frames = 0
    GRACE_FRAMES = 5

    # Yawn tracking states & grace buffers
    yawn_start_time = None
    yawn_duration = 0.0
    consecutive_non_yawn_frames = 0
    YAWN_GRACE_FRAMES = 5

    # Distraction tracking states & grace buffers
    distraction_start_time = None
    distraction_duration = 0.0
    consecutive_non_distracted_frames = 0
    DISTRACTION_GRACE_FRAMES = 10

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

    while True:
        success, frame = camera.read()
        if not success:
            break

        current_frame_time = frame_count / fps
        frame_duration = 1.0 / fps
        frame_timestamp_ms = int(current_frame_time * 1000)
        frame_count += 1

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

            # Distraction state machine with jitter grace buffer
            if (
                abs(calibrated_yaw) > YAW_THRESHOLD
                or abs(calibrated_pitch) > PITCH_THRESHOLD
            ):
                consecutive_non_distracted_frames = 0
                distraction_start_time, distraction_duration, is_distracted = (
                    get_distraction_status(distraction_start_time, current_frame_time)
                )
            else:
                consecutive_non_distracted_frames += 1
                if consecutive_non_distracted_frames >= DISTRACTION_GRACE_FRAMES:
                    distraction_start_time = None
                    distraction_duration = 0.0
                    is_distracted = False
                else:
                    if distraction_start_time is not None:
                        _, distraction_duration, is_distracted = get_distraction_status(
                            distraction_start_time, current_frame_time
                        )

            left_eye_ear = calculate_ear(get_eye_coordinates(face_landmarks, LEFT_EYE))
            right_eye_ear = calculate_ear(
                get_eye_coordinates(face_landmarks, RIGHT_EYE)
            )
            mar_value = calculate_mar(get_mouth_coordinates(face_landmarks, MOUTH))

            # Yawn state machine with jitter grace buffer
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

            # Eye closure state machine with jitter grace buffer
            eyes_closed = right_eye_ear < EAR_THRESHOLD and left_eye_ear < EAR_THRESHOLD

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
            else:
                # FIXED: Unpack 3 values instead of 2
                _, _, no_face_distracted = get_distraction_status(
                    face_lost_start_time, current_frame_time
                )
            closed_start_time = None
            closed_duration = 0.0
            consecutive_open_frames = GRACE_FRAMES
            yawn_start_time = None
            yawn_duration = 0.0
            consecutive_non_yawn_frames = YAWN_GRACE_FRAMES
            distraction_start_time = None
            distraction_duration = 0.0
            consecutive_non_distracted_frames = DISTRACTION_GRACE_FRAMES
            is_distracted = False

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
                f"Pitch: {calibrated_pitch:.1f}  Yaw: {calibrated_yaw:.1f}  Blinks Per Minute: {bpm}",
                (30, y_offset + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

        cv2.imshow(WINDOW_NAME, frame)

        delay = max(1, int(1000 / fps))
        if cv2.waitKey(delay) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()
    detector.close()


if __name__ == "__main__":
    main()
