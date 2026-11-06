import cv2
import numpy as np
from config import FACE_3D_POINTS, POSE_INDICES


def get_head_pose(face_landmarks, width, height):
    image_points = np.array(
        [
            (face_landmarks[i].x * width, face_landmarks[i].y * height)
            for i in POSE_INDICES
        ],
        dtype=np.float64,
    )

    focal_length = width
    center = (width / 2, height / 2)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]],
        dtype=np.float64,
    )

    dist_coeffs = np.zeros((4, 1))

    success, rotation_vec, translation_vec = cv2.solvePnP(
        FACE_3D_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    pose_mat = np.hstack((cv2.Rodrigues(rotation_vec)[0], translation_vec))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)

    pitch = euler_angles[0][0]
    yaw = euler_angles[1][0]
    roll = euler_angles[2][0]

    if pitch > 0:
        pitch -= 180
    else:
        pitch += 180

    return pitch, yaw, roll, rotation_vec, translation_vec, camera_matrix, dist_coeffs


def draw_pose_axes(frame, rotation_vec, translation_vec, camera_matrix, dist_coeffs):
    axis_length = 200.0
    axes_3d = np.float32(
        [[axis_length, 0, 0], [0, axis_length, 0], [0, 0, axis_length]]
    )

    axes_2d, _ = cv2.projectPoints(
        axes_3d, rotation_vec, translation_vec, camera_matrix, dist_coeffs
    )
    nose_tip_2d, _ = cv2.projectPoints(
        np.array([(0.0, 0.0, 0.0)]),
        rotation_vec,
        translation_vec,
        camera_matrix,
        dist_coeffs,
    )

    p_origin = (int(nose_tip_2d[0][0][0]), int(nose_tip_2d[0][0][1]))
    p_x = (int(axes_2d[0][0][0]), int(axes_2d[0][0][1]))
    p_y = (int(axes_2d[1][0][0]), int(axes_2d[1][0][1]))
    p_z = (int(axes_2d[2][0][0]), int(axes_2d[2][0][1]))

    cv2.line(frame, p_origin, p_x, (0, 0, 255), 3)
    cv2.line(frame, p_origin, p_y, (0, 255, 0), 3)
    cv2.line(frame, p_origin, p_z, (255, 0, 0), 3)

    return frame
