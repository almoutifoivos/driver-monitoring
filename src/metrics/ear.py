import math


def get_eye_coordinates(face_landmarks, eye_indices):
    coordinates = []
    for index in eye_indices:
        landmark = face_landmarks[index]
        coordinates.append((landmark.x, landmark.y))
    return coordinates


def calculate_ear(eye):
    p1, p2, p3, p4, p5, p6 = eye

    horizontal_distance = math.sqrt((p1[0] - p4[0]) ** 2 + (p1[1] - p4[1]) ** 2)
    vertical_distance_1 = math.sqrt((p2[0] - p6[0]) ** 2 + (p2[1] - p6[1]) ** 2)
    vertical_distance_2 = math.sqrt((p3[0] - p5[0]) ** 2 + (p3[1] - p5[1]) ** 2)

    if horizontal_distance == 0:
        return 0.0

    ear_value = (vertical_distance_1 + vertical_distance_2) / (2 * horizontal_distance)
    return ear_value


def mean_ear(left_ear, right_ear):
    """Canonical EAR: the mean of the left and right eye aspect ratios."""
    return (float(left_ear) + float(right_ear)) / 2.0


def eyes_closed_from_ear(ear, threshold):
    """Canonical eyes-closed decision used by live and offline rule code."""
    return float(ear) < float(threshold)
