import math


def get_mouth_coordinates(face_landmarks, mouth_indices):
    coordinates = []
    for index in mouth_indices:
        landmark = face_landmarks[index]
        coordinates.append((landmark.x, landmark.y))
    return coordinates


def calculate_mar(mouth):
    p1, p2, p3, p4, p5, p6 = mouth

    horizontal_distance = math.sqrt((p1[0] - p4[0]) ** 2 + (p1[1] - p4[1]) ** 2)
    vertical_distance_1 = math.sqrt((p2[0] - p6[0]) ** 2 + (p2[1] - p6[1]) ** 2)
    vertical_distance_2 = math.sqrt((p3[0] - p5[0]) ** 2 + (p3[1] - p5[1]) ** 2)

    if horizontal_distance == 0:
        return 0.0

    mar_value = (vertical_distance_1 + vertical_distance_2) / (2 * horizontal_distance)
    return mar_value
