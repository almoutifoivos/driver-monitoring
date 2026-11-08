"""Synthetic scenario fixtures from the task specification.

These are contract tests for the decision layer, deliberately independent of
the video pipeline.  The real-video scenarios live in ``real_video.py``.
"""

from __future__ import annotations

from ..state import DMSMetrics, VehicleTelemetry

SYNTHETIC_SCENARIOS = {
    "A": {
        "key": "A",
        "name": "Scenario A - Nominal alert driving (synthetic contract)",
        "source": "synthetic",
        "dms": DMSMetrics(
            ear=0.28,
            mar=0.10,
            perclos=0.05,
            microsleep_duration_sec=0.0,
            head_pose_yaw=0.0,
            cnn_face_state="alert",
            cnn_eye_closed_prob=0.05,
            cnn_mouth_yawn_prob=0.03,
            cnn_drowsy_prob=0.03,
            cnn_distracted_prob=0.01,
            geometry_distracted=False,
        ),
        "telemetry": VehicleTelemetry(
            vehicle_speed_kmh=110.0,
            lane_departure_warning=False,
            time_of_day="14:30 (daytime)",
        ),
        "expected": {
            "risk": ["LOW"],
            "hud": ["NONE"],
            "audio": ["NONE"],
            "suppression": False,
            "hard_override": False,
        },
        "provenance": {"input": "synthetic_task_fixture"},
    },
    "B": {
        "key": "B",
        "name": "Scenario B - Off-road distraction (synthetic contract)",
        "source": "synthetic",
        "dms": DMSMetrics(
            ear=0.30,
            mar=0.20,
            perclos=0.12,
            microsleep_duration_sec=0.0,
            head_pose_yaw=35.0,
            cnn_face_state="distracted",
            cnn_eye_closed_prob=0.10,
            cnn_mouth_yawn_prob=0.10,
            cnn_drowsy_prob=0.10,
            cnn_distracted_prob=0.82,
            geometry_distracted=True,
        ),
        "telemetry": VehicleTelemetry(
            vehicle_speed_kmh=90.0,
            lane_departure_warning=False,
            time_of_day="15:15 (afternoon)",
        ),
        "expected": {
            "risk": ["MEDIUM", "HIGH"],
            "hud": ["INFO_YELLOW"],
            "suppression": True,
            "hard_override": False,
        },
        "provenance": {"input": "synthetic_task_fixture"},
    },
    "C": {
        "key": "C",
        "name": "Scenario C - Severe microsleep (synthetic contract)",
        "source": "synthetic",
        "dms": DMSMetrics(
            ear=0.08,
            mar=0.15,
            perclos=0.48,
            microsleep_duration_sec=2.1,
            head_pose_yaw=5.0,
            cnn_face_state="drowsy",
            cnn_eye_closed_prob=0.95,
            cnn_mouth_yawn_prob=0.05,
            cnn_drowsy_prob=0.92,
            cnn_distracted_prob=0.0,
            geometry_distracted=False,
        ),
        "telemetry": VehicleTelemetry(
            vehicle_speed_kmh=120.0,
            lane_departure_warning=True,
            time_of_day="02:30 (night)",
        ),
        "expected": {
            "risk": ["CRITICAL"],
            "hud": ["CRITICAL_FLASH"],
            "audio": ["CONTINUOUS_ALARM"],
            "suppression": True,
            "hard_override": True,
        },
        "provenance": {"input": "synthetic_task_fixture"},
    },
}


def get_synthetic_scenario(key: str) -> dict:
    scenario = SYNTHETIC_SCENARIOS[key.upper()]
    return {
        **scenario,
        "dms": scenario["dms"].model_dump(mode="json"),
        "telemetry": scenario["telemetry"].model_dump(mode="json"),
    }
