"""Central configuration for the cockpit decision engine.

All thresholds live here so the deterministic safety layer and the tests use
exactly the same values.  The real-video windows point at the DMD ``gB_9``
test-split video used by the deep-learning branch; the per-frame CSV outputs
next to it were produced by that branch.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PACKAGE_DIR = Path(__file__).resolve().parent
THESIS_ROOT = PACKAGE_DIR.parent
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
OUTPUT_DIR = THESIS_ROOT / "outputs" / "cockpit_decision_engine"
DATA_DIR = PACKAGE_DIR / "data"
REAL_DATA_DIR = DATA_DIR / "real" / "gB9"

REAL_VIDEO = (
    DEEP_ROOT
    / "raw"
    / "dmd"
    / "dmd"
    / "gB"
    / "9"
    / "s5"
    / "gB_9_s5_2019-03-07T16;31;48+01;00_rgb_face.mp4"
)
REAL_SESSION_ID = "gB_9"
REAL_TIME_OF_DAY = "16:31 (late afternoon)"
REAL_CNN_CHECKPOINT = DEEP_ROOT / "checkpoints" / "best.pt"
REAL_EYE_CHECKPOINT = DEEP_ROOT / "checkpoints" / "eyes" / "best.pt"

# Full-video outputs already produced by the deep-learning branch.  They are
# used to derive the camera yaw baseline and as a fallback if a fresh window
# extraction has not been run yet.
FULL_CNN_CSV = DEEP_ROOT / "outputs" / "demo_dmd_gB9.csv"
FULL_RULE_CSV = DEEP_ROOT / "outputs" / "demo_dmd_gB9_rule_tuned.csv"

# The DMD face camera is not mounted exactly on the driver's forward axis.
# The baseline is recomputed from the full rule CSV when it exists; this value
# is only a fallback.
DEFAULT_YAW_BASELINE_DEG = -16.77

# --------------------------------------------------------------------------- #
# Ollama
# --------------------------------------------------------------------------- #
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
MODEL_NAME = os.getenv("COCKPIT_LLM_MODEL", "qwen2.5:3b")
LLM_TEMPERATURE = float(os.getenv("COCKPIT_LLM_TEMPERATURE", "0"))
LLM_NUM_PREDICT = int(os.getenv("COCKPIT_LLM_NUM_PREDICT", "512"))
LLM_TIMEOUT_S = float(os.getenv("COCKPIT_LLM_TIMEOUT_S", "90"))
LLM_MAX_RETRIES = 1

# --------------------------------------------------------------------------- #
# Hard safety override thresholds (deterministic, never delegated to the LLM)
# --------------------------------------------------------------------------- #
MICROSLEEP_OVERRIDE_SEC = 1.5
PERCLOS_OVERRIDE = 0.50
EYE_CLOSED_OVERRIDE_PROB = 0.70

# --------------------------------------------------------------------------- #
# Risk floors for the non-override path
# --------------------------------------------------------------------------- #
YAW_DISTRACTION_DEG = 20.0
YAW_HIGH_DEG = 45.0

# PERCLOS and microsleep constants below are aligned with the rule thresholds
# tuned on the 14 CNN train/validation videos (see outputs/rule_tuning.json:
# PERCLOS 0.50, microsleep 0.20 s, MAR 0.50).  The emergency override remains
# a separate, deliberately stricter safety constant.
PERCLOS_HIGH = 0.50
PERCLOS_MEDIUM = 0.30
MICROSLEEP_HIGH_SEC = 0.8
MICROSLEEP_MEDIUM_SEC = 0.2
CNN_DROWSY_HIGH = 0.70
CNN_DROWSY_MEDIUM = 0.50
CNN_YAWN_MEDIUM = 0.60
CNN_DISTRACTED_MEDIUM = 0.50
MAR_YAWN_MEDIUM = 0.50
HIGH_SPEED_KMH = 100.0

# Nominal clamp: when every signal is comfortably below every threshold the
# LLM may still reason, but it cannot raise a nominal frame into an alert.
NOMINAL_EAR_MIN = 0.20
NOMINAL_PERCLOS_MAX = 0.10
NOMINAL_YAW_MAX = 10.0
NOMINAL_EYE_CLOSED_MAX = 0.50
NOMINAL_DROWSY_MAX = 0.35
NOMINAL_MICROSLEEP_MAX = 0.20

# --------------------------------------------------------------------------- #
# HMI policy names
# --------------------------------------------------------------------------- #
AMBIENT_CALM = "CALM_BLUE"
AMBIENT_AMBER = "AMBER"
AMBIENT_RED = "RED"
AMBIENT_BRIGHT_RED = "BRIGHT_RED"

# --------------------------------------------------------------------------- #
# Real-video scenario windows (seconds into the source video)
# --------------------------------------------------------------------------- #
# ``anchor`` is the frame whose values are printed in the detailed trace.  The
# window is evaluated at ``tick_seconds`` for the timeline view.
REAL_SCENARIOS = {
    "A": {
        "name": "Scenario A - Nominal alert driving (real DMD video)",
        "window_start_s": 17.0,
        "window_duration_s": 6.0,
        "anchor_s": 20.027,
        "vehicle_speed_kmh": 110.0,
        "lane_departure_warning": False,
        "expected_risk": ["LOW"],
        "expected_hud": ["NONE"],
        "expected_suppression": False,
    },
    "B": {
        "name": "Scenario B - Off-road distraction (real DMD video)",
        "window_start_s": 76.3,
        "window_duration_s": 6.8,
        "anchor_s": 79.50,
        "vehicle_speed_kmh": 90.0,
        "lane_departure_warning": False,
        "expected_risk": ["MEDIUM", "HIGH"],
        "expected_hud": ["INFO_YELLOW"],
        "expected_suppression": True,
    },
    "C": {
        "name": "Scenario C - Severe microsleep (real DMD video)",
        "window_start_s": 159.8,
        "window_duration_s": 5.8,
        "anchor_s": 163.777,
        "vehicle_speed_kmh": 120.0,
        "lane_departure_warning": True,
        "expected_risk": ["CRITICAL"],
        "expected_hud": ["CRITICAL_FLASH"],
        "expected_suppression": True,
    },
}

REAL_TICK_SECONDS = 1.0

# --------------------------------------------------------------------------- #
# AI evaluation split (same 14/2 split as the CNN)
# --------------------------------------------------------------------------- #
# Development: the 14 DMD videos the CNN trains/validates on.  Test: the two
# CNN test videos below.  The AI prompt and guardrail must not be adjusted on
# the test videos; the rule thresholds used by the guardrail were themselves
# tuned on the 14-video development set (outputs/rule_tuning.json).
AI_TEST_TARGETS = {
    "gB9": {
        "name": "gB_9 (CNN test; male, no glasses)",
        "video": REAL_VIDEO,
        "annotation": (
            DEEP_ROOT
            / "raw"
            / "dmd"
            / "dmd"
            / "gB"
            / "9"
            / "s5"
            / "gB_9_s5_2019-03-07T16;31;48+01;00_rgb_ann_drowsiness.json"
        ),
        "cnn_csv": DEEP_ROOT / "outputs" / "dual_frames_integrated_state" / "gB_9.csv",
        "rule_csv": DEEP_ROOT / "outputs" / "rule_based_tuned" / "gB_9" / "frames.csv",
        "fps": 29.76,
        "time_of_day": REAL_TIME_OF_DAY,
    },
    "gE29": {
        "name": "gE_29 (CNN test; female, glasses)",
        "video": (
            DEEP_ROOT
            / "raw"
            / "dmd"
            / "dmd"
            / "gE"
            / "29"
            / "s5"
            / "gE_29_s5_2019-03-15T13;51;09+01;00_rgb_face.mp4"
        ),
        "annotation": (
            DEEP_ROOT
            / "raw"
            / "dmd"
            / "dmd"
            / "gE"
            / "29"
            / "s5"
            / "gE_29_s5_2019-03-15T13;51;09+01;00_rgb_ann_drowsiness.json"
        ),
        "cnn_csv": DEEP_ROOT / "outputs" / "dual_frames_integrated_state" / "gE_29.csv",
        "rule_csv": DEEP_ROOT / "outputs" / "rule_based_tuned" / "gE_29" / "frames.csv",
        "fps": 29.76,
        "time_of_day": "13:51 (early afternoon)",
    },
}
