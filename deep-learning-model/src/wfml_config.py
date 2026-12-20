
"""Configuration for the whole-frame multi-label (WF-ML) experiment.

New, self-contained experiment. Existing src/ modules and checkpoints are not
modified by anything in this file or the wfml_* scripts.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Sampling profiles
# ---------------------------------------------------------------------------
# The 3 fps profile is the frozen baseline and remains the default. The 10 fps
# profile is opt-in via ``WFML_SAMPLING_PROFILE=10fps`` (or ``--profile 10fps``)
# and writes every derived artifact to a separate ``_10fps`` directory, so the
# baseline configs, manifests, checkpoints, records and figures are never
# overwritten.
#
# Time-based settings are rescaled together so that smoothing, warm-up, EWMA
# and event windows span the same wall-clock duration at either rate.
SAMPLING_PROFILES = {
    "3fps": {
        "sample_fps": 3.0,
        "source_fps_assumed": 29.76,
        "smooth_seconds": 0.5,
        "window_frames": 2,
        "warmup_seconds": 10.0,
        "warmup_frames": 30,
        "ewma_half_life_seconds": 15.0,
        "ewma_half_life_frames": 45.0,
        "event_min_pred_seconds": 0.33,
        "event_min_pred_frames": 1,
        "event_min_event_seconds": 0.8,
        "event_min_event_frames": 3,
        "suffix": "",
    },
    "10fps": {
        "sample_fps": 10.0,
        "source_fps_assumed": 29.76,
        "smooth_seconds": 0.5,
        "window_frames": 5,
        "warmup_seconds": 10.0,
        "warmup_frames": 100,
        "ewma_half_life_seconds": 15.0,
        "ewma_half_life_frames": 150.0,
        "event_min_pred_seconds": 0.33,
        "event_min_pred_frames": 3,
        "event_min_event_seconds": 0.8,
        "event_min_event_frames": 8,
        "suffix": "_10fps",
    },
}

DEFAULT_SAMPLING_PROFILE = "3fps"
SAMPLING_PROFILE = os.environ.get("WFML_SAMPLING_PROFILE", DEFAULT_SAMPLING_PROFILE)
if SAMPLING_PROFILE not in SAMPLING_PROFILES:
    raise SystemExit(
        f"Unknown WFML_SAMPLING_PROFILE={SAMPLING_PROFILE!r}. "
        f"Choose from {sorted(SAMPLING_PROFILES)}."
    )

_PROFILE = SAMPLING_PROFILES[SAMPLING_PROFILE]
PROFILE_SUFFIX = _PROFILE["suffix"]
SAMPLE_FPS = float(_PROFILE["sample_fps"])
SOURCE_FPS_ASSUMED = float(_PROFILE["source_fps_assumed"])
WINDOW_FRAMES = int(_PROFILE["window_frames"])
WARMUP_SECONDS = float(_PROFILE["warmup_seconds"])
WARMUP_FRAMES = int(_PROFILE["warmup_frames"])
EWMA_HALF_LIFE_SECONDS = float(_PROFILE["ewma_half_life_seconds"])
EWMA_HALF_LIFE_FRAMES = float(_PROFILE["ewma_half_life_frames"])
EVENT_MIN_PRED_FRAMES = int(_PROFILE["event_min_pred_frames"])
EVENT_MIN_EVENT_FRAMES = int(_PROFILE["event_min_event_frames"])

DMD_DIR = PROJECT_ROOT / "raw" / "dmd" / "dmd"
GAZE_DIR = PROJECT_ROOT / "raw" / "dmd" / "gaze & distractions"
CATALOG_PATH = PROJECT_ROOT / "outputs" / "gaze_distraction_sessions.csv"

EXPERIMENT_NAME = "whole_frame_multilabel"
EXPERIMENT_ROOT = PROJECT_ROOT / "experiments" / EXPERIMENT_NAME
FRAMES_DIR = EXPERIMENT_ROOT / f"frames{PROFILE_SUFFIX}"
CROPS_DIR = EXPERIMENT_ROOT / f"crops{PROFILE_SUFFIX}"
FEATURES_DIR = EXPERIMENT_ROOT / f"features{PROFILE_SUFFIX}"
CHECKPOINT_DIR = EXPERIMENT_ROOT / "checkpoints"
RESULTS_DIR = EXPERIMENT_ROOT / "results"
SHARDS_DIR = EXPERIMENT_ROOT / f"manifest_shards{PROFILE_SUFFIX}"
TMP_DIR = EXPERIMENT_ROOT / "_tmp"

# Profile-scoped result directories. The 3 fps paths are unchanged because
# PROFILE_SUFFIX is empty for the default profile.
REALTIME_DIR = RESULTS_DIR / f"drowsiness_realtime{PROFILE_SUFFIX}"
DISTRACTION_THRESHOLD_DIR = RESULTS_DIR / f"distraction_face_threshold{PROFILE_SUFFIX}"
STREAM_DIR = EXPERIMENT_ROOT / f"stream{PROFILE_SUFFIX}"

FOLDS_PATH = EXPERIMENT_ROOT / "folds.json"
MANIFEST_PATH = EXPERIMENT_ROOT / f"manifest{PROFILE_SUFFIX}.csv"
SUMMARY_PATH = EXPERIMENT_ROOT / f"dataset_summary{PROFILE_SUFFIX}.json"
CONFIG_PATH = EXPERIMENT_ROOT / "config.yaml"

CLASS_NAMES = ("alert", "drowsy", "yawning", "distracted")
LABEL_NAMES = ("drowsy", "yawning", "distracted")

MODEL_NAME = "mobilenetv4_conv_small.e2400_r224_in1k"
PRETRAINED = True

# Event-level metric definition. This is a property of the metric, not of a
# branch, so it is defined once and imported by every event-level evaluator.
# A predicted event is a contiguous run of at least EVENT_MIN_PRED_SECONDS
# above the decision threshold; a ground-truth event or alert episode is
# counted only if it lasts at least EVENT_MIN_EVENT_SECONDS. The matching frame
# counts are profile-derived (1 -> 3 at 10 fps) but the metric is evaluated in
# seconds, so the two sampling rates remain comparable.
EVENT_MIN_PRED_SECONDS = float(_PROFILE["event_min_pred_seconds"])
EVENT_MIN_EVENT_SECONDS = float(_PROFILE["event_min_event_seconds"])

STORED_SHORT_SIDE = 720
WHOLE_IMG_SIZE = 448

CROP_IMG_SIZE = 224
FACE_CROP_MARGIN = 0.35
CROP_MARGIN = FACE_CROP_MARGIN

DRIVER_SQUARE_SIZE = 448

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

CLOSURE_SECONDS = 0.8
DMD_YAW_MIN_MAR = 0.30
DMD_ALERT_MAX_MAR = 0.35

BATCH_SIZE = 32
EPOCHS = 30
HEAD_LR = 1e-3
BACKBONE_LR = 1e-4
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 1
EARLY_STOP_PATIENCE = 8
GRAD_CLIP_NORM = 5.0
DROPOUT = 0.2
POS_WEIGHT_MIN = 1.0
POS_WEIGHT_MAX = 20.0
NUM_WORKERS = 0
SEED = 42
THRESHOLD_GRID = tuple(round(0.01 * i, 2) for i in range(1, 100))
SMOOTH_SECONDS = float(_PROFILE["smooth_seconds"])

MANIFEST_FIELDS = [
    "path", "driver", "session", "view", "frame_index", "timestamp",
    "y_drowsy", "y_yawning", "y_distracted",
    "m_state", "m_distraction", "m_drowsy", "m_eye_closed", "y_eye_closed",
    "m_yawning", "m_yawning_loose",
    "m_distracted", "native_label", "in_yawn",
    "face_found", "mar_available", "v2_valid",
    "eye_path", "mouth_path", "face_path", "ear", "mar",
    "glasses", "annotation_type", "fold",
]

DRIVER_FOLDS = {
    1: ("gF_23", "gA_1"),
    2: ("gZ_33", "gC_13", "gC_14"),
    3: ("gB_10", "gE_29", "gB_7"),
    4: ("gZ_36", "gB_9", "gE_28"),
    5: ("gA_5", "gB_6", "gZ_37"),
}

INNER_VAL_DRIVERS = {
    1: ("gB_10", "gC_14"),
    2: ("gE_29", "gB_6"),
    3: ("gZ_36", "gA_5"),
    4: ("gA_1", "gB_6"),
    5: ("gC_14", "gF_23"),
}

ALL_DRIVERS = tuple(sorted({drv for fold in DRIVER_FOLDS.values() for drv in fold}))
