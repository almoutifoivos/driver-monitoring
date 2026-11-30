
"""Configuration for the whole-frame multi-label (WF-ML) experiment.

New, self-contained experiment. Existing src/ modules and checkpoints are not
modified by anything in this file or the wfml_* scripts.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DMD_DIR = PROJECT_ROOT / "raw" / "dmd" / "dmd"
GAZE_DIR = PROJECT_ROOT / "raw" / "dmd" / "gaze & distractions"
CATALOG_PATH = PROJECT_ROOT / "outputs" / "gaze_distraction_sessions.csv"

EXPERIMENT_NAME = "whole_frame_multilabel"
EXPERIMENT_ROOT = PROJECT_ROOT / "experiments" / EXPERIMENT_NAME
FRAMES_DIR = EXPERIMENT_ROOT / "frames"
CROPS_DIR = EXPERIMENT_ROOT / "crops"
FEATURES_DIR = EXPERIMENT_ROOT / "features"
CHECKPOINT_DIR = EXPERIMENT_ROOT / "checkpoints"
RESULTS_DIR = EXPERIMENT_ROOT / "results"
SHARDS_DIR = EXPERIMENT_ROOT / "manifest_shards"
TMP_DIR = EXPERIMENT_ROOT / "_tmp"

FOLDS_PATH = EXPERIMENT_ROOT / "folds.json"
MANIFEST_PATH = EXPERIMENT_ROOT / "manifest.csv"
SUMMARY_PATH = EXPERIMENT_ROOT / "dataset_summary.json"
CONFIG_PATH = EXPERIMENT_ROOT / "config.yaml"

CLASS_NAMES = ("alert", "drowsy", "yawning", "distracted")
LABEL_NAMES = ("drowsy", "yawning", "distracted")

MODEL_NAME = "mobilenetv4_conv_small.e2400_r224_in1k"
PRETRAINED = True

SAMPLE_FPS = 3.0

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
SMOOTH_SECONDS = 0.5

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
