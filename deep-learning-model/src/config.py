"""Central configuration for the MobileNetV4 driver-state classifier.

Every training / evaluation / inference script imports its defaults from here,
so hyper-parameters only have to be changed in one place.
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
WEIGHTS_DIR = PROJECT_ROOT / "weights"

BEST_CHECKPOINT = CHECKPOINT_DIR / "best.pt"
LAST_CHECKPOINT = CHECKPOINT_DIR / "last.pt"

# Reuse the MediaPipe model that already ships with the rule-based pipeline.
FACE_LANDMARKER_PATH = PROJECT_ROOT.parent / "models" / "face_landmarker.task"
# YuNet face detector (second chance for turned heads).
FACE_YUNET_PATH = PROJECT_ROOT.parent / "models" / "face_detection_yunet_2023mar.onnx"

# Keep every downloaded pretrained weight inside the thesis folder so the
# project stays self-contained (and reproducible offline).
os.environ.setdefault("HF_HOME", str(WEIGHTS_DIR / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(WEIGHTS_DIR / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
# MobileNetV4-ConvSmall (Beyer et al., 2024) pretrained on ImageNet-1k.
# Other options from timm:
#   mobilenetv4_conv_medium.e500_r224_in1k   (more capacity, ~9.7M params)
#   mobilenetv4_conv_large.e600_r384_in1k    (best accuracy, 384px input)
#   mobilenetv4_hybrid_medium.ix_e550_r256_in1k
MODEL_NAME = "mobilenetv4_conv_small.e2400_r224_in1k"
PRETRAINED = True

# Driver facial-pattern states.
# NOTE: torchvision.datasets.ImageFolder sorts class folders alphabetically, so
# this tuple must stay in alphabetical order to keep indices consistent
# (ImageFolder also verifies this at load time).
CLASS_NAMES = ("alert", "distracted", "drowsy", "yawning")
NUM_CLASSES = len(CLASS_NAMES)

IMG_SIZE = 224
DROPOUT = 0.2
# Face-crop margin used for dataset preparation and inference. Wider than the
# face keeps hands/phone in frame, which are the real distraction cues.
CROP_MARGIN = 0.35

# Mean eye-aspect-ratio below this value = eyes closed. Used only for weak
# label cleaning of the DDD training split (same threshold as ../src/config.py).
EAR_CLOSED_THRESHOLD = 0.30

# The pretrained ImageNet weights were trained with these statistics, so the
# same normalisation must be used for transfer learning and inference.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
# Windows spawns worker processes, so 0 is the safest default. Raise it (e.g. 4)
# on Linux / Colab, or on Windows once you confirm training is stable.
NUM_WORKERS = 0
BATCH_SIZE = 32

# --------------------------------------------------------------------------- #
# Optimisation (head-only by default)
# --------------------------------------------------------------------------- #
EPOCHS = 30
LR = 1e-3                 # learning rate for the new classification head
BACKBONE_LR = 1e-4        # only used when --unfreeze-blocks > 0
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
WARMUP_EPOCHS = 1
EARLY_STOP_PATIENCE = 8
GRAD_CLIP_NORM = 5.0
USE_CLASS_WEIGHTS = False
HFLIP = True

SEED = 42
