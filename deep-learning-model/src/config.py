
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
WEIGHTS_DIR = PROJECT_ROOT / "weights"

BEST_CHECKPOINT = CHECKPOINT_DIR / "best.pt"
LAST_CHECKPOINT = CHECKPOINT_DIR / "last.pt"

FACE_LANDMARKER_PATH = PROJECT_ROOT.parent / "models" / "face_landmarker.task"
FACE_YUNET_PATH = PROJECT_ROOT.parent / "models" / "face_detection_yunet_2023mar.onnx"

os.environ.setdefault("HF_HOME", str(WEIGHTS_DIR / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(WEIGHTS_DIR / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MODEL_NAME = "mobilenetv4_conv_small.e2400_r224_in1k"
PRETRAINED = True

CLASS_NAMES = ("alert", "distracted", "drowsy", "yawning")
NUM_CLASSES = len(CLASS_NAMES)

IMG_SIZE = 224
DROPOUT = 0.2
CROP_MARGIN = 0.35

EAR_CLOSED_THRESHOLD = 0.30

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

NUM_WORKERS = 0
BATCH_SIZE = 32

EPOCHS = 30
LR = 1e-3
BACKBONE_LR = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
WARMUP_EPOCHS = 1
EARLY_STOP_PATIENCE = 8
GRAD_CLIP_NORM = 5.0
USE_CLASS_WEIGHTS = False
HFLIP = True

SEED = 42
