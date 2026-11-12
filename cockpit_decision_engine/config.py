from __future__ import annotations
import os
from pathlib import Path
PACKAGE_DIR = Path(__file__).resolve().parent
THESIS_ROOT = PACKAGE_DIR.parent
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
OUTPUT_DIR = THESIS_ROOT / "outputs" / "cockpit_decision_engine"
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
DEFAULT_YAW_BASELINE_DEG = -16.77
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
MODEL_NAME = os.getenv("COCKPIT_LLM_MODEL", "qwen2.5:3b")
LLM_TEMPERATURE = float(os.getenv("COCKPIT_LLM_TEMPERATURE", "0"))
LLM_NUM_PREDICT = int(os.getenv("COCKPIT_LLM_NUM_PREDICT", "512"))
LLM_TIMEOUT_S = float(os.getenv("COCKPIT_LLM_TIMEOUT_S", "90"))
LLM_MAX_RETRIES = 1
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
    },
}
