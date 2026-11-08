"""Metrics comparison figure for the integrated multi-head CNN and AI layer.

Two panels, same visual language as the effective-detection chart:

* Driver state: accuracy, macro-F1, alert/drowsy/yawning recall for
  CNN (integrated), EAR/MAR, AI raw and AI + guardrail.
* Distraction branch: accuracy, macro-F1, alert/distracted recall for the
  eye, mouth and fused crop tests on the held-out gB_9 + gE_29 crops.

The crop-level distraction panel is directly comparable across the three
branch variants.  The video-level fused result is reported in the footnote.

Run with the CV environment::

    venv-dl\\Scripts\\python.exe deep-learning-model\\src\\plot_integrated_metrics.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
THESIS_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_gaze_distraction import (  # noqa: E402
    ManifestCrops,
    macro_f1,
    score_manifest,
)
from config import OUTPUT_DIR  # noqa: E402
from data import build_transforms  # noqa: E402
from model import load_checkpoint  # noqa: E402
from utils import get_device  # noqa: E402

STATE_JSON = THESIS_ROOT / "outputs" / "cockpit_decision_engine" / "state_benchmark_test.json"
MANIFEST = PROJECT_ROOT / "outputs" / "gaze_distraction_integrated_manifest.csv"
FUSION = PROJECT_ROOT / "outputs" / "gaze_distraction_integrated" / "test_gB9_gE29" / "fusion.json"
EYE_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "integrated_gaze" / "gaze_eye" / "best.pt"
MOUTH_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "integrated_gaze" / "gaze_mouth" / "best.pt"
EYE_REPORT = PROJECT_ROOT / "outputs" / "gaze_distraction_integrated" / "eye" / "report_test.json"
MOUTH_REPORT = PROJECT_ROOT / "outputs" / "gaze_distraction_integrated" / "mouth" / "report_test.json"
VIDEO_RESULTS = PROJECT_ROOT / "outputs" / "gaze_distraction_integrated" / "test_gB9_gE29" / "test_per_video.json"

OUT_COMBINED = THESIS_ROOT / "outputs" / "cockpit_decision_engine" / "metrics_comparison_integrated.png"
OUT_STATE = THESIS_ROOT / "outputs" / "cockpit_decision_engine" / "state_metrics_comparison.png"
OUT_DISTRACTION = (
    PROJECT_ROOT / "outputs" / "gaze_distraction_integrated" / "test_gB9_gE29"
    / "distraction_metrics_comparison.png"
)


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def report_metrics(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    per_class = {row["class"]: row for row in payload["per_class"]}
    return {
        "accuracy": payload["accuracy"],
        "macro_f1": payload["macro_f1"],
        "alert_recall": per_class["alert"]["recall"],
        "distracted_recall": per_class["distracted"]["recall"],
        "support": payload["support"],
    }


def fused_test_metrics(device) -> dict:
    fusion = json.loads(FUSION.read_text(encoding="utf-8"))
    weight = float(fusion["weight_eye"])
    threshold = float(fusion["threshold"])
    rows = [row for row in load_csv(MANIFEST) if row["split"] == "test"]

    eye_model, eye_checkpoint = load_checkpoint(EYE_CHECKPOINT, device=device)
    mouth_model, mouth_checkpoint = load_checkpoint(MOUTH_CHECKPOINT, device=device)
    eye_names = list(eye_checkpoint["class_names"])
    mouth_names = list(mouth_checkpoint["class_names"])
    eye_index = eye_names.index("distracted")
    mouth_index = mouth_names.index("distracted")
    eye_tf = build_transforms(img_size=int(eye_checkpoint.get("img_size", 224)))[1]
    mouth_tf = build_transforms(img_size=int(mouth_checkpoint.get("img_size", 224)))[1]

    eye_scores = score_manifest(eye_model, rows, "eye_path", eye_tf, device, 64, eye_index)
    mouth_scores = score_manifest(
        mouth_model, rows, "mouth_path", mouth_tf, device, 64, mouth_index
    )
    labels = np.asarray(
        [1 if row["class"] == "distracted" else 0 for row in rows], dtype=np.int8
    )
    fused = weight * eye_scores + (1.0 - weight) * mouth_scores
    prediction = (fused >= threshold).astype(np.int8)

    per_class = {}
    for class_index, name in ((0, "alert"), (1, "distracted")):
        support = int(np.sum(labels == class_index))
        true_positive = int(np.sum((labels == class_index) & (prediction == class_index)))
        per_class[name] = {
            "recall": true_positive / max(support, 1),
            "support": support,
        }

    return {
        "accuracy": float(np.mean(prediction == labels)),
        "macro_f1": float(macro_f1(labels, prediction)),
        "alert_recall": per_class["alert"]["recall"],
        "distracted_recall": per_class["distracted"]["recall"],
        "support": len(rows),
    }


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    state = json.loads(STATE_JSON.read_text(encoding="utf-8"))
    methods = state["methods"]
    state_metrics = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("alert_recall", "Alert\nrecall"),
        ("drowsy_recall", "Drowsy\nrecall"),
        ("yawning_recall", "Yawning\nrecall"),
    ]
    state_series = [
        ("CNN (integrated)", "cnn", "#2f7fb8"),
        ("EAR/MAR", "ear_mar", "#e08a1e"),
        ("AI raw", "ai_raw", "#4a9d72"),
        ("AI + guardrail", "ai_guarded", "#14532d"),
    ]

    distraction_metrics = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("alert_recall", "Alert\nrecall"),
        ("distracted_recall", "Distracted\nrecall"),
    ]
    eye = report_metrics(EYE_REPORT)
    mouth = report_metrics(MOUTH_REPORT)
    device = get_device("cpu")
    fused = fused_test_metrics(device)
    video = json.loads(VIDEO_RESULTS.read_text(encoding="utf-8"))["aggregate"]
    distraction_series = [
        ("Eye branch", eye, "#2f7fb8"),
        ("Mouth branch", mouth, "#e08a1e"),
        ("Fused (crops)", fused, "#2e8b57"),
    ]

    fig, (ax_state, ax_dist) = plt.subplots(1, 2, figsize=(18.5, 7.4))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.82, bottom=0.18, wspace=0.18)

    # State panel
    x = np.arange(len(state_metrics))
    width = 0.19
    for index, (label, key, color) in enumerate(state_series):
        values = [methods[key][metric] for metric, _ in state_metrics]
        bars = ax_state.bar(
            x + (index - 1.5) * width, values, width=width, color=color,
            edgecolor="white", linewidth=0.7, label=label, zorder=2,
        )
        for bar, value in zip(bars, values):
            ax_state.text(
                bar.get_x() + bar.get_width() / 2.0, value + 0.015,
                f"{value:.3f}", ha="center", va="bottom", fontsize=6.4,
                rotation=90,
            )
    ax_state.set_xticks(x)
    ax_state.set_xticklabels([label for _, label in state_metrics], fontsize=9)
    ax_state.set_ylim(0, 1.12)
    ax_state.set_yticks(np.arange(0, 1.01, 0.2))
    ax_state.set_ylabel("Score vs DMD ground truth", fontsize=10)
    ax_state.set_title(
        "Driver state  ·  271 one-second samples (gB_9 + gE_29)",
        fontsize=11.5, fontweight="bold", loc="left",
    )
    ax_state.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax_state.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_state.spines[spine].set_visible(False)
    ax_state.legend(loc="upper right", frameon=False, fontsize=8.2, ncol=2)

    # Distraction panel
    xd = np.arange(len(distraction_metrics))
    width_d = 0.24
    for index, (label, values, color) in enumerate(distraction_series):
        vals = [values[metric] for metric, _ in distraction_metrics]
        bars = ax_dist.bar(
            xd + (index - 1.0) * width_d, vals, width=width_d, color=color,
            edgecolor="white", linewidth=0.7, label=label, zorder=2,
        )
        for bar, value in zip(bars, vals):
            ax_dist.text(
                bar.get_x() + bar.get_width() / 2.0, value + 0.015,
                f"{value:.3f}", ha="center", va="bottom", fontsize=7.6,
            )
    ax_dist.set_xticks(xd)
    ax_dist.set_xticklabels([label for _, label in distraction_metrics], fontsize=9)
    ax_dist.set_ylim(0, 1.12)
    ax_dist.set_yticks(np.arange(0, 1.01, 0.2))
    ax_dist.set_ylabel("Score vs DMD distraction labels", fontsize=10)
    ax_dist.set_title(
        f"Distraction branch  ·  {fused['support']:,} held-out test crops",
        fontsize=11.5, fontweight="bold", loc="left",
    )
    ax_dist.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax_dist.set_axisbelow(True)
    for spine in ("top", "right"):
        ax_dist.spines[spine].set_visible(False)
    ax_dist.legend(loc="upper right", frameon=False, fontsize=8.2, ncol=2)

    fig.suptitle(
        "Integrated CNN vs EAR/MAR vs AI  ·  held-out 14/2 test split",
        fontsize=16, fontweight="bold", y=0.955,
    )
    fig.text(
        0.5, 0.885,
        "State: gB_9 + gE_29 drowsiness videos  ·  distraction: gB_9 + gE_29 DMD gaze/distraction crops  ·  "
        "all test participants held out",
        ha="center", fontsize=8.8, color="#444444",
    )
    fig.text(
        0.5, 0.045,
        f"Distraction video-level fused result: {video['accuracy_weighted_by_frames']:.3f} frame-weighted accuracy, "
        f"{video['macro_f1_mean_over_videos']:.3f} mean macro-F1 across the 8 held-out sessions.  "
        "The crop panel compares the three branch variants on the same 4,929 test crops.",
        ha="center", fontsize=8.1, color="#555555",
    )
    fig.savefig(OUT_COMBINED, dpi=200, bbox_inches="tight")
    print(f"Figure: {OUT_COMBINED}")
    plt.close(fig)


if __name__ == "__main__":
    main()
