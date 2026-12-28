"""CPU memory benchmark for the final CNN.

Final configuration
-------------------
* one shared MobileNetV4 backbone;
* three crops per frame: eye, mouth, face;
* three heads: eye_state (V2), mouth_yawn (V2), distraction (face_aux);
* one MediaPipe face detector (shared by all crops).

Run from deep-learning-model:

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\memory_benchmark.py --frames 50

Outputs (repo root):
    outputs/final_report/memory_benchmark.json
    outputs/final_report/memory_benchmark.csv
    outputs/final_report/memory_usage.png
    outputs/final_report/memory_usage.pdf
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import gc
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
OUT_DIR = REPO_ROOT / "outputs" / "final_report"
CHECKPOINTS = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "checkpoints"
V2_DIR = CHECKPOINTS / "v2" / "fold_1"
FACE_AUX_DIR = CHECKPOINTS / "face_aux" / "fold_1"
HEAD_FILES = (
    V2_DIR / "eye_state.pt",
    V2_DIR / "mouth_yawn.pt",
    FACE_AUX_DIR / "distraction.pt",
)


def snapshot() -> dict:
    import psutil

    info = psutil.Process().memory_info()
    return {
        "rss_mb": info.rss / 1024.0 ** 2,
        "peak_rss_mb": info.peak_wset / 1024.0 ** 2,
        "private_mb": info.private / 1024.0 ** 2,
    }


def measure(frames: int, threads: int) -> dict:
    import cv2
    import mediapipe  # noqa: F401  (included in the import baseline)
    import numpy as np
    import timm
    import torch

    torch.set_num_threads(threads)
    torch.manual_seed(0)
    np.random.seed(0)

    from face import FaceLocator
    from regions import eye_region, mouth_region
    from wfml_config import MODEL_NAME
    from wfml_data import load_manifest, to_tensor
    from wfml_model import load_binary_head_checkpoint
    from config import FACE_LANDMARKER_PATH, FACE_YUNET_PATH

    detector_model_mb = sum(
        path.stat().st_size for path in (FACE_LANDMARKER_PATH, FACE_YUNET_PATH)
        if path.is_file()
    ) / 1024.0 ** 2

    rows = load_manifest()
    frame_row = next(row for row in rows if row["v2_valid"] == 1 and row["path"])
    frame = cv2.imread(str(PROJECT_ROOT / frame_row["path"]))

    stages = {"import_baseline": snapshot()}

    backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0).to("cpu").eval()
    heads = [load_binary_head_checkpoint(path, "cpu")[0] for path in HEAD_FILES]
    stages["backbone_heads_loaded"] = snapshot()

    locator = FaceLocator(margin=0.35)
    stages["face_detector_loaded"] = snapshot()

    params_backbone = sum(p.numel() for p in backbone.parameters())
    params_heads = sum(p.numel() for head in heads for p in head.parameters())
    params_total = params_backbone + params_heads
    weights_mb = params_total * 4.0 / 1024.0 ** 2

    face_found = 0

    def step() -> None:
        nonlocal face_found
        box = locator.largest_face(frame)
        landmarks = locator.last_landmarks
        if box is None or landmarks is None:
            return
        eye_crop = eye_region(frame, landmarks)
        mouth_crop = mouth_region(frame, landmarks)
        if eye_crop is None or mouth_crop is None:
            return
        x1, y1, x2, y2 = box
        face_crop = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
        if face_crop.size == 0:
            return

        tensors = []
        for crop in (eye_crop, mouth_crop, face_crop):
            resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
            tensors.append(to_tensor(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)).unsqueeze(0))

        with torch.inference_mode():
            features = [backbone(tensor) for tensor in tensors]
            heads[0](features[0])
            heads[1](features[1])
            heads[2](features[2])
        face_found += 1

    for _ in range(5):
        step()
    gc.collect()
    stages["after_warmup"] = snapshot()
    face_found = 0

    start = time.perf_counter()
    for _ in range(frames):
        step()
    elapsed = time.perf_counter() - start
    stages["after_run"] = snapshot()

    return {
        "config": "final_cnn",
        "description": "1 shared backbone; eye + mouth + face crops; 3 heads; MediaPipe detector",
        "model": {
            "backbones": 1,
            "crops": ["eye", "mouth", "face"],
            "heads": ["eye_state", "mouth_yawn", "distraction"],
            "params_backbone": int(params_backbone),
            "params_heads": int(params_heads),
            "params_total": int(params_total),
            "params_backbone_m": params_backbone / 1e6,
            "params_heads_k": params_heads / 1e3,
            "params_total_m": params_total / 1e6,
            "weights_mb": weights_mb,
            "head_checkpoint_kb": sum(path.stat().st_size for path in HEAD_FILES) / 1024.0,
            "detector_model_mb": detector_model_mb,
        },
        "memory_stages": stages,
        "speed": {
            "frames": frames,
            "threads": threads,
            "fps": frames / elapsed if elapsed > 0 else 0.0,
            "elapsed_s": elapsed,
            "face_backend": locator.backend,
            "face_found": face_found,
            "frames_processed": face_found,
        },
        "hardware": {"platform": "Windows", "device": "cpu", "threads": threads},
    }


def write_csv(result: dict) -> None:
    model = result["model"]
    speed = result["speed"]
    rows = [
        ("model", "backbones", model["backbones"], ""),
        ("model", "crops", len(model["crops"]), ""),
        ("model", "heads", len(model["heads"]), ""),
        ("model", "params_backbone", model["params_backbone"], "params"),
        ("model", "params_heads", model["params_heads"], "params"),
        ("model", "params_total", model["params_total"], "params"),
        ("model", "weights_mb", f"{model['weights_mb']:.4f}", "MB"),
        ("model", "head_checkpoint_kb", f"{model['head_checkpoint_kb']:.3f}", "KB"),
        ("model", "detector_model_mb", model["detector_model_mb"], "MB"),
    ]
    for stage, values in result["memory_stages"].items():
        rows.append(("memory", f"{stage}_rss_mb", f"{values['rss_mb']:.1f}", "MB"))
        rows.append(("memory", f"{stage}_peak_rss_mb", f"{values['peak_rss_mb']:.1f}", "MB"))
        rows.append(("memory", f"{stage}_private_mb", f"{values['private_mb']:.1f}", "MB"))
    rows += [
        ("speed", "frames", speed["frames"], ""),
        ("speed", "fps", f"{speed['fps']:.3f}", "fps"),
        ("speed", "elapsed_s", f"{speed['elapsed_s']:.3f}", "s"),
        ("speed", "threads", speed["threads"], ""),
        ("speed", "face_backend", speed["face_backend"], ""),
        ("speed", "face_found", speed["face_found"], ""),
    ]
    with (OUT_DIR / "memory_benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["section", "metric", "value", "unit"])
        writer.writerows(rows)


def write_figure(result: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = result["model"]
    stages = result["memory_stages"]
    speed = result["speed"]
    peak = stages["after_run"]["peak_rss_mb"]
    load = stages["face_detector_loaded"]["rss_mb"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure = plt.figure(figsize=(11.6, 5.6))
    figure.patch.set_facecolor("white")

    summary_axis = figure.add_axes([0.02, 0.66, 0.96, 0.19])
    summary_axis.set_axis_off()
    summary_rows = [[
        "Final CNN: eye + mouth + face",
        str(model["backbones"]),
        str(len(model["crops"])),
        str(len(model["heads"])),
        f"{model['params_total_m']:.2f}",
        f"{model['weights_mb']:.1f}",
        f"{load:.0f}",
        f"{peak:.0f}",
    ]]
    summary = summary_axis.table(
        cellText=summary_rows,
        colLabels=["Configuration", "Backbones", "Crops", "Heads", "Params (M)",
                   "Weights (MB)", "Load RSS (MB)", "Peak RSS (MB)"],
        cellLoc="center",
        colWidths=[0.30, 0.10, 0.08, 0.08, 0.10, 0.11, 0.12, 0.11],
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    summary.auto_set_font_size(False)
    summary.set_fontsize(9.4)

    stage_axis = figure.add_axes([0.02, 0.07, 0.62, 0.42])
    stage_axis.set_axis_off()
    labels = {
        "import_baseline": "Imports baseline",
        "backbone_heads_loaded": "+ backbone + 3 heads",
        "face_detector_loaded": "+ face detector",
        "after_warmup": "After 5-frame warmup",
        "after_run": f"After {speed['frames']} frames",
    }
    stage_rows = [
        [labels[key], f"{stages[key]['rss_mb']:.0f}",
         f"{stages[key]['peak_rss_mb']:.0f}", f"{stages[key]['private_mb']:.0f}"]
        for key in labels
    ]
    stage_table = stage_axis.table(
        cellText=stage_rows,
        colLabels=["Stage", "RSS (MB)", "Peak RSS (MB)", "Private (MB)"],
        cellLoc="center",
        colWidths=[0.46, 0.18, 0.20, 0.16],
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    stage_table.auto_set_font_size(False)
    stage_table.set_fontsize(9.8)

    detail_axis = figure.add_axes([0.68, 0.07, 0.30, 0.42])
    detail_axis.set_axis_off()
    detail_rows = [
        ["Backbone params", f"{model['params_backbone_m']:.2f} M"],
        ["Head params", f"{model['params_heads_k']:.1f} k"],
        ["Weights (fp32)", f"{model['weights_mb']:.1f} MB"],
        ["Head checkpoints", f"{model['head_checkpoint_kb']:.0f} KB"],
        ["Detector models", f"{model['detector_model_mb']:.1f} MB"],
        ["Face backend", speed["face_backend"]],
        ["Faces found", f"{speed['face_found']}/{speed['frames']}"],
    ]
    detail = detail_axis.table(
        cellText=detail_rows,
        colLabels=["Component", "Value"],
        cellLoc="center",
        colWidths=[0.62, 0.38],
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    detail.auto_set_font_size(False)
    detail.set_fontsize(9.8)

    for table in (summary, stage_table, detail):
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("#cfcfcf")
            cell.set_linewidth(0.6)
            if row == 0:
                cell.set_facecolor("#2f4b7c")
                cell.set_text_props(color="white", fontweight="bold")
                cell.set_edgecolor("white")
                cell.set_linewidth(1.0)
            else:
                cell.set_facecolor("#e8f3ea" if row % 2 else "#eef3fb")
        for row in range(1, len(table.get_celld()) + 1):
            if (row, 0) in table.get_celld():
                table[row, 0].set_text_props(ha="left")

    figure.text(0.02, 0.955, "Final CNN memory usage", fontsize=15, fontweight="bold")
    figure.text(
        0.02, 0.915,
        "CPU, batch 1, MediaPipe detector, one shared backbone",
        fontsize=9.5, color="#444444",
    )
    figure.savefig(OUT_DIR / "memory_usage.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "memory_usage.pdf", bbox_inches="tight",
                   facecolor="white")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--threads", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = measure(args.frames, args.threads)
    (OUT_DIR / "memory_benchmark.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    write_csv(result)
    write_figure(result)
    print(f"Wrote {OUT_DIR / 'memory_benchmark.json'}")
    print(f"Wrote {OUT_DIR / 'memory_benchmark.csv'}")
    print(f"Wrote {OUT_DIR / 'memory_usage.png'}")
    stages = result["memory_stages"]
    print(
        f"  params={result['model']['params_total_m']:.2f}M "
        f"weights={result['model']['weights_mb']:.1f}MB "
        f"load={stages['face_detector_loaded']['rss_mb']:.0f}MB "
        f"peak={stages['after_run']['peak_rss_mb']:.0f}MB "
        f"fps={result['speed']['fps']:.1f}"
    )


if __name__ == "__main__":
    main()
