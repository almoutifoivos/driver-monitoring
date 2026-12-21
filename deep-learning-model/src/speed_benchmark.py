"""Speed benchmark for the final CNN.

Final configuration: one shared backbone, eye + mouth + face crops, three heads
(eye_state, mouth_yawn, distraction), MediaPipe face detector, decoded video.

Run from deep-learning-model:

    ..\\venv-dl\\Scripts\\python.exe src\\speed_benchmark.py --frames 600

Outputs (repo root):
    outputs/final_report/speed_metrics.json
    outputs/final_report/speed_metrics.csv
    outputs/final_report/speed_metrics.png
    outputs/final_report/speed_metrics.pdf
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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
DEFAULT_VIDEO = (
    PROJECT_ROOT / "raw" / "dmd" / "dmd" / "gB" / "9" / "s5"
    / "gB_9_s5_2019-03-07T16;31;48+01;00_rgb_face.mp4"
)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def measure(video: Path, frames: int, warmup: int, start: int, threads: int,
            sample_fps: float = 10.0) -> dict:
    import cv2
    import timm
    import torch

    torch.set_num_threads(threads)
    torch.manual_seed(0)

    from face import FaceLocator
    from regions import eye_region, mouth_region
    from wfml_config import MODEL_NAME
    from wfml_data import to_tensor
    from wfml_model import load_binary_head_checkpoint

    backbone = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0).to("cpu").eval()
    heads = [load_binary_head_checkpoint(path, "cpu")[0] for path in HEAD_FILES]
    locator = FaceLocator(margin=0.35)

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"cannot open {video}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 29.76)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)

    def process(frame) -> tuple[bool, float, float]:
        prep_start = time.perf_counter()
        box = locator.largest_face(frame)
        landmarks = locator.last_landmarks
        if box is None or landmarks is None:
            return False, (time.perf_counter() - prep_start) * 1000.0, 0.0
        eye_crop = eye_region(frame, landmarks)
        mouth_crop = mouth_region(frame, landmarks)
        if eye_crop is None or mouth_crop is None:
            return False, (time.perf_counter() - prep_start) * 1000.0, 0.0
        x1, y1, x2, y2 = box
        face_crop = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
        if face_crop.size == 0:
            return False, (time.perf_counter() - prep_start) * 1000.0, 0.0
        tensors = []
        for crop in (eye_crop, mouth_crop, face_crop):
            resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
            tensors.append(to_tensor(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)).unsqueeze(0))
        prep_ms = (time.perf_counter() - prep_start) * 1000.0

        model_start = time.perf_counter()
        with torch.inference_mode():
            features = [backbone(tensor) for tensor in tensors]
            heads[0](features[0])
            heads[1](features[1])
            heads[2](features[2])
        model_ms = (time.perf_counter() - model_start) * 1000.0
        return True, prep_ms, model_ms

    stride = max(1, int(round(source_fps / max(sample_fps, 1e-6))))
    sampled_hz = source_fps / stride

    for _ in range(warmup):
        ok, frame = capture.read()
        if not ok:
            break
        process(frame)

    total_ms: list[float] = []
    decode_ms: list[float] = []
    prep_ms: list[float] = []
    model_ms: list[float] = []
    faces = 0
    decoded = 0

    wall_start = time.perf_counter()
    while len(total_ms) < frames:
        start_read = time.perf_counter()
        ok, frame = capture.read()
        read_end = time.perf_counter()
        if not ok:
            break
        decode_ms_all = (read_end - start_read) * 1000.0
        sampled = (decoded % stride) == 0
        decoded += 1
        if not sampled:
            continue
        found, prep, model = process(frame)
        end = time.perf_counter()
        faces += int(found)
        decode_ms.append(decode_ms_all)
        total_ms.append((end - start_read) * 1000.0)
        if found:
            prep_ms.append(prep)
            model_ms.append(model)
    wall_s = time.perf_counter() - wall_start
    capture.release()
    locator.close()

    measured = len(total_ms)
    achieved_fps = measured / wall_s if wall_s > 0 else 0.0
    budget_24 = 1000.0 / 24.0
    budget_30 = 1000.0 / 30.0
    budget_3 = 1000.0 / 3.0
    budget_10 = 1000.0 / 10.0

    def block(values: list[float]) -> dict:
        return {
            "p50_ms": percentile(values, 50),
            "p95_ms": percentile(values, 95),
            "p99_ms": percentile(values, 99),
            "max_ms": float(np.max(values)) if values else 0.0,
            "mean_ms": float(np.mean(values)) if values else 0.0,
        }

    total = block(total_ms)
    targets = {}
    for target_fps in (3, 5, 8, 10, 12, 15, 18, 20, 24, 30):
        budget = 1000.0 / target_fps
        targets[str(target_fps)] = {
            "budget_ms": budget,
            "deadline_misses": float(np.mean(np.asarray(total_ms) > budget)) if total_ms else 0.0,
            "p95_within": total["p95_ms"] <= budget,
        }
    result = {
        "config": "final_cnn",
        "description": "1 shared backbone; eye + mouth + face crops; 3 heads; MediaPipe detector",
        "video": str(video),
        "start_frame": start,
        "frames_requested": frames,
        "frames_measured": measured,
        "faces_found": faces,
        "source_fps": source_fps,
        "sampling_hz": sampled_hz,
        "sampling_stride": stride,
        "threads": threads,
        "wall_s": wall_s,
        "achieved_fps": achieved_fps,
        "budget_24fps_ms": budget_24,
        "budget_30fps_ms": budget_30,
        "budget_10fps_ms": budget_10,
        "budget_3fps_ms": budget_3,
        "rtf_24fps": achieved_fps / 24.0,
        "rtf_30fps": achieved_fps / 30.0,
        "rtf_10fps": achieved_fps / 10.0,
        "rtf_3fps": achieved_fps / 3.0,
        "miss_rate_24fps": float(np.mean(np.asarray(total_ms) > budget_24)) if total_ms else 0.0,
        "miss_rate_30fps": float(np.mean(np.asarray(total_ms) > budget_30)) if total_ms else 0.0,
        "miss_rate_10fps": float(np.mean(np.asarray(total_ms) > budget_10)) if total_ms else 0.0,
        "miss_rate_3fps": float(np.mean(np.asarray(total_ms) > budget_3)) if total_ms else 0.0,
        "total": total,
        "decode": block(decode_ms),
        "detector_crops": block(prep_ms),
        "model": block(model_ms),
        "targets": targets,
    }
    return result


def write_outputs(result: dict, out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "speed_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")

    rows = [
        ("throughput", "achieved_fps", f"{result['achieved_fps']:.3f}", "fps"),
        ("throughput", "rtf_24fps", f"{result['rtf_24fps']:.3f}", "x"),
        ("throughput", "rtf_30fps", f"{result['rtf_30fps']:.3f}", "x"),
        ("throughput", "rtf_10fps", f"{result['rtf_10fps']:.3f}", "x"),
        ("throughput", "rtf_3fps", f"{result['rtf_3fps']:.3f}", "x"),
        ("throughput", "miss_rate_24fps", f"{result['miss_rate_24fps']:.4f}", ""),
        ("throughput", "miss_rate_30fps", f"{result['miss_rate_30fps']:.4f}", ""),
        ("throughput", "miss_rate_10fps", f"{result['miss_rate_10fps']:.4f}", ""),
        ("throughput", "miss_rate_3fps", f"{result['miss_rate_3fps']:.4f}", ""),
        ("throughput", "budget_24fps_ms", f"{result['budget_24fps_ms']:.3f}", "ms"),
        ("throughput", "budget_30fps_ms", f"{result['budget_30fps_ms']:.3f}", "ms"),
        ("throughput", "budget_10fps_ms", f"{result['budget_10fps_ms']:.3f}", "ms"),
        ("throughput", "budget_3fps_ms", f"{result['budget_3fps_ms']:.3f}", "ms"),
        ("run", "frames_measured", result["frames_measured"], ""),
        ("run", "faces_found", result["faces_found"], ""),
        ("run", "source_fps", f"{result['source_fps']:.3f}", "fps"),
        ("run", "sampling_hz", f"{result['sampling_hz']:.3f}", "Hz"),
        ("run", "sampling_stride", result["sampling_stride"], "frames"),
        ("run", "threads", result["threads"], ""),
        ("run", "wall_s", f"{result['wall_s']:.3f}", "s"),
    ]
    for segment in ("total", "decode", "detector_crops", "model"):
        for key, value in result[segment].items():
            rows.append((segment, key, f"{value:.3f}", "ms"))
    for fps, values in result["targets"].items():
        rows.append(("targets", f"fps_{fps}_budget_ms", f"{values['budget_ms']:.3f}", "ms"))
        rows.append(("targets", f"fps_{fps}_deadline_misses", f"{values['deadline_misses']:.4f}", ""))
        rows.append(("targets", f"fps_{fps}_p95_within", int(values["p95_within"]), ""))
    with (out_dir / "speed_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["section", "metric", "value", "unit"])
        writer.writerows(rows)

    write_figure(result, out_dir)


def write_figure(result: dict, out_dir: Path = OUT_DIR) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    total = result["total"]
    model = result["model"]
    prep = result["detector_crops"]
    decode = result["decode"]
    source = result["source_fps"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure = plt.figure(figsize=(11.6, 5.4))
    figure.patch.set_facecolor("white")

    latency_axis = figure.add_axes([0.02, 0.56, 0.96, 0.28])
    latency_axis.set_axis_off()
    latency_rows = [
        ["End-to-end (decode + detector + crops + CNN)",
         f"{total['p50_ms']:.1f}", f"{total['p95_ms']:.1f}",
         f"{total['p99_ms']:.1f}", f"{total['max_ms']:.1f}"],
        ["CNN only (3 crops + 3 heads)",
         f"{model['p50_ms']:.1f}", f"{model['p95_ms']:.1f}",
         f"{model['p99_ms']:.1f}", f"{model['max_ms']:.1f}"],
        ["Detector + crop preparation",
         f"{prep['p50_ms']:.1f}", f"{prep['p95_ms']:.1f}",
         f"{prep['p99_ms']:.1f}", f"{prep['max_ms']:.1f}"],
        ["Video decode",
         f"{decode['p50_ms']:.1f}", f"{decode['p95_ms']:.1f}",
         f"{decode['p99_ms']:.1f}", f"{decode['max_ms']:.1f}"],
    ]
    latency = latency_axis.table(
        cellText=latency_rows,
        colLabels=["Segment", "p50 (ms)", "p95 (ms)", "p99 (ms)", "max (ms)"],
        cellLoc="center",
        colWidths=[0.40, 0.15, 0.15, 0.15, 0.15],
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    latency.auto_set_font_size(False)
    latency.set_fontsize(9.8)

    throughput_axis = figure.add_axes([0.02, 0.08, 0.56, 0.30])
    throughput_axis.set_axis_off()
    throughput_rows = [
        ["Achieved FPS", f"{result['achieved_fps']:.1f}"],
        ["Real-time factor @ 24 fps", f"{result['rtf_24fps']:.2f}x"],
        ["Real-time factor @ 30 fps", f"{result['rtf_30fps']:.2f}x"],
        ["Real-time factor @ 10 fps", f"{result['rtf_10fps']:.2f}x"],
        ["Real-time factor @ 3 fps", f"{result['rtf_3fps']:.2f}x"],
        ["Deadline misses @ 24 fps", f"{result['miss_rate_24fps'] * 100:.2f}%"],
        ["Deadline misses @ 30 fps", f"{result['miss_rate_30fps'] * 100:.2f}%"],
        ["Deadline misses @ 10 fps", f"{result['miss_rate_10fps'] * 100:.2f}%"],
        ["Deadline misses @ 3 fps", f"{result['miss_rate_3fps'] * 100:.2f}%"],
    ]
    throughput = throughput_axis.table(
        cellText=throughput_rows,
        colLabels=["Throughput", "Value"],
        cellLoc="center",
        colWidths=[0.66, 0.34],
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    throughput.auto_set_font_size(False)
    throughput.set_fontsize(9.8)

    detail_axis = figure.add_axes([0.62, 0.08, 0.36, 0.30])
    detail_axis.set_axis_off()
    detail_rows = [
        ["Frames measured", str(result["frames_measured"])],
        ["Faces found", str(result["faces_found"])],
        ["Source FPS", f"{source:.2f}"],
        ["Sampling", f"{result['sampling_hz']:.2f} Hz (stride {result['sampling_stride']})"],
        ["Threads", str(result["threads"])],
        ["Budget @ 10 fps", f"{1000.0 / 10.0:.1f} ms"],
        ["Budget @ 24 fps", f"{1000.0 / 24.0:.1f} ms"],
        ["Budget @ 30 fps", f"{1000.0 / 30.0:.1f} ms"],
        ["Budget @ 3 fps", f"{1000.0 / 3.0:.1f} ms"],
    ]
    detail = detail_axis.table(
        cellText=detail_rows,
        colLabels=["Run", "Value"],
        cellLoc="center",
        colWidths=[0.62, 0.38],
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    detail.auto_set_font_size(False)
    detail.set_fontsize(9.8)

    for table in (latency, throughput, detail):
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
        for row in range(1, 8):
            if (row, 0) in table.get_celld():
                table[row, 0].set_text_props(ha="left")

    figure.text(0.02, 0.955, "Final CNN speed", fontsize=15, fontweight="bold")
    figure.text(
        0.02, 0.915,
        f"CPU, {result['threads']} threads, {result['frames_measured']} sampled frames "
        f"({result['sampling_hz']:.2f} Hz from {source:.2f} fps), one shared backbone",
        fontsize=9.5, color="#444444",
    )
    figure.savefig(out_dir / "speed_metrics.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(out_dir / "speed_metrics.pdf", bbox_inches="tight",
                   facecolor="white")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--start", type=int, default=1800)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--sample-fps", type=float, default=10.0,
                        help="Sample every round(source_fps / sample_fps) frame.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR,
                        help="Where to write speed_metrics.*. Use a suffix directory "
                             "to keep the 3 fps baseline intact.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = measure(args.video, args.frames, args.warmup, args.start, args.threads,
                     args.sample_fps)
    write_outputs(result, args.out_dir)
    total = result["total"]
    print(f"Wrote {args.out_dir / 'speed_metrics.json'}")
    print(f"Wrote {args.out_dir / 'speed_metrics.csv'}")
    print(f"Wrote {args.out_dir / 'speed_metrics.png'}")
    print(
        f"  sampling={result['sampling_hz']:.2f} Hz (stride {result['sampling_stride']}) | "
        f"achieved={result['achieved_fps']:.2f} fps | "
        f"p50={total['p50_ms']:.1f} ms p95={total['p95_ms']:.1f} ms "
        f"p99={total['p99_ms']:.1f} ms max={total['max_ms']:.1f} ms | "
        f"miss@10fps={result['miss_rate_10fps'] * 100:.2f}% | "
        f"RTF10={result['rtf_10fps']:.2f} RTF24={result['rtf_24fps']:.2f} "
        f"RTF30={result['rtf_30fps']:.2f}"
    )


if __name__ == "__main__":
    main()
