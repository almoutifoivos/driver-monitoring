"""Finalise the integrated multi-label CNN export.

The integrated run keeps the state heads (alert/drowsy/yawning) and the DMD
distraction branch separate.  The state heads are the original dual-crop heads,
so the state label must not be overwritten by the distraction branch.  This
script rewrites the per-frame CSV with:

* ``cnn_state``      -> alert / drowsy / yawning (state heads only)
* ``p_distraction``  -> fused DMD distraction probability
* ``cnn_distracted`` -> 1 when p_distraction >= the calibrated threshold

It then scores the state-only output against the DMD drowsiness ground truth
and writes ``benchmark_per_video_integrated_state.*`` plus a PNG.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_videos import build_ground_truth, score, write_outputs  # noqa: E402
from config import OUTPUT_DIR  # noqa: E402

FRAMES_ROOT = PROJECT_ROOT / "outputs" / "dual_frames_integrated"
STATE_ROOT = PROJECT_ROOT / "outputs" / "dual_frames_integrated_state"
FUSION = PROJECT_ROOT / "outputs" / "gaze_distraction_integrated" / "test_gB9_gE29" / "fusion.json"
OUT_TAG = "integrated_state"

TARGETS = {
    "gB_9": {
        "key": "gB/9/s5/gB_9_s5_2019-03-07T16;31;48+01;00_rgb_face.mp4",
        "label": "gB_9",
        "participant": "gB_9",
        "split": "test",
        "video": PROJECT_ROOT / "raw" / "dmd" / "dmd" / "gB" / "9" / "s5" / "gB_9_s5_2019-03-07T16;31;48+01;00_rgb_face.mp4",
        "annotation": PROJECT_ROOT / "raw" / "dmd" / "dmd" / "gB" / "9" / "s5" / "gB_9_s5_2019-03-07T16;31;48+01;00_rgb_ann_drowsiness.json",
    },
    "gE_29": {
        "key": "gE/29/s5/gE_29_s5_2019-03-15T13;51;09+01;00_rgb_face.mp4",
        "label": "gE_29",
        "participant": "gE_29",
        "split": "test",
        "video": PROJECT_ROOT / "raw" / "dmd" / "dmd" / "gE" / "29" / "s5" / "gE_29_s5_2019-03-15T13;51;09+01;00_rgb_face.mp4",
        "annotation": PROJECT_ROOT / "raw" / "dmd" / "dmd" / "gE" / "29" / "s5" / "gE_29_s5_2019-03-15T13;51;09+01;00_rgb_ann_drowsiness.json",
    },
}


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    fusion = json.loads(FUSION.read_text(encoding="utf-8"))
    threshold = float(fusion.get("threshold", 0.45))
    weight_eye = float(fusion.get("weight_eye", 0.55))
    STATE_ROOT.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    for key, target in TARGETS.items():
        rows = load_csv(FRAMES_ROOT / f"{key}.csv")
        if not rows:
            raise FileNotFoundError(FRAMES_ROOT / f"{key}.csv")

        out_rows: list[dict] = []
        state_counts: Counter = Counter()
        distraction_frames = 0
        no_face = 0
        for row in rows:
            mouth = float(row.get("p_mouth_yawn") or 0.0)
            closed = float(row.get("closed_s") or 0.0)
            dist = float(row.get("p_distraction") or 0.0)
            if mouth >= 0.50:
                state = "yawning"
            elif closed >= 0.50:
                state = "drowsy"
            else:
                state = "alert"
            flagged = int(dist >= threshold)
            state_counts[state] += 1
            distraction_frames += flagged
            if row.get("cnn_state") == "no_face":
                no_face += 1
            out_row = dict(row)
            out_row["cnn_state"] = state
            out_row["cnn_distracted"] = flagged
            out_rows.append(out_row)

        with (STATE_ROOT / f"{key}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(out_rows[0].keys()))
            writer.writeheader()
            writer.writerows(out_rows)

        gt = build_ground_truth(target["annotation"], fps=29.76)
        y_true: list[str] = []
        y_pred: list[str] = []
        for row in rows:
            frame = int(row["frame"])
            if frame < 0 or frame >= len(gt):
                continue
            truth_index = int(gt[frame])
            if truth_index < 0:
                continue
            # Recompute state from the same row used above.
            mouth = float(row.get("p_mouth_yawn") or 0.0)
            closed = float(row.get("closed_s") or 0.0)
            state = "yawning" if mouth >= 0.50 else "drowsy" if closed >= 0.50 else "alert"
            y_true.append({0: "alert", 1: "drowsy", 2: "yawning"}[truth_index])
            y_pred.append(state)

        report = score(y_true, y_pred)
        results.append({
            "key": target["key"],
            "label": target["label"],
            "participant": target["participant"],
            "split": target["split"],
            "date": "",
            "video": str(target["video"]),
            "annotation": str(target["annotation"]),
            "frames_processed": len(rows),
            "frames_scored": report["support"],
            "frames_ignored": len(rows) - report["support"],
            "no_face_frames": no_face,
            "duration_s": 0,
            "accuracy": report["accuracy"],
            "macro_f1": report["macro_f1"],
            "correct_frames": report["correct"],
            "gt_counts": {
                name: sum(1 for value in y_true if value == name)
                for name in ("alert", "drowsy", "yawning")
            },
            "prediction_counts": dict(state_counts),
            "mouth_yawn_frames": state_counts.get("yawning", 0),
            "eye_closed_frames": state_counts.get("drowsy", 0),
            "distraction_frames": distraction_frames,
            "per_class": report["per_class"],
        })
        print(
            f"{target['label']}: state accuracy {report['accuracy']:.4f} | "
            f"macro-F1 {report['macro_f1']:.4f} | "
            f"distraction flag {distraction_frames}/{len(rows)} frames "
            f"(threshold {threshold:.2f})"
        )

    metadata = {
        "checkpoint": str(PROJECT_ROOT / "checkpoints" / "best.pt"),
        "model_name": "mobilenetv4_conv_small.e2400_r224_in1k",
        "class_names": ["alert", "distracted", "drowsy", "yawning"],
        "img_size": 224,
        "crop_margin": 0.35,
        "smooth_window": 0.5,
        "stride": 3,
        "variant": "dual-crop",
        "distraction_variant": "dmd_eye_mouth_late_fusion",
        "distraction_weight_eye": weight_eye,
        "distraction_threshold": threshold,
    }
    csv_path, json_path, png_path = write_outputs(
        results, OUTPUT_DIR, metadata, tag=OUT_TAG
    )
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")
    print(f"PNG: {png_path}")


if __name__ == "__main__":
    main()
