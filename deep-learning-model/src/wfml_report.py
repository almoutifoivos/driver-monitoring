"""Generate the WF-ML experiment README from the result files."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

from wfml_config import (
    EXPERIMENT_ROOT,
    FOLDS_PATH,
    SUMMARY_PATH,
    RESULTS_DIR,
)

ARM_NAMES = {
    "wfml": "WF-ML whole-frame 448",
    "face": "face-crop 224 (shared)",
    "face_aux": "face-crop 224 + aux heads",
    "driver": "driver-square 448 (ablation)",
    "whole_aux": "whole-frame 448 + aux heads",
    "v2": "V2 four-head eye/mouth",
}


def fmt(value, digits: int = 3) -> str:
    if value in ("", None):
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:
        return ""
    return f"{number:.{digits}f}"


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path, default=None):
    if not path.is_file():
        return default if default is not None else {}
    return json.loads(path.read_text(encoding="utf-8"))


def table(headers: Sequence[str], rows: Iterable[Sequence]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def main() -> None:
    summary = read_json(SUMMARY_PATH, {})
    folds = read_json(FOLDS_PATH, {})
    metrics = read_json(RESULTS_DIR / "metrics.json", {})
    events = read_json(RESULTS_DIR / "event_metrics.json", {})
    latency = read_json(RESULTS_DIR / "latency.json", {})
    wfml_training = read_json(RESULTS_DIR / "training_wfml.json", {})
    v2_training = read_json(RESULTS_DIR / "training_v2.json", {})
    reference = read_json(RESULTS_DIR / "reference_existing_checkpoints.json", {})
    temporal = read_json(RESULTS_DIR / "temporal_sensitivity.json", {})
    per_fold = read_csv(RESULTS_DIR / "per_fold.csv")
    per_driver = read_csv(RESULTS_DIR / "per_driver.csv")
    paired_summary = read_csv(RESULTS_DIR / "paired_summary.csv")

    counts = summary.get("counts", {})
    lines: list[str] = []
    lines.append("# WF-ML: whole-frame multi-label driver-state model")
    lines.append("")
    lines.append("Driver-level 5-fold comparison against the current V2 eye/mouth pipeline.")
    lines.append("")
    lines.append("> V2 was re-trained inside each fold with the same frames, labels and "
                 "driver split as WF-ML. The V2 `eye_state` head uses the inner-selected "
                 "X1 recipe (no class weights, 1x distraction/gaze awake negatives from "
                 "training drivers only, early stopping on inner drowsy AP, dropout 0.1); "
                 "the `mouth_yawn` and distraction heads and recipes are unchanged.")
    lines.append("")

    lines.append("## 1. Data")
    lines.append("")
    lines.append(f"- Manifest rows: **{summary.get('rows', '?')}**")
    lines.append(f"- Sessions: **{summary.get('sessions', '?')}** | "
                 f"drivers: **{summary.get('drivers', '?')}**")
    lines.append(f"- Sampling: {summary.get('sampling_fps', '?')} fps; stored short side "
                 f"{summary.get('stored_short_side', '?')} px")
    lines.append(f"- Primary frame set: V2-valid frames (face + eye/mouth crops) = "
                 f"**{counts.get('v2_valid', {}).get('positive', '?')}**")
    lines.append("")
    data_rows = []
    for label, mask in (
        ("drowsy", "m_drowsy"),
        ("yawning", "m_yawning"),
        ("yawning (loose)", "m_yawning_loose"),
        ("distracted", "m_distracted"),
    ):
        key = f"y_{label.split(' ')[0]}__{mask}"
        data_rows.append((label, counts.get(key, {}).get("positive", "?"),
                          counts.get(key, {}).get("rows", "?")))
    lines.append(table(("label", "positives", "valid rows"), data_rows))
    lines.append("")

    lines.append("## 2. Driver folds")
    lines.append("")
    fold_rows = []
    for fold, info in folds.get("folds", {}).items():
        validation = folds.get("validation", {}).get(fold, {})
        fold_rows.append((
            fold,
            ", ".join(info.get("test_drivers", [])),
            ", ".join(info.get("inner_val_drivers", [])),
            validation.get("sessions", ""),
            ", ".join(validation.get("glasses_test_drivers", [])) or "-",
        ))
    lines.append(table(("fold", "outer test drivers", "inner val drivers",
                        "test sessions", "glasses"), fold_rows))
    lines.append("")
    lines.append("All sessions and frames of a driver stay in one fold. Inner-validation "
                 "drivers are used for early stopping and threshold selection only.")
    lines.append("")

    per_fold_summary = summary.get("per_fold", {})
    if per_fold_summary:
        lines.append("### Per-fold label counts")
        lines.append("")
        count_rows = []
        for fold in sorted(per_fold_summary, key=int):
            values = per_fold_summary[fold]
            count_rows.append((
                fold,
                ", ".join(folds.get("folds", {}).get(fold, {}).get("test_drivers", [])),
                values.get("rows", ""),
                values.get("v2_valid", ""),
                values.get("y_drowsy__m_drowsy", 0),
                values.get("y_yawning__m_yawning", 0),
                values.get("y_yawning__m_yawning_loose", 0),
                values.get("y_distracted__m_distracted", 0),
            ))
        lines.append(table((
            "fold", "test drivers", "rows", "v2-valid", "drowsy", "yawn",
            "yawn loose", "distracted",
        ), count_rows))
        lines.append("")

    lines.append("## 3. Model and training recipe")
    lines.append("")
    lines.append("- Primary: full `rgb_face` frame, aspect-preserving letterbox to **448x448**, "
                 "no face detector.")
    lines.append("- Backbone: MobileNetV4-ConvSmall, ImageNet-1k, frozen in Phase 1.")
    lines.append("- Head: dropout 0.2 + linear layer with three independent sigmoids.")
    lines.append("- Loss: masked BCE-with-logits; per-label `pos_weight` from the training "
                 "fold only, clipped to [1, 20].")
    lines.append("- Optimizer: AdamW, head LR 1e-3, weight decay 1e-4, cosine schedule, "
                 "1 epoch warmup, 30 epochs, early stopping on inner-val mean average precision.")
    lines.append("- Thresholds: per-label F1 on inner validation; 0.5 s moving average for "
                 "the derived state.")
    lines.append("- V2 eye-state head (inner-selected X1): dropout 0.1, cross-entropy with "
                 "label smoothing 0.1 and no class weights, plus 1x distraction/gaze awake "
                 "frames from the training drivers as open-eye negatives (seed 123) and 5 "
                 "landmark-derived EAR/MAR auxiliary features (normalised with training-fold "
                 "statistics); early stopping on inner-validation drowsy AP. Yawning and "
                 "distraction heads use the original recipe.")
    lines.append("- Real-time drowsiness decision (`raw_drowsy_z_yawning_f1_fpr05`): trailing "
                 "0.5 s smoothed raw drowsy probability with an inner-validation F1/FPR<=0.05 "
                 "threshold; yawning keeps causal expanding z + F1/FPR<=0.05.")
    lines.append("")

    lines.append("## 4. Results")
    lines.append("")
    result_rows = []
    for arm, arm_metrics in metrics.items():
        state = arm_metrics.get("state_strict", {}).get("pooled", {})
        distraction = arm_metrics.get("distraction", {}).get("pooled", {})
        drowsy = arm_metrics.get("label_drowsy", {}).get("pooled", {})
        yawn = arm_metrics.get("label_yawning", {}).get("pooled", {})
        distracted = arm_metrics.get("label_distracted", {}).get("pooled", {})
        result_rows.append((
            ARM_NAMES.get(arm, arm),
            fmt(state.get("accuracy")),
            fmt(state.get("macro_f1")),
            fmt(distraction.get("accuracy")),
            fmt(distraction.get("macro_f1")),
            fmt(distraction.get("mcc")),
            fmt(drowsy.get("f1")),
            fmt(drowsy.get("average_precision")),
            fmt(yawn.get("f1")),
            fmt(yawn.get("average_precision")),
            fmt(distracted.get("f1")),
            fmt(distracted.get("average_precision")),
        ))
    lines.append(table((
        "arm", "state acc", "state macro-F1", "distract acc", "distract macro-F1",
        "distract MCC", "drowsy F1", "drowsy AP", "yawn F1", "yawn AP",
        "distracted F1", "distracted AP",
    ), result_rows))
    lines.append("")
    lines.append("State metrics are on drowsiness test frames; distraction metrics are on "
                 "distraction/gaze test frames. `yawn` uses the strict MAR-filtered label.")
    lines.append("")

    if any("fixed_threshold" in arm_metrics for arm_metrics in metrics.values()):
        lines.append("### Fixed-0.5 threshold sensitivity")
        lines.append("")
        fixed_rows = []
        for arm, arm_metrics in metrics.items():
            fixed = arm_metrics.get("fixed_threshold", {})
            if not fixed:
                continue
            fixed_rows.append((
                ARM_NAMES.get(arm, arm),
                fmt(fixed.get("state", {}).get("macro_f1")),
                fmt(fixed.get("state_loose", {}).get("macro_f1")),
                fmt(fixed.get("distracted", {}).get("f1")),
                fmt(fixed.get("drowsy", {}).get("f1")),
                fmt(fixed.get("yawning", {}).get("f1")),
            ))
        lines.append(table((
            "arm", "state macro-F1", "state loose macro-F1",
            "distracted F1", "drowsy F1", "yawn F1",
        ), fixed_rows))
        lines.append("")
        lines.append("The primary table above uses inner-validation-tuned thresholds. "
                     "This secondary table applies a fixed 0.5 threshold to every label, "
                     "which is a sensitivity check on threshold transfer from the small "
                     "two-driver inner split.")
        lines.append("")

    loose_rows = []
    for arm, arm_metrics in metrics.items():
        strict = arm_metrics.get("state_strict", {}).get("pooled", {})
        loose = arm_metrics.get("state_loose", {}).get("pooled", {})
        strict_yawn = arm_metrics.get("label_yawning", {})
        loose_yawn = arm_metrics.get("label_yawning_loose", {})
        loose_rows.append((
            ARM_NAMES.get(arm, arm),
            fmt(strict.get("macro_f1")),
            fmt(loose.get("macro_f1")),
            fmt(strict_yawn.get("pooled", {}).get("f1")),
            fmt(strict_yawn.get("average_precision")),
            fmt(loose_yawn.get("pooled", {}).get("f1")),
            fmt(loose_yawn.get("average_precision")),
        ))
    if loose_rows:
        lines.append("### Loose-yawn sensitivity")
        lines.append("")
        lines.append(table((
            "arm", "state macro-F1 strict", "state macro-F1 loose",
            "yawn F1 strict", "yawn AP strict", "yawn F1 loose", "yawn AP loose",
        ), loose_rows))
        lines.append("")
        lines.append("The strict label applies the V2 MAR filter. The loose label keeps "
                     "every annotated yawn frame, including those the MAR filter removes.")
        lines.append("")

    if temporal:
        lines.append("### Temporal smoothing sensitivity")
        lines.append("")
        temporal_rows = []
        for arm in ARM_NAMES:
            payload = temporal.get(arm, {})
            if not payload:
                continue
            first = payload.get("1", {})
            second = payload.get("2", {})
            fifth = payload.get("5", {})
            temporal_rows.append((
                ARM_NAMES.get(arm, arm),
                fmt(first.get("state_macro_f1")),
                fmt(second.get("state_macro_f1")),
                fmt(fifth.get("state_macro_f1")),
                f"{first.get('drowsy_detected', '')}/{first.get('drowsy_events', '')}",
                f"{first.get('yawn_detected', '')}/{first.get('yawn_events', '')}",
            ))
        lines.append(table((
            "arm", "state F1 w1", "state F1 w2", "state F1 w5",
            "drowsy events w1", "yawn events w1",
        ), temporal_rows))
        lines.append("")
        lines.append("Window 2 is the primary 0.5 s moving average at 3 fps. "
                     "Shorter windows slightly increase event recall; longer windows reduce "
                     "it. Temporal smoothing is not the source of the state gap.")
        lines.append("")

    if per_fold:
        lines.append("### Per-fold")
        lines.append("")
        fold_rows = []
        for row in per_fold:
            fold_rows.append((
                ARM_NAMES.get(row["arm"], row["arm"]), row["fold"], row["drivers"],
                fmt(row.get("state_macro_f1")), fmt(row.get("distraction_macro_f1")),
                fmt(row.get("drowsy_f1")), fmt(row.get("yawning_f1")),
                fmt(row.get("distracted_f1")),
            ))
        lines.append(table((
            "arm", "fold", "drivers", "state F1", "distract F1",
            "drowsy F1", "yawn F1", "distracted F1",
        ), fold_rows))
        lines.append("")

    if per_driver:
        lines.append("### Per-driver")
        lines.append("")
        driver_rows = []
        for row in per_driver:
            driver_rows.append((
                ARM_NAMES.get(row["arm"], row["arm"]), row["driver"], row["rows"],
                fmt(row.get("state_macro_f1")), fmt(row.get("distraction_macro_f1")),
                fmt(row.get("drowsy_f1")), fmt(row.get("yawning_f1")),
                fmt(row.get("distracted_f1")),
            ))
        lines.append(table((
            "arm", "driver", "rows", "state F1", "distract F1",
            "drowsy F1", "yawn F1", "distracted F1",
        ), driver_rows))
        lines.append("")
        lines.append("`gE_29` is the glasses case in the drowsiness test set; "
                     "`gB_9` is the other held-out drowsiness driver.")
        lines.append("")

    if paired_summary:
        lines.append("## 5. Paired comparison against V2")
        lines.append("")
        paired_rows = []
        for row in paired_summary:
            if row["metric"] not in (
                "state_macro_f1", "distraction_macro_f1",
                "drowsy_f1", "yawning_f1", "distracted_f1",
            ):
                continue
            paired_rows.append((
                ARM_NAMES.get(row["arm"], row["arm"]), row["level"], row["metric"],
                row["n"], fmt(row["mean_delta"]), fmt(row["std_delta"]),
                row["wins"], row["losses"], row["ties"],
            ))
        lines.append(table((
            "arm", "level", "metric", "n", "mean delta", "std delta",
            "wins", "losses", "ties",
        ), paired_rows))
        lines.append("")
        lines.append("Positive delta means the arm beat V2 on the same fold/driver.")
        lines.append("")

    if "wfml" in metrics and "v2" in metrics:
        lines.append("## 5b. What this answers")
        lines.append("")
        wfml_state = metrics["wfml"].get("state_strict", {}).get("pooled", {})
        v2_state = metrics["v2"].get("state_strict", {}).get("pooled", {})
        wfml_drowsy = metrics["wfml"].get("label_drowsy", {})
        v2_drowsy = metrics["v2"].get("label_drowsy", {})
        wfml_yawn = metrics["wfml"].get("label_yawning", {})
        v2_yawn = metrics["v2"].get("label_yawning", {})
        wfml_dist = metrics["wfml"].get("distraction", {}).get("pooled", {})
        v2_dist = metrics["v2"].get("distraction", {}).get("pooled", {})
        face_dist = metrics.get("face", {}).get("distraction", {}).get("pooled", {})
        driver_dist = metrics.get("driver", {}).get("distraction", {}).get("pooled", {})
        face_aux_state = metrics.get("face_aux", {}).get("state_strict", {}).get("pooled", {})
        face_aux_drowsy = metrics.get("face_aux", {}).get("label_drowsy", {})
        face_aux_yawn = metrics.get("face_aux", {}).get("label_yawning", {})
        face_aux_dist = metrics.get("face_aux", {}).get("distraction", {}).get("pooled", {})

        lines.append(
            f"- **Drowsiness/yawn:** the whole-frame model does **not** match the "
            f"multi-crop V2. State macro-F1 {fmt(wfml_state.get('macro_f1'))} vs "
            f"{fmt(v2_state.get('macro_f1'))}; drowsy AP "
            f"{fmt(wfml_drowsy.get('average_precision'))} vs "
            f"{fmt(v2_drowsy.get('average_precision'))}; yawn AP "
            f"{fmt(wfml_yawn.get('average_precision'))} vs "
            f"{fmt(v2_yawn.get('average_precision'))}."
        )
        lines.append(
            f"- **Distraction:** the shared multi-label architecture helps. "
            f"Distraction macro-F1: whole-frame {fmt(wfml_dist.get('macro_f1'))}, "
            f"face-crop {fmt(face_dist.get('macro_f1'))}, driver-square "
            f"{fmt(driver_dist.get('macro_f1'))}, V2 {fmt(v2_dist.get('macro_f1'))}. "
            f"MCC: whole-frame {fmt(wfml_dist.get('mcc'))}, face-crop "
            f"{fmt(face_dist.get('mcc'))}, V2 {fmt(v2_dist.get('mcc'))}."
        )
        lines.append(
            "- **Where the distraction gain comes from:** the face-crop control is "
            "better than the literal whole frame, so the gain is mainly the shared "
            "backbone/multi-label head, not extra whole-frame context."
        )
        if face_aux_state:
            lines.append(
                f"- **Auxiliary-head check:** adding task-specific eye/mouth/distraction "
                f"heads to the face-crop backbone raised state macro-F1 from "
                f"{fmt(metrics['face']['state_strict']['pooled'].get('macro_f1'))} to "
                f"{fmt(face_aux_state.get('macro_f1'))}, but drowsy AP stayed at "
                f"{fmt(face_aux_drowsy.get('average_precision'))} and yawn AP at "
                f"{fmt(face_aux_yawn.get('average_precision'))} (V2: "
                f"{fmt(v2_drowsy.get('average_precision'))} / "
                f"{fmt(v2_yawn.get('average_precision'))}). The head architecture is "
                f"not the bottleneck. See `results/results_aux_summary.png`."
            )
        lines.append(
            "- **Implication:** task-specific eye/mouth crops remain justified for "
            "drowsiness/yawn. A shared backbone with a multi-label distraction output is "
            "a promising replacement for the current distraction branch."
        )
        lines.append("")

    if events:
        lines.append("## 6. Event-level results")
        lines.append("")
        event_rows = []
        for arm, event in events.items():
            drowsy = event.get("drowsy", {})
            yawn = event.get("yawning", {})
            event_rows.append((
                ARM_NAMES.get(arm, arm),
                drowsy.get("events", ""), drowsy.get("detected", ""),
                drowsy.get("before_end", ""), drowsy.get("within_1s", ""),
                fmt(drowsy.get("median_lag"), 2), fmt(drowsy.get("median_recovery"), 2),
                yawn.get("events", ""), yawn.get("detected", ""),
                fmt(yawn.get("median_lag"), 2),
            ))
        lines.append(table((
            "arm", "drowsy events", "detected", "before end", "within 1 s",
            "median lag s", "median recovery s", "yawn events", "yawn detected",
            "yawn median lag s",
        ), event_rows))
        lines.append("")

    if latency:
        lines.append("## 7. Latency")
        lines.append("")
        hardware = latency.get("hardware", {})
        lines.append(f"Hardware: `{hardware.get('processor', '?')}` | "
                     f"torch {hardware.get('torch', '?')} | "
                     f"threads {hardware.get('torch_threads', '?')} | "
                     f"device {hardware.get('device_description', '?')}")
        lines.append("")
        latency_rows = []
        for pipeline in ("wfml", "v2"):
            payload = latency.get(pipeline, {})
            for stride in ("stride1", "stride3"):
                info = payload.get(stride, {})
                if not info:
                    continue
                latency_rows.append((
                    pipeline.upper() if pipeline == "v2" else "WF-ML",
                    stride, fmt(info.get("total_ms_p50"), 1),
                    fmt(info.get("total_ms_p95"), 1),
                    fmt(info.get("processed_fps"), 1),
                    fmt(info.get("video_fps"), 1),
                ))
        lines.append(table((
            "pipeline", "stride", "p50 ms", "p95 ms", "processed FPS", "video FPS",
        ), latency_rows))
        lines.append("")
        lines.append("V2 latency includes face detection and eye/mouth cropping. "
                     "WF-ML latency has no face detector. Video decode is excluded "
                     "from the per-frame number.")
        lines.append("")

    lines.append("## 8. Thresholds")
    lines.append("")
    for name, payload in (("WF-ML", wfml_training), ("V2", v2_training)):
        if not payload:
            continue
        means = payload.get("thresholds_mean", {})
        stds = payload.get("thresholds_std", {})
        lines.append(f"**{name}**: " + ", ".join(
            f"{key}={fmt(means.get(key))} ± {fmt(stds.get(key))}"
            for key in means
        ))
    lines.append("")
    lines.append("Thresholds were tuned only on inner-validation drivers. "
                 "The outer test drivers were never used for early stopping or threshold "
                 "selection.")
    lines.append("")

    if reference:
        lines.append("## 8b. Frozen current-checkpoint reference (gB_9 / gE_29)")
        lines.append("")
        reference_state = reference.get("state", {}).get("pooled", {})
        reference_dist = reference.get("distraction", {})
        reference_drowsy = reference.get("drowsy", {}).get("pooled", {})
        reference_yawn = reference.get("yawning", {}).get("pooled", {})
        reference_distracted = reference.get("distracted", {}).get("pooled", {})
        lines.append(table((
            "metric", "value",
        ), [
            ("state accuracy", fmt(reference_state.get("accuracy"))),
            ("state macro-F1", fmt(reference_state.get("macro_f1"))),
            ("distraction accuracy", fmt(reference_dist.get("accuracy"))),
            ("distraction macro-F1", fmt(reference_dist.get("macro_f1"))),
            ("drowsy F1", fmt(reference_drowsy.get("f1"))),
            ("yawning F1", fmt(reference_yawn.get("f1"))),
            ("distracted F1", fmt(reference_distracted.get("f1"))),
        ]))
        lines.append("")
        lines.append("This is the **existing frozen V2 checkpoint** scored on the same sampled "
                     "frames for `gB_9` and `gE_29`. Those two drivers are clean for the old "
                     "participant split. It is a reference only; the paired comparison above "
                     "uses the V2 recipe retrained inside each fold.")
        lines.append("")

    lines.append("## 9. Limitations")
    lines.append("")
    lines.append("- 14 drivers gives 2-3 outer-test drivers per fold; report per-driver "
                 "results, not only the mean.")
    lines.append("- The primary run uses the MAR-filtered yawn label to stay consistent "
                 "with V2. The unfiltered `yawning_loose` analysis is reported separately.")
    lines.append("- The face camera cannot see hands, phone or full body posture; the "
                 "distraction result is a face-camera result, not a body-view result.")
    lines.append("- Whole-frame models can learn cabin/background shortcuts. Driver-level "
                 "folds prevent identity leakage in evaluation but not all shortcuts.")
    lines.append("- Phase 1 is a frozen-backbone linear probe. Fine-tuning is a separate "
                 "phase.")
    lines.append("- The final `checkpoints/wfml_final/best.pt` is fit on all 14 drivers for "
                 "deployment; the CV estimate is the reported one.")
    lines.append("")

    lines.append("## 10. Reproduce")
    lines.append("")
    lines.append("```powershell")
    lines.append("cd deep-learning-model")
    lines.append("..\\venv-dl\\Scripts\\python.exe src\\wfml_folds.py")
    lines.append("..\\venv-dl\\Scripts\\python.exe src\\wfml_prepare.py")
    lines.append("..\\venv-dl\\Scripts\\python.exe src\\wfml_eye_labels.py")
    lines.append("..\\venv-dl\\Scripts\\python.exe src\\wfml_validate.py")
    lines.append("..\\venv-dl\\Scripts\\python.exe src\\wfml_features.py")
    lines.append("..\\venv-dl\\Scripts\\python.exe src\\wfml_train.py")
    lines.append("..\\venv-dl\\Scripts\\python.exe src\\wfml_baseline.py")
    lines.append("..\\venv-dl\\Scripts\\python.exe src\\wfml_evaluate.py")
    lines.append("..\\venv-dl\\Scripts\\python.exe src\\wfml_latency.py")
    lines.append("..\\venv-dl\\Scripts\\python.exe src\\wfml_finalize.py")
    lines.append("..\\venv-dl\\Scripts\\python.exe src\\wfml_report.py")
    lines.append("```")
    lines.append("")

    output_path = EXPERIMENT_ROOT / "README.md"
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"README -> {output_path}")


if __name__ == "__main__":
    main()
