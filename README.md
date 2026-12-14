# Real-time driver monitoring on DMD

Driver monitoring system (DMS) evaluated on the **Driver Monitoring Dataset
(DMD)**. The repository is DMD-only: no external distraction data and no legacy
four-class model.

The system has two parts:

1. **Rule-based EAR/MAR** — MediaPipe Face Landmarker, eye-aspect ratio,
   mouth-aspect ratio, head pose and PERCLOS.
2. **Unified multi-crop CNN** — one frozen MobileNetV4-ConvSmall backbone
   shared by two downstream branches:
   - **Drowsiness / yawning:** `eye_state` and `mouth_yawn` heads over
     eye/mouth crops, followed by the deployed causal real-time decision layer.
   - **Distraction:** gated face/eye/mouth fusion with a learned gate and
     event-balanced training; binary `alert` / `distracted` on DMD events with
     at least one camera-observable frame (mixed events included). The
     finalist is selected on pooled inner drivers only; outer folds are used
     only for evaluation.

The branch heads are packed into merged checkpoints
(`deep-learning-model/checkpoints/unified/fold_{1..5}.pt`) and served through
`UnifiedDriverModel` (`deep-learning-model/src/unified_driver_model.py`). At
inference, face/eye/mouth crops share one backbone pass and the eye/mouth
embeddings are reused by both branches. Outputs are driver state
(`alert` / `drowsy` / `yawning`) and a `distracted` flag.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | EAR/MAR rule engine, threshold tuning, evaluation and live demo |
| `deep-learning-model/` | CNN data preparation, training, inference and benchmarks |
| `deep-learning-model/experiments/whole_frame_multilabel/` | Current V2 / WF-ML experiment, folds, checkpoints and results |
| `deep-learning-model/experiments/annotated_all/` | Out-of-domain diagnostic on an external in-car dataset |
| `deep-learning-model/checkpoints/unified/` | Merged single-backbone checkpoints (`fold_{1..5}.pt`) and `model_card.json` |
| `deep-learning-model/checkpoints/distraction_final/` | Final distraction head checkpoint (source for the merged model) |
| `_archive/distraction_previous/` | Archived previous distraction experiments |
| `models/` | MediaPipe Face Landmarker and YuNet face detector |
| `_archive/final_report_current/distraction_final/` | Final distraction table and confusion matrices |

Current experiment documentation:

- [`deep-learning-model/README.md`](deep-learning-model/README.md)
- [`deep-learning-model/WHOLE_FRAME_MULTILABEL_SPEC.md`](deep-learning-model/WHOLE_FRAME_MULTILABEL_SPEC.md)
- [`deep-learning-model/experiments/whole_frame_multilabel/README.md`](deep-learning-model/experiments/whole_frame_multilabel/README.md)
- [`deep-learning-model/experiments/annotated_all/README.md`](deep-learning-model/experiments/annotated_all/README.md)

## Environments

```powershell
# Rule-based pipeline
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# CNN pipeline
python -m venv venv-dl
.\venv-dl\Scripts\python.exe -m pip install -r deep-learning-model\requirements-dl.txt
```

The DMD archives are not included. Place them under
`deep-learning-model/raw/dmd/dmd/` before building the CNN data.

## Rule-based pipeline

```powershell
# Driver-level 5-fold CV on the same folds/rows/labels as the CNN drowsiness branch
# (builds the native per-frame cache once, then runs the native and 3 fps protocols)
.\venv\Scripts\python.exe src\rule_cv.py

# Head-pose distraction branch on the same 14-driver folds and camera-observable scope
# (extracts the face videos from the archives once, then runs the CV)
.\venv\Scripts\python.exe src\rule_distraction_cv.py

# Tune thresholds on the development videos and evaluate the held-out split
.\venv\Scripts\python.exe src\tune_rule_thresholds.py --run-test

# Score one annotated DMD video
.\venv\Scripts\python.exe src\rule_based_eval.py --preset dmd --no-distraction `
  --annotation "deep-learning-model/raw/dmd/dmd/gB/9/s5/gB_9_s5_2019-03-07T16;31;48+01;00_rgb_ann_drowsiness.json"

# Live demo (pass any DMD or local video)
.\venv\Scripts\python.exe src\main.py --video <video.mp4> --preset dmd
```

## CNN pipeline

Run from `deep-learning-model`.

```powershell
# 1. Build folds, sampled frames, crops and the manifest
..\venv-dl\Scripts\python.exe src\wfml_folds.py
..\venv-dl\Scripts\python.exe src\wfml_prepare.py
..\venv-dl\Scripts\python.exe src\wfml_eye_labels.py
..\venv-dl\Scripts\python.exe src\wfml_validate.py

# 2. Cache frozen features and train the V2 / WF-ML heads
..\venv-dl\Scripts\python.exe src\wfml_features.py
..\venv-dl\Scripts\python.exe src\wfml_train.py
..\venv-dl\Scripts\python.exe src\wfml_baseline.py

# 3. Evaluate, measure latency and build the final report
..\venv-dl\Scripts\python.exe src\wfml_evaluate.py
..\venv-dl\Scripts\python.exe src\wfml_latency.py
..\venv-dl\Scripts\python.exe src\wfml_finalize.py
..\venv-dl\Scripts\python.exe src\wfml_report.py

# 4. Fit the final all-driver distraction head
# (the committed table and matrices are in _archive/final_report_current/distraction_final/)
..\venv-dl\Scripts\python.exe src\build_distraction_aux_labels.py --skip-extract
..\venv-dl\Scripts\python.exe src\train_final_distraction_f6.py

# 5. Pack the V2 drowsiness heads and distraction head into merged checkpoints
..\venv-dl\Scripts\python.exe src\merge_driver_models.py

# 6. Real-time driver-state prediction on a video/image (both branches)
..\venv-dl\Scripts\python.exe src\drowsiness_realtime_predict.py `
  --video <video.mp4> --fold 4

# 7. Regenerate the final report bundle and the full benchmark table
..\venv-dl\Scripts\python.exe src\plot_final_report_bundle.py
..\venv-dl\Scripts\python.exe src\benchmark_dmd_full.py
..\venv-dl\Scripts\python.exe src\plot_dmd_benchmark_tables.py
```

## Evaluation protocol

- **Split:** driver-disjoint 5-fold cross-validation on DMD. All sessions and
  frames of a driver stay in one fold.
- **EAR/MAR baseline:** the rule engine uses the same drowsiness folds, the
  same 3 fps manifest rows/labels and inner-validation-only threshold selection
  as the CNN (`src/rule_cv.py`). Its state is computed on the native 29.76 fps
  stream and sampled at the 3 fps rows, with a direct 3 fps replay as a
  sensitivity check.
- **Drowsiness / yawning:** V2 multi-crop heads with the deployed causal
  decision layer (trailing smoothing, causal expanding per-session z-score,
  30-sample warm-up, inner-validation thresholds).
- **Unified deployment model:** the merged checkpoints reuse the original
  trained heads and thresholds over one shared frozen backbone; reported
  cross-validation numbers are unchanged. The real-time predictor emits both
  drowsiness state and distraction probability/flag from the same backbone pass.
- **Head-pose distraction baseline:** the rule branch uses absolute yaw/pitch
  with a sustained-duration dwell and a no-face fallback (not EAR/MAR). It uses
  the same 14-driver folds, the same camera-observable scope (776/813 events;
  mixed events included) and inner-validation-only threshold selection as the
  CNN (`src/rule_distraction_cv.py`).
- **Distraction:** gated face/eye/mouth fusion with inverse-square-root
  event-duration positive weights. The final event table scores **every event
  with at least one camera-observable frame**: fully unobservable events
  (radio/texting/reach events with no observable cue at all) are excluded, while
  **mixed events that contain an observable cue are included**. The scored
  denominator is 776/813 events (37 fully unobservable events are not scored).
  At the deployable point the CNN has 0.712 mean-of-fold event recall
  (fold SD 0.099) at 0.267 event FA (fold SD 0.092), 5 seeds, and 0.816 frame
  macro-F1 (fold SD 0.031); the frame-optimal point is 0.839 frame macro-F1
  (fold SD 0.015).
  Previous distraction experiments are archived under
  `_archive/distraction_previous/`.
- **Metrics:** accuracy, macro-F1, positive-class precision/recall, FPR, AUC,
  frame-level and event-level detection, latency and memory.
- **Scope:** the thesis claim is DMD performance under a driver-disjoint
  protocol. Cross-camera and cross-dataset generalisation are not claimed. The
  external in-car diagnostic under `experiments/annotated_all/` is a stress
  test, not a deployment claim.

## Notes

- The CNN runs on CPU in this repository because the available GPU is not
  supported by CUDA/ROCm on Windows; training therefore uses cached frozen
  features. On an NVIDIA machine the same scripts select CUDA automatically.
- The rule-based thresholds are camera-specific; the `dmd` preset is tuned for
  the DMD face camera.
- The legacy four-class model and its data, checkpoints, scripts and
  outputs have been removed. The current distraction branch is DMD-only.
