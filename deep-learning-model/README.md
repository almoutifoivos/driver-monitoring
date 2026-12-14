# CNN pipeline (DMD only)

Current CNN system for the DMD frontal face camera. The legacy
four-class model and the old integrated gaze/distraction pipeline have been
removed.

## Current models

One frozen MobileNetV4-ConvSmall backbone is shared by two task branches:

| Branch | Architecture | Views | Training data |
|---|---|---|---|
| Drowsiness / yawning | V2 multi-crop heads: eye-state and mouth-yawn | `eye224`, `mouth224` | DMD drowsiness frames |
| Distraction | F6 gated fusion: three linear view heads + softmax gate, event-balanced weights | `face224`, `eye224`, `mouth224` | DMD distraction frames on the observable target (unobservable-only positives masked; mixed frames included) |
| Rules | EAR/MAR/head pose/PERCLOS | face video | none |

Source checkpoints are the V2 fold heads
(`experiments/whole_frame_multilabel/checkpoints/v2/fold_*/`) and the final
distraction head (`checkpoints/distraction_final/f6_gated_ebsqrt.pt`).
`src/merge_driver_models.py` packs them into merged single-backbone deployment
checkpoints under `checkpoints/unified/` (`fold_1.pt` … `fold_5.pt`) with
`model_card.json`. These merged files store only the trained heads and configs;
the backbone remains the frozen pretrained timm model.

The distraction finalist was selected on pooled unique inner drivers only;
outer test folds are used only for the final evaluation. See
`experiments/whole_frame_multilabel/results/distraction_final/selection.md`.

The unified model is implemented in `src/unified_driver_model.py` and loaded by
`src/drowsiness_realtime_predict.py`. Drowsiness uses trailing 2-sample mean,
causal expanding per-session z-score, 30-sample warm-up and inner-validation
thresholds from
`experiments/whole_frame_multilabel/results/drowsiness_realtime/deploy_config.json`;
distraction uses the F6 gated fusion with trailing 2-sample mean and threshold
`0.592`. The predictor writes both branches' outputs (`state`, `z_*`,
`p_distracted`, `smooth_distracted`, `distracted`) from one shared backbone pass
over the sampled frame.

## Data

- DMD drowsiness: `alert` / `drowsy` / `yawning`, frame-level OpenLABEL.
- DMD gaze/distraction: binary `alert` / `distracted` on `rgb_face` frames. The
  final evaluation scores events with at least one camera-observable frame
  (776/813 events); fully unobservable events are excluded and mixed events
  containing an observable cue are included.
- Sampling: 3 fps, stored short side 720 px.
- Splits: driver-disjoint 5-fold; a driver never appears in both train and
  test. Inner-validation drivers are used for early stopping and thresholds.

Put DMD archives under `raw/dmd/dmd/` before building data. No external distraction data is
used.

## Current documentation

- [`WHOLE_FRAME_MULTILABEL_SPEC.md`](WHOLE_FRAME_MULTILABEL_SPEC.md) — current
  dataset, fold and label specification.
- [`experiments/whole_frame_multilabel/README.md`](experiments/whole_frame_multilabel/README.md)
  — V2 / WF-ML results, ablations and reproduction commands.
- [`experiments/annotated_all/README.md`](experiments/annotated_all/README.md)
  — out-of-domain diagnostic (not a cross-dataset claim).
- [`../_archive/final_report_current/distraction_final/README.md`](../_archive/final_report_current/distraction_final/README.md)
  — final distraction table and confusion matrices.
- [`../_archive/distraction_previous/README.md`](../_archive/distraction_previous/README.md)
  — archived previous distraction experiments.

## Reproduce

Run from `deep-learning-model`:

```powershell
..\venv-dl\Scripts\python.exe src\wfml_folds.py
..\venv-dl\Scripts\python.exe src\wfml_prepare.py
..\venv-dl\Scripts\python.exe src\wfml_eye_labels.py
..\venv-dl\Scripts\python.exe src\wfml_validate.py
..\venv-dl\Scripts\python.exe src\wfml_features.py
..\venv-dl\Scripts\python.exe src\wfml_train.py
..\venv-dl\Scripts\python.exe src\wfml_baseline.py
..\venv-dl\Scripts\python.exe src\wfml_evaluate.py
..\venv-dl\Scripts\python.exe src\wfml_latency.py
..\venv-dl\Scripts\python.exe src\wfml_finalize.py
..\venv-dl\Scripts\python.exe src\wfml_report.py
```

Fit the final distraction head and build the merged unified checkpoints:

```powershell
..\venv-dl\Scripts\python.exe src\build_distraction_aux_labels.py --skip-extract
..\venv-dl\Scripts\python.exe src\train_final_distraction_f6.py
..\venv-dl\Scripts\python.exe src\merge_driver_models.py
```

The committed final table and matrices are in
`../_archive/final_report_current/distraction_final/`. The local builder
`src\build_final_distraction_report.py` expects the archived CV source under
`../_archive/distraction_previous/`.

Real-time driver-state prediction on a video/image (both branches through the
shared backbone):

```powershell
..\venv-dl\Scripts\python.exe src\drowsiness_realtime_predict.py `
  --video <video.mp4> --fold 4
```

## 10 fps sampling profile

The 3 fps baseline is frozen and remains the default. A second, opt-in sampling
profile rescales every time-based decision-layer setting so the same wall-clock
windows are used at 10 Hz (5-frame smoothing, 100-frame warm-up, 150-frame EWMA
half-life). It writes only `*_10fps` artifacts and never touches the baseline.

```powershell
# Option A: stream every 3rd source frame, score frozen heads, cache only probs
..\venv-dl\Scripts\python.exe src\stream_10fps.py --profile 10fps
..\venv-dl\Scripts\python.exe src\drowsiness_realtime_eval.py `
  --profile 10fps --probabilities experiments\whole_frame_multilabel\stream_10fps
..\venv-dl\Scripts\python.exe src\speed_benchmark.py --sample-fps 10 --frames 600 `
  --out-dir ..\outputs\final_report\10fps
..\venv-dl\Scripts\python.exe src\compare_10fps.py
```

Or run the whole chain with `src\run_10fps_pipeline.py` (add `--skip-stream` to
reuse the probability shards). The comparison and acceptance gate are written to
`../outputs/final_report_archive/10fps_comparison.md`.

Profiles are also selectable with `WFML_SAMPLING_PROFILE=10fps` in the
environment. `src/wfml_prepare.py --profile 10fps` is the Option B path: it
re-extracts frames/crops to `frames_10fps`, `crops_10fps` and
`manifest_10fps.csv`.

**Runtime claim.** The supported real-time statement is "10 Hz sampling from a
~30 fps source", not 24/30 fps full-frame processing. The speed benchmark
reports per-sampled-frame p50/p95/p99/max, deadline misses at the 100 ms
(10 Hz) budget, and the 24/30 fps miss rates on this CPU.

**Deployment decision.** Option A (reusing the 3 fps heads at 10 fps) preserves
frame-level macro-F1/FPR and runs with 0% 100 ms deadline misses, but loses
~5-8 points of drowsy/yawn event recall. The pre-declared acceptance gate
therefore failed, so the deployed operating point remains **3 fps**. The 10 fps
profile is kept as a reproducible drowsiness transfer study; retrain the heads
on 10 fps features (Option B) before switching. The old distraction 10 fps
transfer study is archived.

Regenerate the final report:

```powershell
..\venv-dl\Scripts\python.exe src\plot_final_report_bundle.py
..\venv-dl\Scripts\python.exe src\benchmark_dmd_full.py
..\venv-dl\Scripts\python.exe src\plot_dmd_benchmark_tables.py
```

## Scope

The thesis claim is DMD performance under a driver-disjoint protocol.
Cross-camera and cross-dataset generalisation are not claimed. The external
in-car diagnostic under `experiments/annotated_all/` is a stress test only.
