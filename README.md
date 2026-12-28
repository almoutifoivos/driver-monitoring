# Real-time driver monitoring on DMD

Driver monitoring system (DMS) evaluated on the **Driver Monitoring Dataset
(DMD)**. Everything trained here uses DMD only; the CNN backbone is a frozen
pretrained model. Three other datasets are used only
to test the CNN (see [External tests](#external-tests-cnn-only)).

To install the systems, run them on a video, run the tests or reproduce the
results, start with [`HOW_TO_RUN.md`](HOW_TO_RUN.md).

There are three systems, which share the same folds and alarm rule:

1. **Rule-based EAR/MAR** — MediaPipe Face Landmarker signals. Drowsy and yawning
   come from two logistic models on causal eye-aspect ratio, mouth-aspect ratio and
   PERCLOS features; distraction comes from head-pose thresholds or a lost face.
2. **Unified multi-crop CNN** — one frozen MobileNetV4-ConvSmall backbone
   shared by two downstream branches:
   - **Drowsiness / yawning:** `eye_state` and `mouth_yawn` heads over
     eye/mouth crops, followed by the deployed causal real-time decision layer.
     The `eye_state` head uses the inner-validation-selected X1 recipe (no class
     weights, 1× training-fold distraction/gaze awake negatives, early stopping
     on inner drowsy AP, dropout 0.1) and sees only the eye crop: no EAR/MAR
     value is an input to the CNN; drowsiness uses the raw smoothed
     probability above 1.05x its inner F1/FPR≤0.05 cutoff and a causal EWMA z≥0.75 gate, while yawning keeps
     the causal expanding per-session z-score. The `mouth_yawn` and distraction
     heads are unchanged.
   - **Distraction:** gated face/eye/mouth fusion with a learned gate and
     event-balanced training; binary `alert` / `distracted` on DMD events in
     776 of 813 events: fully visible (307) and mixed (469) events count, the
     37 fully undetectable ones do not. The finalist is selected on pooled
     inner drivers only; outer folds are used only for evaluation.
3. **Hybrid** — combines the probabilities of the other two systems (described
   below).

The CNN branch heads are packed into merged checkpoints
(`deep-learning-model/checkpoints/unified/fold_{1..5}.pt`) and served through
`UnifiedDriverModel` (`deep-learning-model/src/unified_driver_model.py`). At
inference, face/eye/mouth crops share one backbone pass and the eye/mouth
embeddings are reused by both branches. Outputs are driver state
(`alert` / `drowsy` / `yawning`) and a `distracted` flag.

**Reliability-gated hybrid (RGH):** the CNN and the causal geometric rule
stream are treated as two calibrated experts per binary head (`drowsy`,
`yawning`, `distracted`). For each outer fold and head, an L2-logistic rule
expert is fitted on causal native-rate features (EAR/MAR/PERCLOS/closure/yawn
timing for drowsy and yawning, yaw/pitch/dwell/velocity for distraction, including a causal
per-session pose calibration phase with robust warm-up location/scale and
empirical rank features), the CNN scores are Platt
calibrated on nested driver-disjoint cross-fitted training scores, and a
weight `g` sets the trust between the experts. For drowsy and yawning a logistic
reliability gate learns `g` per sample; for distraction it is one value per fold:

```text
logit(p_final) = g * logit(p_cnn) + (1 - g) * logit(p_rule) + b_final
```

When the rule expert is invalid (missing landmarks/geometry), the gate is
forced to 100% CNN (`g = 1`). A causal temporal decoder (trailing smoothing,
hysteresis and minimum sustained run) turns `p_final` into final alarms and
the existing drowsiness precedence (`yawning > drowsy > alert`). All experts,
calibrations, gate hyperparameters, decoder parameters and ablations are fitted
or selected on training and inner-validation drivers only (`src/rgh_select.py`)
and frozen in `deep-learning-model/experiments/hybrid/config.json`; outer
folds are opened only once for the final evaluation (`src/rgh_eval.py`).
The previous hard-override hybrid and earlier RGH versions are summarised in
`TRIED_APPROACHES.md`.

The current frozen model (`rgh_live`) is the CNN plus the EAR/MAR system. The drowsy
and yawning rule experts are those of the EAR/MAR system. The distraction rule
expert uses head pose only, like that system's distraction branch: yaw and pitch
over time, the head-turn cue and a lost face, with no mouth, eye or gaze input. The
CNN keeps its face, eye and mouth crops.

- **Drowsy and yawning:** a logistic reliability gate, log-odds fusion and a causal
  temporal decoder whose operating point is selected on inner validation by
  event-level F1 (frame macro-F1 tie-break).
- **Distraction:** one fixed CNN weight per fold instead of the gate (0.55 to 0.70;
  the CNN decides alone without a valid head pose). The decoder is the one that finds
  the most events with no more false alarms than the CNN at the fixed threshold 0.59.
  The reported CNN has its own threshold per fold (0.59 to 0.63) and raises fewer
  false alarms than this limit, so the hybrid may exceed the reported CNN's rate.
  Both are fitted on all non-test drivers of the fold. With only two inner drivers, the earlier event-F1
  threshold ranged from 0.40 to 0.80 between folds.

This model was frozen although two inner checks failed: distraction event F1 and
distraction event false alarms, whose limits come from an earlier version with
mouth, eye and gaze inputs. The values and the reason are recorded in
`deep-learning-model/experiments/hybrid/selection.md` and `config.json`. Feature
ablations are reported for comparison only. Earlier versions are summarised in
`TRIED_APPROACHES.md`. Outer DMD was already inspected in earlier development, so
external confirmation is desirable.

## Repository layout

| Path | Contents |
|---|---|
| `HOW_TO_RUN.md` | Install, run, test and reproduce the results |
| `src/` | EAR/MAR rule engine, threshold tuning, evaluation and live demo; hybrid (RGH) training and evaluation |
| `hybrid/` | Dependency-free causal rule/CNN feature extractors, RGH calibration/gate/fusion/decoder math and config loader shared by live inference and replay |
| `deep-learning-model/` | CNN data preparation, training, inference and benchmarks |
| `deep-learning-model/experiments/whole_frame_multilabel/` | Current V2 / WF-ML experiment, folds, checkpoints and results |
| `deep-learning-model/experiments/rule_based_cv/` | Rule-based results and frozen settings per fold |
| `deep-learning-model/experiments/hybrid/` | Hybrid selection, frozen settings and evaluation |
| `deep-learning-model/experiments/annotated_all/`, `yawdd_external/`, `sust_external/` | Tests of the CNN on other datasets |
| `deep-learning-model/checkpoints/unified/` | Merged single-backbone checkpoints (`fold_{1..5}.pt`) and `model_card.json` |
| `deep-learning-model/checkpoints/distraction_folds/` | One distraction head per fold, trained without that fold's test drivers (source for the merged model) |
| `deep-learning-model/checkpoints/distraction_final/` | Distraction head trained on all 14 drivers; not used by the live system |
| `TRIED_APPROACHES.md` | Approaches already tried, with results, so they are not explored again |
| `models/` | MediaPipe Face Landmarker and YuNet face detector; the hand landmarker is used only by a diagnostic script |
| `tests/` | Unit tests, including live against offline checks |
| `thesis/` | Drafts of the thesis text (Greek) |
| `outputs/final_report/realtime/` | Figures of the main, real-time results (PNG only) |
| `outputs/final_report/offline/` | Figures of the supporting offline results (PNG only) |
| `outputs/final_report/graphs/` | Bar graphs of the three systems, `live/` and `offline/` (PNG only) |
| `deep-learning-model/experiments/whole_frame_multilabel/results/report_tables/` | The offline report tables as md and csv |

Current experiment documentation:

- [`deep-learning-model/README.md`](deep-learning-model/README.md)
- [`deep-learning-model/experiments/whole_frame_multilabel/README.md`](deep-learning-model/experiments/whole_frame_multilabel/README.md)
- [`deep-learning-model/experiments/annotated_all/README.md`](deep-learning-model/experiments/annotated_all/README.md)
- [`deep-learning-model/experiments/yawdd_external/README.md`](deep-learning-model/experiments/yawdd_external/README.md)
- [`deep-learning-model/experiments/sust_external/README.md`](deep-learning-model/experiments/sust_external/README.md)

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

# Final distraction rule of the EAR/MAR system: head pose only, thresholds per fold
.\venv\Scripts\python.exe src\rule_head_pose.py

# Tune thresholds on the development videos and evaluate the held-out split
.\venv\Scripts\python.exe src\tune_rule_thresholds.py --run-test

# Score one annotated DMD video
.\venv\Scripts\python.exe src\rule_based_eval.py --preset dmd --no-distraction `
  --annotation "deep-learning-model/raw/dmd/dmd/gB/9/s5/gB_9_s5_2019-03-07T16;31;48+01;00_rgb_ann_drowsiness.json"

# Live demo (pass any DMD or local video)
.\venv\Scripts\python.exe src\main.py --video <video.mp4>

# Same demo with the older plain-threshold rules
.\venv\Scripts\python.exe src\main.py --video <video.mp4> --preset dmd

# Drowsy/yawning models of the EAR/MAR system, with feature and gaze ablations
.\venv\Scripts\python.exe src\rule_feature_eval.py
```

## Hybrid (RGH) pipeline

Rule thresholds stay frozen from the existing inner-validation rule selections.
RGH experts, gates, calibrations, temporal decoders and ablations are fitted
on training-driver nested cross-fitted rows and inner-validation drivers only;
`--apply` freezes the selected RGH models into
`deep-learning-model/experiments/hybrid/config.json` only if the pre-declared
inner success criteria pass, or if a reason is given with
`--accept-failed-checks`, as for the current model. Outer folds are never read by
selection.

```powershell
# 1. Build the causal native-rate rule feature store (rule-based env)
.\venv\Scripts\python.exe src\rgh_build_features.py

# 2. Nested driver-disjoint cross-fit of the frozen-backbone CNN heads (deep-learning env)
.\venv-dl\Scripts\python.exe deep-learning-model\src\rgh_crossfit.py

# (If rebuilding the current-decoder CNN inner baseline rows as well)
.\venv-dl\Scripts\python.exe deep-learning-model\src\hybrid_inner_drowsiness.py

# 3. Inner-only RGH training, gate selection and ablations; inspect selection.md first
.\venv\Scripts\python.exe src\rgh_select.py
.\venv\Scripts\python.exe src\rgh_select.py --apply
# The current model fails two checks, so it needs --accept-failed-checks "<reason>"

# 4. Frozen outer evaluation once (all systems, ablations, gate diagnostics, audit)
.\venv\Scripts\python.exe src\rgh_eval.py

# 5. Unit tests (feature causality, monitor parity, masking, calibration, decoder)
.\venv-dl\Scripts\python.exe -m unittest discover -s tests -v

# 6. Optional final all-driver deployment fit (after outer evaluation; not a held-out estimate)
.\venv\Scripts\python.exe src\rgh_deploy.py --fold 4

# Live RGH inference: CNN at 3 fps, rule features on every native frame.
# A DMD video uses the fold that held its driver out, any other video fold 4.
# (for the deployment fit, add --fold 4 and
# --rule-config deep-learning-model/experiments/hybrid/deploy_config.json)
.\venv-dl\Scripts\python.exe deep-learning-model\src\hybrid_realtime.py `
  --video <video.mp4> `
  --output outputs/hybrid_demo.mp4 --rule-log outputs/hybrid_demo_rules.csv
```

RGH inputs/outputs are under `deep-learning-model/experiments/hybrid/`:
`rgh/features/` (causal rule features and nested cross-fit CNN scores),
`selection.md` / `selection.json` (inner criteria, gate diagnostics, ablation
table), `config.json` (frozen per-fold rule experts, CNN calibration,
reliability gates, fusion calibration and temporal decoders), and `eval/`
(`summary.md`, per-fold/pooled metrics for CNN-only, rule-only, the final and
previous RGH, ungated average, logistic RGH and ablations,
`gate_weight_analysis.csv`, `calibration.csv`, `error_audit.csv`,
`rgh_predictions_*.csv`, `sanity_checks.json`, `efficiency.json`).

Live outputs: the annotated video, per-CNN-sample CSV with `cnn_*` calibrated
probabilities, `rule_*` expert probabilities and validity, `gate_*` weights,
`p_final_*`, decoder thresholds, `drowsy_alarm` / `yawning_alarm` /
`distracted_alarm` (decoder output per sample), `raised_*` (alarms after the
shared alarm rule), `final_state`, `final_distracted`, and optionally the
per-native-frame rule log (`--rule-log`). The sample and rule logs also include
`ear_left` / `ear_right` / `ear_mean`, causal pose calibration state
(`calibration_ready`, `calibration_progress`, `yaw_center`, `pitch_center`,
`yaw_scale`, `pitch_scale`), relative pose (`yaw_rel`, `pitch_rel`), and
no-face visibility flags (`visible_drowsy`, `visible_distraction`, `no_face`).
The `hybrid/` package is shared by live inference and replay, so both see the
same causal features, calibration, gate, fusion and decoder.

## Rule-based improvements (accuracy / visibility)

- **Canonical EAR:** every path (live demo, batch evaluator, native 3 fps replay,
  `DrowsinessMonitor`, RGH feature stream) uses mean EAR
  `(left_ear + right_ear) / 2 < threshold`. New native caches additionally log
  `ear_left`, `ear_right`, `ear_mean` and `eyes_closed_mean`; the legacy `ear`
  column equals `ear_mean`.
- **Causal per-session pose calibration:** `hybrid.CausalPoseCalibrator` is
  shared by the distraction feature extractor, the live relative-pose rule
  monitor (`src/main.py`, `hybrid_realtime.py`) and the offline rule CV
  replay. It uses a 10 s / >=30 valid-frame robust warm-up (median + MAD with a
  2.5 degree floor), expanding calibration before warm-up, optional
  training-driver fallback statistics when no valid pose exists yet, frozen
  calibration afterwards with very slow quiet-frame drift, and never updates on
  missing faces. `src/rule_distraction_cv.py` reports both the published
  absolute rule and the calibrated relative rule (`rule_absolute` vs
  `rule_relative_calibrated`) with an inner-driver-only keep/reject decision
  (`relative_rule_decision.json`); the relative rule is kept only when it
  improves inner event recall/FPR or reduces per-fold variance within the FA
  budget. It did not, so the final rule uses absolute pose.
- **Rule failure logging by event type:** `src/rule_distraction_error_analysis.py`
  links rule misses to DMD action/gaze annotations and writes
  `experiments/rule_based_cv/distraction/error_analysis.md` plus
  `error_events.csv`, `event_type_recall.csv` and `category_recall.csv`
  (also called by `src/rule_distraction_cv.py`). Innate face-camera head-pose
  weaknesses (eye-only gaze, talking with a frontal face, phone/drinking/
  hair/makeup cues without large yaw/pitch) are reported explicitly.
- **Earlier head-pose-only rule (comparator, one setting for all folds):** `src/rule_temporal_fix.py`
  searched a pre-declared causal temporal family (shorter dwell grid +
  post-trigger alarm hold) on inner-validation drivers only under the event FA
  <= 0.30 budget, froze the selected parameters in `experiments/rule_based_cv/
  distraction/temporal_rule_fix.json`, and ran one outer evaluation after
  freezing. The selected rule is yaw>40°, pitch>25°, dwell>0.25 s,
  hold 0.35 s (`rule_temporal_global_event_fa30` in `rule_distraction_cv.py`;
  `--preset dmd` in `main.py`/`rule_based_eval.py`). Inner event recall
  0.521 -> 0.734 (FA 0.271 -> 0.296); outer recall 0.482 -> 0.661 with outer
  event FA 0.312 -> 0.354 (reported transparently). The original 40/20/0.50 s
  absolute rule remains as a comparator.
  Reports: `temporal_fix_report.md`, `temporal_fix_inner_scan.csv`,
  `temporal_fix_outer_summary.csv`, `temporal_fix_outer_events.csv`.
- **No-face-aware dual scoring:** `src/dual_metrics.py` reports a primary full
  score (unchanged denominator) and a secondary visible-only score with
  explicit `frames_total/visible/no_face`, `events_unseen`,
  `events_unseen_detected_full`, `events_missed_due_to_not_seen`,
  `missed_due_to_not_seen_rate`, `full_vs_visible_recall_delta` and no-face
  fallback false-alarm attribution. `rgh_eval.py` writes
  `eval/dual_metrics.csv` and a summary table for CNN-only, rule-only,
  ungated average, RGH and ablations;
  `rule_cv.py` / `rule_distraction_cv.py` write their own `dual_metrics.csv`.
- **Richer causal rule features (D1):** the shared extractors add ablatable
  feature groups without changing the original v2 feature definitions:
  timestamp-weighted PERCLOS, independent EAR/MAR validity state, short-closure
  blink definitions, observed-duration blink rates, distraction EAR/MAR
  summaries with per-session scalar calibration, signed pose dynamics /
  acceleration / direction consistency / return-to-neutral, relative-pose
  threshold fractions/dwell, cached pose geometry (roll, rotation, translation,
  face scale) and causal iris/gaze features extracted from the distraction
  manifest frames (normalised iris offset, radial/off-centre flags, saccade
  speed, fixation duration and off-centre fractions; inner ablation arm
  `rgh_enriched_no_gaze`). The RGH feature store adds these columns and the
  inner-only selection script compares enriched/event-weighted candidates
  against the frozen v2 baseline; candidates are promoted only if they pass
  all pre-declared inner criteria. The final model (`rgh_live`) uses no gaze
  features, and no eye or mouth features for distraction.
- **Rule-only feature evaluation (source of the drowsy/yawning rule models;
  diagnostic for distraction):** `src/rule_feature_eval.py` evaluates the standalone rule-feature
  system (Platt-calibrated L2-logistic rule experts + causal inner-tuned
  decoders, no CNN/gate/fusion) for drowsiness/yawning and distraction on
  inner and outer folds, writing `experiments/rule_based_cv/rule_features/
  summary.md`, `summary.json`, `fpr_tradeoff.json` and `per_fold.csv`. It
  compares frozen v2 features with enriched features, gaze/drowsiness-group
  ablations, and inner-selected distraction decoder operating points under
  frame FPR budgets. Inner-only selection picks `rule_enriched_no_blink` for
  drowsiness (`selection.md`; outer macro-F1 0.899, alert FPR 0.023) and
  `rule_enriched` with the `fpr0133` decoder for the learned feature diagnostic
  (inner frame macro-F1 0.745 at frame FPR 0.129; outer macro-F1 0.705 at frame
  FPR 0.151 and event FA 0.394). Frozen per-fold rule experts and decoders are
  in `rule_features/selected_config.json`. The deployed/reported distraction
  rule branch is the deterministic head-pose threshold rule described under
  [Evaluation protocol](#evaluation-protocol).
- **Learned rule expert (D2):** L2-logistic experts remain primary with
  training-row standardization/missing-value imputation, class-balanced
  weights, event-duration `inv_sqrt` positive weighting as an inner-only
  candidate, nested driver-disjoint cross-fitting, damped-Newton Platt
  calibration, logistic reliability gate (`g = 1` when the rule is invalid) and
  inner-tuned causal temporal decoders.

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
..\venv-dl\Scripts\python.exe src\unified_speed.py
..\venv-dl\Scripts\python.exe src\wfml_finalize.py
..\venv-dl\Scripts\python.exe src\wfml_report.py

# 4. Fit one distraction head per fold, without that fold's test drivers
..\venv-dl\Scripts\python.exe src\build_distraction_aux_labels.py --skip-extract
..\venv-dl\Scripts\python.exe src\train_fold_distraction_f6.py

# 5. Pack the V2 drowsiness heads and distraction head into merged checkpoints
..\venv-dl\Scripts\python.exe src\merge_driver_models.py

# 6. Real-time driver-state prediction on a video/image (both branches).
# A DMD video uses the fold that held its driver out, any other input fold 1,
# unless --fold is given.
..\venv-dl\Scripts\python.exe src\drowsiness_realtime_predict.py `
  --video <video.mp4>

# Live test of the CNN, rules and hybrid on whole recordings (2 and 3 samples)
..\venv-dl\Scripts\python.exe src\live_replay_eval.py
..\venv-dl\Scripts\python.exe src\live_speed.py
..\venv-dl\Scripts\python.exe src\plot_realtime_final_report.py

# 7. Rebuild the offline report tables and figures. The first two scripts use the
# rule-based environment; the mean/SD tables read the output of the first
..\venv\Scripts\python.exe ..\src\plot_rule_based_final_report.py
..\venv\Scripts\python.exe ..\src\plot_hybrid_final_report.py
..\venv-dl\Scripts\python.exe src\benchmark_dmd_full.py
..\venv-dl\Scripts\python.exe src\frame_level_mean_sd.py
..\venv-dl\Scripts\python.exe src\event_level_mean_sd.py

# 8. Bar graphs of the three systems, live and offline
..\venv-dl\Scripts\python.exe src\plot_macro_f1_graphs.py
```

## Main results: real time

The main results are those of the real-time system: the live code run on recorded
DMD videos, with each driver tested by models that never saw that driver. Events
found at 3 decisions per second, with false alarms per alert minute in brackets:

| Alarm | CNN | Rules | Hybrid |
|---|---:|---:|---:|
| Drowsy (3 samples in a row) | 110/146 (1.95) | 133/146 (**0.81**) | **136/146** (1.38) |
| Yawning (2) | **66/76** (0.79) | 56/76 (**0.54**) | 55/76 (0.65) |
| Distracted (2) | 515/776 (**1.51**) | 313/776 (2.40) | **572/776** (1.52) |

The hybrid finds the most drowsy and distraction events. The CNN finds the most
yawns, and the rules give the fewest false drowsy and yawning alarms.

Distraction counts every event with at least one frame whose cue the camera can
see: 307 fully visible and 469 mixed events. The 37 events with no visible cue
are left out.

Figures: `outputs/final_report/realtime/realtime_results.png` and
`realtime_2_vs_3_samples.png`, with the confusion matrices in
`realtime_confusion_events.png` and `realtime_confusion_decisions.png` (`deep-learning-model/src/plot_realtime_final_report.py`).
Delays, the comparison of 2 and 3 samples, and limits:
`deep-learning-model/experiments/whole_frame_multilabel/results/live_replay/summary.md`.
Speed on a desktop CPU without a GPU (`src/live_speed.py`,
`outputs/final_report/realtime/realtime_speed.png`): the hybrid can process 212 FPS
and answers in 26 ms (median) when everything runs at 3 analysed frames per second.
The version behind the table above runs its rules on every frame: 71 FPS and 28 ms.
Both keep up with the 29.8 FPS video.
Memory at 3 analysed frames per second: EAR/MAR 233 MB, CNN 568 MB, hybrid 579 MB. CPU
load in % of one core, video decoding included: 46%, 382% and 382% as run, and 56%, 72%
and 71% when the PyTorch threads do not spin between decisions (`KMP_BLOCKTIME=0`,
`OMP_WAIT_POLICY=PASSIVE`).
The system was not tested in a moving car. The offline tables in
`results/report_tables/` support these results: they score labelled frames only and
skip blinks.

## External tests (CNN only)

The DMD models were run on three other datasets with no training or threshold tuning
on them. These runs are from 5 and 6 December 2026, before the current eye head and
drowsy decision rule (20 December), and have not been repeated. Mean ± SD over the 5
DMD folds:

| Dataset | Task | Macro-F1 | Always-negative baseline | Other |
|---|---|---:|---:|---|
| YawDD Dash (29 videos) | Yawning, per frame | 0.792 ± 0.026 | 0.471 | Event recall 0.876 ± 0.061 |
| SUST-DDD (2074 clips) | Drowsiness, per clip | 0.506 ± 0.021 | 0.346 | AUC 0.529 ± 0.027, close to chance |
| Annotated in-car set (47 videos) | Closed eyes, per frame | 0.657 ± 0.018 | 0.464 | AUC 0.815 ± 0.014 |
| Annotated in-car set (47 videos) | Yawning, per frame | 0.761 ± 0.033 | 0.485 | AUC 0.843 ± 0.019 |

Yawning transfers partly. Drowsiness does not transfer to SUST-DDD.

## Evaluation protocol

- **Split:** driver-disjoint 5-fold cross-validation on DMD. All sessions and
  frames of a driver stay in one fold.
- **EAR/MAR baseline:** the rule engine uses the same drowsiness folds, the
  same 3 fps manifest rows/labels and inner-validation-only threshold selection
  as the CNN (`src/rule_cv.py`). Its state is computed on the native 29.76 fps
  stream and sampled at the 3 fps rows, with a direct 3 fps replay as a
  sensitivity check.
- **Drowsiness / yawning:** V2 multi-crop heads with the revised eye-state head
  (`gated_ewma_raw_drowsy_z_yawning_f1_fpr05`): trailing smoothing, raw drowsy score above 1.05x its inner F1/FPR≤0.05
  cutoff AND causal EWMA z≥0.75; yawning keeps the causal expanding
  per-session z-score with 30-sample warm-up and inner-validation thresholds.
- **Alarm rule (all systems, live and offline, `hybrid/alarm.py`):** a drowsy
  alarm needs 3 samples in a row at 3 fps, a yawning or distraction alarm 2. The
  alarm starts at the sample that confirms it. 3 comes from the 0.8 s drowsy
  label (0.8 x 3 = 2.4, rounded up); 2 is the rule used in the earlier tables.
- **Unified deployment model:** each merged checkpoint holds the drowsiness,
  yawning and distraction heads and thresholds of one fold, so a live run on a
  DMD driver uses heads that never saw that driver. The fold distraction heads
  reproduce the offline seed-42 test scores exactly. The real-time predictor emits both
  drowsiness state and distraction probability/flag from the same backbone pass.
- **Rule-based distraction (EAR/MAR system):** head pose only (yaw and pitch from
  solvePnP), with a lost face counted as distraction (`src/rule_head_pose.py`,
  settings in `head_pose_rule.json`). The mouth is not used. Yaw, pitch, dwell and
  hold are chosen for each fold without its test drivers: the most events found
  with event FA <= 0.30. Same 14-driver folds and events (776/813, visible and
  mixed) as the CNN. Outer pooled: 307/776 events (0.396), event FA 0.298, FA/min
  2.51, frame macro-F1 0.415, frame recall 0.135, frame FPR 0.111. The report PNGs
  (`src/plot_rule_based_final_report.py`) use this rule.
- **Earlier head pose OR mouth rule:** used by the EAR/MAR system until 2026-12-25
  (355/776 events, frame macro-F1 0.599). No system uses it now; it is
  kept to reproduce the earlier results (`src/rule_pose_mouth.py`,
  `pose_mouth_rule.json`, `RuleBasedSystem(mouth_cue=True)`). The older head-pose rule with one setting for
  all folds, `rule_temporal_global_event_fa30`, is a comparator.
- **Distraction:** gated face/eye/mouth fusion with inverse-square-root
  event-duration positive weights. All tables count events with at least
  one visible cue, mixed events included: 776/813. The model was trained on the
  visible frames of both kinds. The threshold-selection scores hold no frame
  with a hidden cue, so mixed events counted there through their visible
  frames; the CNN thresholds were not changed.
  Each fold's threshold is selected without that fold's test drivers
  (`deep-learning-model/src/distraction_nested_threshold.py`). At this point the
  CNN has 0.662 mean-of-fold event recall (fold SD 0.059) at 0.217 event FA
  (fold SD 0.085), 5 seeds, and 0.767 frame macro-F1 (fold SD 0.044); the
  frame-optimal point is 0.815 frame macro-F1 (fold SD 0.013).
  Previous distraction experiments are summarised in `TRIED_APPROACHES.md`.
- **Metrics:** accuracy, macro-F1, positive-class precision/recall, FPR, AUC,
  frame-level and event-level detection, latency and memory.
- **Scope:** the thesis claim is DMD performance under a driver-disjoint
  protocol. Cross-camera and cross-dataset generalisation are not claimed. The
  external tests are stress tests, not a deployment claim.

## Notes

- The CNN runs on CPU in this repository because the available GPU is not
  supported by CUDA/ROCm on Windows; training therefore uses cached frozen
  features. On an NVIDIA machine the same scripts select CUDA automatically.
- The rule-based thresholds are camera-specific; the `dmd` preset is tuned for
  the DMD face camera.
- Live and offline rule paths use the same canonical eyes-closed definition:
  mean EAR `(left_ear + right_ear) / 2 < threshold`. Native caches written by
  `src/rule_based_eval.py` also log `ear_left`, `ear_right`, `ear_mean` and
  `eyes_closed_mean` alongside the backward-compatible `ear` column (equal to
  `ear_mean`).
- The legacy four-class model and its data, checkpoints, scripts and
  outputs have been removed. The current distraction branch is DMD-only.
