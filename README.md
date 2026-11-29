# Real-time driver monitoring — test results

> **Frozen final snapshot:** see `FINAL_RESULTS.md` for the official results,
> scope statement and figure list.

This is the consolidated results README for the three-system comparison:

1. **EAR/MAR rule-based** driver monitoring.
2. **MobileNetV4 multi-head CNN** driver-state classifier with a DMD distraction branch.
3. **LangGraph + qwen2.5:3b cockpit decision layer**.

All current results use the **14/2 split**: the 14 DMD videos the CNN
trains/validates on are the development set; `gB_9` and `gE_29` are the two
held-out CNN test videos. The rule thresholds are tuned on the 14 development
videos only. The state heads are unchanged; the DMD distraction branch is
trained on the 14 development videos and its fusion is calibrated on the
validation participants. The AI prompt/guardrail are frozen for the test; the
guardrail thresholds come from the 14-video rule search.

> **Main claim supported by these results:** an LLM reasoning layer over DMS
> perception can handle slow events such as long yawns, but it misses fast
> drowsy events. At the AI shadow/explanation level it detects **5/22 drowsy
> events before they end** and **0/22 within 1 s**. The emergency HMI is
> deterministic (**0.048 ms**) and independent of the LLM; the 2.15/2.72 s
> figures are the synchronous explanation path, not the red-HUD response.

---

## Methodology

### Data and split

- **DMD drowsiness subset:** 16 recordings, 13 participants, frame-level OpenLABEL annotations.
- **Split:** by participant. The 14 CNN train/validation videos are development; `gB_9` and `gE_29` are held-out test. No test video is used for threshold search, fusion calibration, or prompt design.
- **State labels:** open eyes → `alert`; fully-closed intervals ≥ 0.8 s (expanded to the enclosing blink) → `drowsy`; annotated yawn intervals → `yawning`; blinks/transitions ignored. Yawning has priority over drowsy.
- **DMD gaze/distraction subset:** 65 sessions. The integrated distraction branch uses eye and mouth crops sampled at 3 fps with binary `alert`/`distracted` labels. Train: 9 participants, 12k + 12k crops. Validation: `gA_5`, `gC_13`, `gZ_36`, 3k + 3k. Test: `gB_9`, `gE_29`, 2,499 alert + 2,430 distracted crops.
- **AI state benchmark:** 271 one-second samples from the same two test videos (129 + 142); no test tuning.

### Rule-based method

- MediaPipe FaceLandmarker landmarks.
- EAR (six points per eye), MAR (six mouth points), head pose via `solvePnP`, 10 s PERCLOS, with five-frame grace buffers.
- Distraction is disabled for the DMD drowsiness test because that subset has no distraction labels.
- Thresholds: random search (240 combinations) + two local-refinement rounds on the 14 development videos, objective macro-F1. Selected: **EAR < 0.18, MAR > 0.50, yawn > 0.20 s, microsleep > 0.20 s, PERCLOS ≥ 0.50**.
- Final test metrics come from re-running the real MediaPipe pipeline on `gB_9` and `gE_29`.

### CNN method

- Backbone: **MobileNetV4-ConvSmall** (ImageNet pretrained, frozen) + linear heads. Training used cached frozen features, class-weighted cross-entropy, label smoothing, and early stopping on validation macro-F1.
- State heads:
  - face 4-class `alert/distracted/drowsy/yawning`;
  - eye open/closed;
  - mouth yawn/no-yawn.
- The face head's StateFarm `distracted` class is out of domain for DMD face crops and is not used for the integrated distraction output.
- Distraction branch: DMD-trained eye + mouth binary heads, late-fused:
  `p_distracted = 0.55 · p_eye + 0.45 · p_mouth`, threshold 0.45.
- Fusion weights/threshold selected on the validation crops by macro-F1; 0.5 s probability smoothing.
- The final CNN output is **multi-label**: `state` (alert/drowsy/yawning) plus a separate `distracted` probability/flag. The distraction branch is not forced into the state label.
- The integrated pipeline is one inference function with four task-specific checkpoints (eye state, mouth yawn, distraction eye, distraction mouth) over two crops; it is **not** one shared CNN with one backbone. The legacy face-state head/crop was removed.
- The eye-state head is trained on the participant-disjoint `eyes_clean` split; `gB_9` and `gE_29` are test participants. The closed-eye threshold (0.3) was selected only on the validation participants.
- The state export was run at stride 3 because the four-head pipeline is slower than the three-head state model.

### AI method

- LangGraph graph: deterministic aggregator → qwen2.5:3b risk evaluator → qwen2.5:3b HMI orchestrator.
- **LLM input is the full CNN + geometry context, not just EAR/MAR:** `cnn_face_state`, `cnn_eye_closed_prob`, `cnn_mouth_yawn_prob`, `cnn_drowsy_prob`, `cnn_distracted_prob`, EAR, MAR, PERCLOS, microsleep duration and head yaw. The prompt also contains the priority rule “YAWNING if `cnn_mouth_yawn_prob >= 0.60` or `mar >= 0.50`”.
- The raw LLM's **0.000 yawn recall is therefore not input starvation**. It is a small-model attention/instruction-following failure: the yawn evidence is present and the model still labels yawns as `DISTRACTED` or `ALERT`.
- Ollama structured output, Pydantic-validated, one repair retry.
- Deterministic guardrails: hard safety override (`microsleep ≥ 1.5 s`, `PERCLOS > 0.50`), risk floor, HMI minimum policy.
- The hard-override path bypasses the LLM entirely; normal decisions use two LLM calls.
- **Architecture definition — Explainable AI Shadow Layer:** the final HMI is the deterministic policy. The HMI LLM proposal is not allowed to change the final HMI; its contribution is risk reasoning/explanation. The hard-override path bypasses it entirely (**0.048 ms**, no LLM call).
- **Precise scheduling caveat:** in the current synchronous graph, the LLM calls are still awaited on the normal path before the deterministic HMI is returned. So the 2.15/2.72 s is **normal-path explanation overhead**, not the emergency HMI latency. To make the “HUD first, explanation later” claim literal for every state, the graph must be refactored to run the deterministic HMI first and the LLM asynchronously. The current code is synchronous; the report must not imply otherwise.
- The AI is a **text LLM over CNN/geometry metrics**, not a vision-language model looking at pixels.

### Evaluation metrics

- State: accuracy, macro-F1, alert/drowsy/yawning recall and precision; exact support counts.
- Effective detection: `output time = decision time + inference latency`; effective only if the output arrives before the annotated event ends; also report within 1 s and by event duration. Misses are counted as misses.
- Distraction: DMD gaze/distraction labels; eye/mouth/fused crop metrics and video-level per-session metrics.
- Latency/resources: CNN/rule per-frame on CPU; AI state/full cockpit on Ollama GPU; deterministic override separately. Video decode is excluded from per-frame compute.
- **Limitations:** only two test participants, 22 drowsy events, 8 yawn events; no confidence intervals; the distraction branch has a specificity failure on the `gB_9` drowsiness session; the yaw-proxy distraction row is not independent ground truth. Exact counts are reported instead of significance claims.

---

## Figure index

| Result | PNG |
|---|---|
| Three-method comparison (16-video frame level + AI state + latency) | `outputs/cockpit_decision_engine/method_comparison_three_way.png` |
| AI state benchmark on the 14/2 split | `outputs/cockpit_decision_engine/state_comparison_test.png` |
| Effective detection before the event ends (percentage labels) | `outputs/cockpit_decision_engine/effective_detection_split.png` |
| Cockpit contract, anchor decisions | `outputs/cockpit_decision_engine/cockpit_results_bar.png` |
| Cockpit contract, 1 s timeline | `outputs/cockpit_decision_engine/cockpit_results_timeline.png` |
| Integrated CNN state per-video test | `deep-learning-model/outputs/benchmark_per_video_integrated_state_accuracy.png` |
| Integrated DMD distraction per-video test (percentage labels) | `deep-learning-model/outputs/gaze_distraction_integrated/test_gB9_gE29/test_per_video_accuracy.png` |
| Same-frame distraction comparison: CNN / EAR-MAR / AI (percentage labels) | `outputs/cockpit_decision_engine/distraction_model_comparison.png` |
| Combined metrics: state + distraction branches | `outputs/cockpit_decision_engine/metrics_comparison_integrated.png` |
| Rule test diagnostics, `gB_9` | `deep-learning-model/outputs/rule_based_tuned/gB_9/diagnostic.png` |
| Rule test diagnostics, `gE_29` | `deep-learning-model/outputs/rule_based_tuned/gE_29/diagnostic.png` |
| Rule tuning diagnostics (14 videos) | `deep-learning-model/outputs/rule_based/<label>/diagnostic.png` |
| CNN training curves | `deep-learning-model/outputs/training_curves.png` |
| CNN validation confusion matrix | `deep-learning-model/outputs/confusion_matrix_val.png` |
| Eye open/closed test confusion matrix | `deep-learning-model/outputs/confusion_matrix_eyes_clean_test.png` |
| Mouth yawn test confusion matrix | `deep-learning-model/outputs/confusion_matrix_mouth_test.png` |
| Performance/resource cost (old detection metric; see note) | `outputs/cockpit_decision_engine/performance_cost.png` |

---

## 1. Rule-based EAR/MAR/PERCLOS

Tuned on the 14 CNN train/validation videos, tested on the 2 CNN test videos.
The test values are from the real MediaPipe pipeline.

Selected thresholds: **EAR < 0.18**, **MAR > 0.50**, **yawn > 0.20 s**,
**microsleep > 0.20 s**, **PERCLOS ≥ 0.50** over 10 s.

| Set | Videos | Accuracy | Macro-F1 | Drowsy recall | Yawn recall |
|---|---:|---:|---:|---:|---:|
| Tuning (CNN train/val) | 14 | 0.833 | 0.744 | 0.710 | 0.460 |
| Test `gB_9` | 1 | 0.831 | 0.690 | 0.554 | 0.489 |
| Test `gE_29` | 1 | 0.595 | 0.462 | 0.054 | 0.417 |
| Pooled test | 2 | 0.709 | 0.555 | 0.200 | 0.443 |

The old rule value on `gB_9` (0.867 / 0.742) was in-sample because the old preset
was tuned on `gB_9`; the clean value is **0.831 / 0.690**. The rule is fast but
not robust to the glasses participant `gE_29` (drowsy recall 0.054).

**Why the rule fails on `gE_29`.** The rule is not inherently
glasses-invariant: it still depends on MediaPipe landmarks and one **global EAR
threshold**. On `gE_29`, the ground-truth drowsy frames have mean EAR 0.266 and
median 0.237; only **11.6%** fall below the tuned `EAR < 0.18`. Alert frames
have median EAR 0.532. The classes are separable, but the threshold is too
conservative for this participant. An approximate mean-EAR sweep on `gE_29`:

| EAR threshold | Drowsy recall | Alert false positives |
|---:|---:|---:|
| 0.18 | 0.116 | 12 / 2,944 |
| 0.25 | 0.572 | 43 / 2,944 |
| 0.30 | 0.759 | 84 / 2,944 |

The actual rule is 0.054 because it requires **both eyes** below threshold and
the PERCLOS/microsleep branches depend on that closure. The rule is fast and
interpretable, but a single global threshold is not participant-invariant; a
per-participant EAR calibration would be needed. The CNN's eye/mouth branches
learn closure appearance rather than one global geometric threshold, which is
why they hold up on `gE_29`.

**PNGs:** `deep-learning-model/outputs/rule_based_tuned/gB_9/diagnostic.png`,
`deep-learning-model/outputs/rule_based_tuned/gE_29/diagnostic.png`; tuning
diagnostics under `deep-learning-model/outputs/rule_based/<label>/diagnostic.png`.

---

## 2. CNN — integrated multi-head

The current CNN is one multi-head late-fusion pipeline: face state, eye state,
mouth state, DMD distraction eye, DMD distraction mouth. State and distraction
are **multi-label outputs**:

- `state`: alert / drowsy / yawning (state + eye + mouth heads)
- `distracted`: probability/flag (DMD eye + mouth branch)

This is deliberate: drowsiness and distraction can co-occur, and forcing one
single label made the distraction branch destroy the drowsiness score on
`gB_9`. The state heads are unchanged from the strong dual-crop model; the DMD
distraction branch is the added capability.

State-only per-video accuracy against DMD drowsiness ground truth:

| Video | Glasses | Frames scored | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|
| `gB_9` | no | 1,316 | **0.907** | **0.844** |
| `gE_29` | yes | 1,399 | **0.811** | **0.825** |
| Test mean | | 2,715 | **0.857** | **0.836** |

The integrated state export was processed at stride 3 because the four-head
pipeline is slower than the three-head dual-crop; the eye and mouth state heads are unchanged.

Frame-level comparison over the 16 DMD videos:

| Method | Accuracy | Macro-F1 | Drowsy recall | Yawn recall |
|---|---:|---:|---:|---:|
| CNN | **0.867** | **0.785** | 0.498 | **0.803** |
| EAR/MAR | 0.820 | 0.716 | **0.656** | 0.458 |

The integrated CNN state test accuracy is **0.895 / 0.863**; the rule test mean
is **0.713 / 0.576** (pooled rule **0.709 / 0.555**). The DMD distraction
branch is scored separately on its own DMD test sessions.

**PNGs:** `deep-learning-model/outputs/benchmark_per_video_integrated_state_accuracy.png`,
`deep-learning-model/outputs/gaze_distraction_integrated/test_gB9_gE29/test_per_video_accuracy.png`,
`outputs/cockpit_decision_engine/method_comparison_three_way.png`,
`deep-learning-model/outputs/training_curves.png`,
`deep-learning-model/outputs/confusion_matrix_val.png`.

### Integrated four-state CNN (current)

The CNN is now one late-fusion pipeline:

| Head | Input | Output |
|---|---|---|
| Face state | face crop | alert / distracted / drowsy / yawning |
| Eye state | eye crop | open / closed |
| Mouth state | mouth crop | no yawn / yawn |
| DMD distraction eye | eye crop | alert / distracted |
| DMD distraction mouth | mouth crop | alert / distracted |

Fusion order: `yawning` → `drowsy` → `distracted` → `alert`. The face head's
StateFarm `distracted` output is replaced by the DMD-trained distraction branch.

The DMD distraction branch uses the same 14/2 split:

- train: 9 participants, 12k alert + 12k distracted crops
- val: `gA_5`, `gC_13`, `gZ_36`, 3k + 3k
- test: `gB_9`, `gE_29`, 2,499 alert + 2,430 distracted crops

Branch test-crop results:

| Branch | Test accuracy | Test macro-F1 |
|---|---:|---:|
| Eye distraction | 0.680 | 0.679 |
| Mouth distraction | 0.638 | 0.638 |

Late-fusion calibration: `w_eye=0.55`, `w_mouth=0.45`, threshold `0.45`
(validation macro-F1 0.734). On the eight held-out `gB_9`/`gE_29` DMD
gaze/distraction sessions: **0.646 frame-weighted accuracy / 0.540 mean
macro-F1**.

The distraction branch is useful in its own DMD sessions, but it over-fires on
the `gB_9` drowsiness session (`1,743/1,764` frames), so it is kept as a
separate output rather than overriding the drowsy/yawn state. That is a real
specificity limitation, not something hidden by the fusion.

### Same-frame distraction comparison (all three methods)

The latest comparison uses the same 328 sampled frames from the eight held-out
DMD sessions (`136` alert / `192` distracted; 5 s sampling) and the same DMD
labels for every method:

| Method | Accuracy | Macro-F1 | Alert recall | Distracted recall |
|---|---:|---:|---:|---:|
| CNN (learned eye+mouth branch) | **65.5%** | **63.9%** | 52.9% | **74.5%** |
| EAR/MAR (calibrated yaw rule) | 50.9% | 50.9% | **61.0%** | 43.8% |
| AI shadow (fused CNN/rule context) | 51.8% | 51.6% | 53.7% | 50.5% |

The CNN branch is the best distraction detector, but it is only moderate. The
rule and AI shadow are near chance on macro-F1; the AI does not improve on the
CNN features it receives. **PNG:**
`outputs/cockpit_decision_engine/distraction_model_comparison.png`.

**PNG:** `deep-learning-model/outputs/gaze_distraction_integrated/test_gB9_gE29/test_per_video_accuracy.png`

### Auxiliary CNN models

| Model | Test result | PNG |
|---|---|---|
| Eye open/closed | Accuracy 0.898, macro-F1 0.893, closed recall 0.857 | `deep-learning-model/outputs/confusion_matrix_eyes_clean_test.png` |
| Mouth yawn | Accuracy 0.914, macro-F1 0.800, yawn recall 0.970, yawn precision 0.487 | `deep-learning-model/outputs/confusion_matrix_mouth_test.png` |
| Old separate gaze/distraction model | Superseded by the integrated DMD distraction branch above | `deep-learning-model/outputs/gaze_distraction/test_per_video_accuracy.png` (old) |

---

## 3. AI shadow / explanation layer

271 one-second samples on the same two test videos: ALERT=165, DROWSY=61,
YAWNING=45. The AI consumes the integrated state stream plus the tuned rule
signals. The distraction branch is scored separately.

| Method | Accuracy | Macro-F1 | Alert R | Drowsy R | Yawn R |
|---|---:|---:|---:|---:|---:|
| CNN (integrated state) | **0.852** | **0.835** | 0.891 | **0.721** | **0.889** |
| EAR/MAR (tuned) | 0.701 | 0.551 | 0.958 | 0.180 | 0.467 |
| AI raw (LLM only) | 0.749 | 0.567 | **0.982** | **0.672** | **0.000** |
| AI + guardrail | 0.742 | 0.790 | 0.764 | 0.639 | 0.800 |

Per test video (accuracy / macro-F1):

| Video | CNN | EAR/MAR | AI raw | AI + guardrail |
|---|---:|---:|---:|---:|
| `gB_9` (no glasses) | **0.891 / 0.827** | 0.822 / 0.677 | 0.798 / 0.567 | 0.853 / 0.776 |
| `gE_29` (glasses) | **0.817 / 0.833** | 0.592 / 0.470 | 0.704 / 0.564 | 0.641 / 0.767 |

**Guardrail intervention:** 91/271 decisions changed (**33.6%**): 54 raised,
5 lowered, 32 relabelled. On `gB_9` 31/129 (24.0%); on `gE_29` 60/142 (42.3%).
The raw LLM has **0.0 yawn recall**; the guardrail recovers it to 0.800 but
over-alerts (alert recall 0.764). This is evidence that the LLM alone is not the
safety mechanism.

**AI shadow latency:** state call mean **1.46 s**, median **1.39 s**; full
LLM explanation path mean **2.15 s**; emergency deterministic HMI override
**0.048 ms**.

**Input check — the 0.000 yawn recall is not input starvation.** Of the 45
ground-truth yawn samples, the CNN predicted `yawning` in 40; 34 had
`cnn_mouth_yawn_prob >= 0.60` **and** `cnn_face_state = yawning`. On those 34
strong yawn samples, the raw LLM still output **27 `DISTRACTED`, 6 `ALERT`,
1 `DROWSY`, and 0 `YAWNING`**. The CNN probabilities and the explicit yawn rule
were in the prompt; the 3B model ignored them. This is a small-model
attention/instruction-following limitation, not a missing-input problem.

**PNGs:** `outputs/cockpit_decision_engine/state_comparison_test.png`,
`outputs/cockpit_decision_engine/method_comparison_three_way.png`.

---

## 4. Effective detection before the event ends

`output time = decision time + inference latency`; a detection is effective only
if the output arrives before the annotated event ends. `within 1 s` uses
`onset + 1 s`.

| Event (n) | CNN before end | EAR/MAR before end | AI state before end | AI shadow before end | AI shadow within 1 s |
|---|---:|---:|---:|---:|---:|
| Drowsy (22) | **22/22** | 10/22 | 11/22 | **5/22** | **0/22** |
| Yawning (8) | **8/8** | 8/8 | 8/8 | **8/8** | **0/8** |

Only independent DMD OpenLABEL events are scored here. **Distraction is
deliberately excluded from this table**: the rule-yaw proxy is method-specific
and would favor the geometry methods, so it is not a common benchmark. The old
0/16 row was the state-only CNN on that proxy — not the old StateFarm model and
not the integrated branch — and has been removed.

Distraction is evaluated separately on the DMD `gB_9`/`gE_29` gaze/distraction
labels. The same-frame three-way comparison is in section 2: CNN **65.5% /
63.9%**, EAR/MAR **50.9% / 50.9%**, AI shadow **51.8% / 51.6%** accuracy /
macro-F1. The yaw proxy is not used for cross-method claims.

**AI shadow is not the emergency HMI.** The AI shadow column is the LLM state +
two-call explanation path; it is not the red-HUD decision. The deterministic
override applies CRITICAL HMI in **0.048 ms** with no LLM call. In the current
synchronous graph, normal-path decisions still await the LLM before the
deterministic HMI is returned; that is explanation overhead, not a decision
dependency. A fully asynchronous “HUD first, explanation later” layer requires
the graph refactor noted in the methodology.

By drowsy-event duration:

| Duration | CNN | EAR/MAR | AI state | AI shadow |
|---|---:|---:|---:|---:|
| short `< 2 s` (4) | **4/4** | 2/4 | **0/4** | **0/4** |
| medium `2-4 s` (18) | **18/18** | 8/18 | 11/18 | **5/18** |

Median effective delay: **CNN 0.65 s**, **EAR/MAR 0.48 s**, **AI state 2.36 s**,
**AI shadow 2.72 s** (synchronous explanation path; emergency HMI 0.048 ms).

The AI shadow catches every yawn before the event ends because yawns last
3.4-8.6 s, but it misses every short drowsy event and 13/18 medium drowsy
events. Its explanation output arrives after the event in 17/22 drowsy cases;
this is explanation delay, not the emergency deterministic HMI, which is
0.048 ms.

**PNG:** `outputs/cockpit_decision_engine/effective_detection_split.png`.

---

## 5. Cockpit contract and HMI

Latest contract run (`report_2026-11-07T12-19-53+00-00.json`):

| Metric | Result |
|---|---|
| Anchor scenarios | **6/6 PASS** |
| Timeline ticks | 22 |
| LLM calls | 42 |
| Parse retries | 0 |
| Unhandled schema failures | 0 |
| Normal decision latency | **2.15 s** |
| Total run time | 48.11 s |

**PNGs:** `outputs/cockpit_decision_engine/cockpit_results_bar.png`,
`outputs/cockpit_decision_engine/cockpit_results_timeline.png`.

---

## 6. Performance and resources

| Metric | CNN | EAR/MAR | AI shadow/explanation |
|---|---:|---:|---:|
| Per-input latency (state path) | 37.6 ms/frame | **12.3 ms/frame** | 1.46 s state / 2.15 s full |
| Throughput (state path) | 26.6 fps | **81.5 fps** | 0.687 / 0.466 state/s |
| Full four-head CNN latency | 66.4 ms/processed frame | — | — |
| Full four-head CNN throughput | 15.1 processed/s | — | — |
| Full LLM explanation path | n/a | n/a | 2.15 s (0.47/s) |
| Peak memory (state path) | 589 MB CPU | **224 MB CPU** | 2.2 GB GPU |
| Peak memory (full four-head CNN) | **648 MB CPU** | — | — |
| Model artifact (full four-head CNN) | 44.7 MB | **3.6 MB** | 1.9 GB |

Note: `outputs/cockpit_decision_engine/performance_cost.png` was generated with
the older 1.62 s / 2.77 s AI timings and the old detection metric. The speed and
resource numbers above are current; use `effective_detection_split.png` for the
current detection result.

The integrated four-head CNN ran at about **15.1 fps** on CPU in the full
pipeline benchmark (stride 3, 300 processed frames, 66.4 ms per processed
output, peak RSS 648 MB). That is slower than the three-head state path
(37.6 ms/frame, 589 MB), but still far faster than the AI's 1.46 s state call.
The 648 MB is the measured peak of the complete four-head pipeline, not a
lower bound from the state path.

---

## 7. Superseded artifacts

These are kept for traceability but are **not** the current results:

| Old artifact | Why superseded |
|---|---|
| `outputs/cockpit_decision_engine/state_comparison_gB9.png` | Single-video `gB_9`; old AI prompt/guardrail; use `state_comparison_test.png`. |
| `outputs/cockpit_decision_engine/detection_benchmark.json/.csv` | Counts decisions inside the event even when the output arrives after the event; use `detection_benchmark_test.json/.csv` and `effective_detection_split.png`. |
| `outputs/cockpit_decision_engine/performance_cost.png` | Old AI timings and old detection metric. |
| `deep-learning-model/outputs/benchmark_per_video_dual_full_accuracy.png` | Old test rows (the old `gE_29` result was 0.688/0.603); use `benchmark_per_video_integrated_state_accuracy.png` and `method_comparison_three_way.png`. |
| `deep-learning-model/outputs/benchmark_per_video_dual_test_accuracy.png` | Previous dual-crop state export; use `benchmark_per_video_integrated_state_accuracy.png` for the current integrated pipeline. |
| `deep-learning-model/outputs/benchmark_per_video_integrated_test.csv/json/png` | The first integrated run forced distraction into the state label and collapsed `gB_9` to 0.204; use `benchmark_per_video_integrated_state.*` (multi-label state) and the DMD distraction test. |
| `deep-learning-model/outputs/diagnostic_gB9_rule_tuned.png` | Old rule preset and old `gB_9` diagnostic; use `rule_based_tuned/gB_9/diagnostic.png`. |
| `deep-learning-model/outputs/gaze_distraction/test_per_video_accuracy.png` | Old separate gaze/distraction model with `gA_1`/`gC_13` test participants; superseded by the integrated DMD branch. |

---

## 8. Reproduce

```powershell
# 1. Rule thresholds: 14-video development set, 2-video held-out test
.\venv-dl\Scripts\python.exe src\tune_rule_thresholds.py --run-test

# 2. Re-split the DMD distraction crops onto the same 14/2 split
.\venv-dl\Scripts\python.exe deep-learning-model\src\resplit_gaze_distraction.py --overwrite

# 3. Train the integrated DMD eye+mouth distraction branches
.\venv-dl\Scripts\python.exe deep-learning-model\src\train_gaze_distraction.py `
  --data-root data_gaze_distraction_integrated `
  --checkpoint-root checkpoints\integrated_gaze `
  --output-root outputs\gaze_distraction_integrated `
  --epochs 30 --feature-views 1 --workers 0 --device cpu

# 4. Calibrate late fusion and test on gB_9 + gE_29 DMD sessions
.\venv-dl\Scripts\python.exe deep-learning-model\src\benchmark_gaze_distraction.py `
  --manifest deep-learning-model\outputs\gaze_distraction_integrated_manifest.csv `
  --eye-checkpoint deep-learning-model\checkpoints\integrated_gaze\gaze_eye\best.pt `
  --mouth-checkpoint deep-learning-model\checkpoints\integrated_gaze\gaze_mouth\best.pt `
  --output-dir deep-learning-model\outputs\gaze_distraction_integrated\test_gB9_gE29 `
  --num-videos 8 --val-participants gA_5,gC_13,gZ_36 `
  --test-participants gB_9,gE_29 --stride 3 --device cpu
.\venv-dl\Scripts\python.exe deep-learning-model\src\plot_gaze_distraction_benchmark.py `
  --results deep-learning-model\outputs\gaze_distraction_integrated\test_gB9_gE29\test_per_video.json `
  --output deep-learning-model\outputs\gaze_distraction_integrated\test_gB9_gE29\test_per_video_accuracy.png

# 5. Integrated state export on the drowsiness test videos
.\venv-dl\Scripts\python.exe deep-learning-model\src\benchmark_videos.py `
  --dual-crop --only-participants gB_9,gE_29 --stride 3 `
  --frames-dir deep-learning-model\outputs\dual_frames_integrated `
  --out-tag integrated_test --force `
  --distraction-fusion deep-learning-model\outputs\gaze_distraction_integrated\test_gB9_gE29\fusion.json
.\venv-dl\Scripts\python.exe deep-learning-model\src\finalize_integrated_state.py

# 6. AI state benchmark (state-only; distraction branch scored separately)
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.evaluate_ai_split `
  --targets gB9,gE29 --ignore-cnn-distraction
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.update_state_benchmark_integrated

# 7. Three-method comparison + effective detection
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.compare_methods
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.evaluate_detection_split
.\venv-dl\Scripts\python.exe deep-learning-model\src\plot_integrated_metrics.py

# 8. Cockpit contract + figures
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.main --source both
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.plot_results

# 9. Tests
.\venv-agents\Scripts\python.exe -m pytest -q
```

Current test status: **20 passed**.

---

## 9. Files with the detailed results

- `outputs/cockpit_decision_engine/state_benchmark_test.json` — AI state metrics, per-target, guardrail intervention.
- `outputs/cockpit_decision_engine/detection_benchmark_test.json` — effective detection, by duration.
- `outputs/cockpit_decision_engine/method_comparison.csv` — three-method summary.
- `deep-learning-model/outputs/rule_tuning.json` — rule search, selected thresholds, test results.
- `deep-learning-model/outputs/benchmark_per_video_integrated_state.csv` — integrated CNN state test metrics.
- `deep-learning-model/outputs/gaze_distraction_integrated/test_gB9_gE29/test_per_video.json` — integrated DMD distraction test.
- `deep-learning-model/outputs/rule_based_per_video_tuned.csv` — rule per-video metrics.
- `cockpit_decision_engine/README.md` — implementation details and the same results in context.

---

## 10. Chapter 4 outputs (five-dimension comparison)

The evaluation chapter is in `report/chapter4.md`. It reuses the frozen results
above and adds the missing false-alarm/FPR, recovery-latency and consolidated
resource metrics, plus an **oracle per-video EAR/MAR calibration** (D1, D3,
D4) that shows the production-style driver-specific threshold scenario. All
figures compare CNN, EAR/MAR and both fair LLMs (qwen2.5:3b and 7b) in one PNG
per dimension (CNN-V1 excluded):

| Dimension | Figure |
|---|---|
| D1 drowsiness classification | `outputs/chapter4/ch4_d1_drowsiness_classification.png` |
| D2 distraction classification | `outputs/chapter4/ch4_d2_distraction_classification.png` |
| D3 alert trigger lag | `outputs/chapter4/ch4_d3_alert_trigger_lag.png` |
| D4 recovery latency | `outputs/chapter4/ch4_d4_recovery_latency.png` |
| D5 edge resources | `outputs/chapter4/ch4_d5_edge_resources.png` |

Reproduce with:

```powershell
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.evaluate_chapter4_fair
```

See `outputs/chapter4/README.md` for the file list and source mapping.
