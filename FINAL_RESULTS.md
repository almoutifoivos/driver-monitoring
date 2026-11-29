# FINAL RESULTS — status snapshot

**Status:** final for the current thesis scope
**Date:** 2026-11-13
**Split:** 14 CNN train/validation videos; `gB_9` + `gE_29` held out

This file is the frozen summary. The full methodology is in `report/chapter4.md`
and `report/section_llm.md`; implementation details are in
`cockpit_decision_engine/README.md`.

> **Scope:** the state comparison is final for **CNN, EAR/MAR and the two fair
> measurement-only LLMs (3B and 7B)**. The integrated distraction branch is
> reported as a limitation, not a solved all-state detector.

---

## 1. Final driver-state results (D1)

### CNN — integrated state heads

| Video | Frames scored | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| `gB_9` | 1,316 | 0.907 | 0.844 |
| `gE_29` | 1,399 | 0.811 | 0.825 |
| Mean | 2,715 | **0.857** | **0.836** |

One-second benchmark CNN: **0.852 accuracy / 0.835 macro-F1**.

### EAR/MAR — tuned on the 14 development videos

| Set | Accuracy | Macro-F1 | Drowsy R | Yawn R |
|---|---:|---:|---:|---:|
| Tuning (14) | 0.833 | 0.744 | 0.710 | 0.460 |
| Test `gB_9` | 0.831 | 0.690 | 0.554 | 0.489 |
| Test `gE_29` | 0.595 | 0.462 | 0.054 | 0.417 |
| Pooled test | **0.709** | **0.555** | 0.200 | 0.443 |

### Fair LLM — measurement-only input (3B and 7B)

The LLM receives a threshold-free 10 s window of `ear/mar/yaw/pitch` statistics
and a prompt with **no rule thresholds and no CNN output**. D1 uses the
semantics prompt; D2 uses the binary `ALERT`/`DISTRACTED` prompt.

| Method | Accuracy | Macro-F1 | Alert R | Drowsy R | Yawn R |
|---|---:|---:|---:|---:|---:|
| CNN | **0.852** | **0.835** | 0.891 | **0.721** | **0.889** |
| EAR/MAR | 0.701 | 0.551 | 0.958 | 0.180 | 0.467 |
| LLM 3B | 0.325 | 0.237 | 0.267 | 0.721 | 0.000 |
| LLM 7B | 0.561 | 0.337 | 0.812 | 0.295 | 0.000 |

The 3B collapses to `DROWSY` (203/271). The 7B improves accuracy to 0.561 but
stays below the majority class (0.609) and never emits `YAWNING`. Neither model
reaches the CNN.

**Why the 3B has the highest drowsy recall.** It predicts `DROWSY` for 203/271
samples: 44 true drowsy, 121 true alert and 38 true yawn. Drowsy precision is
**0.217** and drowsy F1 **0.333**. The 7B predicts `DROWSY` 58 times (18 true
drowsy) and `DISTRACTED` 159 times; drowsy precision **0.310**, F1 **0.302**.
The CNN is the only model with both high drowsy recall and precision
(0.672 / **1.000**, F1 **0.804**). The 3B's 0.721 recall is the signature of
over-prediction, not better drowsiness detection.

**Yawning.** Neither LLM emits `YAWNING`. The 3B maps all 45 yawn frames to
`DROWSY` (38) or `DISTRACTED` (7); the 7B maps them to `DISTRACTED` (33),
`DROWSY` (9) or `ALERT` (3). The CNN reaches 0.889 yawn recall, so the
information is present in the input; the failure is the LLM's label selection.

### Event level (D3/D4)

| Method | Drowsy detected | Before end | Within 1 s | Median | Yawns | Recovery |
|---|---:|---:|---:|---:|---:|---:|
| LLM 3B | 21/22 | 5/22 | 0/22 | 3.40 s | 0/8 | 5.6% |
| LLM 7B | 11/22 | 1/22 | 0/22 | 4.05 s | 0/8 | 0% |

### Final claim: the LLM is not a real-time safety mechanism

| Metric | Value |
|---|---:|
| Deterministic override (no LLM) | **0.048 ms** |
| LLM state call (3B / 7B) | 2.83 s / 3.51 s |
| Yawn recall (3B / 7B) | 0.000 / 0.000 |
| Recovery within 10 s (3B / 7B) | 5.6% / 0% |

The deterministic override bypasses the model entirely. The LLM is an
explanation layer; it is not a competitive state estimator at either size.

---

## 2. Final distraction results (D2)

328 sampled frames from the eight held-out DMD sessions (`136` alert /
`192` distracted; 5 s sampling), same labels for all methods. The fair LLM uses
the binary prompt and a neutral per-session yaw baseline.

| Method | Accuracy | Macro-F1 | Distracted R | FPR |
|---|---:|---:|---:|---:|
| CNN | **0.655** | **0.639** | **0.745** | 0.471 |
| EAR/MAR | 0.509 | 0.509 | 0.438 | **0.390** |
| LLM 3B | 0.585 | 0.369 | 1.000 | 1.000 |
| LLM 7B | 0.588 | 0.478 | 0.896 | 0.846 |

The 3B predicts `DISTRACTED` for all 328 samples: accuracy 0.585 is the positive
class rate, and FPR is 1.000. The 7B raises distracted recall to 0.896 but flags
84.6% of true alert frames. The CNN remains the best detector, though only
moderate; the eye/mouth crops cannot see phone, hands, cup, body posture or
off-road context.

**Specificity failure (CNN branch):** on the `gB_9` drowsiness session the
distraction branch flags **1,743/1,764 frames** as distracted. That is why it is
a separate output and does not override `alert / drowsy / yawning`.

---

## 3. Architecture statement

The current system is:

> **one integrated multi-head inference pipeline with task-specific heads**, not
> one shared CNN.

Current checkpoints:

- `checkpoints/best.pt` — face state (alert/distracted/drowsy/yawning)
- `checkpoints/eyes/best.pt` — eye open/closed
- `checkpoints/mouth/best.pt` — yawn/no-yawn
- `checkpoints/integrated_gaze/gaze_eye/best.pt` — DMD distraction eye
- `checkpoints/integrated_gaze/gaze_mouth/best.pt` — DMD distraction mouth

The LLM is an **Explainable AI Shadow Layer**. It makes **one** state call and
returns the state plus a short justification. The risk tier, primary cause and
HMI actions are deterministic; the LLM never supplies them. The hard-override
path bypasses the model entirely (0.048 ms, no LLM call). The normal path is
synchronous, so the 2.83 s / 3.51 s call is explanation overhead and not the
emergency HMI latency.

---

## 4. Cockpit contract and tests

| Metric | Result |
|---|---:|
| Anchor scenarios | 6/6 PASS |
| Schema failures | 0 |
| Hard override bypasses | 7/7, 0 LLM calls |
| Emergency HMI override | 0.048 ms |
| Tests | **22 passed** |

---

## 5. Official figures

| Result | PNG |
|---|---|
| D1 final — CNN, EAR/MAR, LLM 3B, LLM 7B | `outputs/chapter4/final_results_d1.png` |
| D2 final — CNN, EAR/MAR, LLM 3B, LLM 7B | `outputs/chapter4/final_results_d2.png` |
| D3/D4/D5 final — LLM 3B vs 7B | `outputs/chapter4/final_results_events.png` |
| D1 prompt ablation (semantics/minimal) | `outputs/chapter4/cross_model_d1.png` |
| D2 task-framing ablation (binary/four-class) | `outputs/chapter4/cross_model_d2.png` |
| D3/D4/D5 across prompt variants | `outputs/chapter4/cross_model_events.png` |
| Chapter 4 D1–D5 (3B and 7B) | `outputs/chapter4/ch4_d1_drowsiness_classification.png`, `ch4_d2_distraction_classification.png`, `ch4_d3_alert_trigger_lag.png`, `ch4_d4_recovery_latency.png`, `ch4_d5_edge_resources.png` |
| Integrated CNN per-video | `deep-learning-model/outputs/benchmark_per_video_integrated_state_accuracy.png` |
| Integrated DMD distraction test | `deep-learning-model/outputs/gaze_distraction_integrated/test_gB9_gE29/test_per_video_accuracy.png` |

The final D1/D2 figures contain **no methodology controls**; they show CNN,
EAR/MAR and the two fair models only.

---

## 6. Official data files

- `outputs/cockpit_decision_engine/fair_state_benchmark.json` (3B semantics)
- `outputs/cockpit_decision_engine/fair_state_benchmark_qwen7b.json` (7B semantics)
- `outputs/cockpit_decision_engine/fair_state_benchmark_minimal.json` (3B minimal)
- `outputs/cockpit_decision_engine/fair_state_benchmark_minimal_qwen7b.json` (7B minimal)
- `outputs/cockpit_decision_engine/fair_distraction_benchmark.json` (3B binary)
- `outputs/cockpit_decision_engine/fair_distraction_benchmark_qwen7b.json` (7B binary)
- `outputs/cockpit_decision_engine/fair_distraction_benchmark_state.json` (3B four-class)
- `outputs/cockpit_decision_engine/fair_distraction_benchmark_state_qwen7b.json` (7B four-class)
- `outputs/cockpit_decision_engine/cross_model_results.csv` / `.json`
- `outputs/cockpit_decision_engine/cross_model_events.csv` / `.json`
- `outputs/cockpit_decision_engine/state_benchmark_test.json`
- `outputs/cockpit_decision_engine/detection_benchmark_test.json`

---

## 7. Superseded artifacts

- The old AI variants and the two-call explanation path are superseded by the
  fair 3B/7B results above.
- Methodology controls are not part of the final results; only the two fair
  models are reported alongside CNN and EAR/MAR.
- Old figures that include those controls should not be mixed into the final
  result tables.
