# Pre-registration: real-time drowsiness decision layer

**Status:** protocol fixed in `src/drowsiness_realtime_eval.py` before the outer-test
numbers were read. **Scope:** the drowsiness/state branch of the V2 multi-crop CNN
(`eye_state` + `mouth_yawn`). The distraction branch is unchanged.

## Question

The offline raw protocol has a high false-alarm rate on alert frames and a large
spread across drivers. Does the per-session normalisation that was accepted for
distraction transfer to drowsiness when it is made **causal** (no future frames),
and does an explicit false-positive budget improve macro-F1 and FPR together?

## Frozen protocol

- Driver-level 5-fold CV, same folds and manifest as the official run.
- Score: `p_closed` from `eye_state`, `p_yawn` from `mouth_yawn`.
- Temporal smoothing: trailing moving average, 0.5 s at 3 fps (the official
  window is already trailing for window = 2).
- Causal per-session z-score:
  - expanding mean/variance over past frames, 10 s warm-up;
  - EWMA mean/variance, 15 s half-life, as a secondary transform.
- Fallback mean/std for the warm-up come from inner-validation drivers only.
- Thresholds tuned on inner-validation drivers only.
- No outer-test driver is used for any threshold, fallback statistic or choice.

## Conditions

| id | transform | threshold rule | dwell |
|---|---|---|---|
| A | raw | F1 (official) | 1 |
| B | causal expanding z | F1 | 1 |
| C | causal EWMA z | F1 | 1 |
| D | causal expanding z | F1 s.t. inner FPR <= 0.05 | 1 |
| E | causal expanding z | F1 s.t. inner FPR <= 0.10 | 1 |
| F | causal expanding z | F1 | 2, 3 |

Additional ablations: balanced-accuracy threshold (the distraction rule), and the
transductive whole-session z (upper bound only, not deployable).

**Primary:** D, because the deployment target is few false drowsy alarms and 0.05
is the strictest pre-declared budget. B is the pre-declared fallback. The choice
between B and D is made by the declared rule set (smallest FPR budget), not by the
outer-test score.

## Outcomes

1. Macro-F1, accuracy.
2. FPR = `P(pred != alert | true alert)`, reported with `alert -> drowsy` and
   `alert -> yawning` as secondary.
3. Drowsy and yawning F1 / recall.
4. Event-level drowsy/yawn detection, median lag and recovery.
5. Per-fold and per-driver dispersion.

## Decision rule

D is accepted if, relative to A, it improves macro-F1 and accuracy and reduces
FPR in the per-fold mean, and if its macro-F1 is not worse than B. Event
detection must not fall materially below A. Otherwise the causal normalisation is
reported as the explanation and D is not claimed as an improvement.

## Honesty constraints

- The transductive `z_session` result is reported only as an upper bound.
- Per-session z forces mean 0 / SD 1, so a fall in across-driver SD is structural;
  macro-F1 and FPR are the evidential metrics.
- All numbers are out-of-fold; the primary number is never tuned on test data.

## Addendum: reviewer-requested calibration phase

After the original protocol was frozen, a reviewer asked for an explicit initial
calibration phase. The following post-hoc sensitivity variants were added:

- `z_calibrated_f1` / `z_calibrated_f1_fpr05`: mean/std estimated on the first
  10 s of each session, then **frozen**;
- `z_calibrated_ewma_f1` / `z_calibrated_ewma_f1_fpr05`: same calibration, then
  **EWMA** updates with a 15 s half-life.

They are reported for transparency and are **not** used to select the primary
protocol. The primary remains `z_expanding_f1_fpr05`, which uses running
statistics as originally specified.
