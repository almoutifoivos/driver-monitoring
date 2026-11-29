# Pre-registration: per-session score normalisation for per-driver state accuracy

**Status:** frozen before the evaluation run.
**Scope:** Whole frame CNN (`wfml`) and the Multi crop CNN baseline (`v2`).
**Type:** sensitivity analysis. The official raw per-driver numbers stay as the
primary result; this run adds a second, clearly-labelled condition.

## Question

The raw per-driver state accuracy varies from 0.09 to 0.93. How much of that
spread is a per-session score offset rather than genuine per-driver difficulty?

## What is held fixed (identical to the official protocol)

- Driver-level 5-fold split from `folds.json`.
- Per-fold trained heads loaded from
  `experiments/whole_frame_multilabel/checkpoints/{arm}/...` (no retraining).
- Cached backbone features; 0.5 s per-session moving-average smoothing
  (`WINDOW = round(0.5 * 3) = 2` samples).
- Thresholds tuned **only on the inner-validation drivers** of each fold.
- Per-label threshold objective: maximum F1.
- State derivation with yawning priority:
  `yawning` if score_yawning >= t_yawning, else `drowsy` if
  score_drowsy >= t_drowsy, else `alert`.
- Evaluation rows: `task == "state"`, non-empty true state and prediction.

## The single change: per-session score normalisation

For each label (`drowsy`, `yawning`) and each session independently:

    z = (s - mean_session(s)) / std_session(s)

where `s` is the smoothed score of that session. Consequences:

- Uses **model outputs only**. No label, no ground truth, no test accuracy is
  read at any point. An assertion in the script enforces this.
- The normalisation is applied identically to inner-validation and test
  sessions; there is no per-driver tuning.
- If a session has fewer than 10 scored rows, or `std < 1e-4`, it is left
  unmodified (guards degenerate sessions).

## Threshold search grid (scale-matched, fixed in advance)

- Raw scores: `0.01 … 0.99`, step `0.01` (the existing grid).
- z-scores: `-5.00 … 5.00`, step `0.01`.
- The grid is chosen to cover the range of the score, not by looking at results.

## Known assumption and limitation (stated up front)

Per-session standardisation is transductive: it uses the unlabeled score
distribution of the session being evaluated. It is label-free, but it is not
causal. A session that is almost entirely one class can have its real signal
partly removed by this step. If that happens, it will show up as a worse
normalised result and will be reported as-is. A causal calibration-window
variant is out of scope for this run.

## Outcomes that will be reported, all of them

1. Per-driver state accuracy and macro-F1: raw and normalised.
2. Mean, SD and min–max across drivers for both conditions.
3. Per-fold accuracy for both conditions.
4. Threshold-free per-driver ranking quality (drowsy/yawning AP and AUROC) from
   the official raw scores, as an independent check.
5. A reproduction check: the raw condition recomputed here must match
   `requested_per_driver.csv` to < 0.01 absolute before any normalised number is
   trusted.

## Decision rule (fixed before seeing the result)

The normalisation is judged to "explain" the spread only if both hold:

- the across-driver SD of accuracy falls, and
- the normalised per-driver accuracy agrees better with the threshold-free AP
  ranking than the raw accuracy does.

Otherwise the conclusion is that normalisation does not explain the spread.
No alternative normalisation, grid, or window will be tried in this run.

## Addendum: distraction extension

The same per-session z-score and threshold search are applied to the distraction
output (`alert` vs `distracted`). The score is the smoothed distracted
probability for WF-ML and the smoothed eye + mouth fusion score for V2; a single
V2 fusion weight is kept from the official run, and only the z-score threshold is
retuned on the inner-validation drivers. This is a secondary sensitivity result
and does not change the official distraction numbers.
