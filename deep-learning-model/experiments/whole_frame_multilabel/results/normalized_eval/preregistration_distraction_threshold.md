# Pre-registration: distraction threshold objective

**Status:** frozen before the run.
**Scope:** the distraction branch only (alert vs distracted). State is unchanged.

## Question

The near-chance distraction sessions are mostly over-prediction: the model calls
"distracted" for 75-100% of frames on balanced sessions. Is that a score-scale
problem, a threshold-objective problem, or both?

## Conditions (2 x 2)

| | F1 threshold (official) | balanced-accuracy threshold |
|---|---|---|
| raw smoothed score | A (reproduction) | B |
| per-session z-score | C | **D (primary)** |

- **A** must reproduce the official per-driver distraction macro-F1 to < 0.01.
- **D** is the proposed fix: per-session z-score + threshold chosen for
  balanced accuracy, which matches the two-class error the near-chance sessions
  are dominated by.
- B and C isolate whether the gain comes from the normalisation or the objective.

## Frozen protocol

- Threshold tuned on **inner-validation drivers only**, per fold.
- Grids: raw `0.01 ... 0.99` step 0.01; z `-5.00 ... 5.00` step 0.01.
- Tie-break: first maximum on the grid (same rule as the existing code).
- Normalisation: per-session z-score of the smoothed score, label-free, with
  `std < 1e-4` and `< 10` rows left unmodified.
- Multi crop CNN: the fusion weight stays at the officially tuned value; only
  the threshold changes. This isolates the threshold effect.
- No test driver is used for any threshold or weight.

## Outcomes

1. Number of sessions with accuracy in 0.45-0.55 (the teacher's complaint).
2. Mean per-session accuracy and per-session MCC.
3. Pooled MCC and predicted distracted rate.
4. Per-driver mean macro-F1.

## Decision rule

The fix is accepted only if **D** reduces the near-chance session count relative
to **C** and to **A**, without lowering mean per-session MCC. Otherwise the
threshold objective is not the explanation and the limitation is reported as
representation/labels.
