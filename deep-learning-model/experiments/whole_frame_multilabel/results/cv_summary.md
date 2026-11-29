# Subject-independent 5-fold CV: mean ± sample SD

Protocol: driver-level 5-fold cross-validation (`folds.json`), 14 drivers.
All sessions/recordings/frames of a driver stay in one fold; each fold has 2–3
outer-test drivers. Inner-validation drivers are disjoint from the outer-test
drivers and are used only to pick thresholds. No test driver is used for any
threshold or fusion weight. SD is the sample SD (n−1); it is computed across
folds or across held-out drivers, never across frames.

## 1. Primary protocol (raw), per fold (n = 5)

| Model | State accuracy | State macro-F1 | Distraction macro-F1 |
|---|---:|---:|---:|
| Whole frame CNN | 0.565 ± 0.289 | 0.400 ± 0.163 | 0.619 ± 0.135 |
| Multi crop CNN | 0.730 ± 0.153 | 0.650 ± 0.136 | 0.578 ± 0.090 |
| Majority baseline | 0.767 ± 0.065 | 0.289 ± 0.014 | 0.373 ± 0.007 |

## 2. Primary protocol (raw), per driver (out-of-fold predictions; n = 13 state, 14 distraction)

Each driver is evaluated only on the fold where it was held out. The holdout
rotates, so every one of the 14 drivers is an outer-test driver exactly once;
this is not a single fixed holdout set.

| Model | State accuracy | State macro-F1 | Distraction macro-F1 |
|---|---:|---:|---:|
| Whole frame CNN | 0.568 ± 0.289 | 0.380 ± 0.191 | 0.617 ± 0.157 |
| Multi crop CNN | 0.759 ± 0.167 | 0.668 ± 0.142 | 0.567 ± 0.139 |
| Majority baseline | 0.772 ± 0.083 | 0.290 ± 0.018 | 0.373 ± 0.014 |

The majority baseline is the most frequent class of each task: alert for state
(76% of rows) and distracted for distraction (59%). Its macro-F1 is not zero,
because the majority class still has a non-trivial F1; the minority classes have
F1 = 0. Compare the models against this row, not against 0.

## 3. Post-hoc sensitivity: per-session z-score

This condition is **not** the primary protocol. It is transductive (it uses the
score mean/SD of the whole session, including future frames) and it is applied
after inference. Because z-scoring forces mean 0 / SD 1 in every session, its SD
is smaller by construction and is **not comparable** to the raw SD. Read the
mean only, and compare it with the raw paired difference.

| Model | State accuracy per fold (n = 5) | State accuracy per driver (n = 13) |
|---|---:|---:|
| Whole frame CNN | 0.721 ± 0.061 | 0.721 ± 0.077 |
| Multi crop CNN | 0.882 ± 0.052 | 0.889 ± 0.048 |

Paired difference (norm − raw) for state accuracy:

| Model | Per fold | Per driver |
|---|---:|---:|
| Whole frame CNN | +0.156 ± 0.236 (3/5 folds improve) | +0.153 ± 0.242 (10/13 improve) |
| Multi crop CNN | +0.152 ± 0.173 (5/5 folds improve) | +0.130 ± 0.174 (10/13 improve) |

Caveat: the Whole-frame normalised mean (0.721) remains below the majority
baseline (0.767 per fold / 0.772 per driver). The Multi-crop normalised mean
(0.882 / 0.889) is above it.

## 4. Why the raw SD is the fair ±

The raw per-fold/per-driver spread is the actual subject-generalisation
variability of the official pipeline. The normalised SD mixes in a mathematical
artefact: every session is rescaled to the same mean and SD. An unconditional
"always alert" predictor already has SD 0.065 per fold and 0.083 per driver, so
"Criterion 1: SD falls" cannot distinguish a model from a constant predictor.
That is why the ± reported as the main result is the raw one.
