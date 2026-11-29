# Requested statistics: Whole frame CNN vs Multi crop CNN

## Protocol

- Driver-level 5-fold cross-validation; each fold uses 2–3 outer-test drivers and 2 inner-validation drivers.
- Every driver is an outer-test driver exactly once. Per-driver metrics use only that driver's out-of-fold predictions.
- Sampling: 3 fps; thresholds/fusion selected only on inner validation.
- Hardware: AMD Ryzen 5 5600 (6C/12T, 3.5 GHz), 32 GB DDR4, Windows 11, PyTorch 2.15.0+cpu, 6 threads (CPU-only).
- Labels: drowsy = closure ≥0.8 s; yawning = yawn interval with MAR > 0.30; distracted = DMD action/gaze labels; alert = none of the above.

Values are mean ± sample SD (n−1) across the 5 outer folds. Per-fold means can differ from pooled metrics because AP/accuracy are not linear over folds.

## 1. Mean ± sample SD across folds

| Metric | Whole frame CNN | Multi crop CNN |
|---|---:|---:|
| State accuracy | 0.565 ± 0.289 | 0.730 ± 0.153 |
| State macro-F1 | 0.400 ± 0.163 | 0.650 ± 0.136 |
| Drowsy F1 | 0.334 ± 0.126 | 0.526 ± 0.120 |
| Drowsy AP | 0.419 ± 0.139 | 0.763 ± 0.170 |
| Yawn F1 | 0.293 ± 0.138 | 0.742 ± 0.206 |
| Yawn AP | 0.404 ± 0.152 | 0.942 ± 0.027 |
| Distraction accuracy | 0.678 ± 0.059 | 0.660 ± 0.033 |
| Distraction macro-F1 | 0.619 ± 0.135 | 0.578 ± 0.090 |
| Distraction MCC | 0.337 ± 0.163 | 0.298 ± 0.092 |
| Distraction FPR | 0.489 ± 0.358 | 0.651 ± 0.286 |
| Distracted F1 | 0.744 ± 0.044 | 0.752 ± 0.032 |
| Distracted AP | 0.861 ± 0.025 | 0.849 ± 0.014 |

## 2. Mean ± sample SD across drivers

| Metric | Whole frame CNN | Multi crop CNN |
|---|---:|---:|
| State accuracy | 0.568 ± 0.289 | 0.759 ± 0.167 |
| State macro-F1 | 0.380 ± 0.191 | 0.668 ± 0.142 |
| Drowsy F1 | 0.296 ± 0.218 | 0.506 ± 0.238 |
| Drowsy AP | 0.472 ± 0.181 | 0.787 ± 0.189 |
| Yawn F1 | 0.281 ± 0.227 | 0.802 ± 0.192 |
| Yawn AP | 0.544 ± 0.224 | 0.966 ± 0.040 |
| Distraction accuracy | 0.683 ± 0.087 | 0.662 ± 0.076 |
| Distraction macro-F1 | 0.617 ± 0.157 | 0.567 ± 0.139 |
| Distraction MCC | 0.350 ± 0.208 | 0.292 ± 0.164 |
| Distraction FPR | 0.464 ± 0.366 | 0.645 ± 0.311 |
| Distracted F1 | 0.736 ± 0.112 | 0.748 ± 0.090 |
| Distracted AP | 0.893 ± 0.039 | 0.871 ± 0.033 |

## 2b. Reference baseline: majority class

| Scope | State accuracy | State macro-F1 | Distraction macro-F1 |
|---|---:|---:|---:|
| Per fold | 0.767 ± 0.065 | 0.289 ± 0.014 | 0.373 ± 0.007 |
| Per driver | 0.772 ± 0.083 | 0.290 ± 0.018 | 0.373 ± 0.014 |

The baseline uses no model: it predicts the most frequent class of each task (alert for state, distracted for distraction). Its macro-F1 is non-zero because the majority class still has a non-trivial F1; the minority classes have F1 = 0. The state and distraction tables must be read against this reference.


## 3. Pooled out-of-fold metrics

Metrics computed after concatenating all out-of-fold predictions (the values shown in the main results table).

| Metric | Whole frame CNN | Multi crop CNN |
|---|---:|---:|
| State accuracy | 0.506 | 0.747 |
| State macro-F1 | 0.398 | 0.658 |
| Drowsy F1 | 0.270 | 0.512 |
| Drowsy AP | 0.277 | 0.709 |
| Yawn F1 | 0.315 | 0.746 |
| Yawn AP | 0.264 | 0.899 |
| Distraction accuracy | 0.678 | 0.657 |
| Distraction macro-F1 | 0.654 | 0.592 |
| Distraction MCC | 0.316 | 0.255 |
| Distraction FPR | 0.492 | 0.681 |
| Distracted F1 | 0.746 | 0.754 |
| Distracted AP | 0.843 | 0.826 |

## 4. Pooled confusion matrices

Counts and row-normalized percentages. State: alert / drowsy / yawning. Distraction: alert / distracted.

### Whole frame CNN

State:

| true \ pred | alert | drowsy | yawning |
|---|---:|---:|---:|
| alert | 2761 | 1563 | 878 |
| drowsy | 491 | 445 | 121 |
| yawning | 203 | 121 | 255 |

Distraction:

| true \ pred | alert | distracted |
|---|---:|---:|
| alert | 8165 | 7905 |
| distracted | 4855 | 18705 |

### Multi crop CNN

State:

| true \ pred | alert | drowsy | yawning |
|---|---:|---:|---:|
| alert | 3954 | 807 | 441 |
| drowsy | 342 | 650 | 65 |
| yawning | 47 | 28 | 504 |

Distraction:

| true \ pred | alert | distracted |
|---|---:|---:|
| alert | 5134 | 10936 |
| distracted | 2664 | 20896 |

## 5. Distraction sessions near chance (accuracy 0.45–0.55)

Total rows: 24 — Whole frame CNN: 11, Multi crop CNN: 13

| Arm | Session | n | positives | accuracy | macro-F1 | MCC | majority baseline |
|---|---|---:|---:|---:|---:|---:|---:|
| Multi crop CNN | `dmd/gC/13/s3/gC_13_s3_2019-03-12T10;06;34+01;00` | 182 | 33 | 0.451 | 0.437 | 0.153 | 0.819 |
| Multi crop CNN | `dmd/gZ/33/s6/gZ_33_s6_2019-04-04T09;36;00+02;00` | 181 | 79 | 0.453 | 0.336 | 0.114 | 0.564 |
| Multi crop CNN | `dmd/gZ/33/s1/gZ_33_s1_2019-04-08T10;08;19+02;00` | 756 | 323 | 0.475 | 0.391 | 0.174 | 0.573 |
| Multi crop CNN | `dmd/gA/1/s6/gA_1_s6_2019-03-08T09;15;15+01;00` | 190 | 89 | 0.479 | 0.356 | 0.049 | 0.532 |
| Multi crop CNN | `dmd/gF/23/s1/gF_23_s1_2019-03-05T10;17;36+01;00` | 676 | 299 | 0.481 | 0.432 | 0.061 | 0.558 |
| Multi crop CNN | `dmd/gF/23/s6/gF_23_s6_2019-03-05T10;05;07+01;00` | 208 | 96 | 0.481 | 0.437 | 0.013 | 0.538 |
| Multi crop CNN | `dmd/gC/13/s1/gC_13_s1_2019-03-04T10;26;12+01;00` | 714 | 303 | 0.486 | 0.421 | 0.170 | 0.576 |
| Multi crop CNN | `dmd/gB/6/s1/gB_6_s1_2019-03-11T13;55;14+01;00` | 674 | 303 | 0.491 | 0.411 | 0.124 | 0.550 |
| Multi crop CNN | `dmd/gA/5/s6/gA_5_s6_2019-03-08T10;40;35+01;00` | 232 | 101 | 0.491 | 0.491 | 0.004 | 0.565 |
| Multi crop CNN | `dmd/gB/10/s3/gB_10_s3_2019-03-12T10;40;46+01;00` | 187 | 63 | 0.503 | 0.488 | 0.318 | 0.663 |
| Multi crop CNN | `dmd/gC/14/s1/gC_14_s1_2019-03-04T11;56;20+01;00` | 666 | 337 | 0.508 | 0.339 | 0.039 | 0.506 |
| Multi crop CNN | `dmd/gF/23/s3/gF_23_s3_2019-03-11T09;31;59+01;00` | 183 | 39 | 0.508 | 0.499 | 0.242 | 0.787 |
| Multi crop CNN | `dmd/gA/1/s1/gA_1_s1_2019-03-08T09;31;15+01;00` | 677 | 337 | 0.520 | 0.386 | 0.127 | 0.502 |
| Whole frame CNN | `dmd/gE/29/s2/gE_29_s2_2019-03-15T13;42;24+01;00` | 1388 | 1031 | 0.455 | 0.453 | 0.281 | 0.743 |
| Whole frame CNN | `dmd/gB/6/s1/gB_6_s1_2019-03-11T13;55;14+01;00` | 674 | 303 | 0.458 | 0.328 | 0.086 | 0.550 |
| Whole frame CNN | `dmd/gA/1/s6/gA_1_s6_2019-03-08T09;15;15+01;00` | 190 | 89 | 0.468 | 0.319 | 0.000 | 0.532 |
| Whole frame CNN | `dmd/gF/23/s6/gF_23_s6_2019-03-05T10;05;07+01;00` | 208 | 96 | 0.476 | 0.345 | 0.112 | 0.538 |
| Whole frame CNN | `dmd/gF/23/s1/gF_23_s1_2019-03-05T09;23;45+01;00` | 616 | 297 | 0.482 | 0.336 | -0.004 | 0.518 |
| Whole frame CNN | `dmd/gF/23/s1/gF_23_s1_2019-03-05T10;17;36+01;00` | 676 | 299 | 0.497 | 0.447 | 0.112 | 0.558 |
| Whole frame CNN | `dmd/gB/6/s3/gB_6_s3_2019-03-13T13;41;02+01;00` | 195 | 41 | 0.497 | 0.494 | 0.308 | 0.790 |
| Whole frame CNN | `dmd/gE/28/s6/gE_28_s6_2019-03-15T10;06;08+01;00` | 205 | 79 | 0.498 | 0.457 | 0.281 | 0.615 |
| Whole frame CNN | `dmd/gA/1/s1/gA_1_s1_2019-03-08T09;31;15+01;00` | 677 | 337 | 0.498 | 0.332 | 0.000 | 0.502 |
| Whole frame CNN | `dmd/gF/23/s1/gF_23_s1_2019-03-04T16;21;10+01;00` | 728 | 376 | 0.525 | 0.390 | 0.046 | 0.516 |
| Whole frame CNN | `dmd/gC/14/s6/gC_14_s6_2019-03-04T11;43;03+01;00` | 316 | 142 | 0.525 | 0.521 | 0.042 | 0.551 |
