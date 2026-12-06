# Real-time drowsiness decision layer (V2 multi-crop CNN)

Causal protocol: trailing 0.5 s moving average, per-session causal z-score
(expanding or EWMA) with inner-validation fallback statistics, thresholds
tuned on inner-validation drivers only, optional dwell rule. No future frame
is used. `official_raw_f1` is the existing offline protocol and is shown as
the reference. `z_session_f1_upper` is transductive and is an upper bound only.

Primary protocol (fixed before outer-test results): **z_expanding_f1_fpr05** = causal
expanding z with a per-label F1 threshold subject to an inner-validation
false-positive budget of 0.05. It is the strictest pre-declared budget and
matches the deployment target of few false drowsy alarms.

The `z_calibrated_*` rows are post-hoc sensitivity analyses requested by a
reviewer: mean/std are estimated on the first 10 s of each session and then
frozen (or continued as EWMA). They are not used to select the primary protocol.

| protocol | accuracy | macro-F1 | drowsy F1 | yawn F1 | FPR (any) | FPR (drowsy) |
|---|---:|---:|---:|---:|---:|---:|
| official_raw_f1 | 0.730 ± 0.153 | 0.650 ± 0.136 | 0.508 ± 0.102 | 0.639 ± 0.183 | 0.257 ± 0.226 | 0.156 ± 0.160 |
| raw_causal_f1 | 0.730 ± 0.153 | 0.650 ± 0.136 | 0.508 ± 0.102 | 0.639 ± 0.183 | 0.257 ± 0.226 | 0.156 ± 0.160 |
| z_expanding_f1 | 0.857 ± 0.049 | 0.777 ± 0.055 | 0.650 ± 0.100 | 0.775 ± 0.066 | 0.114 ± 0.065 | 0.083 ± 0.055 |
| z_ewma_f1 | 0.858 ± 0.056 | 0.776 ± 0.061 | 0.641 ± 0.104 | 0.777 ± 0.063 | 0.104 ± 0.078 | 0.076 ± 0.070 |
| z_expanding_balacc | 0.826 ± 0.033 | 0.740 ± 0.051 | 0.640 ± 0.110 | 0.694 ± 0.122 | 0.162 ± 0.050 | 0.098 ± 0.046 |
| z_session_f1_upper | 0.882 ± 0.052 | 0.802 ± 0.067 | 0.697 ± 0.133 | 0.781 ± 0.085 | 0.078 ± 0.058 | 0.052 ± 0.048 |
| **z_expanding_f1_fpr05** | 0.875 ± 0.029 | 0.784 ± 0.042 | 0.657 ± 0.084 | 0.775 ± 0.066 | 0.075 ± 0.020 | 0.044 ± 0.008 |
| z_expanding_f1_fpr10 | 0.864 ± 0.039 | 0.782 ± 0.048 | 0.658 ± 0.095 | 0.775 ± 0.066 | 0.102 ± 0.042 | 0.071 ± 0.034 |
| z_ewma_f1_fpr05 | 0.876 ± 0.032 | 0.782 ± 0.043 | 0.645 ± 0.084 | 0.777 ± 0.063 | 0.067 ± 0.024 | 0.039 ± 0.019 |
| z_ewma_f1_fpr10 | 0.867 ± 0.041 | 0.782 ± 0.050 | 0.653 ± 0.094 | 0.777 ± 0.063 | 0.091 ± 0.052 | 0.063 ± 0.043 |
| z_expanding_f1_dwell2 | 0.857 ± 0.041 | 0.757 ± 0.045 | 0.601 ± 0.096 | 0.759 ± 0.058 | 0.077 ± 0.049 | 0.058 ± 0.043 |
| z_expanding_f1_dwell3 | 0.852 ± 0.039 | 0.725 ± 0.048 | 0.530 ± 0.100 | 0.736 ± 0.077 | 0.051 ± 0.039 | 0.040 ± 0.034 |
| z_ewma_f1_dwell2 | 0.857 ± 0.042 | 0.751 ± 0.045 | 0.589 ± 0.082 | 0.755 ± 0.055 | 0.069 ± 0.058 | 0.051 ± 0.052 |
| z_calibrated_f1 | 0.787 ± 0.148 | 0.706 ± 0.101 | 0.552 ± 0.108 | 0.720 ± 0.097 | 0.176 ± 0.224 | 0.150 ± 0.197 |
| z_calibrated_f1_fpr05 | 0.840 ± 0.046 | 0.699 ± 0.118 | 0.475 ± 0.273 | 0.720 ± 0.097 | 0.073 ± 0.038 | 0.048 ± 0.046 |
| z_calibrated_ewma_f1 | 0.838 ± 0.056 | 0.745 ± 0.055 | 0.599 ± 0.080 | 0.740 ± 0.068 | 0.111 ± 0.073 | 0.082 ± 0.070 |
| z_calibrated_ewma_f1_fpr05 | 0.856 ± 0.040 | 0.745 ± 0.046 | 0.585 ± 0.063 | 0.740 ± 0.068 | 0.068 ± 0.011 | 0.039 ± 0.015 |

Values are mean ± sample SD (n−1) across the 5 outer folds.

## Pooled out-of-fold (all test frames concatenated)

| protocol | accuracy | macro-F1 | drowsy F1 | yawn F1 | FPR (any) |
|---|---:|---:|---:|---:|---:|
| official_raw_f1 | 0.747 | 0.658 | 0.511 | 0.634 | 0.240 |
| raw_causal_f1 | 0.747 | 0.658 | 0.511 | 0.634 | 0.240 |
| z_expanding_f1 | 0.847 | 0.775 | 0.654 | 0.771 | 0.126 |
| z_ewma_f1 | 0.847 | 0.772 | 0.641 | 0.771 | 0.119 |
| z_expanding_balacc | 0.825 | 0.750 | 0.656 | 0.709 | 0.165 |
| z_session_f1_upper | 0.872 | 0.795 | 0.701 | 0.762 | 0.090 |
| **z_expanding_f1_fpr05** | 0.869 | 0.788 | 0.676 | 0.771 | 0.079 |
| z_expanding_f1_fpr10 | 0.857 | 0.783 | 0.668 | 0.771 | 0.109 |
| z_ewma_f1_fpr05 | 0.871 | 0.786 | 0.665 | 0.771 | 0.071 |
| z_ewma_f1_fpr10 | 0.860 | 0.782 | 0.662 | 0.771 | 0.101 |
| z_expanding_f1_dwell2 | 0.847 | 0.757 | 0.607 | 0.759 | 0.088 |
| z_expanding_f1_dwell3 | 0.842 | 0.727 | 0.542 | 0.735 | 0.060 |
| z_ewma_f1_dwell2 | 0.847 | 0.750 | 0.593 | 0.753 | 0.081 |
| z_calibrated_f1 | 0.812 | 0.722 | 0.559 | 0.728 | 0.137 |
| z_calibrated_f1_fpr05 | 0.842 | 0.734 | 0.572 | 0.728 | 0.077 |
| z_calibrated_ewma_f1 | 0.826 | 0.736 | 0.581 | 0.736 | 0.125 |
| z_calibrated_ewma_f1_fpr05 | 0.848 | 0.740 | 0.577 | 0.736 | 0.070 |

## Event level (primary protocol: z_expanding_f1_fpr05)

| event | total | detected | detected rate | median lag (s) | median recovery (s) |
|---|---:|---:|---:|---:|---:|
| drowsy | 144 | 128 | 0.889 | 0.336 | 0.336 |
| yawning | 76 | 68 | 0.895 | 0.336 | 0.672 |

## Selected thresholds and fallback statistics

| fold | protocol | t_drowsy | t_yawning | fallback mean/std drowsy | fallback mean/std yawn |
|---|---|---:|---:|---|---|
| 1 | z_expanding_f1_fpr05 | 1.33 | 1.67 | 0.379 / 0.172 | 0.449 / 0.154 |
| 2 | z_expanding_f1_fpr05 | 1.58 | 1.49 | 0.344 / 0.163 | 0.420 / 0.182 |
| 3 | z_expanding_f1_fpr05 | 1.18 | 1.24 | 0.513 / 0.180 | 0.326 / 0.200 |
| 4 | z_expanding_f1_fpr05 | 1.61 | 1.75 | 0.278 / 0.198 | 0.416 / 0.184 |
| 5 | z_expanding_f1_fpr05 | 1.51 | 1.92 | 0.269 / 0.163 | 0.558 / 0.165 |

## Decision-layer latency

One causal pass over 6838 out-of-fold frames: 1.4 µs/frame mean, 1.5 µs/frame p95 (smoothing + causal z + threshold + dwell). This is added to the unchanged V2 model latency.

## End-to-end real-time check (V2 multi-crop, CPU)

Video segment: 300 frames at 29.76 fps (budget 33.6 ms/frame). Total 31.0 ms mean / 34.2 ms p95; model 28.4 ms p50. Achieved 32.2 fps (real-time factor 1.08). The decision layer adds ~1 µs/frame, so the budget is set by the CNN.

## Reproduce

```powershell
cd deep-learning-model
..\venv-dl\Scripts\python.exe src\drowsiness_realtime_eval.py
..\venv-dl\Scripts\python.exe src\wfml_realtime.py --frames 300 --output experiments\whole_frame_multilabel\results\drowsiness_realtime\realtime_end_to_end.json
..\venv-dl\Scripts\python.exe src\drowsiness_realtime_predict.py --video clip.mp4 --fold 4
```
