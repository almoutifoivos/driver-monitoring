# Per-session normalised state and distraction evaluation

Protocol: `preregistration.md`. Raw = official rule; norm = per-session z-score.
Thresholds tuned on inner-validation drivers only in both conditions.
The distraction score is normalised with the same per-session rule.
Values are mean ± sample SD (n−1) across drivers.
Raw is the primary protocol. The normalised SD is not comparable: per-session z-scoring
forces mean 0 / SD 1, so the across-driver SD falls by construction.
Always-alert baseline: 0.767 ± 0.065 (folds), 0.772 ± 0.083 (drivers).

## Whole frame CNN

| metric across drivers | raw | normalised |
|---|---:|---:|
| Accuracy mean ± sample SD (n−1) | 0.568 ± 0.289 | 0.721 ± 0.077 |
| Accuracy min–max | 0.094–0.895 | 0.615–0.890 |
| Macro-F1 mean ± sample SD (n−1) | 0.380 ± 0.191 | 0.538 ± 0.114 |
| Macro-F1 min–max | 0.068–0.655 | 0.289–0.736 |
| Drowsy recall mean ± sample SD (n−1) | 0.400 ± 0.357 | 0.484 ± 0.187 |
| Drowsy recall min–max | 0.000–1.000 | 0.000–0.712 |
| Yawn recall mean ± sample SD (n−1) | 0.356 ± 0.324 | 0.420 ± 0.224 |
| Yawn recall min–max | 0.000–1.000 | 0.051–0.846 |

Per-driver accuracy:

| driver | fold | n | raw | norm | Δ | AP drowsy | AP yawn |
|---|---:|---:|---:|---:|---:|---:|---:|
| gC_13 | 2 | 416 | 0.094 | 0.615 | +0.522 | 0.030 | 0.498 |
| gC_14 | 2 | 479 | 0.142 | 0.678 | +0.536 | 0.394 | 0.207 |
| gZ_33 | 2 | 961 | 0.169 | 0.686 | +0.517 | 0.442 | 0.236 |
| gF_23 | 1 | 944 | 0.324 | 0.637 | +0.313 | 0.321 | 0.391 |
| gB_10 | 3 | 927 | 0.577 | 0.762 | +0.185 | 0.633 | 0.333 |
| gE_29 | 3 | 407 | 0.580 | 0.639 | +0.059 | 0.590 | 0.822 |
| gA_1 | 1 | 431 | 0.643 | 0.673 | +0.030 | 0.283 | 0.461 |
| gB_7 | 3 | 410 | 0.715 | 0.771 | +0.056 | 0.623 | 0.766 |
| gZ_36 | 4 | 355 | 0.747 | 0.775 | +0.028 | 0.487 | 0.664 |
| gZ_37 | 5 | 365 | 0.805 | 0.784 | -0.022 | 0.660 | 0.732 |
| gB_9 | 4 | 386 | 0.826 | 0.751 | -0.075 | 0.619 | 0.644 |
| gA_5 | 5 | 356 | 0.865 | 0.890 | +0.025 | 0.572 | 0.886 |
| gB_6 | 5 | 401 | 0.895 | 0.711 | -0.185 | 0.486 | 0.438 |

### Distraction (alert vs distracted)

| metric across drivers | raw | normalised |
|---|---:|---:|
| Accuracy mean ± sample SD (n−1) | 0.683 ± 0.086 | 0.701 ± 0.036 |
| Macro-F1 mean ± sample SD (n−1) | 0.617 ± 0.157 | 0.657 ± 0.053 |
| Distracted recall mean ± sample SD (n−1) | 0.786 ± 0.212 | 0.870 ± 0.071 |

Per-driver scores:

| driver | fold | n | acc raw | acc norm | macro-F1 raw | macro-F1 norm | pred. rate raw | pred. rate norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gE_29 | 3 | 2485 | 0.525 | 0.698 | 0.494 | 0.638 | 0.143 | 0.798 |
| gA_5 | 5 | 2349 | 0.560 | 0.683 | 0.366 | 0.656 | 0.994 | 0.720 |
| gF_23 | 1 | 5449 | 0.594 | 0.635 | 0.421 | 0.517 | 0.967 | 0.915 |
| gA_1 | 1 | 2416 | 0.623 | 0.699 | 0.384 | 0.614 | 1.000 | 0.845 |
| gB_6 | 5 | 2579 | 0.633 | 0.705 | 0.471 | 0.663 | 0.960 | 0.758 |
| gC_14 | 2 | 2360 | 0.665 | 0.648 | 0.620 | 0.626 | 0.733 | 0.633 |
| gZ_33 | 2 | 5094 | 0.704 | 0.671 | 0.698 | 0.658 | 0.555 | 0.603 |
| gC_13 | 2 | 2288 | 0.707 | 0.684 | 0.705 | 0.674 | 0.548 | 0.643 |
| gE_28 | 4 | 2230 | 0.708 | 0.730 | 0.664 | 0.663 | 0.695 | 0.781 |
| gB_9 | 4 | 2276 | 0.743 | 0.743 | 0.742 | 0.719 | 0.345 | 0.714 |
| gB_10 | 3 | 2769 | 0.745 | 0.705 | 0.745 | 0.643 | 0.386 | 0.786 |
| gZ_37 | 5 | 2352 | 0.756 | 0.709 | 0.743 | 0.679 | 0.637 | 0.710 |
| gB_7 | 3 | 2358 | 0.775 | 0.733 | 0.769 | 0.714 | 0.625 | 0.717 |
| gZ_36 | 4 | 2625 | 0.824 | 0.769 | 0.815 | 0.731 | 0.600 | 0.750 |

## Multi crop CNN

| metric across drivers | raw | normalised |
|---|---:|---:|
| Accuracy mean ± sample SD (n−1) | 0.759 ± 0.167 | 0.889 ± 0.048 |
| Accuracy min–max | 0.368–0.933 | 0.792–0.959 |
| Macro-F1 mean ± sample SD (n−1) | 0.668 ± 0.142 | 0.791 ± 0.081 |
| Macro-F1 min–max | 0.334–0.829 | 0.669–0.913 |
| Drowsy recall mean ± sample SD (n−1) | 0.660 ± 0.301 | 0.717 ± 0.133 |
| Drowsy recall min–max | 0.055–0.969 | 0.433–0.910 |
| Yawn recall mean ± sample SD (n−1) | 0.868 ± 0.138 | 0.869 ± 0.090 |
| Yawn recall min–max | 0.483–1.000 | 0.669–1.000 |

Per-driver accuracy:

| driver | fold | n | raw | norm | Δ | AP drowsy | AP yawn |
|---|---:|---:|---:|---:|---:|---:|---:|
| gB_9 | 4 | 386 | 0.368 | 0.959 | +0.591 | 0.944 | 0.914 |
| gZ_33 | 2 | 961 | 0.543 | 0.799 | +0.256 | 0.632 | 0.864 |
| gZ_36 | 4 | 355 | 0.642 | 0.927 | +0.284 | 0.861 | 0.995 |
| gC_14 | 2 | 479 | 0.693 | 0.893 | +0.200 | 0.914 | 1.000 |
| gF_23 | 1 | 944 | 0.709 | 0.792 | +0.084 | 0.414 | 0.942 |
| gE_29 | 3 | 407 | 0.740 | 0.904 | +0.165 | 0.950 | 0.978 |
| gZ_37 | 5 | 365 | 0.816 | 0.915 | +0.099 | 0.928 | 0.999 |
| gB_7 | 3 | 410 | 0.851 | 0.885 | +0.034 | 0.853 | 0.970 |
| gB_10 | 3 | 927 | 0.874 | 0.872 | -0.002 | 0.887 | 0.976 |
| gA_1 | 1 | 431 | 0.898 | 0.882 | -0.016 | 0.822 | 0.952 |
| gB_6 | 5 | 401 | 0.900 | 0.913 | +0.012 | 0.469 | 1.000 |
| gC_13 | 2 | 416 | 0.906 | 0.880 | -0.026 | 0.610 | 0.968 |
| gA_5 | 5 | 356 | 0.933 | 0.938 | +0.006 | 0.947 | 1.000 |

### Distraction (alert vs distracted)

| metric across drivers | raw | normalised |
|---|---:|---:|
| Accuracy mean ± sample SD (n−1) | 0.662 ± 0.076 | 0.696 ± 0.034 |
| Macro-F1 mean ± sample SD (n−1) | 0.567 ± 0.139 | 0.648 ± 0.044 |
| Distracted recall mean ± sample SD (n−1) | 0.879 ± 0.187 | 0.888 ± 0.033 |

Per-driver scores:

| driver | fold | n | acc raw | acc norm | macro-F1 raw | macro-F1 norm | pred. rate raw | pred. rate norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gZ_36 | 4 | 2625 | 0.548 | 0.657 | 0.536 | 0.591 | 0.219 | 0.777 |
| gB_7 | 3 | 2358 | 0.560 | 0.700 | 0.392 | 0.666 | 0.981 | 0.773 |
| gZ_33 | 2 | 5094 | 0.606 | 0.671 | 0.427 | 0.608 | 0.970 | 0.810 |
| gC_14 | 2 | 2360 | 0.611 | 0.656 | 0.380 | 0.573 | 1.000 | 0.831 |
| gB_6 | 5 | 2579 | 0.614 | 0.724 | 0.446 | 0.694 | 0.957 | 0.717 |
| gC_13 | 2 | 2288 | 0.617 | 0.656 | 0.533 | 0.613 | 0.887 | 0.797 |
| gA_1 | 1 | 2416 | 0.632 | 0.700 | 0.416 | 0.641 | 0.986 | 0.782 |
| gF_23 | 1 | 5449 | 0.648 | 0.687 | 0.563 | 0.644 | 0.863 | 0.767 |
| gA_5 | 5 | 2349 | 0.685 | 0.672 | 0.665 | 0.652 | 0.687 | 0.682 |
| gB_9 | 4 | 2276 | 0.733 | 0.684 | 0.733 | 0.649 | 0.447 | 0.736 |
| gE_29 | 3 | 2485 | 0.736 | 0.714 | 0.688 | 0.653 | 0.786 | 0.812 |
| gB_10 | 3 | 2769 | 0.737 | 0.710 | 0.678 | 0.644 | 0.798 | 0.800 |
| gZ_37 | 5 | 2352 | 0.759 | 0.742 | 0.729 | 0.717 | 0.741 | 0.707 |
| gE_28 | 4 | 2230 | 0.785 | 0.768 | 0.756 | 0.724 | 0.682 | 0.735 |

## Reproduction check

Max |raw accuracy − official per-driver accuracy| = 0.0000.
Max |raw distraction macro-F1 − official per-driver macro-F1| = 0.0000.
The raw condition must reproduce the official table before the normalised numbers are read.

## Pre-registered decision rule

Criterion 1: across-driver SD of accuracy must fall.
Criterion 2: normalised accuracy must agree better with threshold-free AP.
Mean AP = mean of per-driver drowsy AP and yawn AP.

| arm | SD raw (n−1) | SD norm (n−1) | criterion 1 | r(acc, AP) raw | r(acc, AP) norm | criterion 2 |
|---|---:|---:|:---:|---:|---:|:---:|
| Whole frame CNN | 0.289 | 0.077 | yes | 0.784 | 0.687 | no |
| Multi crop CNN | 0.167 | 0.048 | yes | 0.020 | 0.699 | yes |

**Pre-registered verdict.** The rule requires both criteria. Whole frame CNN: does not explain the spread; Multi crop CNN: explains the spread.
Criterion 1 is structural, not evidential: per-session z-scoring forces mean 0 / SD 1, so the across-driver SD falls by construction. The always-alert baseline has SD 0.083 per driver (mean 0.772), so criterion 1 alone cannot distinguish the model from a constant predictor.

Rank (Spearman) version of the same correlation:

| arm | raw | normalised |
|---|---:|---:|
| Whole frame CNN | 0.714 | 0.670 |
| Multi crop CNN | 0.055 | 0.577 |

## Post-hoc diagnostics (descriptive; not part of the decision rule)

Predicted-label rate and pooled confusion matrix, to check whether the
normalised gain is only a shift toward the majority class.

### Whole frame CNN

| condition | alert | drowsy | yawning | true alert | true drowsy | true yawning |
|---|---:|---:|---:|---:|---:|---:|
| raw | 0.505 | 0.311 | 0.183 | 0.761 | 0.155 | 0.085 |
| normalised | 0.715 | 0.200 | 0.085 | 0.761 | 0.155 | 0.085 |

Pooled confusion (raw), rows = true, columns = predicted:

| true \ pred | alert | drowsy | yawning |
|---|---:|---:|---:|
| alert | 2761 | 1563 | 878 |
| drowsy | 491 | 445 | 121 |
| yawning | 203 | 121 | 255 |

Pooled confusion (normalised), rows = true, columns = predicted:

| true \ pred | alert | drowsy | yawning |
|---|---:|---:|---:|
| alert | 4120 | 757 | 325 |
| drowsy | 472 | 536 | 49 |
| yawning | 295 | 74 | 210 |

#### Whole frame CNN distraction

| condition | predicted distracted rate | true distracted rate |
|---|---:|---:|
| raw | 0.671 | 0.594 |
| normalised | 0.746 | 0.594 |

### Multi crop CNN

| condition | alert | drowsy | yawning | true alert | true drowsy | true yawning |
|---|---:|---:|---:|---:|---:|---:|
| raw | 0.635 | 0.217 | 0.148 | 0.761 | 0.155 | 0.085 |
| normalised | 0.742 | 0.158 | 0.100 | 0.761 | 0.155 | 0.085 |

Pooled confusion (raw), rows = true, columns = predicted:

| true \ pred | alert | drowsy | yawning |
|---|---:|---:|---:|
| alert | 3954 | 807 | 441 |
| drowsy | 342 | 650 | 65 |
| yawning | 47 | 28 | 504 |

Pooled confusion (normalised), rows = true, columns = predicted:

| true \ pred | alert | drowsy | yawning |
|---|---:|---:|---:|
| alert | 4733 | 311 | 158 |
| drowsy | 265 | 749 | 43 |
| yawning | 78 | 21 | 480 |

#### Multi crop CNN distraction

| condition | predicted distracted rate | true distracted rate |
|---|---:|---:|
| raw | 0.803 | 0.594 |
| normalised | 0.770 | 0.594 |

