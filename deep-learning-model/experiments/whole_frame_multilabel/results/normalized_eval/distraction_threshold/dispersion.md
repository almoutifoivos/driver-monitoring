# Distraction threshold: mean ± sample SD (n-1)

Raw + F1 is the official protocol. z + BalAcc was pre-registered as the proposed fix; it also changes the threshold objective to balanced accuracy, so its gain is not attributable to normalization alone.

## Whole frame CNN

| condition | macro-F1 (drivers) | macro-F1 (folds) | accuracy (drivers) | MCC (drivers) |
|---|---:|---:|---:|---:|
| raw + F1 | 0.617 ± 0.157 | 0.619 ± 0.135 | 0.683 ± 0.087 | 0.350 ± 0.208 |
| raw + BalAcc | 0.645 ± 0.110 | 0.651 ± 0.038 | 0.672 ± 0.081 | 0.417 ± 0.126 |
| z + F1 | 0.657 ± 0.053 | 0.649 ± 0.060 | 0.701 ± 0.036 | 0.362 ± 0.074 |
| z + BalAcc | 0.704 ± 0.043 | 0.703 ± 0.032 | 0.707 ± 0.042 | 0.448 ± 0.082 |

## Multi crop CNN

| condition | macro-F1 (drivers) | macro-F1 (folds) | accuracy (drivers) | MCC (drivers) |
|---|---:|---:|---:|---:|
| raw + F1 | 0.567 ± 0.139 | 0.578 ± 0.090 | 0.662 ± 0.076 | 0.292 ± 0.164 |
| raw + BalAcc | 0.649 ± 0.097 | 0.669 ± 0.054 | 0.678 ± 0.078 | 0.405 ± 0.108 |
| z + F1 | 0.648 ± 0.044 | 0.648 ± 0.031 | 0.696 ± 0.034 | 0.349 ± 0.073 |
| z + BalAcc | 0.702 ± 0.039 | 0.704 ± 0.023 | 0.706 ± 0.040 | 0.419 ± 0.075 |

