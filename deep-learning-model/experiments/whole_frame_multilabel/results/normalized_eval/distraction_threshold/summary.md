# Distraction threshold experiment

Protocol: `preregistration_distraction_threshold.md`. Thresholds tuned on inner-validation drivers only. Multi crop fusion weight fixed at the official value.

Reproduction: max |raw+F1 per-driver macro-F1 - official| = 0.0000

## Whole frame CNN

| condition | near-chance | mean session acc | mean session MCC | pooled MCC | pred rate | per-driver macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| raw + F1 | 11/65 | 0.629 | 0.274 | 0.316 | 0.671 | 0.617 |
| raw + BalAcc | 7/65 | 0.657 | 0.316 | 0.366 | 0.427 | 0.645 |
| z + F1 | 18/65 | 0.606 | 0.326 | 0.345 | 0.746 | 0.657 |
| z + BalAcc | 1/65 | 0.723 | 0.452 | 0.436 | 0.443 | 0.704 |

## Multi crop CNN

| condition | near-chance | mean session acc | mean session MCC | pooled MCC | pred rate | per-driver macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| raw + F1 | 13/65 | 0.596 | 0.266 | 0.255 | 0.803 | 0.567 |
| raw + BalAcc | 9/65 | 0.684 | 0.393 | 0.366 | 0.487 | 0.649 |
| z + F1 | 12/65 | 0.606 | 0.322 | 0.344 | 0.770 | 0.648 |
| z + BalAcc | 2/65 | 0.718 | 0.446 | 0.420 | 0.498 | 0.702 |

## Pre-registered decision

The fix (z + BalAcc) is accepted only if it reduces near-chance sessions relative to z + F1 and raw + F1 without lowering mean session MCC.

