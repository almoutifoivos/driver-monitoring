# WF-ML: whole-frame multi-label driver-state model

Driver-level 5-fold comparison against the current V2 eye/mouth pipeline.

> The existing V2 checkpoints and `src/` modules were not modified. V2 was re-trained inside each fold with the same frames, labels and driver split as WF-ML.

## 1. Data

- Manifest rows: **46915**
- Sessions: **81** | drivers: **14**
- Sampling: 3.0 fps; stored short side 720 px
- Primary frame set: V2-valid frames (face + eye/mouth crops) = **46615**

| label | positives | valid rows |
|---|---|---|
| drowsy | 1082 | 6723 |
| yawning | 579 | 6233 |
| yawning (loose) | 1245 | 6985 |
| distracted | 23847 | 39930 |

## 2. Driver folds

| fold | outer test drivers | inner val drivers | test sessions | glasses |
|---|---|---|---|---|
| 1 | gF_23, gA_1 | gB_10, gC_14 | 13 | gA_1 |
| 2 | gZ_33, gC_13, gC_14 | gE_29, gB_6 | 16 | gZ_33 |
| 3 | gB_10, gE_29, gB_7 | gZ_36, gA_5 | 13 | gE_29 |
| 4 | gZ_36, gB_9, gE_28 | gA_1, gB_6 | 11 | gZ_36 |
| 5 | gA_5, gB_6, gZ_37 | gC_14, gF_23 | 12 | - |

All sessions and frames of a driver stay in one fold. Inner-validation drivers are used for early stopping and threshold selection only.

### Per-fold label counts

| fold | test drivers | rows | v2-valid | drowsy | yawn | yawn loose | distracted |
|---|---|---|---|---|---|---|---|
| 1 | gF_23, gA_1 | 9318 | 9278 | 190 | 167 | 352 | 4700 |
| 2 | gZ_33, gC_13, gC_14 | 11666 | 11619 | 235 | 114 | 263 | 5714 |
| 3 | gB_10, gE_29, gB_7 | 9462 | 9395 | 431 | 161 | 349 | 4604 |
| 4 | gZ_36, gB_9, gE_28 | 8029 | 7899 | 110 | 48 | 107 | 4572 |
| 5 | gA_5, gB_6, gZ_37 | 8440 | 8424 | 116 | 89 | 174 | 4257 |

## 3. Model and training recipe

- Primary: full `rgb_face` frame, aspect-preserving letterbox to **448x448**, no face detector.
- Backbone: MobileNetV4-ConvSmall, ImageNet-1k, frozen in Phase 1.
- Head: dropout 0.2 + linear layer with three independent sigmoids.
- Loss: masked BCE-with-logits; per-label `pos_weight` from the training fold only, clipped to [1, 20].
- Optimizer: AdamW, head LR 1e-3, weight decay 1e-4, cosine schedule, 1 epoch warmup, 30 epochs, early stopping on inner-val mean average precision.
- Thresholds: per-label F1 on inner validation; 0.5 s moving average for the derived state.

## 4. Results

| arm | state acc | state macro-F1 | distract acc | distract macro-F1 | distract MCC | drowsy F1 | drowsy AP | yawn F1 | yawn AP | distracted F1 | distracted AP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| WF-ML whole-frame 448 | 0.506 | 0.398 | 0.678 | 0.654 | 0.316 | 0.270 | 0.277 | 0.315 | 0.264 | 0.746 | 0.843 |
| face-crop 224 (shared) | 0.465 | 0.390 | 0.723 | 0.714 | 0.429 | 0.228 | 0.320 | 0.384 | 0.615 | 0.764 | 0.890 |
| face-crop 224 + aux heads | 0.573 | 0.449 | 0.729 | 0.721 | 0.443 | 0.296 | 0.316 | 0.392 | 0.530 | 0.768 | 0.883 |
| driver-square 448 (ablation) | 0.507 | 0.407 | 0.712 | 0.684 | 0.387 | 0.301 | 0.243 | 0.324 | 0.336 | 0.778 | 0.859 |
| whole-frame 448 + aux heads | 0.445 | 0.368 | 0.660 | 0.611 | 0.264 | 0.269 | 0.289 | 0.321 | 0.278 | 0.749 | 0.845 |
| V2 four-head eye/mouth | 0.747 | 0.658 | 0.657 | 0.592 | 0.255 | 0.512 | 0.709 | 0.746 | 0.899 | 0.754 | 0.826 |

State metrics are on drowsiness test frames; distraction metrics are on distraction/gaze test frames. `yawn` uses the strict MAR-filtered label.

### Fixed-0.5 threshold sensitivity

| arm | state macro-F1 | state loose macro-F1 | distracted F1 | drowsy F1 | yawn F1 |
|---|---|---|---|---|---|
| WF-ML whole-frame 448 | 0.310 | 0.356 | 0.729 | 0.225 | 0.211 |
| face-crop 224 (shared) | 0.474 | 0.486 | 0.801 | 0.303 | 0.456 |
| face-crop 224 + aux heads | 0.381 | 0.422 | 0.774 | 0.374 | 0.340 |
| driver-square 448 (ablation) | 0.463 | 0.500 | 0.768 | 0.258 | 0.443 |
| whole-frame 448 + aux heads | 0.398 | 0.445 | 0.693 | 0.343 | 0.294 |
| V2 four-head eye/mouth | 0.535 | 0.605 | 0.745 | 0.573 | 0.401 |

The primary table above uses inner-validation-tuned thresholds. This secondary table applies a fixed 0.5 threshold to every label, which is a sensitivity check on threshold transfer from the small two-driver inner split.

### Loose-yawn sensitivity

| arm | state macro-F1 strict | state macro-F1 loose | yawn F1 strict | yawn AP strict | yawn F1 loose | yawn AP loose |
|---|---|---|---|---|---|---|
| WF-ML whole-frame 448 | 0.398 | 0.427 | 0.315 | 0.264 | 0.368 | 0.330 |
| face-crop 224 (shared) | 0.390 | 0.388 | 0.384 | 0.615 | 0.375 | 0.528 |
| face-crop 224 + aux heads | 0.449 | 0.450 | 0.392 | 0.530 | 0.387 | 0.465 |
| driver-square 448 (ablation) | 0.407 | 0.406 | 0.324 | 0.336 | 0.318 | 0.443 |
| whole-frame 448 + aux heads | 0.368 | 0.410 | 0.321 | 0.278 | 0.408 | 0.401 |
| V2 four-head eye/mouth | 0.658 | 0.658 | 0.746 | 0.899 | 0.656 | 0.738 |

The strict label applies the V2 MAR filter. The loose label keeps every annotated yawn frame, including those the MAR filter removes.

### Temporal smoothing sensitivity

| arm | state F1 w1 | state F1 w2 | state F1 w5 | drowsy events w1 | yawn events w1 |
|---|---|---|---|---|---|
| WF-ML whole-frame 448 | 0.400 | 0.398 | 0.391 | 85/144 | 49/76 |
| face-crop 224 (shared) | 0.400 | 0.390 | 0.377 | 84/144 | 61/76 |
| face-crop 224 + aux heads | 0.455 | 0.449 | 0.435 | 84/144 | 57/76 |
| whole-frame 448 + aux heads | 0.365 | 0.368 | 0.369 | 86/144 | 51/76 |
| V2 four-head eye/mouth | 0.668 | 0.658 | 0.662 | 127/144 | 75/76 |

Window 2 is the primary 0.5 s moving average at 3 fps. Shorter windows slightly increase event recall; longer windows reduce it. Temporal smoothing is not the source of the state gap.

### Per-fold

| arm | fold | drivers | state F1 | distract F1 | drowsy F1 | yawn F1 | distracted F1 |
|---|---|---|---|---|---|---|---|
| WF-ML whole-frame 448 | 1 | gA_1,gF_23 | 0.380 | 0.412 | 0.285 | 0.401 | 0.747 |
| WF-ML whole-frame 448 | 2 | gC_13,gC_14,gZ_33 | 0.145 | 0.685 | 0.227 | 0.186 | 0.741 |
| WF-ML whole-frame 448 | 3 | gB_10,gB_7,gE_29 | 0.402 | 0.683 | 0.271 | 0.319 | 0.675 |
| WF-ML whole-frame 448 | 4 | gB_9,gE_28,gZ_36 | 0.501 | 0.755 | 0.547 | 0.118 | 0.797 |
| WF-ML whole-frame 448 | 5 | gA_5,gB_6,gZ_37 | 0.573 | 0.561 | 0.343 | 0.441 | 0.758 |
| face-crop 224 (shared) | 1 | gA_1,gF_23 | 0.506 | 0.684 | 0.278 | 0.626 | 0.798 |
| face-crop 224 (shared) | 2 | gC_13,gC_14,gZ_33 | 0.138 | 0.714 | 0.228 | 0.176 | 0.707 |
| face-crop 224 (shared) | 3 | gB_10,gB_7,gE_29 | 0.369 | 0.759 | 0.165 | 0.334 | 0.824 |
| face-crop 224 (shared) | 4 | gB_9,gE_28,gZ_36 | 0.630 | 0.698 | 0.182 | 0.833 | 0.690 |
| face-crop 224 (shared) | 5 | gA_5,gB_6,gZ_37 | 0.389 | 0.665 | 0.255 | 0.305 | 0.773 |
| face-crop 224 + aux heads | 1 | gA_1,gF_23 | 0.495 | 0.690 | 0.344 | 0.498 | 0.800 |
| face-crop 224 + aux heads | 2 | gC_13,gC_14,gZ_33 | 0.369 | 0.711 | 0.331 | 0.190 | 0.698 |
| face-crop 224 + aux heads | 3 | gB_10,gB_7,gE_29 | 0.410 | 0.766 | 0.183 | 0.401 | 0.826 |
| face-crop 224 + aux heads | 4 | gB_9,gE_28,gZ_36 | 0.629 | 0.728 | 0.146 | 0.860 | 0.731 |
| face-crop 224 + aux heads | 5 | gA_5,gB_6,gZ_37 | 0.380 | 0.667 | 0.300 | 0.296 | 0.772 |
| driver-square 448 (ablation) | 1 | gA_1,gF_23 | 0.598 | 0.681 | 0.486 | 0.509 | 0.784 |
| driver-square 448 (ablation) | 2 | gC_13,gC_14,gZ_33 | 0.120 | 0.660 | 0.238 | 0.000 | 0.774 |
| driver-square 448 (ablation) | 3 | gB_10,gB_7,gE_29 | 0.533 | 0.725 | 0.386 | 0.485 | 0.788 |
| driver-square 448 (ablation) | 4 | gB_9,gE_28,gZ_36 | 0.219 | 0.758 | 0.258 | 0.000 | 0.782 |
| driver-square 448 (ablation) | 5 | gA_5,gB_6,gZ_37 | 0.433 | 0.551 | 0.434 | 0.270 | 0.764 |
| whole-frame 448 + aux heads | 1 | gA_1,gF_23 | 0.185 | 0.373 | 0.279 | 0.312 | 0.744 |
| whole-frame 448 + aux heads | 2 | gC_13,gC_14,gZ_33 | 0.122 | 0.506 | 0.227 | 0.157 | 0.752 |
| whole-frame 448 + aux heads | 3 | gB_10,gB_7,gE_29 | 0.436 | 0.680 | 0.292 | 0.355 | 0.672 |
| whole-frame 448 + aux heads | 4 | gB_9,gE_28,gZ_36 | 0.445 | 0.755 | 0.467 | 0.000 | 0.799 |
| whole-frame 448 + aux heads | 5 | gA_5,gB_6,gZ_37 | 0.575 | 0.557 | 0.403 | 0.491 | 0.762 |
| V2 four-head eye/mouth | 1 | gA_1,gF_23 | 0.637 | 0.529 | 0.448 | 0.766 | 0.761 |
| V2 four-head eye/mouth | 2 | gC_13,gC_14,gZ_33 | 0.611 | 0.450 | 0.429 | 0.785 | 0.747 |
| V2 four-head eye/mouth | 3 | gB_10,gB_7,gE_29 | 0.777 | 0.602 | 0.646 | 0.919 | 0.780 |
| V2 four-head eye/mouth | 4 | gB_9,gE_28,gZ_36 | 0.449 | 0.680 | 0.439 | 0.390 | 0.699 |
| V2 four-head eye/mouth | 5 | gA_5,gB_6,gZ_37 | 0.777 | 0.630 | 0.669 | 0.852 | 0.771 |

### Per-driver

| arm | driver | rows | state F1 | distract F1 | drowsy F1 | yawn F1 | distracted F1 |
|---|---|---|---|---|---|---|---|
| WF-ML whole-frame 448 | gA_1 | 2855 | 0.511 | 0.384 | 0.381 | 0.410 | 0.767 |
| WF-ML whole-frame 448 | gA_5 | 2712 | 0.565 | 0.366 | 0.098 | 0.667 | 0.717 |
| WF-ML whole-frame 448 | gB_10 | 3708 | 0.428 | 0.745 | 0.447 | 0.286 | 0.750 |
| WF-ML whole-frame 448 | gB_6 | 2989 | 0.655 | 0.471 | 0.571 | 0.478 | 0.764 |
| WF-ML whole-frame 448 | gB_7 | 2786 | 0.327 | 0.769 | 0.000 | 0.160 | 0.808 |
| WF-ML whole-frame 448 | gB_9 | 2669 | 0.570 | 0.742 | 0.650 | 0.214 | 0.723 |
| WF-ML whole-frame 448 | gC_13 | 2710 | 0.068 | 0.705 | 0.029 | 0.222 | 0.730 |
| WF-ML whole-frame 448 | gC_14 | 2845 | 0.106 | 0.620 | 0.246 | 0.100 | 0.750 |
| WF-ML whole-frame 448 | gE_28 | 2230 |  | 0.664 |  |  | 0.785 |
| WF-ML whole-frame 448 | gE_29 | 2901 | 0.392 | 0.494 | 0.000 | 0.655 | 0.368 |
| WF-ML whole-frame 448 | gF_23 | 6423 | 0.312 | 0.421 | 0.245 | 0.399 | 0.738 |
| WF-ML whole-frame 448 | gZ_33 | 6064 | 0.096 | 0.698 | 0.291 | 0.000 | 0.741 |
| WF-ML whole-frame 448 | gZ_36 | 3000 | 0.431 | 0.815 | 0.460 | 0.000 | 0.856 |
| WF-ML whole-frame 448 | gZ_37 | 2723 | 0.478 | 0.743 | 0.435 | 0.067 | 0.802 |
| face-crop 224 (shared) | gA_1 | 2855 | 0.324 | 0.595 | 0.265 | 0.885 | 0.800 |
| face-crop 224 (shared) | gA_5 | 2712 | 0.521 | 0.646 | 0.259 | 0.739 | 0.756 |
| face-crop 224 (shared) | gB_10 | 3708 | 0.274 | 0.841 | 0.000 | 0.261 | 0.870 |
| face-crop 224 (shared) | gB_6 | 2989 | 0.194 | 0.451 | 0.500 | 0.212 | 0.759 |
| face-crop 224 (shared) | gB_7 | 2786 | 0.578 | 0.827 | 0.479 | 0.630 | 0.847 |
| face-crop 224 (shared) | gB_9 | 2669 | 0.660 | 0.701 | 0.338 | 0.780 | 0.664 |
| face-crop 224 (shared) | gC_13 | 2710 | 0.162 | 0.734 | 0.030 | 0.408 | 0.716 |
| face-crop 224 (shared) | gC_14 | 2845 | 0.082 | 0.708 | 0.246 | 0.000 | 0.715 |
| face-crop 224 (shared) | gE_28 | 2230 |  | 0.664 |  |  | 0.690 |
| face-crop 224 (shared) | gE_29 | 2901 | 0.362 | 0.515 | 0.000 | 0.326 | 0.770 |
| face-crop 224 (shared) | gF_23 | 6423 | 0.550 | 0.711 | 0.317 | 0.541 | 0.797 |
| face-crop 224 (shared) | gZ_33 | 6064 | 0.108 | 0.707 | 0.291 | 0.033 | 0.698 |
| face-crop 224 (shared) | gZ_36 | 3000 | 0.595 | 0.719 | 0.000 | 0.884 | 0.711 |
| face-crop 224 (shared) | gZ_37 | 2723 | 0.522 | 0.802 | 0.222 | 0.550 | 0.816 |
| face-crop 224 + aux heads | gA_1 | 2855 | 0.407 | 0.625 | 0.299 | 0.885 | 0.806 |
| face-crop 224 + aux heads | gA_5 | 2712 | 0.561 | 0.637 | 0.305 | 0.792 | 0.751 |
| face-crop 224 + aux heads | gB_10 | 3708 | 0.311 | 0.850 | 0.026 | 0.294 | 0.875 |
| face-crop 224 + aux heads | gB_6 | 2989 | 0.098 | 0.486 | 0.571 | 0.177 | 0.764 |
| face-crop 224 + aux heads | gB_7 | 2786 | 0.640 | 0.825 | 0.542 | 0.683 | 0.840 |
| face-crop 224 + aux heads | gB_9 | 2669 | 0.638 | 0.723 | 0.269 | 0.780 | 0.695 |
| face-crop 224 + aux heads | gC_13 | 2710 | 0.455 | 0.726 | 0.121 | 0.408 | 0.693 |
| face-crop 224 + aux heads | gC_14 | 2845 | 0.279 | 0.703 | 0.305 | 0.118 | 0.707 |
| face-crop 224 + aux heads | gE_28 | 2230 |  | 0.683 |  |  | 0.717 |
| face-crop 224 + aux heads | gE_29 | 2901 | 0.496 | 0.533 | 0.000 | 0.714 | 0.774 |
| face-crop 224 + aux heads | gF_23 | 6423 | 0.531 | 0.711 | 0.449 | 0.357 | 0.797 |
| face-crop 224 + aux heads | gZ_33 | 6064 | 0.303 | 0.708 | 0.368 | 0.033 | 0.697 |
| face-crop 224 + aux heads | gZ_36 | 3000 | 0.612 | 0.765 | 0.000 | 0.933 | 0.772 |
| face-crop 224 + aux heads | gZ_37 | 2723 | 0.568 | 0.796 | 0.265 | 0.766 | 0.810 |
| driver-square 448 (ablation) | gA_1 | 2855 | 0.728 | 0.397 | 0.645 | 0.712 | 0.769 |
| driver-square 448 (ablation) | gA_5 | 2712 | 0.594 | 0.497 | 0.182 | 0.667 | 0.742 |
| driver-square 448 (ablation) | gB_10 | 3708 | 0.567 | 0.780 | 0.481 | 0.487 | 0.792 |
| driver-square 448 (ablation) | gB_6 | 2989 | 0.052 | 0.378 | 0.000 | 0.166 | 0.746 |
| driver-square 448 (ablation) | gB_7 | 2786 | 0.511 | 0.739 | 0.462 | 0.357 | 0.788 |
| driver-square 448 (ablation) | gB_9 | 2669 | 0.128 | 0.721 | 0.263 | 0.000 | 0.698 |
| driver-square 448 (ablation) | gC_13 | 2710 | 0.020 | 0.689 | 0.029 | 0.000 | 0.751 |
| driver-square 448 (ablation) | gC_14 | 2845 | 0.225 | 0.547 | 0.297 | 0.000 | 0.782 |
| driver-square 448 (ablation) | gE_28 | 2230 |  | 0.737 |  |  | 0.814 |
| driver-square 448 (ablation) | gE_29 | 2901 | 0.467 | 0.601 | 0.015 | 0.615 | 0.784 |
| driver-square 448 (ablation) | gF_23 | 6423 | 0.537 | 0.744 | 0.374 | 0.439 | 0.794 |
| driver-square 448 (ablation) | gZ_33 | 6064 | 0.096 | 0.679 | 0.291 | 0.000 | 0.779 |
| driver-square 448 (ablation) | gZ_36 | 3000 | 0.287 | 0.791 | 0.249 | 0.000 | 0.811 |
| driver-square 448 (ablation) | gZ_37 | 2723 | 0.625 | 0.719 | 0.516 | 0.816 | 0.812 |
| whole-frame 448 + aux heads | gA_1 | 2855 | 0.158 | 0.384 | 0.332 | 0.184 | 0.767 |
| whole-frame 448 + aux heads | gA_5 | 2712 | 0.581 | 0.365 | 0.098 | 0.732 | 0.717 |
| whole-frame 448 + aux heads | gB_10 | 3708 | 0.505 | 0.747 | 0.451 | 0.355 | 0.751 |
| whole-frame 448 + aux heads | gB_6 | 2989 | 0.547 | 0.477 | 0.400 | 0.440 | 0.765 |
| whole-frame 448 + aux heads | gB_7 | 2786 | 0.410 | 0.765 | 0.125 | 0.327 | 0.807 |
| whole-frame 448 + aux heads | gB_9 | 2669 | 0.456 | 0.734 | 0.481 | 0.000 | 0.714 |
| whole-frame 448 + aux heads | gC_13 | 2710 | 0.117 | 0.453 | 0.029 | 0.367 | 0.718 |
| whole-frame 448 + aux heads | gC_14 | 2845 | 0.106 | 0.398 | 0.246 | 0.105 | 0.758 |
| whole-frame 448 + aux heads | gE_28 | 2230 |  | 0.661 |  |  | 0.792 |
| whole-frame 448 + aux heads | gE_29 | 2901 | 0.259 | 0.483 | 0.000 | 0.365 | 0.351 |
| whole-frame 448 + aux heads | gF_23 | 6423 | 0.192 | 0.368 | 0.255 | 0.379 | 0.734 |
| whole-frame 448 + aux heads | gZ_33 | 6064 | 0.096 | 0.566 | 0.291 | 0.000 | 0.765 |
| whole-frame 448 + aux heads | gZ_36 | 3000 | 0.437 | 0.823 | 0.455 | 0.000 | 0.863 |
| whole-frame 448 + aux heads | gZ_37 | 2723 | 0.530 | 0.740 | 0.473 | 0.343 | 0.810 |
| V2 four-head eye/mouth | gA_1 | 2855 | 0.822 | 0.416 | 0.786 | 0.871 | 0.771 |
| V2 four-head eye/mouth | gA_5 | 2712 | 0.826 | 0.665 | 0.874 | 0.917 | 0.747 |
| V2 four-head eye/mouth | gB_10 | 3708 | 0.828 | 0.678 | 0.771 | 0.918 | 0.816 |
| V2 four-head eye/mouth | gB_6 | 2989 | 0.674 | 0.446 | 0.140 | 0.938 | 0.751 |
| V2 four-head eye/mouth | gB_7 | 2786 | 0.736 | 0.392 | 0.636 | 0.901 | 0.712 |
| V2 four-head eye/mouth | gB_9 | 2669 | 0.333 | 0.733 | 0.429 | 0.253 | 0.741 |
| V2 four-head eye/mouth | gC_13 | 2710 | 0.719 | 0.533 | 0.455 | 0.857 | 0.731 |
| V2 four-head eye/mouth | gC_14 | 2845 | 0.601 | 0.380 | 0.483 | 0.711 | 0.758 |
| V2 four-head eye/mouth | gE_28 | 2230 |  | 0.756 |  |  | 0.840 |
| V2 four-head eye/mouth | gE_29 | 2901 | 0.692 | 0.688 | 0.346 | 0.943 | 0.811 |
| V2 four-head eye/mouth | gF_23 | 6423 | 0.504 | 0.563 | 0.102 | 0.746 | 0.756 |
| V2 four-head eye/mouth | gZ_33 | 6064 | 0.550 | 0.428 | 0.410 | 0.763 | 0.747 |
| V2 four-head eye/mouth | gZ_36 | 3000 | 0.667 | 0.537 | 0.451 | 0.958 | 0.464 |
| V2 four-head eye/mouth | gZ_37 | 2723 | 0.724 | 0.729 | 0.694 | 0.651 | 0.820 |

`gE_29` is the glasses case in the drowsiness test set; `gB_9` is the other held-out drowsiness driver.

## 5. Paired comparison against V2

| arm | level | metric | n | mean delta | std delta | wins | losses | ties |
|---|---|---|---|---|---|---|---|---|
| driver-square 448 (ablation) | driver | distracted_f1 | 14 | 0.028 | 0.097 | 6 | 8 | 0 |
| driver-square 448 (ablation) | driver | distraction_macro_f1 | 14 | 0.077 | 0.153 | 7 | 7 | 0 |
| driver-square 448 (ablation) | driver | drowsy_f1 | 13 | -0.213 | 0.215 | 1 | 12 | 0 |
| driver-square 448 (ablation) | driver | state_macro_f1 | 13 | -0.295 | 0.208 | 1 | 12 | 0 |
| driver-square 448 (ablation) | driver | yawning_f1 | 13 | -0.474 | 0.326 | 1 | 12 | 0 |
| driver-square 448 (ablation) | fold | distracted_f1 | 5 | 0.027 | 0.034 | 4 | 1 | 0 |
| driver-square 448 (ablation) | fold | distraction_macro_f1 | 5 | 0.097 | 0.109 | 4 | 1 | 0 |
| driver-square 448 (ablation) | fold | drowsy_f1 | 5 | -0.166 | 0.119 | 1 | 4 | 0 |
| driver-square 448 (ablation) | fold | state_macro_f1 | 5 | -0.269 | 0.166 | 0 | 5 | 0 |
| driver-square 448 (ablation) | fold | yawning_f1 | 5 | -0.490 | 0.202 | 0 | 5 | 0 |
| face-crop 224 (shared) | driver | distracted_f1 | 14 | 0.010 | 0.095 | 7 | 7 | 0 |
| face-crop 224 (shared) | driver | distraction_macro_f1 | 14 | 0.120 | 0.169 | 10 | 4 | 0 |
| face-crop 224 (shared) | driver | drowsy_f1 | 13 | -0.279 | 0.321 | 2 | 11 | 0 |
| face-crop 224 (shared) | driver | state_macro_f1 | 13 | -0.288 | 0.268 | 2 | 11 | 0 |
| face-crop 224 (shared) | driver | yawning_f1 | 13 | -0.321 | 0.374 | 2 | 11 | 0 |
| face-crop 224 (shared) | fold | distracted_f1 | 5 | 0.007 | 0.035 | 3 | 2 | 0 |
| face-crop 224 (shared) | fold | distraction_macro_f1 | 5 | 0.126 | 0.101 | 5 | 0 | 0 |
| face-crop 224 (shared) | fold | drowsy_f1 | 5 | -0.304 | 0.136 | 0 | 5 | 0 |
| face-crop 224 (shared) | fold | state_macro_f1 | 5 | -0.244 | 0.271 | 1 | 4 | 0 |
| face-crop 224 (shared) | fold | yawning_f1 | 5 | -0.287 | 0.451 | 1 | 4 | 0 |
| face-crop 224 + aux heads | driver | distracted_f1 | 14 | 0.016 | 0.103 | 7 | 7 | 0 |
| face-crop 224 + aux heads | driver | distraction_macro_f1 | 14 | 0.131 | 0.165 | 10 | 4 | 0 |
| face-crop 224 + aux heads | driver | drowsy_f1 | 13 | -0.235 | 0.340 | 2 | 11 | 0 |
| face-crop 224 + aux heads | driver | state_macro_f1 | 13 | -0.214 | 0.233 | 2 | 11 | 0 |
| face-crop 224 + aux heads | driver | yawning_f1 | 13 | -0.268 | 0.374 | 3 | 10 | 0 |
| face-crop 224 + aux heads | fold | distracted_f1 | 5 | 0.014 | 0.039 | 4 | 1 | 0 |
| face-crop 224 + aux heads | fold | distraction_macro_f1 | 5 | 0.134 | 0.093 | 5 | 0 | 0 |
| face-crop 224 + aux heads | fold | drowsy_f1 | 5 | -0.265 | 0.162 | 0 | 5 | 0 |
| face-crop 224 + aux heads | fold | state_macro_f1 | 5 | -0.193 | 0.232 | 1 | 4 | 0 |
| face-crop 224 + aux heads | fold | yawning_f1 | 5 | -0.293 | 0.445 | 1 | 4 | 0 |
| WF-ML whole-frame 448 | driver | distracted_f1 | 14 | -0.012 | 0.168 | 3 | 11 | 0 |
| WF-ML whole-frame 448 | driver | distraction_macro_f1 | 14 | 0.050 | 0.197 | 9 | 5 | 0 |
| WF-ML whole-frame 448 | driver | drowsy_f1 | 13 | -0.209 | 0.341 | 4 | 9 | 0 |
| WF-ML whole-frame 448 | driver | state_macro_f1 | 13 | -0.288 | 0.222 | 1 | 12 | 0 |
| WF-ML whole-frame 448 | driver | yawning_f1 | 13 | -0.521 | 0.247 | 0 | 13 | 0 |
| WF-ML whole-frame 448 | fold | distracted_f1 | 5 | -0.008 | 0.072 | 1 | 4 | 0 |
| WF-ML whole-frame 448 | fold | distraction_macro_f1 | 5 | 0.041 | 0.139 | 3 | 2 | 0 |
| WF-ML whole-frame 448 | fold | drowsy_f1 | 5 | -0.192 | 0.188 | 1 | 4 | 0 |
| WF-ML whole-frame 448 | fold | state_macro_f1 | 5 | -0.250 | 0.197 | 1 | 4 | 0 |
| WF-ML whole-frame 448 | fold | yawning_f1 | 5 | -0.450 | 0.146 | 0 | 5 | 0 |
| whole-frame 448 + aux heads | driver | distracted_f1 | 14 | -0.011 | 0.173 | 5 | 9 | 0 |
| whole-frame 448 + aux heads | driver | distraction_macro_f1 | 14 | 0.001 | 0.182 | 8 | 6 | 0 |
| whole-frame 448 + aux heads | driver | drowsy_f1 | 13 | -0.226 | 0.292 | 4 | 9 | 0 |
| whole-frame 448 + aux heads | driver | state_macro_f1 | 13 | -0.330 | 0.208 | 1 | 12 | 0 |
| whole-frame 448 + aux heads | driver | yawning_f1 | 13 | -0.525 | 0.214 | 0 | 13 | 0 |
| whole-frame 448 + aux heads | fold | distracted_f1 | 5 | -0.006 | 0.074 | 2 | 3 | 0 |
| whole-frame 448 + aux heads | fold | distraction_macro_f1 | 5 | -0.004 | 0.105 | 3 | 2 | 0 |
| whole-frame 448 + aux heads | fold | drowsy_f1 | 5 | -0.193 | 0.142 | 1 | 4 | 0 |
| whole-frame 448 + aux heads | fold | state_macro_f1 | 5 | -0.298 | 0.198 | 0 | 5 | 0 |
| whole-frame 448 + aux heads | fold | yawning_f1 | 5 | -0.479 | 0.114 | 0 | 5 | 0 |

Positive delta means the arm beat V2 on the same fold/driver.

## 5b. What this answers

- **Drowsiness/yawn:** the whole-frame model does **not** match the multi-crop V2. State macro-F1 0.398 vs 0.658; drowsy AP 0.277 vs 0.709; yawn AP 0.264 vs 0.899.
- **Distraction:** the shared multi-label architecture helps. Distraction macro-F1: whole-frame 0.654, face-crop 0.714, driver-square 0.684, V2 0.592. MCC: whole-frame 0.316, face-crop 0.429, V2 0.255.
- **Where the distraction gain comes from:** the face-crop control is better than the literal whole frame, so the gain is mainly the shared backbone/multi-label head, not extra whole-frame context.
- **Auxiliary-head check:** adding task-specific eye/mouth/distraction heads to the face-crop backbone raised state macro-F1 from 0.390 to 0.449, but drowsy AP stayed at 0.316 and yawn AP at 0.530 (V2: 0.709 / 0.899). The head architecture is not the bottleneck. See `results/results_aux_summary.png`.
- **Implication:** task-specific eye/mouth crops remain justified for drowsiness/yawn. A shared backbone with a multi-label distraction output is a promising replacement for the current distraction branch.

## 6. Event-level results

| arm | drowsy events | detected | before end | within 1 s | median lag s | median recovery s | yawn events | yawn detected | yawn median lag s |
|---|---|---|---|---|---|---|---|---|---|
| WF-ML whole-frame 448 | 144 | 79 | 79 | 71 | 0.00 | 0.34 | 76 | 43 | 1.01 |
| face-crop 224 (shared) | 144 | 80 | 79 | 63 | 0.00 | 0.34 | 76 | 56 | 0.67 |
| face-crop 224 + aux heads | 144 | 83 | 82 | 68 | 0.00 | 0.34 | 76 | 56 | 0.67 |
| driver-square 448 (ablation) | 144 | 106 | 103 | 85 | 0.00 | 0.34 | 76 | 38 | 1.34 |
| whole-frame 448 + aux heads | 144 | 79 | 78 | 66 | 0.00 | 0.34 | 76 | 46 | 0.67 |
| V2 four-head eye/mouth | 144 | 119 | 118 | 106 | 0.34 | 0.34 | 76 | 73 | 0.34 |

## 7. Latency

Hardware: `AMD64 Family 25 Model 33 Stepping 2, AuthenticAMD` | torch 2.15.0+cpu | threads 6 | device CPU

| pipeline | stride | p50 ms | p95 ms | processed FPS | video FPS |
|---|---|---|---|---|---|
| WF-ML | stride1 | 22.4 | 24.8 | 43.2 | 43.2 |
| WF-ML | stride3 | 22.2 | 24.2 | 44.8 | 44.8 |
| V2 | stride1 | 31.8 | 36.6 | 30.6 | 31.2 |
| V2 | stride3 | 30.5 | 33.8 | 32.4 | 32.4 |

V2 latency includes face detection and eye/mouth cropping. WF-ML latency has no face detector. Video decode is excluded from the per-frame number.

## 8. Thresholds

**WF-ML**: drowsy=0.400 ± 0.146, yawning=0.658 ± 0.169, distracted=0.402 ± 0.112
**V2**: drowsy=0.544 ± 0.108, yawning=0.676 ± 0.065, distracted=0.348 ± 0.083, fusion_weight=0.400 ± 0.241

Thresholds were tuned only on inner-validation drivers. The outer test drivers were never used for early stopping or threshold selection.

## 8b. Frozen current-checkpoint reference (gB_9 / gE_29)

| metric | value |
|---|---|
| state accuracy | 0.786 |
| state macro-F1 | 0.732 |
| distraction accuracy | 0.653 |
| distraction macro-F1 | 0.637 |
| drowsy F1 | 0.769 |
| yawning F1 | 0.789 |
| distracted F1 | 0.713 |

This is the **existing frozen V2 checkpoint** scored on the same sampled frames for `gB_9` and `gE_29`. Those two drivers are clean for the old participant split. It is a reference only; the paired comparison above uses the V2 recipe retrained inside each fold.

## 9. Limitations

- 14 drivers gives 2-3 outer-test drivers per fold; report per-driver results, not only the mean.
- The primary run uses the MAR-filtered yawn label to stay consistent with V2. The unfiltered `yawning_loose` analysis is reported separately.
- The face camera cannot see hands, phone or full body posture; the distraction result is a face-camera result, not a body-view result.
- Whole-frame models can learn cabin/background shortcuts. Driver-level folds prevent identity leakage in evaluation but not all shortcuts.
- Phase 1 is a frozen-backbone linear probe. Fine-tuning is a separate phase.
- The final `checkpoints/wfml_final/best.pt` is fit on all 14 drivers for deployment; the CV estimate is the reported one.

## 10. Reproduce

```powershell
cd deep-learning-model
..\venv-dl\Scripts\python.exe src\wfml_folds.py
..\venv-dl\Scripts\python.exe src\wfml_prepare.py
..\venv-dl\Scripts\python.exe src\wfml_eye_labels.py
..\venv-dl\Scripts\python.exe src\wfml_validate.py
..\venv-dl\Scripts\python.exe src\wfml_features.py
..\venv-dl\Scripts\python.exe src\wfml_train.py
..\venv-dl\Scripts\python.exe src\wfml_baseline.py
..\venv-dl\Scripts\python.exe src\wfml_reference.py
..\venv-dl\Scripts\python.exe src\wfml_evaluate.py
..\venv-dl\Scripts\python.exe src\wfml_latency.py
..\venv-dl\Scripts\python.exe src\wfml_finalize.py
..\venv-dl\Scripts\python.exe src\wfml_report.py
```
