# Driver state classification - MobileNetV4 (transfer learning)

> **Current thesis results:** see `../FINAL_RESULTS.md` and the root `../README.md`.
> This file documents the model development; the integrated multi-head results
> (state + DMD distraction branch) are the current official ones.

A deep-learning branch of the thesis: a pretrained **MobileNetV4-ConvSmall** backbone
(ImageNet-1k) is used as a **frozen feature extractor**, its original 1000-class top
layer is removed, and a small trainable head classifies driver facial states.

Target taxonomy (the head size is read from the data, so it can start with 3 classes):

| Index | Class | Meaning |
|---|---|---|
| 0 | `alert` | eyes open, facing the road |
| 1 | `distracted` | head turned away / off-road activity |
| 2 | `drowsy` | heavy eyelids / eyes closing |
| 3 | `yawning` | mouth open in a yawn (YawDD Mirror, MAR-filtered) |

This complements the rule-based pipeline in `../src/` (MediaPipe landmarks, EAR, MAR,
head pose, PERCLOS). The CNN learns facial appearance patterns; the temporal signals
stay responsible for fatigue-over-time logic.

---

## 1. Environment

PyTorch is used instead of TensorFlow because **TensorFlow has no wheels for
Python 3.14** (the interpreter used by this repo), while PyTorch + `timm` support
MobileNetV4 with the official pretrained weights.

```powershell
cd deep-learning-model
python -m venv ..\venv-dl
..\venv-dl\Scripts\python.exe -m pip install -U pip
..\venv-dl\Scripts\python.exe -m pip install -r requirements-dl.txt
```

`venv-dl` is separate from the MediaPipe demo environment (`../venv`).

**GPU:** PyTorch has no CUDA/ROCm backend for AMD GPUs on Windows, so training runs
on the CPU of this machine. On Google Colab or an NVIDIA machine the same scripts
auto-select CUDA. Use `--cache-features` (section 5) to make CPU training practical.

Pretrained weights are downloaded once into `weights/` (kept inside the project).

---

## 2. Data sources

The current model is trained on two sources:

| Source | Classes | Size | Labels |
|---|---|---|---|
| **DMD drowsiness** (Driver Monitoring Dataset) | `alert`, `drowsy`, `yawning` | 16 recordings / 13 participants / ~49 min | frame-level OpenLABEL |
| **DMD eyes** (derived from the same frames) | `open` / `closed` | 10,952 eye crops | frame-level OpenLABEL |
| **StateFarm** distracted driver | `distracted` (c1–c9) | 22,424 labelled images | image-level class folders |

**DDD and YawDD are no longer used for training.** DDD's alert/drowsy labels are
noisy at frame level (drowsy frames with open eyes and alert frames with drooping
eyelids), and YawDD only labels whole videos. Their raw archives have been deleted
from `raw/` to free space.

### 2.1 DMD drowsiness (alert / drowsy / yawning)

DMD provides an RGB **frontal face camera** plus an OpenLABEL annotation file per
session. Extract each archive with:

```powershell
tar -xzf raw\dmd\dmd-dataset-drowsiness-gA-1.tar.gz -C raw\dmd
```

Per-frame mapping used by `src/prepare_data.py` (priority order):

* yawning intervals → `yawning`, but only frames with an open mouth (MAR > 0.30);
* a fully-closed eye interval (>= 0.8 s) → `drowsy`, expanded to the enclosing
  blink event so closing/opening frames are included;
* other blinks/closures → ignored (a blink must not teach `drowsy`);
* open eyes outside closures → `alert`.

Splits are assigned **per participant** (`--dmd-dir raw/dmd/dmd`), so no subject
appears in both train and test. With 13 participants the split is balanced per
source; keep this in mind when adding more recordings.

### 2.2 StateFarm (distracted)

`c0` (safe driving) is excluded because it is filmed from the passenger side and
would teach camera angle instead of state. `c1–c9` are mapped to `distracted`,
split by driver subject (`driver_imgs_list.csv`).

### 2.3 Build the dataset

```powershell
..\venv-dl\Scripts\python.exe src\prepare_data.py `
  --no-ddd --no-yawdd --dmd-dir raw/dmd/dmd `
  --workers 4 --margin 0.35 --statefarm-exclude c0 `
  --dedupe-threshold 0 --out data --overwrite
```

Deduplication is disabled because every sample is grouped by participant/subject,
so near-duplicate frames can never cross a split. Outputs:

```
data/train|val|test/{alert,distracted,drowsy,yawning}/
outputs/dataset_manifest.csv     # path, class, split, source, group, hash, EAR, MAR, key
outputs/dataset_summary.json     # counts + filtering statistics
```

---

## 3. What is frozen, what is trained

`src/model.py`:

```python
backbone = timm.create_model(
    "mobilenetv4_conv_small.e2400_r224_in1k",
    pretrained=True,
    num_classes=0,           # removes the ImageNet 1000-class top layer
)
for p in backbone.parameters():
    p.requires_grad = False  # freeze the base

model = nn.Sequential(
    backbone,
    nn.Dropout(0.2),
    nn.Linear(backbone_output_dim, num_classes),   # new trainable head
)
```

Details that matter:

* The head is sized by probing the backbone's real output width, because in timm
  `num_features` is the pre-head-conv width for MobileNetV4.
* Frozen **BatchNorm layers stay in eval mode** during training, so the pretrained
  running statistics are not overwritten by the small dataset.
* `train.py` prints a parameter summary — with the default frozen base only the
  ~5K head parameters are trainable (2.50M total).
* `--unfreeze-blocks N` unlocks the last N backbone stages (learning rate
  `--backbone-lr`, default 1e-4) for a Phase-2 fine-tune.

### 3.1 Auxiliary eyes-closed model (drowsiness fix)

The four-class model alone under-detects sustained eye closure. A second, binary
model is trained on **eye crops** to answer "are the eyes closed?":

```powershell
..\venv-dl\Scripts\python.exe src\prepare_eyes.py --workers 4
..\venv-dl\Scripts\python.exe src\prepare_eyes_clean.py
..\venv-dl\Scripts\python.exe src\train.py `
  --train-dir data_eyes_clean/train --val-dir data_eyes_clean/val `
  --cache-features --epochs 30 --class-weights `
  --checkpoint-dir checkpoints/eyes_clean --output-dir outputs/eyes_clean
```

- `prepare_eyes_clean.py` re-splits the eye crops onto the same participant split as
  the state model. `gB_9` and `gE_29` are **test** participants and never appear in
  the eye train/validation set.
- 10,952 crops; held-out eye accuracy: **gB_9 95.4%**, **gE_29 84.4%**.
- The integrated pipeline uses `checkpoints/eyes_clean/best.pt` with
  `p_closed >= 0.3` for 0.5 s. The 0.3 threshold was selected only on the
  validation participants (`gA_5`, `gC_13`, `gZ_36`). Yawning always keeps priority.

---

## 4. Training

### 4.1 Cached features (recommended on CPU)

```powershell
..\venv-dl\Scripts\python.exe src\train.py --cache-features --epochs 30
```

The frozen backbone runs once over the dataset (~1–3 min on CPU for 12k images),
then the linear head trains in seconds per epoch. This is a standard linear-probe
protocol; it does not use image augmentation by default. Add `--feature-views 4` to
extract four augmented views per training image (stronger regularisation, ~4× the
extraction time).

### 4.2 End-to-end head training (GPU recommended)

```powershell
..\venv-dl\Scripts\python.exe src\train.py --epochs 30
..\venv-dl\Scripts\python.exe src\train.py --unfreeze-blocks 2 --lr 3e-4 --backbone-lr 1e-4
..\venv-dl\Scripts\python.exe src\train.py --class-weights
```

Training behaviour:

* `AdamW` + warmup (1 epoch) + cosine decay, label smoothing 0.1
* early stopping on **validation macro-F1** (not accuracy)
* best checkpoint → `checkpoints/best.pt`, every epoch → `checkpoints/last.pt`
* `outputs/history.csv`, `outputs/training_curves.png`, `outputs/confusion_matrix.png`
* mixed precision is enabled automatically on CUDA
* the class list is read from the dataset folders, so 3-class and 4-class runs both
  work; the checkpoint stores its own class names

---

## 5. Evaluation

```powershell
..\venv-dl\Scripts\python.exe src\evaluate.py --checkpoint checkpoints\best.pt --data-dir data\val
..\venv-dl\Scripts\python.exe src\evaluate.py --checkpoint checkpoints\best.pt --data-dir data\test --split-name test
```

Prints per-class precision/recall/F1 and saves `outputs/report_<split>.json` plus a
confusion-matrix image.

---

## 6. Inference

```powershell
# single image
..\venv-dl\Scripts\python.exe src\predict.py --checkpoint checkpoints\best.pt --image data\val\drowsy\frame_001.jpg

# webcam
..\venv-dl\Scripts\python.exe src\predict.py --checkpoint checkpoints\best.pt --camera

# video
..\venv-dl\Scripts\python.exe src\predict.py --checkpoint checkpoints\best.pt --video driver.mp4
```

Faces are located with MediaPipe's `FaceLandmarker` (reusing
`../models/face_landmarker.task`) and, if that misses a turned head, with
**YuNet** (`../models/face_detection_yunet_2023mar.onnx`). The square crop matches
the preprocessing used for training. If the detected face already fills ≥65% of the
frame (a pre-cropped dataset image or a close-up), the crop is skipped to avoid
zooming twice; `--no-face-crop` forces full-frame classification. On video the class
probabilities are smoothed with an EMA (`--smooth 0.6`).

### 6.1 Annotated video demo (model output only)

```powershell
..\venv-dl\Scripts\python.exe src\demo_video.py --video ..\driver_including_yawning.mp4
..\venv-dl\Scripts\python.exe src\demo_video.py --video ..\driver_including_yawning.mp4 --display
```

Writes `outputs/demo_driver_including_yawning.mp4` plus a per-frame
`demo_*.csv` (state, confidence and all class probabilities). The HUD shows the
detected face box, the smoothed CNN state, a probability bar per class, and a
5-second state timeline. No rule-based EAR/MAR logic is included — this is the
model alone.

Useful options: `--stride 2` (halve the runtime), `--limit-seconds 10` (quick
check), `--smooth-window 0.5` (rolling average, seconds), `--detect-size 960`
(detection resolution), `--margin` (crop scale), `--start-seconds`,
`--eye-checkpoint` / `--eye-threshold` / `--drowsy-seconds` (auxiliary eyes model).

> The checkpoint now has four classes. YawDD yawn labels are video-level, so the
> builder keeps only open-mouth frames (MAR > 0.30). During a yawn with squeezed-shut
> eyes, `drowsy` can still win the argmax; the 0.5 s rolling window stabilises the
> displayed state.

**Crop scale matters on close-up footage.** The checkpoint's default margin (0.35)
is tuned for dashcam frames where the driver's face is small. On the thesis clip
`driver_including_yawning.mp4` (selfie-style, face fills the frame) that margin made
the model 96% `alert`; with `--margin 0` the face fills the crop like the DDD
training data and 10.9% of frames became `drowsy`, correctly aligned with the
eye-closure/yawn moments. For selfie-style or very close footage use:

```powershell
..\venv-dl\Scripts\python.exe src\demo_video.py --video ..\driver_including_yawning.mp4 --margin 0
```

---

## 7. Files

| File | Purpose |
|---|---|
| `src/config.py` | model name, classes, hyper-parameters, paths |
| `src/face.py` | MediaPipe + YuNet face detection / square crop |
| `src/prepare_eyes.py` | builds the eyes-open/closed auxiliary dataset from DMD |
| `src/prepare_data.py` | DDD/StateFarm/YawDD ingestion, cropping, dedupe, splits |
| `src/data.py` | transforms, ImageFolder loaders, class weights |
| `src/model.py` | backbone + head, freezing, checkpoints, param counts |
| `src/train.py` | end-to-end and cached-feature training, early stopping |
| `src/evaluate.py` | metrics + confusion matrix |
| `src/predict.py` | image / webcam / video inference |
| `src/demo_video.py` | annotated HUD video demo (CNN only) |
| `src/catalog_gaze_distraction.py` | catalogue the DMD gaze/distraction archives + glasses flags |
| `src/prepare_gaze_distraction.py` | build paired eye/mouth alert/distracted crops |
| `src/gaze_distraction.py` | shared label mapping, splits and tar extraction |
| `src/train_gaze_distraction.py` | train both late-fusion branches and evaluate test crops |
| `src/benchmark_gaze_distraction.py` | tune late fusion and run the 3-video distraction test |
| `src/plot_gaze_distraction_benchmark.py` | plot the per-video accuracy / macro-F1 figure |
| `src/resplit_gaze_distraction.py` | re-split existing distraction crops onto the 14/2 split |
| `src/finalize_integrated_state.py` | merge integrated state + distraction CSV, state-only metrics |
| `src/plot_integrated_metrics.py` | combined state + distraction metrics figure |
| `src/analyze_gaze_distraction_test.py` | eye/mouth/fused branch diagnostics |
| `src/metrics.py` | sklearn-free accuracy, P/R/F1, confusion matrix |
| `src/utils.py` | device selection, seeding, timing |

---

## 8. Results (current run)

Built with DMD drowsiness (alert/drowsy/yawning) + StateFarm (distracted):

| Split | alert | drowsy | distracted | yawning | Total |
|---|---|---|---|---|---|
| train | 5,465 | 1,203 | 8,393 | 710 | 15,771 |
| val | 1,471 | 149 | 1,719 | 147 | 3,486 |
| test | 832 | 295 | 1,888 | 100 | 3,115 |

Model: MobileNetV4-ConvSmall frozen + linear head, cached features, class-weighted
cross-entropy, early stopping on val macro-F1.

| Split | Accuracy | Macro-F1 | alert F1 | drowsy F1 | distracted F1 | yawning F1 |
|---|---|---|---|---|---|---|
| validation | 0.919 | 0.777 | 0.927 | 0.504 | 0.978 | 0.697 |
| test | 0.763 | 0.555 | 0.714 | 0.331 | 0.959 | 0.216 |

### In-domain check on held-out participants

Running the demo on the two held-out DMD participants (frame-level ground truth):

| Participant | Frame agreement | alert recall | drowsy recall | yawning recall |
|---|---|---|---|---|
| `gB_9` (male, no glasses) | 0.863 | 0.97 | 0.31 | 0.81 |
| `gE_29` (female, glasses) | 0.200 | 0.03 | 0.00 | 0.94 |

### Drowsiness fix (auxiliary eyes-closed model)

Same video (`gB_9`), with and without the eye-state override:

| Configuration | drowsy recall | drowsy precision | drowsy FP on open eyes | yawning recall |
|---|---|---|---|---|
| four-class only | 0.40 | 0.77 | 0.1% | 0.81 |
| + eyes-closed override | **0.71** | 0.66 | 0.2% | **0.81** |

The override only fires after 0.5 s of `closed >= 0.3`, and never when the main
model says `yawning`, so yawning detection is unchanged.

### How to read these numbers

1. **The model works when the domain matches.** On `gB_9`, 86% of frames agree with
   the annotation and yawns are caught with 0.81 recall.
2. **One participant breaks it.** `gE_29` (female + glasses, the least represented
   combination — the training set has only two women and two glasses-wearers) is
   predicted `yawning` for ~97% of frames even with her mouth closed. Tightening
   the crop to `--margin 0.15` reduces that to ~34%, so crop scale and demographic
   diversity are both involved.
3. **The test split is tiny** (2 participants, 100 yawn frames), so the aggregate
   test macro-F1 (0.555) is dominated by the one failing participant.
4. **`distracted` is still easy for the wrong reason** (StateFarm side profiles)
   and must be validated on DMD's distraction subset later.
5. **DDD/YawDD were removed on purpose.** Their labels were the main source of
   alert/drowsy/yawning confusion in the previous model.

### Demo on `driver_including_yawning.mp4`

The selfie clip is out of domain (large face, side angle): the DMD model over-fires
`yawning`/`distracted` there. It should be replaced with a frontal dashcam clip for
the final demonstration.

### Rule-based pipeline (src/) — tuned preset

`src/rule_based_eval.py` runs the original EAR/MAR/head-pose pipeline headless and
logs the same ground-truth comparison. Thresholds tuned on the DMD face camera are
available as `--preset dmd` (also supported by `src/main.py`):

| Threshold | Original | DMD preset |
|---|---|---|
| EAR | 0.30 | **0.12** |
| MAR | 0.60 | **0.65** |
| yawn duration | 1.0 s | **0.30 s** |
| microsleep duration | 0.40 s | **0.30 s** |
| PERCLOS | 0.15 | **0.40** |

```powershell
venv\Scripts\python.exe src\rule_based_eval.py --preset dmd --no-distraction `
  --annotation "deep-learning-model/raw/dmd/dmd/gB/9/s5/gB_9_s5_2019-03-07T16;31;48+01;00_rgb_ann_drowsiness.json"

venv\Scripts\python.exe src\main.py --video <video> --preset dmd
```

Results on the same held-out video:

| Configuration | Accuracy | alert R/P | drowsy R/P | yawning R/P |
|---|---|---|---|---|
| original thresholds (gB_9) | 0.383 | 0.29 / 0.83 | 0.97 / 0.21 | 0.29 / 1.00 |
| tuned thresholds (gB_9) | 0.867 | 0.99 / 0.86 | 0.60 / 0.90 | 0.42 / 1.00 |
| tuned thresholds (gA_5, validation) | 0.886 | 1.00 / 0.90 | 0.60 / 0.68 | 0.41 / 1.00 |
| CNN + eyes model (gB_9) | 0.893 | 0.97 / 0.92 | 0.56 / 0.98 | 0.81 / 0.70 |

`--no-distraction` is used for scoring because DMD's drowsiness subset has no
distraction labels. The tuned EAR/MAR values are specific to this camera/aspect
ratio; the original defaults remain for the thesis's original video.

### Recommended next steps

* Add **more DMD participants**, especially women and glasses-wearers, and/or the
  DMD distraction subset.
* Use **scale-normalised crops** (fixed face-to-frame ratio) instead of a fixed
  margin, and/or per-source margins.
* Fine-tune the last backbone stage on target-domain footage with augmentation.
* Increase yawn coverage (710 training frames after MAR filtering is small).

---

## 9. Next step (fusion with the rule-based system)

`predict.py` produces a state label + confidence per frame. To fuse it with the
existing `src/main.py` outputs, compute a combined score, e.g.
`final_state = CNN label` for yawning/distraction and keep `PERCLOS`/`eyes-closed`
duration logic for microsleep, or average the CNN probability with the EAR/MAR/head-pose
flags. That fusion is the natural thesis contribution on top of this classifier.

---

## 10. DMD gaze & distraction late-fusion model (eye + mouth)

> **Superseded for the thesis comparison by the integrated DMD distraction
> branch documented in `../FINAL_RESULTS.md`.** The section below describes the
> earlier separate model and its old `gA_1`/`gC_13` test split. The current
> integrated branch uses `gB_9` + `gE_29` as test and is the official result.

A second model reuses the dual-crop idea on the DMD **gaze** and **distraction**
recordings. It is a binary detector: `alert` vs `distracted`.

### 10.1 Data and labels

Only the RGB **face** video (`*_rgb_face.mp4`) is read. The body, hands and mosaic
streams are not extracted, and every `hands_*`, `moving_hands/*` and
`hand_on_gear/*` annotation is ignored.

| Split | Participants |
|---|---|
| train | gA_5, gB_6, gB_7, gB_9, gB_10, gC_14, gE_28, gF_23, gZ_33, gZ_36 (glasses) |
| val | gE_29 (glasses), gZ_37 |
| test | gA_1 (glasses), gC_13 |

The split is by participant, so no subject appears in two splits. Glasses wearers
are present in all three splits.

Distraction annotations:

| Annotation | Label |
|---|---|
| `driver_actions/safe_drive`, `standstill_or_waiting`, `change_gear`, `gaze_on_road/looking_road` | alert |
| `driver_actions/reach_side`, `radio`, `drinking`, `talking_to_passenger`, `hair_and_makeup`, `reach_backseat`, `phonecall_*`, `texting_*`, `talking/talking`, `gaze_on_road/not_looking_road` | distracted |
| `driver_actions/unclassified` | ignored |

Gaze-only annotations: `front` / `front_right` / the three mirrors → alert;
`left` / `right` / `infotainment` / `steering_wheel` → distracted;
`not_valid` and `blinks/blinking` → ignored. Distraction wins when intervals overlap.

### 10.2 Crops and late fusion

Each sampled RGB face frame goes through MediaPipe Face Landmarker (YuNet box
fallback) and produces two paired 224 px crops:

* **eye branch** — both eyes + eyebrows, same geometry as `regions.eye_region`;
* **mouth branch** — lips + chin + nose base, same geometry as `regions.mouth_region`.

Both branches are MobileNetV4-ConvSmall with a frozen backbone and a linear head.
The decision is fused late per frame:

```
p_distracted = w * p_eye + (1 - w) * p_mouth
```

`w` and the threshold are selected on the validation participant crops by
macro-F1. Video probabilities are rolled over 0.5 s before thresholding.

### 10.3 Commands

```powershell
cd deep-learning-model

# 1. Catalogue the archives (writes session/glasses metadata)
..\venv-dl\Scripts\python.exe src\catalog_gaze_distraction.py

# 2. Build paired eye/mouth crops (only RGB face videos)
..\venv-dl\Scripts\python.exe src\prepare_gaze_distraction.py --overwrite

# 3. Train both branches and evaluate on the held-out test participants
..\venv-dl\Scripts\python.exe src\train_gaze_distraction.py --epochs 30

# 4. Late-fusion distraction test on 3 held-out videos (one glasses wearer)
..\venv-dl\Scripts\python.exe src\benchmark_gaze_distraction.py
```

Outputs:

```
data_gaze_distraction/{eye,mouth}/{train,val,test}/{alert,distracted}/
outputs/gaze_distraction_manifest.csv
outputs/gaze_distraction_summary.json
checkpoints/gaze_eye/best.pt
checkpoints/gaze_mouth/best.pt
outputs/gaze_distraction/fusion.json
outputs/gaze_distraction/test_per_video.{csv,json}
outputs/gaze_distraction/test_per_video_accuracy.png
outputs/gaze_distraction/test_crop_fusion.json
outputs/gaze_distraction/test_branch_diagnostics.json
outputs/gaze_distraction/test_<session>.{csv,png}
```

### 10.4 Results (this run)

Dataset built from all 65 RGB face sessions (49 distraction + 16 gaze), split by
participant:

| Split | alert | distracted | Participants |
|---|---:|---:|---|
| train | 12,000 | 12,000 | 10 |
| val | 3,000 | 3,000 | gE_29 (glasses), gZ_37 |
| test | 4,000 | 4,000 | gA_1 (glasses), gC_13 |

Branch training (MobileNetV4-ConvSmall frozen + linear head, cached features):

| Branch | Best epoch | Val macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| Eye | 11 | 0.692 | 0.638 | 0.630 |
| Mouth | 12 | 0.682 | 0.709 | 0.709 |

Late fusion on validation crops: `w_eye = 0.50`, `w_mouth = 0.50`,
threshold `0.475`, validation macro-F1 **0.734** (better than either branch).

Held-out 3-video distraction test (one glasses wearer forced):

| Video | Glasses | Frames scored | GT distracted | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|
| `gA_1_s3` | yes | 615 | 27% | **0.434** | 0.430 |
| `gC_13_s2` | no | 4,064 | 67% | **0.755** | 0.713 |
| `gC_13_s3` | no | 605 | 19% | **0.841** | 0.723 |
| mean over videos | | | | 0.677 | 0.622 |
| frame-weighted (total 5,284) | | 5,284 | | **0.728** | |

Branch diagnostic at the same threshold:

| Video | Eye-only F1 | Mouth-only F1 | Fused F1 |
|---|---:|---:|---:|
| `gA_1_s3` (glasses) | 0.291 | **0.749** | 0.430 |
| `gC_13_s2` | 0.584 | 0.640 | **0.713** |
| `gC_13_s3` | 0.673 | 0.684 | **0.723** |

**Glasses finding.** The unseen glasses wearer (`gA_1`) is the failure case:
the eye branch becomes biased toward `distracted` and pulls the 50/50 fusion
with it, while the mouth branch stays accurate. This is the same glasses/domain
weakness seen in the earlier `gE_29` drowsiness test. The validation glasses
participant (`gE_29`) does **not** show the same bias, so the validation data
still selects the 50/50 fusion; the failure is specific to the unseen glasses
style. A glasses-aware fusion weight or glasses-robust eye crops is the natural
next step.

Fused metrics on the full held-out crop test set (8,000 paired crops, same
threshold) confirm the same pattern:

| Participant | Frames | Accuracy | Macro-F1 | Predicted distracted rate |
|---|---:|---:|---:|---:|
| `gA_1` (glasses) | 4,071 | 0.636 | 0.601 | 0.775 |
| `gC_13` | 3,929 | 0.760 | 0.760 | 0.513 |
| all | 8,000 | 0.697 | 0.690 | 0.647 |



