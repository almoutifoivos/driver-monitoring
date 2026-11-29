# Whole-Frame Multi-Label Driver-State Model (WF-ML)

**Status:** experiment specification, not yet implemented  
**Scope:** DMD drowsiness + DMD gaze/distraction  
**Purpose:** answer the reviewer request for a controlled comparison between a
single whole-frame multi-output model and the current eye/mouth multi-crop
pipeline.

---

## 0. Model card

| Item | Specification |
|---|---|
| Name | WF-ML (Whole-Frame Multi-Label) |
| Input | one full DMD camera frame |
| Backbone | MobileNetV4-ConvSmall, ImageNet-1k, shared |
| Outputs | `p_drowsy`, `p_yawning`, `p_distracted` (three sigmoids) |
| `alert` | derived as “none of the three above threshold” |
| Loss | masked binary cross-entropy with logits |
| Class balancing | per-label `pos_weight`, computed on the training fold only |
| Training | frozen backbone + linear heads first; fine-tune the best arms later |
| Evaluation | driver-level grouped 5-fold cross-validation |
| Primary comparison | same folds, same frames, same labels as the V2 multi-crop pipeline |

The model is deliberately **multi-label**, not four-class softmax. This allows
`drowsy` and `yawning` to be active at the same time and removes the forced
mutual exclusivity that the reviewer objected to.

---

## 1. Claim being tested

The model exists to answer one question:

> Under the same driver-level folds, labels, backbone, training budget and
> evaluation protocol, does a whole-frame multi-label model outperform the
> current eye/mouth multi-crop pipeline?

Secondary question:

> Does a shared backbone with multiple outputs match or beat separate per-task
> heads?

If multi-crop wins under this protocol, the modular design is justified. If
WF-ML wins, there is evidence to switch.

---

## 2. Relation to the current V2 pipeline

The current V2 pipeline is:

- a face detector (MediaPipe, YuNet fallback),
- separate eye and mouth crops,
- four independent heads: eye state, mouth yawn, distraction eye, distraction
  mouth,
- late fusion of the distraction heads,
- a deterministic state policy (`yawning > drowsy > alert`) plus a separate
  distraction flag.

WF-ML replaces the detector/crop/late-fusion stage with one shared backbone over
the whole frame. It does **not** replace the temporal policy; the policy is
evaluated separately.

The comparison must therefore include at least three arms:

| Arm | Input | Backbone | Outputs |
|---|---|---|---|
| A: WF-ML | whole frame | shared | multi-label |
| B: face-crop multi-output | face crop | shared | multi-label |
| C: current V2 | eye + mouth crops | separate heads, late fusion | state + distraction |

Arm B separates “whole frame” from “shared backbone.” The reviewer’s critique
mixes those two claims, so they must be measured separately.

---

## 3. Data inventory and scope

Use **DMD only** for this arm.

| Source | Sessions | Drivers | Labels |
|---|---:|---:|---|
| DMD drowsiness | 16 recordings | 13 | `alert`, `drowsy`, `yawning` |
| DMD gaze/distraction | 65 sessions | 14 | `alert`, `distracted` |
| Union | 81 sessions | 14 | task-masked multi-label |

Drivers:

`gA_1`, `gA_5`, `gB_10`, `gB_6`, `gB_7`, `gB_9`, `gC_13`, `gC_14`,
`gE_28`, `gE_29`, `gF_23`, `gZ_33`, `gZ_36`, `gZ_37`.

Notes:

- `gB_10`, `gF_23` and `gZ_33` each have two drowsiness recordings.
  Both recordings must stay in the same fold.
- `gE_28` has gaze/distraction sessions but no drowsiness recording.
- `gE_29` is the glasses participant; it must remain a held-out case in every
  fold in which it is the test driver.

Do **not** mix StateFarm into this model. StateFarm is a different camera,
different subjects and a different domain. The current four-class state model
uses StateFarm for `distracted`; that is exactly why it is not a clean DMD model.

### Data-count note

`outputs/dataset_summary.json` and `outputs/dataset_manifest.csv` are
pre-MAR-filter snapshots and do not match the files on disk. The actual state
crops are:

| Split | Alert | Distracted | Drowsy | Yawning | Total |
|---|---:|---:|---:|---:|---:|
| train | 5,465 | 8,393 | 1,203 | 710 | 15,771 |
| val | 1,471 | 1,719 | 149 | 147 | 3,486 |
| test | 832 | 1,888 | 295 | 100 | 3,115 |

The 1,253 rows missing from disk are MAR-filtered: 1,114 yawning frames with
MAR < 0.30 and 139 alert frames with MAR > 0.35. Any report must use the
filtered counts, not the summary file.

For the whole-frame arm, the counts will differ because frames are sampled
directly from the videos. Build a new manifest and report its counts.

---

## 4. Driver-level folds

The fold file is created **before** frame extraction and is shared by every arm.

1. Assign each of the 14 drivers to exactly one outer fold.
2. Use 5 folds (2–3 test drivers per fold). Use leave-one-subject-out as a
   sensitivity analysis if compute allows.
3. Put all sessions and all frames of a driver in the same fold.
4. Balance folds by:
   - glasses / no glasses,
   - drivers with drowsiness sessions,
   - drivers with distraction sessions,
   - presence of yawning frames.
5. Save `folds.json` with the driver → fold mapping.

If a fold has no yawning frames, adjust the assignment manually and document it.
With 14 drivers, stratification is not optional.

### Inner validation

Inside each outer training set:

- hold out 2 drivers (or about 20% of drivers) as inner validation,
- use them for early stopping, per-label threshold selection and temporal-window
  selection,
- never touch the outer test drivers.

If compute allows, use 3 inner splits and average. Otherwise use one fixed inner
split per outer fold and document it.

---

## 5. Frame extraction and labels

### 5.1 Sampling

- Native DMD frame rate is about 29.76 fps.
- Sample at **3 fps** for frame-level training, validation and test:
  `step = round(fps / 3)`.
- For event-level evaluation, optionally sample at 10 fps or use the existing
  event pipeline.
- Keep the same sampled frame indices for WF-ML and the V2 baseline.

### 5.2 Views

- **Primary arm:** full `rgb_face` frame. This tests “more context than a face
  crop.”
- **Distraction arm:** `rgb_body`, `rgb_hands` or `rgb_mosaic`. The face camera
  may not show hands or phone, so it cannot test the “sees hands and phone”
  claim.
- A multi-view variant can fuse views, but it is a second experiment.

### 5.3 Labels

Build labels independently. Do not overwrite one class with another.

- `y_drowsy`: 1 for closure intervals ≥ 0.8 s, expanded to the enclosing blink,
  using the same logic as the current thesis.
- `y_yawning`: 1 for annotated yawn intervals, with the same MAR filter used in
  V2 if label consistency is required.
- `y_distracted`: 1 for DMD distraction/gaze labels, using the existing
  `build_frame_labels` logic.
- `m_state`: 1 for drowsiness sessions, 0 for distraction/gaze sessions.
- `m_distraction`: 1 for distraction/gaze sessions, 0 for drowsiness sessions.

If a drowsiness frame is both drowsy and yawning, both labels are 1. Do not
force a priority at the label level.

If a frame has no annotation for a task, mask that task’s loss. Do not treat it
as a negative.

### 5.4 Frame validity

- Exclude frames whose native label is `-1` (unlabelled, blink, transition).
- For the primary comparison, restrict evaluation to frames where the V2
  pipeline found a face and produced crops. Otherwise WF-ML and V2 are evaluated
  on different frame sets.
- Report the all-frame WF-ML result separately as a secondary analysis.

---

## 6. Manifest schema

One row per sampled frame:

```text
path, driver, session, view, frame_index, timestamp,
y_drowsy, y_yawning, y_distracted,
m_state, m_distraction,
fold
```

Outputs:

- `manifest.csv`
- `dataset_summary.json` with counts per label, per fold and per driver
- `folds.json`

Check before training:

- no driver appears in two folds,
- every fold has at least some drowsy, yawning and distracted positives,
- class counts per fold are reported,
- a visual sample of 20 frames per class has been inspected.

---

## 7. Preprocessing

For the whole frame:

- read the frame,
- letterbox to 224×224 (preserve aspect ratio, pad),
- convert BGR → RGB,
- apply ImageNet normalization.

Do not use a face detector for WF-ML. The point is that the model sees the whole
frame.

For the V2 baseline:

- use the existing face detector and eye/mouth crop geometry,
- same 224×224 resize and normalization.

For fairness:

- report the input resolution of each arm,
- if WF-ML uses 448 to compensate for the small face, report the extra compute,
- do not compare 224 whole-frame against 224 eye crops without discussing
  resolution.

---

## 8. Architecture

### 8.1 Primary WF-ML

```text
full frame 224×224
    -> MobileNetV4-ConvSmall (ImageNet-1k, frozen or fine-tuned)
    -> 1280-d feature
    -> dropout 0.2
    -> linear layer with 3 logits
    -> sigmoid: p_drowsy, p_yawning, p_distracted
```

This is a multi-label model: three independent sigmoids, no softmax.

### 8.2 Multi-task variant

```text
shared backbone
    -> state head: 3-class softmax (alert / drowsy / yawning)
    -> distraction head: 1 sigmoid
```

This cannot represent drowsy + yawning simultaneously, so it is an ablation, not
the primary model.

### 8.3 Shared-backbone face-crop variant

```text
face crop -> shared backbone -> 3 sigmoid outputs
```

This is arm B. It isolates the effect of parameter sharing from the effect of
input extent.

---

## 9. Loss and class balancing

Use masked binary cross-entropy with logits:

\[
L = \frac{\sum_i m_i \cdot \mathrm{BCE}(\hat y_i, y_i)}{\sum_i m_i}
\]

where `m_i` is the task mask.

Per-label class weighting:

- compute positive/negative counts on the training fold only,
- set `pos_weight = negatives / positives`, clipped to a sensible range,
- never use validation or test counts.

Report:

- class weights per fold,
- whether focal loss was used,
- whether oversampling was used.

Primary run: BCE + `pos_weight`. Focal loss is an ablation.

---

## 10. Training protocol

### 10.1 Outer loop

5-fold grouped by driver.

### 10.2 Optimizer

- AdamW,
- head LR 1e-3,
- weight decay 1e-4,
- cosine schedule,
- 1 epoch warmup,
- batch size 32,
- 30 epochs,
- early stopping on inner-validation macro-F1 or mean average precision,
- gradient clipping.

### 10.3 Frozen vs fine-tuned

Start with the frozen backbone + linear heads:

- extract features once per view and resolution,
- train the heads per fold,
- cheap and comparable to V2.

Then fine-tune the last 2 backbone blocks for the best two arms:

- backbone LR 1e-4,
- head LR 1e-3,
- same folds.

Do not fine-tune one arm and leave the other frozen. That is not a fair
comparison.

### 10.4 Augmentation

Use the same policy for both arms:

- random horizontal flip,
- small rotation (±10°),
- color jitter,
- mild scale/translation.

For whole frames, avoid aggressive random crops that can cut the driver out. For
crops, use the existing policy. If the policies differ, document why and treat it
as a confound.

### 10.5 Seeds

- Linear probe: one seed is acceptable for the first comparison.
- Fine-tuning: 3 seeds per fold, report mean ± std.

---

## 11. Thresholds and temporal policy

The model outputs probabilities; it does not output a final state by itself.

For each label:

- tune the threshold on the inner validation set,
- maximize F1 or balanced accuracy,
- report threshold mean ± std across folds,
- report PR curves.

For the display state:

- apply temporal smoothing (e.g. 0.5 s moving average),
- derive:
  - `yawning` if `p_yawning ≥ t_y`,
  - else `drowsy` if `p_drowsy ≥ t_d`,
  - else `alert`;
- keep `distracted` as a separate flag.

Evaluate and report two things separately:

1. raw multi-label outputs,
2. the derived state after the policy.

Otherwise the model and the rule are confounded.

---

## 12. Evaluation

### 12.1 Frame level

Per label:

- precision, recall, F1,
- AP and AUROC (threshold-free),
- 2×2 confusion matrix,
- support counts.

Overall:

- macro-F1 over labels,
- micro-F1,
- balanced accuracy,
- Hamming loss.

For the derived state:

- 3-class confusion matrix (`alert`, `drowsy`, `yawning`),
- per-class precision/recall/F1.

Per driver:

- same metrics for each held-out driver,
- especially `gE_29` (glasses) and `gB_9`.

### 12.2 Event level

Use the same event definitions as the thesis:

- drowsy event detected,
- detected before event end,
- within 1 s,
- median lag,
- yawn events detected,
- recovery.

### 12.3 Distraction

- per-session accuracy,
- balanced accuracy,
- MCC,
- Cohen’s kappa,
- FPR,
- majority-class baseline,
- per-driver results.

### 12.4 Latency

- exact CPU/GPU model,
- preprocessing time,
- backbone time,
- head time,
- end-to-end p50/p95,
- FPS at stride 1 and stride 3,
- include face detection and video decode in the end-to-end number,
- report separately if they are excluded.

### 12.5 Aggregation

- report every fold,
- mean ± std across folds,
- pooled out-of-fold confusion matrix,
- do not report only the best fold.

---

## 13. Comparison with the current multi-crop model

Run V2 on exactly the same folds and frames.

For each fold:

\[
\Delta = \text{WF-ML score} - \text{V2 score}
\]

on the same held-out drivers.

Report:

- per-fold Δ,
- mean Δ ± std,
- per-driver Δ,
- paired win/loss count.

Do not compare two unrelated averages. The paired comparison is the whole point
of using the same folds.

### Fairness checklist

- same drivers in test,
- same frames,
- same labels,
- same backbone and pretraining,
- same training budget,
- same augmentation policy (or documented difference),
- same threshold-tuning procedure,
- same temporal smoothing,
- same metrics,
- reported compute and resolution.

If one arm gets a higher resolution, more epochs or a different label definition,
the comparison is not controlled.

---

## 14. Ablations

Keep the main comparison minimal, then add:

| # | Ablation | Question |
|---|---|---|
| 1 | whole frame vs face crop vs eye+mouth | does input extent matter? |
| 2 | shared backbone vs separate heads | does parameter sharing matter? |
| 3 | multi-label vs multi-task | does coexisting-state output matter? |
| 4 | 224 vs 320 vs 448 input | is the result resolution-driven? |
| 5 | frozen vs fine-tuned | is the comparison capacity-driven? |
| 6 | BCE vs focal loss | is imbalance the bottleneck? |
| 7 | with vs without class weights | does balancing change the result? |
| 8 | with vs without temporal smoothing | model vs policy |
| 9 | face camera vs body/hands/mosaic | can the model see distraction cues? |

The first four are the ones the reviewer is actually asking about. The rest are
supporting evidence.

---

## 15. Artifacts

```text
experiments/whole_frame_multitask/
  folds.json
  manifest.csv
  dataset_summary.json
  config.yaml
  checkpoints/
    fold_1/
    fold_2/
    ...
  results/
    history.csv
    metrics.json
    predictions.csv
    confusion_matrices/
    latency.json
  README.md
```

The README must state:

- exact data used,
- number of drivers, sessions and frames,
- label definitions,
- class counts,
- fold assignment,
- training recipe,
- threshold provenance,
- what was tuned on validation vs test,
- known limitations.

---

## 16. Execution order

1. Freeze the current V2 results and the evaluation protocol.
2. Create `folds.json` by driver, shared by all arms.
3. Write the frame/label extractor and build `manifest.csv`.
4. Verify counts, folds, label sanity and visual samples.
5. Implement the multi-label dataset with task masks.
6. Implement the WF-ML model and masked loss.
7. Smoke-test on one fold with a tiny subset.
8. Run frozen-backbone 5-fold CV for:
   - WF-ML,
   - shared-backbone face crop,
   - V2 multi-crop.
9. Compare paired per-fold results.
10. Fine-tune the best two arms.
11. Tune per-label thresholds and temporal windows on inner validation.
12. Evaluate outer folds; aggregate mean ± std and pooled out-of-fold.
13. Benchmark latency and hardware.
14. Write the comparison report and update the thesis.

---

## 17. Definition of done

The reviewer’s request is answered when there is:

- a driver-level fold file used by both arms,
- WF-ML results on all outer folds,
- V2 results on the same folds and frames,
- per-label confusion matrices,
- per-driver results including the glasses case,
- mean ± std and paired Δ,
- latency on named hardware,
- an explicit statement of what was tuned on validation vs test,
- an explicit statement of the data scope.

At that point, the sentence “we compared whole-frame and multi-crop under the
same protocol” is true, and the modular design is either justified or replaced
by evidence.

---

## 18. Risks and non-goals

### Risks

- **Resolution mismatch:** whole frame at 224 may make the face too small.
  Report compute or use a compute-matched higher resolution.
- **Background shortcuts:** whole-frame models can learn the car interior or
  driver identity. Driver-level folds are essential.
- **Label harmonisation:** drowsiness and distraction are different scenarios;
  the task masks must be correct.
- **Class imbalance:** yawning is rare (710 training frames in the current
  crop dataset). Use per-label class weights and report counts.
- **Small n:** 14 drivers gives 2–3 test drivers per fold. Report per-fold and
  per-driver results, not only the mean.
- **Selection bias:** if the architecture is chosen on the same folds used for
  reporting, the estimate is optimistic. Use nested CV or a final untouched
  driver set.
- **Camera coverage:** the face camera may not show hands or phone. Do not claim
  otherwise without the body/hands/mosaic arm.

### Non-goals

- Replacing the current V2 pipeline before the comparison is finished.
- Claiming full-DMD generalisation from 14 drivers.
- Evaluating explanation quality of the LLM layer.
- Real-car deployment.

---

## 19. Open decisions

These must be fixed before implementation and recorded in `config.yaml`:

1. Primary view: full `rgb_face` frame, or body/hands/mosaic?
2. Input resolution: 224, 320 or 448?
3. Multi-label (3 sigmoids) or multi-task (state softmax + distraction sigmoid)?
4. Frozen linear probe first, or end-to-end fine-tuning from the start?
5. 5-fold or leave-one-subject-out as the primary estimate?
6. Which frames are used for the primary comparison: all labelled frames, or only
   frames where V2 found a face?
7. How many seeds for the final comparison?
8. What is the exact hardware and latency protocol?

The defaults in this document are: full `rgb_face` frame, 224×224, multi-label,
frozen linear probe first, 5-fold, V2-valid frames for the primary comparison,
one seed for the probe and three for fine-tuning.
