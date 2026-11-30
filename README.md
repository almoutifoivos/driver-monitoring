# Driver Monitoring

Real-time driver monitoring on the DMD (Driver Monitoring Dataset) with three methods:

| Method | Where | Description |
| --- | --- | --- |
| Rule-based EAR/MAR | `src/` | MediaPipe face landmarks -> EAR (drowsiness), MAR (yawning), PERCLOS and head pose (distraction) |
| CNN multi-crop | `deep-learning-model/src/` | Eye and mouth crops -> two MobileNetV4 branches -> late fusion of the distraction heads |
| CNN whole-frame | `deep-learning-model/experiments/whole_frame_multilabel/` | Whole frame -> multi-label CNN (drowsy / yawning / distracted), 5-fold cross-validation |

## Repository layout

```text
src/                                  Rule-based pipeline (main.py, rule_engine.py, metrics/)
models/                               MediaPipe face detector and landmarker (included)
deep-learning-model/
  checkpoints/                        Trained multi-crop weights (included)
  src/                                Shared CNN code, training, evaluation and inference
  experiments/whole_frame_multilabel/ Whole-frame experiment: config, folds, 5-fold checkpoints
```

All commands below are run from the repository root unless stated otherwise.

## Requirements

- Python 3.10 - 3.14 (tested on 3.14)
- CPU is enough; CUDA is optional

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision timm opencv-python mediapipe numpy pillow matplotlib pandas pyarrow
```

## Dataset

The dataset is not part of the repository. Download the DMD dataset and place the raw files here:

```text
deep-learning-model/raw/dmd/dmd/                          # drowsiness recordings (gA, gB, ... folders)
deep-learning-model/raw/dmd/gaze & distractions/*.tar.gz  # gaze/distraction session archives
```

The rule-based demo only needs a single video file and the included `models/face_landmarker.task`.

## 1. Rule-based EAR/MAR

Run the real-time pipeline on a video:

```powershell
python src/main.py --video path\to\video.mp4
python src/main.py --video path\to\video.mp4 --preset dmd
```

`--preset dmd` applies the thresholds tuned on the DMD face camera (EAR < 0.12, MAR > 0.65,
yawn > 0.30 s, microsleep > 0.30 s, PERCLOS > 0.40). Press `q` to close the window.

Tune the thresholds on the development split and benchmark on the held-out split:

```powershell
python src/tune_rule_thresholds.py --run-test
python src/benchmark_rule_based.py --preset dmd
```

Results are written to `deep-learning-model/outputs/rule_based/` and
`deep-learning-model/outputs/rule_based_per_video.csv`.

## 2. CNN multi-crop (eye + mouth, late fusion)

Build the session catalog, extract the eye/mouth crops and create the train/val/test manifest:

```powershell
python deep-learning-model/src/catalog_gaze_distraction.py
python deep-learning-model/src/prepare_gaze_distraction.py
```

Evaluate the included checkpoints:

```powershell
python deep-learning-model/src/benchmark_gaze_distraction.py --stride 3
python deep-learning-model/src/plot_gaze_distraction_benchmark.py `
  --results deep-learning-model\outputs\gaze_distraction\test_per_video.json `
  --output deep-learning-model\outputs\gaze_distraction\test_per_video_accuracy.png
```

The benchmark uses `checkpoints/gaze_eye/best.pt` and `checkpoints/gaze_mouth/best.pt` by
default and writes predictions and the calibrated fusion to
`deep-learning-model/outputs/gaze_distraction/`.

To retrain the two branches instead:

```powershell
python deep-learning-model/src/train_gaze_distraction.py --epochs 30 --device auto
```

This writes new checkpoints to `deep-learning-model/checkpoints/gaze_eye/` and
`deep-learning-model/checkpoints/gaze_mouth/` and history/metrics to
`deep-learning-model/outputs/gaze_distraction/`.

## 3. CNN whole-frame (5-fold)

The experiment directory contains `config.yaml`, `folds.json`, the 5-fold WF-ML checkpoints
(`checkpoints/wfml/fold_1.pt` ... `fold_5.pt`), the retrained V2 baseline checkpoints
(`checkpoints/v2/fold_1` ... `fold_5`) and the final model (`checkpoints/wfml_final/best.pt`).

Run the full pipeline from the `deep-learning-model` directory:

```powershell
cd deep-learning-model

python src/wfml_folds.py
python src/wfml_prepare.py
python src/wfml_eye_labels.py
python src/wfml_validate.py
python src/wfml_features.py --batch-size 64
python src/wfml_train.py
python src/wfml_baseline.py
python src/wfml_reference.py
python src/wfml_evaluate.py
python src/wfml_latency.py
python src/wfml_finalize.py
python src/wfml_report.py
```

Or run the same pipeline with the provided script:

```powershell
powershell -ExecutionPolicy Bypass -File experiments\whole_frame_multilabel\run_pipeline.ps1
```

`run_pipeline.ps1` uses `..\venv-dl\Scripts\python.exe` on line 5; change that path if your
virtual environment is named differently.

Run inference with the included final checkpoint:

```powershell
python src/wfml_predict.py --video ..\path\to\video.mp4 --output wfml_out.mp4
python src/wfml_realtime.py --video ..\path\to\video.mp4
```

Evaluation artifacts, predictions and plots are written to
`deep-learning-model/experiments/whole_frame_multilabel/results/`.
