# How to run the systems, the tests and the results

All commands are for Windows PowerShell. Python 3.14 was used.

## 1. Install (once)

From the project folder:

```powershell
# Rules
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# CNN and hybrid
python -m venv venv-dl
.\venv-dl\Scripts\python.exe -m pip install -r deep-learning-model\requirements-dl.txt
```

The trained models and settings are in the repository. The first CNN run downloads
the pretrained backbone, so it needs internet once.

## 2. Run a system on a video

| System | Folder to start in | Command |
|---|---|---|
| Rules (opens a window, `q` closes it) | project folder | `.\venv\Scripts\python.exe src\main.py --video <video.mp4>` |
| CNN | `deep-learning-model` | `..\venv-dl\Scripts\python.exe src\drowsiness_realtime_predict.py --video <video.mp4>` |
| Hybrid | `deep-learning-model` | `..\venv-dl\Scripts\python.exe src\hybrid_realtime.py --video <video.mp4>` |

- The CNN and the hybrid save an annotated video and a CSV in
  `deep-learning-model/outputs/`, named `drowsiness_rt_<video>` and
  `hybrid_rt_<video>`. Add `--output <file.mp4>` to choose the place, or
  `--no-video` for the CSV only.
- For a DMD video, the program picks the models that never saw that driver. This
  uses the file name, so do not rename DMD videos. For any other video, the rules
  and the hybrid use fold 4 and the CNN fold 1. `--fold 1` to `5` overrides both.
- The rules analyse every frame, as in the reported detection results. Add
  `--target-fps 3` to analyse 3 frames per second like the CNN. This is faster but
  detects fewer events. The speed table shows it as the faster option.
- The hybrid also runs its rules on every frame. Add `--rules-at-cnn-rate` to run
  them on the CNN's 3 frames per second, the faster option in the speed table.
- The programs read video files. There is no webcam option yet.

**Alarm rule** (`hybrid/alarm.py`), at 3 decisions per second: drowsy needs 3
decisions in a row, yawning and distraction 2.

## 3. Run the tests

From the project folder:

```powershell
.\venv-dl\Scripts\python.exe -m unittest tests.test_alarm tests.test_face_crops -v

# All tests (about 1 minute)
.\venv-dl\Scripts\python.exe -m unittest discover -s tests
```

| Test | Checks | Needs the dataset |
|---|---|---|
| `test_alarm` | 2 or 3 in a row, lost face, when an alarm starts | No |
| `test_face_crops` | live image crops equal the training crops | No |
| `test_hybrid`, `test_hybrid_live`, `test_rule_live` | live and offline results agree | Partly |
| `test_rule_improvements` | rule features and scores | Partly |

`test_face_crops` is skipped in `venv`, because it needs the CNN packages. In a fresh
copy of the repository, 5 tests that need the dataset are skipped, and 6 fail because
their cached data is not included: 5 in `test_hybrid` and 1 in `test_rule_improvements`.

## 4. Reproduce the thesis results

Start in `deep-learning-model`:

```powershell
# Accuracy: runs the live systems on all recordings
..\venv-dl\Scripts\python.exe src\live_replay_eval.py

# Speed, CPU load and memory: about 10 minutes; opens a window. Close other programs first
..\venv-dl\Scripts\python.exe src\live_speed.py

# Figures from the two results above
..\venv-dl\Scripts\python.exe src\plot_realtime_final_report.py
```

| Script | Writes |
|---|---|
| `live_replay_eval.py` | `experiments/whole_frame_multilabel/results/live_replay/` (`summary.md`, `live_alarms.csv`, `confusion.json`, `checks.json`) |
| `live_speed.py` | `experiments/whole_frame_multilabel/results/live_speed.json` |
| `plot_realtime_final_report.py` | `realtime_results.png`, `realtime_2_vs_3_samples.png`, `realtime_confusion_events.png`, `realtime_confusion_decisions.png` and `realtime_speed.png` in `outputs/final_report/realtime/` of the project folder |

Useful options of `live_replay_eval.py`:

- `--parts report` rebuilds the tables without running the systems again.
- `--parts cnn`, `rules` or `hybrid` runs one system. Run the CNN before the hybrid,
  which uses its saved distraction scores.
- `--jobs 3` uses fewer CPU cores (default 5).

The commands for the offline tables and for training the hybrid are in
[`README.md`](README.md).

### Data needed

The results need files that are **not** in the repository:

| Data | Place in `deep-learning-model/` | Made by |
|---|---|---|
| DMD videos and labels | `raw/dmd/dmd/` | downloaded from the dataset owners |
| Sample list and image crops | `experiments/whole_frame_multilabel/` (`manifest.csv`, `crops/`) | `src/wfml_prepare.py` |
| CNN features | `experiments/whole_frame_multilabel/features/` | `src/wfml_features.py` |
| Face signals of every frame | `outputs/rule_based_cv/` | `src/rule_cv.py` and `src/rule_distraction_cv.py` in the project folder |
| Distraction labels and offline scores | `experiments/whole_frame_multilabel/results/distraction_final/` | kept on the project computer |

`live_speed.py` needs only one DMD video. Choose another one with `--video <video.mp4>`.
`--parts timing` measures only FPS and latency, `--parts cost` only CPU load and memory (about 7 minutes).

## 5. Train the distraction models again (not needed to run the systems)

In `deep-learning-model`, with the data above:

```powershell
..\venv-dl\Scripts\python.exe src\train_fold_distraction_f6.py
..\venv-dl\Scripts\python.exe src\merge_driver_models.py
```

The first script stops without saving if the models do not give the reported offline
scores.

## Limits

The results come from recorded videos of 14 drivers, not from a moving car. Speed was
measured on a desktop CPU (AMD Ryzen 5 5600, no GPU).
