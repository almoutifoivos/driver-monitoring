# Local LangGraph Automotive Cockpit Decision Engine

A local multi-agent safety and HMI orchestration layer for a Driver Monitoring
System (DMS). It combines a deterministic safety supervisor with two local
Ollama agents:

```text
DMS metrics + vehicle telemetry
            |
            v
  [aggregator]  deterministic, no LLM
       |                    \
       | hard override       \ normal
       v                      v
     END              [risk_evaluator]  qwen2.5:3b
   CRITICAL                  |
   emergency HMI             v
                     [hmi_orchestrator] qwen2.5:3b
                             |
                             v
                            END
```

The override branch never constructs or calls an LLM. The normal branch uses
Ollama structured output, validated by Pydantic, with a deterministic
guardrail layer as the final authority.

## 1. What is real and what is overlaid

The real-video scenarios use the **DMD `gB_9` test-split video**:

```text
deep-learning-model/raw/dmd/dmd/gB/9/s5/
  gB_9_s5_2019-03-07T16;31;48+01;00_rgb_face.mp4
```

For each scenario window, `ingest/extract.py` runs the actual checkpoints and
the actual MediaPipe pipeline:

* `deep-learning-model/checkpoints/best.pt` - MobileNetV4
  `alert/distracted/drowsy/yawning`
* `deep-learning-model/checkpoints/eyes/best.pt` - eye open/closed
* `src/rule_based_eval.py` - EAR, MAR, head pose, PERCLOS, microsleep duration

The extractor processes **12 s of pre-roll** before the requested window so the
10 s PERCLOS statistic has a valid history, then crops the merged CSV back to
the scenario window. The generated files are in `data/real/gB9/{A,B,C}.csv`.

Only the vehicle signals are overlaid: DMD is a driver-monitoring dataset and
does not contain a CAN bus. Speed, lane-departure warning and time of day are
scenario context, stated in every report.

The camera yaw baseline (`-16.77 deg`) is computed from the first 10 s of the
full-session rule CSV. The engine receives the calibrated deviation from that
baseline, while the raw yaw is still printed for traceability.

### Real scenario anchors

| Scenario | Time | Key real values | Result |
|---|---|---|---|
| A nominal | 20.027 s | EAR 0.532, PERCLOS 0.027, yaw deviation -4.9 deg, CNN alert | LOW / NOMINAL |
| B distraction | 79.503 s | raw yaw 35.0 deg (deviation 51.8), PERCLOS 0.228, CNN raw alert, geometry distraction | HIGH / DISTRACTION, yellow HUD, suppression |
| C microsleep | 163.777 s | EAR 0.045, `closed_s` 3.09, `p_closed` 0.96, CNN drowsy, lane departure | override, CRITICAL, flash + alarm + haptics |

The synthetic fixtures in `ingest/synthetic.py` reproduce the exact task
values (EAR 0.28 / 0.10, yaw 35.0, microsleep 2.1 s, PERCLOS 0.48).

## 2. Safety policy

Hard safety override (deterministic, no LLM):

```text
microsleep_duration_sec >= 1.5
OR perclos > 0.40
OR (cnn_eye_closed_prob >= 0.70 AND lane_departure_warning)
```

When triggered, the aggregator fills the complete CRITICAL risk and HMI payload
and the graph routes `aggregator -> END`.

HMI minimum policy:

| Risk / cause | HUD | Audio | UI suppression | Ambient | Haptics |
|---|---|---|---|---|---|
| LOW / NOMINAL | NONE | NONE | No | CALM_BLUE | No |
| MEDIUM | INFO_YELLOW | CHIME_LOW | Yes | AMBER | No |
| HIGH / DISTRACTION | INFO_YELLOW | CHIME_HIGH | Yes | AMBER | Yes |
| HIGH / FATIGUE | WARNING_RED | CHIME_HIGH | Yes | RED | Yes |
| CRITICAL override | CRITICAL_FLASH | CONTINUOUS_ALARM | Yes | BRIGHT_RED | Yes |

The LLM cannot under-alert. A nominal sensor envelope is clamped to LOW; a
distraction cannot be relabelled as fatigue when the head-turn evidence
dominates; CRITICAL is reserved for the deterministic bypass.

## 3. Environment setup

The decision engine runs in `venv-agents`:

```powershell
python -m venv venv-agents
.\venv-agents\Scripts\python.exe -m pip install -U pip
.\venv-agents\Scripts\python.exe -m pip install -r cockpit_decision_engine\requirements.txt
```

Ollama is required for the live agents:

```powershell
winget install --id Ollama.Ollama -e
ollama pull qwen2.5:3b
```

Verify:

```powershell
Invoke-WebRequest http://127.0.0.1:11434/api/tags -UseBasicParsing
```

The video extractor uses the existing computer-vision environment `venv-dl`
(torch + timm + MediaPipe), so the agent environment stays small.

## 4. Run

Full verification with synthetic and real scenarios, timeline, live Ollama:

```powershell
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.main --source both
```

Real video only:

```powershell
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.main --source real
```

Re-extract the three real windows from the source MP4:

```powershell
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.main --source real --refresh
```

Offline contract run (no Ollama, still applies all guardrails):

```powershell
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.main --source both --no-llm
```

Generate the result figures from the latest JSON report:

```powershell
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.plot_results
```

Outputs:

```text
outputs/cockpit_decision_engine/cockpit_results_bar.png
outputs/cockpit_decision_engine/cockpit_results_timeline.png
```

Compare CNN, EAR/MAR and the AI-agent layer:

```powershell
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.compare_methods
```

Outputs:

```text
outputs/cockpit_decision_engine/method_comparison_three_way.png
outputs/cockpit_decision_engine/method_comparison.csv
outputs/cockpit_decision_engine/method_comparison.json
```

Run the driver-state benchmark where all three methods are evaluated on the
same held-out `gB_9` frames:

```powershell
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.evaluate_state
```

Outputs:

```text
outputs/cockpit_decision_engine/state_comparison_gB9.png
outputs/cockpit_decision_engine/state_benchmark_gB9.csv
outputs/cockpit_decision_engine/state_benchmark_gB9.json
```

Tests:

```powershell
.\venv-agents\Scripts\python.exe -m pytest -v
```

The `live` marker is the Ollama integration test; the rest of the suite uses a
deterministic fake client.

## 5. Verification report

The console report includes:

* input metrics and provenance (video path, anchor time, frame, checkpoints)
* the graph path and per-node latency
* the 1 s real-video timeline with risk/cause/HUD/audio/suppression
* LLM calls, parse retries and unhandled schema failures
* a PASS/CHECK row per scenario

A structured JSON report is written to
`outputs/cockpit_decision_engine/report_<timestamp>.json`.

Two figures are generated from that report:

* `cockpit_results_bar.png` - grouped risk bars with HMI diamonds, mean lines,
  split headers and per-scenario latency/LLM annotations, in the same visual
  language as the DMD benchmark figure.
* `cockpit_results_timeline.png` - one-second real-video decision timeline,
  with deterministic override regions shaded.

## 5.1 Three-method comparison

The CNN state heads and EAR/MAR pipeline are frame classifiers and are directly
comparable on the same 16 DMD videos. The CNN's distraction branch is a
separate multi-label output. The AI agent is a decision layer, so it is
evaluated on contract pass rate, schema validity, override consistency and
latency.

| Criterion | CNN (integrated multi-head) | EAR/MAR rule-based | AI shadow layer (LangGraph + qwen2.5:3b) |
|---|---|---|---|
| Input | face/eye/mouth pixels | 68 landmarks | fused CNN + geometry + telemetry |
| Output | state + separate distraction flag | rule state + timers | risk grade + cause + HMI actions |
| Accuracy (16 DMD) | **0.867** | 0.820 | n/a (decision layer) |
| Macro-F1 | **0.785** | 0.716 | n/a |
| Test accuracy (gB_9, gE_29) | **0.895** | 0.713 | n/a |
| Test macro-F1 (gB_9, gE_29) | **0.863** | 0.576 | n/a |
| Alert recall | 0.949 | **0.955** | n/a |
| Drowsy recall | 0.498 | **0.656** | n/a |
| Yawning recall | **0.803** | 0.458 | n/a |
| Per-frame latency (CPU) | 42.9 ms | **12.3 ms** | n/a |
| Decision latency | n/a | n/a | 2.15 s explanation / **0.048 ms emergency HMI** |
| Hard override | no | threshold logic only | **7/7, 0 LLM calls** |
| HMI orchestration | no | no | **yes** |
| Explainability | low | medium | **high** |
| Scenario contract | n/a | n/a | **6/6 anchor, 42/42 schema valid** |

The test accuracy / macro-F1 rows use the current dual-crop export
(`gB_9` 0.909/0.848, `gE_29` 0.883/0.882). The per-class recall rows below are
still 16-video means, not test-only values; use section 5.4 for the fair split.

Key findings:

* CNN is the stronger frame classifier overall: +4.7 pp accuracy, +6.9 pp
  macro-F1 on the 16-video mean, and much better yawning recall (0.803 vs
  0.458). On the two held-out test videos the gap is larger: 0.895 vs 0.713
  accuracy and 0.863 vs 0.576 macro-F1.
* EAR/MAR wins alert recall (0.955 vs 0.949) and drowsy recall on the 16-video
  mean (0.656 vs 0.498), is ~3.5x faster per frame, and beats the CNN on the
  `gZ_36` validation video (0.821 vs 0.682). On the two test videos its drowsy
  recall collapses to 0.180, mainly because of `gE_29`.
* The AI shadow layer is not a replacement for either classifier. It consumes
  their outputs and adds risk grading, explanation and a deterministic HMI
  policy. The normal explanation path takes ~2.1 s because of two LLM calls;
  the emergency HMI override takes ~48 us and calls no LLM.

### 5.2 Same-frame driver-state benchmark on held-out gB_9

> **Superseded by section 5.4.** This single-video benchmark used `gB_9`,
> which was also used to design the original AI prompt/guardrail. The fair
> 14/2 results are in section 5.4. The old numbers are kept here only for
> traceability.

To make the comparison apples-to-apples, the AI was also asked to determine the
driver state directly. All methods were scored on the same 129 one-second
samples from the held-out gB_9 test video (DMD OpenLABEL ground truth, blinks
ignored; ALERT=95, DROWSY=17, YAWNING=17).

| Method | Accuracy | Macro-F1 | Alert recall | Drowsy recall | Yawning recall |
|---|---:|---:|---:|---:|---:|
| CNN | **0.891** | **0.812** | 0.958 | 0.588 | **0.824** |
| EAR/MAR | 0.861 | 0.737 | **0.990** | 0.588 | 0.412 |
| AI raw (LLM only) | 0.775 | 0.566 | 0.937 | **0.647** | 0.000 |
| AI + state guardrail | 0.853 | 0.793 | 0.926 | **0.647** | 0.647 |

Findings:

* The **raw 3B LLM is not a better state classifier** than the CNN. It is
  competitive on alert and drowsy recall but completely misses yawning
  (0.000 recall); it often labels a yawn as `DISTRACTED`.
* The **AI + deterministic state guardrail** recovers yawning recall to 0.647
  and reaches 0.853 accuracy / 0.793 macro-F1, but this is a hybrid result:
  much of the yawning correction comes from the rule layer.
* The **CNN remains the best state estimator** (0.891 accuracy, 0.812 macro-F1),
  especially for yawning. EAR/MAR remains the fastest and the best on alert
  recall.
* The AI state call takes **1.46 s mean (one LLM call)**; the full LLM
  explanation path uses two calls (~2.15 s). The emergency deterministic HMI
  override is **0.048 ms** and calls no LLM. CNN is 42.9 ms/frame and EAR/MAR
  12.3 ms/frame. This latency is a system limitation and should be reported,
  not hidden by the override.

**Thesis implication:** if the claim is "the AI alone determines the driver
state best", the data do not support it. The defensible claim is that the CNN
and EAR/MAR are strong perception/geometry state estimators, while the AI adds
risk reasoning, HMI orchestration and a safety layer. The hybrid agent is
competitive in macro-F1, but it depends on the deterministic state guardrail for
yawning and for the emergency path.

### 5.3 Performance cost and change-detection latency

> **Superseded for the AI claim by section 5.4.** The old table below counts a
> decision made inside the event even if the inference latency pushes the
> output past the event end. The effective-before-end table in 5.4 is the
> safety-relevant metric.

Measured on the same `gB_9` video. CNN and EAR/MAR use 300 decoded frames; video
decode is excluded from per-frame compute. The AI is measured on 129 one-second
state decisions plus the full cockpit run. The AI was not handicapped or moved
to smaller hardware: it runs on the GPU through Ollama.

| Metric | CNN | EAR/MAR | AI shadow |
|---|---:|---:|---:|
| Per-input latency | 42.9 ms/frame | **12.3 ms/frame** | 1.46 s/state decision |
| Throughput | 23.3 fps | **81.5 fps** | 0.69 state/s |
| Full LLM explanation path | n/a | n/a | 2.15 s (0.47/s) |
| Emergency HMI override | n/a | n/a | **0.048 ms (20.8k/s)** |
| Peak memory | 591 MB CPU | **224 MB CPU** | 2.2 GB GPU |
| Model artifact | 23 MB | **3.6 MB** | 1.9 GB |
| CPU time/frame | 242 ms | 51 ms | GPU-backed |

The legacy detection rows are removed from this table because the old metric
counts decisions made inside the event even when the output arrives after the
event. Use section 5.4 and `effective_detection_split.png` for the current
effective-detection result.

**Detection latency** = first correct state output after the event onset plus
the method's inference latency. The AI number includes its 1 s decision sampling
and 1.46 s state-call time, so it is structurally slower than frame-level
methods. Misses are counted as misses.

**Resource conclusion:** the AI has the largest resource cost and is the slowest
to react to face changes. That is a real deployment constraint for a car, not a
weakness to explain away. The frame-level methods run comfortably above camera
frame rate on CPU; the AI does not. Its appropriate role is event-triggered
reasoning, HMI orchestration and risk explanation, with the deterministic
override reserved for the ~57 us emergency path. If the AI must run continuously,
it needs a dedicated GPU, a smaller/faster model, batched or parallel calls, and
a real-time scheduler.

Generate these measurements:

```powershell
.\venv-dl\Scripts\python.exe cockpit_decision_engine\bench_speed.py --method cnn
.\venv-dl\Scripts\python.exe cockpit_decision_engine\bench_speed.py --method rule
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.evaluate_detection
```

Outputs:

```text
outputs/cockpit_decision_engine/performance_cost.png
outputs/cockpit_decision_engine/detection_benchmark.json
outputs/cockpit_decision_engine/detection_benchmark.csv
outputs/cockpit_decision_engine/bench_cnn.json
outputs/cockpit_decision_engine/bench_rule.json
```

Representative results on this machine (CPU inference with `qwen2.5:3b`):

```text
20 tests passed
6 anchor scenarios + 22 timeline ticks passed
LLM calls: 8 anchor + 34 timeline = 42
parse retries: 0
unhandled schema errors: 0
override bypasses: 2 anchor + 5 timeline = 7
aggregator latency: < 1 ms
risk/hmi agents: roughly 1.0-1.8 s each
critical override: ~30-70 us, 0 LLM calls
total decision time for the full run: ~51 s (CPU)
```

## 5.4 Fair 14/2 evaluation protocol (current)

The comparison uses the CNN's own participant split:

* **Development**: the 14 DMD videos the CNN trains/validates on.
* **Test**: the two CNN test videos, `gB_9` and `gE_29`.
* The CNN checkpoint and dual-crop thresholds are **not tuned**.
* The rule thresholds are tuned on the 14 development videos only; the test
  videos are never used in the search.
* The AI has no learned parameters. Its prompt/guardrail are frozen for the
  test; the rule thresholds used by the guardrail come from the 14-video search.

Commands:

```powershell
# Rule thresholds: 14-video development set, 2-video held-out test
.\venv-dl\Scripts\python.exe src\tune_rule_thresholds.py --run-test

# Per-frame dual-crop CNN export for the two test videos
.\venv-dl\Scripts\python.exe deep-learning-model\src\benchmark_videos.py `
  --dual-crop --only-participants gB_9,gE_29 `
  --frames-dir deep-learning-model\outputs\dual_frames --out-tag dual_test --force

# AI state benchmark on the same two test videos
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.evaluate_ai_split
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.evaluate_ai_split `
  --targets gB9,gE29 --merge-existing

# Event-level effective detection
.\venv-agents\Scripts\python.exe -m cockpit_decision_engine.evaluate_detection_split
```

Rule results on the 14/2 split (actual MediaPipe pipeline):

| Set | Videos | Accuracy | Macro-F1 | Drowsy recall | Yawn recall |
|---|---:|---:|---:|---:|---:|
| Tuning (CNN train/val) | 14 | 0.833 | 0.744 | 0.710 | 0.460 |
| Test `gB_9` | 1 | 0.831 | 0.690 | 0.554 | 0.489 |
| Test `gE_29` | 1 | 0.595 | 0.462 | 0.054 | 0.417 |
| Pooled test | 2 | 0.709 | 0.555 | 0.200 | 0.443 |

The old `gB_9` value (0.867 / 0.742) was in-sample because the old preset was
tuned on `gB_9`; it is not reported as a test result.

The `gE_29` drowsy failure is a **global-threshold problem**, not a landmark
failure: GT drowsy frames have mean EAR 0.266 / median 0.237, only 11.6% below
the tuned `EAR < 0.18`; alert median is 0.532. A mean-EAR threshold of 0.30
would give ~0.76 drowsy recall at 84/2,944 alert false positives. The live rule
is lower (0.054) because it requires both eyes below threshold and PERCLOS/
microsleep depend on the same closure.

Integrated CNN state heads on the same test videos (no tuning):
`gB_9` 0.907 / 0.844 and `gE_29` 0.883 / 0.882; pooled 0.895 / 0.863.
The AI state benchmark uses this state-only per-frame stream. The DMD
distraction branch is a separate multi-label output; it is not forced into the
drowsy/yawn state.

### Integrated DMD distraction branch

The CNN now has a DMD-trained distraction eye+mouth branch instead of the
StateFarm `distracted` class:

* train: 9 participants, 12k alert + 12k distracted crops
* val: `gA_5`, `gC_13`, `gZ_36`, 3k + 3k
* test: `gB_9`, `gE_29`, 2,499 alert + 2,430 distracted crops

| Branch | Test accuracy | Test macro-F1 |
|---|---:|---:|
| Eye distraction | 0.680 | 0.679 |
| Mouth distraction | 0.638 | 0.638 |

Late fusion: `w_eye=0.55`, `w_mouth=0.45`, threshold `0.45` (val macro-F1
0.734). On the eight held-out `gB_9`/`gE_29` DMD gaze/distraction sessions:
**0.646 frame-weighted accuracy / 0.540 mean macro-F1**.

Same-frame three-way comparison (328 sampled frames; 136 alert / 192 distracted;
5 s sampling; same DMD labels for all methods):

| Method | Accuracy | Macro-F1 | Alert recall | Distracted recall |
|---|---:|---:|---:|---:|
| CNN (learned eye+mouth branch) | **65.5%** | **63.9%** | 52.9% | **74.5%** |
| EAR/MAR (calibrated yaw rule) | 50.9% | 50.9% | **61.0%** | 43.8% |
| AI shadow (fused CNN/rule context) | 51.8% | 51.6% | 53.7% | 50.5% |

**PNG:** `outputs/cockpit_decision_engine/distraction_model_comparison.png`

The branch over-fires on the `gB_9` drowsiness session (`1,743/1,764` frames),
so it is kept as a separate distraction output rather than overriding the
drowsy/yawn state. This is a real specificity limitation.

**PNGs:** `deep-learning-model/outputs/gaze_distraction_integrated/test_gB9_gE29/test_per_video_accuracy.png`
and the combined state/distraction metrics figure
`outputs/cockpit_decision_engine/metrics_comparison_integrated.png`.

### AI state benchmark on the 14/2 split

271 one-second samples (`gB_9` 129 + `gE_29` 142):
ALERT=165, DROWSY=61, YAWNING=45.

| Method | Accuracy | Macro-F1 | Alert R | Drowsy R | Yawn R |
|---|---:|---:|---:|---:|---:|
| CNN (integrated state) | **0.886** | **0.865** | 0.964 | 0.672 | **0.889** |
| EAR/MAR (tuned) | 0.701 | 0.551 | 0.958 | 0.180 | 0.467 |
| AI raw (LLM only) | 0.749 | 0.567 | **0.982** | **0.672** | **0.000** |
| AI + guardrail | 0.742 | 0.790 | 0.764 | 0.639 | 0.800 |

The guardrail changed **91/271 (33.6%)** of the LLM decisions: 54 raised,
5 lowered, 32 relabelled. AI state latency was mean **1.46 s** / median
**1.39 s**. The LLM alone has **0.0 yawn recall**; the deterministic guardrail
recovers it to 0.800, but over-alerts (alert recall drops to 0.764) and does not
beat the CNN.

The LLM is given the rule vocabulary in the current prompt, so this is not a
prompt-starved baseline: even with the thresholds in front of it, it labels
yawns as `DISTRACTED` and needs the guardrail to recover them.

**Input check:** the LLM receives the full CNN probability context, including
`cnn_mouth_yawn_prob` and `cnn_face_state`, not just EAR/MAR. Of the 45 GT yawn
samples, the CNN predicted `yawning` in 40; 34 had `cnn_mouth_yawn_prob >= 0.60`
and `cnn_face_state = yawning`. On those 34 samples the raw LLM still produced
27 `DISTRACTED`, 6 `ALERT`, 1 `DROWSY`, and 0 `YAWNING`. The 0.000 recall is a
small-model attention/instruction-following failure, not input starvation.

Per test video:

| Video | CNN | EAR/MAR | AI raw | AI + guardrail |
|---|---:|---:|---:|---:|
| `gB_9` (no glasses) | **0.907 / 0.844** | 0.822 / 0.677 | 0.798 / 0.567 | 0.853 / 0.776 |
| `gE_29` (glasses) | **0.883 / 0.882** | 0.592 / 0.470 | 0.704 / 0.564 | 0.641 / 0.767 |

### Event-level effective detection

`output time = decision time + inference latency`. An event is effective only
if the output arrives before the annotated event ends.

| Event (n) | CNN before end | EAR/MAR before end | AI state before end | AI shadow before end | AI shadow within 1 s |
|---|---:|---:|---:|---:|---:|
| Drowsy (22) | **22/22** | 10/22 | 11/22 | **5/22** | **0/22** |
| Yawning (8) | **8/8** | 8/8 | 8/8 | **8/8** | **0/8** |

Only independent DMD OpenLABEL events are scored here. Distraction is
deliberately excluded: the rule-yaw proxy is method-specific and not a common
benchmark. The old 0/16 row was the state-only CNN on that proxy; it was not the
old StateFarm model and not the integrated branch. Distraction is evaluated
separately on DMD `gB_9`/`gE_29` gaze/distraction labels; the same-frame
three-way comparison is in the integrated branch section above.

The duration split is the key result:

| Drowsy event duration | CNN | EAR/MAR | AI state | AI shadow |
|---|---:|---:|---:|---:|
| short `< 2 s` (4) | **4/4** | 2/4 | **0/4** | **0/4** |
| medium `2–4 s` (18) | **18/18** | 8/18 | 11/18 | **5/18** |

The AI shadow catches every yawn before the event ends because yawns last
3.4–8.6 s, but it misses every short drowsy event and almost every medium
drowsy event. Median effective delay: CNN 0.65 s, EAR/MAR 0.48 s, AI state
2.36 s, AI shadow 2.72 s.

**AI shadow is not the emergency HMI.** The AI shadow column is the LLM state +
two-call explanation path. The deterministic override applies CRITICAL HMI in
**0.048 ms** with no LLM call. In the current synchronous graph, normal-path
decisions still await the LLM before the deterministic HMI is returned; that is
explanation overhead, not a decision dependency. A fully asynchronous “HUD
first, explanation later” layer requires the graph refactor described above.
Figure: `outputs/cockpit_decision_engine/effective_detection_split.png`.

## 6. File layout

```text
cockpit_decision_engine/
├── config.py             thresholds, model config, real-video windows
├── state.py              Pydantic schemas + CockpitState TypedDict
├── policy.py             deterministic override, risk floor, HMI policy
├── llm.py                ChatOllama JSON-schema client, retry/repair, fake client
├── tracing.py            per-node latency, Rich console trace, JSON report
├── nodes/
│   ├── aggregator.py
│   ├── risk_evaluator.py
│   └── hmi_orchestrator.py
├── ingest/
│   ├── synthetic.py      exact task fixtures
│   ├── real_video.py     real DMD window adapter
│   └── extract.py        venv-dl CNN + MediaPipe window extractor
├── graph.py              LangGraph assembly + emergency conditional edge
├── main.py               CLI + reporting
├── plot_results.py       benchmark-style bar chart + real-video timeline
├── compare_methods.py    CNN vs EAR/MAR vs AI-agent comparison figure/table
├── evaluate_state.py     legacy single-video gB_9 state benchmark
├── evaluate_ai_split.py  14/2 AI state benchmark + state_comparison_test.png
├── evaluate_detection_split.py 14/2 effective detection + figure
├── update_state_benchmark_integrated.py  update CNN column from integrated export
├── bench_speed.py        per-frame CNN/EAR-MAR speed + memory measurement
├── evaluate_detection.py legacy performance/detection figure
├── test_scenarios.py     synthetic, real-video, override, schema, live tests
├── requirements.txt
└── data/real/gB9/        freshly extracted real per-frame CSVs + manifests
```

## 7. Notes and limitations

* Qwen2.5-3B is a small model. Its free-text reasoning is sometimes imprecise
  (for example, it over-alerts on nominal inputs); the deterministic guardrails
  are intentionally the final authority.
* `qwen2.5:3b` is the default. Set `COCKPIT_LLM_MODEL` to switch models.
* The DMD drowsiness subset has no distraction labels; the real distraction
  scenario therefore fuses the four-class CNN with calibrated MediaPipe head
  pose. This fusion is explicit in the input report (`Raw CNN state` vs
  `CNN face`), not hidden.
* No production vehicle signals are present in DMD. The speed/lane overlay is
  documented in every provenance block.
