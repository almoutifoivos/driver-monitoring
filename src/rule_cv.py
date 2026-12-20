"""Driver-level 5-fold cross-validation of the EAR/MAR rule engine.

Protocol mirrors the CNN drowsiness branch so the two methods are directly
comparable:

* the folds are the shared driver-disjoint 5-fold split in
  ``experiments/whole_frame_multilabel/folds.json`` (the drowsiness placement);
* thresholds are selected on the two inner-validation drivers of each fold and
  applied unchanged to that fold's outer-test drivers;
* every method is scored on exactly the same 3 fps manifest rows and labels the
  CNN uses (``true_state``: drowsy = closure >= 0.8 s, yawn = annotated yawn
  with a high-MAR mask, blink/transition rows excluded).  That is 6,838 state
  rows over 13 drivers / 16 drowsiness recordings; ``gE_28`` has no drowsiness
  recording and is excluded, as in the drowsiness branch;
* frame metrics are reported per fold (mean +/- sample SD, n=5), per driver
  (out-of-fold, n=13) and pooled, with the fold-majority baseline;
* event metrics use the same rules as the final report (predicted run >= 0.67 s,
  ground-truth event >= 0.8 s, alert episode >= 0.8 s);
* full and visible-only scores plus missed-due-to-not-seen accounting are
  written to ``dual_metrics.csv`` and the summary report (secondary diagnostic).

Two resolutions are evaluated:

``native``
    The rule runs causally on the native 29.76 fps stream (the deployed
    behaviour) and its state is sampled at the 3 fps evaluation rows.  The
    native per-frame EAR/MAR is cached under ``outputs/rule_based_cv/native``
    and built once with ``src/rule_based_eval.py``.

``3fps``
    The rule is replayed directly on the manifest's cached EAR/MAR rows, i.e.
    what a 3 fps-only implementation sees.

Threshold selection uses the same search space and search schedule as
``src/tune_rule_thresholds.py``.  Two selections are applied to every fold:

``macro_f1``
    Maximise macro-F1 on the inner-validation drivers (the current rule
    objective).
``fpr05``
    Maximise macro-F1 subject to drowsy FPR <= 0.05 on the inner-validation
    drivers, matching the CNN's deployed ``f1_fpr05`` false-alarm constraint.

Run from the repository root with the rule-based environment::

    .\\venv\\Scripts\\python.exe src\\rule_cv.py

Use ``--modes 3fps --samples 8 --only-folds 1`` for a fast smoke test and
``--extract-only`` to build the native cache without running the CV.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics as stats
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rule_engine import (  # noqa: E402
    CLASSES,
    FPS_DEFAULT,
    RuleThresholds,
    merge_counts,
    metrics_from_counts,
    score_counts,
    simulate_arrays,
)
from tune_rule_thresholds import (  # noqa: E402
    DEFAULT_PRESET,
    DMD_PRESET,
    PRESETS,
    SEARCH_GRID,
    combo_key,
    neighbours,
    objective,
    random_thresholds,
)

THESIS_ROOT = Path(__file__).resolve().parents[1]
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
MANIFEST_PATH = DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "manifest.csv"
FOLDS_PATH = DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "folds.json"
RECORDS_PATH = (
    DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "results"
    / "drowsiness_realtime" / "records.csv"
)
DMD_DIR = DEEP_ROOT / "raw" / "dmd" / "dmd"
RULE_EVAL = THESIS_ROOT / "src" / "rule_based_eval.py"
DEFAULT_OUT = DEEP_ROOT / "experiments" / "rule_based_cv"
DEFAULT_CACHE = DEEP_ROOT / "outputs" / "rule_based_cv" / "native"
PREDICTIONS_DIR = DEEP_ROOT / "outputs" / "rule_based_cv"

SAMPLE_FPS = 3.0
EVENT_MIN_EVENT_SECONDS = 0.8
EVENT_MIN_PRED_FRAMES = 2
FPR_BUDGET = 0.05
MODES = ("native", "3fps")
RULE_MODELS = (
    "rule_macro_f1",
    "rule_fpr05",
    "rule_dmd_preset",
    "rule_literature_preset",
)
MODELS = RULE_MODELS + ("majority_baseline",)
PRIMARY_PROTOCOL = "gated_ewma_raw_drowsy_z_yawning_f1_fpr05"
STATE_CLASSES = ("alert", "drowsy", "yawning")
STATE_INDEX = {name: index for index, name in enumerate(STATE_CLASSES)}

INT_FIELDS = {
    "frame_index", "fold", "y_drowsy", "y_yawning", "m_drowsy", "m_yawning",
    "m_yawning_loose", "v2_valid",
}
FLOAT_FIELDS = {"timestamp", "ear", "mar"}
METRIC_KEYS = (
    "accuracy", "macro_f1", "fpr_any", "drowsy_f1", "drowsy_precision",
    "drowsy_recall", "drowsy_fpr", "yawning_f1", "yawning_precision",
    "yawning_recall", "alert_f1", "alert_precision", "alert_recall",
    "drowsy_fp_open_eyes",
)
EVENT_KEYS = (
    "drowsy_events", "drowsy_detected", "drowsy_recall",
    "drowsy_within_1s_rate", "yawning_events", "yawning_detected",
    "yawning_recall", "yawning_within_1s_rate", "alert_episodes",
    "false_alarms_drowsy", "false_alarms_yawning", "false_alarms_any",
    "drowsy_false_alarm_rate", "yawning_false_alarm_rate",
    "false_alarm_rate", "false_alarms_per_min",
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def typed_row(raw: dict) -> dict:
    row = {}
    for key, value in raw.items():
        if key in INT_FIELDS:
            row[key] = int(float(value)) if value not in ("", None) else 0
        elif key in FLOAT_FIELDS:
            row[key] = float(value) if value not in ("", None) else float("nan")
        else:
            row[key] = value
    return row


def visibility_mask(rows: Sequence[dict]) -> list[bool]:
    """Causal drowsiness visibility: face found + finite EAR + finite MAR."""
    from dual_metrics import drowsiness_visibility
    return drowsiness_visibility(rows)


def true_state(row: dict) -> str:
    """Same state definition as ``wfml_baseline.true_state``.

    Reimplemented locally because the CNN module imports torch and this script
    runs in the rule-based environment.
    """
    if row["m_yawning"] and row["y_yawning"]:
        return "yawning"
    if row["m_drowsy"]:
        return "drowsy" if row["y_drowsy"] else "alert"
    return ""


def safe_name(text: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_")
    return cleaned or "item"


def empty_counts() -> dict:
    return {
        "frames_scored": 0,
        "correct": 0,
        "tp": {name: 0 for name in CLASSES},
        "fp": {name: 0 for name in CLASSES},
        "fn": {name: 0 for name in CLASSES},
        "support": {name: 0 for name in CLASSES},
        "drowsy_fp_open": 0,
        "open_support": 0,
        "drowsy_fp_yawn": 0,
        "yawn_support": 0,
    }


def flat_metrics(counts: dict) -> dict:
    metrics = metrics_from_counts(counts)
    n = counts["frames_scored"]
    drowsy_negatives = n - counts["support"]["drowsy"]
    alert_support = counts["support"]["alert"]
    out = {
        "frames_scored": int(n),
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "fpr_any": (
            (alert_support - counts["tp"]["alert"]) / alert_support
            if alert_support
            else 0.0
        ),
        "drowsy_fpr": (
            counts["fp"]["drowsy"] / drowsy_negatives
            if drowsy_negatives
            else 0.0
        ),
        "drowsy_fp_open_eyes": float(metrics["drowsy_fp_open_eyes"]),
        "drowsy_fp_yawns": float(metrics["drowsy_fp_yawns"]),
    }
    for name in STATE_CLASSES:
        per_class = metrics["per_class"][name]
        out[f"{name}_precision"] = float(per_class["precision"])
        out[f"{name}_recall"] = float(per_class["recall"])
        out[f"{name}_f1"] = float(per_class["f1"])
        out[f"{name}_support"] = int(per_class["support"])
    return out


def mean_sd(values: Iterable[float]) -> tuple[float, float, int]:
    clean = [float(value) for value in values
             if value is not None and math.isfinite(float(value))]
    if not clean:
        return float("nan"), float("nan"), 0
    if len(clean) == 1:
        return clean[0], 0.0, 1
    return stats.mean(clean), stats.stdev(clean), len(clean)


def fmt_pair(mean: float, sd: float) -> str:
    if mean is None or not math.isfinite(mean):
        return "-"
    return f"{mean:.3f} ± {sd:.3f}"


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Event helpers (same definitions as event_level_mean_sd.py)
# ---------------------------------------------------------------------------

def runs(values: Sequence[bool]) -> list[tuple[int, int]]:
    output = []
    start = None
    for index, value in enumerate(values):
        if value and start is None:
            start = index
        elif not value and start is not None:
            output.append((start, index - 1))
            start = None
    if start is not None:
        output.append((start, len(values) - 1))
    return output


def sustained_mask(prediction: Sequence[bool], min_frames: int) -> list[bool]:
    mask = [False] * len(prediction)
    for start, end in runs(prediction):
        if end - start + 1 >= min_frames:
            for index in range(start, end + 1):
                mask[index] = True
    return mask


def score_events(times: Sequence[float], truth: Sequence[bool],
                 prediction: Sequence[bool]) -> tuple[int, int, int]:
    events = [(start, end) for start, end in runs(truth)
              if times[end] - times[start] >= EVENT_MIN_EVENT_SECONDS]
    detected = within_1s = 0
    for start, end in events:
        first = next((index for index in range(start, end + 1)
                      if prediction[index]), None)
        if first is not None:
            detected += 1
            if times[first] <= times[start] + 1.0:
                within_1s += 1
    return len(events), detected, within_1s


def session_events(rows: Sequence[dict], states: Sequence[str]) -> dict:
    times = [float(row["timestamp"]) for row in rows]
    gt_drowsy = [bool(row["y_drowsy"]) and row["m_drowsy"] == 1 for row in rows]
    gt_yawn = [bool(row["y_yawning"]) and row["m_yawning_loose"] == 1 for row in rows]
    pred_drowsy = sustained_mask([state == "drowsy" for state in states],
                                 EVENT_MIN_PRED_FRAMES)
    pred_yawn = sustained_mask([state == "yawning" for state in states],
                               EVENT_MIN_PRED_FRAMES)

    drowsy_events, drowsy_detected, drowsy_within = score_events(
        times, gt_drowsy, pred_drowsy)
    yawn_events, yawn_detected, yawn_within = score_events(
        times, gt_yawn, pred_yawn)

    alert_truth = [not (drowsy or yawn) for drowsy, yawn in zip(gt_drowsy, gt_yawn)]
    pred_non_alert = sustained_mask([state != "alert" for state in states],
                                    EVENT_MIN_PRED_FRAMES)
    alert_episodes = 0
    alert_seconds = 0.0
    false_alarms_drowsy = false_alarms_yawn = false_alarms_any = 0
    for start, end in runs(alert_truth):
        duration = times[end] - times[start] if end > start else 0.0
        if duration < EVENT_MIN_EVENT_SECONDS:
            continue
        alert_episodes += 1
        alert_seconds += duration
        false_alarms_drowsy += int(any(pred_drowsy[start:end + 1]))
        false_alarms_yawn += int(any(pred_yawn[start:end + 1]))
        false_alarms_any += int(any(pred_non_alert[start:end + 1]))

    return {
        "drowsy_events": drowsy_events,
        "drowsy_detected": drowsy_detected,
        "drowsy_within_1s": drowsy_within,
        "yawning_events": yawn_events,
        "yawning_detected": yawn_detected,
        "yawning_within_1s": yawn_within,
        "alert_episodes": alert_episodes,
        "alert_seconds": alert_seconds,
        "false_alarms_drowsy": false_alarms_drowsy,
        "false_alarms_yawning": false_alarms_yawn,
        "false_alarms_any": false_alarms_any,
    }


def merge_events(total: dict, part: dict) -> None:
    for key, value in part.items():
        total[key] = total.get(key, 0) + value


def empty_events() -> dict:
    return {
        "drowsy_events": 0, "drowsy_detected": 0, "drowsy_within_1s": 0,
        "yawning_events": 0, "yawning_detected": 0, "yawning_within_1s": 0,
        "alert_episodes": 0, "alert_seconds": 0.0,
        "false_alarms_drowsy": 0, "false_alarms_yawning": 0,
        "false_alarms_any": 0,
    }


def event_rates(events: dict) -> dict:
    def rate(numerator, denominator):
        return numerator / denominator if denominator else float("nan")

    return {
        "drowsy_events": int(events["drowsy_events"]),
        "drowsy_detected": int(events["drowsy_detected"]),
        "drowsy_recall": rate(events["drowsy_detected"], events["drowsy_events"]),
        "drowsy_within_1s_rate": rate(events["drowsy_within_1s"],
                                      events["drowsy_events"]),
        "yawning_events": int(events["yawning_events"]),
        "yawning_detected": int(events["yawning_detected"]),
        "yawning_recall": rate(events["yawning_detected"],
                               events["yawning_events"]),
        "yawning_within_1s_rate": rate(events["yawning_within_1s"],
                                       events["yawning_events"]),
        "alert_episodes": int(events["alert_episodes"]),
        "false_alarms_drowsy": int(events["false_alarms_drowsy"]),
        "false_alarms_yawning": int(events["false_alarms_yawning"]),
        "false_alarms_any": int(events["false_alarms_any"]),
        "drowsy_false_alarm_rate": rate(events["false_alarms_drowsy"],
                                        events["alert_episodes"]),
        "yawning_false_alarm_rate": rate(events["false_alarms_yawning"],
                                         events["alert_episodes"]),
        "false_alarm_rate": rate(events["false_alarms_any"],
                                 events["alert_episodes"]),
        "false_alarms_per_min": (
            events["false_alarms_any"] / (events["alert_seconds"] / 60.0)
            if events["alert_seconds"] > 0 else float("nan")
        ),
    }


# ---------------------------------------------------------------------------
# Sessions and signals
# ---------------------------------------------------------------------------

@dataclass
class Session:
    driver: str
    key: str
    stem: str
    fold: int
    rows: list[dict]
    scored: list[dict]
    all_frames: np.ndarray
    all_times: np.ndarray
    all_ears: np.ndarray
    all_mars: np.ndarray
    scored_frames: np.ndarray
    scored_positions: np.ndarray
    gt: np.ndarray
    video: Path | None
    native_path: Path
    native_frames: np.ndarray | None = None
    native_times: np.ndarray | None = None
    native_ears: np.ndarray | None = None
    native_mars: np.ndarray | None = None
    native_positions: np.ndarray | None = None


def discover_videos(dmd_dir: Path) -> dict[tuple[str, str], Path]:
    found = {}
    for video in sorted(dmd_dir.rglob("*_rgb_face.mp4")):
        parts = video.relative_to(dmd_dir).parts
        if len(parts) < 2:
            continue
        driver = f"{parts[0]}_{parts[1]}"
        stem = video.name.replace("_rgb_face.mp4", "")
        found[(driver, stem)] = video
    return found


def load_folds(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8"))
    document["driver_to_fold"] = {
        str(key): int(value) for key, value in document["driver_to_fold"].items()
    }
    return document


def build_sessions(manifest_path: Path, folds: dict, cache_dir: Path,
                   dmd_dir: Path) -> list[Session]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("annotation_type") != "drowsiness":
                continue
            row = typed_row(raw)
            if row["v2_valid"] != 1 or not row["face_path"]:
                continue
            grouped[(row["driver"], row["session"])].append(row)

    videos = discover_videos(dmd_dir)
    sessions = []
    for (driver, key), rows in sorted(grouped.items()):
        rows.sort(key=lambda row: row["frame_index"])
        if driver not in folds["driver_to_fold"]:
            raise SystemExit(f"driver {driver} not present in the fold file")
        stem = re.sub(r"_rgb_ann_drowsiness$", "", key.rsplit("/", 1)[-1])
        scored = [row for row in rows if true_state(row)]
        if not scored:
            continue
        max_frame = max(row["frame_index"] for row in rows)
        gt = np.full(max_frame + 1, -1, dtype=np.int8)
        for row in scored:
            gt[row["frame_index"]] = STATE_INDEX[true_state(row)]
        position = {row["frame_index"]: index for index, row in enumerate(rows)}
        sessions.append(Session(
            driver=driver,
            key=key,
            stem=stem,
            fold=folds["driver_to_fold"][driver],
            rows=rows,
            scored=scored,
            all_frames=np.asarray([row["frame_index"] for row in rows], dtype=np.int64),
            all_times=np.asarray([row["timestamp"] for row in rows], dtype=np.float64),
            all_ears=np.asarray([row["ear"] for row in rows], dtype=np.float64),
            all_mars=np.asarray([row["mar"] for row in rows], dtype=np.float64),
            scored_frames=np.asarray([row["frame_index"] for row in scored],
                                     dtype=np.int64),
            scored_positions=np.asarray([position[row["frame_index"]] for row in scored],
                                        dtype=np.int64),
            gt=gt,
            video=videos.get((driver, stem)),
            native_path=cache_dir / f"{safe_name(driver)}__{safe_name(stem)}.csv",
        ))
    return sessions


def load_native_signals(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"empty native cache: {path}")
    frames = np.asarray([int(row["frame"]) for row in rows], dtype=np.int64)
    order = np.argsort(frames)
    frames = frames[order]
    if len(set(frames.tolist())) != len(frames):
        raise SystemExit(f"duplicate native frame indices in {path}")

    def values(name: str) -> np.ndarray:
        output = []
        for row in rows:
            raw = row.get(name, "")
            output.append(float(raw) if raw not in ("", None) else float("nan"))
        return np.asarray(output, dtype=np.float64)[order]

    return {
        "frames": frames,
        "times": values("time_s"),
        "ears": values("ear"),
        "mars": values("mar"),
        "position": {int(frame): index for index, frame in enumerate(frames)},
    }


def attach_native(session: Session) -> None:
    signals = load_native_signals(session.native_path)
    missing = [int(frame) for frame in session.scored_frames
               if int(frame) not in signals["position"]]
    if missing:
        raise SystemExit(
            f"{session.native_path} is missing {len(missing)} scored frames "
            f"(first {missing[:3]})"
        )
    session.native_frames = signals["frames"]
    session.native_times = signals["times"]
    session.native_ears = signals["ears"]
    session.native_mars = signals["mars"]
    session.native_positions = np.asarray(
        [signals["position"][int(frame)] for frame in session.scored_frames],
        dtype=np.int64,
    )


def ensure_native_cache(sessions: Sequence[Session], cache_dir: Path,
                        extract: bool, force: bool) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [session for session in sessions
               if force or not session.native_path.is_file()
               or session.native_path.stat().st_size == 0]
    if not missing:
        return
    if not extract:
        listed = "\n".join(f"  {session.driver}: {session.video}" for session in missing)
        raise SystemExit(
            "Missing native per-frame cache for:\n"
            f"{listed}\n"
            "Run without --no-extract (or use --extract-only first)."
        )
    for position, session in enumerate(missing, start=1):
        if session.video is None:
            raise SystemExit(f"missing raw video for {session.driver} {session.stem}")
        print(f"[extract {position}/{len(missing)}] {session.driver} "
              f"{session.stem}", flush=True)
        command = [
            sys.executable, str(RULE_EVAL),
            "--video", str(session.video),
            "--preset", "dmd",
            "--no-distraction",
            "--out-csv", str(session.native_path),
        ]
        result = subprocess.run(command, cwd=str(THESIS_ROOT))
        if result.returncode != 0:
            raise SystemExit(f"rule_based_eval.py failed for {session.video}")
        if not session.native_path.is_file():
            raise SystemExit(f"native cache was not written: {session.native_path}")


# ---------------------------------------------------------------------------
# Rule replay and scoring
# ---------------------------------------------------------------------------

def predict_states(session: Session, thresholds: RuleThresholds,
                   mode: str) -> list[str]:
    if mode == "native":
        if session.native_frames is None:
            raise RuntimeError("native signals not attached")
        states = simulate_arrays(
            session.native_frames, session.native_times,
            session.native_ears, session.native_mars, thresholds,
            fps=FPS_DEFAULT,
            grace_frames=5,
            yawn_grace_frames=5,
        )
        return [str(states[position]) for position in session.native_positions]
    states = simulate_arrays(
        session.all_frames, session.all_times,
        session.all_ears, session.all_mars, thresholds,
        fps=SAMPLE_FPS,
        grace_frames=max(1, int(round(5 * SAMPLE_FPS / FPS_DEFAULT))),
        yawn_grace_frames=max(1, int(round(5 * SAMPLE_FPS / FPS_DEFAULT))),
    )
    return [str(states[position]) for position in session.scored_positions]


def score_thresholds(thresholds: RuleThresholds, sessions: Sequence[Session],
                     mode: str) -> dict:
    total = empty_counts()
    for session in sessions:
        states = predict_states(session, thresholds, mode)
        merge_counts(total, score_counts(session.scored_frames, states, session.gt))
    return total


def search_thresholds(inner: Sequence[Session], mode: str, samples: int,
                      seed: int) -> list[tuple[RuleThresholds, dict]]:
    rng = random.Random(seed)
    candidates = list(PRESETS.values())
    seen = {combo_key(candidate) for candidate in candidates}
    while len(candidates) < samples + len(PRESETS):
        candidate = random_thresholds(rng)
        key = combo_key(candidate)
        if key not in seen:
            seen.add(key)
            candidates.append(candidate)

    evaluated: list[tuple[RuleThresholds, dict]] = []
    for index, candidate in enumerate(candidates, start=1):
        metrics = flat_metrics(score_thresholds(candidate, inner, mode))
        evaluated.append((candidate, metrics))
        if index % 50 == 0 or index == len(candidates):
            best = max(evaluated, key=lambda item: (objective(item[1]),
                                                    item[1]["accuracy"]))
            print(f"    {index}/{len(candidates)} candidates | best inner "
                  f"macro-F1 {best[1]['macro_f1']:.4f} | "
                  f"EAR<{best[0].ear:.2f} MAR>{best[0].mar:.2f}", flush=True)

    def ranked(items):
        return sorted(items,
                      key=lambda item: (objective(item[1]), item[1]["accuracy"]),
                      reverse=True)

    ordered = ranked(evaluated)
    for round_index in range(2):
        seeds = [item[0] for item in ordered[:5 if round_index == 0 else 3]]
        fresh = []
        for candidate in seeds:
            for neighbour in neighbours(candidate):
                key = combo_key(neighbour)
                if key in seen:
                    continue
                seen.add(key)
                fresh.append(neighbour)
        if not fresh:
            break
        print(f"    refinement {round_index + 1}: {len(fresh)} candidates",
              flush=True)
        for candidate in fresh:
            evaluated.append((candidate,
                              flat_metrics(score_thresholds(candidate, inner, mode))))
        ordered = ranked(evaluated)
    return ordered


def pick_selections(ordered: Sequence[tuple[RuleThresholds, dict]]
                    ) -> tuple[tuple[RuleThresholds, dict],
                               tuple[RuleThresholds, dict], bool]:
    primary = ordered[0]
    feasible = [item for item in ordered if item[1]["drowsy_fpr"] <= FPR_BUDGET]
    if feasible:
        constrained = max(feasible,
                          key=lambda item: (objective(item[1]), item[1]["accuracy"]))
        fallback = False
    else:
        constrained = primary
        fallback = True
    return primary, constrained, fallback


# ---------------------------------------------------------------------------
# Fold evaluation
# ---------------------------------------------------------------------------

@dataclass
class ModelStore:
    name: str
    fold_counts: dict[int, dict] = field(default_factory=dict)
    driver_counts: dict[str, dict] = field(default_factory=dict)
    driver_sessions: Counter = field(default_factory=Counter)
    fold_events: dict[int, dict] = field(default_factory=dict)
    predictions: list[dict] = field(default_factory=list)
    session_states: dict = field(default_factory=dict)


def majority_state(train_sessions: Sequence[Session]) -> str:
    counter = Counter()
    for session in train_sessions:
        for row in session.scored:
            counter[true_state(row)] += 1
    return counter.most_common(1)[0][0] if counter else "alert"


def evaluate_fold(fold: int, test_sessions: Sequence[Session],
                  thresholds_by_model: dict[str, RuleThresholds | None],
                  baseline_state: str | None, stores: dict[str, ModelStore],
                  mode: str) -> None:
    for name in MODELS:
        store = stores[name]
        fold_counts = empty_counts()
        fold_events = empty_events()
        for session in test_sessions:
            if name == "majority_baseline":
                states = [baseline_state] * len(session.scored)
            else:
                thresholds = thresholds_by_model[name]
                if thresholds is None:
                    raise RuntimeError(f"no thresholds for {name}")
                states = predict_states(session, thresholds, mode)
            counts = score_counts(session.scored_frames, states, session.gt)
            merge_counts(fold_counts, counts)
            store.session_states[session.key] = list(states)
            merge_counts(store.driver_counts.setdefault(session.driver, empty_counts()),
                         counts)
            store.driver_sessions[session.driver] += 1
            events = session_events(session.scored, states)
            merge_events(fold_events, events)
            if name in RULE_MODELS:
                for row, state in zip(session.scored, states):
                    store.predictions.append({
                        "mode": mode,
                        "model": name,
                        "fold": fold,
                        "driver": session.driver,
                        "session": session.key,
                        "frame_index": row["frame_index"],
                        "timestamp": row["timestamp"],
                        "state_true": true_state(row),
                        "state_pred": state,
                        "y_drowsy": row["y_drowsy"],
                        "m_drowsy": row["m_drowsy"],
                        "y_yawning": row["y_yawning"],
                    })
        store.fold_counts[fold] = fold_counts
        store.fold_events[fold] = fold_events


def run_mode(mode: str, sessions: Sequence[Session], folds: dict,
             args: argparse.Namespace) -> dict:
    fold_ids = sorted(int(key) for key in folds["folds"])
    if args.only_folds:
        requested = {int(value) for value in args.only_folds.split(",") if value.strip()}
        fold_ids = [fold for fold in fold_ids if fold in requested]
        if not fold_ids:
            raise SystemExit("no folds selected")
    all_drivers = sorted({session.driver for session in sessions})
    expected = sorted(set(folds["drivers"]) - {"gE_28"})
    if all_drivers != expected:
        raise SystemExit(
            f"drowsiness drivers {all_drivers} do not match the fold file minus "
            f"gE_28 ({expected})"
        )

    stores = {name: ModelStore(name) for name in MODELS}
    details = []
    for fold in fold_ids:
        info = folds["folds"][str(fold)]
        test_drivers = list(info["test_drivers"])
        inner_drivers = list(info["inner_val_drivers"])
        train_drivers = sorted(set(folds["drivers"]) - set(test_drivers)
                               - set(inner_drivers))
        if set(test_drivers) & set(inner_drivers):
            raise SystemExit(f"fold {fold}: test and inner drivers overlap")
        test_sessions = [session for session in sessions
                         if session.driver in test_drivers]
        inner_sessions = [session for session in sessions
                          if session.driver in inner_drivers]
        train_sessions = [session for session in sessions
                          if session.driver in train_drivers]
        if not test_sessions or not inner_sessions:
            raise SystemExit(f"fold {fold}: empty test or inner session set")
        if any(session.driver in test_drivers for session in inner_sessions):
            raise SystemExit(f"fold {fold}: leakage between inner and test")

        print(f"\n=== {mode} fold {fold}: test={test_drivers} "
              f"inner={inner_drivers} ===", flush=True)
        ordered = search_thresholds(inner_sessions, mode, args.samples, args.seed)
        primary, constrained, fallback = pick_selections(ordered)
        baseline = majority_state(train_sessions)
        thresholds_by_model = {
            "rule_macro_f1": primary[0],
            "rule_fpr05": constrained[0],
            "rule_dmd_preset": DMD_PRESET,
            "rule_literature_preset": DEFAULT_PRESET,
            "majority_baseline": None,
        }
        evaluate_fold(fold, test_sessions, thresholds_by_model, baseline,
                      stores, mode)

        details.append({
            "fold": fold,
            "test_drivers": test_drivers,
            "inner_val_drivers": inner_drivers,
            "train_drivers": train_drivers,
            "test_sessions": [str(session.key) for session in test_sessions],
            "inner_sessions": [str(session.key) for session in inner_sessions],
            "baseline_state": baseline,
            "selection": {
                "macro_f1": {
                    "thresholds": primary[0].to_dict(),
                    "inner": primary[1],
                },
                "fpr05": {
                    "thresholds": constrained[0].to_dict(),
                    "inner": constrained[1],
                    "fallback_to_macro_f1": fallback,
                },
            },
        })
        print(f"  selected macro-F1 {flat_metrics(stores['rule_macro_f1']
                                                   .fold_counts[fold])['macro_f1']:.4f} "
              f"| FPR05 inner feasible: {not fallback}", flush=True)

    return {"mode": mode, "stores": stores, "details": details,
            "fold_ids": fold_ids}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def summarise_frame(results: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    per_fold_rows: list[dict] = []
    summary_rows: list[dict] = []
    for result in results:
        mode = result["mode"]
        fold_ids = result["fold_ids"]
        for name in MODELS:
            store = result["stores"][name]
            fold_metrics = {fold: flat_metrics(store.fold_counts[fold])
                            for fold in fold_ids}
            for fold in fold_ids:
                detail = next(item for item in result["details"]
                              if item["fold"] == fold)
                per_fold_rows.append({
                    "mode": mode,
                    "model": name,
                    "fold": fold,
                    "n_sessions": len(detail["test_sessions"]),
                    **fold_metrics[fold],
                })
            for metric in METRIC_KEYS:
                mean, sd, n = mean_sd(value[metric]
                                      for value in fold_metrics.values())
                summary_rows.append({
                    "mode": mode, "model": name, "scope": "per_fold",
                    "metric": metric, "mean": mean, "sd": sd, "n": n,
                })

            driver_metrics = {driver: flat_metrics(counts)
                              for driver, counts in store.driver_counts.items()}
            for metric in METRIC_KEYS:
                mean, sd, n = mean_sd(values[metric]
                                      for values in driver_metrics.values())
                summary_rows.append({
                    "mode": mode, "model": name, "scope": "per_driver",
                    "metric": metric, "mean": mean, "sd": sd, "n": n,
                })

            pooled = empty_counts()
            for counts in store.fold_counts.values():
                merge_counts(pooled, counts)
            pooled_metrics = flat_metrics(pooled)
            for metric in METRIC_KEYS:
                summary_rows.append({
                    "mode": mode, "model": name, "scope": "pooled",
                    "metric": metric, "mean": pooled_metrics[metric],
                    "sd": "", "n": 1,
                })
    return per_fold_rows, summary_rows


def per_driver_rows(results: Sequence[dict], folds: dict) -> list[dict]:
    rows = []
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            store = result["stores"][name]
            for driver, counts in sorted(store.driver_counts.items()):
                metrics = flat_metrics(counts)
                rows.append({
                    "mode": mode,
                    "model": name,
                    "driver": driver,
                    "fold": folds["driver_to_fold"][driver],
                    "n_sessions": store.driver_sessions[driver],
                    **metrics,
                })
    return rows


def summarise_events(results: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    per_fold_rows: list[dict] = []
    summary_rows: list[dict] = []
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            store = result["stores"][name]
            fold_rates = []
            for fold in result["fold_ids"]:
                rates = event_rates(store.fold_events[fold])
                rates.update({"mode": mode, "model": name, "fold": fold})
                per_fold_rows.append(rates)
                fold_rates.append(rates)
            for metric in EVENT_KEYS:
                mean, sd, n = mean_sd(row[metric] for row in fold_rates)
                summary_rows.append({
                    "mode": mode, "model": name, "scope": "per_fold",
                    "metric": metric, "mean": mean, "sd": sd, "n": n,
                })
            pooled = empty_events()
            for fold in result["fold_ids"]:
                merge_events(pooled, store.fold_events[fold])
            rates = event_rates(pooled)
            for metric in EVENT_KEYS:
                summary_rows.append({
                    "mode": mode, "model": name, "scope": "pooled",
                    "metric": metric, "mean": rates[metric], "sd": "", "n": 1,
                })
    return per_fold_rows, summary_rows


def find_summary(summary_rows: Sequence[dict], mode: str, model: str,
                 scope: str, metric: str) -> tuple[float, float]:
    for row in summary_rows:
        if (row["mode"] == mode and row["model"] == model
                and row["scope"] == scope and row["metric"] == metric):
            return float(row["mean"]), float(row["sd"] or 0.0)
    return float("nan"), float("nan")


def markdown_report(results: Sequence[dict], summary_rows: Sequence[dict],
                    event_summary_rows: Sequence[dict],
                    driver_rows: Sequence[dict], folds: dict,
                    args: argparse.Namespace) -> str:
    lines = [
        "# EAR/MAR rule-based driver-level 5-fold cross-validation",
        "",
        "Protocol: the shared driver-disjoint 5-fold split from "
        "`experiments/whole_frame_multilabel/folds.json` (the drowsiness "
        "placement). Thresholds are selected on the two inner-validation "
        "drivers of each fold and applied unchanged to the outer-test drivers. "
        "Every method is scored on the same 3 fps manifest rows and labels as "
        "the CNN (`true_state`), 13 drivers / 16 drowsiness recordings; "
        "`gE_28` has no drowsiness recording and is excluded.",
        "",
        f"Threshold search: {args.samples} random candidates + two local "
        "refinement rounds over EAR, MAR, yawn duration, microsleep duration "
        "and PERCLOS (the same grid as `src/tune_rule_thresholds.py`).",
        "",
        "`native` computes the rule causally on the 29.76 fps stream and "
        "samples its state at the 3 fps rows; `3fps` replays the rule directly "
        "on the cached 3 fps EAR/MAR.",
        "",
        "## 1. Frame level, per fold (mean ± sample SD, n = 5)",
        "",
        "| Resolution | Model | Accuracy | Macro-F1 | FPR (any non-alert) | Drowsy F1 | Yawn F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "rule_macro_f1": "EAR/MAR rule (inner macro-F1)",
        "rule_fpr05": "EAR/MAR rule (inner FPR ≤ 0.05)",
        "rule_dmd_preset": "EAR/MAR DMD preset (fixed)",
        "rule_literature_preset": "EAR/MAR literature preset (fixed)",
        "majority_baseline": "Majority baseline (always alert)",
    }
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            values = [
                fmt_pair(*find_summary(summary_rows, mode, name, "per_fold", metric))
                for metric in ("accuracy", "macro_f1", "fpr_any", "drowsy_f1",
                               "yawning_f1")
            ]
            lines.append(f"| {mode} | {labels[name]} | " + " | ".join(values) + " |")

    lines += [
        "",
        "## 2. Frame level, per driver (out-of-fold; mean ± sample SD, n = 13)",
        "",
        "| Resolution | Model | Accuracy | Macro-F1 | FPR (any non-alert) | Drowsy F1 | Yawn F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            values = [
                fmt_pair(*find_summary(summary_rows, mode, name, "per_driver", metric))
                for metric in ("accuracy", "macro_f1", "fpr_any", "drowsy_f1",
                               "yawning_f1")
            ]
            lines.append(f"| {mode} | {labels[name]} | " + " | ".join(values) + " |")

    lines += [
        "",
        "## 3. Selected thresholds (macro-F1 selection)",
        "",
        "| Resolution | Fold | Test drivers | EAR | MAR | Yawn (s) | Microsleep (s) | PERCLOS | Inner macro-F1 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        for detail in result["details"]:
            selection = detail["selection"]["macro_f1"]
            thresholds = selection["thresholds"]
            lines.append(
                f"| {result['mode']} | {detail['fold']} | "
                f"{', '.join(detail['test_drivers'])} | "
                f"{thresholds['ear']:.2f} | {thresholds['mar']:.2f} | "
                f"{thresholds['yawn_duration_s']:.2f} | "
                f"{thresholds['microsleep_duration_s']:.2f} | "
                f"{thresholds['perclos']:.2f} | "
                f"{selection['inner']['macro_f1']:.3f} |"
            )

    lines += [
        "",
        "## 4. Selected thresholds (inner FPR-constrained selection)",
        "",
        "| Resolution | Fold | EAR | MAR | Yawn (s) | Microsleep (s) | PERCLOS | Inner drowsy FPR | Inner macro-F1 | Fallback |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for result in results:
        for detail in result["details"]:
            selection = detail["selection"]["fpr05"]
            thresholds = selection["thresholds"]
            lines.append(
                f"| {result['mode']} | {detail['fold']} | "
                f"{thresholds['ear']:.2f} | {thresholds['mar']:.2f} | "
                f"{thresholds['yawn_duration_s']:.2f} | "
                f"{thresholds['microsleep_duration_s']:.2f} | "
                f"{thresholds['perclos']:.2f} | "
                f"{selection['inner']['drowsy_fpr']:.3f} | "
                f"{selection['inner']['macro_f1']:.3f} | "
                f"{'yes' if selection.get('fallback_to_macro_f1') else 'no'} |"
            )

    lines += [
        "",
        "## 5. Event level, per fold (mean ± sample SD across folds)",
        "",
        "| Resolution | Model | Drowsy events | Drowsy recall | Within 1 s | Yawn events | Yawn recall | Within 1 s | Alert episodes | Drowsy FA | Yawn FA |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            def value(metric):
                mean, sd = find_summary(event_summary_rows, mode, name,
                                        "per_fold", metric)
                if metric in ("drowsy_events", "yawning_events", "alert_episodes"):
                    return f"{mean:.1f} ± {sd:.1f}" if math.isfinite(mean) else "-"
                return fmt_pair(mean, sd)

            lines.append(
                f"| {mode} | {labels[name]} | {value('drowsy_events')} | "
                f"{value('drowsy_recall')} | {value('drowsy_within_1s_rate')} | "
                f"{value('yawning_events')} | {value('yawning_recall')} | "
                f"{value('yawning_within_1s_rate')} | "
                f"{value('alert_episodes')} | "
                f"{value('drowsy_false_alarm_rate')} | "
                f"{value('yawning_false_alarm_rate')} |"
            )

    lines += [
        "",
        "## 6. Event level, pooled out-of-fold",
        "",
        "| Resolution | Model | Drowsy events | Drowsy recall | Within 1 s | Yawn events | Yawn recall | Within 1 s | Alert episodes | Drowsy FA | Yawn FA |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            def pooled_value(metric):
                mean, _ = find_summary(event_summary_rows, mode, name,
                                       "pooled", metric)
                if metric in ("drowsy_events", "yawning_events", "alert_episodes"):
                    return f"{mean:.0f}" if math.isfinite(mean) else "-"
                return f"{mean:.3f}" if math.isfinite(mean) else "-"

            lines.append(
                f"| {mode} | {labels[name]} | {pooled_value('drowsy_events')} | "
                f"{pooled_value('drowsy_recall')} | "
                f"{pooled_value('drowsy_within_1s_rate')} | "
                f"{pooled_value('yawning_events')} | "
                f"{pooled_value('yawning_recall')} | "
                f"{pooled_value('yawning_within_1s_rate')} | "
                f"{pooled_value('alert_episodes')} | "
                f"{pooled_value('drowsy_false_alarm_rate')} | "
                f"{pooled_value('yawning_false_alarm_rate')} |"
            )

    lines += [
        "",
        "## 7. Pooled out-of-fold frame metrics",
        "",
        "| Resolution | Model | Accuracy | Macro-F1 | FPR (any non-alert) | Drowsy F1 | Yawn F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            values = []
            for metric in ("accuracy", "macro_f1", "fpr_any", "drowsy_f1",
                           "yawning_f1"):
                mean, _ = find_summary(summary_rows, mode, name, "pooled", metric)
                values.append(f"{mean:.3f}" if math.isfinite(mean) else "-")
            lines.append(f"| {mode} | {labels[name]} | " + " | ".join(values) + " |")

    lines += [
        "",
        "## 8. Per-driver frame metrics, primary rule",
        "",
        "| Resolution | Driver | Fold | Frames | Accuracy | Macro-F1 | FPR | Drowsy F1 | Yawn F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in driver_rows:
        if row["model"] != "rule_macro_f1":
            continue
        lines.append(
            f"| {row['mode']} | {row['driver']} | {row['fold']} | "
            f"{row['frames_scored']} | {row['accuracy']:.3f} | "
            f"{row['macro_f1']:.3f} | {row['fpr_any']:.3f} | "
            f"{row['drowsy_f1']:.3f} | {row['yawning_f1']:.3f} |"
        )

    lines += [
        "",
        "## Notes",
        "",
        "- `gE_28` has two distraction sessions but no drowsiness recording; "
        "the drowsiness branch and this table therefore use 13 drivers.",
        "- Labels follow the CNN manifest (`true_state`). An annotated yawn "
        "frame whose MAR is below the CNN's yawn mask is treated as alert, "
        "which can count against the rule's yawn predictions.",
        "- Perceptual eye closure uses the canonical mean EAR "
        "`(left_ear + right_ear) / 2 < threshold` in the native replay, the "
        "3 fps replay, `src/main.py`, `src/rule_based_eval.py`, "
        "`DrowsinessMonitor` and the RGH feature stream.",
        "- The 3 fps replay rescales the 5-frame grace period to one sample "
        "so the wall-clock grace is preserved at 3 fps.",
        "- The 3 fps row is the matched-frame comparison with the CNN; the "
        "native row is the deployed rule's temporal resolution.",
        "- The inner-validation set is two drivers, matching the CNN protocol. "
        "Fold-to-fold spread is part of the result.",
        "- The FPR-constrained selection uses the same evaluated candidate pool "
        "as the macro-F1 search. When the primary's inner drowsy FPR is already "
        "≤ 0.05, it selects the same thresholds (all native folds here).",
        "- Event rules: a predicted run must last at least 2 samples (0.67 s "
        "at 3 fps); ground-truth events and alert episodes must last at least "
        "0.8 s.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--modes", default="native,3fps",
                        help="Comma-separated subset of native,3fps.")
    parser.add_argument("--samples", type=int, default=240,
                        help="Random threshold candidates per fold and mode.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--folds", type=Path, default=FOLDS_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--predictions-dir", type=Path, default=PREDICTIONS_DIR)
    parser.add_argument("--only-folds", default="",
                        help="Comma-separated fold ids for smoke tests.")
    parser.add_argument("--no-extract", action="store_true",
                        help="Fail instead of running native extraction.")
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--extract-only", action="store_true",
                        help="Build the native cache and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    modes = [value.strip() for value in args.modes.split(",") if value.strip()]
    unknown = [mode for mode in modes if mode not in MODES]
    if unknown:
        raise SystemExit(f"unknown modes: {unknown} (choose from {MODES})")

    folds = load_folds(args.folds)
    sessions = build_sessions(args.manifest, folds, args.cache_dir, DMD_DIR)
    print(f"manifest state rows: {sum(len(session.scored) for session in sessions)} "
          f"| sessions: {len(sessions)} | drivers: "
          f"{len({session.driver for session in sessions})}")

    # Validate the scored row set against the CNN drowsiness records.
    if RECORDS_PATH.is_file():
        expected_fold = Counter()
        expected_driver = Counter()
        with RECORDS_PATH.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["protocol"] != PRIMARY_PROTOCOL or row["task"] != "state":
                    continue
                expected_fold[int(row["fold"])] += 1
                expected_driver[row["driver"]] += 1
        actual_fold = Counter()
        actual_driver = Counter()
        for session in sessions:
            actual_fold[session.fold] += len(session.scored)
            actual_driver[session.driver] += len(session.scored)
        if dict(sorted(expected_fold.items())) != dict(sorted(actual_fold.items())):
            raise SystemExit(
                "scored rows per fold do not match the CNN drowsiness records: "
                f"{dict(sorted(actual_fold.items()))} vs "
                f"{dict(sorted(expected_fold.items()))}"
            )
        if dict(sorted(expected_driver.items())) != dict(sorted(actual_driver.items())):
            raise SystemExit("scored rows per driver do not match the CNN records")
        print(f"row-set check: OK ({sum(actual_fold.values())} rows, "
              f"{len(actual_driver)} drivers)")

    if "native" in modes or args.extract_only:
        ensure_native_cache(sessions, args.cache_dir,
                            extract=not args.no_extract,
                            force=args.force_extract)
    if args.extract_only:
        print(f"native cache: {args.cache_dir}")
        return
    if "native" in modes:
        for session in sessions:
            attach_native(session)

    results = []
    for mode in modes:
        print(f"\n### mode: {mode}", flush=True)
        results.append(run_mode(mode, sessions, folds, args))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_fold_rows, summary_rows = summarise_frame(results)
    driver_rows = per_driver_rows(results, folds)
    event_fold_rows, event_summary_rows = summarise_events(results)

    write_csv(args.out_dir / "per_fold.csv", per_fold_rows)
    write_csv(args.out_dir / "per_driver.csv", driver_rows)
    write_csv(args.out_dir / "summary.csv", summary_rows,
              ["mode", "model", "scope", "metric", "mean", "sd", "n"])
    write_csv(args.out_dir / "events_per_fold.csv", event_fold_rows,
              ["mode", "model", "fold", *EVENT_KEYS])
    write_csv(args.out_dir / "events_summary.csv", event_summary_rows,
              ["mode", "model", "scope", "metric", "mean", "sd", "n"])

    thresholds = {
        "protocol": {
            "folds": str(args.folds),
            "manifest": str(args.manifest),
            "fpr_budget": FPR_BUDGET,
            "sample_fps": SAMPLE_FPS,
            "event_min_event_seconds": EVENT_MIN_EVENT_SECONDS,
            "event_min_pred_frames": EVENT_MIN_PRED_FRAMES,
            "search": {"grid": SEARCH_GRID, "samples": args.samples,
                       "seed": args.seed, "refinement_rounds": 2},
            "modes": modes,
        },
        "results": [
            {"mode": result["mode"], "folds": result["details"]}
            for result in results
        ],
    }
    (args.out_dir / "thresholds.json").write_text(
        json.dumps(jsonable(thresholds), indent=2), encoding="utf-8")

    predictions = [row for result in results
                   for name in RULE_MODELS
                   for row in result["stores"][name].predictions]
    if predictions:
        args.predictions_dir.mkdir(parents=True, exist_ok=True)
        write_csv(args.predictions_dir / "predictions.csv", predictions,
                  ["mode", "model", "fold", "driver", "session", "frame_index",
                   "timestamp", "state_true", "state_pred", "y_drowsy",
                   "m_drowsy", "y_yawning"])

    # Full vs visible-only score and missed-due-to-not-seen accounting.
    import dual_metrics
    dual_rows = []
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            store = result["stores"][name]
            rows_all = []
            states_all = []
            for session in sessions:
                if session.fold not in result["fold_ids"]:
                    continue
                if session.key not in store.session_states:
                    continue
                rows_all.extend(session.scored)
                states_all.extend(store.session_states[session.key])
            if not rows_all:
                continue
            metrics = dual_metrics.drowsiness_dual_metrics(rows_all, states_all)
            dual_rows.append({"mode": mode, "model": name, **metrics})
    write_csv(args.out_dir / "dual_metrics.csv", dual_rows)
    lines = markdown_report(results, summary_rows, event_summary_rows,
                            driver_rows, folds, args).splitlines()
    if dual_rows:
        lines += [
            "",
            "## 9. Full vs visible-only score and missed-due-to-not-seen accounting (pooled)",
            "",
            "Visibility is `face_found and ear_valid and mar_valid` (finite EAR/MAR). "
            "The full score keeps the existing scored-row denominator; the visible-only "
            "score drops no-face frames and excludes scoped events with zero visible "
            "frames. It is a secondary diagnostic; the primary selection is unchanged.",
            "",
            "| Resolution | Model | Frames visible/total | Drowsy events visible/scoped | Drowsy unseen | Drowsy missed due to not seen | Yawn events visible/scoped | Yawn unseen | Full drowsy recall | Visible drowsy recall | Visible macro-F1 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        labels = {
            "rule_macro_f1": "EAR/MAR rule (inner macro-F1)",
            "rule_fpr05": "EAR/MAR rule (inner FPR ≤ 0.05)",
            "rule_dmd_preset": "EAR/MAR DMD preset (fixed)",
            "rule_literature_preset": "EAR/MAR literature preset (fixed)",
            "majority_baseline": "Majority baseline (always alert)",
        }
        def fmt_cell(value):
            try:
                number = float(value)
            except (TypeError, ValueError):
                return "-"
            return f"{number:.3f}" if math.isfinite(number) else "-"
        for row in dual_rows:
            lines.append(
                f"| {row['mode']} | {labels.get(row['model'], row['model'])} | "
                f"{row.get('frames_visible', 0)}/{row.get('frames_total', 0)} | "
                f"{row.get('drowsy_events_with_visible_frames', 0)}/"
                f"{row.get('drowsy_events_total_scoped', 0)} | "
                f"{row.get('drowsy_events_unseen', 0)} | "
                f"{row.get('drowsy_events_missed_due_to_not_seen', 0)} | "
                f"{row.get('yawning_events_with_visible_frames', 0)}/"
                f"{row.get('yawning_events_total_scoped', 0)} | "
                f"{row.get('yawning_events_unseen', 0)} | "
                f"{fmt_cell(row.get('event_drowsy_recall'))} | "
                f"{fmt_cell(row.get('visible_event_drowsy_recall'))} | "
                f"{fmt_cell(row.get('visible_macro_f1'))} |"
            )
    (args.out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("\nFrame level (per fold)")
    for result in results:
        mode = result["mode"]
        print(f"  {mode}:")
        for name in MODELS:
            accuracy = find_summary(summary_rows, mode, name, "per_fold",
                                    "accuracy")
            macro = find_summary(summary_rows, mode, name, "per_fold", "macro_f1")
            fpr = find_summary(summary_rows, mode, name, "per_fold", "fpr_any")
            print(f"    {name:<26} accuracy {fmt_pair(*accuracy)} "
                  f"macro-F1 {fmt_pair(*macro)} FPR {fmt_pair(*fpr)}")
    print(f"\nWrote {args.out_dir}")
    print(f"Predictions: {args.predictions_dir / 'predictions.csv'}")


if __name__ == "__main__":
    main()
