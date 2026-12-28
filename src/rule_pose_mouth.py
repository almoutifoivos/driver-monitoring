"""Earlier rule-based distraction: head pose OR mouth activity.

No current system uses this rule: the EAR/MAR system and the hybrid use head pose
only (``src/rule_head_pose.py``).  It is kept to reproduce the earlier results.

The published rule (``rule_temporal_global_event_fa30``) only looks at yaw and
pitch, so it misses distraction without a head turn, mainly phone calls and
talking.  This script adds one more threshold cue and keeps the rule
deterministic::

    distracted = head-pose rule OR mouth rule

* Head pose: ``rule_distraction_cv.simulate_distraction`` unchanged.  Pitch,
  dwell and hold come from a head-pose-only search on the same drivers as the
  other settings (the grid and 0.30 event false-alarm budget of
  ``rule_temporal_fix``); yaw is then re-selected together with the mouth cue.
* Mouth: the mouth aspect ratio (MAR) relative to the driver's own neutral,
  ``mar_z = (MAR - median) / scale``, calibrated on the first 10 s of the
  session.  The cue is active while ``mar_z > on``, stays on for ``hold_s`` and
  can require a minimum duration.  Losing the face resets it.

Both cues run on the native stream, use only current and past frames, and are
sampled at the 3 fps evaluation rows.

Protocol:

* Step A (go/no-go): thresholds from each fold's training drivers, scored on
  that fold's held-out inner drivers.  The script stops if the rule does not
  beat the published one.
* Step B (final): thresholds from all non-test drivers of each fold, written to
  ``pose_mouth_rule.json`` before the fold's test drivers are scored, once.

Settings are chosen on every distraction event with a visible frame (fully
visible and mixed events), the same events as the reports.

No setting or budget of a fold uses its test drivers.  Two did before: pitch,
dwell and hold were chosen on inner drivers pooled over the folds, and the frame
FPR budget (0.133) was the published rule's FPR on the test drivers.  The budget
is now the FPR of the fold's own head-pose-only rule on its selection drivers.

Run from the repository root with the rule-based environment::

    .\\venv\\Scripts\\python.exe src\\rule_pose_mouth.py
"""

from __future__ import annotations

import csv
import json
import math
import statistics as stats
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Sequence

import numpy as np

THESIS_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(THESIS_ROOT), str(THESIS_ROOT / "src")):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import rule_distraction_cv as rdc  # noqa: E402
from hybrid.alarm import mixed_events_count, selection_scoring  # noqa: E402
from hybrid.features import CausalScalarCalibrator  # noqa: E402
from hybrid.rule_live import RuleBasedSystem  # noqa: E402
from rule_distraction_error_analysis import (  # noqa: E402
    _load_annotation_masks,
    analyze_target,
)

MODEL = "rule_pose_mouth_perfold"
MODE = "native"
RULE_PATH = rdc.DEFAULT_OUT / "pose_mouth_rule.json"
REPORT_PATH = rdc.DEFAULT_OUT / "pose_mouth_report.md"
PREDICTIONS_PATH = rdc.PREDICTIONS_DIR / "pose_mouth_predictions.csv"

# Published head-pose rule: yaw, pitch, dwell, hold.
CURRENT_PARAMS = (40.0, 25.0, 0.25, 0.35)
# Its pooled outer result, reproduced before anything else is scored.
CURRENT_OUTER = {"macro_f1": 0.463, "recall": 0.177, "fpr": 0.133}
CURRENT_OUTER_EVENTS = (203, 307)

# Selection space and criteria, fixed before any test fold is scored.
YAW_GRID = (40.0, 45.0, 50.0, 60.0)
MOUTH_ON_GRID = (2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0)
MOUTH_HOLD_GRID = (0.35, 0.70, 1.40)
MOUTH_MIN_DURATION_GRID = (0.0, 0.5, 1.0)
EVENT_TOLERANCE = 0.02

# Head-pose-only search space: yaw, pitch, dwell, hold.
POSE_GRID = tuple(
    tuple(float(value) for value in params) for params in product(
        rdc.YAW_GRID, rdc.PITCH_GRID,
        (0.25, 0.35, 0.50, 0.75, 1.00), (0.0, 0.35, 0.67, 1.00))
)
EVENT_FA_BUDGET = rdc.EVENT_FA_BUDGET  # 0.30
JOBS = 5


# ---------------------------------------------------------------------------
# Rule
# ---------------------------------------------------------------------------

def load_native_mar(session: rdc.Session) -> np.ndarray:
    """MAR from the cached native CSV, in the frame order of ``load_native``."""
    with session.cache_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    order = np.argsort(np.asarray([int(row["frame"]) for row in rows]))
    mar = np.asarray(
        [float(row["mar"]) if row["mar"] not in ("", None) else math.nan
         for row in rows],
        dtype=np.float64,
    )[order]
    if len(mar) != len(session.native_times):
        raise SystemExit(f"{session.cache_path}: MAR length mismatch")
    return mar


def relative_mar(times: np.ndarray, mar: np.ndarray) -> np.ndarray:
    """Causal per-session ``mar_z``; NaN where the mouth is not visible."""
    calibrator = CausalScalarCalibrator(
        warmup_s=10.0, min_samples=30, scale_floor=0.05
    )
    output = np.full(len(mar), np.nan, dtype=np.float64)
    index = 0
    while index < len(mar) and not calibrator.ready:
        calibrator.update(float(times[index]), float(mar[index]))
        state = calibrator.snapshot(float(times[index]))
        if state["center"] is not None and math.isfinite(mar[index]):
            output[index] = (mar[index] - state["center"]) / state["scale"]
        index += 1
    if calibrator.ready:  # centre and scale are frozen from here on
        state = calibrator.snapshot(0.0)
        output[index:] = (mar[index:] - state["center"]) / state["scale"]
    return output


def simulate_mouth(times: np.ndarray, mar_z: np.ndarray, on: float,
                   hold_s: float, min_duration_s: float) -> np.ndarray:
    """Causal mouth-activity state at native rate (vectorised)."""
    visible = np.isfinite(mar_z)
    high = visible & (np.where(visible, mar_z, 0.0) > on)
    index = np.arange(len(times))
    last_high = np.maximum.accumulate(np.where(high, index, -1))
    last_lost = np.maximum.accumulate(np.where(~visible, index, -1))
    active = (last_high > last_lost) & (
        times - times[np.maximum(last_high, 0)] <= hold_s + 1e-9
    )
    if min_duration_s > 0.0:
        onset = active & ~np.concatenate(([False], active[:-1]))
        start = np.maximum.accumulate(np.where(onset, index, -1))
        active = active & (
            times - times[np.maximum(start, 0)] >= min_duration_s - 1e-9
        )
    return active


def simulate_mouth_stream(times: Sequence[float], mar_z: Sequence[float],
                          on: float, hold_s: float,
                          min_duration_s: float) -> np.ndarray:
    """Frame-by-frame reference for ``simulate_mouth`` (used as a check)."""
    output = np.zeros(len(times), dtype=bool)
    last_high: float | None = None
    start: float | None = None
    for index, (time_s, value) in enumerate(zip(times, mar_z)):
        if not math.isfinite(value):
            last_high = start = None
            continue
        if value > on:
            last_high = time_s
        if last_high is None or time_s - last_high > hold_s + 1e-9:
            start = None
            continue
        if start is None:
            start = time_s
        output[index] = time_s - start >= min_duration_s - 1e-9
    return output


# ---------------------------------------------------------------------------
# Candidate scoring
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Params:
    yaw: float
    mouth_on: float
    mouth_hold_s: float
    mouth_min_duration_s: float
    pitch: float
    pose_dwell_s: float
    pose_hold_s: float

    def pose(self) -> tuple[float, float, float, float]:
        return self.yaw, self.pitch, self.pose_dwell_s, self.pose_hold_s

    def mouth(self) -> tuple[float, float, float]:
        return self.mouth_on, self.mouth_hold_s, self.mouth_min_duration_s

    def to_dict(self) -> dict:
        return {
            "yaw_threshold": self.yaw,
            "pitch_threshold": self.pitch,
            "pose_dwell_s": self.pose_dwell_s,
            "pose_hold_s": self.pose_hold_s,
            "mouth_z_threshold": self.mouth_on,
            "mouth_hold_s": self.mouth_hold_s,
            "mouth_min_duration_s": self.mouth_min_duration_s,
        }


GRID = tuple(
    (yaw, on, hold, duration)
    for yaw in YAW_GRID for on in MOUTH_ON_GRID
    for hold in MOUTH_HOLD_GRID for duration in MOUTH_MIN_DURATION_GRID
)


class Scorer:
    """Cached cue states for every session plus fast candidate metrics."""

    def __init__(self, sessions: Sequence[rdc.Session]) -> None:
        self.sessions = list(sessions)
        self.mar_z = [
            relative_mar(s.native_times, load_native_mar(s)) for s in sessions
        ]
        lengths = [len(s.rows) for s in sessions]
        self.offsets = np.concatenate(([0], np.cumsum(lengths)))
        self.truth = np.concatenate([s.truth for s in sessions]).astype(bool)
        self.scorable = np.concatenate([s.scorable for s in sessions])
        self.unobservable = np.concatenate([s.unobservable for s in sessions])
        self.first = np.zeros(len(self.truth), dtype=bool)
        self.first[self.offsets[:-1]] = True
        self._pose: dict[tuple, np.ndarray] = {}
        self._mouth: dict[tuple, np.ndarray] = {}
        # Event and alert-episode intervals per session (global row indices),
        # with the same eligibility rules as rdc.scoped_event_metrics: all
        # events with a visible frame, and the fully visible ones only.
        self.events: list[list[tuple[int, int]]] = []
        self.visible_events: list[list[tuple[int, int]]] = []
        self.episodes: list[list[tuple[int, int]]] = []
        for session, offset in zip(sessions, self.offsets):
            truth = session.truth.astype(bool)

            def long_enough(start: int, end: int) -> bool:
                return (session.times[end] - session.times[start]
                        >= rdc.MIN_EVENT_SECONDS)

            self.events.append([
                (offset + a, offset + b) for a, b in rdc.runs(truth)
                if long_enough(a, b) and session.scorable[a:b + 1].any()
            ])
            self.visible_events.append([
                (start, end) for start, end in self.events[-1]
                if not self.unobservable[start:end + 1].any()
            ])
            self.episodes.append([
                (offset + a, offset + b) for a, b in rdc.runs(~truth)
                if long_enough(a, b)
            ])

    def pose(self, params: tuple[float, ...]) -> np.ndarray:
        if params not in self._pose:
            self._pose[params] = np.concatenate([
                rdc.predict(s, params, MODE) for s in self.sessions
            ]).astype(bool)
        return self._pose[params]

    def mouth(self, params: tuple[float, float, float]) -> np.ndarray:
        if params not in self._mouth:
            self._mouth[params] = np.concatenate([
                simulate_mouth(s.native_times, z, *params)[s.native_positions]
                for s, z in zip(self.sessions, self.mar_z)
            ])
        return self._mouth[params]

    def predict(self, params: Params) -> np.ndarray:
        return self.pose(params.pose()) | self.mouth(params.mouth())

    def session_ids(self, drivers: set[str]) -> list[int]:
        return [i for i, s in enumerate(self.sessions) if s.driver in drivers]

    def row_mask(self, ids: Sequence[int]) -> np.ndarray:
        mask = np.zeros(len(self.truth), dtype=bool)
        for i in ids:
            mask[self.offsets[i]:self.offsets[i + 1]] = True
        return mask

    def frame(self, prediction: np.ndarray, mask: np.ndarray) -> dict:
        return rdc.frame_metrics(
            self.truth[mask], prediction[mask],
            self.scorable[mask], self.unobservable[mask],
        )

    def event_rates(self, prediction: np.ndarray,
                    ids: Sequence[int]) -> tuple[float, float]:
        """Event recall and event false-alarm rate (fast path for the grid)."""
        # Sustained = at least 2 consecutive alarm rows, as in selection_scoring.
        follows = prediction.copy()
        follows[1:] &= prediction[:-1]
        follows[0] = False
        follows &= ~self.first
        sustained = follows.copy()
        sustained[:-1] |= follows[1:]
        total = np.concatenate(([0], np.cumsum(sustained)))

        def rate(groups: list[list[tuple[int, int]]]) -> float:
            spans = [span for i in ids for span in groups[i]]
            hits = sum(total[b + 1] > total[a] for a, b in spans)
            return float(hits) / max(len(spans), 1)

        events = self.events if mixed_events_count() else self.visible_events
        return rate(events), rate(self.episodes)

    def full(self, prediction: np.ndarray,
             ids: Sequence[int]) -> tuple[dict, dict]:
        """Official frame and event metrics for a set of sessions."""
        return rdc.combined_metrics(
            [self.sessions[i] for i in ids],
            [prediction[self.offsets[i]:self.offsets[i + 1]] for i in ids],
        )


def load_sessions() -> tuple[dict, list[rdc.Session]]:
    folds = rdc.load_folds(rdc.FOLDS_PATH)
    sessions = rdc.build_sessions(
        rdc.MANIFEST_PATH, rdc.CATALOG_PATH, rdc.AUX_PATH, folds,
        rdc.DEFAULT_CACHE,
    )
    for session in sessions:
        rdc.attach_native(session)
    return folds, sessions


def pose_predictions(grid: Sequence[tuple]) -> dict[tuple, np.ndarray]:
    """Head-pose decisions of every session for some settings (one worker)."""
    _, sessions = load_sessions()
    return {
        params: np.concatenate(
            [rdc.predict(s, params, MODE) for s in sessions]).astype(bool)
        for params in grid
    }


def fill_pose_grid(scorer: Scorer) -> None:
    """Compute the head-pose grid once; every fold selects from it."""
    with ProcessPoolExecutor(max_workers=JOBS) as pool:
        for part in pool.map(pose_predictions,
                             [POSE_GRID[i::JOBS] for i in range(JOBS)]):
            scorer._pose.update(part)


def select_pose(scorer: Scorer, drivers: set[str]) -> tuple[float, ...]:
    """Head-pose-only rule: most events within the false-alarm budget."""
    ids = scorer.session_ids(drivers)
    mask = scorer.row_mask(ids)

    def objective(params: tuple[float, ...]) -> tuple:
        prediction = scorer.pose(params)
        recall, false_alarms = scorer.event_rates(prediction, ids)
        feasible = false_alarms <= EVENT_FA_BUDGET + 1e-12
        return (feasible, recall if feasible else -false_alarms,
                scorer.frame(prediction, mask)["macro_f1"], -false_alarms)

    return max(POSE_GRID, key=objective)


@selection_scoring(mixed=True)
def select(scorer: Scorer, drivers: set[str]) -> dict:
    """Best candidate on ``drivers`` under the pre-declared criteria."""
    ids = scorer.session_ids(drivers)
    mask = scorer.row_mask(ids)
    pose = select_pose(scorer, drivers)
    current = scorer.pose(pose)
    base_recall, base_fa = scorer.event_rates(current, ids)
    fpr_budget = scorer.frame(current, mask)["fpr"]

    candidates = []
    for params in (Params(*values, *pose[1:]) for values in GRID):
        prediction = scorer.predict(params)
        frame = scorer.frame(prediction, mask)
        if frame["fpr"] > fpr_budget + 1e-12:
            continue
        recall, false_alarms = scorer.event_rates(prediction, ids)
        candidates.append({
            "params": params,
            "macro_f1": frame["macro_f1"], "recall": frame["recall"],
            "fpr": frame["fpr"], "event_recall": recall,
            "event_false_alarm_rate": false_alarms,
            "event_guard": bool(
                recall >= base_recall - EVENT_TOLERANCE - 1e-12
                and false_alarms <= base_fa + EVENT_TOLERANCE + 1e-12
            ),
        })
    if not candidates:
        raise SystemExit("no candidate meets the frame FPR budget")
    guarded = [c for c in candidates if c["event_guard"]]
    best = max(guarded or candidates, key=lambda c: (
        c["macro_f1"], c["event_recall"], -c["event_false_alarm_rate"],
    ))
    return {
        **best,
        "pose_only_params": list(pose),
        "fpr_budget": fpr_budget,
        "within_fpr_budget": len(candidates),
        "passing_event_guard": len(guarded),
        "current_event_recall": base_recall,
        "current_event_false_alarm_rate": base_fa,
    }


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

@selection_scoring()
def check_scope_and_baseline(scorer: Scorer) -> tuple[dict, dict]:
    everything = list(range(len(scorer.sessions)))
    frame, event = scorer.full(scorer.pose(CURRENT_PARAMS), everything)
    problems = [
        f"{key} {frame[key]:.3f} != {value:.3f}"
        for key, value in CURRENT_OUTER.items()
        if abs(round(frame[key], 3) - value) > 1e-9
    ]
    if (event["detected"], event["scoped_events"]) != CURRENT_OUTER_EVENTS:
        problems.append(f"events {event['detected']}/{event['scoped_events']}")
    if problems:
        raise SystemExit("published rule not reproduced: " + "; ".join(problems))
    print(f"check: published rule reproduced on {frame['rows']} scored rows "
          f"({event['detected']}/{event['scoped_events']} events)")
    return frame, event


@selection_scoring(mixed=True)
def check_rule(scorer: Scorer, selected: Sequence[Params],
               ids: Sequence[int]) -> None:
    """Streaming parity, causality and fast/official event-metric parity.

    Metrics are compared on the inner-driver sessions ``ids`` only.
    """
    for params in set(selected):
        for session, z in zip(scorer.sessions, scorer.mar_z):
            whole = simulate_mouth(session.native_times, z, *params.mouth())
            stream = simulate_mouth_stream(
                session.native_times.tolist(), z.tolist(), *params.mouth())
            if not np.array_equal(whole, stream):
                raise SystemExit(f"streaming mismatch in {session.key}")
        prediction = scorer.predict(params)
        _, event = scorer.full(prediction, ids)
        fast = scorer.event_rates(prediction, ids)
        official = (event["event_recall"], event["event_false_alarm_rate"])
        if not np.allclose(fast, official, atol=1e-12):
            raise SystemExit(f"event metric mismatch: {fast} vs {official}")
    params = selected[0]
    for session, z in zip(scorer.sessions, scorer.mar_z):
        times, mar = session.native_times, load_native_mar(session)
        whole = simulate_mouth(times, z, *params.mouth())
        # One cut inside the calibration window and two after it.
        for cut in (150, len(times) // 2, len(times) - 7):
            z_cut = relative_mar(times[:cut], mar[:cut])
            part = simulate_mouth(times[:cut], z_cut, *params.mouth())
            if not np.array_equal(part, whole[:cut]):
                raise SystemExit(f"rule is not causal in {session.key}")
    print("check: streaming parity, causality and event-metric parity passed")


def live_decisions(task: tuple[int, Path, list[int], bool]) -> np.ndarray:
    """Distraction of the live rule system on one session's labelled frames.

    The last item switches the mouth cue on.  With it, the live system also has
    the yawn filter: a yawn is not taken for talking.
    """
    fold, path, frames, mouth_cue = task

    def number(row: dict, key: str) -> float:
        return float(row[key]) if row[key] not in ("", None) else math.nan

    system, decisions = RuleBasedSystem(fold, mouth_cue=mouth_cue), {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            output = system.update(
                number(row, "time_s"),
                face_found=bool(int(float(row["face_found"] or 0))),
                **{key: number(row, key) for key in ("ear", "mar", "yaw", "pitch")})
            decisions[int(row["frame"])] = output.distracted
    return np.asarray([decisions[frame] for frame in frames], dtype=bool)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def mean_sd(values: Sequence[float]) -> str:
    return f"{stats.mean(values):.3f} ± {stats.stdev(values):.3f}"


def metric_row(label: str, frame: dict, event: dict) -> str:
    return (
        f"| {label} | {frame['accuracy']:.3f} | {frame['macro_f1']:.3f} | "
        f"{frame['precision']:.3f} | {frame['recall']:.3f} | "
        f"{frame['fpr']:.3f} | {event['detected']}/{event['scoped_events']} "
        f"({event['event_recall']:.3f}) | {event['event_within_1s']:.3f} | "
        f"{event['event_false_alarm_rate']:.3f} | "
        f"{event['event_false_alarms_per_min']:.2f} |"
    )


METRIC_HEADER = [
    "| Rule | Accuracy | Macro-F1 | Precision | Recall | FPR | Events detected "
    "| Within 1 s | Event FA | FA/min |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]


def category_rows(scorer: Scorer, prediction: np.ndarray, masks: dict,
                  model: str) -> tuple[dict[str, dict], list[dict]]:
    """Recall by DMD category and the prediction rows behind it."""
    groups: dict[str, list[dict]] = defaultdict(list)
    flat = []
    for i, session in enumerate(scorer.sessions):
        part = prediction[scorer.offsets[i]:scorer.offsets[i + 1]]
        for row, state, visible in zip(
            session.rows, part, session.eval_visibility
        ):
            record = {
                "mode": MODE, "model": model, "fold": session.fold,
                "driver": session.driver, "session": session.key,
                "frame_index": row["frame_index"],
                "timestamp": row["timestamp"],
                "y_distracted": row["y_distracted"],
                "m_scorable": row["m_scorable"],
                "y_unobservable": row["y_unobservable"],
                "state_pred": int(state), "visible": int(visible),
            }
            groups[session.key].append(record)
            flat.append(record)
    _, _, rows, _ = analyze_target((MODE, model), groups, masks)
    return {row["category"]: row for row in rows}, flat


def main() -> None:
    started = time.time()
    folds, sessions = load_sessions()
    scorer = Scorer(sessions)
    fill_pose_grid(scorer)
    print(f"head-pose grid: {len(POSE_GRID)} settings ({time.time() - started:.0f} s)")
    current = scorer.pose(CURRENT_PARAMS)
    check_scope_and_baseline(scorer)

    fold_ids = sorted(int(key) for key in folds["folds"])
    splits = {}
    inner_fold: dict[str, int] = {}  # each inner driver counted once
    for fold in fold_ids:
        info = folds["folds"][str(fold)]
        test, inner = set(info["test_drivers"]), set(info["inner_val_drivers"])
        splits[fold] = (set(folds["drivers"]) - test - inner, inner, test)
        for driver in info["inner_val_drivers"]:
            inner_fold.setdefault(driver, fold)

    # ---- Step A: train drivers -> held-out inner drivers ----
    held_out = np.zeros(len(scorer.truth), dtype=bool)
    step_a = {}
    for fold in fold_ids:
        choice = select(scorer, splits[fold][0])
        step_a[fold] = choice["params"]
        mask = scorer.row_mask(scorer.session_ids(
            {d for d, f in inner_fold.items() if f == fold}))
        held_out[mask] = scorer.predict(choice["params"])[mask]
    inner_ids = scorer.session_ids(set(inner_fold))
    with selection_scoring(mixed=True):
        inner_current = scorer.full(current, inner_ids)
        inner_new = scorer.full(held_out, inner_ids)
    print(f"step A held-out inner macro-F1: {inner_current[0]['macro_f1']:.3f} "
          f"-> {inner_new[0]['macro_f1']:.3f}")
    if inner_new[0]["macro_f1"] <= inner_current[0]["macro_f1"]:
        raise SystemExit("step A failed: the new rule does not beat the "
                         "published rule; test folds were not scored")

    # ---- Step B: all non-test drivers -> frozen thresholds ----
    choices = {
        fold: select(scorer, splits[fold][0] | splits[fold][1])
        for fold in fold_ids
    }
    check_rule(scorer, [c["params"] for c in choices.values()]
               + list(step_a.values()), inner_ids)
    rdc.DEFAULT_OUT.mkdir(parents=True, exist_ok=True)
    frozen = {
        "format": "rule_pose_mouth_v1",
        "model": MODEL,
        "rule": "head-pose rule OR mouth rule (mar_z = (MAR - neutral) / scale)",
        "protocol": (
            "Per-fold thresholds selected on the non-test drivers only; written "
            "before the fold's test drivers were scored, once."
        ),
        "criteria": {
            "objective": "max frame macro-F1",
            "frame_fpr_budget": "FPR of the fold's head-pose-only rule",
            "pose_only_event_fa_budget": EVENT_FA_BUDGET,
            "event_tolerance_vs_pose_only_rule": EVENT_TOLERANCE,
        },
        "grid": {
            "pose_only": "yaw x pitch x dwell x hold of rule_temporal_fix",
            "yaw": YAW_GRID, "mouth_on": MOUTH_ON_GRID,
            "mouth_hold_s": MOUTH_HOLD_GRID,
            "mouth_min_duration_s": MOUTH_MIN_DURATION_GRID,
        },
        "step_a_inner": {
            "published": {"frame": inner_current[0], "event": inner_current[1]},
            "new": {"frame": inner_new[0], "event": inner_new[1]},
            "folds": {str(f): p.to_dict() for f, p in step_a.items()},
        },
        "folds": {
            str(fold): {
                "test_drivers": sorted(splits[fold][2]),
                "params": choice["params"].to_dict(),
                "selection": {
                    k: v for k, v in choice.items() if k != "params"
                },
            }
            for fold, choice in choices.items()
        },
    }
    RULE_PATH.write_text(
        json.dumps(rdc.jsonable(frozen), indent=2) + "\n", encoding="utf-8")
    print(f"frozen thresholds -> {RULE_PATH}")

    # ---- Outer evaluation, once ----
    unfiltered = np.zeros(len(scorer.truth), dtype=bool)
    for fold in fold_ids:
        mask = scorer.row_mask(scorer.session_ids(splits[fold][2]))
        unfiltered[mask] = scorer.predict(choices[fold]["params"])[mask]
    with ProcessPoolExecutor(max_workers=JOBS) as pool:
        outer = np.concatenate(list(pool.map(live_decisions, [
            (s.fold, s.cache_path, [int(row["frame_index"]) for row in s.rows], True)
            for s in sessions])))
    per_fold = {}
    for fold in fold_ids:
        ids = scorer.session_ids(splits[fold][2])
        per_fold[fold] = (scorer.full(current, ids), scorer.full(outer, ids))
    everything = list(range(len(sessions)))
    new_frame, new_event = scorer.full(outer, everything)
    current_frame, current_event = scorer.full(current, everything)
    never = set(folds["drivers"]) - set(inner_fold)
    never_ids = scorer.session_ids(never)
    masks = _load_annotation_masks()
    current_cats, _ = category_rows(scorer, current, masks, rdc.TEMPORAL_MODEL)
    new_cats, predictions = category_rows(scorer, outer, masks, MODEL)

    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rdc.write_csv(PREDICTIONS_PATH, predictions, list(predictions[0]))

    published, proposed = "Head pose only (published)", "Head pose OR mouth (earlier rule)"
    lines = [
        "# Rule-based distraction: head pose OR mouth activity",
        "",
        "`distracted = head-pose rule OR mouth rule`. The mouth rule fires when "
        "the mouth opening (MAR) rises above the driver's own neutral, "
        "calibrated on the first 10 s of the session. It is ignored once a yawning "
        "alarm has lasted 1 s, as in the live system; that delay was fixed during "
        "development and not selected per fold.",
        "",
        "Thresholds are selected per fold on non-test drivers only (highest frame "
        "macro-F1 with a frame FPR and event metrics no worse than the fold's own "
        f"head-pose-only rule, events within {EVENT_TOLERANCE}), frozen in "
        "`pose_mouth_rule.json`, then scored once on the test folds.",
        "",
        "## Outer test folds, pooled",
        "", *METRIC_HEADER,
        metric_row(published, current_frame, current_event),
        metric_row(proposed, new_frame, new_event),
        metric_row("The same without the yawn filter",
                   *scorer.full(unfiltered, everything)),
        "",
        "## Outer test folds, mean ± SD over 5 folds",
        "",
        "| Rule | Accuracy | Macro-F1 | Recall | FPR | Event recall | Event FA |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, side in ((published, 0), (proposed, 1)):
        results = [per_fold[fold][side] for fold in fold_ids]
        cells = [mean_sd([r[0][k] for r in results])
                 for k in ("accuracy", "macro_f1", "recall", "fpr")]
        cells += [mean_sd([r[1][k] for r in results])
                  for k in ("event_recall", "event_false_alarm_rate")]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Per fold: frozen thresholds and outer result",
        "",
        "| Fold | Test drivers | Yaw | Pitch | Dwell (s) | Pose hold (s) | Mouth z | "
        "Hold (s) | Min duration (s) | "
        "Event guard met | Macro-F1 old -> new | Recall old -> new | "
        "FPR old -> new | Event recall old -> new | Event FA old -> new |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|",
    ]
    for fold in fold_ids:
        params = choices[fold]["params"]
        (old_f, old_e), (new_f, new_e) = per_fold[fold]
        pairs = [(old_f[k], new_f[k]) for k in ("macro_f1", "recall", "fpr")]
        pairs += [(old_e[k], new_e[k])
                  for k in ("event_recall", "event_false_alarm_rate")]
        lines.append(
            f"| {fold} | {', '.join(sorted(splits[fold][2]))} | {params.yaw:.0f} | "
            f"{params.pitch:.0f} | {params.pose_dwell_s} | {params.pose_hold_s} | "
            f"{params.mouth_on} | {params.mouth_hold_s} | "
            f"{params.mouth_min_duration_s} | "
            f"{'yes' if choices[fold]['event_guard'] else 'no'} | "
            + " | ".join(f"{a:.3f} -> {b:.3f}" for a, b in pairs) + " |"
        )
    lines += [
        "",
        f"## Drivers never used as inner drivers ({', '.join(sorted(never))})",
        "", *METRIC_HEADER,
        metric_row(published, *scorer.full(current, never_ids)),
        metric_row(proposed, *scorer.full(outer, never_ids)),
        "",
        "## Go/no-go check: train drivers -> held-out inner drivers",
        "",
        "Scored as when the rule was chosen: visible and mixed events.",
        "", *METRIC_HEADER,
        metric_row(published, *inner_current),
        metric_row(proposed, *inner_new),
        "",
        "## Recall by DMD category, outer test folds (categories overlap)",
        "",
        "Frame recall here counts alarms only (2 rows in a row).",
        "",
        "| Category | Positive frames | Frame recall old -> new | Events | "
        "Event recall old -> new |",
        "|---|---:|---|---:|---|",
    ]
    for name, row in sorted(new_cats.items(),
                            key=lambda item: -item[1]["positive_frames"]):
        old = current_cats[name]
        frame_cell = (
            f"{old['frame_recall']:.3f} -> {row['frame_recall']:.3f}"
            if row["positive_frames"] else "-"
        )
        lines.append(
            f"| {name} | {row['positive_frames']} | {frame_cell} | "
            f"{row['events']} | {old['event_recall']:.3f} -> "
            f"{row['event_recall']:.3f} |"
        )
    lines += [
        "",
        "## Limits",
        "",
        "- The mouth cue detects talking, not the phone. It helps because DMD "
        "labels talking and phone calls as distraction.",
        "- The distraction sessions do not include the yawning recordings, so "
        "these results do not show how well the yawn filter works.",
        "- Outer DMD folds were inspected in earlier development and the cue was "
        "chosen on drivers that are test drivers in other folds. The never-inner "
        "table is the cleaner estimate; external data is still needed.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[8:13]))
    print(f"\nWrote {REPORT_PATH}\nWrote {PREDICTIONS_PATH} "
          f"({time.time() - started:.1f}s)")


if __name__ == "__main__":
    main()
