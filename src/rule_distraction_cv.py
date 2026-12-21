"""Driver-level 5-fold cross-validation of the head-pose distraction rule.

The distraction branch of the rule-based system is not EAR/MAR-based: it uses
MediaPipe head pose (absolute yaw/pitch) with a sustained-duration rule and a
no-face fallback (``src/rule_based_eval.py``).  This script evaluates that
branch on exactly the same data and protocol as the CNN distraction branch:

* the shared 14-driver, 5-fold split from
  ``experiments/whole_frame_multilabel/folds.json``;
* the 65 DMD gaze/distraction sessions (49 distraction + 16 gaze), scored on
  the same 3 fps manifest rows;
* the same camera-observable scope: radio, texting, reach-side and
  reach-backseat are excluded; an event is scored only if at least one frame is
  camera-observable and no frame is unobservable-only.  That reproduces the
  CNN's 813 total / 307 scoped events exactly;
* yaw, pitch and duration thresholds are selected on the two inner-validation
  drivers of each fold and applied unchanged to the outer-test drivers.  The
  **primary** result uses one global threshold set selected on the pooled unique
  inner drivers across folds, matching the CNN distraction branch's global
  inner threshold.  Per-fold thresholds are reported as a sensitivity analysis;
* the primary operating point maximises inner scoped event recall subject to
  inner event FA <= 0.30 (the CNN's ``scoped_event_fa30``); a frame macro-F1
  operating point is also reported;
* the published absolute-pose rule and a causal calibrated relative-pose rule
  (shared ``CausalPoseCalibrator``) are both reported, with an inner-only
  keep/reject decision; full and visible-only scores with missed-due-to-not-seen
  accounting are written to ``dual_metrics.csv``.

Two resolutions are reported, as in the drowsiness rule CV:

``native``
    The rule runs causally on the native 29.76 fps stream and its state is
    sampled at the 3 fps evaluation rows (the deployed behaviour).
``3fps``
    Yaw/pitch/face-presence are sampled at the 3 fps rows and the rule is
    replayed there with a wall-clock-equivalent grace (one sample).

The native head pose is cached under ``outputs/rule_based_cv/distraction`` and
built once by extracting only the ``rgb_face`` member from each archive and
running ``src/rule_based_eval.py``.  The cache is resumable and can be built
with ``--extract-only``.

Run from the repository root with the rule-based environment::

    .\\venv\\Scripts\\python.exe src\\rule_distraction_cv.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
_THESIS_ROOT = Path(__file__).resolve().parents[1]
if str(_THESIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_THESIS_ROOT))

from rule_cv import (  # noqa: E402
    fmt_pair,
    jsonable,
    mean_sd,
    runs,
    safe_name,
    write_csv,
)
from hybrid import CausalPoseCalibrator, fit_pose_fallback  # noqa: E402
from hybrid.alarm import (  # noqa: E402
    ALARM_SAMPLES,
    event_mask,
    mixed_events_count,
    scored_frame,
    selection_scoring,
)

THESIS_ROOT = _THESIS_ROOT
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
MANIFEST_PATH = DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "manifest.csv"
FOLDS_PATH = DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "folds.json"
CATALOG_PATH = DEEP_ROOT / "outputs" / "gaze_distraction_sessions.csv"
AUX_PATH = (
    DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "results"
    / "distraction_final" / "aux_labels.csv"
)
GAZE_DIR = DEEP_ROOT / "raw" / "dmd" / "gaze & distractions"
RULE_EVAL = THESIS_ROOT / "src" / "rule_based_eval.py"
DEFAULT_OUT = DEEP_ROOT / "experiments" / "rule_based_cv" / "distraction"
DEFAULT_CACHE = (
    DEEP_ROOT / "outputs" / "rule_based_cv" / "distraction" / "native"
)
PREDICTIONS_DIR = DEEP_ROOT / "outputs" / "rule_based_cv" / "distraction"
TEMP_ROOT = DEEP_ROOT / "outputs" / "rule_based_cv" / "distraction" / "_tmp"

SAMPLE_FPS = 3.0
NATIVE_FPS = 29.76
MIN_EVENT_SECONDS = 0.8
EVENT_FA_BUDGET = 0.30
DEFAULT_YAW = 20.0
DEFAULT_PITCH = 18.0
DEFAULT_DURATION = 1.0
DEFAULT_GRACE = 10
TEMPORAL_FIX_PATH = DEFAULT_OUT / "temporal_rule_fix.json"
TEMPORAL_MODEL = "rule_temporal_global_event_fa30"
TEMPORAL_FALLBACK_PARAMS = (40.0, 25.0, 0.25, 0.35)
YAW_GRID = (10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0)
PITCH_GRID = (10.0, 15.0, 18.0, 20.0, 25.0, 30.0, 35.0)
DURATION_GRID = (0.50, 0.75, 1.00, 1.25, 1.50, 2.00)
MODES = ("native", "3fps")
MODELS = (
    TEMPORAL_MODEL,
    "rule_global_event_fa30",
    "rule_global_frame_f1",
    "rule_perfold_event_fa30",
    "rule_perfold_frame_f1",
    "rule_relative_global_event_fa30",
    "rule_relative_global_frame_f1",
    "rule_relative_perfold_event_fa30",
    "rule_relative_perfold_frame_f1",
    "rule_default",
    "always_distracted",
)
RELATIVE_MODELS = tuple(name for name in MODELS if name.startswith("rule_relative_"))
ABSOLUTE_MODELS = tuple(
    name for name in MODELS
    if name.startswith("rule_global_") or name.startswith("rule_perfold_")
    or name == TEMPORAL_MODEL
)
LABELS = {
    TEMPORAL_MODEL: "Temporal-fixed absolute rule (MAIN: 40°/25°/>0.25 s/hold 0.35 s)",
    "rule_global_event_fa30": "Absolute rule baseline (40°/20°/>0.50 s), global inner (event FA ≤ 0.30)",
    "rule_global_frame_f1": "Absolute rule baseline, global inner (frame macro-F1)",
    "rule_perfold_event_fa30": "Absolute rule baseline, per-fold inner (event FA ≤ 0.30)",
    "rule_perfold_frame_f1": "Absolute rule baseline, per-fold inner (frame macro-F1)",
    "rule_relative_global_event_fa30": "Calibrated relative rule, global inner (event FA ≤ 0.30)",
    "rule_relative_global_frame_f1": "Calibrated relative rule, global inner (frame macro-F1)",
    "rule_relative_perfold_event_fa30": "Calibrated relative rule, per-fold inner (event FA ≤ 0.30)",
    "rule_relative_perfold_frame_f1": "Calibrated relative rule, per-fold inner (frame macro-F1)",
    "rule_default": "Head-pose rule (default 20°/18°/1.0 s)",
    "always_distracted": "Always-distracted baseline",
}


def load_temporal_params() -> tuple[float, float, float, float]:
    """Frozen inner-selected temporal rule parameters (main rule)."""
    if TEMPORAL_FIX_PATH.is_file():
        try:
            document = json.loads(TEMPORAL_FIX_PATH.read_text(encoding="utf-8"))
            values = document.get("candidate_params_tuple")
            if values and len(values) >= 4:
                return tuple(float(v) for v in values[:4])  # type: ignore[return-value]
            params = document.get("candidate_params", {})
            if params:
                return (
                    float(params["yaw_threshold"]),
                    float(params["pitch_threshold"]),
                    float(params["duration_s"]),
                    float(params.get("hold_s", 0.0)),
                )
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return TEMPORAL_FALLBACK_PARAMS
FRAME_KEYS = ("accuracy", "macro_f1", "precision", "recall", "fpr",
              "alert_precision", "alert_recall")
EVENT_KEYS = ("scoped_events", "scoped_events_total", "event_recall",
              "event_within_1s", "event_coverage_50", "event_false_alarm_rate",
              "event_false_alarms_per_min", "alert_episodes")


# ---------------------------------------------------------------------------
# Archive extraction (copied from wfml_prepare.extract_archive_members so the
# rule script does not import the CNN config module).
# ---------------------------------------------------------------------------

def extract_archive_members(archive: Path, wanted: dict[str, Path],
                            destination: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    normalized = {name.lstrip("./"): target for name, target in wanted.items()}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name.lstrip("./")
            target = wanted.get(name) or normalized.get(name)
            if target is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                continue
            with source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink, length=1024 * 1024)
            found[name] = target
    return found


def archive_worker(payload: tuple) -> list[dict]:
    archive_name, specs, temp_root, force, extract = payload
    archive = Path(archive_name)
    temp_root = Path(temp_root)
    temp_dir = temp_root / safe_name(archive.stem)
    temp_dir.mkdir(parents=True, exist_ok=True)
    wanted = {member: temp_dir / member for member, _ in specs}
    output = []
    try:
        found = extract_archive_members(archive, wanted, temp_dir)
        for member, cache_path in specs:
            cache = Path(cache_path)
            if not force and cache.is_file() and cache.stat().st_size > 0:
                output.append({"cache": str(cache), "status": "cached"})
                continue
            video = found.get(member.lstrip("./"))
            if video is None:
                output.append({"cache": str(cache), "status": "missing_member"})
                continue
            if not extract:
                output.append({"cache": str(cache), "status": "missing"})
                continue
            command = [
                sys.executable, str(RULE_EVAL),
                "--video", str(video),
                "--preset", "default",
                "--no-distraction",
                "--out-csv", str(cache),
            ]
            result = subprocess.run(command, cwd=str(THESIS_ROOT),
                                    capture_output=True, text=True)
            if result.returncode != 0:
                output.append({
                    "cache": str(cache), "status": "failed",
                    "error": (result.stderr or result.stdout)[-2000:],
                })
            else:
                output.append({"cache": str(cache), "status": "ok"})
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    return output


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class Session:
    driver: str
    key: str
    fold: int
    archive: Path
    member: str
    cache_path: Path
    rows: list[dict]
    frames: np.ndarray
    times: np.ndarray
    truth: np.ndarray
    scorable: np.ndarray
    unobservable: np.ndarray
    native_times: np.ndarray | None = None
    native_face: np.ndarray | None = None
    native_yaw: np.ndarray | None = None
    native_pitch: np.ndarray | None = None
    native_positions: np.ndarray | None = None
    eval_visibility: np.ndarray | None = None
    native_yaw_rel: np.ndarray | None = None
    native_pitch_rel: np.ndarray | None = None
    eval_yaw_rel: np.ndarray | None = None
    eval_pitch_rel: np.ndarray | None = None
    calibration_ready: np.ndarray | None = None
    calibration_progress: np.ndarray | None = None
    yaw_center: np.ndarray | None = None
    pitch_center: np.ndarray | None = None
    yaw_scale: np.ndarray | None = None
    pitch_scale: np.ndarray | None = None


def load_folds(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8"))
    document["driver_to_fold"] = {
        str(key): int(value) for key, value in document["driver_to_fold"].items()
    }
    return document


def build_sessions(manifest_path: Path, catalog_path: Path, aux_path: Path,
                   folds: dict, cache_dir: Path) -> list[Session]:
    with catalog_path.open(newline="", encoding="utf-8") as handle:
        catalog = {row["key"]: row for row in csv.DictReader(handle)}

    aux: dict[tuple[str, int], tuple[int, int]] = {}
    with aux_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            aux[(row["session"], int(row["frame_index"]))] = (
                int(row["m_scorable"]), int(row["y_unobservable"]))

    grouped: dict[str, list[dict]] = defaultdict(list)
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["annotation_type"] == "drowsiness":
                continue
            if int(row["v2_valid"]) != 1 or not row["face_path"]:
                continue
            frame_index = int(row["frame_index"])
            mask, unobservable = aux.get((row["session"], frame_index), (1, 0))
            grouped[row["session"]].append({
                "session": row["session"],
                "driver": row["driver"],
                "frame_index": frame_index,
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "m_scorable": mask,
                "y_unobservable": unobservable,
            })

    sessions = []
    for key, rows in sorted(grouped.items()):
        rows.sort(key=lambda row: row["frame_index"])
        catalog_row = catalog.get(key)
        if catalog_row is None:
            raise SystemExit(f"session {key} is missing from the catalog")
        driver = rows[0]["driver"]
        if driver not in folds["driver_to_fold"]:
            raise SystemExit(f"driver {driver} is missing from the fold file")
        sessions.append(Session(
            driver=driver,
            key=key,
            fold=folds["driver_to_fold"][driver],
            archive=GAZE_DIR / catalog_row["archive"],
            member=catalog_row["rgb_face"],
            cache_path=cache_dir / f"{safe_name(driver)}__"
                                  f"{safe_name(key.rsplit('/', 1)[-1])}.csv",
            rows=rows,
            frames=np.asarray([row["frame_index"] for row in rows], dtype=np.int64),
            times=np.asarray([row["timestamp"] for row in rows], dtype=np.float64),
            truth=np.asarray([row["y_distracted"] for row in rows], dtype=np.int64),
            scorable=np.asarray([row["m_scorable"] for row in rows], dtype=bool),
            unobservable=np.asarray([row["y_unobservable"] for row in rows],
                                    dtype=bool),
        ))
    return sessions


def ensure_cache(sessions: Sequence[Session], temp_root: Path, extract: bool,
                 force: bool, jobs: int) -> None:
    pending = [session for session in sessions
               if force or not session.cache_path.is_file()
               or session.cache_path.stat().st_size == 0]
    if not pending:
        return
    if not extract:
        raise SystemExit(
            "Missing native head-pose cache for "
            f"{len(pending)} session(s); run without --no-extract "
            "or use --extract-only first."
        )
    by_archive: dict[Path, list[Session]] = defaultdict(list)
    for session in pending:
        by_archive[session.archive].append(session)
    temp_root.mkdir(parents=True, exist_ok=True)

    payloads = []
    for archive, archive_sessions in sorted(by_archive.items(),
                                            key=lambda item: str(item[0])):
        payloads.append((
            str(archive),
            [(session.member, str(session.cache_path))
             for session in archive_sessions],
            str(temp_root), force, True,
        ))
    completed = 0
    total = len(pending)
    if jobs <= 1:
        for payload in payloads:
            for result in archive_worker(payload):
                completed += 1
                print(f"[extract {completed}/{total}] {result['status']} "
                      f"{Path(result['cache']).name}", flush=True)
                if result["status"] in ("failed", "missing_member"):
                    raise SystemExit(result)
        return
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(archive_worker, payload): payload
                   for payload in payloads}
        for future in as_completed(futures):
            for result in future.result():
                completed += 1
                print(f"[extract {completed}/{total}] {result['status']} "
                      f"{Path(result['cache']).name}", flush=True)
                if result["status"] in ("failed", "missing_member"):
                    raise SystemExit(result)


def pose_valid_array(face_found: Sequence[int | bool],
                     yaw: Sequence[float],
                     pitch: Sequence[float]) -> np.ndarray:
    """Visibility mask: face found and finite yaw/pitch (distraction)."""
    face = np.asarray(face_found, dtype=bool)
    y = np.asarray(yaw, dtype=np.float64)
    p = np.asarray(pitch, dtype=np.float64)
    return face & np.isfinite(y) & np.isfinite(p)


def load_native(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"empty native cache: {path}")
    frames = np.asarray([int(row["frame"]) for row in rows], dtype=np.int64)
    order = np.argsort(frames)
    frames = frames[order]

    def values(name: str, default: float = float("nan")) -> np.ndarray:
        output = []
        for row in rows:
            raw = row.get(name, "")
            output.append(float(raw) if raw not in ("", None) else default)
        return np.asarray(output, dtype=np.float64)[order]

    return {
        "frames": frames,
        "times": values("time_s"),
        "face": values("face_found").astype(np.int64),
        "yaw": values("yaw"),
        "pitch": values("pitch"),
        "position": {int(frame): index for index, frame in enumerate(frames)},
    }


def attach_native(session: Session) -> None:
    signals = load_native(session.cache_path)
    missing = [int(frame) for frame in session.frames
               if int(frame) not in signals["position"]]
    if missing:
        raise SystemExit(f"{session.cache_path} is missing {len(missing)} "
                         f"scored frames (first {missing[:3]})")
    session.native_times = signals["times"]
    session.native_face = signals["face"]
    session.native_yaw = signals["yaw"]
    session.native_pitch = signals["pitch"]
    session.native_positions = np.asarray(
        [signals["position"][int(frame)] for frame in session.frames],
        dtype=np.int64,
    )
    positions = session.native_positions
    session.eval_visibility = pose_valid_array(
        session.native_face[positions],
        session.native_yaw[positions],
        session.native_pitch[positions],
    )


def compute_fold_fallbacks(
    sessions: Sequence[Session], folds: dict
) -> dict[int, object]:
    """Training-driver neutral-pose fallback statistics per outer fold."""
    output: dict[int, object] = {}
    for fold in sorted(int(key) for key in folds["folds"]):
        info = folds["folds"][str(fold)]
        test_drivers = set(info["test_drivers"])
        inner_drivers = set(info["inner_val_drivers"])
        train_drivers = set(folds["drivers"]) - test_drivers - inner_drivers
        yaws: list[float] = []
        pitches: list[float] = []
        for session in sessions:
            if session.driver not in train_drivers or session.native_face is None:
                continue
            positions = session.native_positions
            face = session.native_face[positions]
            yaw = session.native_yaw[positions]
            pitch = session.native_pitch[positions]
            valid = pose_valid_array(face, yaw, pitch)
            yaws.extend(float(v) for v in yaw[valid])
            pitches.extend(float(v) for v in pitch[valid])
        output[fold] = fit_pose_fallback(yaws, pitches)
    return output


def attach_relative_pose(session: Session, fallback) -> None:
    """Replay the shared causal pose calibrator at native and 3 fps cadences."""
    positions = session.native_positions
    eval_face = session.native_face[positions]
    eval_yaw = session.native_yaw[positions]
    eval_pitch = session.native_pitch[positions]

    def run_stream(times, face, yaw, pitch):
        calibrator = CausalPoseCalibrator(fallback=fallback)
        n = len(times)
        rel_yaw = np.full(n, np.nan, dtype=np.float64)
        rel_pitch = np.full(n, np.nan, dtype=np.float64)
        ready = np.zeros(n, dtype=np.float64)
        progress = np.zeros(n, dtype=np.float64)
        yc = np.full(n, np.nan, dtype=np.float64)
        pc = np.full(n, np.nan, dtype=np.float64)
        ys = np.full(n, np.nan, dtype=np.float64)
        ps = np.full(n, np.nan, dtype=np.float64)
        for index in range(n):
            face_flag = bool(int(face[index]))
            yaw_value = float(yaw[index])
            pitch_value = float(pitch[index])
            calibrator.update(float(times[index]), face_flag, yaw_value, pitch_value)
            state = calibrator.snapshot(float(times[index]))
            center_yaw = state["yaw_center"]
            center_pitch = state["pitch_center"]
            ready[index] = float(state["calibration_ready"])
            progress[index] = float(state["calibration_progress"])
            if center_yaw is not None:
                yc[index] = float(center_yaw)
            if center_pitch is not None:
                pc[index] = float(center_pitch)
            if state["yaw_scale"] is not None:
                ys[index] = float(state["yaw_scale"])
            if state["pitch_scale"] is not None:
                ps[index] = float(state["pitch_scale"])
            if (
                face_flag
                and math.isfinite(yaw_value)
                and math.isfinite(pitch_value)
                and center_yaw is not None
                and center_pitch is not None
            ):
                rel_yaw[index] = yaw_value - float(center_yaw)
                rel_pitch[index] = pitch_value - float(center_pitch)
        return rel_yaw, rel_pitch, ready, progress, yc, pc, ys, ps

    native = run_stream(
        session.native_times, session.native_face,
        session.native_yaw, session.native_pitch,
    )
    session.native_yaw_rel = native[0]
    session.native_pitch_rel = native[1]
    sampled = run_stream(session.times, eval_face, eval_yaw, eval_pitch)
    session.eval_yaw_rel = sampled[0]
    session.eval_pitch_rel = sampled[1]
    session.calibration_ready = sampled[2]
    session.calibration_progress = sampled[3]
    session.yaw_center = sampled[4]
    session.pitch_center = sampled[5]
    session.yaw_scale = sampled[6]
    session.pitch_scale = sampled[7]


# ---------------------------------------------------------------------------
# Rule replay
# ---------------------------------------------------------------------------

def simulate_distraction(times: Sequence[float], face_found: Sequence[int],
                         yaw: Sequence[float], pitch: Sequence[float],
                         yaw_threshold: float, pitch_threshold: float,
                         duration: float, grace_frames: int,
                         hold_s: float = 0.0) -> np.ndarray:
    n = len(times)
    distracted = np.zeros(n, dtype=bool)
    no_face = np.zeros(n, dtype=bool)
    start = None
    consecutive_non = 0
    face_lost_start = None
    triggered = False
    last_high_time = None
    hold_s = max(0.0, float(hold_s))
    for index in range(n):
        time_s = float(times[index])
        pose_distracted = False
        if face_found[index]:
            face_lost_start = None
            yaw_value = float(yaw[index])
            pitch_value = float(pitch[index])
            pose_ok = not (math.isnan(yaw_value) or math.isnan(pitch_value))
            high = bool(
                pose_ok and (abs(yaw_value) > yaw_threshold
                             or abs(pitch_value) > pitch_threshold)
            )
            if high:
                consecutive_non = 0
                last_high_time = time_s
                if start is None:
                    start = time_s
                pose_distracted = (time_s - start) > duration
                if pose_distracted:
                    triggered = True
            else:
                consecutive_non += 1
                if consecutive_non >= grace_frames:
                    start = None
                    pose_distracted = False
                elif start is not None:
                    pose_distracted = (time_s - start) > duration
                    if pose_distracted:
                        triggered = True
                if (
                    hold_s > 0.0
                    and triggered
                    and last_high_time is not None
                    and (time_s - last_high_time) <= hold_s
                ):
                    pose_distracted = True
                if (
                    start is None
                    and (
                        hold_s <= 0.0
                        or last_high_time is None
                        or (time_s - last_high_time) > hold_s
                    )
                ):
                    triggered = False
        else:
            if face_lost_start is None:
                face_lost_start = time_s
            else:
                no_face[index] = (time_s - face_lost_start) > duration
            start = None
            consecutive_non = grace_frames
            pose_distracted = False
            triggered = False
            last_high_time = None
        distracted[index] = pose_distracted
    return distracted | no_face


def predict(session: Session, params: tuple[float, ...],
            mode: str, *, relative: bool = False,
            hold_s: float | None = None) -> np.ndarray:
    if hold_s is None:
        hold_s = float(params[3]) if len(params) > 3 else 0.0
    yaw_threshold, pitch_threshold, duration = (
        float(params[0]), float(params[1]), float(params[2])
    )
    if relative:
        if mode == "native":
            if session.native_times is None or session.native_yaw_rel is None:
                raise RuntimeError("relative native signals not attached")
            states = simulate_distraction(
                session.native_times, session.native_face,
                session.native_yaw_rel, session.native_pitch_rel,
                yaw_threshold, pitch_threshold, duration, DEFAULT_GRACE,
                hold_s=hold_s,
            )
            return states[session.native_positions]
        if session.eval_yaw_rel is None:
            raise RuntimeError("relative 3 fps signals not attached")
        states = simulate_distraction(
            session.times,
            face_found=session.native_face[session.native_positions],
            yaw=session.eval_yaw_rel,
            pitch=session.eval_pitch_rel,
            yaw_threshold=yaw_threshold, pitch_threshold=pitch_threshold,
            duration=duration,
            grace_frames=max(1, int(round(DEFAULT_GRACE * SAMPLE_FPS / NATIVE_FPS))),
            hold_s=hold_s,
        )
        return states
    if mode == "native":
        if session.native_times is None:
            raise RuntimeError("native signals not attached")
        states = simulate_distraction(
            session.native_times, session.native_face,
            session.native_yaw, session.native_pitch,
            yaw_threshold, pitch_threshold, duration, DEFAULT_GRACE,
            hold_s=hold_s,
        )
        return states[session.native_positions]
    states = simulate_distraction(
        session.times,
        face_found=session.native_face[session.native_positions],
        yaw=session.native_yaw[session.native_positions],
        pitch=session.native_pitch[session.native_positions],
        yaw_threshold=yaw_threshold, pitch_threshold=pitch_threshold,
        duration=duration,
        grace_frames=max(1, int(round(DEFAULT_GRACE * SAMPLE_FPS / NATIVE_FPS))),
        hold_s=hold_s,
    )
    return states


def sampled_session(session: Session) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Yaw, pitch and face-presence sampled at the 3 fps evaluation rows."""
    if session.native_yaw is None:
        raise RuntimeError("native signals not attached")
    positions = session.native_positions
    return (session.native_yaw[positions], session.native_pitch[positions],
            session.native_face[positions])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def frame_metrics(truth: np.ndarray, prediction: np.ndarray,
                  scorable: np.ndarray, unobservable: np.ndarray,
                  visible: np.ndarray | None = None) -> dict:
    keep = scored_frame(scorable, unobservable)
    if visible is not None:
        keep = keep & np.asarray(visible, dtype=bool)
    y = truth[keep].astype(np.int64)
    p = prediction[keep].astype(np.int64)
    tp = int(np.sum((y == 1) & (p == 1)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    tn = int(np.sum((y == 0) & (p == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    alert_precision = tn / (tn + fn) if (tn + fn) else 0.0
    alert_recall = tn / (tn + fp) if (tn + fp) else 0.0
    alert_f1 = (2 * alert_precision * alert_recall
                / (alert_precision + alert_recall)
                if (alert_precision + alert_recall) else 0.0)
    return {
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "accuracy": (tp + tn) / max(len(y), 1),
        "macro_f1": (f1 + alert_f1) / 2.0,
        "precision": precision,
        "recall": recall,
        "fpr": fp / max(fp + tn, 1),
        "alert_precision": alert_precision,
        "alert_recall": alert_recall,
    }


def scoped_event_metrics(rows: Sequence[dict], prediction: np.ndarray,
                         scorable: dict[tuple[str, int], tuple[int, int]],
                         strict: bool | None = None) -> dict:
    """Same event rule as ``distraction_observable_eval.scoped_event_metrics``."""
    if strict is None:
        strict = not mixed_events_count()
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["session"]].append(index)

    events = events_total = detected = within = coverage = 0
    episodes = false_alarms = 0
    lags: list[float] = []
    alert_seconds = 0.0
    for indices in groups.values():
        indices.sort(key=lambda i: int(rows[i]["frame_index"]))
        times = np.asarray([float(rows[i]["timestamp"]) for i in indices])
        truth = np.asarray([int(rows[i]["y_distracted"]) == 1 for i in indices])
        values = [
            scorable.get((rows[i]["session"], int(rows[i]["frame_index"])), (1, 0))
            for i in indices
        ]
        mask = np.asarray([value[0] for value in values], dtype=bool)
        unobservable = np.asarray([value[1] for value in values], dtype=bool)
        pred = np.asarray(event_mask(prediction[indices], "distracted"), dtype=bool)
        alert_seconds += float((~truth).sum()) / SAMPLE_FPS

        for start, end in runs(truth):
            if times[end] - times[start] < MIN_EVENT_SECONDS:
                continue
            events_total += 1
            if not mask[start:end + 1].any():
                continue
            if strict and unobservable[start:end + 1].any():
                continue
            events += 1
            inside = pred[start:end + 1]
            if inside.any():
                detected += 1
                first = start + int(np.argmax(inside))
                lags.append(float(times[first] - times[start]))
                if times[first] <= times[start] + 1.0:
                    within += 1
                if inside.mean() >= 0.5:
                    coverage += 1

        for start, end in runs(~truth):
            if times[end] - times[start] < MIN_EVENT_SECONDS:
                continue
            episodes += 1
            false_alarms += int(pred[start:end + 1].any())

    return {
        "scoped_events": events,
        "scoped_events_total": events_total,
        "detected": detected,
        "event_recall": detected / max(events, 1),
        "event_within_1s": within / max(events, 1),
        "event_coverage_50": coverage / max(events, 1),
        "alert_episodes": episodes,
        "false_alarms": false_alarms,
        "event_false_alarm_rate": false_alarms / max(episodes, 1),
        "event_false_alarms_per_min": (
            false_alarms / max(alert_seconds / 60.0, 1e-9)
        ),
        "alert_seconds": alert_seconds,
        "median_lag": float(np.median(lags)) if lags else float("nan"),
    }


def combined_metrics(sessions: Sequence[Session],
                     predictions: Sequence[np.ndarray]) -> tuple[dict, dict]:
    truth = np.concatenate([session.truth for session in sessions])
    scorable = np.concatenate([session.scorable for session in sessions])
    unobservable = np.concatenate([session.unobservable for session in sessions])
    prediction = np.concatenate(predictions)
    rows = [row for session in sessions for row in session.rows]
    scorable_lookup = {
        (row["session"], int(row["frame_index"])): (
            int(row["m_scorable"]), int(row["y_unobservable"]))
        for row in rows
    }
    frame = frame_metrics(truth, prediction, scorable, unobservable)
    event = scoped_event_metrics(rows, prediction, scorable_lookup)
    return frame, event


# ---------------------------------------------------------------------------
# Fold evaluation
# ---------------------------------------------------------------------------

@dataclass
class ModelStore:
    name: str
    fold_frame: dict[int, dict] = field(default_factory=dict)
    fold_event: dict[int, dict] = field(default_factory=dict)
    driver_frame: dict[str, dict] = field(default_factory=dict)
    driver_sessions: Counter = field(default_factory=Counter)
    session_predictions: dict = field(default_factory=dict)
    predictions: list[dict] = field(default_factory=list)


def candidate_metrics(inner: Sequence[Session], params: tuple[float, float, float],
                      mode: str, relative: bool = False) -> tuple[dict, dict]:
    predictions = [
        predict(session, params, mode, relative=relative) for session in inner
    ]
    return combined_metrics(inner, predictions)


@selection_scoring()
def search_thresholds(inner: Sequence[Session], mode: str,
                      relative: bool = False) -> dict:
    candidates = [(yaw, pitch, duration)
                  for yaw in YAW_GRID for pitch in PITCH_GRID
                  for duration in DURATION_GRID]
    evaluated = []
    for index, params in enumerate(candidates, start=1):
        frame, event = candidate_metrics(inner, params, mode, relative=relative)
        evaluated.append({
            "params": params,
            "frame": frame,
            "event": event,
        })
        if index % 50 == 0 or index == len(candidates):
            best = max(
                evaluated,
                key=lambda item: (
                    item["event"]["event_false_alarm_rate"] <= EVENT_FA_BUDGET,
                    item["event"]["event_recall"],
                    item["frame"]["macro_f1"],
                ),
            )
            print(f"    {index}/{len(candidates)} | best event recall "
                  f"{best['event']['event_recall']:.3f} "
                  f"FA {best['event']['event_false_alarm_rate']:.3f} | "
                  f"frame macro-F1 {best['frame']['macro_f1']:.3f}",
                  flush=True)

    feasible = [item for item in evaluated
                if item["event"]["event_false_alarm_rate"] <= EVENT_FA_BUDGET]
    detecting = [item for item in feasible
                 if item["event"]["event_recall"] > 0.0]
    if detecting:
        event_best = max(
            detecting,
            key=lambda item: (item["event"]["event_recall"],
                              item["frame"]["macro_f1"],
                              -item["event"]["event_false_alarm_rate"]),
        )
        fallback = False
    else:
        # No candidate both detects an event and respects the FA budget.
        # Fall back to the frame-optimal candidate and flag it.
        event_best = max(
            evaluated,
            key=lambda item: (item["frame"]["macro_f1"],
                              item["event"]["event_recall"]),
        )
        fallback = True
    frame_best = max(
        evaluated,
        key=lambda item: (item["frame"]["macro_f1"],
                          item["event"]["event_recall"]),
    )
    return {
        "event_fa30": {**event_best, "fallback": fallback},
        "frame_f1": {**frame_best, "fallback": False},
        "candidates": len(candidates),
        "relative": bool(relative),
    }


def evaluate_fold(fold: int, test_sessions: Sequence[Session],
                  per_fold_selections: dict, global_selections: dict,
                  stores: dict[str, ModelStore], mode: str,
                  *, relative_selections: dict | None = None,
                  relative_global_selections: dict | None = None) -> None:
    rows = [row for session in test_sessions for row in session.rows]
    truth = np.concatenate([session.truth for session in test_sessions])
    scorable = np.concatenate([session.scorable for session in test_sessions])
    unobservable = np.concatenate([session.unobservable for session in test_sessions])
    scorable_lookup = {
        (row["session"], int(row["frame_index"])): (
            int(row["m_scorable"]), int(row["y_unobservable"]))
        for row in rows
    }

    for name in MODELS:
        store = stores[name]
        if name == "always_distracted":
            prediction = np.ones(len(rows), dtype=bool)
        elif name == "rule_default":
            prediction = np.concatenate([
                predict(session, (DEFAULT_YAW, DEFAULT_PITCH, DEFAULT_DURATION),
                        mode)
                for session in test_sessions
            ])
        elif name == TEMPORAL_MODEL:
            params = load_temporal_params()
            prediction = np.concatenate([
                predict(session, params, mode) for session in test_sessions
            ])
        else:
            key = "event_fa30" if name.endswith("event_fa30") else "frame_f1"
            relative = name in RELATIVE_MODELS
            if relative:
                source = (
                    relative_global_selections
                    if name.startswith("rule_relative_global_")
                    else relative_selections
                )
                if source is None:
                    raise RuntimeError(f"missing relative selections for {name}")
                params = source[key]["params"]
            elif name.startswith("rule_global_"):
                params = global_selections[key]["params"]
            else:
                params = per_fold_selections[key]["params"]
            prediction = np.concatenate([
                predict(session, params, mode, relative=relative)
                for session in test_sessions
            ])
        store.fold_frame[fold] = frame_metrics(
            truth, prediction, scorable, unobservable)
        store.fold_event[fold] = scoped_event_metrics(
            rows, prediction, scorable_lookup)

        offset = 0
        for session in test_sessions:
            part = prediction[offset:offset + len(session.rows)]
            offset += len(session.rows)
            if name != "always_distracted":
                for local_index, (row, state) in enumerate(
                    zip(session.rows, part)
                ):
                    store.predictions.append({
                        "mode": mode,
                        "model": name,
                        "fold": fold,
                        "driver": session.driver,
                        "session": session.key,
                        "frame_index": row["frame_index"],
                        "timestamp": row["timestamp"],
                        "y_distracted": row["y_distracted"],
                        "m_scorable": row["m_scorable"],
                        "y_unobservable": row["y_unobservable"],
                        "state_pred": int(state),
                        "visible": int(session.eval_visibility[local_index]),
                        "yaw_rel": (
                            round(float(session.eval_yaw_rel[local_index]), 3)
                            if session.eval_yaw_rel is not None
                            and math.isfinite(float(session.eval_yaw_rel[local_index]))
                            else None
                        ),
                        "pitch_rel": (
                            round(float(session.eval_pitch_rel[local_index]), 3)
                            if session.eval_pitch_rel is not None
                            and math.isfinite(float(session.eval_pitch_rel[local_index]))
                            else None
                        ),
                        "yaw_center": (
                            round(float(session.yaw_center[local_index]), 3)
                            if session.yaw_center is not None
                            and math.isfinite(float(session.yaw_center[local_index]))
                            else None
                        ),
                        "pitch_center": (
                            round(float(session.pitch_center[local_index]), 3)
                            if session.pitch_center is not None
                            and math.isfinite(float(session.pitch_center[local_index]))
                            else None
                        ),
                        "yaw_scale": (
                            round(float(session.yaw_scale[local_index]), 3)
                            if session.yaw_scale is not None
                            and math.isfinite(float(session.yaw_scale[local_index]))
                            else None
                        ),
                        "pitch_scale": (
                            round(float(session.pitch_scale[local_index]), 3)
                            if session.pitch_scale is not None
                            and math.isfinite(float(session.pitch_scale[local_index]))
                            else None
                        ),
                        "calibration_ready": (
                            int(float(session.calibration_ready[local_index]) >= 0.5)
                            if session.calibration_ready is not None else 0
                        ),
                        "calibration_progress": (
                            round(float(session.calibration_progress[local_index]), 4)
                            if session.calibration_progress is not None else 0.0
                        ),
                    })
            if session.driver not in store.driver_frame:
                store.driver_frame[session.driver] = {
                    "rows": [], "truth": [], "pred": [],
                    "scorable": [], "unobservable": [],
                }
            bucket = store.driver_frame[session.driver]
            bucket["rows"].extend(session.rows)
            bucket["truth"].append(session.truth)
            bucket["pred"].append(part)
            bucket["scorable"].append(session.scorable)
            bucket["unobservable"].append(session.unobservable)
            store.driver_sessions[session.driver] += 1

    for name in MODELS:
        store = stores[name]
        for driver, bucket in store.driver_frame.items():
            if bucket.get("computed"):
                continue
            store.driver_frame[driver]["metrics"] = frame_metrics(
                np.concatenate(bucket["truth"]),
                np.concatenate(bucket["pred"]),
                np.concatenate(bucket["scorable"]),
                np.concatenate(bucket["unobservable"]),
            )
            bucket["computed"] = True


def run_mode(mode: str, sessions: Sequence[Session], folds: dict,
             args: argparse.Namespace) -> dict:
    fold_ids = sorted(int(key) for key in folds["folds"])
    if args.only_folds:
        requested = {int(value) for value in args.only_folds.split(",")
                     if value.strip()}
        fold_ids = [fold for fold in fold_ids if fold in requested]
        if not fold_ids:
            raise SystemExit("no folds selected")

    stores = {name: ModelStore(name) for name in MODELS}
    details = []
    global_inner_drivers = sorted({
        driver for fold in fold_ids
        for driver in folds["folds"][str(fold)]["inner_val_drivers"]
    })
    global_inner_sessions = [session for session in sessions
                             if session.driver in global_inner_drivers]
    if not global_inner_sessions:
        raise SystemExit("no global inner sessions")
    print(f"\n=== {mode} global inner: {global_inner_drivers} ===", flush=True)
    global_selections = search_thresholds(global_inner_sessions, mode)
    global_selections_relative = search_thresholds(
        global_inner_sessions, mode, relative=True
    )
    for label, selected in (
        ("absolute", global_selections),
        ("relative", global_selections_relative),
    ):
        for key in ("event_fa30", "frame_f1"):
            selection = selected[key]
            yaw, pitch, duration = selection["params"]
            print(f"  global {label} {key}: yaw>{yaw:.0f} pitch>{pitch:.0f} "
                  f"duration>{duration:.2f}s | inner event recall "
                  f"{selection['event']['event_recall']:.3f} FA "
                  f"{selection['event']['event_false_alarm_rate']:.3f} | "
                  f"inner frame macro-F1 {selection['frame']['macro_f1']:.3f}"
                  + (" (fallback)" if selection.get("fallback") else ""),
                  flush=True)

    for fold in fold_ids:
        info = folds["folds"][str(fold)]
        test_drivers = list(info["test_drivers"])
        inner_drivers = list(info["inner_val_drivers"])
        test_sessions = [session for session in sessions
                         if session.driver in test_drivers]
        inner_sessions = [session for session in sessions
                          if session.driver in inner_drivers]
        if not test_sessions or not inner_sessions:
            raise SystemExit(f"fold {fold}: empty test or inner session set")
        if set(test_drivers) & set(inner_drivers):
            raise SystemExit(f"fold {fold}: test and inner overlap")
        print(f"\n=== {mode} fold {fold}: test={test_drivers} "
              f"inner={inner_drivers} ===", flush=True)
        selections = search_thresholds(inner_sessions, mode)
        selections_relative = search_thresholds(inner_sessions, mode, relative=True)
        event = selections["event_fa30"]
        frame = selections["frame_f1"]
        relative_event = selections_relative["event_fa30"]
        relative_frame = selections_relative["frame_f1"]
        print(f"  per-fold absolute event_fa30: yaw>{event['params'][0]:.0f} "
              f"pitch>{event['params'][1]:.0f} duration>{event['params'][2]:.2f}s "
              f"inner recall {event['event']['event_recall']:.3f} "
              f"FA {event['event']['event_false_alarm_rate']:.3f}"
              + (" (fallback)" if event["fallback"] else ""), flush=True)
        print(f"  per-fold absolute frame_f1:   yaw>{frame['params'][0]:.0f} "
              f"pitch>{frame['params'][1]:.0f} duration>{frame['params'][2]:.2f}s "
              f"inner macro-F1 {frame['frame']['macro_f1']:.3f}", flush=True)
        print(f"  per-fold relative event_fa30: yaw>{relative_event['params'][0]:.0f} "
              f"pitch>{relative_event['params'][1]:.0f} "
              f"duration>{relative_event['params'][2]:.2f}s "
              f"inner recall {relative_event['event']['event_recall']:.3f} "
              f"FA {relative_event['event']['event_false_alarm_rate']:.3f}"
              + (" (fallback)" if relative_event["fallback"] else ""),
              flush=True)
        print(f"  per-fold relative frame_f1:   yaw>{relative_frame['params'][0]:.0f} "
              f"pitch>{relative_frame['params'][1]:.0f} "
              f"duration>{relative_frame['params'][2]:.2f}s "
              f"inner macro-F1 {relative_frame['frame']['macro_f1']:.3f}",
              flush=True)
        absolute_selections = {
            "event_fa30": event,
            "frame_f1": frame,
        }
        relative_selections = {
            "event_fa30": relative_event,
            "frame_f1": relative_frame,
        }
        evaluate_fold(
            fold, test_sessions, absolute_selections, global_selections,
            stores, mode,
            relative_selections=relative_selections,
            relative_global_selections=global_selections_relative,
        )
        details.append({
            "fold": fold,
            "test_drivers": test_drivers,
            "inner_val_drivers": inner_drivers,
            "test_sessions": [session.key for session in test_sessions],
            "inner_sessions": [session.key for session in inner_sessions],
            "selections": absolute_selections,
            "selections_relative": relative_selections,
            "candidates": selections["candidates"],
            "candidates_relative": selections_relative["candidates"],
        })
    return {"mode": mode, "stores": stores, "details": details,
            "fold_ids": fold_ids, "global_selections": global_selections,
            "global_selections_relative": global_selections_relative,
            "global_inner_drivers": global_inner_drivers}


@selection_scoring()
def relative_rule_decision(result: dict) -> dict:
    """Inner-only acceptance check for the calibrated relative-pose rule.

    Keep the relative rule only if it improves inner event recall or event FA
    without violating the event FA budget, or reduces per-driver variance
    within the budget.  Outer rows are never consulted.
    """
    def candidate(selection: dict) -> dict:
        event = selection["event"]
        frame = selection["frame"]
        return {
            "event_recall": float(event["event_recall"]),
            "event_false_alarm_rate": float(event["event_false_alarm_rate"]),
            "frame_macro_f1": float(frame["macro_f1"]),
            "fallback": bool(selection.get("fallback", False)),
            "params": list(selection["params"]),
        }

    absolute = candidate(result["global_selections"]["event_fa30"])
    relative = candidate(result["global_selections_relative"]["event_fa30"])
    fa_budget = EVENT_FA_BUDGET
    feasible = relative["event_false_alarm_rate"] <= fa_budget + 1e-12
    improves_recall = relative["event_recall"] > absolute["event_recall"] + 1e-12
    improves_fa = relative["event_false_alarm_rate"] < (
        absolute["event_false_alarm_rate"] - 1e-12
    )
    improves_f1 = relative["frame_macro_f1"] > absolute["frame_macro_f1"] + 1e-12
    # Per-driver variance across folds for the matched global selection.
    rel_fold_values = []
    abs_fold_values = []
    for detail in result["details"]:
        for key, bucket, destination in (
            ("selections", abs_fold_values, "absolute_perfold"),
            ("selections_relative", rel_fold_values, "relative_perfold"),
        ):
            if key == "selections":
                destination = "absolute_perfold"
            selection = detail[key]["event_fa30"]
            bucket.append((
                float(selection["event"]["event_recall"]),
                float(selection["event"]["event_false_alarm_rate"]),
            ))
    def sample_sd(values):
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        return float(np.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)))
    abs_recall_sd = sample_sd([v[0] for v in abs_fold_values])
    rel_recall_sd = sample_sd([v[0] for v in rel_fold_values])
    abs_fa_sd = sample_sd([v[1] for v in abs_fold_values])
    rel_fa_sd = sample_sd([v[1] for v in rel_fold_values])
    reduces_variance = (
        rel_recall_sd < abs_recall_sd - 1e-12
        or rel_fa_sd < abs_fa_sd - 1e-12
    ) and feasible
    kept = bool(feasible and (improves_recall or improves_fa or reduces_variance))
    return {
        "mode": result["mode"],
        "absolute_global": absolute,
        "relative_global": relative,
        "fa_budget": fa_budget,
        "feasible": bool(feasible),
        "improves_event_recall": bool(improves_recall),
        "improves_event_fa": bool(improves_fa),
        "improves_frame_macro_f1": bool(improves_f1),
        "reduces_per_driver_variance": bool(reduces_variance),
        "absolute_perfold_recall_sd": abs_recall_sd,
        "relative_perfold_recall_sd": rel_recall_sd,
        "absolute_perfold_fa_sd": abs_fa_sd,
        "relative_perfold_fa_sd": rel_fa_sd,
        "keep_relative": kept,
        "interpretation": (
            "Keep relative-pose rule on inner criteria"
            if kept else
            "Keep absolute rule; relative-pose rule is diagnostic only"
        ),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def summarise(results: Sequence[dict]) -> tuple[list[dict], list[dict],
                                                list[dict], list[dict]]:
    per_fold_rows = []
    per_driver_rows = []
    summary_rows = []
    event_rows = []
    for result in results:
        mode = result["mode"]
        fold_ids = result["fold_ids"]
        for name in MODELS:
            store = result["stores"][name]
            fold_frame = {fold: store.fold_frame[fold] for fold in fold_ids}
            for fold in fold_ids:
                detail = next(item for item in result["details"]
                              if item["fold"] == fold)
                per_fold_rows.append({
                    "mode": mode, "model": name, "fold": fold,
                    "n_sessions": len(detail["test_sessions"]),
                    **fold_frame[fold],
                })
                event_rows.append({
                    "mode": mode, "model": name, "fold": fold,
                    "n_sessions": len(detail["test_sessions"]),
                    **store.fold_event[fold],
                })
            for metric in FRAME_KEYS:
                mean, sd, n = mean_sd(value[metric]
                                      for value in fold_frame.values())
                summary_rows.append({
                    "mode": mode, "model": name, "scope": "per_fold",
                    "metric": metric, "mean": mean, "sd": sd, "n": n,
                })
            for metric in EVENT_KEYS:
                mean, sd, n = mean_sd(store.fold_event[fold][metric]
                                      for fold in fold_ids)
                summary_rows.append({
                    "mode": mode, "model": name, "scope": "per_fold",
                    "metric": metric, "mean": mean, "sd": sd, "n": n,
                })

            driver_metrics = {
                driver: bucket["metrics"]
                for driver, bucket in store.driver_frame.items()
                if "metrics" in bucket
            }
            for driver, metrics in sorted(driver_metrics.items()):
                per_driver_rows.append({
                    "mode": mode, "model": name, "driver": driver,
                    "fold": driver_fold(driver, result),
                    "n_sessions": store.driver_sessions[driver],
                    **metrics,
                })
            for metric in FRAME_KEYS:
                mean, sd, n = mean_sd(values[metric]
                                      for values in driver_metrics.values())
                summary_rows.append({
                    "mode": mode, "model": name, "scope": "per_driver",
                    "metric": metric, "mean": mean, "sd": sd, "n": n,
                })

            pooled = pooled_store(result, name, fold_ids)
            for metric in FRAME_KEYS:
                summary_rows.append({
                    "mode": mode, "model": name, "scope": "pooled",
                    "metric": metric, "mean": pooled["frame"][metric],
                    "sd": "", "n": 1,
                })
            for metric in EVENT_KEYS:
                summary_rows.append({
                    "mode": mode, "model": name, "scope": "pooled",
                    "metric": metric,
                    "mean": pooled["event"][metric], "sd": "", "n": 1,
                })
    return per_fold_rows, per_driver_rows, summary_rows, event_rows


def driver_fold(driver: str, result: dict) -> int:
    for detail in result["details"]:
        if driver in detail["test_drivers"]:
            return detail["fold"]
    return 0


def pooled_store(result: dict, name: str, fold_ids: Sequence[int]) -> dict:
    sessions = result["sessions"]
    predictions = result["stores"][name].session_predictions
    selected = [session for session in sessions if session.fold in fold_ids]
    frame, event = combined_metrics(
        selected,
        [predictions[(name, session.key)] for session in selected],
    )
    return {"frame": frame, "event": event}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--modes", default="native,3fps")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--folds", type=Path, default=FOLDS_PATH)
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    parser.add_argument("--aux", type=Path, default=AUX_PATH)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--predictions-dir", type=Path, default=PREDICTIONS_DIR)
    parser.add_argument("--temp-root", type=Path, default=TEMP_ROOT)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--only-folds", default="")
    parser.add_argument("--no-extract", action="store_true")
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--extract-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    modes = [value.strip() for value in args.modes.split(",") if value.strip()]
    if any(mode not in MODES for mode in modes):
        raise SystemExit(f"unknown modes: {modes} (choose from {MODES})")

    folds = load_folds(args.folds)
    sessions = build_sessions(args.manifest, args.catalog, args.aux,
                              folds, args.cache_dir)
    drivers = sorted({session.driver for session in sessions})
    print(f"distraction sessions: {len(sessions)} | drivers: {len(drivers)} | "
          f"rows: {sum(len(session.rows) for session in sessions)}")
    expected_drivers = sorted(set(folds["drivers"]))
    if drivers != expected_drivers:
        raise SystemExit(f"drivers {drivers} do not match the fold file "
                         f"{expected_drivers}")

    # Validate the scoped event denominator against the CNN's 813 / 307.
    total = scoped = 0
    for session in sessions:
        truth = session.truth.astype(bool)
        for start, end in runs(truth):
            if session.times[end] - session.times[start] < MIN_EVENT_SECONDS:
                continue
            total += 1
            if session.scorable[start:end + 1].any() and not (
                    session.unobservable[start:end + 1].any()):
                scoped += 1
    print(f"event denominator: {total} total | {scoped} scoped (strict)")
    if total != 813 or scoped != 307:
        raise SystemExit("scoped event denominator does not match the CNN "
                         "(expected 813 / 307)")

    ensure_cache(sessions, args.temp_root, extract=not args.no_extract,
                 force=args.force_extract, jobs=max(1, args.jobs))
    if args.extract_only:
        print(f"native head-pose cache: {args.cache_dir}")
        return
    for session in sessions:
        attach_native(session)
    fold_fallbacks = compute_fold_fallbacks(sessions, folds)
    for session in sessions:
        attach_relative_pose(session, fold_fallbacks[session.fold])

    results = []
    for mode in modes:
        print(f"\n### mode: {mode}", flush=True)
        result = run_mode(mode, sessions, folds, args)
        result["sessions"] = sessions
        results.append(result)

    # The per-session predictions are produced inside evaluate_fold; cache the
    # deterministic prediction for each selected fold and model for pooling.
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            store = result["stores"][name]
            for detail in result["details"]:
                fold = detail["fold"]
                for session in result["sessions"]:
                    if session.fold != fold:
                        continue
                    if name == "always_distracted":
                        state = np.ones(len(session.rows), dtype=bool)
                    elif name == "rule_default":
                        state = predict(session, (DEFAULT_YAW, DEFAULT_PITCH,
                                                  DEFAULT_DURATION), mode)
                    elif name == TEMPORAL_MODEL:
                        state = predict(session, load_temporal_params(), mode)
                    else:
                        key = ("event_fa30" if name.endswith("event_fa30")
                               else "frame_f1")
                        relative = name in RELATIVE_MODELS
                        if relative:
                            if name.startswith("rule_relative_global_"):
                                selected = result["global_selections_relative"][key]
                            else:
                                selected = detail["selections_relative"][key]
                            state = predict(session, selected["params"], mode,
                                            relative=True)
                        elif name.startswith("rule_global_"):
                            state = predict(session, result["global_selections"][
                                key]["params"], mode)
                        else:
                            state = predict(session, detail["selections"][
                                key]["params"], mode)
                    store.session_predictions[(name, session.key)] = state

    per_fold_rows, per_driver_rows, summary_rows, event_rows = summarise(results)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "per_fold.csv", per_fold_rows)
    write_csv(args.out_dir / "per_driver.csv", per_driver_rows)
    write_csv(args.out_dir / "summary.csv", summary_rows,
              ["mode", "model", "scope", "metric", "mean", "sd", "n"])
    write_csv(args.out_dir / "events_per_fold.csv", event_rows)
    decisions = {
        result["mode"]: relative_rule_decision(result) for result in results
    }
    thresholds = {
        "protocol": {
            "folds": str(args.folds),
            "manifest": str(args.manifest),
            "aux": str(args.aux),
            "event_fa_budget": EVENT_FA_BUDGET,
            "sample_fps": SAMPLE_FPS,
            "min_event_seconds": MIN_EVENT_SECONDS,
            "min_pred_frames": ALARM_SAMPLES["distracted"],
            "grid": {"yaw": YAW_GRID, "pitch": PITCH_GRID,
                     "duration": DURATION_GRID,
                     "grace_native_frames": DEFAULT_GRACE,
                     "relative_calibration": {
                         "warmup_s": 10.0, "min_samples": 30,
                         "scale_floor_deg": 2.5,
                     }},
            "modes": modes,
            "relative_rule_decision": decisions,
        },
        "results": [
            {"mode": result["mode"],
             "global_inner_drivers": result["global_inner_drivers"],
             "global": result["global_selections"],
             "global_relative": result["global_selections_relative"],
             "relative_rule_decision": decisions[result["mode"]],
             "folds": result["details"]}
            for result in results
        ],
    }
    existing_thresholds = args.out_dir / "thresholds.json"
    if existing_thresholds.is_file():
        try:
            previous = json.loads(
                existing_thresholds.read_text(encoding="utf-8")
            )
            if "temporal_fix" in previous:
                thresholds["temporal_fix"] = previous["temporal_fix"]
        except (OSError, ValueError):
            pass
    (args.out_dir / "thresholds.json").write_text(
        json.dumps(jsonable(thresholds), indent=2), encoding="utf-8")
    (args.out_dir / "relative_rule_decision.json").write_text(
        json.dumps(jsonable(decisions), indent=2), encoding="utf-8")

    # Full vs visible-only score for every reported model (pooled out-of-fold).
    import dual_metrics
    dual_rows = []
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            selected = [s for s in sessions if s.fold in result["fold_ids"]]
            rows_all = [row for s in selected for row in s.rows]
            preds_all = np.concatenate([
                result["stores"][name].session_predictions[(name, s.key)]
                for s in selected
            ]) if selected else np.asarray([], dtype=bool)
            visibility = np.concatenate([
                s.eval_visibility for s in selected
            ]) if selected else np.asarray([], dtype=bool)
            metrics = dual_metrics.distraction_dual_metrics(
                rows_all, preds_all, None, visibility=visibility
            )
            dual_rows.append({
                "mode": mode, "model": name, "system": LABELS.get(name, name),
                **metrics,
            })
    write_csv(args.out_dir / "dual_metrics.csv", dual_rows)

    predictions = [row for result in results for name in MODELS
                   if name != "always_distracted"
                   for row in result["stores"][name].predictions]
    if predictions:
        args.predictions_dir.mkdir(parents=True, exist_ok=True)
        write_csv(args.predictions_dir / "predictions.csv", predictions,
                  ["mode", "model", "fold", "driver", "session", "frame_index",
                   "timestamp", "y_distracted", "m_scorable", "y_unobservable",
                   "state_pred", "visible", "yaw_rel", "pitch_rel",
                   "yaw_center", "pitch_center", "yaw_scale", "pitch_scale",
                   "calibration_ready", "calibration_progress"])

    lines = markdown_report(results, summary_rows, event_rows, per_driver_rows,
                            args, decisions, dual_rows).splitlines()
    # Event-type failure analysis by DMD annotation type (logged separately).
    try:
        from rule_distraction_error_analysis import (
            format_summary_section,
            write_error_analysis,
        )
        error_result = write_error_analysis(
            args.predictions_dir / "predictions.csv", args.out_dir
        )
        lines += ["", *format_summary_section(error_result)]
    except Exception as error:  # pragma: no cover - diagnostic logging only
        lines += ["", f"Error-type failure analysis failed: {error}"]
        print(f"WARNING: error-type analysis failed: {error}")
    (args.out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nFrame level (per fold)")
    for result in results:
        mode = result["mode"]
        print(f"  {mode}:")
        for name in MODELS:
            accuracy = find(summary_rows, mode, name, "per_fold", "accuracy")
            macro = find(summary_rows, mode, name, "per_fold", "macro_f1")
            fpr = find(summary_rows, mode, name, "per_fold", "fpr")
            print(f"    {name:<18} accuracy {fmt_pair(*accuracy)} "
                  f"macro-F1 {fmt_pair(*macro)} FPR {fmt_pair(*fpr)}")
    print(f"\nWrote {args.out_dir}")
    print(f"Predictions: {args.predictions_dir / 'predictions.csv'}")


def _fmt(value: object, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    return f"{number:.{digits}f}" if math.isfinite(number) else "-"


def find(summary_rows: Sequence[dict], mode: str, model: str, scope: str,
         metric: str) -> tuple[float, float]:
    for row in summary_rows:
        if (row["mode"] == mode and row["model"] == model
                and row["scope"] == scope and row["metric"] == metric):
            return float(row["mean"]), float(row["sd"] or 0.0)
    return float("nan"), float("nan")


def markdown_report(results: Sequence[dict], summary_rows: Sequence[dict],
                    event_rows: Sequence[dict], driver_rows: Sequence[dict],
                    args: argparse.Namespace,
                    decisions: dict | None = None,
                    dual_rows: Sequence[dict] | None = None) -> str:
    lines = [
        "# Rule-based head-pose distraction: driver-level 5-fold CV",
        "",
        "Protocol: shared 14-driver, 5-fold split from "
        "`experiments/whole_frame_multilabel/folds.json`. The rule uses "
        "head-pose yaw/pitch with a sustained-duration rule and the no-face "
        "fallback, not EAR/MAR. The primary thresholds are selected on the "
        "pooled unique inner drivers across folds (the CNN distraction "
        "protocol); per-fold inner thresholds are a sensitivity analysis. "
        "Evaluation uses the same 3 fps manifest rows and "
        "the same camera-observable scope as the CNN distraction branch: "
        "813 total events, 307 scoped events.",
        "",
        "Primary operating point: maximise inner scoped event recall subject "
        "to inner event FA ≤ 0.30. A frame macro-F1 operating point is also "
        "reported. `native` runs the rule on the 29.76 fps stream and samples "
        "its state at the 3 fps rows; `3fps` replays it at 3 fps.",
        "",
        "## 1. Frame level, scoped rows (per-fold mean ± sample SD, n = 5)",
        "",
        "| Resolution | Model | Accuracy | Macro-F1 | FPR |",
        "|---|---|---:|---:|---:|",
    ]
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            values = [fmt_pair(*find(summary_rows, mode, name, "per_fold", metric))
                      for metric in ("accuracy", "macro_f1", "fpr")]
            lines.append(f"| {mode} | {LABELS[name]} | " + " | ".join(values) + " |")

    lines += [
        "",
        "## 2. Frame level, per driver (out-of-fold; mean ± sample SD, n = 14)",
        "",
        "| Resolution | Model | Accuracy | Macro-F1 | FPR |",
        "|---|---|---:|---:|---:|",
    ]
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            values = [fmt_pair(*find(summary_rows, mode, name, "per_driver",
                                     metric))
                      for metric in ("accuracy", "macro_f1", "fpr")]
            lines.append(f"| {mode} | {LABELS[name]} | " + " | ".join(values) + " |")

    lines += [
        "",
        "## 3. Event level, scoped (per-fold mean ± sample SD, n = 5)",
        "",
        "| Resolution | Model | Scoped events | Event recall | Within 1 s | Coverage ≥50% | FA rate | FA/min |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            values = [
                fmt_pair(*find(summary_rows, mode, name, "per_fold",
                               "scoped_events")),
                fmt_pair(*find(summary_rows, mode, name, "per_fold",
                               "event_recall")),
                fmt_pair(*find(summary_rows, mode, name, "per_fold",
                               "event_within_1s")),
                fmt_pair(*find(summary_rows, mode, name, "per_fold",
                               "event_coverage_50")),
                fmt_pair(*find(summary_rows, mode, name, "per_fold",
                               "event_false_alarm_rate")),
                fmt_pair(*find(summary_rows, mode, name, "per_fold",
                               "event_false_alarms_per_min")),
            ]
            lines.append(f"| {mode} | {LABELS[name]} | " + " | ".join(values) + " |")

    lines += [
        "",
        "## 4. Global inner thresholds (primary)",
        "",
        "| Resolution | Criterion | Yaw | Pitch | Duration | Inner event recall | Inner FA | Inner frame macro-F1 | Fallback |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for result in results:
        for key, label in (("event_fa30", "event FA ≤ 0.30"),
                           ("frame_f1", "frame macro-F1")):
            selection = result["global_selections"][key]
            yaw, pitch, duration = selection["params"]
            lines.append(
                f"| {result['mode']} | {label} | {yaw:.0f} | {pitch:.0f} | "
                f"{duration:.2f} | {selection['event']['event_recall']:.3f} | "
                f"{selection['event']['event_false_alarm_rate']:.3f} | "
                f"{selection['frame']['macro_f1']:.3f} | "
                f"{'yes' if selection.get('fallback') else 'no'} |"
            )

    lines += [
        "",
        "## 5. Per-fold inner thresholds (sensitivity)",
        "",
        "| Resolution | Fold | Test drivers | Criterion | Yaw | Pitch | Duration | Inner event recall | Inner FA | Inner frame macro-F1 | Fallback |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for result in results:
        for detail in result["details"]:
            for key, label in (("event_fa30", "event FA ≤ 0.30"),
                               ("frame_f1", "frame macro-F1")):
                selection = detail["selections"][key]
                yaw, pitch, duration = selection["params"]
                lines.append(
                    f"| {result['mode']} | {detail['fold']} | "
                    f"{', '.join(detail['test_drivers'])} | {label} | "
                    f"{yaw:.0f} | {pitch:.0f} | {duration:.2f} | "
                    f"{selection['event']['event_recall']:.3f} | "
                    f"{selection['event']['event_false_alarm_rate']:.3f} | "
                    f"{selection['frame']['macro_f1']:.3f} | "
                    f"{'yes' if selection.get('fallback') else 'no'} |"
                )

    lines += [
        "",
        "## 6. Pooled out-of-fold frame metrics",
        "",
        "| Resolution | Model | Accuracy | Macro-F1 | FPR |",
        "|---|---|---:|---:|---:|",
    ]
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            values = [f"{find(summary_rows, mode, name, 'pooled', metric)[0]:.3f}"
                      for metric in ("accuracy", "macro_f1", "fpr")]
            lines.append(f"| {mode} | {LABELS[name]} | " + " | ".join(values) + " |")

    lines += [
        "",
        "## 7. Pooled out-of-fold event metrics",
        "",
        "| Resolution | Model | Scoped events | Event recall | Within 1 s | Coverage ≥50% | FA rate | FA/min |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        mode = result["mode"]
        for name in MODELS:
            values = []
            for metric in ("scoped_events", "event_recall", "event_within_1s",
                           "event_coverage_50", "event_false_alarm_rate",
                           "event_false_alarms_per_min"):
                value = find(summary_rows, mode, name, "pooled", metric)[0]
                values.append(f"{value:.0f}" if metric == "scoped_events"
                              else f"{value:.3f}")
            lines.append(f"| {mode} | {LABELS[name]} | " + " | ".join(values) + " |")

    lines += [
        "",
        "## 8. Per-driver frame metrics, primary rule (global event FA ≤ 0.30)",
        "",
        "| Resolution | Driver | Fold | Rows | Accuracy | Macro-F1 | FPR |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    primary_driver_model = (
        TEMPORAL_MODEL if any(row["model"] == TEMPORAL_MODEL for row in driver_rows)
        else "rule_global_event_fa30"
    )
    for row in driver_rows:
        if row["model"] != primary_driver_model:
            continue
        lines.append(
            f"| {row['mode']} | {row['driver']} | {row['fold']} | "
            f"{row['rows']} | {row['accuracy']:.3f} | {row['macro_f1']:.3f} | "
            f"{row['fpr']:.3f} |"
        )

    if decisions:
        lines += [
            "",
            "## 8b. Absolute vs causal calibrated relative-pose rule (inner-only decision)",
            "",
            "The relative rule compares `|yaw - baseline_yaw|` and "
            "`|pitch - baseline_pitch|` against the same dwell thresholds using "
            "the shared causal per-session calibrator (warm-up 10 s / >=30 valid "
            "pose frames, robust median/MAD with 2.5 deg floor, expanding "
            "median during warm-up, frozen afterwards, slow quiet-frame drift, "
            "training-driver fallback before the first valid pose). Thresholds "
            "are selected on inner-validation drivers only; the outer folds "
            "are untouched by selection.",
            "",
            "| Resolution | Variant | Event recall (inner) | Event FA (inner) | Frame macro-F1 (inner) | Event FA budget | Keep relative | Per-fold recall SD abs/rel | Per-fold FA SD abs/rel |",
            "|---|---|---:|---:|---:|---:|---|---:|---:|",
        ]
        for mode, decision in decisions.items():
            for label, key in (("rule_absolute", "absolute_global"),
                               ("rule_relative_calibrated", "relative_global")):
                item = decision[key]
                lines.append(
                    f"| {mode} | {label} | {item['event_recall']:.3f} | "
                    f"{item['event_false_alarm_rate']:.3f} | "
                    f"{item['frame_macro_f1']:.3f} | "
                    f"{decision['fa_budget']:.2f} | "
                    f"{'yes' if decision['keep_relative'] else 'no'} | "
                    f"{decision['absolute_perfold_recall_sd']:.3f} / "
                    f"{decision['relative_perfold_recall_sd']:.3f} | "
                    f"{decision['absolute_perfold_fa_sd']:.3f} / "
                    f"{decision['relative_perfold_fa_sd']:.3f} |"
                )
            lines.append("")
            lines.append(f"**Decision ({mode}):** {decision['interpretation']}.")
    if dual_rows:
        lines += [
            "",
            "## 8c. Full vs visible-only score and missed-due-to-not-seen accounting (pooled)",
            "",
            "Visibility is `face_found and pose_valid` (finite yaw/pitch). "
            "The full score keeps the existing scoped denominator; the "
            "visible-only score drops no-face frames and excludes scoped events "
            "with zero visible frames. It is a secondary diagnostic.",
            "",
            "| Resolution | Model | Frames visible/total | Events visible/scoped | Unseen events | Unseen detected (full) | Missed due to not seen | Full recall | Visible recall | Delta | No-face fallback FAs |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in dual_rows:
            if row.get("model") == "always_distracted":
                continue
            lines.append(
                f"| {row['mode']} | {LABELS.get(row['model'], row['model'])} | "
                f"{row.get('frames_visible', 0)}/{row.get('frames_total', 0)} | "
                f"{row.get('events_with_visible_frames', 0)}/"
                f"{row.get('events_total_scoped', 0)} | "
                f"{row.get('events_unseen', 0)} | "
                f"{row.get('events_unseen_detected_full', 0)} | "
                f"{row.get('events_missed_due_to_not_seen', 0)} | "
                f"{_fmt(row.get('event_recall'))} | "
                f"{_fmt(row.get('visible_event_recall'))} | "
                f"{_fmt(row.get('full_vs_visible_recall_delta'))} | "
                f"{row.get('no_face_fallback_false_alarms', 0)} |"
            )

    lines += [
        "",
        "## Notes",
        "",
        "- The main rule-based distraction model (`rule_temporal_global_event_fa30`) "
        "is the inner-selected temporal-fixed absolute rule: yaw>40, pitch>25, "
        "dwell>0.25 s, hold=0.35 s (`temporal_rule_fix.json`). The original "
        "40/20/0.50 s absolute rule remains as a comparator. EAR/MAR are not "
        "used by the distraction head-pose rule; the no-face fallback is kept.",
        "- The observable scope excludes radio, texting (left/right), "
        "reach-side, reach-backseat and mixed events containing them. The "
        "denominator is 307/813 events, matching the CNN distraction table.",
        "- The primary global threshold is selected on pooled unique inner "
        "drivers, matching the CNN distraction branch. A driver can be inner "
        "in one fold and test in another, so the global protocol reuses that "
        "driver's labels for the threshold; the per-fold rows are the "
        "leakage-free sensitivity.",
        "- Inner validation is two drivers per fold, matching the CNN "
        "protocol; fold-to-fold spread is part of the result.",
        "- Event rule: alarm = 2 samples in a row at 3 fps, counted from the second; ground-truth "
        "event and alert episode ≥ 0.8 s.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
