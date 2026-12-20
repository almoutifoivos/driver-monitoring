"""Causal rule-stream and CNN score features for the reliability-gated hybrid.

The extractors in this module are pure Python and update one native frame or
one CNN sample at a time.  Every feature at time ``t`` is computed from the
current and strictly past input values only; the unit tests verify this by
replaying a cached session and comparing truncated replays.

``DrowsinessRuleFeatureExtractor`` and ``DistractionRuleFeatureExtractor``
produce the rule stream feature vectors ``x_rule[k]`` at the native frame
cadence.  Offline replay only asks for a feature snapshot at CNN sample rows
(``emit=True``) while all state is still updated on every native frame, so the
offline and live paths see the same rule math.
"""

from __future__ import annotations

import bisect
import math
from collections import deque
from dataclasses import dataclass
from typing import Mapping, Sequence

from .monitor import (
    DISTRACTION_GRACE_FRAMES,
    FPS_DEFAULT,
    GRACE_FRAMES,
    YAWN_GRACE_FRAMES,
    DistractionMonitor,
    DistractionThresholds,
    DrowsinessMonitor,
    DrowsinessThresholds,
)

NAN = float("nan")

# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def _finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _f(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return NAN


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return NAN
    middle = n // 2
    if n % 2:
        return float(ordered[middle])
    return 0.5 * (float(ordered[middle - 1]) + float(ordered[middle]))


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return NAN, NAN
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, math.sqrt(max(variance, 0.0))


def _robust_scale(values: Sequence[float], floor: float = 2.5) -> float:
    """MAD-based scale with a degree floor for a stability-bounded z-score."""
    if not values:
        return NAN
    centre = _median(values)
    mad = _median([abs(value - centre) for value in values])
    scale = 1.4826 * mad
    return max(float(scale), float(floor))


def _empirical_cdf(sorted_values: Sequence[float], value: float) -> float:
    if not sorted_values:
        return NAN
    return bisect.bisect_right(sorted_values, value) / float(len(sorted_values))


# ---------------------------------------------------------------------------
# Shared causal per-session pose calibration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoseCalibrationFallback:
    """Training-driver fallback statistics used before any valid pose frame."""

    yaw_center: float = 0.0
    pitch_center: float = 0.0
    yaw_scale: float = 2.5
    pitch_scale: float = 2.5
    abs_yaw: tuple[float, ...] = ()
    abs_pitch: tuple[float, ...] = ()


def fit_pose_fallback(
    yaw_values: Sequence[float],
    pitch_values: Sequence[float],
    *,
    scale_floor: float = 2.5,
) -> PoseCalibrationFallback:
    """Fit robust fallback neutral-pose statistics from training drivers only."""
    yaws: list[float] = []
    pitches: list[float] = []
    for yaw, pitch in zip(yaw_values, pitch_values):
        if _finite(yaw) and _finite(pitch):
            yaws.append(float(yaw))
            pitches.append(float(pitch))
    if not yaws:
        return PoseCalibrationFallback(yaw_scale=scale_floor, pitch_scale=scale_floor)
    return PoseCalibrationFallback(
        yaw_center=_median(yaws),
        pitch_center=_median(pitches),
        yaw_scale=_robust_scale(yaws, floor=scale_floor),
        pitch_scale=_robust_scale(pitches, floor=scale_floor),
        abs_yaw=tuple(sorted(abs(value) for value in yaws)),
        abs_pitch=tuple(sorted(abs(value) for value in pitches)),
    )


class CausalPoseCalibrator:
    """Strictly causal per-session neutral head-pose calibration.

    Warm-up collects the first ``warmup_s`` seconds (and at least
    ``min_samples`` valid pose frames) using only valid pose frames
    (``face_found and finite(yaw) and finite(pitch)``).  The neutral centre is
    the median yaw/pitch and the robust scale is
    ``max(1.4826 * MAD, scale_floor)``.  Before warm-up completes an expanding
    median/scale over valid frames seen so far is exposed (with optional
    training-driver fallback statistics when no valid frame exists yet).
    Missing-face frames never update the calibrator and never reset it.  After
    warm-up the centre/scale/distribution freeze, with an optional very slow
    quiet-frame drift update only when the pose stays within ``neutral_band_deg``.
    """

    def __init__(
        self,
        *,
        warmup_s: float = 10.0,
        min_samples: int = 30,
        scale_floor: float = 2.5,
        neutral_band_deg: float = 5.0,
        drift_rate: float = 1e-4,
        fallback: PoseCalibrationFallback | Mapping[str, object] | None = None,
    ) -> None:
        self.warmup_s = max(0.0, float(warmup_s))
        self.min_samples = max(1, int(min_samples))
        self.scale_floor = float(scale_floor)
        self.neutral_band_deg = float(neutral_band_deg)
        self.drift_rate = float(drift_rate)
        if isinstance(fallback, Mapping):
            fallback = PoseCalibrationFallback(
                yaw_center=float(fallback.get("yaw_center", 0.0)),
                pitch_center=float(fallback.get("pitch_center", 0.0)),
                yaw_scale=float(fallback.get("yaw_scale", self.scale_floor)),
                pitch_scale=float(fallback.get("pitch_scale", self.scale_floor)),
                abs_yaw=tuple(float(v) for v in fallback.get("abs_yaw", ())),
                abs_pitch=tuple(float(v) for v in fallback.get("abs_pitch", ())),
            )
        self.fallback = fallback
        self._start: float | None = None
        self._yaw_vals: list[float] = []
        self._pitch_vals: list[float] = []
        self._baseline_yaw: float | None = None
        self._baseline_pitch: float | None = None
        self._yaw_scale: float | None = None
        self._pitch_scale: float | None = None
        self._warmup_abs_yaw: list[float] = []
        self._warmup_abs_pitch: list[float] = []
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def start_time(self) -> float | None:
        return self._start

    @property
    def sample_count(self) -> int:
        return len(self._yaw_vals)

    def update(self, time_s: float, face_found: bool, yaw: float, pitch: float) -> bool:
        """Update calibration state; returns True when the frame is valid pose."""
        time_s = float(time_s)
        face_found = bool(face_found)
        yaw = _f(yaw)
        pitch = _f(pitch)
        pose_ok = face_found and _finite(yaw) and _finite(pitch)
        if not pose_ok:
            return False
        if not self._ready:
            if self._start is None:
                self._start = time_s
            self._yaw_vals.append(yaw)
            self._pitch_vals.append(pitch)
            elapsed = time_s - self._start
            if (
                elapsed >= self.warmup_s
                and len(self._yaw_vals) >= self.min_samples
            ):
                self._baseline_yaw = _median(self._yaw_vals)
                self._baseline_pitch = _median(self._pitch_vals)
                self._yaw_scale = _robust_scale(
                    self._yaw_vals, floor=self.scale_floor
                )
                self._pitch_scale = _robust_scale(
                    self._pitch_vals, floor=self.scale_floor
                )
                self._warmup_abs_yaw = sorted(abs(v) for v in self._yaw_vals)
                self._warmup_abs_pitch = sorted(abs(v) for v in self._pitch_vals)
                self._ready = True
                self._yaw_vals = []
                self._pitch_vals = []
            return True
        # Post-warm-up very slow quiet-frame drift only within the neutral band.
        if abs(yaw - self._baseline_yaw) <= self.neutral_band_deg:
            self._baseline_yaw += self.drift_rate * (yaw - self._baseline_yaw)
        if abs(pitch - self._baseline_pitch) <= self.neutral_band_deg:
            self._baseline_pitch += self.drift_rate * (pitch - self._baseline_pitch)
        return True

    def snapshot(self, time_s: float) -> dict[str, float | bool | None]:
        """Current (frozen or expanding) calibration state."""
        time_s = float(time_s)
        if self._ready:
            center_yaw = self._baseline_yaw
            center_pitch = self._baseline_pitch
            yaw_scale = self._yaw_scale
            pitch_scale = self._pitch_scale
            warmup_abs_yaw = self._warmup_abs_yaw
            warmup_abs_pitch = self._warmup_abs_pitch
            ready = 1.0
            progress = 1.0
        else:
            if self._yaw_vals or self._pitch_vals:
                center_yaw = _median(self._yaw_vals)
                center_pitch = _median(self._pitch_vals)
                yaw_scale = _robust_scale(self._yaw_vals, floor=self.scale_floor)
                pitch_scale = _robust_scale(self._pitch_vals, floor=self.scale_floor)
                warmup_abs_yaw = sorted(abs(v) for v in self._yaw_vals)
                warmup_abs_pitch = sorted(abs(v) for v in self._pitch_vals)
            elif self.fallback is not None:
                center_yaw = self.fallback.yaw_center
                center_pitch = self.fallback.pitch_center
                yaw_scale = self.fallback.yaw_scale
                pitch_scale = self.fallback.pitch_scale
                warmup_abs_yaw = list(self.fallback.abs_yaw)
                warmup_abs_pitch = list(self.fallback.abs_pitch)
            else:
                center_yaw = center_pitch = None
                yaw_scale = pitch_scale = None
                warmup_abs_yaw = []
                warmup_abs_pitch = []
            ready = 0.0
            if self._start is not None:
                elapsed = max(0.0, time_s - self._start)
                time_progress = min(1.0, elapsed / max(self.warmup_s, 1e-6))
                count_progress = min(
                    1.0, len(self._yaw_vals) / max(self.min_samples, 1)
                )
                progress = time_progress * count_progress
            else:
                progress = 0.0
        return {
            "ready": ready >= 0.5,
            "calibration_ready": ready,
            "calibration_progress": float(progress),
            "yaw_center": center_yaw,
            "pitch_center": center_pitch,
            "yaw_scale": yaw_scale,
            "pitch_scale": pitch_scale,
            "warmup_abs_yaw": warmup_abs_yaw,
            "warmup_abs_pitch": warmup_abs_pitch,
        }

    def calibration_features(
        self,
        time_s: float,
        yaw: float,
        pitch: float,
        pose_ok: bool,
        *,
        abs_dyaw_dt: float = NAN,
        abs_dpitch_dt: float = NAN,
    ) -> dict[str, float]:
        """Calibration/relative/z/rank features matching the RGH feature set."""
        state = self.snapshot(time_s)
        center_yaw = state["yaw_center"]
        center_pitch = state["pitch_center"]
        yaw_scale = state["yaw_scale"]
        pitch_scale = state["pitch_scale"]
        warmup_abs_yaw = state["warmup_abs_yaw"]
        warmup_abs_pitch = state["warmup_abs_pitch"]
        if (
            pose_ok
            and center_yaw is not None
            and center_pitch is not None
            and yaw_scale is not None
            and pitch_scale is not None
        ):
            yaw_rel = float(yaw) - float(center_yaw)
            pitch_rel = float(pitch) - float(center_pitch)
            yaw_z = (float(yaw) - float(center_yaw)) / float(yaw_scale)
            pitch_z = (float(pitch) - float(center_pitch)) / float(pitch_scale)
            abs_yaw_rank = _empirical_cdf(warmup_abs_yaw, abs(float(yaw)))
            abs_pitch_rank = _empirical_cdf(warmup_abs_pitch, abs(float(pitch)))
            dyaw_z = (
                abs_dyaw_dt / float(yaw_scale) if _finite(abs_dyaw_dt) else NAN
            )
            dpitch_z = (
                abs_dpitch_dt / float(pitch_scale)
                if _finite(abs_dpitch_dt)
                else NAN
            )
        else:
            yaw_rel = pitch_rel = NAN
            yaw_z = pitch_z = NAN
            abs_yaw_rank = abs_pitch_rank = NAN
            dyaw_z = dpitch_z = NAN
        return {
            "yaw_rel_calibrated": yaw_rel if _finite(yaw_rel) else NAN,
            "pitch_rel_calibrated": pitch_rel if _finite(pitch_rel) else NAN,
            "abs_yaw_rel_calibrated": abs(yaw_rel) if _finite(yaw_rel) else NAN,
            "abs_pitch_rel_calibrated": abs(pitch_rel) if _finite(pitch_rel) else NAN,
            "yaw_z": yaw_z if _finite(yaw_z) else NAN,
            "pitch_z": pitch_z if _finite(pitch_z) else NAN,
            "abs_yaw_z": abs(yaw_z) if _finite(yaw_z) else NAN,
            "abs_pitch_z": abs(pitch_z) if _finite(pitch_z) else NAN,
            "abs_yaw_warmup_rank": (
                abs_yaw_rank if _finite(abs_yaw_rank) else NAN
            ),
            "abs_pitch_warmup_rank": (
                abs_pitch_rank if _finite(abs_pitch_rank) else NAN
            ),
            "abs_dyaw_dt_z": dyaw_z if _finite(dyaw_z) else NAN,
            "abs_dpitch_dt_z": dpitch_z if _finite(dpitch_z) else NAN,
            "yaw_scale": float(yaw_scale) if yaw_scale is not None else NAN,
            "pitch_scale": float(pitch_scale) if pitch_scale is not None else NAN,
            "yaw_center": float(center_yaw) if center_yaw is not None else NAN,
            "pitch_center": float(center_pitch) if center_pitch is not None else NAN,
            "calibration_ready": float(state["calibration_ready"]),
            "calibration_progress": float(state["calibration_progress"]),
        }


def _slope(times: Sequence[float], values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean_t = sum(times) / n
    mean_v = sum(values) / n
    denom = sum((t - mean_t) ** 2 for t in times)
    if denom <= 1e-12:
        return 0.0
    num = sum((t - mean_t) * (v - mean_v) for t, v in zip(times, values))
    return num / denom


def sigmoid(value: float) -> float:
    value = float(value)
    if value >= 0.0:
        z = math.exp(-min(value, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -60.0))
    return z / (1.0 + z)


def logit(probability: float, eps: float = 1e-6) -> float:
    probability = min(max(float(probability), eps), 1.0 - eps)
    return math.log(probability / (1.0 - probability))


def binary_entropy(probability: float, eps: float = 1e-6) -> float:
    probability = min(max(float(probability), eps), 1.0 - eps)
    return -probability * math.log(probability) - (1.0 - probability) * math.log(
        1.0 - probability
    )


# ---------------------------------------------------------------------------
# Drowsiness rule stream
# ---------------------------------------------------------------------------

DROWSINESS_EAR_FEATURES = (
    "ear",
    "ear_relative",
    "ear_mean_1s",
    "ear_min_1s",
    "ear_mean_3s",
    "ear_min_3s",
    "ear_mean_10s",
    "ear_min_10s",
)
DROWSINESS_CLOSURE_FEATURES = (
    "perclos_3s",
    "perclos_10s",
    "perclos_30s",
    "closed_frac_1s",
    "eye_closed_duration_s",
)
DROWSINESS_MAR_FEATURES = (
    "mar",
    "mar_mean_1s",
    "mar_max_1s",
    "mar_mean_3s",
    "mar_max_3s",
    "mar_mean_10s",
    "mar_max_10s",
    "yawn_duration_s",
)
DROWSINESS_MAR_GRIDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
DROWSINESS_MAR_GRID_FEATURES = tuple(
    f"mar_gt_{grid:.1f}_{window}"
    for grid in DROWSINESS_MAR_GRIDS
    for window in ("3s", "10s")
)
DROWSINESS_BLINK_FEATURES = ("blink_count_30s", "blink_rate_30s")
DROWSINESS_CUE_FEATURES = (
    "monitor_valid",
    "microsleep",
    "drowsy_perclos",
    "yawn",
    "eyes_closed",
    "monitor_perclos",
    "ear_valid",
    "mar_valid",
    "no_face",
)
# D1 edge-case-corrected causal groups (ablated independently; the original
# v2 feature definitions above are kept unchanged for frozen-config parity).
DROWSINESS_TIME_PERCLOS_FEATURES = (
    "perclos_time_3s",
    "perclos_time_10s",
    "perclos_time_30s",
)
DROWSINESS_INDEPENDENT_FEATURES = (
    "independent_eye_closed_duration_s",
    "independent_eye_closed",
    "independent_yawn_duration_s",
    "independent_yawn",
    "ear_baseline",
)
DROWSINESS_BLINK_EDGE_FEATURES = (
    "short_blink_count_30s",
    "short_blink_rate_30s_observed",
    "blink_rate_30s_observed",
    "observed_ear_duration_30s",
)
DROWSINESS_ENRICHED_FEATURES = (
    DROWSINESS_TIME_PERCLOS_FEATURES
    + DROWSINESS_INDEPENDENT_FEATURES
    + DROWSINESS_BLINK_EDGE_FEATURES
)
DROWSINESS_RULE_FEATURES = (
    DROWSINESS_EAR_FEATURES
    + DROWSINESS_CLOSURE_FEATURES
    + DROWSINESS_MAR_FEATURES
    + DROWSINESS_MAR_GRID_FEATURES
    + DROWSINESS_BLINK_FEATURES
    + DROWSINESS_CUE_FEATURES
    + DROWSINESS_ENRICHED_FEATURES
)


def is_multiscale_rule_feature(name: str) -> bool:
    """Windowed/rolling rule features dropped by the no-multiscale ablation."""
    markers = ("_1s", "_3s", "_10s", "_30s", "perclos", "closed_frac", "blink_", "mar_gt_")
    return any(marker in name for marker in markers)


class DrowsinessRuleFeatureExtractor:
    """Causal native-rate EAR/MAR/PERCLOS/yawn/timing feature stream."""

    def __init__(
        self,
        thresholds: DrowsinessThresholds,
        *,
        fps: float = FPS_DEFAULT,
        grace_frames: int = GRACE_FRAMES,
        yawn_grace_frames: int = YAWN_GRACE_FRAMES,
        baseline_warmup_s: float = 10.0,
        baseline_min_samples: int = 30,
    ) -> None:
        self.thresholds = thresholds
        self.fps = float(fps)
        self.baseline_warmup_s = float(baseline_warmup_s)
        self.baseline_min_samples = int(baseline_min_samples)
        self.monitor = DrowsinessMonitor(
            thresholds,
            fps=fps,
            grace_frames=grace_frames,
            yawn_grace_frames=yawn_grace_frames,
        )
        self.blink_max_duration_s = 0.4

        self._ear_hist: deque[tuple[float, float]] = deque()
        self._mar_hist: deque[tuple[float, float]] = deque()
        self._closed_hist: deque[tuple[float, bool]] = deque()
        self._closed_hist_30: deque[tuple[float, bool]] = deque()
        # Timestamp-weighted closure intervals for perclos_time_*.
        self._time_hist: deque[tuple[float, bool, float]] = deque()
        self._prev_ear_time: float | None = None
        self._blink_times: deque[float] = deque()
        self._short_blink_times: deque[float] = deque()
        self._ear_valid_times: deque[float] = deque()
        self._closed_episode_start: float | None = None
        self._last_time: float | None = None
        # Independent EAR-only and MAR-only state machines.
        self._ind_closed_start: float | None = None
        self._ind_closed_duration = 0.0
        self._ind_consecutive_open = 0
        self._ind_yawn_start: float | None = None
        self._ind_yawn_duration = 0.0
        self._ind_consecutive_non_yawn = 0
        self._ind_grace = max(1, int(grace_frames))
        self._ind_yawn_grace = max(1, int(yawn_grace_frames))

        self._baseline_values: list[float] = []
        self._baseline: float | None = None
        self._baseline_warmup_start: float | None = None

        self._last_signal = None
        self.last_signal = None
        self._last_ear = NAN
        self._last_mar = NAN
        self._last_ear_valid = False
        self._last_mar_valid = False

    def _update_baseline(self, time_s: float, ear: float) -> None:
        """Causal neutral-EAR baseline used by ``ear_relative``.

        Rules: collect valid EAR frames over the first ``baseline_warmup_s``
        seconds (at least ``baseline_min_samples`` frames), freeze the median
        baseline, then allow only a very slow quiet-frame update
        (``baseline += 1e-4 * (ear - baseline)``) when the frame is within
        0.05 EAR units of the frozen baseline.  Missing/invalid frames and
        large deviations never update the baseline.
        """
        if self._baseline is None:
            if not _finite(ear):
                return
            if self._baseline_warmup_start is None:
                self._baseline_warmup_start = time_s
            self._baseline_values.append(float(ear))
            enough_time = (time_s - self._baseline_warmup_start) >= self.baseline_warmup_s
            if enough_time and len(self._baseline_values) >= self.baseline_min_samples:
                self._baseline = _median(self._baseline_values)
                self._baseline_values = []
            return
        # Very slow quiet update: only frames close to the warm-up baseline.
        if _finite(ear) and abs(float(ear) - self._baseline) <= 0.05:
            self._baseline += 1e-4 * (float(ear) - self._baseline)

    def update(
        self, time_s: float, ear: float, mar: float, *, emit: bool = True
    ) -> dict[str, float] | None:
        time_s = float(time_s)
        ear = _f(ear)
        mar = _f(mar)
        self._last_time = time_s
        self._last_ear = ear
        self._last_mar = mar
        ear_valid = _finite(ear)
        mar_valid = _finite(mar)
        self._last_ear_valid = ear_valid
        self._last_mar_valid = mar_valid

        signal = self.monitor.update(time_s, ear, mar)
        self._last_signal = signal
        self.last_signal = signal

        if ear_valid:
            self._update_baseline(time_s, ear)
            self._ear_hist.append((time_s, ear))
            closed = ear < self.thresholds.ear
            self._closed_hist.append((time_s, closed))
            self._closed_hist_30.append((time_s, closed))
            self._ear_valid_times.append(time_s)
            # Timestamp-weighted interval (capped against face-loss gaps).
            if self._prev_ear_time is not None and time_s > self._prev_ear_time:
                dt = min(time_s - self._prev_ear_time, 0.1)
            else:
                dt = 1.0 / max(self.fps, 1e-6)
            self._prev_ear_time = time_s
            self._time_hist.append((time_s, closed, dt))
            # Independent EAR-only closure state machine.
            if closed:
                self._ind_consecutive_open = 0
                if self._ind_closed_start is None:
                    self._ind_closed_start = time_s
                self._ind_closed_duration = time_s - self._ind_closed_start
            else:
                self._ind_consecutive_open += 1
                if self._ind_consecutive_open >= self._ind_grace:
                    self._ind_closed_start = None
                    self._ind_closed_duration = 0.0
                elif self._ind_closed_start is not None:
                    self._ind_closed_duration = time_s - self._ind_closed_start
            if closed:
                if self._closed_episode_start is None:
                    self._closed_episode_start = time_s
            else:
                if self._closed_episode_start is not None:
                    self._blink_times.append(time_s)
                    duration = time_s - self._closed_episode_start
                    if duration <= self.blink_max_duration_s:
                        self._short_blink_times.append(time_s)
                self._closed_episode_start = None

        if mar_valid:
            self._mar_hist.append((time_s, mar))
            # Independent MAR-only yawn state machine.
            if mar > self.thresholds.mar:
                self._ind_consecutive_non_yawn = 0
                if self._ind_yawn_start is None:
                    self._ind_yawn_start = time_s
                self._ind_yawn_duration = time_s - self._ind_yawn_start
            else:
                self._ind_consecutive_non_yawn += 1
                if self._ind_consecutive_non_yawn >= self._ind_yawn_grace:
                    self._ind_yawn_start = None
                    self._ind_yawn_duration = 0.0
                elif self._ind_yawn_start is not None:
                    self._ind_yawn_duration = time_s - self._ind_yawn_start

        ear_cutoff = time_s - 10.0
        while self._ear_hist and self._ear_hist[0][0] < ear_cutoff:
            self._ear_hist.popleft()
        mar_cutoff = time_s - 10.0
        while self._mar_hist and self._mar_hist[0][0] < mar_cutoff:
            self._mar_hist.popleft()
        closed_cutoff = time_s - 10.0
        while self._closed_hist and self._closed_hist[0][0] < closed_cutoff:
            self._closed_hist.popleft()
        closed_cutoff_30 = time_s - 30.0
        while self._closed_hist_30 and self._closed_hist_30[0][0] < closed_cutoff_30:
            self._closed_hist_30.popleft()
        while self._time_hist and self._time_hist[0][0] < closed_cutoff_30:
            self._time_hist.popleft()
        while self._blink_times and self._blink_times[0] < closed_cutoff_30:
            self._blink_times.popleft()
        while (
            self._short_blink_times
            and self._short_blink_times[0] < closed_cutoff_30
        ):
            self._short_blink_times.popleft()
        while (
            self._ear_valid_times
            and self._ear_valid_times[0] < closed_cutoff_30
        ):
            self._ear_valid_times.popleft()

        if not emit:
            return None
        return self._snapshot(time_s, ear, mar, signal, ear_valid, mar_valid)

    def _ear_stats(self, time_s: float, window: float) -> tuple[float, float]:
        cutoff = time_s - window
        values = [value for t, value in self._ear_hist if t >= cutoff]
        if not values:
            return NAN, NAN
        return sum(values) / len(values), min(values)

    def _mar_stats(self, time_s: float, window: float) -> tuple[float, float]:
        cutoff = time_s - window
        values = [value for t, value in self._mar_hist if t >= cutoff]
        if not values:
            return NAN, NAN
        return sum(values) / len(values), max(values)

    def _closed_fraction(self, history: deque[tuple[float, bool]], time_s: float,
                         window: float) -> float:
        cutoff = time_s - window
        total = closed = 0
        for t, flag in history:
            if t >= cutoff:
                total += 1
                closed += int(flag)
        return closed / total if total else 0.0

    def _time_perclos(self, time_s: float, window: float) -> float:
        cutoff = time_s - window
        total = closed = 0.0
        for t, flag, duration in self._time_hist:
            if t >= cutoff:
                total += duration
                if flag:
                    closed += duration
        return closed / total if total > 1e-12 else 0.0

    def _snapshot(
        self,
        time_s: float,
        ear: float,
        mar: float,
        signal,
        ear_valid: bool,
        mar_valid: bool,
    ) -> dict[str, float]:
        ear_mean_1, ear_min_1 = self._ear_stats(time_s, 1.0)
        ear_mean_3, ear_min_3 = self._ear_stats(time_s, 3.0)
        ear_mean_10, ear_min_10 = self._ear_stats(time_s, 10.0)
        mar_mean_1, mar_max_1 = self._mar_stats(time_s, 1.0)
        mar_mean_3, mar_max_3 = self._mar_stats(time_s, 3.0)
        mar_mean_10, mar_max_10 = self._mar_stats(time_s, 10.0)
        baseline = self._baseline
        ear_relative = (
            float(ear) / baseline
            if ear_valid and baseline is not None and baseline > 1e-6
            else NAN
        )

        features: dict[str, float] = {
            "ear": float(ear) if ear_valid else NAN,
            "ear_relative": ear_relative,
            "ear_mean_1s": ear_mean_1,
            "ear_min_1s": ear_min_1,
            "ear_mean_3s": ear_mean_3,
            "ear_min_3s": ear_min_3,
            "ear_mean_10s": ear_mean_10,
            "ear_min_10s": ear_min_10,
            "perclos_3s": self._closed_fraction(self._closed_hist, time_s, 3.0),
            "perclos_10s": self._closed_fraction(self._closed_hist, time_s, 10.0),
            "perclos_30s": self._closed_fraction(self._closed_hist_30, time_s, 30.0),
            "closed_frac_1s": self._closed_fraction(self._closed_hist, time_s, 1.0),
            "eye_closed_duration_s": float(self.monitor._closed_duration),
            "mar": float(mar) if mar_valid else NAN,
            "mar_mean_1s": mar_mean_1,
            "mar_max_1s": mar_max_1,
            "mar_mean_3s": mar_mean_3,
            "mar_max_3s": mar_max_3,
            "mar_mean_10s": mar_mean_10,
            "mar_max_10s": mar_max_10,
            "yawn_duration_s": float(self.monitor._yawn_duration),
        }
        for grid in DROWSINESS_MAR_GRIDS:
            for window_name, window_s in (("3s", 3.0), ("10s", 10.0)):
                cutoff = time_s - window_s
                values = [value for t, value in self._mar_hist if t >= cutoff]
                frac = (
                    sum(1 for value in values if value > grid) / len(values)
                    if values
                    else 0.0
                )
                features[f"mar_gt_{grid:.1f}_{window_name}"] = float(frac)

        elapsed = (
            time_s - self._baseline_warmup_start
            if self._baseline_warmup_start is not None
            else 0.0
        )
        blink_count = len(self._blink_times)
        window_s = max(min(max(elapsed, 0.0), 30.0), 1.0 / max(self.fps, 1.0))
        features["blink_count_30s"] = float(blink_count)
        features["blink_rate_30s"] = float(blink_count * 60.0 / window_s)

        features.update(
            {
                "monitor_valid": float(signal.valid),
                "microsleep": float(signal.microsleep),
                "drowsy_perclos": float(signal.drowsy_perclos),
                "yawn": float(signal.yawning),
                "eyes_closed": float(signal.eyes_closed),
                "monitor_perclos": float(signal.perclos),
                "ear_valid": float(ear_valid),
                "mar_valid": float(mar_valid),
                "no_face": float(not ear_valid and not mar_valid),
            }
        )
        # D1 enriched edge-case-corrected features.
        observed_ear = 0.0
        if self._ear_valid_times:
            observed_ear = max(
                0.0, time_s - self._ear_valid_times[0]
            )
        observed_denom = max(
            min(observed_ear, 30.0), 1.0 / max(self.fps, 1.0)
        )
        short_blink_count = len(self._short_blink_times)
        features.update({
            "perclos_time_3s": self._time_perclos(time_s, 3.0),
            "perclos_time_10s": self._time_perclos(time_s, 10.0),
            "perclos_time_30s": self._time_perclos(time_s, 30.0),
            "independent_eye_closed_duration_s": float(
                self._ind_closed_duration
            ),
            "independent_eye_closed": float(
                self._ind_closed_duration > 0.0
                and self._ind_closed_start is not None
                and self._ind_consecutive_open < self._ind_grace
            ),
            "independent_yawn_duration_s": float(self._ind_yawn_duration),
            "independent_yawn": float(
                self._ind_yawn_duration > self.thresholds.yawn_duration_s
            ),
            "ear_baseline": (
                float(self._baseline) if self._baseline is not None else NAN
            ),
            "short_blink_count_30s": float(short_blink_count),
            "short_blink_rate_30s_observed": float(
                short_blink_count * 60.0 / observed_denom
            ),
            "blink_rate_30s_observed": float(
                len(self._blink_times) * 60.0 / observed_denom
            ),
            "observed_ear_duration_30s": float(observed_ear),
        })
        return features


class CausalScalarCalibrator:
    """Causal robust median/MAD calibration for a continuous scalar feature.

    Used for added continuous feature groups (distraction EAR, MAR, roll) to
    provide per-session relative/z features and an empirical warm-up rank using
    only current and past valid observations.
    """

    def __init__(
        self,
        *,
        warmup_s: float = 10.0,
        min_samples: int = 30,
        scale_floor: float = 0.05,
        drift_rate: float = 0.0,
        neutral_band: float | None = None,
    ) -> None:
        self.warmup_s = max(0.0, float(warmup_s))
        self.min_samples = max(1, int(min_samples))
        self.scale_floor = float(scale_floor)
        self.drift_rate = float(drift_rate)
        self.neutral_band = neutral_band
        self._start: float | None = None
        self._values: list[float] = []
        self._center: float | None = None
        self._scale: float | None = None
        self._warmup_abs: list[float] = []
        self._ready = False
        self._last_time: float | None = None

    @property
    def ready(self) -> bool:
        return self._ready

    def update(self, time_s: float, value: float) -> bool:
        time_s = float(time_s)
        value = _f(value)
        if not _finite(value):
            return False
        self._last_time = time_s
        if not self._ready:
            if self._start is None:
                self._start = time_s
            self._values.append(float(value))
            elapsed = time_s - self._start
            if elapsed >= self.warmup_s and len(self._values) >= self.min_samples:
                self._center = _median(self._values)
                self._scale = _robust_scale(self._values, floor=self.scale_floor)
                self._warmup_abs = sorted(abs(v) for v in self._values)
                self._ready = True
                self._values = []
            return True
        if (
            self.drift_rate > 0.0
            and self._center is not None
            and (
                self.neutral_band is None
                or abs(float(value) - self._center) <= self.neutral_band
            )
        ):
            self._center += self.drift_rate * (float(value) - self._center)
        return True

    def snapshot(self, time_s: float) -> dict[str, object]:
        if self._ready:
            return {
                "center": self._center,
                "scale": self._scale,
                "warmup_abs": self._warmup_abs,
                "ready": 1.0,
                "progress": 1.0,
            }
        if self._values:
            center = _median(self._values)
            scale = _robust_scale(self._values, floor=self.scale_floor)
            warmup_abs = sorted(abs(v) for v in self._values)
        else:
            center = scale = None
            warmup_abs = []
        progress = 0.0
        if self._start is not None:
            elapsed = max(0.0, float(time_s) - self._start)
            progress = min(1.0, elapsed / max(self.warmup_s, 1e-6)) * min(
                1.0, len(self._values) / max(self.min_samples, 1)
            )
        return {
            "center": center,
            "scale": scale,
            "warmup_abs": warmup_abs,
            "ready": 0.0,
            "progress": float(progress),
        }

    def features(self, time_s: float, value: float, valid: bool) -> dict[str, float]:
        state = self.snapshot(time_s)
        center = state["center"]
        scale = state["scale"]
        warmup_abs = state["warmup_abs"]
        if valid and center is not None and scale is not None:
            value_z = (float(value) - float(center)) / float(scale)
            rank = _empirical_cdf(warmup_abs, abs(float(value)))
        else:
            value_z = rank = NAN
        return {
            "center": float(center) if center is not None else NAN,
            "scale": float(scale) if scale is not None else NAN,
            "z": value_z if _finite(value_z) else NAN,
            "warmup_rank": rank if _finite(rank) else NAN,
            "ready": float(state["ready"]),
            "progress": float(state["progress"]),
        }


# ---------------------------------------------------------------------------
# Distraction rule stream
# ---------------------------------------------------------------------------

DISTRACTION_FEATURES = (
    "yaw",
    "pitch",
    "abs_yaw",
    "abs_pitch",
    "yaw_rel",
    "pitch_rel",
    "abs_yaw_rel",
    "abs_pitch_rel",
    "abs_yaw_mean_1s",
    "abs_yaw_mean_3s",
    "abs_yaw_mean_10s",
    "abs_pitch_mean_1s",
    "abs_pitch_mean_3s",
    "abs_pitch_mean_10s",
)
DISTRACTION_YAW_GRIDS = (30.0, 40.0, 50.0)
DISTRACTION_PITCH_GRIDS = (15.0, 20.0, 25.0)
DISTRACTION_GRID_FEATURES = tuple(
    [f"yaw_gt_{int(g)}_{w}" for g in DISTRACTION_YAW_GRIDS for w in ("1s", "3s", "10s")]
    + [f"pitch_gt_{int(g)}_{w}" for g in DISTRACTION_PITCH_GRIDS for w in ("1s", "3s", "10s")]
)
DISTRACTION_DWELL_FEATURES = (
    "yaw_dwell_30",
    "yaw_dwell_40",
    "yaw_dwell_50",
    "pitch_dwell_15",
    "pitch_dwell_20",
    "pitch_dwell_25",
)
DISTRACTION_VELOCITY_FEATURES = ("abs_dyaw_dt", "abs_dpitch_dt")
DISTRACTION_CUE_FEATURES = (
    "pose_distracted",
    "yaw_high",
    "pitch_high",
    "grace_hold",
    "pose_valid",
    "face_found",
    "face_lost_duration_s",
)
# Causal per-session calibration-phase features (robust location/scale and
# empirical warm-up distribution of the driver's neutral head pose).
DISTRACTION_CALIBRATION_FEATURES = (
    "yaw_z",
    "pitch_z",
    "abs_yaw_z",
    "abs_pitch_z",
    "abs_yaw_warmup_rank",
    "abs_pitch_warmup_rank",
    "abs_dyaw_dt_z",
    "abs_dpitch_dt_z",
    "yaw_scale",
    "pitch_scale",
    "calibration_ready",
    "calibration_progress",
    "yaw_center",
    "pitch_center",
    "yaw_rel_calibrated",
    "pitch_rel_calibrated",
    "abs_yaw_rel_calibrated",
    "abs_pitch_rel_calibrated",
)
# D1 enriched causal groups (ablatable; original v2 features unchanged).
DISTRACTION_EAR_FEATURES = (
    "ear",
    "ear_relative_neutral",
    "ear_mean_1s",
    "ear_min_1s",
    "ear_mean_3s",
    "ear_min_3s",
    "ear_mean_10s",
    "ear_min_10s",
    "ear_closed",
    "ear_closed_fraction_1s",
    "ear_closed_fraction_3s",
    "ear_z",
    "ear_warmup_rank",
    "ear_baseline",
)
DISTRACTION_MAR_FEATURES = (
    "mar",
    "mar_mean_1s",
    "mar_max_1s",
    "mar_mean_3s",
    "mar_max_3s",
    "mar_mean_10s",
    "mar_max_10s",
    "mar_std_3s",
    "mar_std_10s",
    "mar_gt_0.3_3s",
    "mar_gt_0.4_3s",
    "mar_gt_0.5_3s",
    "mar_gt_0.6_3s",
    "mar_gt_0.3_10s",
    "mar_gt_0.4_10s",
    "mar_gt_0.5_10s",
    "mar_gt_0.6_10s",
    "mar_z",
    "mar_warmup_rank",
    "mar_baseline",
)
GAZE_OFFCENTRE_THRESHOLD = 0.25  # eye-width units from the eye centre
GAZE_FIXATION_STEP = 0.08  # eye-width displacement treated as a new fixation
GAZE_MAX_GAP_S = 1.0
DISTRACTION_GAZE_FEATURES = (
    "gaze_valid",
    "gaze_x",
    "gaze_y",
    "abs_gaze_x",
    "abs_gaze_y",
    "gaze_radial",
    "gaze_offcentre",
    "gaze_saccade_speed",
    "gaze_fixation_duration_s",
    "gaze_offcentre_fraction_1s",
    "gaze_offcentre_fraction_3s",
    "gaze_offcentre_fraction_10s",
)
DISTRACTION_DYNAMICS_FEATURES = (
    "dyaw_dt",
    "dpitch_dt",
    "ddyaw_dt2",
    "ddpitch_dt2",
    "yaw_direction_consistency_3s",
    "pitch_direction_consistency_3s",
    "yaw_returning",
    "pitch_returning",
    "yaw_return_speed",
    "pitch_return_speed",
)
DISTRACTION_REL_THRESHOLD_FEATURES = tuple(
    [f"yaw_rel_gt_{int(g)}_{w}"
     for g in (20.0, 30.0, 40.0) for w in ("1s", "3s", "10s")]
    + [f"pitch_rel_gt_{int(g)}_{w}"
       for g in (15.0, 20.0, 25.0) for w in ("1s", "3s", "10s")]
    + [f"yaw_rel_dwell_{int(g)}" for g in (20.0, 30.0, 40.0)]
    + [f"pitch_rel_dwell_{int(g)}" for g in (15.0, 20.0, 25.0)]
)
DISTRACTION_GEOMETRY_FEATURES = (
    "roll",
    "roll_z",
    "roll_warmup_rank",
    "roll_baseline",
    "rot_00",
    "rot_01",
    "rot_02",
    "rot_10",
    "rot_11",
    "rot_12",
    "rot_20",
    "rot_21",
    "rot_22",
    "trans_x",
    "trans_y",
    "trans_z",
    "face_scale_w",
    "face_scale_h",
)
DISTRACTION_VALIDITY_FEATURES = (
    "ear_valid",
    "mar_valid",
    "no_face_duration_s",
)
# Frozen v2 feature lists (original order/names; used to reproduce the frozen
# RGH v2 baseline exactly while the default extractor also emits new features).
DROWSINESS_V2_RULE_FEATURES = (
    DROWSINESS_EAR_FEATURES
    + DROWSINESS_CLOSURE_FEATURES
    + DROWSINESS_MAR_FEATURES
    + DROWSINESS_MAR_GRID_FEATURES
    + DROWSINESS_BLINK_FEATURES
    + DROWSINESS_CUE_FEATURES
)
DISTRACTION_V2_CALIBRATION_FEATURES = (
    "yaw_z",
    "pitch_z",
    "abs_yaw_z",
    "abs_pitch_z",
    "abs_yaw_warmup_rank",
    "abs_pitch_warmup_rank",
    "abs_dyaw_dt_z",
    "abs_dpitch_dt_z",
    "yaw_scale",
    "pitch_scale",
    "calibration_ready",
    "calibration_progress",
)
DISTRACTION_V2_RULE_FEATURES = (
    DISTRACTION_FEATURES
    + DISTRACTION_GRID_FEATURES
    + DISTRACTION_DWELL_FEATURES
    + DISTRACTION_VELOCITY_FEATURES
    + DISTRACTION_CUE_FEATURES
    + DISTRACTION_V2_CALIBRATION_FEATURES
)
DISTRACTION_ENRICHED_FEATURES = (
    DISTRACTION_EAR_FEATURES
    + DISTRACTION_MAR_FEATURES
    + DISTRACTION_GAZE_FEATURES
    + DISTRACTION_DYNAMICS_FEATURES
    + DISTRACTION_REL_THRESHOLD_FEATURES
    + DISTRACTION_GEOMETRY_FEATURES
    + DISTRACTION_VALIDITY_FEATURES
    + (
        "yaw_center",
        "pitch_center",
        "yaw_rel_calibrated",
        "pitch_rel_calibrated",
        "abs_yaw_rel_calibrated",
        "abs_pitch_rel_calibrated",
    )
)
DISTRACTION_RULE_FEATURES = (
    DISTRACTION_FEATURES
    + DISTRACTION_GRID_FEATURES
    + DISTRACTION_DWELL_FEATURES
    + DISTRACTION_VELOCITY_FEATURES
    + DISTRACTION_CUE_FEATURES
    + DISTRACTION_CALIBRATION_FEATURES
    + DISTRACTION_EAR_FEATURES
    + DISTRACTION_MAR_FEATURES
    + DISTRACTION_GAZE_FEATURES
    + DISTRACTION_DYNAMICS_FEATURES
    + DISTRACTION_REL_THRESHOLD_FEATURES
    + DISTRACTION_GEOMETRY_FEATURES
    + DISTRACTION_VALIDITY_FEATURES
)
# Cues of the live rule system (hybrid.rule_live), added to the extractor output
# by the hybrid.  They use that system's own per-fold pose and mouth thresholds.
DISTRACTION_LIVE_RULE_FEATURES = (
    "live_pose_active",
    "live_mouth_active",
    "live_rule_active",
)


class DistractionRuleFeatureExtractor:
    """Causal native-rate yaw/pitch/dwell/velocity/geometry feature stream."""

    def __init__(
        self,
        thresholds: DistractionThresholds,
        *,
        grace_frames: int = DISTRACTION_GRACE_FRAMES,
        baseline_warmup_s: float = 10.0,
        baseline_min_samples: int = 30,
        calibration_fallback: PoseCalibrationFallback | Mapping[str, object] | None = None,
        calibrator: CausalPoseCalibrator | None = None,
        ear_threshold: float = 0.20,
    ) -> None:
        self.thresholds = thresholds
        self.baseline_warmup_s = float(baseline_warmup_s)
        self.baseline_min_samples = int(baseline_min_samples)
        self.ear_threshold = float(ear_threshold)
        self.monitor = DistractionMonitor(thresholds, grace_frames=grace_frames)
        self.last_signal = None
        self.calibrator = calibrator or CausalPoseCalibrator(
            warmup_s=self.baseline_warmup_s,
            min_samples=self.baseline_min_samples,
            fallback=calibration_fallback,
        )
        self._ear_calibrator = CausalScalarCalibrator(
            warmup_s=self.baseline_warmup_s,
            min_samples=self.baseline_min_samples,
            scale_floor=0.05,
        )
        self._mar_calibrator = CausalScalarCalibrator(
            warmup_s=self.baseline_warmup_s,
            min_samples=self.baseline_min_samples,
            scale_floor=0.05,
        )
        self._roll_calibrator = CausalScalarCalibrator(
            warmup_s=self.baseline_warmup_s,
            min_samples=self.baseline_min_samples,
            scale_floor=2.5,
        )

        self._pose_hist: deque[tuple[float, float, float]] = deque()
        self._rel_hist: deque[tuple[float, float, float]] = deque()
        self._ear_hist: deque[tuple[float, float]] = deque()
        self._mar_hist: deque[tuple[float, float]] = deque()
        self._vel_hist: deque[tuple[float, float, float]] = deque()
        self._gaze_hist: deque[tuple[float, float]] = deque()
        self._prev_yaw: float | None = None
        self._prev_pitch: float | None = None
        self._prev_time: float | None = None
        self._prev_dyaw_dt: float | None = None
        self._prev_dpitch_dt: float | None = None
        self._cur_dyaw_dt = NAN
        self._cur_dpitch_dt = NAN
        self._cur_ddyaw_dt2 = NAN
        self._cur_ddpitch_dt2 = NAN
        self._last_ear = NAN
        self._last_mar = NAN
        self._prev_gaze_time: float | None = None
        self._prev_gaze_x: float | None = None
        self._prev_gaze_y: float | None = None
        self._gaze_fixation_start: float | None = None
        self._cur_gaze_valid = False
        self._cur_gaze_x = NAN
        self._cur_gaze_y = NAN
        self._cur_gaze_radial = NAN
        self._cur_gaze_offcentre = NAN
        self._cur_gaze_saccade_speed = NAN
        self._geometry: dict[str, float] = {
            "roll": NAN,
            "rot_00": NAN, "rot_01": NAN, "rot_02": NAN,
            "rot_10": NAN, "rot_11": NAN, "rot_12": NAN,
            "rot_20": NAN, "rot_21": NAN, "rot_22": NAN,
            "trans_x": NAN, "trans_y": NAN, "trans_z": NAN,
            "face_scale_w": NAN, "face_scale_h": NAN,
        }
        self._face_lost_start: float | None = None

        self._grid_dwell_start: dict[tuple[str, float], float | None] = {
            **{("yaw", g): None for g in DISTRACTION_YAW_GRIDS},
            **{("pitch", g): None for g in DISTRACTION_PITCH_GRIDS},
        }
        self._rel_dwell_start: dict[tuple[str, float], float | None] = {
            **{("yaw", g): None for g in (20.0, 30.0, 40.0)},
            **{("pitch", g): None for g in (15.0, 20.0, 25.0)},
        }

    # Backwards-compatible aliases for code/tests inspecting calibration state.
    @property
    def _baseline_yaw(self) -> float | None:
        return self.calibrator._baseline_yaw

    @property
    def _baseline_pitch(self) -> float | None:
        return self.calibrator._baseline_pitch

    @property
    def _calibration_ready(self) -> bool:
        return self.calibrator.ready

    @property
    def _yaw_scale(self) -> float | None:
        return self.calibrator._yaw_scale

    @property
    def _pitch_scale(self) -> float | None:
        return self.calibrator._pitch_scale

    def _update_baseline(self, time_s: float, yaw: float, pitch: float) -> None:
        self.calibrator.update(time_s, True, yaw, pitch)

    def update(
        self,
        time_s: float,
        face_found: bool,
        yaw: float,
        pitch: float,
        *,
        ear: float = NAN,
        mar: float = NAN,
        roll: float = NAN,
        rotation: Sequence[float] | None = None,
        translation: Sequence[float] | None = None,
        face_scale: Sequence[float] | None = None,
        gaze_x: float = NAN,
        gaze_y: float = NAN,
        emit: bool = True,
    ) -> dict[str, float] | None:
        time_s = float(time_s)
        face_found = bool(face_found)
        yaw = _f(yaw)
        pitch = _f(pitch)
        ear = _f(ear)
        mar = _f(mar)
        roll = _f(roll)
        gaze_x = _f(gaze_x)
        gaze_y = _f(gaze_y)
        pose_ok = face_found and _finite(yaw) and _finite(pitch)

        signal = self.monitor.update(time_s, face_found, yaw, pitch)
        self.last_signal = signal

        if face_found:
            self._face_lost_start = None
        else:
            if self._face_lost_start is None:
                self._face_lost_start = time_s

        # Compute signed velocity/acceleration before snapshot for D1 dynamics.
        self._cur_dyaw_dt = NAN
        self._cur_dpitch_dt = NAN
        self._cur_ddyaw_dt2 = NAN
        self._cur_ddpitch_dt2 = NAN
        if pose_ok and self._prev_time is not None and self._prev_yaw is not None:
            dt = time_s - self._prev_time
            if dt > 1e-6:
                self._cur_dyaw_dt = (yaw - self._prev_yaw) / dt
                self._cur_dpitch_dt = (pitch - self._prev_pitch) / dt
            else:
                self._cur_dyaw_dt = 0.0
                self._cur_dpitch_dt = 0.0
            if (
                self._prev_dyaw_dt is not None
                and self._prev_dpitch_dt is not None
                and dt > 1e-6
            ):
                self._cur_ddyaw_dt2 = (
                    self._cur_dyaw_dt - self._prev_dyaw_dt
                ) / dt
                self._cur_ddpitch_dt2 = (
                    self._cur_dpitch_dt - self._prev_dpitch_dt
                ) / dt
        if _finite(self._cur_dyaw_dt):
            self._vel_hist.append(
                (time_s, float(self._cur_dyaw_dt), float(self._cur_dpitch_dt))
            )
        self._prev_dyaw_dt = (
            float(self._cur_dyaw_dt) if _finite(self._cur_dyaw_dt) else None
        )
        self._prev_dpitch_dt = (
            float(self._cur_dpitch_dt) if _finite(self._cur_dpitch_dt) else None
        )

        abs_yaw = abs(yaw) if pose_ok else NAN
        abs_pitch = abs(pitch) if pose_ok else NAN
        if pose_ok:
            self.calibrator.update(time_s, face_found, yaw, pitch)
            self._pose_hist.append((time_s, yaw, pitch))
        else:
            # Missing pose resets the raw continuous above-grid dwell.
            for key in self._grid_dwell_start:
                self._grid_dwell_start[key] = None

        if pose_ok:
            for grid in DISTRACTION_YAW_GRIDS:
                key = ("yaw", grid)
                if abs_yaw > grid:
                    if self._grid_dwell_start[key] is None:
                        self._grid_dwell_start[key] = time_s
                else:
                    self._grid_dwell_start[key] = None
            for grid in DISTRACTION_PITCH_GRIDS:
                key = ("pitch", grid)
                if abs_pitch > grid:
                    if self._grid_dwell_start[key] is None:
                        self._grid_dwell_start[key] = time_s
                else:
                    self._grid_dwell_start[key] = None

        # D1 EAR/MAR native features and scalar calibration.
        self._last_ear = ear
        self._last_mar = mar
        if _finite(ear):
            self._ear_calibrator.update(time_s, ear)
            self._ear_hist.append((time_s, float(ear)))
        if _finite(mar):
            self._mar_calibrator.update(time_s, mar)
            self._mar_hist.append((time_s, float(mar)))
        # D1 geometry inputs (optional, provided at emission/native frames).
        geometry = self._geometry
        geometry["roll"] = float(roll) if _finite(roll) else NAN
        if _finite(roll):
            self._roll_calibrator.update(time_s, roll)
        names = (
            "rot_00", "rot_01", "rot_02",
            "rot_10", "rot_11", "rot_12",
            "rot_20", "rot_21", "rot_22",
        )
        for index, name in enumerate(names):
            geometry[name] = (
                float(rotation[index])
                if rotation is not None and len(rotation) > index
                and _finite(rotation[index])
                else NAN
            )
        for index, name in enumerate(("trans_x", "trans_y", "trans_z")):
            geometry[name] = (
                float(translation[index])
                if translation is not None and len(translation) > index
                and _finite(translation[index])
                else NAN
            )
        for index, name in enumerate(("face_scale_w", "face_scale_h")):
            geometry[name] = (
                float(face_scale[index])
                if face_scale is not None and len(face_scale) > index
                and _finite(face_scale[index])
                else NAN
            )

        # Causal iris/eye-gaze stream (samples emitted at the CNN cadence).
        gaze_ok = face_found and _finite(gaze_x) and _finite(gaze_y)
        self._cur_gaze_valid = bool(gaze_ok)
        self._cur_gaze_saccade_speed = NAN
        if gaze_ok:
            self._cur_gaze_x = float(gaze_x)
            self._cur_gaze_y = float(gaze_y)
            radial = math.hypot(self._cur_gaze_x, self._cur_gaze_y)
            self._cur_gaze_radial = radial
            offcentre = 1.0 if radial > GAZE_OFFCENTRE_THRESHOLD else 0.0
            self._cur_gaze_offcentre = offcentre
            if (
                self._prev_gaze_time is not None
                and self._prev_gaze_x is not None
                and self._prev_gaze_y is not None
            ):
                dt = time_s - self._prev_gaze_time
                step = math.hypot(
                    self._cur_gaze_x - self._prev_gaze_x,
                    self._cur_gaze_y - self._prev_gaze_y,
                )
                if dt > 1e-6 and dt <= GAZE_MAX_GAP_S:
                    self._cur_gaze_saccade_speed = step / dt
                if (
                    dt > GAZE_MAX_GAP_S
                    or step > GAZE_FIXATION_STEP
                    or self._gaze_fixation_start is None
                ):
                    self._gaze_fixation_start = time_s
            else:
                self._gaze_fixation_start = time_s
            self._gaze_hist.append((time_s, offcentre))
            self._prev_gaze_time = time_s
            self._prev_gaze_x = self._cur_gaze_x
            self._prev_gaze_y = self._cur_gaze_y
        else:
            self._cur_gaze_x = NAN
            self._cur_gaze_y = NAN
            self._cur_gaze_radial = NAN
            self._cur_gaze_offcentre = NAN

        # Relative pose calibration features / relative-threshold dwell state.
        cal_state = self.calibrator.snapshot(time_s)
        center_yaw = cal_state["yaw_center"]
        center_pitch = cal_state["pitch_center"]
        if (
            pose_ok
            and center_yaw is not None
            and center_pitch is not None
            and _finite(yaw) and _finite(pitch)
        ):
            yaw_rel_cal = yaw - float(center_yaw)
            pitch_rel_cal = pitch - float(center_pitch)
            self._rel_hist.append((time_s, yaw_rel_cal, pitch_rel_cal))
            for grid in (20.0, 30.0, 40.0):
                key = ("yaw", grid)
                if abs(yaw_rel_cal) > grid:
                    if self._rel_dwell_start[key] is None:
                        self._rel_dwell_start[key] = time_s
                else:
                    self._rel_dwell_start[key] = None
            for grid in (15.0, 20.0, 25.0):
                key = ("pitch", grid)
                if abs(pitch_rel_cal) > grid:
                    if self._rel_dwell_start[key] is None:
                        self._rel_dwell_start[key] = time_s
                else:
                    self._rel_dwell_start[key] = None
        else:
            for key in self._rel_dwell_start:
                self._rel_dwell_start[key] = None

        cutoff = time_s - 10.0
        while self._pose_hist and self._pose_hist[0][0] < cutoff:
            self._pose_hist.popleft()
        while self._rel_hist and self._rel_hist[0][0] < cutoff:
            self._rel_hist.popleft()
        while self._ear_hist and self._ear_hist[0][0] < cutoff:
            self._ear_hist.popleft()
        while self._mar_hist and self._mar_hist[0][0] < cutoff:
            self._mar_hist.popleft()
        while self._vel_hist and self._vel_hist[0][0] < cutoff:
            self._vel_hist.popleft()
        while self._gaze_hist and self._gaze_hist[0][0] < cutoff:
            self._gaze_hist.popleft()

        if not emit:
            self._prev_yaw = yaw if pose_ok else None
            self._prev_pitch = pitch if pose_ok else None
            self._prev_time = time_s if pose_ok else None
            return None
        return self._snapshot(time_s, face_found, yaw, pitch, pose_ok, signal)

    def _fraction(self, time_s: float, window: float, axis: str, grid: float) -> float:
        cutoff = time_s - window
        total = above = 0
        if axis == "yaw":
            for t, yaw, _ in self._pose_hist:
                if t >= cutoff:
                    total += 1
                    above += int(abs(yaw) > grid)
        else:
            for t, _, pitch in self._pose_hist:
                if t >= cutoff:
                    total += 1
                    above += int(abs(pitch) > grid)
        return above / total if total else 0.0

    def _abs_mean(self, time_s: float, window: float, axis: str) -> float:
        cutoff = time_s - window
        if axis == "yaw":
            values = [abs(yaw) for t, yaw, _ in self._pose_hist if t >= cutoff]
        else:
            values = [abs(pitch) for t, _, pitch in self._pose_hist if t >= cutoff]
        return sum(values) / len(values) if values else NAN

    def _rel_fraction(
        self, time_s: float, window: float, axis: str, grid: float
    ) -> float:
        cutoff = time_s - window
        total = above = 0
        for t, yaw_rel, pitch_rel in self._rel_hist:
            if t >= cutoff:
                total += 1
                value = yaw_rel if axis == "yaw" else pitch_rel
                above += int(abs(value) > grid)
        return above / total if total else 0.0

    def _mar_stat(self, time_s: float, window: float) -> tuple[float, float, float]:
        cutoff = time_s - window
        values = [v for t, v in self._mar_hist if t >= cutoff]
        if not values:
            return NAN, NAN, NAN
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        return mean, max(values), math.sqrt(max(variance, 0.0))

    def _ear_stat(self, time_s: float, window: float) -> tuple[float, float]:
        cutoff = time_s - window
        values = [v for t, v in self._ear_hist if t >= cutoff]
        if not values:
            return NAN, NAN
        return sum(values) / len(values), min(values)

    def _ear_closed_fraction(self, time_s: float, window: float) -> float:
        cutoff = time_s - window
        values = [v for t, v in self._ear_hist if t >= cutoff]
        if not values:
            return 0.0
        return sum(1 for v in values if v < self.ear_threshold) / len(values)

    def _mar_fraction(self, time_s: float, window: float, grid: float) -> float:
        cutoff = time_s - window
        values = [v for t, v in self._mar_hist if t >= cutoff]
        if not values:
            return 0.0
        return sum(1 for v in values if v > grid) / len(values)

    def _gaze_fraction(self, time_s: float, window: float) -> float:
        cutoff = time_s - window
        values = [flag for t, flag in self._gaze_hist if t >= cutoff]
        if not values:
            return 0.0
        return sum(values) / len(values)

    def _direction_consistency(
        self, time_s: float, window: float, axis: int
    ) -> float:
        cutoff = time_s - window
        signs = [
            (1.0 if entry[axis] > 0 else (-1.0 if entry[axis] < 0 else 0.0))
            for entry in self._vel_hist if entry[0] >= cutoff
        ]
        if not signs:
            return 0.0
        return abs(sum(signs) / len(signs))

    def _snapshot(
        self,
        time_s: float,
        face_found: bool,
        yaw: float,
        pitch: float,
        pose_ok: bool,
        signal,
    ) -> dict[str, float]:
        baseline_yaw = self._baseline_yaw
        baseline_pitch = self._baseline_pitch
        yaw_rel = yaw - baseline_yaw if pose_ok and baseline_yaw is not None else NAN
        pitch_rel = (
            pitch - baseline_pitch if pose_ok and baseline_pitch is not None else NAN
        )
        features: dict[str, float] = {
            "yaw": yaw if pose_ok else NAN,
            "pitch": pitch if pose_ok else NAN,
            "abs_yaw": abs(yaw) if pose_ok else NAN,
            "abs_pitch": abs(pitch) if pose_ok else NAN,
            "yaw_rel": yaw_rel,
            "pitch_rel": pitch_rel,
            "abs_yaw_rel": abs(yaw_rel) if _finite(yaw_rel) else NAN,
            "abs_pitch_rel": abs(pitch_rel) if _finite(pitch_rel) else NAN,
            "abs_yaw_mean_1s": self._abs_mean(time_s, 1.0, "yaw"),
            "abs_yaw_mean_3s": self._abs_mean(time_s, 3.0, "yaw"),
            "abs_yaw_mean_10s": self._abs_mean(time_s, 10.0, "yaw"),
            "abs_pitch_mean_1s": self._abs_mean(time_s, 1.0, "pitch"),
            "abs_pitch_mean_3s": self._abs_mean(time_s, 3.0, "pitch"),
            "abs_pitch_mean_10s": self._abs_mean(time_s, 10.0, "pitch"),
        }
        for grid in DISTRACTION_YAW_GRIDS:
            for window_name, window_s in (("1s", 1.0), ("3s", 3.0), ("10s", 10.0)):
                features[f"yaw_gt_{int(grid)}_{window_name}"] = self._fraction(
                    time_s, window_s, "yaw", grid
                )
        for grid in DISTRACTION_PITCH_GRIDS:
            for window_name, window_s in (("1s", 1.0), ("3s", 3.0), ("10s", 10.0)):
                features[f"pitch_gt_{int(grid)}_{window_name}"] = self._fraction(
                    time_s, window_s, "pitch", grid
                )
        for grid in DISTRACTION_YAW_GRIDS:
            start = self._grid_dwell_start[("yaw", grid)]
            features[f"yaw_dwell_{int(grid)}"] = (
                max(0.0, time_s - start) if start is not None else 0.0
            )
        for grid in DISTRACTION_PITCH_GRIDS:
            start = self._grid_dwell_start[("pitch", grid)]
            features[f"pitch_dwell_{int(grid)}"] = (
                max(0.0, time_s - start) if start is not None else 0.0
            )
        if _finite(self._cur_dyaw_dt):
            features["abs_dyaw_dt"] = abs(self._cur_dyaw_dt)
            features["abs_dpitch_dt"] = abs(self._cur_dpitch_dt)
        else:
            features["abs_dyaw_dt"] = NAN
            features["abs_dpitch_dt"] = NAN

        # Shared causal per-session calibration phase: expanding robust
        # calibration during warm-up, then frozen scale/distribution with slow
        # location drift.  yaw_rel/pitch_rel above keep the original frozen
        # semantics; *_rel_calibrated use the expanding center during warm-up.
        calibration = self.calibrator.calibration_features(
            time_s,
            yaw,
            pitch,
            pose_ok,
            abs_dyaw_dt=features["abs_dyaw_dt"],
            abs_dpitch_dt=features["abs_dpitch_dt"],
        )
        features.update(calibration)
        # Keep the legacy yaw_rel/pitch_rel frozen-feature semantics unchanged.
        features["yaw_rel"] = yaw_rel
        features["pitch_rel"] = pitch_rel
        features["abs_yaw_rel"] = abs(yaw_rel) if _finite(yaw_rel) else NAN
        features["abs_pitch_rel"] = abs(pitch_rel) if _finite(pitch_rel) else NAN

        grace_hold = bool(
            signal.pose_distracted and not signal.yaw_high and not signal.pitch_high
        )
        face_lost_duration = (
            max(0.0, time_s - self._face_lost_start)
            if not face_found and self._face_lost_start is not None
            else 0.0
        )
        features.update(
            {
                "pose_distracted": float(signal.pose_distracted),
                "yaw_high": float(signal.yaw_high),
                "pitch_high": float(signal.pitch_high),
                "grace_hold": float(grace_hold),
                "pose_valid": float(signal.valid),
                "face_found": float(face_found),
                "face_lost_duration_s": float(face_lost_duration),
            }
        )

        # ---------------- D1 enriched causal features ----------------
        ear = self._last_ear
        mar = self._last_mar
        ear_valid = _finite(ear)
        mar_valid = _finite(mar)
        ear_cal = self._ear_calibrator.features(time_s, ear, ear_valid)
        mar_cal = self._mar_calibrator.features(time_s, mar, mar_valid)
        roll = self._geometry["roll"]
        roll_valid = _finite(roll)
        roll_cal = self._roll_calibrator.features(time_s, roll, roll_valid)
        ear_mean_1, ear_min_1 = self._ear_stat(time_s, 1.0)
        ear_mean_3, ear_min_3 = self._ear_stat(time_s, 3.0)
        ear_mean_10, ear_min_10 = self._ear_stat(time_s, 10.0)
        mar_mean_1, mar_max_1, _ = self._mar_stat(time_s, 1.0)
        mar_mean_3, mar_max_3, mar_std_3 = self._mar_stat(time_s, 3.0)
        mar_mean_10, mar_max_10, mar_std_10 = self._mar_stat(time_s, 10.0)
        ear_baseline = ear_cal["center"]
        ear_relative_neutral = (
            float(ear) / float(ear_baseline)
            if ear_valid and _finite(ear_baseline) and float(ear_baseline) > 1e-6
            else NAN
        )
        if not pose_ok:
            for key in self._rel_dwell_start:
                self._rel_dwell_start[key] = None
        features.update({
            "ear": float(ear) if ear_valid else NAN,
            "ear_relative_neutral": ear_relative_neutral,
            "ear_mean_1s": ear_mean_1,
            "ear_min_1s": ear_min_1,
            "ear_mean_3s": ear_mean_3,
            "ear_min_3s": ear_min_3,
            "ear_mean_10s": ear_mean_10,
            "ear_min_10s": ear_min_10,
            "ear_closed": float(
                ear_valid and float(ear) < self.ear_threshold
            ),
            "ear_closed_fraction_1s": self._ear_closed_fraction(time_s, 1.0),
            "ear_closed_fraction_3s": self._ear_closed_fraction(time_s, 3.0),
            "ear_z": ear_cal["z"],
            "ear_warmup_rank": ear_cal["warmup_rank"],
            "ear_baseline": ear_baseline,
            "mar": float(mar) if mar_valid else NAN,
            "mar_mean_1s": mar_mean_1,
            "mar_max_1s": mar_max_1,
            "mar_mean_3s": mar_mean_3,
            "mar_max_3s": mar_max_3,
            "mar_mean_10s": mar_mean_10,
            "mar_max_10s": mar_max_10,
            "mar_std_3s": mar_std_3,
            "mar_std_10s": mar_std_10,
            "mar_z": mar_cal["z"],
            "mar_warmup_rank": mar_cal["warmup_rank"],
            "mar_baseline": mar_cal["center"],
            "ear_valid": float(ear_valid),
            "mar_valid": float(mar_valid),
            "no_face_duration_s": float(face_lost_duration),
        })
        for grid in (0.3, 0.4, 0.5, 0.6):
            features[f"mar_gt_{grid:.1f}_3s"] = self._mar_fraction(
                time_s, 3.0, grid
            )
            features[f"mar_gt_{grid:.1f}_10s"] = self._mar_fraction(
                time_s, 10.0, grid
            )
        dyaw = self._cur_dyaw_dt
        dpitch = self._cur_dpitch_dt
        signed_yaw_rel = calibration["yaw_rel_calibrated"]
        signed_pitch_rel = calibration["pitch_rel_calibrated"]
        yaw_returning = (
            1.0
            if _finite(signed_yaw_rel) and _finite(dyaw)
            and signed_yaw_rel * dyaw < 0.0
            else 0.0
        )
        pitch_returning = (
            1.0
            if _finite(signed_pitch_rel) and _finite(dpitch)
            and signed_pitch_rel * dpitch < 0.0
            else 0.0
        )
        features.update({
            "dyaw_dt": dyaw if _finite(dyaw) else NAN,
            "dpitch_dt": dpitch if _finite(dpitch) else NAN,
            "ddyaw_dt2": self._cur_ddyaw_dt2 if _finite(self._cur_ddyaw_dt2) else NAN,
            "ddpitch_dt2": (
                self._cur_ddpitch_dt2 if _finite(self._cur_ddpitch_dt2) else NAN
            ),
            "yaw_direction_consistency_3s": self._direction_consistency(
                time_s, 3.0, 1
            ),
            "pitch_direction_consistency_3s": self._direction_consistency(
                time_s, 3.0, 2
            ),
            "yaw_returning": yaw_returning,
            "pitch_returning": pitch_returning,
            "yaw_return_speed": (
                float(-math.copysign(1.0, signed_yaw_rel) * dyaw)
                if _finite(signed_yaw_rel) and _finite(dyaw)
                else NAN
            ),
            "pitch_return_speed": (
                float(-math.copysign(1.0, signed_pitch_rel) * dpitch)
                if _finite(signed_pitch_rel) and _finite(dpitch)
                else NAN
            ),
        })
        for grid in (20.0, 30.0, 40.0):
            for window_name, window_s in (("1s", 1.0), ("3s", 3.0), ("10s", 10.0)):
                features[f"yaw_rel_gt_{int(grid)}_{window_name}"] = (
                    self._rel_fraction(time_s, window_s, "yaw", grid)
                )
            start = self._rel_dwell_start[("yaw", grid)]
            features[f"yaw_rel_dwell_{int(grid)}"] = (
                max(0.0, time_s - start) if start is not None else 0.0
            )
        for grid in (15.0, 20.0, 25.0):
            for window_name, window_s in (("1s", 1.0), ("3s", 3.0), ("10s", 10.0)):
                features[f"pitch_rel_gt_{int(grid)}_{window_name}"] = (
                    self._rel_fraction(time_s, window_s, "pitch", grid)
                )
            start = self._rel_dwell_start[("pitch", grid)]
            features[f"pitch_rel_dwell_{int(grid)}"] = (
                max(0.0, time_s - start) if start is not None else 0.0
            )
        geometry_features = {
            "roll": roll if roll_valid else NAN,
            "roll_z": roll_cal["z"],
            "roll_warmup_rank": roll_cal["warmup_rank"],
            "roll_baseline": roll_cal["center"],
        }
        for name in DISTRACTION_GEOMETRY_FEATURES:
            if name not in geometry_features:
                geometry_features[name] = self._geometry.get(name, NAN)
        features.update(geometry_features)

        if self._cur_gaze_valid:
            gaze_x = self._cur_gaze_x
            gaze_y = self._cur_gaze_y
            gaze_fixation_duration = (
                max(0.0, time_s - float(self._gaze_fixation_start))
                if self._gaze_fixation_start is not None else 0.0
            )
            gaze_features = {
                "gaze_valid": 1.0,
                "gaze_x": gaze_x,
                "gaze_y": gaze_y,
                "abs_gaze_x": abs(gaze_x),
                "abs_gaze_y": abs(gaze_y),
                "gaze_radial": self._cur_gaze_radial,
                "gaze_offcentre": self._cur_gaze_offcentre,
                "gaze_saccade_speed": self._cur_gaze_saccade_speed,
                "gaze_fixation_duration_s": gaze_fixation_duration,
            }
        else:
            gaze_features = {
                "gaze_valid": 0.0,
                "gaze_x": NAN,
                "gaze_y": NAN,
                "abs_gaze_x": NAN,
                "abs_gaze_y": NAN,
                "gaze_radial": NAN,
                "gaze_offcentre": NAN,
                "gaze_saccade_speed": NAN,
                "gaze_fixation_duration_s": NAN,
            }
        gaze_features.update({
            "gaze_offcentre_fraction_1s": self._gaze_fraction(time_s, 1.0),
            "gaze_offcentre_fraction_3s": self._gaze_fraction(time_s, 3.0),
            "gaze_offcentre_fraction_10s": self._gaze_fraction(time_s, 10.0),
        })
        features.update(gaze_features)

        # Store previous pose after the snapshot so velocity uses strictly past.
        self._prev_yaw = yaw if pose_ok else None
        self._prev_pitch = pitch if pose_ok else None
        self._prev_time = time_s if pose_ok else None
        return features


# ---------------------------------------------------------------------------
# CNN score features
# ---------------------------------------------------------------------------

CNN_ROLL_FEATURES = tuple(
    f"roll_{stat}_{window}"
    for stat in ("mean", "std", "slope")
    for window in ("1s", "3s", "10s")
)
CNN_BASE_FEATURES = (
    "raw_prob",
    "smooth_prob",
    "score",
    "raw_logit",
    "raw_entropy",
    "score_margin",
) + CNN_ROLL_FEATURES + ("has_eye", "has_mouth", "has_face")
CNN_VIEW_GATE_FEATURES = ("view_gate_face", "view_gate_eye", "view_gate_mouth")


def _rolling_stats(
    history: deque[tuple[float, float]], time_s: float, window: float
) -> tuple[float, float, float]:
    cutoff = time_s - window
    times: list[float] = []
    values: list[float] = []
    for t, value in history:
        if t >= cutoff:
            times.append(t)
            values.append(value)
    if not values:
        return NAN, NAN, 0.0
    mean = sum(values) / len(values)
    if len(values) == 1:
        std = 0.0
    else:
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        std = math.sqrt(max(variance, 0.0))
    return mean, std, _slope(times, values)


class CnnFeatureTracker:
    """Causal per-head CNN score features at the CNN sample cadence."""

    def __init__(self, head: str) -> None:
        if head not in ("drowsy", "yawning", "distracted"):
            raise ValueError(f"unknown head: {head!r}")
        self.head = head
        self._raw_hist: deque[tuple[float, float]] = deque()
        self._first_time: float | None = None

    def update(
        self,
        time_s: float,
        *,
        raw_prob: float,
        smooth_prob: float,
        score: float,
        threshold: float,
        has_eye: bool,
        has_mouth: bool,
        has_face: bool,
        view_gates: Sequence[float] | None = None,
    ) -> dict[str, float]:
        time_s = float(time_s)
        if self._first_time is None:
            self._first_time = time_s
        raw_prob = _f(raw_prob)
        smooth_prob = _f(smooth_prob)
        score = _f(score)
        threshold = _f(threshold)
        if _finite(raw_prob):
            self._raw_hist.append((time_s, float(raw_prob)))
        cutoff = time_s - 10.0
        while self._raw_hist and self._raw_hist[0][0] < cutoff:
            self._raw_hist.popleft()

        features: dict[str, float] = {
            "raw_prob": raw_prob if _finite(raw_prob) else NAN,
            "smooth_prob": smooth_prob if _finite(smooth_prob) else NAN,
            "score": score if _finite(score) else NAN,
            "raw_logit": logit(raw_prob) if _finite(raw_prob) else NAN,
            "raw_entropy": binary_entropy(raw_prob) if _finite(raw_prob) else NAN,
            "score_margin": score - threshold if _finite(score) and _finite(threshold) else NAN,
            "has_eye": float(bool(has_eye)),
            "has_mouth": float(bool(has_mouth)),
            "has_face": float(bool(has_face)),
        }
        for window_name, window_s in (("1s", 1.0), ("3s", 3.0), ("10s", 10.0)):
            mean, std, slope = _rolling_stats(self._raw_hist, time_s, window_s)
            features[f"roll_mean_{window_name}"] = mean
            features[f"roll_std_{window_name}"] = std
            features[f"roll_slope_{window_name}"] = slope
        if self.head == "distracted":
            gates = list(view_gates or [1.0 / 3.0] * 3)
            while len(gates) < 3:
                gates.append(1.0 / 3.0)
            features["view_gate_face"] = float(gates[0])
            features["view_gate_eye"] = float(gates[1])
            features["view_gate_mouth"] = float(gates[2])
        return features


class GateHistoryTracker:
    """Causal recent-history / flip / session-context gate features."""

    def __init__(self) -> None:
        self._first_time: float | None = None
        self._cnn_hist: deque[tuple[float, float, bool]] = deque()
        self._rule_hist: deque[tuple[float, float, bool]] = deque()
        self._last_confirm_time: float | None = None
        self._flip_times: deque[float] = deque()
        self._last_disagree: bool | None = None

    def update(
        self,
        time_s: float,
        *,
        p_cnn: float,
        p_rule: float,
        rule_valid: bool,
    ) -> dict[str, float]:
        time_s = float(time_s)
        if self._first_time is None:
            self._first_time = time_s
        p_cnn = _f(p_cnn)
        p_rule = _f(p_rule)
        valid = bool(rule_valid)
        if _finite(p_cnn):
            self._cnn_hist.append((time_s, float(p_cnn), bool(p_cnn >= 0.5)))
        if valid and _finite(p_rule):
            self._rule_hist.append((time_s, float(p_rule), bool(p_rule >= 0.5)))
            if p_rule >= 0.5:
                self._last_confirm_time = time_s
        cutoff = time_s - 10.0
        while self._cnn_hist and self._cnn_hist[0][0] < cutoff:
            self._cnn_hist.popleft()
        while self._rule_hist and self._rule_hist[0][0] < cutoff:
            self._rule_hist.popleft()

        disagree = bool(
            valid and _finite(p_cnn) and _finite(p_rule)
            and ((p_cnn >= 0.5) != (p_rule >= 0.5))
        )
        if self._last_disagree is not None and disagree != self._last_disagree:
            self._flip_times.append(time_s)
        self._last_disagree = disagree
        while self._flip_times and self._flip_times[0] < cutoff:
            self._flip_times.popleft()

        def frac(history, window_s: float, index: int = 2) -> float:
            c = time_s - window_s
            entries = [entry[index] for entry in history if entry[0] >= c]
            return sum(1 for value in entries if value) / len(entries) if entries else 0.0

        def flips(window_s: float) -> float:
            c = time_s - window_s
            return float(sum(1 for t in self._flip_times if t >= c))

        elapsed = time_s - self._first_time
        time_since = (
            min(max(0.0, time_s - self._last_confirm_time), 120.0)
            if self._last_confirm_time is not None
            else 120.0
        )
        return {
            "rule_fire_3s": frac(self._rule_hist, 3.0),
            "rule_fire_10s": frac(self._rule_hist, 10.0),
            "cnn_fire_3s": frac(self._cnn_hist, 3.0),
            "cnn_fire_10s": frac(self._cnn_hist, 10.0),
            "time_since_rule_confirm": time_since,
            "flips_3s": flips(3.0),
            "flips_10s": flips(10.0),
            "session_time_s": max(0.0, elapsed),
            "warmup_frac": min(max(0.0, elapsed) / 60.0, 1.0),
        }


# ---------------------------------------------------------------------------
# Gate feature assembly and metadata
# ---------------------------------------------------------------------------

GATE_CNN_FEATURES = (
    "cnn_prob",
    "cnn_logit",
    "cnn_uncertainty",
    "cnn_prob_margin",
    "cnn_raw_prob",
    "cnn_raw_logit",
    "cnn_raw_entropy",
    "cnn_smooth_prob",
    "cnn_score",
    "cnn_score_margin",
    "has_eye",
    "has_mouth",
    "has_face",
) + CNN_VIEW_GATE_FEATURES
GATE_HISTORY_FEATURES = CNN_ROLL_FEATURES + (
    "rule_fire_3s",
    "rule_fire_10s",
    "cnn_fire_3s",
    "cnn_fire_10s",
    "time_since_rule_confirm",
    "flips_3s",
    "flips_10s",
    "session_time_s",
    "warmup_frac",
)
GATE_RULE_FEATURES = ("rule_prob", "rule_logit", "rule_confidence")
GATE_VALIDITY_FEATURES = ("rule_valid",)
GATE_AGREEMENT_FEATURES = (
    "disagreement_abs",
    "disagreement_signed",
    "agreement",
    "cnn_unc_x_rule_strength",
    "agree_x_rule_valid",
)
GATE_INTERACTION_FEATURES = ("cnn_unc_x_rule_prob",)


def gate_feature_groups(head: str) -> dict[str, list[str]]:
    """Ordered gate features and their ablation groups for one head."""
    include_views = head == "distracted"
    cnn = [name for name in GATE_CNN_FEATURES
           if include_views or not name.startswith("view_gate_")]
    groups: dict[str, list[str]] = {
        "cnn": cnn,
        "history": list(GATE_HISTORY_FEATURES),
        "rule": list(GATE_RULE_FEATURES),
        "validity": list(GATE_VALIDITY_FEATURES),
        "agreement": list(GATE_AGREEMENT_FEATURES),
        "interaction": list(GATE_INTERACTION_FEATURES),
    }
    return groups


def gate_feature_names(head: str) -> list[str]:
    groups = gate_feature_groups(head)
    return [
        name
        for group in ("cnn", "history", "rule", "validity", "agreement", "interaction")
        for name in groups[group]
    ]


def gate_feature_group_map(head: str) -> dict[str, str]:
    output: dict[str, str] = {}
    for group, names in gate_feature_groups(head).items():
        for name in names:
            output[name] = group
    return output


def is_multiscale_gate_feature(name: str) -> bool:
    markers = ("_1s", "_3s", "_10s", "_30s")
    return any(marker in name for marker in markers)


def apply_feature_mask(
    names: Sequence[str],
    values: Sequence[float],
    keep_names: Sequence[str],
) -> list[float]:
    """Select standardized feature values by ordered names."""
    lookup = dict(zip(names, values))
    return [float(lookup.get(name, NAN)) for name in keep_names]


def assemble_gate_features(
    head: str,
    cnn_features: Mapping[str, float],
    history_features: Mapping[str, float],
    *,
    p_cnn: float,
    p_rule: float,
    rule_valid: bool,
    score_threshold_margin: float | None = None,
) -> dict[str, float]:
    """Assemble the full gate feature dictionary at one sample."""
    valid_float = 1.0 if rule_valid else 0.0
    p_cnn = min(max(float(p_cnn), 1e-6), 1.0 - 1e-6)
    p_rule = min(max(float(p_rule), 1e-6), 1.0 - 1e-6)
    cnn_unc = binary_entropy(p_cnn)
    rule_strength = abs(2.0 * p_rule - 1.0)
    agreement = 1.0 if (p_cnn >= 0.5) == (p_rule >= 0.5) else 0.0
    features: dict[str, float] = {
        "cnn_prob": p_cnn,
        "cnn_logit": logit(p_cnn),
        "cnn_uncertainty": cnn_unc,
        "cnn_prob_margin": p_cnn - 0.5,
        "cnn_raw_prob": cnn_features.get("raw_prob", NAN),
        "cnn_raw_logit": cnn_features.get("raw_logit", NAN),
        "cnn_raw_entropy": cnn_features.get("raw_entropy", NAN),
        "cnn_smooth_prob": cnn_features.get("smooth_prob", NAN),
        "cnn_score": cnn_features.get("score", NAN),
        "cnn_score_margin": (
            float(score_threshold_margin)
            if score_threshold_margin is not None
            else cnn_features.get("score_margin", NAN)
        ),
        "has_eye": cnn_features.get("has_eye", 0.0),
        "has_mouth": cnn_features.get("has_mouth", 0.0),
        "has_face": cnn_features.get("has_face", 0.0),
        "rule_prob": p_rule,
        "rule_logit": logit(p_rule),
        "rule_confidence": rule_strength,
        "rule_valid": valid_float,
        "disagreement_abs": abs(p_cnn - p_rule),
        "disagreement_signed": p_cnn - p_rule,
        "agreement": agreement,
        "cnn_unc_x_rule_strength": cnn_unc * rule_strength,
        "agree_x_rule_valid": agreement * valid_float,
        "cnn_unc_x_rule_prob": cnn_unc * p_rule,
    }
    if head == "distracted":
        features["view_gate_face"] = cnn_features.get("view_gate_face", NAN)
        features["view_gate_eye"] = cnn_features.get("view_gate_eye", NAN)
        features["view_gate_mouth"] = cnn_features.get("view_gate_mouth", NAN)
    for name in GATE_HISTORY_FEATURES:
        features[name] = history_features.get(name, NAN)
    return features


def gate_features_from_trackers(
    head: str,
    cnn_features: Mapping[str, float],
    history_features: Mapping[str, float],
    *,
    p_cnn: float,
    p_rule: float,
    rule_valid: bool,
) -> dict[str, float]:
    return assemble_gate_features(
        head,
        cnn_features,
        history_features,
        p_cnn=p_cnn,
        p_rule=p_rule,
        rule_valid=rule_valid,
    )


__all__ = [
    "CNN_BASE_FEATURES",
    "CNN_ROLL_FEATURES",
    "CNN_VIEW_GATE_FEATURES",
    "CausalPoseCalibrator",
    "CausalScalarCalibrator",
    "CnnFeatureTracker",
    "PoseCalibrationFallback",
    "fit_pose_fallback",
    "DISTRACTION_EAR_FEATURES",
    "DISTRACTION_MAR_FEATURES",
    "DISTRACTION_GAZE_FEATURES",
    "DISTRACTION_DYNAMICS_FEATURES",
    "DISTRACTION_REL_THRESHOLD_FEATURES",
    "DISTRACTION_GEOMETRY_FEATURES",
    "DISTRACTION_VALIDITY_FEATURES",
    "DISTRACTION_ENRICHED_FEATURES",
    "DROWSINESS_TIME_PERCLOS_FEATURES",
    "DROWSINESS_INDEPENDENT_FEATURES",
    "DROWSINESS_BLINK_EDGE_FEATURES",
    "DROWSINESS_ENRICHED_FEATURES",
    "DISTRACTION_CUE_FEATURES",
    "DISTRACTION_CALIBRATION_FEATURES",
    "DISTRACTION_DWELL_FEATURES",
    "DISTRACTION_FEATURES",
    "DISTRACTION_GRID_FEATURES",
    "DISTRACTION_LIVE_RULE_FEATURES",
    "DISTRACTION_RULE_FEATURES",
    "DISTRACTION_V2_RULE_FEATURES",
    "DISTRACTION_VELOCITY_FEATURES",
    "DROWSINESS_RULE_FEATURES",
    "DROWSINESS_V2_RULE_FEATURES",
    "DistractionRuleFeatureExtractor",
    "DrowsinessRuleFeatureExtractor",
    "GATE_AGREEMENT_FEATURES",
    "GATE_CNN_FEATURES",
    "GATE_HISTORY_FEATURES",
    "GATE_INTERACTION_FEATURES",
    "GATE_RULE_FEATURES",
    "GATE_VALIDITY_FEATURES",
    "GateHistoryTracker",
    "apply_feature_mask",
    "assemble_gate_features",
    "binary_entropy",
    "gate_feature_group_map",
    "gate_feature_groups",
    "gate_feature_names",
    "gate_features_from_trackers",
    "is_multiscale_gate_feature",
    "is_multiscale_rule_feature",
    "logit",
    "sigmoid",
]
