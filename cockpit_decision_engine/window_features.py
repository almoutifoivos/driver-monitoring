from __future__ import annotations
from bisect import bisect_left, bisect_right
from typing import Iterable
import numpy as np
DEFAULT_WINDOW_S = 10.0
RECENT_S = 5.0
RECENT_HZ = 2.0
SIGNALS = {
    "ear": "eye aspect ratio; shrinks toward zero as the eyelids close",
    "mar": "mouth aspect ratio; grows as the mouth opens",
    "yaw_deg": "head yaw in degrees, deviation from the session forward baseline",
    "pitch_deg": "head pitch in degrees",
}
def _column(rows: list[dict], field: str, subtract: float = 0.0) -> np.ndarray:
    values = np.empty(len(rows), dtype=np.float64)
    for index, row in enumerate(rows):
        raw = row.get(field)
        try:
            value = float(raw) if raw not in (None, "") else np.nan
        except (TypeError, ValueError):
            value = np.nan
        values[index] = value - subtract if value == value else np.nan
    return values
def _stats(values: np.ndarray, seconds: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {
            "mean": 0.0,
            "min": 0.0,
            "max": 0.0,
            "std": 0.0,
            "p10": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "slope_per_s": 0.0,
        }
    p10, p50, p90 = np.percentile(finite, [10, 50, 90])
    slope = 0.0
    mask = np.isfinite(values)
    if mask.sum() >= 2 and np.ptp(seconds[mask]) > 0:
        slope = float(np.polyfit(seconds[mask], values[mask], 1)[0])
    return {
        "mean": round(float(finite.mean()), 4),
        "min": round(float(finite.min()), 4),
        "max": round(float(finite.max()), 4),
        "std": round(float(finite.std()), 4),
        "p10": round(float(p10), 4),
        "p50": round(float(p50), 4),
        "p90": round(float(p90), 4),
        "slope_per_s": round(slope, 5),
    }
class WindowSource:
    def __init__(self, rows: Iterable[dict], baseline_yaw: float = 0.0) -> None:
        ordered = sorted(rows, key=lambda row: int(float(row.get("frame", 0))))
        self.rows = ordered
        self.frames = np.array(
            [int(float(row.get("frame", 0))) for row in ordered], dtype=np.int64
        )
        self.ear = _column(ordered, "ear")
        self.mar = _column(ordered, "mar")
        self.yaw = _column(ordered, "yaw", subtract=baseline_yaw)
        self.pitch = _column(ordered, "pitch")
        self.baseline_yaw = baseline_yaw
    def at(
        self,
        frame: int,
        fps: float,
        window_s: float = DEFAULT_WINDOW_S,
        recent_s: float = RECENT_S,
        recent_hz: float = RECENT_HZ,
    ) -> dict:
        frame = int(frame)
        hi = int(bisect_right(self.frames, frame))
        lo = int(bisect_left(self.frames, frame - round(window_s * fps)))
        n = hi - lo
        span_s = max(0.0, round(n / fps, 3))
        seconds = (self.frames[lo:hi] - frame) / float(fps) if n else np.array([])
        payload: dict = {
            "window": {
                "duration_s": round(float(window_s), 2),
                "available_s": span_s,
                "fps": round(float(fps), 2),
                "face_frames": n,
                "face_coverage": round(min(1.0, n / (window_s * fps)), 3),
            }
        }
        for name, values in (
            ("ear", self.ear),
            ("mar", self.mar),
            ("yaw_deg", self.yaw),
            ("pitch_deg", self.pitch),
        ):
            payload[name] = _stats(values[lo:hi], seconds) if n else _stats(
                np.array([]), np.array([])
            )
        points = max(2, int(round(recent_s * recent_hz)))
        recent_hi = int(bisect_right(self.frames, frame))
        recent_lo = int(bisect_left(self.frames, frame - round(recent_s * fps)))
        if recent_hi > recent_lo:
            picks = np.linspace(recent_lo, recent_hi - 1, points).round().astype(int)
            ear_recent = [
                None if not np.isfinite(v) else round(float(v), 4)
                for v in self.ear[picks]
            ]
            mar_recent = [
                None if not np.isfinite(v) else round(float(v), 4)
                for v in self.mar[picks]
            ]
        else:
            ear_recent = [None] * points
            mar_recent = [None] * points
        payload["recent"] = {
            "seconds": round(float(recent_s), 2),
            "ear": ear_recent,
            "mar": mar_recent,
        }
        return payload
def flatten_payload(payload: dict) -> list[float]:
    flat: list[float] = []
    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key in node:
                walk(node[key])
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item)
        elif isinstance(node, bool):
            flat.append(1.0 if node else 0.0)
        elif isinstance(node, (int, float)):
            flat.append(float(node))
        elif node is None:
            flat.append(0.0)
        else:
            try:
                flat.append(float(node))
            except (TypeError, ValueError):
                flat.append(0.0)
    walk(payload)
    return flat
