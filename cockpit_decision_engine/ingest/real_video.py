"""Real DMD-video adapter.

The extracted window CSV contains the output of the actual deep-learning
checkpoints and the actual MediaPipe geometry pipeline.  This module maps those
rows into the decision-engine schema.

Only the DMS stream is real.  DMD recordings do not include a CAN bus, so the
vehicle speed and lane-departure context are scenario overlays (stated in every
report and provenance block).
"""

from __future__ import annotations

import csv
import statistics
import subprocess
from pathlib import Path

from .. import config


def _float(value, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def compute_yaw_baseline() -> float:
    """Median yaw of the first 10 s of the full-session rule CSV."""

    if not config.FULL_RULE_CSV.is_file():
        return config.DEFAULT_YAW_BASELINE_DEG
    with config.FULL_RULE_CSV.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    values = [
        _float(row.get("yaw"), float("nan"))
        for row in rows[:300]
        if row.get("yaw") not in (None, "")
    ]
    values = [value for value in values if value == value]  # drop NaN
    if not values:
        return config.DEFAULT_YAW_BASELINE_DEG
    return round(statistics.median(values), 2)


def _load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _merge_full_csvs(
    start_s: float | None = None, end_s: float | None = None
) -> list[dict]:
    """Fallback: merge the full-session CSVs that already exist in the repo."""

    cnn_rows = {int(row["frame"]): row for row in _load_csv(config.FULL_CNN_CSV)}
    merged: list[dict] = []
    for rule in _load_csv(config.FULL_RULE_CSV):
        time_s = _float(rule.get("time_s"), float("nan"))
        if time_s != time_s:
            continue
        if start_s is not None and time_s < start_s:
            continue
        if end_s is not None and time_s > end_s:
            continue
        cnn = cnn_rows.get(int(rule["frame"]), {})
        merged.append(
            {
                "frame": rule["frame"],
                "time_s": rule["time_s"],
                "ear": rule.get("ear"),
                "mar": rule.get("mar"),
                "pitch": rule.get("pitch"),
                "yaw": rule.get("yaw"),
                "perclos": rule.get("perclos"),
                "distracted": rule.get("distracted"),
                "rule_state": rule.get("state"),
                "cnn_state": cnn.get("cnn_state"),
                "p_closed": cnn.get("p_closed"),
                "p_drowsy": cnn.get("p_drowsy"),
                "p_yawning": cnn.get("p_yawning"),
                "p_distracted": cnn.get("p_distracted"),
                "closed_s": cnn.get("closed_s"),
            }
        )
    return merged


def ensure_real_data(force: bool = False) -> None:
    """Run the venv-dl extractor if the three window CSVs are missing."""

    missing = [
        key
        for key in config.REAL_SCENARIOS
        if not (config.REAL_DATA_DIR / f"{key}.csv").is_file()
    ]
    if not missing and not force:
        return
    python = config.THESIS_ROOT / "venv-dl" / "Scripts" / "python.exe"
    if not python.is_file():
        raise FileNotFoundError(
            f"venv-dl not found at {python}; cannot re-extract {missing}"
        )
    command = [
        str(python),
        str(config.PACKAGE_DIR / "ingest" / "extract.py"),
        "--name",
        "all",
    ]
    if force:
        command.append("--force")
    print(f"[real-video] extracting windows: {missing or 'all (forced)'}")
    result = subprocess.run(command, cwd=str(config.THESIS_ROOT), text=True)
    if result.returncode != 0:
        raise RuntimeError("Real-video extraction failed; see output above.")


def _scenario_rows(key: str) -> list[dict]:
    scenario = config.REAL_SCENARIOS[key]
    window_path = config.REAL_DATA_DIR / f"{key}.csv"
    if window_path.is_file():
        rows = _load_csv(window_path)
    elif config.FULL_RULE_CSV.is_file() and config.FULL_CNN_CSV.is_file():
        rows = _merge_full_csvs(
            scenario["window_start_s"],
            scenario["window_start_s"] + scenario["window_duration_s"],
        )
    else:
        raise FileNotFoundError(
            f"No real data for scenario {key}. Run the extractor:\n"
            f"  venv-dl\\Scripts\\python.exe {config.PACKAGE_DIR / 'ingest' / 'extract.py'} --name all"
        )
    return rows


def _to_tick(row: dict, key: str, baseline: float) -> dict:
    scenario = config.REAL_SCENARIOS[key]
    raw_yaw = _float(row.get("yaw"), 0.0)
    yaw_deviation = round(raw_yaw - baseline, 3)
    geometry_distracted = abs(yaw_deviation) >= config.YAW_DISTRACTION_DEG
    raw_cnn_state = str(row.get("cnn_state") or "unknown").strip().lower()
    fused_state = "distracted" if geometry_distracted else raw_cnn_state

    dms = {
        "ear": round(_float(row.get("ear")), 4),
        "mar": round(_float(row.get("mar")), 4),
        "perclos": round(_float(row.get("perclos")), 4),
        "microsleep_duration_sec": round(_float(row.get("closed_s")), 3),
        "head_pose_yaw": yaw_deviation,
        "cnn_face_state": fused_state,
        "cnn_eye_closed_prob": round(_float(row.get("p_closed")), 4),
        "cnn_mouth_yawn_prob": round(_float(row.get("p_yawning")), 4),
        "cnn_drowsy_prob": round(_float(row.get("p_drowsy")), 4),
        "cnn_distracted_prob": round(_float(row.get("p_distracted")), 4),
        "geometry_distracted": geometry_distracted,
        "raw_head_pose_yaw": raw_yaw,
        "cnn_state_raw": raw_cnn_state,
    }
    telemetry = {
        "vehicle_speed_kmh": float(scenario["vehicle_speed_kmh"]),
        "lane_departure_warning": bool(scenario["lane_departure_warning"]),
        "time_of_day": config.REAL_TIME_OF_DAY,
    }
    return {
        "time_s": round(_float(row.get("time_s")), 3),
        "frame": int(float(row.get("frame", 0))),
        "dms": dms,
        "telemetry": telemetry,
    }


def get_real_scenario(key: str, *, baseline: float | None = None) -> dict:
    key = key.upper()
    if key not in config.REAL_SCENARIOS:
        raise KeyError(f"Unknown real scenario {key}")
    scenario = config.REAL_SCENARIOS[key]
    baseline = compute_yaw_baseline() if baseline is None else baseline
    rows = _scenario_rows(key)
    ticks = [_to_tick(row, key, baseline) for row in rows]
    if not ticks:
        raise RuntimeError(f"No usable frames for real scenario {key}")

    anchor = min(ticks, key=lambda tick: abs(tick["time_s"] - scenario["anchor_s"]))
    window_csv = config.REAL_DATA_DIR / f"{key}.csv"
    provenance = {
        "video": str(config.REAL_VIDEO),
        "session": config.REAL_SESSION_ID,
        "window_csv": str(window_csv) if window_csv.is_file() else "full-session fallback",
        "window_start_s": scenario["window_start_s"],
        "window_duration_s": scenario["window_duration_s"],
        "anchor_s": anchor["time_s"],
        "frame": anchor["frame"],
        "yaw_baseline_deg": baseline,
        "telemetry_note": "speed/lane are scenario overlays; DMD has no CAN bus",
        "cnn_checkpoint": str(config.REAL_CNN_CHECKPOINT),
        "eye_checkpoint": str(config.REAL_EYE_CHECKPOINT),
    }
    return {
        "key": key,
        "name": scenario["name"],
        "source": "real_video",
        "dms": anchor["dms"],
        "telemetry": anchor["telemetry"],
        "anchor": anchor,
        "ticks": ticks,
        "expected": {
            "risk": scenario["expected_risk"],
            "hud": scenario["expected_hud"],
            "suppression": scenario["expected_suppression"],
            "hard_override": key == "C",
        },
        "provenance": provenance,
    }


def timeline_ticks(scenario: dict) -> list[dict]:
    """One decision tick per second across the real window."""

    ticks = scenario["ticks"]
    start = ticks[0]["time_s"]
    end = ticks[-1]["time_s"]
    selected: list[dict] = []
    target = start + config.REAL_TICK_SECONDS / 2.0
    while target <= end:
        selected.append(min(ticks, key=lambda tick: abs(tick["time_s"] - target)))
        target += config.REAL_TICK_SECONDS
    # Always include the anchor frame.
    anchor = scenario["anchor"]
    if all(tick["frame"] != anchor["frame"] for tick in selected):
        selected.append(anchor)
        selected.sort(key=lambda tick: tick["time_s"])
    return selected
