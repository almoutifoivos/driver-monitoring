"""Build the causal rule-feature store for the reliability-gated hybrid.

Outputs (under ``deep-learning-model/experiments/hybrid/rgh/features/``):

* ``drowsiness_rule_fold{k}.npz`` for k = 1..5: native-rate EAR/MAR/PERCLOS/
  yawn/timing features sampled at every drowsiness manifest row, using that
  fold's frozen rule thresholds.  Rule cue flags therefore match the fold's
  deployed rule monitor.
* ``distraction_rule.npz``: native-rate yaw/pitch/dwell/velocity/geometry and
  iris/gaze features sampled at every distraction/gaze manifest row
  (thresholds are global and identical across folds).
* ``distraction_live_rule_fold{k}.npz``: pose, mouth and combined alarms of the
  live rule system (``hybrid.rule_live.RuleBasedSystem``) at the same rows,
  plus ``reported``, its distraction output without the live-only yawn
  suppression, which is the version reported for the rule-based system.

Every feature is causal: the native stream is replayed frame by frame in order
and only current/past values enter the rolling windows, dwell timers, baseline
estimates and monitors.

Run from the repository root with the rule-based environment::

    .\\venv\\Scripts\\python.exe src\\rgh_build_features.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np

THESIS_ROOT = Path(__file__).resolve().parents[1]
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
for _path in (str(THESIS_ROOT), str(THESIS_ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from hybrid import (  # noqa: E402
    DISTRACTION_RULE_FEATURES,
    DROWSINESS_RULE_FEATURES,
    load_config,
)
from hybrid.features import (  # noqa: E402
    DISTRACTION_GAZE_FEATURES,
    DISTRACTION_LIVE_RULE_FEATURES,
    DistractionRuleFeatureExtractor,
    DrowsinessRuleFeatureExtractor,
)
from hybrid.hybrid_live import live_distraction_params, live_rule_features  # noqa: E402
from hybrid.rule_live import MouthActivityMonitor, RuleBasedSystem  # noqa: E402

DEFAULT_CONFIG = DEEP_ROOT / "experiments" / "hybrid" / "config.json"
DEFAULT_OUT = DEEP_ROOT / "experiments" / "hybrid" / "rgh" / "features"
MANIFEST_PATH = DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "manifest.csv"
FOLDS_PATH = DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "folds.json"
DROWSY_CACHE = DEEP_ROOT / "outputs" / "rule_based_cv" / "native"
DISTRACTION_CACHE = DEEP_ROOT / "outputs" / "rule_based_cv" / "distraction" / "native"
POSE_FEATURES_PATH = (
    DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "features"
    / "pose_features.npy"
)
POSE_INDICES_PATH = (
    DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "features"
    / "pose_indices.npy"
)
GAZE_FEATURES_PATH = (
    DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "features"
    / "gaze_features.npy"
)
GAZE_INDICES_PATH = (
    DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "features"
    / "gaze_indices.npy"
)

INT_FIELDS = {
    "frame_index", "y_drowsy", "y_yawning", "y_distracted", "m_state",
    "m_distraction", "m_drowsy", "m_yawning", "m_yawning_loose", "m_distracted",
    "native_label", "in_yawn", "face_found", "mar_available", "v2_valid",
    "glasses", "annotation_type_is_meta", "fold", "y_eye_closed", "m_eye_closed",
}
FLOAT_FIELDS = {"timestamp", "ear", "mar"}


def safe_name(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_") or "item"


def typed_row(raw: dict) -> dict:
    row = dict(raw)
    for key in INT_FIELDS:
        if key in row:
            value = row.get(key, "")
            row[key] = int(float(value)) if value not in ("", None) else 0
    for key in FLOAT_FIELDS:
        value = row.get(key, "")
        row[key] = float(value) if value not in ("", None) else float("nan")
    return row


def load_manifest() -> list[dict]:
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as handle:
        return [typed_row(row) for row in csv.DictReader(handle)]


def _read_native(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: int(row["frame"]))
    return rows


def _float_or_nan(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")


def build_drowsiness_features(
    rows: list[dict], config, out_dir: Path, folds: Sequence[int]
) -> None:
    drowsy_rows = [
        (index, row) for index, row in enumerate(rows)
        if row["annotation_type"] == "drowsiness" and row["v2_valid"] == 1
    ]
    drowsy_rows.sort(key=lambda item: (
        item[1]["driver"], item[1]["session"], item[1]["frame_index"]
    ))
    row_ids = np.asarray([index for index, _ in drowsy_rows], dtype=np.int32)
    grouped: dict[tuple[str, str], list[tuple[int, dict]]] = defaultdict(list)
    for position, (_, row) in enumerate(drowsy_rows):
        grouped[(row["driver"], row["session"])].append((position, row))

    feature_names = tuple(DROWSINESS_RULE_FEATURES)
    for fold in folds:
        started = time.time()
        values = np.full((len(drowsy_rows), len(feature_names)), np.nan, dtype=np.float32)
        for (driver, session), session_rows in sorted(grouped.items()):
            # Each session is an independent stream: fresh baseline/history.
            extractor: DrowsinessRuleFeatureExtractor = config.new_drowsiness_extractor(
                fold, fps=29.76
            )
            stem = re.sub(r"_rgb_ann_drowsiness$", "", session.rsplit("/", 1)[-1])
            cache_path = DROWSY_CACHE / f"{safe_name(driver)}__{safe_name(stem)}.csv"
            if not cache_path.is_file():
                raise SystemExit(f"missing drowsiness native cache: {cache_path}")
            native = _read_native(cache_path)
            by_frame = {
                int(row["frame_index"]): position
                for position, row in session_rows
            }
            found = 0
            for native_row in native:
                frame = int(native_row["frame"])
                position = by_frame.get(frame)
                emit = position is not None
                snapshot = extractor.update(
                    _float_or_nan(native_row.get("time_s")),
                    _float_or_nan(native_row.get("ear")),
                    _float_or_nan(native_row.get("mar")),
                    emit=emit,
                )
                if emit and snapshot is not None:
                    values[position] = [
                        snapshot[name] for name in feature_names
                    ]
                    found += 1
            if found != len(session_rows):
                raise SystemExit(
                    f"drowsiness cache {cache_path.name} is missing "
                    f"{len(session_rows) - found} manifest row(s)"
                )
        out = out_dir / f"drowsiness_rule_fold{fold}.npz"
        np.savez_compressed(
            out,
            row_ids=row_ids,
            feature_names=np.asarray(feature_names, dtype="U64"),
            values=values,
        )
        print(
            f"drowsiness fold {fold}: {values.shape[0]} rows x "
            f"{values.shape[1]} features in {time.time() - started:.1f}s -> {out.name}",
            flush=True,
        )


def distraction_rows(rows: list[dict]) -> list[tuple[int, dict]]:
    """(manifest row id, row) of every distraction row, in store order."""
    dist_rows = [
        (index, row) for index, row in enumerate(rows)
        if row["m_distracted"] == 1 and row["v2_valid"] == 1
    ]
    dist_rows.sort(key=lambda item: (
        item[1]["driver"], item[1]["session"], item[1]["frame_index"]
    ))
    return dist_rows


def build_live_rule_features(fold: int, out_dir: Path) -> str:
    """Replay the live rule system of one fold over every distraction session."""
    started = time.time()
    dist_rows = distraction_rows(load_manifest())
    grouped: dict[tuple[str, str], dict[int, int]] = defaultdict(dict)
    for position, (_, row) in enumerate(dist_rows):
        grouped[(row["driver"], row["session"])][int(row["frame_index"])] = position

    params = live_distraction_params(fold)
    values = np.full(
        (len(dist_rows), len(DISTRACTION_LIVE_RULE_FEATURES)), np.nan,
        dtype=np.float32,
    )
    reported = np.zeros(len(dist_rows), dtype=bool)
    for (driver, session), by_frame in sorted(grouped.items()):
        stem = session.rsplit("/", 1)[-1]
        cache_path = DISTRACTION_CACHE / f"{safe_name(driver)}__{safe_name(stem)}.csv"
        if not cache_path.is_file():
            raise SystemExit(f"missing distraction native cache: {cache_path}")
        system = RuleBasedSystem(fold)
        unsuppressed_mouth = MouthActivityMonitor(
            params["mouth_z_threshold"], params["mouth_hold_s"],
            params["mouth_min_duration_s"],
        )
        found = 0
        for native_row in _read_native(cache_path):
            time_s = _float_or_nan(native_row.get("time_s"))
            face_found = bool(int(float(native_row.get("face_found", 0) or 0)))
            mar = _float_or_nan(native_row.get("mar")) if face_found else float("nan")
            output = system.update(
                time_s, face_found=face_found,
                ear=_float_or_nan(native_row.get("ear")), mar=mar,
                yaw=_float_or_nan(native_row.get("yaw")),
                pitch=_float_or_nan(native_row.get("pitch")),
            )
            mouth = unsuppressed_mouth.update(time_s, mar)
            position = by_frame.get(int(native_row["frame"]))
            if position is not None:
                cues = live_rule_features(output)
                values[position] = [
                    cues[name] for name in DISTRACTION_LIVE_RULE_FEATURES
                ]
                reported[position] = bool(output.pose.raw_state or mouth)
                found += 1
        if found != len(by_frame):
            raise SystemExit(
                f"distraction cache {cache_path.name} is missing "
                f"{len(by_frame) - found} manifest row(s)"
            )
    out = out_dir / f"distraction_live_rule_fold{fold}.npz"
    np.savez_compressed(
        out,
        row_ids=np.asarray([index for index, _ in dist_rows], dtype=np.int32),
        feature_names=np.asarray(DISTRACTION_LIVE_RULE_FEATURES, dtype="U64"),
        values=values,
        reported=reported,
    )
    return (
        f"live rules fold {fold}: {len(values)} rows in "
        f"{time.time() - started:.1f}s -> {out.name}"
    )


def build_distraction_features(rows: list[dict], config, out_dir: Path) -> None:
    dist_rows = distraction_rows(rows)
    row_ids = np.asarray([index for index, _ in dist_rows], dtype=np.int32)
    grouped: dict[tuple[str, str], list[tuple[int, dict]]] = defaultdict(list)
    for position, (_, row) in enumerate(dist_rows):
        grouped[(row["driver"], row["session"])].append((position, row))

    feature_names = tuple(DISTRACTION_RULE_FEATURES)
    pose_lookup: dict[int, np.ndarray] = {}
    if POSE_FEATURES_PATH.is_file() and POSE_INDICES_PATH.is_file():
        pose_values = np.load(POSE_FEATURES_PATH)
        pose_indices = np.load(POSE_INDICES_PATH)
        pose_lookup = {
            int(index): pose_values[position]
            for position, index in enumerate(pose_indices)
        }
        print(
            f"loaded cached pose geometry for {len(pose_lookup)} rows",
            flush=True,
        )
    gaze_lookup: dict[int, np.ndarray] = {}
    if GAZE_FEATURES_PATH.is_file() and GAZE_INDICES_PATH.is_file():
        gaze_values = np.load(GAZE_FEATURES_PATH)
        gaze_indices = np.load(GAZE_INDICES_PATH)
        gaze_lookup = {
            int(index): gaze_values[position]
            for position, index in enumerate(gaze_indices)
        }
        print(
            f"loaded cached gaze/iris coordinates for {len(gaze_lookup)} rows",
            flush=True,
        )
    started = time.time()
    values = np.full((len(dist_rows), len(feature_names)), np.nan, dtype=np.float32)
    for (driver, session), session_rows in sorted(grouped.items()):
        extractor: DistractionRuleFeatureExtractor = config.new_distraction_extractor()
        stem = session.rsplit("/", 1)[-1]
        cache_path = DISTRACTION_CACHE / f"{safe_name(driver)}__{safe_name(stem)}.csv"
        if not cache_path.is_file():
            raise SystemExit(f"missing distraction native cache: {cache_path}")
        native = _read_native(cache_path)
        by_frame = {
            int(row["frame_index"]): position
            for position, row in session_rows
        }
        found = 0
        for native_row in native:
            frame = int(native_row["frame"])
            position = by_frame.get(frame)
            emit = position is not None
            geometry_kwargs = {}
            gaze_kwargs = {}
            if emit and position is not None:
                manifest_row_id = int(dist_rows[position][0])
                geometry = pose_lookup.get(manifest_row_id)
                if geometry is not None:
                    geometry_kwargs = {
                        "roll": float(geometry[18]),
                        "rotation": [float(v) for v in geometry[:9]],
                        "translation": [float(v) for v in geometry[9:12]],
                        "face_scale": [float(geometry[14]), float(geometry[15])],
                    }
                gaze = gaze_lookup.get(manifest_row_id)
                if gaze is not None:
                    gaze_kwargs = {
                        "gaze_x": float(gaze[0]),
                        "gaze_y": float(gaze[1]),
                    }
            snapshot = extractor.update(
                _float_or_nan(native_row.get("time_s")),
                bool(int(float(native_row.get("face_found", 0) or 0))),
                _float_or_nan(native_row.get("yaw")),
                _float_or_nan(native_row.get("pitch")),
                ear=_float_or_nan(native_row.get("ear")),
                mar=_float_or_nan(native_row.get("mar")),
                emit=emit,
                **geometry_kwargs,
                **gaze_kwargs,
            )
            if emit and snapshot is not None:
                values[position] = [snapshot[name] for name in feature_names]
                found += 1
        if found != len(session_rows):
            raise SystemExit(
                f"distraction cache {cache_path.name} is missing "
                f"{len(session_rows) - found} manifest row(s)"
            )
    out = out_dir / "distraction_rule.npz"
    np.savez_compressed(
        out,
        row_ids=row_ids,
        feature_names=np.asarray(feature_names, dtype="U64"),
        values=values,
    )
    print(
        f"distraction: {values.shape[0]} rows x {values.shape[1]} features in "
        f"{time.time() - started:.1f}s -> {out.name}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--folds", default="1,2,3,4,5")
    parser.add_argument("--skip-drowsiness", action="store_true")
    parser.add_argument("--skip-distraction", action="store_true")
    parser.add_argument("--skip-live-rule", action="store_true")
    parser.add_argument("--jobs", type=int, default=5,
                        help="Worker processes for the live rule replay.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    rows = load_manifest()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    folds = [int(value) for value in args.folds.split(",") if value.strip()]
    if not args.skip_drowsiness:
        build_drowsiness_features(rows, config, args.out_dir, folds)
    if not args.skip_distraction:
        build_distraction_features(rows, config, args.out_dir)
    if not args.skip_live_rule:
        with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            for message in pool.map(
                build_live_rule_features, folds, [args.out_dir] * len(folds)
            ):
                print(message, flush=True)
    meta = {
        "manifest_rows": len(rows),
        "folds": folds,
        "drowsiness_features": list(DROWSINESS_RULE_FEATURES),
        "distraction_features": list(DISTRACTION_RULE_FEATURES),
        "distraction_live_rule_features": list(DISTRACTION_LIVE_RULE_FEATURES),
        "causality": "streaming native replay; only current/past frames enter features",
        "enriched_feature_groups": {
            "drowsiness_time_perclos": [
                "perclos_time_3s", "perclos_time_10s", "perclos_time_30s"
            ],
            "drowsiness_independent_validity": [
                "independent_eye_closed_duration_s", "independent_eye_closed",
                "independent_yawn_duration_s", "independent_yawn", "ear_baseline",
            ],
            "drowsiness_blink_edge_cases": [
                "short_blink_count_30s", "short_blink_rate_30s_observed",
                "blink_rate_30s_observed", "observed_ear_duration_30s",
            ],
            "distraction_ear": [
                "ear", "ear_relative_neutral", "ear_mean_1s", "ear_min_1s",
                "ear_mean_3s", "ear_min_3s", "ear_mean_10s", "ear_min_10s",
                "ear_closed", "ear_closed_fraction_1s",
                "ear_closed_fraction_3s", "ear_z", "ear_warmup_rank",
                "ear_baseline",
            ],
            "distraction_gaze": list(DISTRACTION_GAZE_FEATURES),
            "distraction_geometry": [
                "roll", "roll_z", "roll_warmup_rank", "roll_baseline",
                "rot_00", "rot_01", "rot_02", "rot_10", "rot_11", "rot_12",
                "rot_20", "rot_21", "rot_22", "trans_x", "trans_y", "trans_z",
                "face_scale_w", "face_scale_h",
            ],
        },
    }
    (args.out_dir / "feature_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Rule feature store -> {args.out_dir}")


if __name__ == "__main__":
    main()
