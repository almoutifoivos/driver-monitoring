"""Event-level failure analysis for the deterministic head-pose rule.

Reads the rule-based distraction predictions and the DMD action/gaze
annotations, then logs which scoped distraction events the rule misses and
which annotation types they belong to (gaze, talking, phone, drinking,
hair/makeup, etc.).  Some of these are innate face-camera/head-pose weaknesses
(e.g. eye-only gaze shifts or talking with a frontal face) and should be
reported alongside the aggregate recall rather than hidden.

Outputs (under the rule CV distraction output directory by default):
  error_analysis.md
  error_events.csv
  event_type_recall.csv
  category_recall.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

THESIS_ROOT = Path(__file__).resolve().parents[1]
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
SRC_ROOT = THESIS_ROOT / "src"
for _path in (str(SRC_ROOT), str(THESIS_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from hybrid.alarm import event_mask, mixed_events_count  # noqa: E402
from rule_cv import runs, safe_name  # noqa: E402

PREDICTIONS_PATH = (
    DEEP_ROOT / "outputs" / "rule_based_cv" / "distraction" / "predictions.csv"
)
OUT_DIR = DEEP_ROOT / "experiments" / "rule_based_cv" / "distraction"
ANN_DIR = (
    DEEP_ROOT / "experiments" / "whole_frame_multilabel" / "_tmp" / "annotations"
)
NATIVE_CACHE = (
    DEEP_ROOT / "outputs" / "rule_based_cv" / "distraction" / "native"
)
THRESHOLDS_PATH = (
    DEEP_ROOT / "experiments" / "rule_based_cv" / "distraction" / "thresholds.json"
)

SAMPLE_FPS = 3.0
MIN_EVENT_SECONDS = 0.8

ACT_TYPES = (
    "driver_actions/reach_side",
    "driver_actions/radio",
    "driver_actions/drinking",
    "driver_actions/talking_to_passenger",
    "driver_actions/hair_and_makeup",
    "driver_actions/reach_backseat",
    "driver_actions/phonecall_right",
    "driver_actions/phonecall_left",
    "driver_actions/texting_right",
    "driver_actions/texting_left",
    "talking/talking",
)
GAZE_TYPES = (
    "gaze_on_road/not_looking_road",
    "gaze_zone/left",
    "gaze_zone/right",
    "gaze_zone/infotainment",
    "gaze_zone/steering_wheel",
)
ALL_TYPES = ACT_TYPES + GAZE_TYPES

CATEGORY_BY_TYPE = {
    "driver_actions/phonecall_right": "phone",
    "driver_actions/phonecall_left": "phone",
    "driver_actions/texting_right": "phone",
    "driver_actions/texting_left": "phone",
    "driver_actions/talking_to_passenger": "talking",
    "talking/talking": "talking",
    "driver_actions/drinking": "drinking",
    "driver_actions/hair_and_makeup": "hair_and_makeup",
    "driver_actions/radio": "radio",
    "driver_actions/reach_side": "reach_side",
    "driver_actions/reach_backseat": "reach_backseat",
    "gaze_on_road/not_looking_road": "gaze",
    "gaze_zone/left": "gaze",
    "gaze_zone/right": "gaze",
    "gaze_zone/infotainment": "gaze",
    "gaze_zone/steering_wheel": "gaze",
}
PRIMARY_MODEL = "rule_temporal_global_event_fa30"
BASELINE_MODEL = "rule_global_event_fa30"
DEFAULT_TARGETS = (
    ("native", PRIMARY_MODEL),
    ("native", BASELINE_MODEL),
    ("native", "rule_relative_global_event_fa30"),
    ("3fps", PRIMARY_MODEL),
    ("3fps", BASELINE_MODEL),
    ("3fps", "rule_relative_global_event_fa30"),
)


def _load_annotation_masks() -> dict[str, dict[str, np.ndarray]]:
    """Merge distraction and gaze annotation masks per session key."""
    sessions: dict[str, dict[str, np.ndarray]] = {}
    pattern = re.compile(r"(.+?)_rgb_ann_(distraction|gaze)\.json$")
    if not ANN_DIR.is_dir():
        return sessions
    for path in sorted(ANN_DIR.rglob("*_rgb_ann_*.json")):
        match = pattern.match(path.name)
        if not match:
            continue
        session = path.relative_to(ANN_DIR).as_posix()[: -len(
            f"_rgb_ann_{match.group(2)}.json"
        )]
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))["openlabel"]
        except Exception:
            continue
        frame_end = int(data["frame_intervals"][0]["frame_end"])
        n = frame_end + 1
        merged = sessions.setdefault(session, {})
        for action in data.get("actions", {}).values():
            action_type = action.get("type", "")
            mask = merged.get(action_type)
            if mask is None or len(mask) < n:
                new_mask = np.zeros(n, dtype=bool)
                if mask is not None:
                    new_mask[: len(mask)] = mask
                mask = new_mask
                merged[action_type] = mask
            for interval in action.get("frame_intervals", []):
                start = max(0, int(interval["frame_start"]))
                stop = min(n - 1, int(interval["frame_end"]))
                if stop >= start:
                    mask[start:stop + 1] = True
    return sessions


def _load_native_pose(driver: str, session: str) -> dict[int, tuple[float, float, bool]]:
    stem = session.rsplit("/", 1)[-1]
    path = NATIVE_CACHE / f"{safe_name(driver)}__{safe_name(stem)}.csv"
    if not path.is_file():
        return {}
    lookup: dict[int, tuple[float, float, bool]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            def number(name: str) -> float:
                raw = row.get(name, "")
                if raw in ("", None):
                    return float("nan")
                try:
                    return float(raw)
                except (TypeError, ValueError):
                    return float("nan")
            lookup[int(row["frame"])] = (
                number("yaw"), number("pitch"),
                bool(int(float(row.get("face_found", 0) or 0))),
            )
    return lookup


def _event_types(
    masks: Mapping[str, np.ndarray], start_frame: int, end_frame: int
) -> tuple[list[str], list[str]]:
    types: list[str] = []
    for action_type in ALL_TYPES:
        mask = masks.get(action_type)
        if mask is None:
            continue
        lo = max(0, int(start_frame))
        hi = min(len(mask) - 1, int(end_frame))
        if hi >= lo and bool(mask[lo:hi + 1].any()):
            types.append(action_type)
    categories = sorted({CATEGORY_BY_TYPE[t] for t in types if t in CATEGORY_BY_TYPE})
    return types, categories


def _safe_rate(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else float("nan")


def analyze_target(
    target: tuple[str, str],
    rows_by_session: Mapping[str, list[dict]],
    masks_by_session: Mapping[str, dict[str, np.ndarray]],
    thresholds: Mapping | None = None,
    pose_lookup_cache: dict[str, dict[int, tuple[float, float, bool]]] | None = None,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Return (event_records, type_rows, category_rows, overall)."""
    mode, model = target
    if pose_lookup_cache is None:
        pose_lookup_cache = {}
    yaw_thr, pitch_thr = 40.0, 20.0
    if thresholds:
        if model == PRIMARY_MODEL and thresholds.get("temporal_fix"):
            params = thresholds["temporal_fix"].get("candidate_params", {})
            if params:
                yaw_thr = float(params.get("yaw_threshold", yaw_thr))
                pitch_thr = float(params.get("pitch_threshold", pitch_thr))
        elif model != PRIMARY_MODEL:
            for result in thresholds.get("results", []):
                if result.get("mode") != mode:
                    continue
                if "relative" in model:
                    selection = result.get("global_relative", {}).get("event_fa30")
                else:
                    selection = result.get("global", {}).get("event_fa30")
                if selection and selection.get("params"):
                    yaw_thr, pitch_thr = map(float, selection["params"][:2])
                break
    type_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    cat_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    type_frames: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    cat_frames: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    records: list[dict] = []
    total_events = total_detected = total_frames = total_frame_hits = 0
    missed_no_pose = missed_pose = missed_no_face = 0
    missed_raw_not_sustained = missed_no_pose_no_raw = missed_pose_no_raw = 0
    missed_by_category: dict[str, int] = defaultdict(int)
    missed_total_by_category: dict[str, int] = defaultdict(int)

    for session, rows in sorted(rows_by_session.items()):
        rows = sorted(rows, key=lambda r: int(float(r["frame_index"])))
        times = np.asarray([float(r["timestamp"]) for r in rows])
        truth = np.asarray([int(float(r["y_distracted"])) == 1 for r in rows])
        scorable = np.asarray([int(float(r.get("m_scorable", 1))) == 1 for r in rows])
        unobservable = np.asarray(
            [int(float(r.get("y_unobservable", 0))) == 1 for r in rows]
        )
        pred_raw = np.asarray([int(float(r.get("state_pred", 0))) == 1 for r in rows])
        pred = np.asarray(event_mask(pred_raw, "distracted"), dtype=bool)
        visible = np.asarray(
            [int(float(r.get("visible", 1))) == 1 for r in rows], dtype=bool
        )
        masks = masks_by_session.get(session, {})
        driver = str(rows[0]["driver"])
        fold = int(float(rows[0].get("fold", 0)))
        pose_lookup = pose_lookup_cache.setdefault(
            session, _load_native_pose(driver, session)
        )

        for start, end in runs(truth):
            if times[end] - times[start] < MIN_EVENT_SECONDS:
                continue
            if not scorable[start:end + 1].any():
                continue
            if not mixed_events_count() and unobservable[start:end + 1].any():
                continue
            start_frame = int(float(rows[start]["frame_index"]))
            end_frame = int(float(rows[end]["frame_index"]))
            types, categories = _event_types(masks, start_frame, end_frame)
            inside = pred[start:end + 1]
            raw_inside = pred_raw[start:end + 1]
            detected = bool(inside.any())
            lag = (
                float(times[start + int(np.argmax(inside))] - times[start])
                if detected else float("nan")
            )
            coverage = float(inside.mean()) if end >= start else 0.0
            vis_frac = float(visible[start:end + 1].mean()) if end >= start else 0.0
            # Native head-pose excursion over the event's manifest rows.
            yaws: list[float] = []
            pitches: list[float] = []
            pose_frames = 0
            for row in rows[start:end + 1]:
                frame = int(float(row["frame_index"]))
                pose = pose_lookup.get(frame)
                if pose is None:
                    continue
                yaw, pitch, face = pose
                if face and math.isfinite(yaw) and math.isfinite(pitch):
                    yaws.append(abs(yaw))
                    pitches.append(abs(pitch))
                    pose_frames += 1
            max_yaw = max(yaws) if yaws else float("nan")
            max_pitch = max(pitches) if pitches else float("nan")
            pose_above = bool(
                (yaws and max_yaw > yaw_thr)
                or (pitches and max_pitch > pitch_thr)
            )
            primary_category = (
                categories[0] if len(categories) == 1
                else ("mixed" if categories else "unknown")
            )
            record = {
                "mode": mode,
                "model": model,
                "fold": fold,
                "driver": driver,
                "session": session,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "duration_s": round(float(times[end] - times[start]), 3),
                "detected": int(detected),
                "raw_alarm_frames": int(raw_inside.sum()),
                "sustained_alarm_frames": int(inside.sum()),
                "lag_s": None if not detected else round(lag, 3),
                "coverage": round(coverage, 3),
                "visible_fraction": round(vis_frac, 3),
                "pose_frames": pose_frames,
                "max_abs_yaw": None if not math.isfinite(max_yaw) else round(max_yaw, 2),
                "max_abs_pitch": None if not math.isfinite(max_pitch) else round(max_pitch, 2),
                "pose_above_threshold": int(pose_above),
                "event_types": ";".join(types),
                "categories": ";".join(categories),
                "primary_category": primary_category,
            }
            records.append(record)
            total_events += 1
            total_detected += int(detected)
            for annotation_type in types:
                type_stats[annotation_type][0] += 1
                type_stats[annotation_type][1] += int(detected)
            for category in categories:
                cat_stats[category][0] += 1
                cat_stats[category][1] += int(detected)
            if not detected:
                if not pose_above:
                    missed_no_pose += 1
                else:
                    missed_pose += 1
                if raw_inside.any():
                    missed_raw_not_sustained += 1
                elif pose_above:
                    missed_pose_no_raw += 1
                else:
                    missed_no_pose_no_raw += 1
                if vis_frac == 0.0:
                    missed_no_face += 1
                for category in categories or ["unknown"]:
                    missed_by_category[category] += 1
            for category in categories or ["unknown"]:
                missed_total_by_category[category] += 0 if detected else 1

        # Strict scoped positive frames.
        for index, row in enumerate(rows):
            if int(float(row.get("m_scorable", 1))) != 1:
                continue
            if int(float(row.get("y_unobservable", 0))) != 0:
                continue
            if not truth[index]:
                continue
            total_frames += 1
            hit = int(pred[index])
            total_frame_hits += hit
            frame = int(float(row["frame_index"]))
            types, categories = _event_types(masks, frame, frame)
            for annotation_type in types:
                type_frames[annotation_type][0] += 1
                type_frames[annotation_type][1] += hit
            for category in categories:
                cat_frames[category][0] += 1
                cat_frames[category][1] += hit

    type_rows = []
    for annotation_type, (events, detected) in sorted(type_stats.items()):
        frames, hits = type_frames.get(annotation_type, [0, 0])
        type_rows.append({
            "mode": mode, "model": model,
            "event_type": annotation_type,
            "events": events, "detected": detected,
            "event_recall": _safe_rate(detected, events),
            "positive_frames": frames, "frame_hits": hits,
            "frame_recall": _safe_rate(hits, frames),
        })
    category_rows = []
    for category, (events, detected) in sorted(cat_stats.items()):
        frames, hits = cat_frames.get(category, [0, 0])
        category_rows.append({
            "mode": mode, "model": model,
            "category": category,
            "events": events, "detected": detected,
            "event_recall": _safe_rate(detected, events),
            "positive_frames": frames, "frame_hits": hits,
            "frame_recall": _safe_rate(hits, frames),
        })
    overall = {
        "mode": mode, "model": model,
        "scoped_events": total_events,
        "detected": total_detected,
        "event_recall": _safe_rate(total_detected, total_events),
        "scoped_positive_frames": total_frames,
        "frame_hits": total_frame_hits,
        "frame_recall": _safe_rate(total_frame_hits, total_frames),
        "missed": total_events - total_detected,
        "missed_without_pose_threshold_crossing": missed_no_pose,
        "missed_with_pose_threshold_crossing": missed_pose,
        "missed_with_zero_visible_frames": missed_no_face,
        "missed_no_pose_no_raw_alarm": missed_no_pose_no_raw,
        "missed_pose_crossing_no_raw_alarm": missed_pose_no_raw,
        "missed_raw_alarm_but_not_sustained": missed_raw_not_sustained,
        "missed_by_category": dict(sorted(missed_by_category.items())),
    }
    return records, type_rows, category_rows, overall


def write_error_analysis(
    predictions_path: Path = PREDICTIONS_PATH,
    out_dir: Path = OUT_DIR,
    targets: Sequence[tuple[str, str]] = DEFAULT_TARGETS,
) -> dict:
    """Compute and write the event-type failure analysis for rule systems."""
    target_set = {(str(m), str(n)) for m, n in targets}
    rows_by_target: dict[tuple[str, str], dict[str, list[dict]]] = {
        target: defaultdict(list) for target in target_set
    }
    with predictions_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row.get("mode", ""), row.get("model", ""))
            if key in rows_by_target:
                rows_by_target[key][row["session"]].append(row)
    masks = _load_annotation_masks()
    thresholds = (
        json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
        if THRESHOLDS_PATH.is_file() else None
    )
    all_records: list[dict] = []
    all_type_rows: list[dict] = []
    all_category_rows: list[dict] = []
    overalls: list[dict] = []
    pose_cache: dict[str, dict[int, tuple[float, float, bool]]] = {}
    for target in targets:
        if target not in rows_by_target:
            continue
        records, type_rows, category_rows, overall = analyze_target(
            target, rows_by_target[target], masks, thresholds, pose_cache
        )
        all_records.extend(records)
        all_type_rows.extend(type_rows)
        all_category_rows.extend(category_rows)
        overalls.append(overall)

    out_dir.mkdir(parents=True, exist_ok=True)
    if all_records:
        fieldnames = list(all_records[0].keys())
        with (out_dir / "error_events.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_records)
    if all_type_rows:
        with (out_dir / "event_type_recall.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_type_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_type_rows)
    if all_category_rows:
        with (out_dir / "category_recall.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(all_category_rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(all_category_rows)

    primary = next(
        (item for item in overalls
         if item["mode"] == "native" and item["model"] == PRIMARY_MODEL),
        next(
            (item for item in overalls
             if item["mode"] == "native" and item["model"] == BASELINE_MODEL),
            overalls[0] if overalls else None,
        ),
    )
    lines = [
        "# Rule-based distraction: event-type failure analysis",
        "",
        "Scoped events are the strict camera-observable distraction events "
        "(307/813 denominator). Detection uses the rule CV event rule (alarm = 2 "
        "samples in a row at 3 fps, truth >= 0.8 s). Event types come from the DMD "
        "distraction/gaze annotations overlapping the event interval; an event "
        "can carry several types, so per-type counts overlap. `gaze` events are "
        "eye/head off-road gaze annotations (including eye-only glances that a "
        "head-pose rule cannot see), and `talking` / `phone` are driver actions "
        "without a guaranteed large head rotation. These are innate weaknesses of "
        "a yaw/pitch threshold rule on the face camera and are logged rather than "
        "treated as fixable algorithmic misses.",
        "",
    ]
    if overalls:
        lines += [
            "## Overall by protocol / model",
            "",
            "| Mode | Model | Scoped events | Detected | Event recall | Scoped frame recall | Missed | Missed w/o pose crossing | Missed w/ pose crossing | Missed w/ zero visible frames |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for item in overalls:
            lines.append(
                f"| {item['mode']} | {item['model']} | {item['scoped_events']} | "
                f"{item['detected']} | {item['event_recall']:.3f} | "
                f"{item['frame_recall']:.3f} | {item['missed']} | "
                f"{item['missed_without_pose_threshold_crossing']} | "
                f"{item['missed_with_pose_threshold_crossing']} | "
                f"{item['missed_with_zero_visible_frames']} |"
            )
    if primary:
        mode, model = primary["mode"], primary["model"]
        lines += [
            "",
            f"## Primary rule: `{model}` ({mode} resolution)",
            "",
            f"Scoped events: {primary['scoped_events']} | detected: "
            f"{primary['detected']} | event recall: {primary['event_recall']:.3f} | "
            f"scoped frame recall: {primary['frame_recall']:.3f}",
            "",
            "### Failure by broad category",
            "",
            "| Category | Events | Detected | Event recall | Positive frames | Frame recall | Missed | Share of all missed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        cat_rows = [
            row for row in all_category_rows
            if row["mode"] == mode and row["model"] == model
        ]
        for row in sorted(cat_rows, key=lambda r: (r["event_recall"], -r["events"])):
            missed = row["events"] - row["detected"]
            share = missed / max(primary["missed"], 1)
            lines.append(
                f"| {row['category']} | {row['events']} | {row['detected']} | "
                f"{row['event_recall']:.3f} | {row['positive_frames']} | "
                f"{row['frame_recall']:.3f} | {missed} | {share:.1%} |"
            )
        lines += [
            "",
            "### Failure by DMD annotation type",
            "",
            "| Annotation type | Events | Detected | Event recall | Positive frames | Frame recall |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        type_rows = [
            row for row in all_type_rows
            if row["mode"] == mode and row["model"] == model
        ]
        for row in sorted(type_rows, key=lambda r: (r["event_recall"], -r["events"])):
            lines.append(
                f"| {row['event_type']} | {row['events']} | {row['detected']} | "
                f"{row['event_recall']:.3f} | {row['positive_frames']} | "
                f"{row['frame_recall']:.3f} |"
            )
        missed_records = [
            record for record in all_records
            if record["mode"] == mode and record["model"] == model
            and record["detected"] == 0
        ]
        missed_records.sort(key=lambda r: r["duration_s"], reverse=True)
        # Disjoint broad-category combinations (events can carry multiple
        # annotation types; this separates pure gaze/talking from mixed events).
        combo_stats: dict[tuple[str, ...], list[int]] = defaultdict(lambda: [0, 0, 0])
        for record in all_records:
            if record["mode"] != mode or record["model"] != model:
                continue
            cats = tuple(sorted(
                c for c in str(record["categories"]).split(";") if c
            )) or ("unknown",)
            combo_stats[cats][0] += 1
            combo_stats[cats][1] += int(record["detected"])
            if not int(record["detected"]) and not int(record["pose_above_threshold"]):
                combo_stats[cats][2] += 1
        lines += [
            "",
            "### Disjoint broad-category combinations",
            "",
            "| Category combination | Events | Detected | Event recall | Missed | Missed without pose crossing |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for cats, (events, detected, missed_no_pose_combo) in sorted(
            combo_stats.items(), key=lambda kv: (-kv[1][0], kv[0])
        ):
            lines.append(
                f"| {'+'.join(cats)} | {events} | {detected} | "
                f"{_safe_rate(detected, events):.3f} | {events - detected} | "
                f"{missed_no_pose_combo} |"
            )
        lines += [
            "",
            "### Missed-event diagnosis (primary rule)",
            "",
            "`pose_above_threshold` indicates whether the event contained a frame "
            "where |yaw| > the selected yaw threshold or |pitch| > the selected "
            "pitch threshold. Misses without a pose crossing are the innate "
            "head-pose limitation (eye-only gaze, talking/phone/other cues with "
            "little head rotation); misses with a pose crossing are threshold / "
            "dwell / occlusion failures.",
            "",
            f"- Missed events: **{primary['missed']}** "
            f"({primary['missed'] / max(primary['scoped_events'], 1):.1%} of scoped events)",
            f"- Missed **without** any head-pose threshold crossing: "
            f"**{primary['missed_without_pose_threshold_crossing']}** "
            f"({primary['missed_without_pose_threshold_crossing'] / max(primary['missed'], 1):.1%} of misses)",
            f"- Missed **with** a head-pose crossing: "
            f"**{primary['missed_with_pose_threshold_crossing']}** "
            f"({primary['missed_with_pose_threshold_crossing'] / max(primary['missed'], 1):.1%} of misses)",
            f"- Missed with zero visible frames: "
            f"**{primary['missed_with_zero_visible_frames']}**",
            f"- Missed with no pose crossing and no raw alarm frame: "
            f"**{primary['missed_no_pose_no_raw_alarm']}**",
            f"- Missed with pose crossing but no raw alarm frame: "
            f"**{primary['missed_pose_crossing_no_raw_alarm']}**",
            f"- Missed with raw alarm frames that failed the 2-sample event rule: "
            f"**{primary['missed_raw_alarm_but_not_sustained']}**",
            "",
            "Missed events by broad category:",
            "",
            "| Category | Missed events | Share of misses |",
            "|---|---:|---:|",
        ]
        for category, count in sorted(
            primary["missed_by_category"].items(), key=lambda kv: -kv[1]
        ):
            lines.append(
                f"| {category} | {count} | {count / max(primary['missed'], 1):.1%} |"
            )
        lines += [
            "",
            "Top missed events (longest first):",
            "",
            "| Driver | Fold | Start | Duration (s) | Types | Categories | Max |yaw| | Max |pitch| | Pose > thr | Visible frac |",
            "|---|---:|---:|---:|---|---|---:|---:|---|---:|",
        ]
        for record in missed_records[:25]:
            lines.append(
                f"| {record['driver']} | {record['fold']} | "
                f"{record['start_frame']} | {record['duration_s']:.2f} | "
                f"{record['event_types'] or '-'} | "
                f"{record['categories'] or '-'} | "
                f"{record['max_abs_yaw'] if record['max_abs_yaw'] is not None else '-'} | "
                f"{record['max_abs_pitch'] if record['max_abs_pitch'] is not None else '-'} | "
                f"{record['pose_above_threshold']} | {record['visible_fraction']:.2f} |"
            )
    lines += [
        "",
        "Machine-readable logs: `error_events.csv`, `event_type_recall.csv`, "
        "`category_recall.csv`.",
        "",
    ]
    (out_dir / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    return {
        "overalls": overalls,
        "category_rows": all_category_rows,
        "type_rows": all_type_rows,
        "records": len(all_records),
        "out_dir": str(out_dir),
    }


def format_summary_section(result: Mapping) -> list[str]:
    """Compact event-type failure section for the rule CV summary."""
    overalls = result.get("overalls", [])
    primary = next(
        (item for item in overalls
         if item["mode"] == "native" and item["model"] == PRIMARY_MODEL),
        next(
            (item for item in overalls
             if item["mode"] == "native" and item["model"] == BASELINE_MODEL),
            overalls[0] if overalls else None,
        ),
    )
    if primary is None:
        return []
    mode, model = primary["mode"], primary["model"]
    lines = [
        "## 9. Event-type failure analysis (primary rule)",
        "",
        "The rule misses are logged by DMD action/gaze annotation type in "
        "`error_analysis.md`, `error_events.csv`, `event_type_recall.csv` and "
        "`category_recall.csv`. Gaze shifts with little head rotation, talking "
        "with a frontal face, and phone/other cues without large yaw/pitch are "
        "innate weaknesses of the face-camera head-pose rule and are reported "
        "explicitly rather than hidden in the aggregate recall.",
        "",
        f"Primary `{model}` ({mode}): scoped events **{primary['scoped_events']}**, "
        f"detected **{primary['detected']}**, event recall "
        f"**{primary['event_recall']:.3f}**; missed **{primary['missed']}** "
        f"({primary['missed_without_pose_threshold_crossing']} without any "
        f"head-pose threshold crossing, "
        f"{primary['missed_with_pose_threshold_crossing']} with a crossing, "
        f"{primary['missed_with_zero_visible_frames']} with zero visible frames).",
        "",
        "| Category | Events | Detected | Event recall | Frame recall | Missed | Share of missed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    categories = [
        row for row in result.get("category_rows", [])
        if row["mode"] == mode and row["model"] == model
    ]
    for row in sorted(
        categories, key=lambda r: (r["event_recall"], -r["events"])
    ):
        missed = row["events"] - row["detected"]
        lines.append(
            f"| {row['category']} | {row['events']} | {row['detected']} | "
            f"{row['event_recall']:.3f} | {row['frame_recall']:.3f} | "
            f"{missed} | {missed / max(primary['missed'], 1):.1%} |"
        )
    lines += [
        "",
        "Innate failures logged: gaze events (eye/head off-road annotations), "
        "talking events (especially talking without gaze), hair/makeup and "
        "drinking with small head pose. Phone calls in the scoped set are all "
        "detected as events but have low frame-level recall.",
        "",
    ]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    result = write_error_analysis(args.predictions, args.out_dir)
    print(f"Wrote {args.out_dir / 'error_analysis.md'}")
    for item in result["overalls"]:
        print(
            f"  {item['mode']} {item['model']}: "
            f"{item['detected']}/{item['scoped_events']} "
            f"recall={item['event_recall']:.3f} "
            f"missed_no_pose={item['missed_without_pose_threshold_crossing']} "
            f"missed_pose={item['missed_with_pose_threshold_crossing']}"
        )


if __name__ == "__main__":
    main()
