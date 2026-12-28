"""Investigate rule-based distraction failure modes on the outer DMD folds.

The deterministic head-pose rule can only react to yaw/pitch, so it may miss
eye-only gaze shifts, talking, phone use, etc.  This script repeats the DMD
annotation-type failure analysis for the inner-selected enriched rule-only
model configured in ``selected_config.json`` (method and decoder objective
read dynamically) and compares it with the deterministic temporal head-pose
rule.  It also checks which missed events had any head-pose / iris-gaze /
mouth cue available in the causal features.

Outputs under ``deep-learning-model/experiments/rule_based_cv/rule_features/``:
  selected_error_analysis.md
  selected_error_events.csv
  selected_category_recall.csv
  selected_event_type_recall.csv
  selected_driver_recall.csv
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

THESIS_ROOT = Path(__file__).resolve().parents[2]
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
for _path in (str(THESIS_ROOT / "src"), str(THESIS_ROOT)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import rgh_common as common  # noqa: E402
import rgh_select as rs  # noqa: E402
import rule_distraction_error_analysis as eda  # noqa: E402
from hybrid import apply_decoder_offline  # noqa: E402

FEATURES_DIR = DEEP_ROOT / "experiments" / "rule_based_cv" / "rule_features"
SELECTED_CONFIG = FEATURES_DIR / "selected_config.json"
DIST_EXP = DEEP_ROOT / "experiments" / "rule_based_cv" / "distraction"

CUE_FEATURES = (
    "gaze_valid", "gaze_offcentre", "gaze_radial", "abs_gaze_x", "abs_gaze_y",
    "abs_yaw", "abs_pitch", "ear", "mar",
)
GAZE_OFFCENTRE = 0.25


def _subset_rule_matrix(data: rs.HeadData, model: Mapping) -> np.ndarray:
    lookup = {name: index for index, name in enumerate(data.rule_names)}
    cols = [lookup[str(name)] for name in model["features"]]
    return data.rule_values[:, cols]


def _safe_rate(n: float, d: float) -> float:
    return n / d if d else float("nan")


def build_selected_rows_and_features(config: Mapping) -> tuple[
    dict[str, list[dict]], dict[tuple[str, int], dict[str, float]]
]:
    manifest = common.load_manifest()
    aux = common.load_aux()
    folds = json.loads(common.FOLDS_PATH.read_text(encoding="utf-8"))
    rows_by_session: dict[str, list[dict]] = defaultdict(list)
    cue_lookup: dict[tuple[str, int], dict[str, float]] = {}

    for fold in range(1, 6):
        data = rs.load_distraction_fold_data(
            manifest, aux, fold, keep_splits=(2,)
        )
        doc = config["distraction"]["folds"][str(fold)]
        X = _subset_rule_matrix(data, doc["rule_expert"])
        prob = common.apply_rule_expert_numpy(doc["rule_expert"], X)
        prob = np.where(data.rule_valid, prob, 0.0)
        preds = np.asarray(apply_decoder_offline(
            prob, data.sessions, data.frame_indices.tolist(),
            doc["decoder"],
        ), dtype=int)
        name_to_col = {name: i for i, name in enumerate(data.rule_names)}
        cue_cols = {
            name: name_to_col[name]
            for name in CUE_FEATURES if name in name_to_col
        }
        for i, row in enumerate(data.rows):
            session = str(row["session"])
            frame = int(row["frame_index"])
            aux_row = aux[(session, frame)]
            pose_valid = (
                float(data.rule_values[i, name_to_col["pose_valid"]])
                if "pose_valid" in name_to_col else float(row.get("face_found", 1))
            )
            rows_by_session[session].append({
                "fold": fold,
                "driver": str(row["driver"]),
                "session": session,
                "frame_index": frame,
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "m_scorable": int(aux_row["m_scorable"]),
                "y_unobservable": int(aux_row["y_unobservable"]),
                "state_pred": int(preds[i]),
                "visible": int(bool(row.get("face_found", 1)) and pose_valid >= 0.5),
            })
            cue_lookup[(session, frame)] = {
                name: float(data.rule_values[i, col])
                for name, col in cue_cols.items()
            }
    return rows_by_session, cue_lookup


def _maximum(values: Sequence[float]) -> float:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return max(clean) if clean else float("nan")


def _mean(values: Sequence[float]) -> float:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(clean) / len(clean) if clean else float("nan")


def add_cue_stats(
    records: list[dict],
    rows_by_session: Mapping[str, list[dict]],
    cue_lookup: Mapping[tuple[str, int], Mapping[str, float]],
) -> None:
    for record in records:
        session = record["session"]
        rows = sorted(rows_by_session[session], key=lambda r: r["frame_index"])
        lo, hi = int(record["start_frame"]), int(record["end_frame"])
        event_rows = [r for r in rows if lo <= int(r["frame_index"]) <= hi]
        cues = [cue_lookup.get((session, int(r["frame_index"])), {})
                for r in event_rows]
        n = max(len(event_rows), 1)
        gaze_valid = [c.get("gaze_valid", float("nan")) for c in cues]
        gaze_off = [c.get("gaze_offcentre", float("nan")) for c in cues]
        gaze_rad = [c.get("gaze_radial", float("nan")) for c in cues]
        mar = [c.get("mar", float("nan")) for c in cues]
        valid_gaze_frames = [
            c for c in cues
            if c.get("gaze_valid", 0.0) >= 0.5
            and math.isfinite(c.get("gaze_radial", float("nan")))
        ]
        offcentre_frames = [
            c for c in valid_gaze_frames
            if c.get("gaze_radial", 0.0) > GAZE_OFFCENTRE
        ]
        max_radial = _maximum(gaze_rad)
        max_mar = _maximum(mar)
        gaze_cue = bool(offcentre_frames) or (
            math.isfinite(max_radial) and max_radial > GAZE_OFFCENTRE
        )
        mouth_cue = bool(math.isfinite(max_mar) and max_mar > 0.3)
        pose_cue = bool(int(record["pose_above_threshold"]) == 1)
        record.update({
            "gaze_valid_fraction": round(
                sum(1 for v in gaze_valid if v >= 0.5) / n, 3
            ),
            "gaze_offcentre_fraction": round(len(offcentre_frames) / n, 3),
            "max_gaze_radial": None if not math.isfinite(max_radial)
            else round(max_radial, 3),
            "max_mar": None if not math.isfinite(max_mar) else round(max_mar, 3),
            "gaze_cue": int(gaze_cue),
            "mouth_cue": int(mouth_cue),
            "pose_cue": int(pose_cue),
            "pose_or_gaze_cue": int(pose_cue or gaze_cue),
        })


def group_stats(records: list[dict], key: str) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        values = str(record.get(key, "")).split(";")
        for value in values:
            if value:
                groups[value].append(record)
    rows = []
    for value, items in sorted(groups.items()):
        detected = sum(int(r["detected"]) for r in items)
        rows.append({
            "category": value,
            "events": len(items),
            "detected": detected,
            "event_recall": _safe_rate(detected, len(items)),
            "missed": len(items) - detected,
        })
    return rows


def driver_stats(records: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[str(record["driver"])].append(record)
    rows = []
    for driver, items in sorted(groups.items()):
        detected = sum(int(r["detected"]) for r in items)
        rows.append({
            "driver": driver,
            "fold": int(items[0]["fold"]),
            "events": len(items),
            "detected": detected,
            "event_recall": _safe_rate(detected, len(items)),
            "missed": len(items) - detected,
            "missed_without_pose": sum(
                1 for r in items if not int(r["detected"]) and not int(r["pose_above_threshold"])
            ),
            "missed_without_pose_or_gaze": sum(
                1 for r in items if not int(r["detected"]) and not int(r.get("pose_or_gaze_cue", 0))
            ),
        })
    return rows


def main() -> None:
    config = json.loads(SELECTED_CONFIG.read_text(encoding="utf-8"))
    rows_by_session, cue_lookup = build_selected_rows_and_features(config)
    masks = eda._load_annotation_masks()
    thresholds = {
        "results": [{
            "mode": "selected",
            "global": {"event_fa30": {"params": [40.0, 25.0]}},
        }]
    }
    selected_method = str(config["distraction"]["method"])
    selected_objective = str(config["distraction"]["objective"])
    selected_label = f"{selected_method}_{selected_objective}"
    records, raw_type_rows, raw_category_rows, overall = eda.analyze_target(
        ("selected", selected_label),
        rows_by_session, masks, thresholds=thresholds,
    )
    add_cue_stats(records, rows_by_session, cue_lookup)

    raw_category_map = {row["category"]: row for row in raw_category_rows}
    raw_type_map = {row["event_type"]: row for row in raw_type_rows}
    category_rows = group_stats(records, "categories")
    for row in category_rows:
        source = raw_category_map.get(row["category"], {})
        row["positive_frames"] = int(source.get("positive_frames", 0))
        row["frame_hits"] = int(source.get("frame_hits", 0))
        row["frame_recall"] = source.get("frame_recall", float("nan"))
    type_rows = group_stats(records, "event_types")
    for row in type_rows:
        row["event_type"] = row.pop("category")
        source = raw_type_map.get(row["event_type"], {})
        row["positive_frames"] = int(source.get("positive_frames", 0))
        row["frame_hits"] = int(source.get("frame_hits", 0))
        row["frame_recall"] = source.get("frame_recall", float("nan"))
    driver_rows = driver_stats(records)

    # Deterministic temporal head-pose comparison (native primary).
    det_path = DIST_EXP / "error_events.csv"
    det_records = []
    with det_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row["mode"] == "native"
                    and row["model"] == eda.PRIMARY_MODEL):
                row["detected"] = int(row["detected"])
                row["pose_above_threshold"] = int(row["pose_above_threshold"])
                det_records.append(row)
    det_category = group_stats(det_records, "categories")

    # Cue diagnostics for selected records.
    def cue_summary(items: list[dict]) -> dict:
        n = len(items)
        return {
            "events": n,
            "detected": sum(int(r["detected"]) for r in items),
            "recall": _safe_rate(sum(int(r["detected"]) for r in items), n),
            "missed": sum(1 for r in items if not int(r["detected"])),
        }

    missed = [r for r in records if not int(r["detected"])]
    cue_groups = {
        "pose_cue": [r for r in records if int(r["pose_cue"])],
        "gaze_cue_only_no_pose": [
            r for r in records if int(r["gaze_cue"]) and not int(r["pose_cue"])
        ],
        "pose_or_gaze_cue": [r for r in records if int(r["pose_or_gaze_cue"])],
        "neither_pose_nor_gaze": [
            r for r in records if not int(r["pose_or_gaze_cue"])
        ],
        "mouth_cue_only_no_pose_no_gaze": [
            r for r in records
            if int(r["mouth_cue"]) and not int(r["pose_or_gaze_cue"])
        ],
    }
    missed_cue_combos = {
        "missed_with_pose_cue": sum(1 for r in missed if int(r["pose_cue"])),
        "missed_with_gaze_cue": sum(1 for r in missed if int(r["gaze_cue"])),
        "missed_with_pose_or_gaze_cue": sum(
            1 for r in missed if int(r["pose_or_gaze_cue"])
        ),
        "missed_neither_pose_nor_gaze": sum(
            1 for r in missed if not int(r["pose_or_gaze_cue"])
        ),
        "missed_with_gaze_only_no_pose": sum(
            1 for r in missed if int(r["gaze_cue"]) and not int(r["pose_cue"])
        ),
    }

    # Selected missed events by broad category and cue combination.
    missed_category_combo: dict[str, dict[str, int]] = defaultdict(
        lambda: {"missed": 0, "no_pose": 0, "no_pose_no_gaze": 0}
    )
    for record in missed:
        cats = [c for c in str(record["categories"]).split(";") if c] or ["unknown"]
        for cat in cats:
            entry = missed_category_combo[cat]
            entry["missed"] += 1
            if not int(record["pose_cue"]):
                entry["no_pose"] += 1
            if not int(record["pose_or_gaze_cue"]):
                entry["no_pose_no_gaze"] += 1

    # Write logs.
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    for path, rows in (
        (FEATURES_DIR / "selected_error_events.csv", records),
        (FEATURES_DIR / "selected_category_recall.csv", category_rows),
        (FEATURES_DIR / "selected_event_type_recall.csv", type_rows),
        (FEATURES_DIR / "selected_driver_recall.csv", driver_rows),
    ):
        if not rows:
            continue
        fields = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    # Markdown report.
    lines = [
        "# Rule-based distraction failure investigation",
        "",
        "Driver-disjoint outer test, strict camera-observable scoped events",
        "(307/813). Selected rule-only model:",
        f"`{selected_method}` + `{selected_objective}` decoder. "
        "Deterministic comparison: native temporal head-pose",
        "rule (`rule_temporal_global_event_fa30`).",
        "",
        "## Overall comparison",
        "",
        "| Model | Scoped events | Detected | Event recall | Missed |",
        "|---|---:|---:|---:|---:|",
        f"| Deterministic head-pose rule (native) | {len(det_records)} | "
        f"{sum(int(r['detected']) for r in det_records)} | "
        f"{_safe_rate(sum(int(r['detected']) for r in det_records), len(det_records)):.3f} | "
        f"{sum(1 for r in det_records if not int(r['detected']))} |",
        f"| Selected enriched rule-only | {len(records)} | "
        f"{overall['detected']} | {overall['event_recall']:.3f} | "
        f"{overall['missed']} |",
        "",
        "## Selected model: missed-event cue diagnosis",
        "",
        f"- Missed events: **{len(missed)}**",
        f"- Missed with any head-pose cue (native max |yaw|>40 or |pitch|>25): "
        f"**{missed_cue_combos['missed_with_pose_cue']}**",
        f"- Missed with any iris-gaze cue (gaze_radial > 0.25 on a valid frame): "
        f"**{missed_cue_combos['missed_with_gaze_cue']}**",
        f"- Missed with pose or gaze cue: **{missed_cue_combos['missed_with_pose_or_gaze_cue']}**",
        f"- Missed with neither pose nor gaze cue: "
        f"**{missed_cue_combos['missed_neither_pose_nor_gaze']}**",
        "",
        "### Event recall by available cue type",
        "",
        "| Cue group | Events | Detected | Event recall | Missed |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, items in cue_groups.items():
        summary = cue_summary(items)
        lines.append(
            f"| {name} | {summary['events']} | {summary['detected']} | "
            f"{summary['recall']:.3f} | {summary['missed']} |"
        )
    lines += [
        "",
        "## Recall by broad annotation category (overlapping categories)",
        "",
        "| Category | Events | Det. event recall | Selected event recall | "
        "Selected frame recall | Missed (selected) | Missed no pose | Missed no pose/no gaze |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    det_map = {row["category"]: row for row in det_category}
    for row in category_rows:
        cat = row["category"]
        det_recall = det_map.get(cat, {}).get("event_recall", float("nan"))
        combo = missed_category_combo.get(cat, {})
        lines.append(
            f"| {cat} | {row['events']} | "
            f"{_fmt_num(det_recall)} | {row['event_recall']:.3f} | "
            f"{_fmt_num(row['frame_recall'])} | "
            f"{row['missed']} | {combo.get('no_pose', 0)} | "
            f"{combo.get('no_pose_no_gaze', 0)} |"
        )
    # Disjoint category combinations.
    combo_stats: dict[tuple[str, ...], list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for record in records:
        cats = tuple(sorted(
            c for c in str(record["categories"]).split(";") if c
        )) or ("unknown",)
        combo_stats[cats][0] += 1
        combo_stats[cats][1] += int(record["detected"])
        if not int(record["detected"]):
            combo_stats[cats][2] += 1
            if not int(record["pose_cue"]):
                combo_stats[cats][3] += 1
    lines += [
        "",
        "## Disjoint category combinations (selected model)",
        "",
        "| Category combination | Events | Detected | Event recall | Missed | Missed no pose |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cats, values in sorted(combo_stats.items(), key=lambda kv: (-kv[1][0], kv[0])):
        if values[0] < 2 and values[1] == values[0]:
            continue
        lines.append(
            f"| {'+'.join(cats)} | {values[0]} | {values[1]} | "
            f"{_safe_rate(values[1], values[0]):.3f} | {values[2]} | {values[3]} |"
        )
    lines += [
        "",
        "## Missed selected events: alarm-stage diagnosis",
        "",
        "| Stage | Missed events | Share of misses |",
        "|---|---:|---:|",
        f"| No pose crossing, no raw alarm | "
        f"{overall['missed_no_pose_no_raw_alarm']} | "
        f"{overall['missed_no_pose_no_raw_alarm'] / max(len(missed), 1):.1%} |",
        f"| Pose crossing, no raw alarm | "
        f"{overall['missed_pose_crossing_no_raw_alarm']} | "
        f"{overall['missed_pose_crossing_no_raw_alarm'] / max(len(missed), 1):.1%} |",
        f"| Raw alarm but not sustained | "
        f"{overall['missed_raw_alarm_but_not_sustained']} | "
        f"{overall['missed_raw_alarm_but_not_sustained'] / max(len(missed), 1):.1%} |",
    ]
    lines += [
        "",
        "## Selected missed events by broad category and cue",
        "",
        "| Category | Missed | Without pose cue | Without pose or gaze cue |",
        "|---|---:|---:|---:|",
    ]
    for cat, entry in sorted(missed_category_combo.items()):
        lines.append(
            f"| {cat} | {entry['missed']} | {entry['no_pose']} | "
            f"{entry['no_pose_no_gaze']} |"
        )
    lines += [
        "",
        "## Selected recall by driver/fold (outer test)",
        "",
        "| Driver | Fold | Events | Detected | Event recall | Missed | "
        "Missed no pose | Missed no pose/no gaze |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in driver_rows:
        lines.append(
            f"| {row['driver']} | {row['fold']} | {row['events']} | "
            f"{row['detected']} | {row['event_recall']:.3f} | {row['missed']} | "
            f"{row['missed_without_pose']} | {row['missed_without_pose_or_gaze']} |"
        )
    lines += [
        "",
        "## Top missed selected events (longest first)",
        "",
        "| Driver | Fold | Start | Duration (s) | Categories | Max |yaw| | Max |pitch| | "
        "Pose cue | Max gaze radial | Gaze cue | Max MAR | Detected |",
        "|---|---:|---:|---:|---|---:|---:|---|---:|---|---:|---:|",
    ]
    for r in sorted(missed, key=lambda item: -float(item["duration_s"]))[:30]:
        lines.append(
            f"| {r['driver']} | {r['fold']} | {r['start_frame']} | "
            f"{float(r['duration_s']):.2f} | {r['categories']} | "
            f"{_fmt_num(r['max_abs_yaw'])} | {_fmt_num(r['max_abs_pitch'])} | "
            f"{r['pose_cue']} | {_fmt_num(r['max_gaze_radial'])} | "
            f"{r['gaze_cue']} | {_fmt_num(r['max_mar'])} | {r['detected']} |"
        )
    lines += [
        "",
        "## Files",
        "",
        "- `selected_error_events.csv`: one row per scoped event with cue flags",
        "- `selected_category_recall.csv`, `selected_event_type_recall.csv`",
        "- `selected_driver_recall.csv`",
        "",
    ]
    (FEATURES_DIR / "selected_error_analysis.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    print("Selected overall:", overall)
    print("Missed cue combos:", missed_cue_combos)
    for name, items in cue_groups.items():
        print(" ", name, cue_summary(items))
    print("\nCategory comparison:")
    for row in category_rows:
        det_recall = det_map.get(row["category"], {}).get("event_recall")
        print(
            f"  {row['category']:16s} events={row['events']:3d} "
            f"det={_fmt_num(det_recall)} selected={row['event_recall']:.3f} "
            f"missed={row['missed']}"
        )
    print("\nDriver recall:")
    for row in driver_rows:
        print(
            f"  fold {row['fold']} {row['driver']:6s} {row['detected']}/{row['events']} "
            f"rec={row['event_recall']:.3f} miss={row['missed']} "
            f"no_pose={row['missed_without_pose']} "
            f"no_pose_no_gaze={row['missed_without_pose_or_gaze']}"
        )
    print(f"\nWrote {FEATURES_DIR / 'selected_error_analysis.md'}")


def _fmt_num(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(number):
        return "-"
    return f"{number:.2f}"


if __name__ == "__main__":
    main()
