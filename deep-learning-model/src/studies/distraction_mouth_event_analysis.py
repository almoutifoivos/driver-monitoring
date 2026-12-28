"""Which event types does the mouth crop help with?

Reads the paired face+eye / face+eye+mouth CV output from
``distraction_mouth_ablation`` and produces two event-level views:

1. Per-type recall at the model's own threshold and at matched 18% / 30%
   event-FA thresholds (thresholds selected on test labels are oracle
   diagnostics, as in the main ablation).
2. Event-level wins/losses: events detected by the full model but missed by
   face+eye, and vice versa, broken down by annotation type and duration.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_mouth_event_analysis.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import math
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from distraction_improve import runs, sustained_mask
from distraction_mouth_ablation import (
    DEFAULT_DIR,
    DEFAULT_LEFT,
    DEFAULT_RIGHT,
    SEEDS,
    own_threshold,
    read_predictions,
    test_rows_for,
)
from distraction_multicrop_fusion import (
    DURATION_BUCKETS,
    event_type_flags,
    load_annotation_masks,
    matched_fa_counts,
)
from wfml_config import RESULTS_DIR

MIN_EVENT_SECONDS = 0.8
MIN_PRED_FRAMES = 2
MATCHED_TARGETS = (0.18, 0.30)
TYPE_ORDER = (
    "talking/talking",
    "driver_actions/talking_to_passenger",
    "gaze_on_road/not_looking_road",
    "gaze_zone/left",
    "gaze_zone/right",
    "gaze_zone/infotainment",
    "gaze_zone/steering_wheel",
    "driver_actions/drinking",
    "driver_actions/hair_and_makeup",
    "driver_actions/phonecall_left",
    "driver_actions/phonecall_right",
)
TALK_TYPES = {
    "talking/talking",
    "driver_actions/talking_to_passenger",
}
GAZE_TYPES = {
    "gaze_on_road/not_looking_road",
    "gaze_zone/left",
    "gaze_zone/right",
    "gaze_zone/infotainment",
    "gaze_zone/steering_wheel",
}
CATEGORY_ORDER = ("talking_only", "gaze_only", "both", "other")


def mean_sd(values: list[float]) -> tuple[float, float]:
    clean = [value for value in values if math.isfinite(value)]
    if not clean:
        return float("nan"), float("nan")
    if len(clean) == 1:
        return clean[0], 0.0
    return float(stats.mean(clean)), float(stats.stdev(clean))


def fmt(value: float, digits: int = 3) -> str:
    return "n/a" if not math.isfinite(value) else f"{value:.{digits}f}"


def fmt_pair(mean: float, sd: float, digits: int = 3) -> str:
    return f"{fmt(mean, digits)} ± {fmt(sd, digits)}"


def threshold_maps(
    predictions: list[dict],
    thresholds: dict,
    left: str,
    right: str,
    target: float | None,
) -> dict[int, dict[str, float]]:
    """Per-seed cuts for each arm, either own FA30 or a matched-FA oracle."""
    output = {}
    for seed in SEEDS:
        cuts = {}
        for variant in (left, right):
            if target is None:
                cuts[variant] = own_threshold(thresholds, variant, seed)
            else:
                rows = test_rows_for(predictions, variant, seed)
                cut, _, _ = matched_fa_counts(rows, target)
                cuts[variant] = cut
        output[seed] = cuts
    return output


def event_records(
    predictions: list[dict],
    cuts_by_seed: dict[int, dict[str, float]],
    masks: dict[str, dict[str, np.ndarray]],
    left: str,
    right: str,
) -> list[dict]:
    """One record per strict scoped ground-truth event, per seed."""
    records = []
    for seed in SEEDS:
        by_variant = {}
        for variant in (left, right):
            rows = test_rows_for(predictions, variant, seed)
            lookup = {(row["session"], row["frame_index"]): row for row in rows}
            by_variant[variant] = lookup
        sessions = sorted({session for session, _ in by_variant[left]})
        for session in sessions:
            session_keys = sorted(
                key for key in by_variant[left] if key[0] == session)
            if not session_keys:
                continue
            left_rows = [by_variant[left][key] for key in session_keys]
            right_rows = [by_variant[right][key] for key in session_keys]
            # The two arms share the same test rows; guard against drift.
            if [row["frame_index"] for row in left_rows] != [
                    row["frame_index"] for row in right_rows]:
                raise SystemExit(f"row mismatch in {session}")
            times = np.asarray([row["timestamp"] for row in left_rows],
                               dtype=np.float64)
            truth = np.asarray([row["y_distracted"] == 1 for row in left_rows],
                               dtype=bool)
            pred_left = sustained_mask(
                np.asarray([row["p_smooth"] for row in left_rows])
                >= cuts_by_seed[seed][left], MIN_PRED_FRAMES)
            pred_right = sustained_mask(
                np.asarray([row["p_smooth"] for row in right_rows])
                >= cuts_by_seed[seed][right], MIN_PRED_FRAMES)
            for start, end in runs(truth):
                duration = float(times[end] - times[start])
                if duration < MIN_EVENT_SECONDS:
                    continue
                if any(left_rows[i]["y_unobservable"] == 1
                       for i in range(start, end + 1)):
                    continue
                if not any(left_rows[i]["m_scorable"] == 1
                           for i in range(start, end + 1)):
                    continue
                frame_start = int(left_rows[start]["frame_index"])
                frame_end = int(left_rows[end]["frame_index"])
                types = event_type_flags(
                    masks.get(session, {}), frame_start, frame_end)
                records.append({
                    "seed": seed,
                    "session": session,
                    "start": frame_start,
                    "end": frame_end,
                    "start_time": float(times[start]),
                    "duration": duration,
                    "types": types,
                    "detected_left": bool(pred_left[start:end + 1].any()),
                    "detected_right": bool(pred_right[start:end + 1].any()),
                })
    return records


def per_type_table(records: list[dict]) -> dict[str, dict]:
    """Aggregate event counts per annotation type; events can overlap types."""
    output: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"events": [], "left": [], "right": []})
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        by_seed[record["seed"]].append(record)
    for seed_records in by_seed.values():
        counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for record in seed_records:
            for name in record["types"]:
                counts[name][0] += 1
                counts[name][1] += int(record["detected_left"])
                counts[name][2] += int(record["detected_right"])
        for name, (events, left, right) in counts.items():
            output[name]["events"].append(events)
            output[name]["left"].append(left)
            output[name]["right"].append(right)
    return {
        name: {
            "events": mean_sd(values["events"]),
            "left": mean_sd(values["left"]),
            "right": mean_sd(values["right"]),
            "recall_left": mean_sd([
                left / events if events else float("nan")
                for events, left in zip(values["events"], values["left"])
            ]),
            "recall_right": mean_sd([
                right / events if events else float("nan")
                for events, right in zip(values["events"], values["right"])
            ]),
        }
        for name, values in output.items()
    }


def event_category(types: set[str]) -> str:
    has_talk = bool(types & TALK_TYPES)
    has_gaze = bool(types & GAZE_TYPES)
    if has_talk and has_gaze:
        return "both"
    if has_talk:
        return "talking_only"
    if has_gaze:
        return "gaze_only"
    return "other"


def category_table(records: list[dict]) -> dict[str, dict]:
    """Event counts and recall split by talking / gaze co-occurrence."""
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        by_seed[record["seed"]].append(record)
    output: dict[str, dict[str, list[float]]] = {
        name: {"events": [], "left": [], "right": []}
        for name in CATEGORY_ORDER
    }
    for seed_records in by_seed.values():
        counts = {name: [0, 0, 0] for name in CATEGORY_ORDER}
        for record in seed_records:
            name = event_category(record["types"])
            counts[name][0] += 1
            counts[name][1] += int(record["detected_left"])
            counts[name][2] += int(record["detected_right"])
        for name, (events, left, right) in counts.items():
            output[name]["events"].append(events)
            output[name]["left"].append(left)
            output[name]["right"].append(right)
    return {
        name: {
            "events": mean_sd(values["events"]),
            "left": mean_sd(values["left"]),
            "right": mean_sd(values["right"]),
            "recall_left": mean_sd([
                left / events if events else float("nan")
                for events, left in zip(values["events"], values["left"])
            ]),
            "recall_right": mean_sd([
                right / events if events else float("nan")
                for events, right in zip(values["events"], values["right"])
            ]),
        }
        for name, values in output.items()
    }


def per_duration_table(records: list[dict]) -> dict[str, dict]:
    output: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"events": [], "left": [], "right": []})
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        by_seed[record["seed"]].append(record)
    for seed_records in by_seed.values():
        counts = {label: [0, 0, 0] for _, _, label in DURATION_BUCKETS}
        for record in seed_records:
            for low, high, label in DURATION_BUCKETS:
                if low <= record["duration"] < high:
                    counts[label][0] += 1
                    counts[label][1] += int(record["detected_left"])
                    counts[label][2] += int(record["detected_right"])
                    break
        for label, (events, left, right) in counts.items():
            output[label]["events"].append(events)
            output[label]["left"].append(left)
            output[label]["right"].append(right)
    result = {}
    for label, values in output.items():
        result[label] = {
            "events": mean_sd(values["events"]),
            "left": mean_sd(values["left"]),
            "right": mean_sd(values["right"]),
        }
    return result


def unique_table(records: list[dict]) -> dict[str, dict]:
    """Event-level wins/losses, averaged over the five seeds."""
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        by_seed[record["seed"]].append(record)
    output: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"events": [], "right_only": [], "left_only": []})
    for seed_records in by_seed.values():
        counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for record in seed_records:
            names = set(record["types"]) | {"overall"}
            for name in names:
                counts[name][0] += 1
                counts[name][1] += int(
                    record["detected_right"] and not record["detected_left"])
                counts[name][2] += int(
                    record["detected_left"] and not record["detected_right"])
        for name, (events, right_only, left_only) in counts.items():
            output[name]["events"].append(events)
            output[name]["right_only"].append(right_only)
            output[name]["left_only"].append(left_only)
    return {
        name: {
            "events": mean_sd(values["events"]),
            "right_only": mean_sd(values["right_only"]),
            "left_only": mean_sd(values["left_only"]),
        }
        for name, values in output.items()
    }


def write_markdown(
    path: Path,
    own_records: list[dict],
    matched_records: dict[float, list[dict]],
    masks_available: bool,
    left: str,
    right: str,
) -> None:
    lines = [
        "# Which events does the mouth crop help with?",
        "",
        f"Paired CV: **{left}** (face+eye) vs **{right}** "
        "(face+eye+mouth), seeds 42–46, driver-disjoint folds. "
        "Event rule: predicted ≥2 frames, truth ≥0.8 s; strict observable "
        "scope only. Counts are averaged over the five seeds.",
        "",
        "## Own `scoped_event_fa30` threshold",
        "",
        "| Type | Events | Face+eye | Full | Δ recall (full − face+eye) |",
        "|---|---:|---:|---:|---:|",
    ]
    if masks_available:
        own_types = per_type_table(own_records)
        names = [name for name in TYPE_ORDER if name in own_types]
        names += sorted(set(own_types) - set(names))
        for name in names:
            values = own_types[name]
            delta = values["recall_right"][0] - values["recall_left"][0]
            lines.append(
                f"| {name} | {values['events'][0]:.0f} | "
                f"{fmt(values['recall_left'][0])} | "
                f"{fmt(values['recall_right'][0])} | {delta:+.3f} |")
    else:
        lines.append("| n/a | n/a | n/a | n/a | n/a |")

    lines += [
        "",
        "## Event category (own threshold)",
        "",
        "`both` = the event carries at least one talking annotation and at "
        "least one gaze annotation.  `talking_only` / `gaze_only` are the "
        "single-modality cases.  An event can appear in only one category.",
        "",
        "| Category | Events | Face+eye | Full | Δ recall |",
        "|---|---:|---:|---:|---:|",
    ]
    if masks_available:
        own_categories = category_table(own_records)
        for name in CATEGORY_ORDER:
            values = own_categories[name]
            delta = values["recall_right"][0] - values["recall_left"][0]
            lines.append(
                f"| {name} | {values['events'][0]:.0f} | "
                f"{fmt(values['recall_left'][0])} | "
                f"{fmt(values['recall_right'][0])} | {delta:+.3f} |")
    else:
        lines.append("| n/a | n/a | n/a | n/a | n/a |")

    lines += [
        "",
        "## Matched-FA per-type recall (oracle diagnostic)",
        "",
        "Thresholds are selected on outer-test labels to match the pooled "
        "event-FA rate.  This removes the operating-point effect.",
    ]
    for target in MATCHED_TARGETS:
        records = matched_records[target]
        lines += [
            "",
            f"### {target:.0%} event FA",
            "",
            "| Type | Events | Face+eye | Full | Δ recall |",
            "|---|---:|---:|---:|---:|",
        ]
        if masks_available:
            types = per_type_table(records)
            names = [name for name in TYPE_ORDER if name in types]
            names += sorted(set(types) - set(names))
            for name in names:
                values = types[name]
                delta = values["recall_right"][0] - values["recall_left"][0]
                lines.append(
                    f"| {name} | {values['events'][0]:.0f} | "
                    f"{fmt(values['recall_left'][0])} | "
                    f"{fmt(values['recall_right'][0])} | {delta:+.3f} |")
        else:
            lines.append("| n/a | n/a | n/a | n/a | n/a |")

    lines += [
        "",
        "## Event category at matched FA",
        "",
        "| Target FA | Category | Events | Face+eye | Full | Δ recall |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    if masks_available:
        for target in MATCHED_TARGETS:
            categories = category_table(matched_records[target])
            for name in CATEGORY_ORDER:
                values = categories[name]
                delta = values["recall_right"][0] - values["recall_left"][0]
                lines.append(
                    f"| {target:.0%} | {name} | {values['events'][0]:.0f} | "
                    f"{fmt(values['recall_left'][0])} | "
                    f"{fmt(values['recall_right'][0])} | {delta:+.3f} |")
    else:
        lines.append("| n/a | n/a | n/a | n/a | n/a | n/a |")

    lines += [
        "",
        "## Event-level wins and losses at own threshold",
        "",
        "`Full only` = detected by face+eye+mouth but missed by face+eye.  "
        "`Face+eye only` = the reverse.  Counts are averaged over the five "
        "seeds; each seed sees the same ground-truth events.",
        "",
        "| Type | Events | Full only | Face+eye only |",
        "|---|---:|---:|---:|",
    ]
    if masks_available:
        unique = unique_table(own_records)
        names = [name for name in TYPE_ORDER if name in unique]
        names += sorted(set(unique) - set(names))
        for name in names:
            values = unique[name]
            lines.append(
                f"| {name} | {values['events'][0]:.0f} | "
                f"{values['right_only'][0]:.1f} | "
                f"{values['left_only'][0]:.1f} |")
        overall = unique.get("overall")
        if overall:
            lines.append(
                f"| **All scoped events** | {overall['events'][0]:.0f} | "
                f"**{overall['right_only'][0]:.1f}** | "
                f"**{overall['left_only'][0]:.1f}** |")
    else:
        lines.append("| n/a | n/a | n/a | n/a |")

    lines += [
        "",
        "## Per-duration recall at own threshold",
        "",
        "| Duration | Events | Face+eye | Full | Δ recall |",
        "|---|---:|---:|---:|---:|",
    ]
    duration = per_duration_table(own_records)
    for _, _, label in DURATION_BUCKETS:
        if label not in duration:
            continue
        values = duration[label]
        left_recall = values["left"][0] / max(values["events"][0], 1)
        right_recall = values["right"][0] / max(values["events"][0], 1)
        lines.append(
            f"| {label} | {values['events'][0]:.0f} | "
            f"{left_recall:.3f} | {right_recall:.3f} | "
            f"{right_recall - left_recall:+.3f} |")

    lines += [
        "",
        "## How to read this",
        "",
        "- The eye crop is the gaze view.  The mouth crop is not expected to "
        "win gaze events; the relevant comparison is the non-gaze, "
        "observable-action events.",
        "- A mouth-crop justification should therefore rest on talking / "
        "talking-to-passenger (and any drinking / phone-at-mouth events), not "
        "on gaze-zone recall.",
        "- At matched FA, differences below ~0.03 event recall are small; the "
        "event-level win/loss column shows whether the change is a genuine "
        "detection gain or just a threshold shift.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--left", type=str, default=DEFAULT_LEFT)
    parser.add_argument("--right", type=str, default=DEFAULT_RIGHT)
    args = parser.parse_args()

    predictions = read_predictions(args.results / "predictions.csv")
    thresholds = json.loads(
        (args.results / "thresholds.json").read_text(encoding="utf-8"))
    masks = load_annotation_masks()
    masks_available = bool(masks)

    own_cuts = threshold_maps(predictions, thresholds, args.left, args.right,
                              None)
    own_records = event_records(predictions, own_cuts, masks, args.left,
                                args.right)
    matched_records = {
        target: event_records(
            predictions,
            threshold_maps(predictions, thresholds, args.left, args.right,
                           target),
            masks, args.left, args.right)
        for target in MATCHED_TARGETS
    }

    write_markdown(args.results / "mouth_event_analysis.md", own_records,
                   matched_records, masks_available, args.left, args.right)

    # Compact CSV for the thesis tables.
    rows = []
    for condition, records in (("own_fa30", own_records),
                               ("matched_18", matched_records[0.18]),
                               ("matched_30", matched_records[0.30])):
        types = per_type_table(records)
        for name, values in sorted(types.items()):
            rows.append({
                "condition": condition,
                "type": name,
                "events": values["events"][0],
                "recall_face_eye": values["recall_left"][0],
                "recall_full": values["recall_right"][0],
                "delta": values["recall_right"][0] - values["recall_left"][0],
            })
        categories = category_table(records)
        for name in CATEGORY_ORDER:
            values = categories[name]
            rows.append({
                "condition": condition,
                "type": f"category:{name}",
                "events": values["events"][0],
                "recall_face_eye": values["recall_left"][0],
                "recall_full": values["recall_right"][0],
                "delta": values["recall_right"][0] - values["recall_left"][0],
            })
    with (args.results / "mouth_event_types.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
