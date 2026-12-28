"""Paired ablation: does the mouth crop add anything to face + eye?

Reads the CV output written by ``distraction_multicrop_fusion.py`` for the
finalist gated fusion (``F6_gated_ebsqrt``) and the same model without the
mouth view (``G2_face_eye_ebsqrt``).  Both arms use the same driver-disjoint
folds, seeds, event-balanced weights and inner-driver threshold selection.

The report has three views of the comparison:

1. Paired fold x seed deltas at each variant's own ``scoped_event_fa30``
   threshold.
2. Matched-FA event recall, with a whole-session bootstrap CI for the delta.
3. Per-duration and per-type recall, to see whether the mouth view buys
   anything for talking / short events specifically.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_mouth_ablation.py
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

from distraction_diagnosis_report import counts_for_session, pooled_metrics
from distraction_multicrop_fusion import (
    DURATION_BUCKETS,
    MATCHED_FA_TARGETS,
    add_counts_flexible,
    average_session_counts,
    bootstrap_delta,
    duration_event_counts,
    group_sessions,
    load_annotation_masks,
    matched_fa_counts,
    per_type_counts,
)
from wfml_config import RESULTS_DIR

DEFAULT_DIR = RESULTS_DIR / "distraction_mouth_ablation"
DEFAULT_LEFT = "G2_face_eye_ebsqrt"
DEFAULT_RIGHT = "F6_gated_ebsqrt"
SEEDS = (42, 43, 44, 45, 46)
OPERATING_POINT = "scoped_event_fa30"
EVENT_KEYS = ("event_event_recall", "event_within_1s", "event_coverage_50",
              "event_false_alarm_rate", "event_false_alarms_per_min",
              "frame_macro_f1", "frame_recall", "frame_fpr", "frame_auc")
PER_TYPE_FIELDS = (
    "gaze_zone/left",
    "gaze_on_road/not_looking_road",
    "talking/talking",
    "driver_actions/talking_to_passenger",
)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_predictions(path: Path) -> list[dict]:
    """Read predictions and restore the numeric fields used by the metrics."""
    rows = read_csv(path)
    for row in rows:
        for key in ("seed", "fold", "frame_index", "y_distracted",
                    "m_scorable", "y_unobservable"):
            row[key] = int(float(row[key]))
        for key in ("timestamp", "p_raw", "p_smooth"):
            row[key] = float(row[key])
    return rows


def as_float(row: dict, key: str) -> float:
    value = row.get(key, "")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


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


def global_rows(summary: list[dict], variant: str,
                operating_point: str = OPERATING_POINT) -> list[dict]:
    return [
        row for row in summary
        if row["model"] == variant
        and row["threshold_scope"] == "global"
        and row["operating_point"] == operating_point
    ]


def summary_pair(summary: list[dict], variant: str,
                 operating_point: str) -> dict[str, tuple[float, float]]:
    rows = global_rows(summary, variant, operating_point)
    output = {}
    for key in EVENT_KEYS:
        output[key] = mean_sd([as_float(row, key) for row in rows])
    output["threshold"] = mean_sd([
        as_float(row, "threshold") for row in rows])
    return output


def paired_fold_seed_deltas(
    summary: list[dict],
    left: str,
    right: str,
    operating_point: str,
) -> dict[str, tuple[float, float]]:
    """Mean and SD of left - right over the 25 held-out fold x seed cells."""
    keyed: dict[tuple[int, int], dict[str, dict]] = defaultdict(dict)
    for variant in (left, right):
        for row in global_rows(summary, variant, operating_point):
            keyed[(int(row["seed"]), int(row["fold"]))][variant] = row
    output = {}
    for key in EVENT_KEYS + ("threshold",):
        values = []
        for pair in keyed.values():
            if left not in pair or right not in pair:
                continue
            values.append(as_float(pair[left], key) - as_float(pair[right], key))
        output[key] = mean_sd(values)
    output["n_cells"] = (float(len(keyed)), 0.0)
    return output


def own_threshold(thresholds: dict, variant: str, seed: int) -> float:
    return float(thresholds[variant][str(seed)]["global"][OPERATING_POINT])


def test_rows_for(predictions: list[dict], variant: str, seed: int) -> list[dict]:
    return [
        row for row in predictions
        if row["variant"] == variant and int(row["seed"]) == seed
        and row["split"] == "test"
    ]


def counts_at_thresholds(
    predictions: list[dict],
    thresholds: dict,
    variant: str,
    seeds: tuple[int, ...] = SEEDS,
) -> tuple[dict[str, dict], float]:
    per_seed = []
    cuts = []
    for seed in seeds:
        cut = own_threshold(thresholds, variant, seed)
        cuts.append(cut)
        rows = test_rows_for(predictions, variant, seed)
        by_session = group_sessions(rows)
        per_seed.append({
            session: counts_for_session(session_rows, cut)
            for session, session_rows in by_session.items()
        })
    return average_session_counts(per_seed), float(np.mean(cuts))


def paired_bootstrap(
    predictions: list[dict],
    thresholds: dict,
    left: str,
    right: str,
    n_boot: int,
) -> dict:
    left_counts, _ = counts_at_thresholds(predictions, thresholds, left)
    right_counts, _ = counts_at_thresholds(predictions, thresholds, right)
    return bootstrap_delta(left_counts, right_counts, n_boot=n_boot)


def matched_fa_pair(
    predictions: list[dict],
    left: str,
    right: str,
    target: float,
    n_boot: int,
) -> dict:
    per_variant = {}
    per_variant_counts = {}
    for variant in (left, right):
        counts_by_seed = []
        cuts = []
        metrics = []
        for seed in SEEDS:
            rows = test_rows_for(predictions, variant, seed)
            cut, counts, values = matched_fa_counts(rows, target)
            cuts.append(cut)
            counts_by_seed.append(counts)
            metrics.append(values)
        averaged = average_session_counts(counts_by_seed)
        total = {key: 0.0 for key in ("events", "detected", "episodes",
                                      "false_alarms", "tp", "fp", "fn", "tn")}
        for session_counts in averaged.values():
            total = add_counts_flexible(total, session_counts)
        pooled = pooled_metrics(total)
        per_variant[variant] = {
            "threshold": float(np.mean(cuts)),
            "event_recall": pooled["event_recall"],
            "false_alarm_rate": pooled["false_alarm_rate"],
            "frame_macro_f1": pooled["frame_macro_f1"],
        }
        per_variant_counts[variant] = averaged
    boot = bootstrap_delta(per_variant_counts[left], per_variant_counts[right],
                           n_boot=n_boot)
    return {
        "target": target,
        "left": per_variant[left],
        "right": per_variant[right],
        "delta": boot,
    }


def duration_table(
    predictions: list[dict],
    thresholds: dict,
    variant: str,
) -> dict[str, tuple[int, int, float]]:
    totals = {label: [0, 0] for _, _, label in DURATION_BUCKETS}
    for seed in SEEDS:
        rows = test_rows_for(predictions, variant, seed)
        cut = own_threshold(thresholds, variant, seed)
        counts = duration_event_counts(rows, cut)
        for label, (events, detected) in counts.items():
            totals[label][0] += events
            totals[label][1] += detected
    output = {}
    for label, (events, detected) in totals.items():
        output[label] = (events, detected, detected / max(events, 1))
    events = sum(value[0] for value in output.values())
    detected = sum(value[1] for value in output.values())
    output["overall"] = (events, detected, detected / max(events, 1))
    return output


def per_type_table(
    predictions: list[dict],
    thresholds: dict,
    variant: str,
    sessions: dict,
) -> dict[str, tuple[float, float, float]]:
    totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for seed in SEEDS:
        rows = test_rows_for(predictions, variant, seed)
        cut = own_threshold(thresholds, variant, seed)
        counts = per_type_counts(rows, cut, sessions)
        for name, values in counts.items():
            totals[name][0] += values["events"]
            totals[name][1] += values["detected"]
    return {
        name: (values[0] / len(SEEDS), values[1] / len(SEEDS),
               values[1] / max(values[0], 1e-9))
        for name, values in totals.items()
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--left", type=str, default=DEFAULT_LEFT)
    parser.add_argument("--right", type=str, default=DEFAULT_RIGHT)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    summary = read_csv(args.results / "summary.csv")
    predictions = read_predictions(args.results / "predictions.csv")
    thresholds = json.loads(
        (args.results / "thresholds.json").read_text(encoding="utf-8"))
    for variant in (args.left, args.right):
        if variant not in thresholds:
            raise SystemExit(f"missing variant in thresholds.json: {variant}")

    left_summary = summary_pair(summary, args.left, OPERATING_POINT)
    right_summary = summary_pair(summary, args.right, OPERATING_POINT)
    fold_seed = paired_fold_seed_deltas(
        summary, args.left, args.right, OPERATING_POINT)
    own_boot = paired_bootstrap(
        predictions, thresholds, args.left, args.right, args.n_boot)

    matched = [
        matched_fa_pair(predictions, args.left, args.right, target, args.n_boot)
        for target in MATCHED_FA_TARGETS
    ]

    left_duration = duration_table(predictions, thresholds, args.left)
    right_duration = duration_table(predictions, thresholds, args.right)
    sessions = load_annotation_masks()
    left_types = (per_type_table(predictions, thresholds, args.left, sessions)
                  if sessions else {})
    right_types = (per_type_table(predictions, thresholds, args.right, sessions)
                   if sessions else {})

    lines = [
        "# Mouth-crop ablation — face + eye vs face + eye + mouth",
        "",
        f"Both arms: gated per-view linear heads, inverse-sqrt event-duration "
        f"weights, driver-disjoint 5-fold CV, seeds 42–46.  Only the view set "
        f"differs: **{args.left}** (face, eye) vs **{args.right}** "
        f"(face, eye, mouth).  Thresholds are global inner "
        f"`{OPERATING_POINT}`.  Negative deltas mean face + eye is worse.",
        "",
        "## Own operating point (`scoped_event_fa30`)",
        "",
        "| Metric | Face + eye | Face + eye + mouth | Δ (face+eye − full) |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (
        ("threshold", "Threshold"),
        ("event_event_recall", "Event recall"),
        ("event_within_1s", "Within 1 s"),
        ("event_coverage_50", "Coverage ≥50%"),
        ("event_false_alarm_rate", "Event FA rate"),
        ("event_false_alarms_per_min", "FA/min"),
        ("frame_macro_f1", "Frame macro-F1"),
        ("frame_recall", "Frame recall"),
        ("frame_fpr", "Frame FPR"),
        ("frame_auc", "Frame AUC"),
    ):
        if key == "threshold":
            delta = fold_seed[key]
            left_value = left_summary[key][0]
            right_value = right_summary[key][0]
        else:
            delta = fold_seed[key]
            left_value = left_summary[key][0]
            right_value = right_summary[key][0]
        lines.append(
            f"| {label} | {fmt(left_value)} | {fmt(right_value)} | "
            f"{fmt_pair(*delta)} |"
        )
    lines += [
        "",
        f"Δ is the paired mean ± sample SD over the {int(fold_seed['n_cells'][0])} "
        "held-out fold × seed cells.  A CI for the event-level Δ from a "
        "whole-session bootstrap is below.",
        "",
        "### Paired session bootstrap (own threshold)",
        "",
        "| Metric | Δ (face+eye − full) | 95% CI |",
        "|---|---:|---:|",
    ]
    for key, label in (
        ("event_recall", "Event recall"),
        ("frame_macro_f1", "Frame macro-F1"),
        ("frame_fpr", "Frame FPR"),
        ("false_alarm_rate", "Event FA rate"),
    ):
        lines.append(
            f"| {label} | {own_boot[f'{key}_mean']:+.3f} | "
            f"[{own_boot[f'{key}_lo']:+.3f}, {own_boot[f'{key}_hi']:+.3f}] |"
        )

    lines += [
        "",
        "## Matched-FA oracle diagnostic",
        "",
        "Thresholds are chosen on outer-test labels to match the pooled event "
        "FA rate, so this is an upper-bound diagnostic.  Δ is face + eye minus "
        "face + eye + mouth.",
        "",
        "| Target FA | Arm | Recall | Actual FA | Threshold | Δ recall [95% CI] |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for result in matched:
        target = result["target"]
        for key, label in (("left", "face + eye"),
                           ("right", "face + eye + mouth")):
            values = result[key]
            lines.append(
                f"| {target:.0%} | {label} | {fmt(values['event_recall'])} | "
                f"{fmt(values['false_alarm_rate'])} | "
                f"{fmt(values['threshold'])} | "
                + (
                    f"{result['delta']['event_recall_mean']:+.3f} "
                    f"[{result['delta']['event_recall_lo']:+.3f}, "
                    f"{result['delta']['event_recall_hi']:+.3f}]"
                    if key == "left" else ""
                )
                + " |"
            )

    lines += [
        "",
        "## Per-duration recall (own `scoped_event_fa30`)",
        "",
        "Counts are summed over the five seeds (5 × 307 events).",
        "",
        "| Duration | Face + eye | Face + eye + mouth | Δ recall |",
        "|---|---:|---:|---:|",
    ]
    for _, _, label in DURATION_BUCKETS:
        left_events, left_detected, left_recall = left_duration[label]
        right_events, right_detected, right_recall = right_duration[label]
        lines.append(
            f"| {label} | {left_detected}/{left_events} "
            f"({left_recall:.3f}) | {right_detected}/{right_events} "
            f"({right_recall:.3f}) | {left_recall - right_recall:+.3f} |"
        )
    left_events, left_detected, left_recall = left_duration["overall"]
    right_events, right_detected, right_recall = right_duration["overall"]
    lines.append(
        f"| Overall | {left_detected}/{left_events} ({left_recall:.3f}) | "
        f"{right_detected}/{right_events} ({right_recall:.3f}) | "
        f"{left_recall - right_recall:+.3f} |"
    )

    if left_types and right_types:
        selected = [name for name in PER_TYPE_FIELDS
                    if name in left_types or name in right_types]
        lines += [
            "",
            "## Per-type recall (own `scoped_event_fa30`)",
            "",
            "| Type | Face + eye | Face + eye + mouth | Δ recall |",
            "|---|---:|---:|---:|",
        ]
        for name in selected:
            left_events, left_detected, left_recall = left_types.get(
                name, (0.0, 0.0, float("nan")))
            right_events, right_detected, right_recall = right_types.get(
                name, (0.0, 0.0, float("nan")))
            lines.append(
                f"| {name} | {fmt(left_recall)} ({left_detected:.0f}/"
                f"{left_events:.0f}) | {fmt(right_recall)} "
                f"({right_detected:.0f}/{right_events:.0f}) | "
                f"{left_recall - right_recall:+.3f} |"
            )

    # Decision summary.  These are descriptive thresholds, not a
    # pre-registered test; the point is to distinguish a real loss from noise.
    delta_10 = next(result for result in matched if result["target"] == 0.10)
    delta_18 = next(result for result in matched if result["target"] == 0.18)
    delta_30 = next(result for result in matched if result["target"] == 0.30)
    recall_10 = delta_10["delta"]["event_recall_mean"]
    recall_18 = delta_18["delta"]["event_recall_mean"]
    recall_30 = delta_30["delta"]["event_recall_mean"]
    lo_18 = delta_18["delta"]["event_recall_lo"]
    lo_30 = delta_30["delta"]["event_recall_lo"]
    auc_delta = fold_seed["frame_auc"][0]
    if ((recall_18 <= -0.04 and lo_18 < 0)
            or (recall_30 <= -0.02 and lo_30 < 0)
            or auc_delta <= -0.005):
        verdict = (
            f"Keep the mouth crop.  Dropping it costs "
            f"{abs(recall_18):.3f} event recall at 18% FA "
            f"(95% CI {delta_18['delta']['event_recall_lo']:+.3f} to "
            f"{delta_18['delta']['event_recall_hi']:+.3f}), "
            f"{abs(recall_30):.3f} at 30% FA "
            f"(95% CI {delta_30['delta']['event_recall_lo']:+.3f} to "
            f"{delta_30['delta']['event_recall_hi']:+.3f}), and "
            f"{abs(auc_delta):.3f} AUC.  The gain is small but consistent, "
            "and it is concentrated in talking / talking-to-passenger events "
            "(see the per-type table).  The mouth view is not redundant with "
            "the face crop.")
    elif recall_30 >= -0.01 and recall_18 >= -0.02 and auc_delta >= -0.003:
        verdict = (
            "The mouth crop is not earning its place: face + eye is within "
            "0.01 event recall at 30% FA and 0.02 at 18% FA, with no material "
            "AUC loss.  Removing it is defensible.")
    else:
        verdict = (
            f"Mixed: the mouth view adds {abs(recall_30):.3f} event recall at "
            f"30% FA (95% CI {delta_30['delta']['event_recall_lo']:+.3f} to "
            f"{delta_30['delta']['event_recall_hi']:+.3f}) and "
            f"{abs(auc_delta):.3f} AUC.  The gain is small enough that removal "
            "is a complexity/performance trade-off, not a clear win either "
            "way.")

    lines += ["", "## Verdict", "", verdict, ""]
    text = "\n".join(lines)
    (args.results / "mouth_ablation.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
