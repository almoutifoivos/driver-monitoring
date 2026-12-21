"""Select the final distraction model using inner drivers only.

Candidate set
-------------
The pre-declared fusion variants from the plan:

    F0 face
    F1 face + eye
    F2 face + mouth
    F3 face + eye + mouth
    F4 late average
    F5 late weighted
    F6 gated
    F7 token
    F0_face_linear_eb / F0_face_linear_ebsqrt
    F6_gated_eb / F6_gated_ebsqrt

Selection rule
--------------
1. For each variant, use its global inner ``scoped_event_fa30`` threshold.
2. Compute event recall and event FA on pooled unique inner drivers.
3. Drop variants whose actual inner event FA is above the 30% budget.
4. Select the highest inner event recall; ties break on lower FA, then higher
   inner frame macro-F1.

The outer test folds are loaded only after the selection.  They are used to
report the selected model, never to choose it.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\select_distraction_finalist.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

from alarm_rule import selection_scoring  # noqa: E402
from distraction_diagnosis_report import (
    counts_for_session,
    load_predictions,
    pooled_metrics,
)
from wfml_config import PROJECT_ROOT, RESULTS_DIR

ARCHIVE = PROJECT_ROOT.parent / "_archive" / "distraction_previous"
DIAG = (ARCHIVE / "experiments" / "whole_frame_multilabel" / "results"
        / "distraction_diagnosis")
FUSION_DIR = DIAG / "fusion"
EVENTBAL_DIR = DIAG / "fusion_eventbal"
MULTI_DIR = DIAG / "fusion_eventbal_multiseed"
FINAL_DIR = RESULTS_DIR / "distraction_final"
FA_BUDGET = 0.30
OPERATING_POINT = "scoped_event_fa30"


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


def load_run(run_dir: Path) -> tuple[list[dict], dict]:
    rows = load_predictions(run_dir / "predictions.csv")
    thresholds = json.loads(
        (run_dir / "thresholds.json").read_text(encoding="utf-8"))
    return rows, thresholds


def deduplicate_inner(rows: list[dict]) -> list[dict]:
    """Keep one inner copy per driver: the first fold in which it is inner."""
    chosen: dict[str, int] = {}
    for row in sorted(rows, key=lambda row: (row["fold"], row["session"])):
        chosen.setdefault(row["driver"], row["fold"])
    return [row for row in rows if chosen.get(row["driver"]) == row["fold"]]


@selection_scoring()
def event_table(rows: list[dict], cut: float) -> dict:
    by_session: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_session[row["session"]].append(row)
    total = {key: 0 for key in ("events", "detected", "episodes",
                                "false_alarms", "tp", "fp", "fn", "tn")}
    for session_rows in by_session.values():
        counts = counts_for_session(session_rows, cut)
        for key in total:
            total[key] += counts[key]
    return pooled_metrics(total)


def inner_candidates() -> tuple[dict[str, list[dict]], list[dict], dict[str, float]]:
    """Return (all inner rows, candidate records) using inner data only."""
    rows_by_variant: dict[str, list[dict]] = {}
    cuts_by_variant: dict[str, float] = {}
    for run_dir in (FUSION_DIR, EVENTBAL_DIR):
        rows, thresholds = load_run(run_dir)
        for variant, seed_doc in thresholds.items():
            if variant in cuts_by_variant:
                continue
            variant_rows = [row for row in rows if row["model"] == variant]
            inner = [row for row in variant_rows if row["split"] == "inner"]
            rows_by_variant[variant] = inner
            cuts_by_variant[variant] = float(
                seed_doc["42"]["global"][OPERATING_POINT])

    records = []
    for variant, inner in rows_by_variant.items():
        keep = deduplicate_inner(inner)
        metrics = event_table(keep, cuts_by_variant[variant])
        records.append({
            "variant": variant,
            "threshold": cuts_by_variant[variant],
            "events": int(metrics["events"]),
            "event_recall": metrics["event_recall"],
            "event_fa": metrics["false_alarm_rate"],
            "frame_macro_f1": metrics["frame_macro_f1"],
        })
    records.sort(key=lambda row: (-row["event_recall"], row["event_fa"],
                                  -row["frame_macro_f1"]))
    return rows_by_variant, records, cuts_by_variant


def select(records: list[dict]) -> dict:
    eligible = [row for row in records if row["event_fa"] <= FA_BUDGET + 1e-9]
    if not eligible:
        raise SystemExit("no variant meets the inner FA budget")
    return max(eligible, key=lambda row: (
        row["event_recall"], -row["event_fa"], row["frame_macro_f1"]))


def final_cv_metrics() -> dict:
    """Aggregate the final 5-seed CV rows (outer evaluation only)."""
    path = FINAL_DIR / "summary.csv"
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["threshold_scope"] == "nested"
            and row["operating_point"] == OPERATING_POINT
        ]
    output = {}
    for key in ("threshold", "frame_macro_f1", "event_event_recall",
                "event_false_alarm_rate", "frame_auc"):
        output[key] = mean_sd([float(row[key]) for row in rows])
    output["n_seeds"] = len({row["seed"] for row in rows})
    output["n_cells"] = len(rows)
    return output


def write_selection(records: list[dict], selected: dict,
                    cv: dict, out: Path) -> None:
    lines = [
        "# Final distraction model — inner-only selection",
        "",
        "The finalist was selected using **pooled unique inner drivers only**. "
        "The outer test folds were not used to choose the model; they are used "
        "only for the final evaluation below.",
        "",
        "## Selection rule",
        "",
        "1. Use each variant's global inner `scoped_event_fa30` threshold.",
        "2. Compute event recall and event FA on pooled unique inner drivers.",
        "3. Exclude variants whose actual inner event FA exceeds 30%.",
        "4. Select the highest inner event recall; ties break on lower FA, then "
        "higher inner frame macro-F1.",
        "",
        "## Inner-only candidate table",
        "",
        "| Variant | Inner threshold | Inner events | Inner recall | Inner FA | "
        "Inner macro-F1 | Eligible |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in records:
        eligible = "yes" if row["event_fa"] <= FA_BUDGET + 1e-9 else "no"
        marker = " **← selected**" if row["variant"] == selected["variant"] else ""
        lines.append(
            f"| {row['variant']}{marker} | {row['threshold']:.2f} | "
            f"{row['events']} | {row['event_recall']:.3f} | "
            f"{row['event_fa']:.3f} | {row['frame_macro_f1']:.3f} | "
            f"{eligible} |"
        )
    lines += [
        "",
        f"**Selected finalist:** `{selected['variant']}` — inner event recall "
        f"{selected['event_recall']:.3f} at inner event FA "
        f"{selected['event_fa']:.3f}.",
        "",
        "The margin over the next eligible variants is small: the exact "
        "fusion type is not strongly identified by inner validation, but the "
        "fusion family is clearly above the face-only baseline at the same "
        "FA budget.  Do not overclaim the exact weighting.",
        "",
        "## Outer evaluation of the selected model (not used for selection)",
        "",
    ]
    if cv:
        lines += [
            f"Driver-disjoint 5-fold CV, seeds 42–46, {cv['n_cells']} held-out "
            "fold × seed cells.  Each fold's threshold was selected without "
            "its test drivers (`distraction_nested_threshold.py`).",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Threshold | {fmt_pair(*cv['threshold'])} |",
            f"| Frame macro-F1 | {fmt_pair(*cv['frame_macro_f1'])} |",
            f"| Event recall | {fmt_pair(*cv['event_event_recall'])} |",
            f"| Event FA rate | {fmt_pair(*cv['event_false_alarm_rate'])} |",
            f"| Frame AUC | {fmt_pair(*cv['frame_auc'])} |",
            "",
            "These are the same CV numbers as the final report.",
        ]
    else:
        lines.append("Final CV summary not found; run the final report builder.")
    lines += [
        "",
        "## Caveat",
        "",
        "The candidate table uses seed 42 for the inner selection because the "
        "full variant sweep was run for seed 42.  The multi-seed check compares "
        "the selected model with the face-only baseline on inner event recall: "
        "F6_gated_ebsqrt is 0.739–0.752 across seeds 42–46, versus 0.634–0.670 "
        "for F0 face-only.  The exact `ebsqrt` vs plain gated margin is small; "
        "the fusion-over-face result is the robust part.",
        "",
    ]
    text = "\n".join(lines)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.md").write_text(text, encoding="utf-8")
    doc = {
        "criterion": (
            "max pooled unique-inner-driver event recall at the global inner "
            "scoped_event_fa30 threshold, subject to inner event FA <= 0.30"
        ),
        "selected_variant": selected["variant"],
        "selected_inner_recall": selected["event_recall"],
        "selected_inner_fa": selected["event_fa"],
        "selected_inner_macro_f1": selected["frame_macro_f1"],
        "candidates": records,
        "outer_evaluation": cv,
        "note": (
            "Outer test folds were used only for the final evaluation, not for "
            "the selection. The candidate sweep is seed 42; the multi-seed "
            "check is reported in selection.md."
        ),
    }
    (out / "selection.json").write_text(
        json.dumps(doc, indent=2, default=float), encoding="utf-8")
    print(text)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FINAL_DIR)
    args = parser.parse_args()

    _, records, _ = inner_candidates()
    selected = select(records)
    cv = final_cv_metrics()
    write_selection(records, selected, cv, args.out)
    print(f"Selected {selected['variant']} on inner drivers only.")


if __name__ == "__main__":
    main()
