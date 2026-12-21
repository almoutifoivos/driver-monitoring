"""Build the final-only distraction results bundle and figures.

Source: the 5-seed F6_gated_ebsqrt run in ``fusion_eventbal_multiseed``.
Output:
    experiments/whole_frame_multilabel/results/distraction_final/
    experiments/whole_frame_multilabel/results/report_tables/distraction_final/
    outputs/final_report/offline/ (PNG only)

Only the final model is copied.  No previous variant rows are retained.
No model is trained here.

The archived run applied one threshold, selected on drivers that are test
drivers in other folds, to every fold.  Here each fold uses its own threshold
from ``distraction_nested_threshold.py``, selected without its test drivers,
and the held-out metrics are recomputed from the saved test scores.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from distraction_diagnosis_report import pooled_metrics  # noqa: E402
from distraction_improve import mean_sd  # noqa: E402
from distraction_multicrop_fusion import (  # noqa: E402
    DURATION_BUCKETS,
    MATCHED_FA_TARGETS,
    average_session_counts,
    duration_event_counts,
    load_annotation_masks,
    matched_fa_counts,
    per_type_counts,
)
from distraction_observable_eval import scoped_event_metrics  # noqa: E402
from distraction_scoped_threshold_eval import evaluate  # noqa: E402
from train_final_distraction_f6 import DEPLOY_NOTE, load_cv_metrics  # noqa: E402
from wfml_config import RESULTS_DIR  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DIAG = RESULTS_DIR / "distraction_diagnosis"
ARCHIVE_ROOT = PROJECT_ROOT.parent / "_archive" / "distraction_previous"
SOURCE = DIAG / "fusion_eventbal_multiseed"
if not SOURCE.is_dir():
    SOURCE = (ARCHIVE_ROOT / "experiments" / "whole_frame_multilabel"
              / "results" / "distraction_diagnosis" / "fusion_eventbal_multiseed")
FINAL_RESULTS = RESULTS_DIR / "distraction_final"
FINAL_OUTPUT = PROJECT_ROOT.parent / "outputs" / "final_report" / "offline"  # PNG only
FINAL_TABLES = RESULTS_DIR / "report_tables" / "distraction_final"
NESTED_THRESHOLDS = FINAL_RESULTS / "nested_thresholds.json"
CHECKPOINT = PROJECT_ROOT / "checkpoints" / "distraction_final"
MODEL = "F6_gated_ebsqrt"
SEED = 42
SCOPE_NAME = "nested"
OPERATING_POINTS = ("scoped_event_fa30", "scoped_f1")
SAVED_POINTS = ("scoped_f1", "scoped_fpr05", "scoped_event_fa30")
THRESHOLD_TEXT = "selected for each fold without that fold's test drivers"
SCORED_EVENTS = 776
TOTAL_EVENTS = 813
EVENT_RULE = "alarm = 2 samples in a row, counted from the second; truth >= 0.8 s"
SCOPE = "visible and mixed events, 776/813 events"

METRICS = (
    ("threshold", "Threshold"),
    ("frame_macro_f1", "Frame macro-F1"),
    ("frame_recall", "Frame recall"),
    ("frame_fpr", "Frame FPR"),
    ("frame_auc", "Frame AUC"),
    ("event_event_recall", "Event recall"),
    ("event_within_1s", "Within 1 s"),
    ("event_coverage_50", "Coverage ≥50%"),
    ("event_false_alarm_rate", "Event FA rate"),
    ("event_false_alarms_per_min", "FA/min"),
)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def filter_rows(rows: list[dict], **conditions: str) -> list[dict]:
    return [row for row in rows
            if all(row.get(key) == value for key, value in conditions.items())]


def filter_variant_json(path: Path, variant: str) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    return {variant: doc[variant]} if variant in doc else {}


def aggregate(rows: list[dict], operating_point: str) -> dict:
    """Mean and sample SD across the held-out fold x seed cells.

    The reported uncertainty is the fold-level spread (5 folds x 5 seeds),
    not the seed-to-seed spread of the per-fold means.
    """
    subset = [
        row for row in rows
        if row["threshold_scope"] == SCOPE_NAME
        and row["operating_point"] == operating_point
    ]
    output = {}
    for key, _ in METRICS:
        values = [float(row[key]) for row in subset
                  if math.isfinite(float(row[key]))]
        output[key] = mean_sd(values)
    output["n_seeds"] = len({int(row["seed"]) for row in subset})
    output["n_cells"] = len(subset)
    output["sd_basis"] = "fold"
    return output


def fmt_pair(mean: float, sd: float) -> str:
    return f"{mean:.3f} ± {sd:.3f}"


def nested_metrics(predictions: list[dict], nested: dict
                   ) -> tuple[list[dict], list[dict], list[dict]]:
    """Held-out summary, duration and type rows at each fold's own threshold."""
    masks = load_annotation_masks()
    if not masks:
        raise SystemExit("annotations are needed for the per-type table")
    tests: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in predictions:
        if row["split"] == "test":
            tests[(row["seed"], row["fold"])].append({
                "fold": int(row["fold"]),
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "m_scorable": int(row["m_scorable"]),
                "y_unobservable": int(row["y_unobservable"]),
                "p_smooth": float(row["p_smooth"]),
            })
    seeds = sorted({seed for seed, _ in tests})
    summary: list[dict] = []
    durations: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    types: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for (seed, fold), rows in sorted(tests.items()):
        cuts = nested[seed][fold]
        summary += [
            {**row, "seed": seed}
            for row in evaluate(rows, scorable_lookup(rows), cuts, SCOPE_NAME, MODEL)
            if row["operating_point"] in SAVED_POINTS
        ]
        counts = duration_event_counts(rows, cuts["scoped_event_fa30"])
        for bucket, (events, detected) in counts.items():
            for label in (bucket, "overall"):
                durations[(seed, label)][0] += events
                durations[(seed, label)][1] += detected
        for name, value in per_type_counts(rows, cuts["scoped_f1"], masks).items():
            types[name][0] += value["events"] / len(seeds)
            types[name][1] += value["detected"] / len(seeds)

    labels = [label for _, _, label in DURATION_BUCKETS] + ["overall"]
    duration = [{
        "variant": MODEL, "seed": seed, "bucket": label,
        "events": durations[(seed, label)][0],
        "detected": durations[(seed, label)][1],
        "recall": durations[(seed, label)][1] / max(durations[(seed, label)][0], 1),
    } for seed in seeds for label in labels]
    per_type = [{
        "variant": MODEL, "type": name, "events": events, "detected": detected,
        "recall": detected / max(events, 1e-9),
    } for name, (events, detected) in types.items()]
    return summary, duration, per_type


def matched_fa_rows(predictions: list[dict]) -> list[dict]:
    """Oracle recall at fixed false-alarm rates (threshold set on test labels)."""
    tests: dict[str, list[dict]] = defaultdict(list)
    for row in predictions:
        if row["split"] == "test":
            tests[row["seed"]].append({
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "m_scorable": int(row["m_scorable"]),
                "y_unobservable": int(row["y_unobservable"]),
                "p_smooth": float(row["p_smooth"]),
            })
    output = []
    for target in MATCHED_FA_TARGETS:
        results = [matched_fa_counts(rows, target) for rows in tests.values()]
        averaged = average_session_counts([counts for _, counts, _ in results])
        metrics = pooled_metrics({
            key: sum(counts[key] for counts in averaged.values())
            for key in next(iter(averaged.values()))})
        output.append({
            "variant": MODEL, "target_fa": target,
            "actual_fa": metrics["false_alarm_rate"],
            "event_recall": metrics["event_recall"],
            "frame_macro_f1": metrics["frame_macro_f1"],
            "threshold_mean": float(np.mean([cut for cut, _, _ in results])),
            "n_seeds": len(results),
        })
    return output


def matched_recalls() -> dict[float, float]:
    return {float(row["target_fa"]): float(row["event_recall"])
            for row in read_csv(FINAL_RESULTS / "matched_fa.csv")}


def copy_filtered_results() -> tuple[list[dict], dict]:
    archived = filter_rows(read_csv(SOURCE / "summary.csv"), model=MODEL)
    if not archived:
        raise SystemExit(f"no {MODEL} rows in {SOURCE / 'summary.csv'}")
    if not NESTED_THRESHOLDS.is_file():
        raise SystemExit(f"run distraction_nested_threshold.py first: "
                         f"missing {NESTED_THRESHOLDS}")
    nested = json.loads(NESTED_THRESHOLDS.read_text(encoding="utf-8"))[MODEL]
    FINAL_RESULTS.mkdir(parents=True, exist_ok=True)

    predictions = filter_rows(read_csv(SOURCE / "predictions.csv"), variant=MODEL)
    for row in predictions:
        cuts = nested[row["seed"]][row["fold"]]
        for point in SAVED_POINTS:
            row[f"threshold_{point}"] = cuts[point]
    write_csv(FINAL_RESULTS / "predictions.csv", predictions)

    summary, duration, per_type = nested_metrics(predictions, nested)
    per_fold = filter_rows(archived, threshold_scope="per_fold")
    write_csv(FINAL_RESULTS / "summary.csv", per_fold + summary,
              list(archived[0].keys()))
    write_csv(FINAL_RESULTS / "duration_recall.csv", duration)
    write_csv(FINAL_RESULTS / "per_type.csv", per_type)

    # ``global`` is kept only as the source of the deployed threshold.
    thresholds = filter_variant_json(SOURCE / "thresholds.json", MODEL)
    for seed, folds in nested.items():
        thresholds[MODEL][seed][SCOPE_NAME] = folds
    (FINAL_RESULTS / "thresholds.json").write_text(
        json.dumps(thresholds, indent=2, default=float), encoding="utf-8")
    (FINAL_RESULTS / "training.json").write_text(
        json.dumps(filter_variant_json(SOURCE / "training.json", MODEL),
                   indent=2, default=float), encoding="utf-8")

    matched = matched_fa_rows(predictions)
    matched_fields = ["variant", "target_fa", "actual_fa", "event_recall",
                      "frame_macro_f1", "threshold_mean", "n_seeds"]
    write_csv(FINAL_RESULTS / "matched_fa.csv", matched, matched_fields)

    model_card = json.loads((CHECKPOINT / "model_card.json").read_text(encoding="utf-8"))
    model_card["cv"] = load_cv_metrics()
    model_card["note"] = DEPLOY_NOTE
    (CHECKPOINT / "model_card.json").write_text(
        json.dumps(model_card, indent=2, default=float), encoding="utf-8")
    (FINAL_RESULTS / "model_card.json").write_text(
        json.dumps(model_card, indent=2, default=float), encoding="utf-8")
    FINAL_OUTPUT.mkdir(parents=True, exist_ok=True)
    FINAL_TABLES.mkdir(parents=True, exist_ok=True)
    for name in ("selection.md", "selection.json"):
        source = FINAL_RESULTS / name
        if source.is_file():
            (FINAL_TABLES / name).write_text(
                source.read_text(encoding="utf-8"), encoding="utf-8")
    return summary, model_card


def write_duration_md(duration: list[dict]) -> None:
    labels = ["0-1.5s", "1.5-3s", "3-6s", "6s+", "overall"]
    lines = [
        "# Final model — event recall by duration",
        "",
        f"`{MODEL}`, `scoped_event_fa30` threshold {THRESHOLD_TEXT}. Event rule: "
        f"{EVENT_RULE}. Counts are summed over seeds 42–46 "
        f"({len({row['seed'] for row in duration})} x {SCORED_EVENTS} events).",
        "",
        "| Duration | Detected / events | Recall |",
        "|---|---:|---:|",
    ]
    for label in labels:
        rows = [row for row in duration if row["bucket"] == label]
        events = sum(int(row["events"]) for row in rows)
        detected = sum(int(row["detected"]) for row in rows)
        lines.append(f"| {label} | {detected} / {events} | "
                     f"{detected / max(events, 1):.3f} |")
    (FINAL_RESULTS / "duration_recall.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def write_summary_md(summary: list[dict], metrics: dict[str, dict]) -> None:
    lines = [
        "# Final distraction model — CV results",
        "",
        f"`{MODEL}`: gated face/eye/mouth fusion with inverse-square-root "
        "event-duration positive weights.  Driver-disjoint 5-fold CV, seeds "
        f"42–46; thresholds {THRESHOLD_TEXT}.  The held-out "
        f"estimate is over **{SCORED_EVENTS} / {TOTAL_EVENTS}** events, visible "
        "and mixed.  Event rule: alarm = 2 samples in a row, counted from the second; truth ≥0.8 s.",
        "",
        "**Finalist selection:** the model was selected on **pooled unique "
        "inner drivers only** — maximum inner event recall at the global "
        "inner `scoped_event_fa30` threshold, subject to inner event FA ≤30%. "
        "The outer test folds were used only for the final evaluation.  See "
        "`selection.md`.",
        "",
        "Values are mean ± sample SD across the **25 held-out fold×seed "
        "cells** (5 folds × 5 seeds).",
        "",
        "| Operating point | Threshold | Frame macro-F1 | Frame recall | "
        "Frame FPR | Frame AUC | Event recall | Within 1 s | Coverage ≥50% | "
        "Event FA rate | FA/min |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for op in OPERATING_POINTS:
        values = metrics[op]
        cells = [op] + [fmt_pair(*values[key]) for key, _ in METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "The deployable event-level point is `scoped_event_fa30`; `scoped_f1` "
        "is the frame-optimal point and has high event FA.  The fold SD is the "
        "deployment-relevant spread; the smaller seed-only SD is not used as "
        "the uncertainty estimate.  Matched-FA oracle diagnostic (threshold "
        "chosen on test labels): event recall "
        + ", ".join(f"{recall:.3f} at {target:.0%} FA"
                    for target, recall in sorted(matched_recalls().items(),
                                                 reverse=True))
        + ".  See `matched_fa.csv`.",
        "",
        "Per-type and per-duration tables are in `per_type.csv` and "
        "`duration_recall.md`.",
    ]
    (FINAL_RESULTS / "summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def caveat_numbers(metrics: dict[str, dict], summary: list[dict]) -> str:
    """Misses, false alarms and their range over folds at the main point."""
    deploy = metrics["scoped_event_fa30"]
    recall, alarms = deploy["event_event_recall"], deploy["event_false_alarm_rate"]
    by_fold: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in summary:
        if row["operating_point"] == "scoped_event_fa30":
            by_fold[str(row["fold"])].append((float(row["event_event_recall"]),
                                              float(row["event_false_alarm_rate"])))
    fold_means = np.asarray([np.mean(values, axis=0) for values in by_fold.values()])
    low, high = fold_means.min(axis=0), fold_means.max(axis=0)
    return (
        f"The main operating point misses {100 * (1 - recall[0]):.1f}% of scoped "
        f"events; {100 * alarms[0]:.1f}% of alert episodes contain a false alarm "
        f"({deploy['event_false_alarms_per_min'][0]:.2f}/min). Across folds (mean "
        f"of five seeds) event recall ranges from {low[0]:.3f} to {high[0]:.3f} and "
        f"the event FA rate from {low[1]:.3f} to {high[1]:.3f}."
    )


def write_verdict(metrics: dict[str, dict], model_card: dict,
                  summary: list[dict]) -> None:
    doc = {
        "model": MODEL,
        "checkpoint": str(CHECKPOINT / "f6_gated_ebsqrt.pt"),
        "scope": SCOPE,
        "selection": (
            "Selected on pooled unique inner drivers only (max inner event "
            "recall at the global inner scoped_event_fa30 threshold, subject "
            "to inner event FA <= 0.30); outer test folds used only for the "
            "final evaluation. See selection.md."
        ),
        "event_rule": EVENT_RULE,
        "operating_point": "scoped_event_fa30",
        "seeds": metrics["scoped_event_fa30"]["n_seeds"],
        "cv": {
            op: {
                key: {"mean": values[0], "sd": values[1], "sd_basis": "fold"}
                for key, values in metrics[op].items()
                if key in {name for name, _ in METRICS}
            }
            for op in OPERATING_POINTS
        },
        "all_driver_fit": {
            "rows": model_card["training_rows"],
            "positives": model_card["positives"],
            "best_epoch": model_card["best_epoch"],
            "inner_auc": model_card["inner_auc"],
            "threshold": model_card["threshold"],
            "note": model_card["note"],
        },
        "threshold_selection": THRESHOLD_TEXT,
        "caveat": (
            f"{caveat_numbers(metrics, summary)} At a 10% FA budget recall is "
            f"{matched_recalls()[0.10]:.3f}. Visible and mixed events are scored (776/813); the 37 "
            "fully undetectable events are not. "
            "Finalist selected on pooled unique inner drivers only; outer folds "
            "used only for evaluation. 14 drivers; no external validation."
        ),
    }
    (FINAL_RESULTS / "verdict.json").write_text(
        json.dumps(doc, indent=2, default=float), encoding="utf-8")


def write_table(metrics: dict[str, dict]) -> None:
    FINAL_OUTPUT.mkdir(parents=True, exist_ok=True)
    FINAL_TABLES.mkdir(parents=True, exist_ok=True)
    header = ["Operating point"] + [label for _, label in METRICS]
    body = []
    for op in OPERATING_POINTS:
        values = metrics[op]
        row = ["Deployable · scoped_event_fa30" if op == "scoped_event_fa30"
               else "Frame-optimal · scoped_f1"]
        row += [fmt_pair(*values[key]) for key, _ in METRICS]
        body.append(row)

    with (FINAL_TABLES / "distraction_final_metrics.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["operating_point"]
                        + [f"{key}_mean" for key, _ in METRICS]
                        + [f"{key}_sd" for key, _ in METRICS])
        for op in OPERATING_POINTS:
            values = metrics[op]
            writer.writerow([op]
                            + [f"{values[key][0]:.6f}" for key, _ in METRICS]
                            + [f"{values[key][1]:.6f}" for key, _ in METRICS])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axis = plt.subplots(figsize=(18.0, 3.0))
    axis.set_axis_off()
    table = axis.table(
        cellText=body, colLabels=header, cellLoc="center",
        colWidths=[0.205, 0.080, 0.095, 0.080, 0.075, 0.075, 0.090,
                   0.080, 0.080, 0.090, 0.070],
        bbox=[0.0, 0.02, 1.0, 0.88],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.8)
    for column in range(len(header)):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
    for row_index, color in ((1, "#d8f0d0"), (2, "#eef3fb")):
        for column in range(len(header)):
            cell = table[row_index, column]
            cell.set_facecolor(color)
            cell.set_edgecolor("#cfcfcf")
            if column == 0:
                cell.set_text_props(ha="left", fontweight="bold")
    axis.set_title("CNN - Frame and Event Level", fontsize=13, fontweight="bold",
                   color="#1f2d3d", pad=4)
    figure.savefig(FINAL_OUTPUT / "distraction_final_metrics.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)

    lines = [
        "# Final distraction model — operating points",
        "",
        "Seeds 42–46, mean ± sample SD across the 25 held-out fold×seed cells; "
        f"{SCORED_EVENTS}/{TOTAL_EVENTS} events (visible and mixed). Thresholds are "
        f"{THRESHOLD_TEXT}.",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "Event rule: alarm = 2 samples in a row, counted from the second; truth ≥0.8 s. "
              "The deployable point is `scoped_event_fa30`.", ""]
    (FINAL_TABLES / "distraction_final_metrics.md").write_text(
        "\n".join(lines), encoding="utf-8")


def load_seed_predictions() -> list[dict]:
    rows = []
    with (FINAL_RESULTS / "predictions.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != "test" or int(row["seed"]) != SEED:
                continue
            rows.append({
                "fold": int(row["fold"]),
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "m_scorable": int(row["m_scorable"]),
                "y_unobservable": int(row["y_unobservable"]),
                "p_smooth": float(row["p_smooth"]),
            })
    return rows


def load_thresholds() -> dict[int, float]:
    doc = json.loads((FINAL_RESULTS / "thresholds.json").read_text(encoding="utf-8"))
    return {int(fold): float(cuts["scoped_event_fa30"])
            for fold, cuts in doc[MODEL][str(SEED)][SCOPE_NAME].items()}


def threshold_label(cuts: dict[int, float]) -> str:
    return f"per-fold threshold {min(cuts.values()):.2f}–{max(cuts.values()):.2f}"


def scorable_lookup(rows: list[dict]) -> dict[tuple[str, int], tuple[int, int]]:
    return {(row["session"], row["frame_index"]):
            (row["m_scorable"], row["y_unobservable"]) for row in rows}


def draw_event_matrix(counts: dict, cuts: dict[int, float]) -> None:
    # Alert first, as in every distraction matrix.
    values = np.asarray([
        [counts["episodes"] - counts["false_alarms"], counts["false_alarms"]],
        [counts["events"] - counts["detected"], counts["detected"]],
    ], dtype=float)
    totals = values.sum(axis=1, keepdims=True)
    normalized = np.divide(values, totals, out=np.zeros_like(values),
                           where=totals > 0)
    figure, axis = plt.subplots(figsize=(6.7, 4.6))
    axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(2))
    axis.set_yticks(range(2))
    axis.set_xticklabels(["Predicted\nalert", "Predicted\ndistracted"],
                         fontsize=9.2)
    axis.set_yticklabels(["Alert\nepisode", "Distracted\nevent"], fontsize=9.2)
    axis.set_ylabel("True event", fontsize=9.5)
    axis.set_title("CNN - Event Level", fontsize=12, fontweight="bold",
                   color="#1f2d3d")
    for row in range(2):
        for column in range(2):
            color = "white" if normalized[row, column] > 0.55 else "black"
            axis.text(column, row,
                      f"{100.0 * normalized[row, column]:.1f}%",
                      ha="center", va="center", fontsize=9.5, color=color)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    figure.savefig(FINAL_OUTPUT / "confusion_distraction_final_event.png",
                   dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def draw_frame_matrix(rows: list[dict], cuts: dict[int, float]) -> None:
    keep = []
    truth = []
    prediction = []
    for row in rows:
        if row["m_scorable"] == 0:
            continue
        keep.append(row)
        truth.append(row["y_distracted"])
        prediction.append(int(row["p_smooth"] >= cuts[row["fold"]]))
    matrix = np.zeros((2, 2), dtype=int)
    for y, p in zip(truth, prediction):
        matrix[y, p] += 1
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float),
                           where=row_totals > 0)
    figure, axis = plt.subplots(figsize=(6.0, 5.0))
    axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(2))
    axis.set_yticks(range(2))
    axis.set_xticklabels(["alert", "distracted"], fontsize=9.5)
    axis.set_yticklabels(["alert", "distracted"], fontsize=9.5)
    axis.set_xlabel("Predicted", fontsize=9.5)
    axis.set_ylabel("True", fontsize=9.5)
    axis.set_title("CNN - Frame Level", fontsize=12, fontweight="bold",
                   color="#1f2d3d")
    for row in range(2):
        for column in range(2):
            color = "white" if normalized[row, column] > 0.55 else "black"
            axis.text(column, row,
                      f"{100.0 * normalized[row, column]:.1f}%",
                      ha="center", va="center", fontsize=9.5, color=color)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    figure.savefig(FINAL_OUTPUT / "confusion_distraction_final_frame.png",
                   dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def write_final_readme(metrics: dict[str, dict], model_card: dict,
                       counts: dict, summary: list[dict]) -> None:
    duration = read_csv(FINAL_RESULTS / "duration_recall.csv")

    def duration_recall(label: str) -> str:
        rows = [row for row in duration if row["bucket"] == label]
        detected = sum(int(row["detected"]) for row in rows)
        return f"{detected / max(sum(int(row['events']) for row in rows), 1):.3f}"

    deploy = metrics["scoped_event_fa30"]
    frame_opt = metrics["scoped_f1"]
    gates = model_card.get("gates", [])
    gate_text = ", ".join(
        f"{name} {value:.2f}" for name, value in
        zip(("face", "eye", "mouth"), gates)
    ) if gates else "face/eye/mouth"
    text = f"""# Final distraction model

**Model:** `F6_gated_ebsqrt` — gated face/eye/mouth fusion with inverse-square-root
event-duration positive weights.

**Checkpoints:** `deep-learning-model/checkpoints/distraction_folds/fold_{{1..5}}.pt`,
one head per fold, trained without that fold's test drivers. The live system
uses these heads. `distraction_final/f6_gated_ebsqrt.pt` was trained on all 14
drivers and is not used live.

## Evaluation

Driver-disjoint 5-fold CV, seeds 42–46. Thresholds are {THRESHOLD_TEXT}
(`src/distraction_nested_threshold.py`).
Visible and mixed events: **{SCORED_EVENTS} / {TOTAL_EVENTS}**. Event rule:
{EVENT_RULE}.

| Operating point | Frame macro-F1 | Event recall | Event FA rate |
|---|---:|---:|---:|
| Deployable · scoped_event_fa30 | {fmt_pair(*deploy['frame_macro_f1'])} | {fmt_pair(*deploy['event_event_recall'])} | {fmt_pair(*deploy['event_false_alarm_rate'])} |
| Frame-optimal · scoped_f1 | {fmt_pair(*frame_opt['frame_macro_f1'])} | {fmt_pair(*frame_opt['event_event_recall'])} | {fmt_pair(*frame_opt['event_false_alarm_rate'])} |

Values are mean ± sample SD across the 25 held-out fold×seed cells. The fold
SD is the deployment-relevant spread; it is not the smaller seed-to-seed SD of
the per-fold means.

Full table: `distraction_final_metrics.png` / `.csv` / `.md`.
Event-level confusion matrix: `confusion_distraction_final_event.png`
(seed 42, {counts['detected']}/{counts['events']} detected,
{counts['false_alarms']}/{counts['episodes']} alert episodes with a false alarm).
Frame-level matrix: `confusion_distraction_final_frame.png`.

Matched-FA oracle diagnostic: event recall {matched_recalls()[0.30]:.3f} at 30% FA,
{matched_recalls()[0.18]:.3f} at 18%, {matched_recalls()[0.10]:.3f} at 10%. Per-duration recall: {duration_recall("0-1.5s")} (0–1.5 s), \
{duration_recall("1.5-3s")} (1.5–3 s),
{duration_recall("3-6s")} (3–6 s), {duration_recall("6s+")} (6 s+).

## Selection

The finalist was selected on **pooled unique inner drivers only** — maximum
inner event recall at the global inner `scoped_event_fa30` threshold, subject
to inner event FA ≤30%. The outer test folds were used only for the final
evaluation. The exact weighting margin is small; the robust inner result is the
fusion family over the face-only baseline. See `selection.md`.

## Model card

- Inputs: L2-normalised 1280-d MobileNetV4 features from `face224`,
  `eye224`, `mouth224` crops.
- Head: one linear binary head per view plus softmax-normalised scalar gates
  (final gates: {gate_text}).
- Training: `y_observable`, unobservable-only positives masked; inverse-sqrt
  event-duration weights; negatives weight 1.
- Selection: pooled unique inner drivers only; outer test folds used only for
  the final evaluation. The exact weighting margin is small; see `selection.md`.
- All-driver head (not used live), threshold **0.592** (mean `scoped_event_fa30` over five seeds, pooled
  over drivers of all folds). It is for this all-driver fit only; the CV above
  uses per-fold thresholds.
- All-driver fit: {model_card['training_rows']} rows, {model_card['positives']}
  positives, inner subset {model_card['inner_rows']}, best epoch
  {model_card['best_epoch']}, inner AUC {model_card['inner_auc']:.4f}.
- The all-driver head has no held-out test result.

## Checkpoint usage

```python
import torch
from distraction_multicrop_fusion import GatedLinearFusion

ckpt = torch.load(
    "checkpoints/distraction_folds/fold_4.pt",
    map_location="cpu", weights_only=False,
)
model = GatedLinearFusion(ckpt["dims"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

# face, eye, mouth: three L2-normalised [N, 1280] tensors.
probs = torch.softmax(model([face, eye, mouth]), dim=1)[:, 1]
# Evaluated pipeline: trailing 2-sample mean at 3 fps, then threshold.
predicted = probs >= ckpt["threshold"]
```

For streaming use, apply the trailing 2-sample mean before thresholding; the
CV table above is computed on that smoothed score, not on raw per-frame
probabilities.

## Caveat

{caveat_numbers(metrics, summary)}
The result is not equally reliable for every driver. At a 10% FA budget,
event recall is {matched_recalls()[0.10]:.3f}. Mixed events are counted: at least one
frame shows a cue the face camera can see. Only the 37 events with no visible cue
(radio, texting or reaching alone) are not scored. Only 14 drivers are available; no external driver/camera
validation.

## Reproduce

```powershell
..\\venv-dl\\Scripts\\python.exe src\\build_distraction_aux_labels.py --skip-extract
..\\venv-dl\\Scripts\\python.exe src\\train_fold_distraction_f6.py
```

The table and matrices are built from the archived 5-seed CV scores and the
thresholds from `src\\distraction_nested_threshold.py`.
`src\\build_final_distraction_report.py` is the local builder for those
artifacts and expects the local `_archive/distraction_previous/` source.
"""
    (FINAL_TABLES / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    summary, model_card = copy_filtered_results()
    metrics = {op: aggregate(summary, op) for op in OPERATING_POINTS}
    write_summary_md(summary, metrics)
    write_verdict(metrics, model_card, summary)
    write_duration_md(read_csv(FINAL_RESULTS / "duration_recall.csv"))
    write_table(metrics)

    rows = load_seed_predictions()
    cuts = load_thresholds()
    scorable = scorable_lookup(rows)
    rows_sorted = sorted(rows, key=lambda row: (row["session"], row["frame_index"]))
    scores = np.asarray([row["p_smooth"] for row in rows_sorted], dtype=np.float64)
    limits = np.asarray([cuts[row["fold"]] for row in rows_sorted])
    prediction = (scores >= limits).astype(np.int64)
    report = scoped_event_metrics(rows_sorted, prediction, scorable)
    counts = {
        "detected": int(report["detected"]),
        "events": int(report["events"]),
        "false_alarms": int(report["false_alarms"]),
        "episodes": int(report["episodes"]),
    }
    draw_event_matrix(counts, cuts)
    draw_frame_matrix(rows, cuts)
    write_final_readme(metrics, model_card, counts, summary)
    print(f"Wrote final results: {FINAL_RESULTS}")
    print(f"Wrote final figures: {FINAL_OUTPUT}")


if __name__ == "__main__":
    main()
