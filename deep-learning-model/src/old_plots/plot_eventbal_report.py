"""Final-report table and event-level confusion matrices for event-balanced fusion.

Reads the saved result CSVs only; no model is trained and no threshold is
re-selected here.

Table operating point: global inner ``scoped_event_fa30``.
Table statistics: mean +/- sample SD across the per-seed fold means for seeds
42-46 (the same aggregation as the multi-seed summaries).

Event-level confusion matrices: seed 42, pooled out-of-fold counts, strictly
scoped events (radio/texting/reach/mixed excluded), predicted >= 2 frames,
truth >= 0.8 s.

Outputs (repo-root ``outputs/final_report/eventbal/``):
    distraction_eventbal_metrics.png / .pdf / .csv / .md
    confusion_distraction_eventbal_f0_event.png / .pdf
    confusion_distraction_eventbal_f6_event.png / .pdf
    confusion_distraction_eventbal_f6_ebsqrt_event.png / .pdf
    event_confusion_matrices.png / .pdf
    README.md

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\old_plots\\plot_eventbal_report.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from distraction_improve import mean_sd  # noqa: E402
from distraction_observable_eval import scoped_event_metrics  # noqa: E402
from wfml_config import RESULTS_DIR  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT.parent / "outputs" / "final_report" / "eventbal"
FUSION_MULTI = RESULTS_DIR / "distraction_diagnosis" / "fusion" / "multiseed"
EVENTBAL_MULTI = RESULTS_DIR / "distraction_diagnosis" / "fusion_eventbal_multiseed"
EVENTBAL_SINGLE = RESULTS_DIR / "distraction_diagnosis" / "fusion_eventbal"
SEED = 42
OPERATING_POINT = "scoped_event_fa30"
SCORED_EVENTS = 307
TOTAL_EVENTS = 813

# (variant, display label, summary directory, row colour, file slug)
VARIANTS = (
    ("F0_face_linear", "F0 · face linear (baseline)", FUSION_MULTI,
     "#eef3fb", "f0"),
    ("F6_gated", "F6 · gated fusion", FUSION_MULTI, "#e8eef8", "f6"),
    ("F6_gated_ebsqrt", "F6 · gated + event-balanced", EVENTBAL_MULTI,
     "#d8f0d0", "f6_ebsqrt"),
)

TABLE_METRICS = (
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


def fmt_pair(mean: float, sd: float, digits: int = 3) -> str:
    if not math.isfinite(mean):
        return "n/a"
    if not math.isfinite(sd):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def load_summary(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def aggregate_variant(rows: list[dict], variant: str) -> dict:
    subset = [
        row for row in rows
        if row["model"] == variant
        and row["threshold_scope"] == "global"
        and row["operating_point"] == OPERATING_POINT
    ]
    if not subset:
        raise SystemExit(f"no global {OPERATING_POINT} rows for {variant}")
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for row in subset:
        by_seed[int(row["seed"])].append(row)

    output: dict[str, tuple[float, float]] = {}
    for key, _ in TABLE_METRICS:
        per_seed_means = []
        for seed_rows in by_seed.values():
            values = [
                float(row[key]) for row in seed_rows
                if math.isfinite(float(row[key]))
            ]
            if values:
                per_seed_means.append(float(np.mean(values)))
        output[key] = mean_sd(per_seed_means)
    output["n_seeds"] = (float(len(by_seed)), 0.0)
    output["events"] = (float(SCORED_EVENTS), 0.0)
    return output


def build_table_data() -> dict[str, dict]:
    summaries: dict[Path, list[dict]] = {}
    result = {}
    for variant, _, summary_dir, _, _ in VARIANTS:
        if summary_dir not in summaries:
            summaries[summary_dir] = load_summary(summary_dir / "summary.csv")
        result[variant] = aggregate_variant(summaries[summary_dir], variant)
    return result


def write_table(table: dict[str, dict]) -> None:
    header = ["Model"] + [label for _, label in TABLE_METRICS]
    body = []
    for variant, label, _, _, _ in VARIANTS:
        values = table[variant]
        row = [label]
        for key, _ in TABLE_METRICS:
            mean, sd = values[key]
            row.append(f"{mean:.2f}" if key == "threshold"
                       else fmt_pair(mean, sd))
        body.append(row)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "distraction_eventbal_metrics.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["model"]
            + [f"{key}_mean" for key, _ in TABLE_METRICS]
            + [f"{key}_sd" for key, _ in TABLE_METRICS]
        )
        for variant, label, _, _, _ in VARIANTS:
            values = table[variant]
            writer.writerow(
                [label]
                + [f"{values[key][0]:.6f}" for key, _ in TABLE_METRICS]
                + [f"{values[key][1]:.6f}" for key, _ in TABLE_METRICS]
            )

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axis = plt.subplots(figsize=(18.0, 5.0))
    axis.set_axis_off()
    table_artist = axis.table(
        cellText=body,
        colLabels=header,
        cellLoc="center",
        colWidths=[0.215, 0.055, 0.105, 0.080, 0.075, 0.075, 0.090,
                   0.080, 0.080, 0.090, 0.070],
        bbox=[0.0, 0.10, 1.0, 0.74],
    )
    table_artist.auto_set_font_size(False)
    table_artist.set_fontsize(8.6)
    for column in range(len(header)):
        cell = table_artist[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
    for row_index, (_, _, _, color, _) in enumerate(VARIANTS, start=1):
        for column in range(len(header)):
            cell = table_artist[row_index, column]
            cell.set_facecolor(color)
            cell.set_edgecolor("#cfcfcf")
            if column == 0:
                cell.set_text_props(ha="left", fontweight="bold")
    axis.set_title(
        "Observable-only distraction — event-balanced crop fusion\n"
        "Seeds 42–46, mean ± sample SD across the per-seed fold means; "
        "operating point: global inner scoped_event_fa30.",
        fontsize=9.6, loc="left", pad=10,
    )
    figure.text(
        0.0, -0.02,
        "307/813 scoped events; radio, texting, reach-side, reach-backseat and "
        "mixed events excluded. Event rule: predicted ≥2 frames, truth ≥0.8 s. "
        "Frame metrics are at the event-constrained threshold; frame-optimal "
        "`scoped_f1` rows are in the experiment summary.",
        ha="left", va="top", fontsize=8.0, color="#555555",
    )
    figure.savefig(OUT_DIR / "distraction_eventbal_metrics.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "distraction_eventbal_metrics.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)

    lines = [
        "# Event-balanced distraction comparison",
        "",
        "Operating point: global inner `scoped_event_fa30`. Values are mean ± "
        "sample SD across the per-seed fold means for seeds 42–46. Scored "
        "denominator: **307 / 813 events**.",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "Event rule: predicted ≥2 frames, truth ≥0.8 s. Radio, texting, "
        "reach-side, reach-backseat and mixed events are excluded. Frame "
        "metrics are at the event-constrained threshold; frame-optimal "
        "`scoped_f1` rows are in the experiment summary.",
        "",
        "Rows: `F0_face_linear` (B2 baseline), `F6_gated` (previous fusion "
        "finalist), `F6_gated_ebsqrt` (event-balanced gated fusion, inverse "
        "square-root event-duration weights).",
    ]
    (OUT_DIR / "distraction_eventbal_metrics.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def load_seed_predictions(variant: str) -> list[dict]:
    path = EVENTBAL_SINGLE / "predictions.csv"
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] != variant:
                continue
            if row["split"] != "test":
                continue
            if int(row["seed"]) != SEED:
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
    if not rows:
        raise SystemExit(f"no seed-{SEED} test rows for {variant} in {path}")
    return rows


def load_seed_threshold(variant: str) -> float:
    path = EVENTBAL_SINGLE / "thresholds.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    return float(doc[variant][str(SEED)]["global"][OPERATING_POINT])


def scorable_lookup(rows: list[dict]) -> dict[tuple[str, int], tuple[int, int]]:
    return {
        (row["session"], row["frame_index"]): (
            row["m_scorable"], row["y_unobservable"])
        for row in rows
    }


def event_counts(rows: list[dict], threshold: float,
                 scorable: dict[tuple[str, int], tuple[int, int]]) -> dict:
    rows = sorted(rows, key=lambda row: (row["session"], row["frame_index"]))
    scores = np.asarray([row["p_smooth"] for row in rows], dtype=np.float64)
    prediction = (scores >= threshold).astype(np.int64)
    report = scoped_event_metrics(rows, prediction, scorable, strict=True)
    return {
        "detected": int(report["detected"]),
        "events": int(report["events"]),
        "false_alarms": int(report["false_alarms"]),
        "episodes": int(report["episodes"]),
    }


def matrix_values(counts: dict) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray([
        [counts["detected"], counts["events"] - counts["detected"]],
        [counts["false_alarms"], counts["episodes"] - counts["false_alarms"]],
    ], dtype=float)
    totals = values.sum(axis=1, keepdims=True)
    normalized = np.divide(values, totals, out=np.zeros_like(values),
                           where=totals > 0)
    return values, normalized


def draw_event_matrix(axis, counts: dict, label: str, threshold: float,
                      show_ylabel: bool = True) -> None:
    values, normalized = matrix_values(counts)
    axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(2))
    axis.set_yticks(range(2))
    axis.set_xticklabels(["Predicted\ndistracted", "Predicted\nalert"],
                         fontsize=8.8)
    axis.set_yticklabels(["Distracted\nevent", "Alert\nepisode"],
                         fontsize=8.8)
    if show_ylabel:
        axis.set_ylabel("True event", fontsize=9.2)
    axis.set_title(
        f"{label}\n@{threshold:.2f} · {counts['events']} events / "
        f"{counts['episodes']} alert episodes",
        fontsize=9.0, loc="left",
    )
    for row in range(2):
        for column in range(2):
            color = "white" if normalized[row, column] > 0.55 else "black"
            axis.text(
                column, row,
                f"{int(values[row, column])}\n"
                f"{100.0 * normalized[row, column]:.1f}%",
                ha="center", va="center", fontsize=9.2, color=color,
            )
    for spine in axis.spines.values():
        spine.set_visible(False)


def write_event_matrices() -> None:
    loaded = {}
    scorable = None
    for variant, label, _, _, slug in VARIANTS:
        rows = load_seed_predictions(variant)
        threshold = load_seed_threshold(variant)
        if scorable is None:
            scorable = scorable_lookup(rows)
        counts = event_counts(rows, threshold, scorable)
        loaded[variant] = (rows, threshold, counts, label, slug)

    for variant, label, _, _, slug in VARIANTS:
        _, threshold, counts, _, _ = loaded[variant]
        figure, axis = plt.subplots(figsize=(6.7, 4.6))
        draw_event_matrix(axis, counts, label, threshold)
        figure.tight_layout()
        figure.savefig(
            OUT_DIR / f"confusion_distraction_eventbal_{slug}_event.png",
            dpi=220, bbox_inches="tight", facecolor="white")
        figure.savefig(
            OUT_DIR / f"confusion_distraction_eventbal_{slug}_event.pdf",
            bbox_inches="tight", facecolor="white")
        plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    for index, (variant, label, _, _, _) in enumerate(VARIANTS):
        _, threshold, counts, _, _ = loaded[variant]
        draw_event_matrix(axes[index], counts, label, threshold,
                          show_ylabel=index == 0)
    figure.suptitle(
        "Observable-only distraction — event-level confusion matrices\n"
        "Seed 42 counts (multi-seed rates are in the table); pooled "
        "out-of-fold; predicted ≥2 frames, truth ≥0.8 s; 307/813 scoped events.",
        fontsize=9.8, x=0.01, ha="left",
    )
    figure.tight_layout(rect=[0, 0, 1, 0.90])
    figure.savefig(OUT_DIR / "event_confusion_matrices.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "event_confusion_matrices.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)

    lines = [
        "# Event-level confusion matrices",
        "",
        "Seed 42 counts, pooled out-of-fold, strictly scoped events (307/813). "
        "Multi-seed rates are in `distraction_eventbal_metrics.md`; the matrix "
        "counts are a representative exact-count view. Event rule: predicted "
        "≥2 frames, truth ≥0.8 s. Each threshold is the global inner "
        "`scoped_event_fa30` threshold for that variant.",
        "",
        "| Model | Threshold | Detected / events | Missed | FA episodes / episodes | Clean episodes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for variant, label, _, _, _ in VARIANTS:
        _, threshold, counts, _, _ = loaded[variant]
        lines.append(
            f"| {label} | {threshold:.2f} | "
            f"{counts['detected']} / {counts['events']} | "
            f"{counts['events'] - counts['detected']} | "
            f"{counts['false_alarms']} / {counts['episodes']} | "
            f"{counts['episodes'] - counts['false_alarms']} |")
    (OUT_DIR / "event_confusion_matrices.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def write_readme() -> None:
    readme = """# Event-balanced distraction — final-report figures

Generated from saved predictions and summaries; no model was trained and no
threshold was reselected here.

## Table

`distraction_eventbal_metrics.png` / `.pdf` / `.csv` / `.md`

- operating point: global inner `scoped_event_fa30`;
- seeds 42–46, mean ± sample SD across per-seed fold means;
- 307/813 strictly scoped events;
- rows: F0 face baseline, F6 gated fusion, F6 gated + event-balanced
  (inverse-square-root event-duration weights).

## Event-level confusion matrices

`confusion_distraction_eventbal_f0_event.png`
`confusion_distraction_eventbal_f6_event.png`
`confusion_distraction_eventbal_f6_ebsqrt_event.png`
`event_confusion_matrices.png` (combined)

Seed 42 counts, pooled out-of-fold. The table above uses the multi-seed
(42–46) mean ± SD; the matrices are an exact-count representative view. Rows
are true distracted events (307) and true alert episodes (751); columns are
predicted distracted vs predicted alert. The per-row percentages are event
recall and 1 - event false-alarm rate.

## Reproduction

```powershell
..\\venv-dl\\Scripts\\python.exe src\\old_plots\\plot_eventbal_report.py
```
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = build_table_data()
    write_table(table)
    write_event_matrices()
    write_readme()
    print("Wrote event-balanced final-report figures:")
    for name in (
        "distraction_eventbal_metrics.png",
        "distraction_eventbal_metrics.pdf",
        "confusion_distraction_eventbal_f0_event.png",
        "confusion_distraction_eventbal_f6_event.png",
        "confusion_distraction_eventbal_f6_ebsqrt_event.png",
        "event_confusion_matrices.png",
    ):
        print(" ", OUT_DIR / name)


if __name__ == "__main__":
    main()
