"""Two-arm primary comparison: corrected aggregation.

A. Frame-level: per-driver means. State macro-F1 uses per-session normalised
   scores; drowsy/yawn AP are threshold-free and computed per driver;
   distraction uses per-session normalisation with a balanced-accuracy threshold.
B. Event-level: drowsy/yawn detected rates from the normalised predictions.

Backs up the original results_primary_2arm.* before overwriting.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from wfml_config import RESULTS_DIR
from wfml_metrics import average_precision, multiclass_report

NORM_DIR = RESULTS_DIR / "normalized_eval"
BACKUP_DIR = NORM_DIR / "backup_original"
ARMS = ["wfml", "v2"]
NAMES = {"wfml": "Whole frame CNN", "v2": "Multi crop CNN"}
COLORS = {"wfml": "#2f6db3", "v2": "#c23b3b"}
STATE_CLASSES = ("alert", "drowsy", "yawning")
STATE_INDEX = {name: i for i, name in enumerate(STATE_CLASSES)}


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def per_driver_macro_f1(records: list[dict]) -> float:
    values = []
    for driver in sorted({r["driver"] for r in records}):
        subset = [r for r in records if r["driver"] == driver]
        report = multiclass_report(
            [STATE_INDEX[r["state_true"]] for r in subset],
            [STATE_INDEX[r["pred_norm"]] for r in subset],
            STATE_CLASSES,
        )
        values.append(float(report["macro_f1"]))
    return float(np.mean(values))


def per_driver_ap(records: list[dict], label: str) -> float:
    values = []
    for driver in sorted({r["driver"] for r in records}):
        subset = [r for r in records if r["driver"] == driver and int(r[f"m_{label}"])]
        truth = np.asarray([int(r[f"y_{label}"]) for r in subset])
        score = np.asarray([float(r[f"p_{label}_norm"]) for r in subset])
        if len(truth) and 0 < truth.sum() < len(truth):
            values.append(float(average_precision(truth, score)))
    return float(np.mean(values)) if values else float("nan")


def per_driver_distraction() -> dict[str, float]:
    """Per-driver mean macro-F1 for the corrected distraction decision rule.

    Uses the fixed condition from the distraction threshold experiment
    (per-session z-score + balanced-accuracy threshold).
    """
    out = {}
    path = NORM_DIR / "distraction_threshold" / "records.csv"
    if path.is_file():
        rows = load_csv(path)
        for arm in ARMS:
            arm_rows = [r for r in rows if r["arm"] == arm]
            values = []
            for driver in sorted({r["driver"] for r in arm_rows}):
                subset = [r for r in arm_rows if r["driver"] == driver]
                report = multiclass_report(
                    [int(r["y"]) for r in subset],
                    [1 if r["pred_z_bal"] == "distracted" else 0 for r in subset],
                    ("alert", "distracted"),
                )
                values.append(float(report["macro_f1"]))
            out[arm] = float(np.mean(values)) if values else float("nan")
        return out

    normalized = NORM_DIR / "distraction_per_driver.csv"
    if normalized.is_file():
        rows = load_csv(normalized)
        for arm in ARMS:
            values = [float(r["macro_f1_raw"]) for r in rows if r["arm"] == arm]
            out[arm] = float(np.mean(values)) if values else float("nan")
        return out

    for arm in ARMS:
        rows = [r for r in load_csv(RESULTS_DIR / f"predictions_{arm}.csv")
                if r["task"] == "distraction" and int(r["m_distracted"]) == 1]
        values = []
        for driver in sorted({r["driver"] for r in rows}):
            subset = [r for r in rows if r["driver"] == driver]
            truth = [int(r["y_distracted"]) for r in subset]
            pred = [int(r["distracted_pred"]) for r in subset]
            report = multiclass_report(truth, pred, ("alert", "distracted"))
            values.append(float(report["macro_f1"]))
        out[arm] = float(np.mean(values))
    return out


def _runs(values):
    out, start = [], None
    for index, value in enumerate(values):
        if value and start is None:
            start = index
        elif not value and start is not None:
            out.append((start, index - 1))
            start = None
    if start is not None:
        out.append((start, len(values) - 1))
    return out


def event_rates(arm: str) -> dict[str, float]:
    rows = load_csv(NORM_DIR / f"state_sequence_{arm}.csv")
    by_session = defaultdict(list)
    for row in rows:
        by_session[row["session"]].append(row)

    drowsy_total = drowsy_detected = 0
    yawn_total = yawn_detected = 0

    for members in by_session.values():
        members.sort(key=lambda r: int(r["frame_index"]))
        times = [float(r["timestamp"]) for r in members]
        gt_drowsy = [int(r["y_drowsy"]) if int(r["m_drowsy"]) else 0 for r in members]
        gt_yawn = [int(r["y_yawning"]) if int(r["m_yawning_loose"]) else 0 for r in members]
        pred_drowsy = [1 if r["pred_norm"] == "drowsy" else 0 for r in members]
        pred_yawn = [1 if r["pred_norm"] == "yawning" else 0 for r in members]

        drowsy_events = [event for event in _runs(gt_drowsy)
                         if times[event[1]] - times[event[0]] >= 0.8]
        yawn_events = [event for event in _runs(gt_yawn)
                       if times[event[1]] - times[event[0]] >= 0.8]
        drowsy_total += len(drowsy_events)
        yawn_total += len(yawn_events)

        def detected(events, predictions):
            count = 0
            for start, end in events:
                start_time, end_time = times[start], times[end]
                if any(value and start_time <= times[i] <= end_time
                       for i, value in enumerate(predictions)):
                    count += 1
            return count

        drowsy_detected += detected(drowsy_events, pred_drowsy)
        yawn_detected += detected(yawn_events, pred_yawn)

    return {
        "drowsy": drowsy_detected / drowsy_total if drowsy_total else float("nan"),
        "yawning": yawn_detected / yawn_total if yawn_total else float("nan"),
    }, (drowsy_detected, drowsy_total, yawn_detected, yawn_total)


def grouped_bars(axis, groups, title):
    x = np.arange(len(groups))
    width = 0.34
    for position, arm in enumerate(ARMS):
        values = [group[1][arm] for group in groups]
        offsets = x + (position - 0.5) * width
        bars = axis.bar(offsets, values, width=width, label=NAMES[arm],
                        color=COLORS[arm], edgecolor="white", linewidth=0.8)
        for bar, number in zip(bars, values):
            if not np.isnan(number):
                axis.text(bar.get_x() + bar.get_width() / 2,
                          min(number + 0.02, 0.98), f"{number:.3f}",
                          ha="center", va="bottom", fontsize=9)
    axis.set_xticks(x)
    axis.set_xticklabels([group[0] for group in groups], fontsize=10)
    axis.set_ylim(0, 1.0)
    axis.set_ylabel("score")
    axis.set_title(title, fontsize=12, fontweight="bold")
    axis.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)


def main() -> None:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("results_primary_2arm.png", "results_primary_2arm.pdf"):
        source = RESULTS_DIR / name
        if source.is_file() and not (BACKUP_DIR / name).exists():
            shutil.copy2(source, BACKUP_DIR / name)

    records = {arm: load_csv(NORM_DIR / f"records_{arm}.csv") for arm in ARMS}
    distraction = per_driver_distraction()

    frame = {
        "f1": {arm: per_driver_macro_f1(records[arm]) for arm in ARMS},
        "ap_drowsy": {arm: per_driver_ap(records[arm], "drowsy") for arm in ARMS},
        "ap_yawn": {arm: per_driver_ap(records[arm], "yawning") for arm in ARMS},
        "distraction": distraction,
    }
    events, counts = {}, {}
    for arm in ARMS:
        events[arm], counts[arm] = event_rates(arm)

    print("Frame-level (per-driver means):")
    for key, values in frame.items():
        print(f"  {key:12s} wfml={values['wfml']:.3f} v2={values['v2']:.3f}")
    print("Event-level (normalised, pooled events):")
    for arm in ARMS:
        d_det, d_tot, y_det, y_tot = counts[arm]
        print(f"  {arm}: drowsy {d_det}/{d_tot}={events[arm]['drowsy']:.3f}  "
              f"yawn {y_det}/{y_tot}={events[arm]['yawning']:.3f}")

    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [2.0, 1.0]})
    grouped_bars(
        axes[0],
        [
            ("State\nmacro-F1", frame["f1"]),
            ("Drowsy\nAverage Precision", frame["ap_drowsy"]),
            ("Yawn\nAverage Precision", frame["ap_yawn"]),
            ("Distraction\nmacro-F1", frame["distraction"]),
        ],
        "A. Frame-level results (per-driver mean)",
    )
    grouped_bars(
        axes[1],
        [
            ("Drowsy events\ndetected", {arm: events[arm]["drowsy"] for arm in ARMS}),
            ("Yawn events\ndetected", {arm: events[arm]["yawning"] for arm in ARMS}),
        ],
        "B. Event-level detection",
    )

    handles = [Patch(facecolor=COLORS[arm], edgecolor="white", label=NAMES[arm]) for arm in ARMS]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
                  fontsize=11, bbox_to_anchor=(0.5, 0.035),
                  handlelength=1.6, columnspacing=3.0)
    figure.text(0.5, 0.005,
                "Per-driver means. State macro-F1 and event detection use per-session "
                "normalised scores; distraction uses per-session normalisation with a "
                "balanced-accuracy threshold; AP is threshold-free.",
                ha="center", va="bottom", fontsize=8.5, color="#444444")
    figure.tight_layout(rect=(0, 0.10, 1, 1.0))

    output = RESULTS_DIR / "results_primary_2arm.png"
    figure.savefig(output, dpi=200, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"\nFigure -> {output}")


if __name__ == "__main__":
    main()
