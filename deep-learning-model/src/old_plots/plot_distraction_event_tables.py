"""Event-level distraction table and matrix for the single face-crop CNN.

The event rule is the shared metric definition from ``wfml_config``: a
predicted event is a contiguous run of at least ``EVENT_MIN_PRED_SECONDS``
(0.33 s = 1 sample at 3 fps) above the decision threshold, and a ground-truth
event or alert episode is counted only if it lasts at least
``EVENT_MIN_EVENT_SECONDS`` (0.8 s). The drowsiness evaluator uses the same
rule, so the two branches are not measured with different windows.

Decision layer
--------------
Nothing is hand-picked. For every fold the operating point
``(score field, sustained window, threshold)`` is selected on the *other*
folds and then applied to the held-out fold:

* score field: ``p_distracted`` (raw) or ``p_distracted_smooth``
* sustained window: 1, 2 or 3 samples at 3 fps (0.33 / 0.67 / 1.00 s)
* threshold: 0.20 .. 0.95, maximising event recall subject to
  false-alarm episodes <= ``--fa-budget`` (default 0.30)

The reported table is pooled out-of-fold, so no outer fold contributes to
choosing its own operating point. In practice every fold selects the raw
score with a 1-sample window, which is why the numbers match the fixed
configuration; the point is that this is now a result of the protocol.

Fixed configuration
-------------------
``--selection fixed --score p_distracted --min-pred-seconds 0.33 --threshold X``
evaluates one pre-declared configuration. ``--min-pred-seconds 1.0``
reproduces the older 3-sample sustained rule.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
RESULTS = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
OUT_DIR = REPO_ROOT / "outputs" / "final_report"

from wfml_config import (  # noqa: E402
    EVENT_MIN_EVENT_SECONDS,
    EVENT_MIN_PRED_SECONDS,
    SAMPLE_FPS,
)

FPS = SAMPLE_FPS
MIN_EVENT_SECONDS = EVENT_MIN_EVENT_SECONDS
MIN_PRED_SECONDS = EVENT_MIN_PRED_SECONDS
MIN_PRED_FRAMES = max(1, int(round(MIN_PRED_SECONDS * FPS)))
SCORE_FIELD = "p_distracted"
THRESHOLD = 0.70
FA_BUDGET = 0.30
SELECTION = "inner"

SCORE_FIELDS = ("p_distracted", "p_distracted_smooth")
WINDOWS = (1, 2, 3)
THRESHOLD_GRID = np.round(np.arange(0.20, 0.96, 0.01), 2)


def runs(values):
    output = []
    start = None
    for index, value in enumerate(values):
        if value and start is None:
            start = index
        elif not value and start is not None:
            output.append((start, index - 1))
            start = None
    if start is not None:
        output.append((start, len(values) - 1))
    return output


def sustained_mask(pred, min_frames):
    mask = np.zeros(len(pred), dtype=bool)
    for start, end in runs(pred):
        if end - start + 1 >= min_frames:
            mask[start:end + 1] = True
    return mask


def load_groups(min_event_seconds=MIN_EVENT_SECONDS):
    by_session = defaultdict(list)
    with (RESULTS / "predictions_face_aux.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["task"] == "distraction" and row["m_distracted"] == "1":
                by_session[(int(row["fold"]), row["session"])].append(row)

    groups = []
    for (fold, session), rows in sorted(by_session.items()):
        rows.sort(key=lambda row: int(row["frame_index"]))
        times = np.asarray([float(row["timestamp"]) for row in rows])
        truth = np.asarray([int(row["y_distracted"]) for row in rows], dtype=bool)
        groups.append({
            "fold": fold,
            "session": session,
            "times": times,
            "truth": truth,
            "p_distracted": np.asarray([float(r["p_distracted"]) for r in rows]),
            "p_distracted_smooth": np.asarray([float(r["p_distracted_smooth"]) for r in rows]),
            "events": [(a, b) for a, b in runs(truth)
                       if times[b] - times[a] >= min_event_seconds],
            "episodes": [(a, b) for a, b in runs(~truth)
                         if times[b] - times[a] >= min_event_seconds],
        })
    return groups


def counts(groups, field, threshold, min_frames):
    events = detected = episodes = false_alarms = 0
    lags = []
    for group in groups:
        times = group["times"]
        pred = sustained_mask(group[field] >= threshold, min_frames)
        for start, end in group["events"]:
            events += 1
            if pred[start:end + 1].any():
                detected += 1
                first = int(np.argmax(pred[start:end + 1])) + start
                lags.append(max(0.0, float(times[first] - times[start])))
        for start, end in group["episodes"]:
            episodes += 1
            false_alarms += bool(pred[start:end + 1].any())
    return events, detected, episodes, false_alarms, lags


def summarise(groups, field, threshold, min_frames):
    events, detected, episodes, false_alarms, lags = counts(
        groups, field, threshold, min_frames)
    return {
        "events": events,
        "detected": detected,
        "episodes": episodes,
        "false_alarms": false_alarms,
        "median_lag": float(np.median(lags)) if lags else float("nan"),
    }


def select_operating_point(groups, fa_budget=FA_BUDGET):
    """Pick (field, window, threshold) on the given (inner) groups."""
    best = None
    for field, window in itertools.product(SCORE_FIELDS, WINDOWS):
        for threshold in THRESHOLD_GRID:
            events, detected, episodes, false_alarms, _ = counts(
                groups, field, threshold, window)
            if not events or not episodes:
                continue
            recall = detected / events
            far = false_alarms / episodes
            if far > fa_budget:
                continue
            if best is None or recall > best[0]:
                best = (recall, field, window, float(threshold))
    if best is None:
        return SCORE_FIELD, MIN_PRED_FRAMES, THRESHOLD
    return best[1], best[2], best[3]


def out_of_fold(groups, fa_budget=FA_BUDGET):
    events = detected = episodes = false_alarms = 0
    lags = []
    picks = {}
    for fold in sorted({group["fold"] for group in groups}):
        inner = [group for group in groups if group["fold"] != fold]
        outer = [group for group in groups if group["fold"] == fold]
        field, window, threshold = select_operating_point(inner, fa_budget)
        picks[fold] = {"field": field, "window": window, "threshold": threshold}
        e, d, p, f, l = counts(outer, field, threshold, window)
        events += e
        detected += d
        episodes += p
        false_alarms += f
        lags.extend(l)
    return {
        "events": events,
        "detected": detected,
        "episodes": episodes,
        "false_alarms": false_alarms,
        "median_lag": float(np.median(lags)) if lags else float("nan"),
        "picks": picks,
    }


def format_fa(item):
    rate = item["false_alarms"] / max(item["episodes"], 1)
    return f"{item['false_alarms']}/{item['episodes']} ({rate:.3f})"


def table_png(primary, rule_text=""):
    rows = [
        ["Distracted - CNN", str(primary["events"]), str(primary["detected"]),
         f"{primary['detected'] / max(primary['events'], 1):.3f}",
         f"{primary['median_lag']:.3f}", format_fa(primary)],
        ["Distracted - majority baseline", str(primary["events"]),
         str(primary["events"]), "1.000", "-",
         f"{primary['episodes']}/{primary['episodes']} (1.000)"],
    ]
    header = ["Event / model", "Total", "Detected", "Recall",
              "Median lag (s)", "False-alarm episodes"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axis = plt.subplots(figsize=(12.6, 3.4))
    axis.set_axis_off()
    if rule_text:
        axis.set_title(rule_text, fontsize=8.6, loc="left", pad=6, linespacing=1.5)
    table = axis.table(
        cellText=rows,
        colLabels=header,
        cellLoc="center",
        colWidths=[0.30, 0.09, 0.10, 0.10, 0.14, 0.25],
        bbox=[0.01, 0.06, 0.98, 0.86],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.6)
    for column in range(len(header)):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
    for index in range(1, len(rows) + 1):
        for column in range(len(header)):
            cell = table[index, column]
            cell.set_facecolor("#e8f3ea" if index == 1 else "#f0f0f0")
            cell.set_edgecolor("#cfcfcf")
            if column == 0:
                cell.set_text_props(ha="left", fontweight="bold")
            if index == 2:
                cell.set_text_props(style="italic")
    figure.savefig(OUT_DIR / "dmd_distraction_event_metrics.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "dmd_distraction_event_metrics.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)


def matrix_png(primary):
    values = np.asarray([
        [primary["detected"], primary["events"] - primary["detected"]],
        [primary["false_alarms"], primary["episodes"] - primary["false_alarms"]],
    ], dtype=float)
    totals = values.sum(axis=1, keepdims=True)
    normalized = np.divide(values, totals, out=np.zeros_like(values), where=totals > 0)
    row_labels = ["Distracted event", "Alert episode"]
    col_labels = ["Predicted\ndistracted", "Predicted\nalert"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axis = plt.subplots(figsize=(6.8, 4.6))
    axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(2))
    axis.set_yticks(range(2))
    axis.set_xticklabels(col_labels, fontsize=9.5)
    axis.set_yticklabels(row_labels, fontsize=9.5)
    axis.set_ylabel("True event", fontsize=9.5)
    for row in range(2):
        for column in range(2):
            color = "white" if normalized[row, column] > 0.55 else "black"
            axis.text(
                column, row,
                f"{int(values[row, column])}\n{100.0 * normalized[row, column]:.1f}%",
                ha="center", va="center", fontsize=9.5, color=color,
            )
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    figure.savefig(OUT_DIR / "dmd_distraction_event_matrix.png", dpi=220,
                   bbox_inches="tight", facecolor="white")
    figure.savefig(OUT_DIR / "dmd_distraction_event_matrix.pdf",
                   bbox_inches="tight", facecolor="white")
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", default=SELECTION, choices=("inner", "fixed"),
                        help="'inner' = select score/window/threshold on the other folds "
                             "(default); 'fixed' = use the explicit arguments.")
    parser.add_argument("--score", default=SCORE_FIELD, choices=SCORE_FIELDS,
                        help="Score column, used with --selection fixed.")
    parser.add_argument("--threshold", type=float, default=THRESHOLD,
                        help="Score threshold, used with --selection fixed.")
    parser.add_argument("--fa-budget", type=float, default=FA_BUDGET,
                        help="False-alarm-episode budget used for inner selection.")
    parser.add_argument("--min-pred-seconds", type=float, default=MIN_PRED_SECONDS,
                        help="Sustained window in seconds, used with --selection fixed.")
    parser.add_argument("--min-event-seconds", type=float, default=MIN_EVENT_SECONDS,
                        help="Minimum duration of a ground-truth event/episode.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    groups = load_groups(args.min_event_seconds)

    if args.selection == "inner":
        primary = out_of_fold(groups, args.fa_budget)
        picks = primary["picks"]
        fields = sorted({p["field"] for p in picks.values()})
        windows = sorted({p["window"] for p in picks.values()})
        thresholds = sorted(p["threshold"] for p in picks.values())
        field_text = fields[0] if len(fields) == 1 else "mixed"
        window_text = (f"{windows[0]} sample(s) = {windows[0] / FPS:.2f} s"
                       if len(windows) == 1 else "mixed windows")
        threshold_text = (f"threshold {thresholds[0]:.2f}" if thresholds[0] == thresholds[-1]
                          else f"threshold {thresholds[0]:.2f}-{thresholds[-1]:.2f}")
        rule = (f"Operating point selected on the other folds: {field_text}, "
                f"{window_text}, {threshold_text} (FA budget {args.fa_budget:.2f})\n"
                f"ground truth events/episodes >= {args.min_event_seconds:.2f} s | "
                f"pooled out-of-fold")
    else:
        min_frames = max(1, int(round(args.min_pred_seconds * FPS)))
        primary = summarise(groups, args.score, args.threshold, min_frames)
        rule = (f"{args.score} >= {args.threshold:.2f}, sustained >= "
                f"{args.min_pred_seconds:.2f} s ({min_frames} sample(s) @ {FPS:.0f} fps)\n"
                f"ground truth events/episodes >= {args.min_event_seconds:.2f} s | "
                f"all folds")

    table_png(primary, rule)
    matrix_png(primary)
    print("Wrote dmd_distraction_event_metrics.png / .pdf")
    print("Wrote dmd_distraction_event_matrix.png / .pdf")
    print(rule)
    print("primary:", {k: v for k, v in primary.items() if k != "picks"})
    if "picks" in primary:
        print("picked:", primary["picks"])
        print(f"recall {primary['detected']}/{primary['events']} = "
              f"{primary['detected'] / max(primary['events'], 1):.3f}")
        print(f"false alarms {primary['false_alarms']}/{primary['episodes']} = "
              f"{primary['false_alarms'] / max(primary['episodes'], 1):.3f}")


if __name__ == "__main__":
    main()
