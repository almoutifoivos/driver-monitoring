"""Bar graphs of the three systems, offline and live (PNG only).

Reads saved results.  No model is run here.

Writes to ``outputs/final_report/graphs/``:
* ``offline/frame_level.png``, ``live/frame_level.png``
  Macro-F1 of the frame decisions, mean and sample SD over the 5 folds, with
  the majority baseline.
* ``offline/event_level.png``, ``live/event_level.png``
  Macro-F1 of the event confusion matrices (event / alert period against
  alarm / no alarm).
* ``offline/event_recall.png``, ``live/event_recall.png``
  Events with an alarm, as a share of all events.
* ``offline/event_false_alarms.png``, ``live/event_false_alarms.png``
  Alert periods with an alarm, as a share of all alert periods.

All graphs show the mean and sample SD over the 5 folds.  The live drowsy and
yawning alert periods are counted per fold from the saved live decisions, and
the totals are checked against ``confusion.json``.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\plot_macro_f1_graphs.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from plot_realtime_final_report import CONFUSION, SYSTEMS, frame_metrics  # noqa: E402
from wfml_config import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

EVAL_DIR = PROJECT_ROOT / "experiments" / "hybrid" / "eval"
FRAME_TABLE = RESULTS_DIR / "report_tables" / "frame_level_3fps_mean_sd.csv"
OUT_DIR = PROJECT_ROOT.parent / "outputs" / "final_report" / "graphs"
OFFLINE_ARMS = {"cnn": "cnn_current", "rules": "rule_current", "hybrid": "rgh_live"}
BASELINE = "baseline"
LABELS = {**SYSTEMS, BASELINE: "Majority baseline"}
COLORS = {"cnn": "#257de0", "rules": "#f47230", "hybrid": "#00b894", BASELINE: "#a9adb3"}
INK, MUTED, GRID = "#1f2d3d", "#5b6673", "#e3e6ea"
FOLDS = 5

# group -> system -> (mean, SD)
Values = dict[str, dict[str, tuple[float, float]]]
# alarm -> system -> one row per fold:
# (events, events found, alert periods, alert periods with an alarm)
Counts = dict[str, dict[str, list[tuple[int, int, int, int]]]]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean_sd(values: list[float]) -> tuple[float, float]:
    if len(values) != FOLDS:
        raise SystemExit(f"expected {FOLDS} folds, found {len(values)}")
    return float(np.mean(values)), float(np.std(values, ddof=1))


def offline_frames() -> Values:
    output: Values = {}
    for task in ("drowsiness", "distraction"):
        rows = read_csv(EVAL_DIR / f"{task}_per_fold.csv")
        output[task.capitalize()] = {
            system: mean_sd([float(row["macro_f1"]) for row in rows if row["arm"] == arm])
            for system, arm in OFFLINE_ARMS.items()}
    for row in read_csv(FRAME_TABLE):
        if row["model"].startswith("Majority baseline") and row["metric"] == "Macro-F1":
            task = "Drowsiness" if "drowsiness" in row["model"] else "Distraction"
            output[task][BASELINE] = (float(row["mean"]), float(row["sd"]))
    return output


def live_frames(data: dict) -> Values:
    output: Values = {}
    for task, majority in (("drowsiness", 0), ("distraction", 1)):
        key = f"{task}_samples_by_fold"
        folds = {system: [np.asarray(matrix) for matrix in data[system][key].values()]
                 for system in SYSTEMS}
        folds[BASELINE] = []
        for matrix in folds["cnn"]:
            only = np.zeros_like(matrix)
            only[:, majority] = matrix.sum(1)
            folds[BASELINE].append(only)
        output[task.capitalize()] = {
            system: mean_sd([frame_metrics(matrix)[1] for matrix in matrices])
            for system, matrices in folds.items()}
    return output


def event_macro_f1(events: int, found: int, periods: int, flagged: int) -> float:
    matrix = np.asarray([[periods - flagged, flagged], [events - found, found]])
    return frame_metrics(matrix)[1]


def offline_events() -> Counts:
    fields = {
        "Drowsy": ("drowsiness", "event_drowsy_events", "event_drowsy_detected",
                   "event_alert_episodes", "event_false_alarms_drowsy"),
        "Yawning": ("drowsiness", "event_yawning_events", "event_yawning_detected",
                    "event_alert_episodes", "event_false_alarms_yawning"),
        "Distracted": ("distraction", "scoped_events", "detected",
                       "alert_episodes", "false_alarms"),
    }
    output: Counts = {}
    for alarm, (task, *names) in fields.items():
        rows = read_csv(EVAL_DIR / f"{task}_per_fold.csv")
        output[alarm] = {
            system: [tuple(int(float(row[name])) for name in names)
                     for row in rows if row["arm"] == arm]
            for system, arm in OFFLINE_ARMS.items()}
    return output


def live_events(data: dict) -> Counts:
    """Counts per fold with the main alarm rule, from the saved live decisions."""
    import live_replay_eval as live

    rows = {(row["alarm"], row["system"], int(row["fold"])): row
            for row in read_csv(live.OUT_DIR / "live_alarms.csv")
            if row["rule"] == "main" and row["fold"] != "all"}
    videos = [item for item in live.recordings() if item["task"] == "drowsiness"]
    folds = range(1, FOLDS + 1)
    output: Counts = {alarm: {} for alarm in ("Drowsy", "Yawning", "Distracted")}
    for system in SYSTEMS:
        periods = {fold: [] for fold in folds}
        for item in videos:
            saved = live.decisions(system, item)
            periods[int(item["fold"])].append(live.drowsiness_episodes(
                item, saved, live.alarms(saved, dict(live.ALARM_SAMPLES))))
        for alarm, cells in output.items():
            key = alarm.lower()
            counts = []
            for fold in folds:
                row = rows[key, system, fold]
                if key == "distracted":
                    total, flagged = int(row["episodes"]), int(row["episodes_flagged"])
                else:
                    total = sum(part["episodes"] for part in periods[fold])
                    flagged = sum(part[key] for part in periods[fold])
                counts.append((int(row["events"]), int(row["found"]), total, flagged))
            (found, missed), (flagged, quiet) = data[system]["events"][key]
            expected = (found + missed, found, flagged + quiet, flagged)
            if tuple(map(sum, zip(*counts))) != expected:
                raise SystemExit(f"live {key} {system}: folds do not add up to confusion.json")
            cells[system] = counts
    return output


def draw(path: Path, title: str, values: Values, note: str, *,
         ylabel: str = "Macro-F1") -> None:
    """Grouped bars in percent with ± SD.  Error bars stop at 0 and 1, the possible values."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    systems = list(next(iter(values.values())))
    figure, axis = plt.subplots(figsize=(10, 6), facecolor="white")
    figure.subplots_adjust(left=0.085, right=0.98, top=0.8, bottom=0.17)
    step, width = 0.2, 0.185
    offsets = (np.arange(len(systems)) - (len(systems) - 1) / 2) * step
    for offset, system in zip(offsets, systems):
        for group, cells in enumerate(values.values()):
            mean, sd = cells[system]
            high = min(mean + sd, 1.0)
            axis.bar(group + offset, mean, width, color=COLORS[system], zorder=2,
                     label=LABELS[system] if group == 0 else None)
            axis.errorbar(group + offset, mean, [[min(sd, mean)], [high - mean]],
                          fmt="none", color=INK, elinewidth=1.2, capsize=4, capthick=1.2,
                          zorder=3, label="Standard deviation (± SD)"
                          if group == 0 and system == systems[-1] else None)
            base = high + 0.015
            label = f"{100 * mean:.1f}%"
            axis.text(group + offset, base, label, ha="center", va="bottom",
                      fontsize=10, fontweight="bold", color=INK,
                      # Keeps the grid lines from crossing the number.
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    axis.set_xticks(range(len(values)), list(values), fontsize=13, fontweight="bold",
                    color=INK)
    axis.set_xlim(-0.55, len(values) - 0.45)
    axis.set_ylim(0, 1.08)
    axis.set_yticks(np.arange(0, 1.001, 0.2))
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.set_ylabel(ylabel, fontsize=12, color=INK)
    axis.tick_params(axis="y", labelsize=10.5, labelcolor=MUTED, length=0)
    axis.tick_params(axis="x", length=0, pad=8)
    axis.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#9aa3ad")
    figure.text(0.5, 0.945, title, ha="center", va="center", fontsize=15,
                fontweight="bold", color=INK)
    figure.legend(loc="center", bbox_to_anchor=(0.5, 0.865), ncol=len(systems) + 1,
                  frameon=False, fontsize=11.5, labelcolor=INK, handlelength=1.1,
                  handleheight=1.1, columnspacing=2)
    figure.text(0.5, 0.045, note, ha="center", va="center", fontsize=9.5, color=MUTED,
                linespacing=1.4)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, facecolor="white")
    plt.close(figure)
    print(f"Wrote {path}")
    for group, cells in values.items():
        print("  " + group + ": " + ", ".join(
            f"{LABELS[system]} {100 * mean:.1f}% ± {100 * sd:.1f}"
            for system, (mean, sd) in cells.items()))


def draw_events(folder: Path, name: str, data: Counts) -> None:
    def over_folds(metric) -> Values:
        return {alarm: {system: mean_sd([metric(*row) for row in rows])
                        for system, rows in cells.items()}
                for alarm, cells in data.items()}

    note = "Bars: mean over the 5 folds. Black lines: ± SD"
    draw(folder / "event_level.png", f"Macro-F1 - Event Level ({name})",
         over_folds(event_macro_f1),
         f"{note}. Macro-F1 over two classes: events (alarm or no alarm)\n"
         "and alert periods (no alarm or false alarm).")
    draw(folder / "event_recall.png", f"Event Recall ({name}) - higher is better",
         over_folds(lambda events, found, periods, flagged: found / events),
         f"{note} (cut at 100%).\nEvents with an alarm, out of all events.",
         ylabel="Events found")
    draw(folder / "event_false_alarms.png", f"False Alarms ({name}) - lower is better",
         over_folds(lambda events, found, periods, flagged: flagged / periods),
         f"{note} (cut at 0%). Alert periods with an alarm, out of all\n"
         "alert periods of at least 0.8 s.",
         ylabel="Alert periods with a false alarm")


def main() -> None:
    live = json.loads(CONFUSION.read_text(encoding="utf-8"))
    frame_note = ("Bars: mean over the 5 folds. Black lines: ± SD.\nMajority baseline: always alert "
                  "(drowsiness), always distracted (distraction).")
    for folder, name, frames, events in (
            ("offline", "Offline", offline_frames(), offline_events()),
            ("live", "Real-time", live_frames(live), live_events(live))):
        draw(OUT_DIR / folder / "frame_level.png", f"Macro-F1 - Frame Level ({name})",
             frames, frame_note)
        draw_events(OUT_DIR / folder, name, events)


if __name__ == "__main__":
    main()
