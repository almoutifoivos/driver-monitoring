"""Final-report PNGs for the real-time results (PNG only).

Reads the live test written by ``live_replay_eval.py``: the live CNN, rules and
hybrid on whole recordings, each with the models of the fold that held the
driver out.  Nothing is run or scored again here.

Writes to ``outputs/final_report/``:
* ``realtime_results.png``     main alarm rule, all systems
* ``realtime_2_vs_3_samples.png``  2 and 3 samples in a row for every alarm
* ``realtime_speed.png``       FPS and latency from ``live_speed.py``

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\plot_realtime_final_report.py
"""

from __future__ import annotations

import csv
import json
import statistics as stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from alarm_rule import ALARM_SAMPLES  # noqa: E402
from wfml_config import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

SOURCE = RESULTS_DIR / "live_replay" / "live_alarms.csv"
SPEED = RESULTS_DIR / "live_speed.json"
OUT_DIR = PROJECT_ROOT.parent / "outputs" / "final_report"
ALARMS = {"drowsy": "Drowsy", "yawning": "Yawning", "distracted": "Distracted"}
SYSTEMS = {"cnn": "CNN", "rules": "Rules", "hybrid": "Hybrid"}


def load() -> dict[tuple[str, str, int], dict[str, dict]]:
    """(alarm, system, samples) -> fold -> row."""
    output: dict = {}
    with SOURCE.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["rule"] != "main":
                key = (row["alarm"], row["system"], int(row["samples"]))
                output.setdefault(key, {})[row["fold"]] = row
    return output


def mean_sd(folds: dict[str, dict], field: str) -> str:
    values = [float(row[field]) for fold, row in folds.items() if fold != "all"]
    return f"{stats.mean(values):.3f} ± {stats.stdev(values):.3f}"


def found(row: dict) -> str:
    return f"{row['found']}/{row['events']} ({100 * float(row['recall']):.0f}%)"


def draw(name: str, title: str, notes: list[str], header: list[str],
         rows: list[list[str]], widths: list[float],
         bold: set[tuple[int, int]], height: float = 6.6) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    figure = plt.figure(figsize=(12.5, height), facecolor="white")
    figure.text(0.5, 1 - 0.3 / height, title, ha="center", fontsize=14, fontweight="bold",
                color="#1f2d3d")
    axis = figure.add_axes([0.02, 1 / height, 0.96, 1 - 1.53 / height])
    axis.set_axis_off()
    table = axis.table(cellText=rows, colLabels=header, cellLoc="center",
                       colWidths=widths, bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#cfcfcf")
        if row == 0:
            cell.set_facecolor("#2f4b7c")
            cell.set_text_props(color="white", fontweight="bold")
            continue
        hybrid = "Hybrid" in rows[row - 1][0]
        cell.set_facecolor("#dce9f6" if hybrid else "white")
        if column == 0:
            cell.set_text_props(ha="left", fontweight="bold")
        elif (row, column) in bold:
            cell.set_text_props(fontweight="bold")
    for index, note in enumerate(notes):
        figure.text(0.5, (0.69 - 0.21 * index) / height, note, ha="center", fontsize=9,
                    color="#4a5568")
    figure.savefig(OUT_DIR / name, dpi=220, facecolor="white")
    plt.close(figure)
    print(f"Wrote {OUT_DIR / name}")


def draw_speed() -> None:
    document = json.loads(SPEED.read_text(encoding="utf-8"))
    labels = {"cnn": "CNN", "rules": "Rules (with window)", "hybrid": "Hybrid",
              "hybrid_saving_video": "Hybrid, saving video"}
    rows = []
    for system, label in labels.items():
        value = document["systems"][system]
        latency = value["latency_decision_frame"]
        rows.append([
            label, f"{value['max_fps']:.0f}",
            f"{value['busy_per_frame']['mean_ms']:.1f}",
            f"{latency['p50_ms']:.0f}", f"{latency['p95_ms']:.0f}",
            f"{latency['max_ms']:.0f}", f"{value['max_lag_ms']:.0f}",
            "Yes" if value["lag_at_end_ms"] < 1 else "No",
        ])
    draw("realtime_speed.png", "Real-time speed on a desktop CPU",
         ["Live programs on 60 s of 720p DMD video, frames arriving at 29.8 FPS. "
          "AMD Ryzen 5 5600, no GPU.",
          "Latency = from the arrival of a decision frame to its result. Maximum "
          "lag = latest start on a frame because of earlier ones.",
          "The CNN works on 3 frames per second only. The rules and the hybrid "
          "track the face on every frame."],
         ["System", "Maximum\nFPS", "Mean time per\nframe (ms)",
          "Latency (ms)\nmedian", "Latency (ms)\n95%", "Latency (ms)\nmaximum",
          "Maximum\nlag (ms)", "Keeps up with\nthe camera"],
         rows, [0.2, 0.1, 0.13, 0.12, 0.12, 0.12, 0.1, 0.13], set(), height=3.9)


def main() -> None:
    draw_speed()
    data = load()
    main_rows, compare_rows, bold = [], [], set()
    for alarm, alarm_label in ALARMS.items():
        for system, system_label in SYSTEMS.items():
            label = f"{alarm_label} — {system_label}"
            folds = data[(alarm, system, ALARM_SAMPLES[alarm])]
            total = folds["all"]
            main_rows.append([
                label, found(total), mean_sd(folds, "recall"),
                mean_sd(folds, "within_1s"), f"{float(total['median_delay']):.2f}",
                total["false_alarms"], mean_sd(folds, "false_per_minute"),
            ])
            two, three = (data[(alarm, system, n)]["all"] for n in (2, 3))
            compare_rows.append([
                label, found(two), found(three),
                *(f"{row['false_alarms']} ({float(row['false_per_minute']):.2f})"
                  for row in (two, three)),
                *(f"{float(row['median_delay']):.2f}" for row in (two, three)),
            ])
            shift = ALARM_SAMPLES[alarm] - 2
            bold |= {(len(compare_rows), column + shift) for column in (1, 3, 5)}
    protocol = ("Live code on recorded DMD videos, 3 decisions per second. Each "
                "driver was tested with models that never saw that driver.")
    draw("realtime_results.png", "Real-time results on DMD",
         [protocol,
          "Alarm = 3 samples in a row (drowsy) or 2 (yawning, distraction). "
          "Mean ± SD over 5 folds; false alarms / min = per minute of alert driving.",
          "Drowsy and yawning: 16 full videos, blinks included. Distraction: 65 "
          "sessions, from the saved image crops and face signals of the videos."],
         ["Alarm", "Events found", "Event recall\n(mean ± SD)",
          "Within 1 s\n(mean ± SD)", "Median\ndelay (s)", "False\nalarms",
          "False alarms / min\n(mean ± SD)"],
         main_rows, [0.2, 0.15, 0.15, 0.15, 0.1, 0.08, 0.17], set())
    draw("realtime_2_vs_3_samples.png",
         "Real-time alarms: 2 or 3 samples in a row",
         [protocol,
          "Bold = the rule used by the system, fixed before this test. "
          "In brackets: share of events found, and false alarms per alert minute."],
         ["Alarm", "Found\n2 samples", "Found\n3 samples",
          "False alarms\n2 samples", "False alarms\n3 samples",
          "Median delay (s)\n2 samples", "Median delay (s)\n3 samples"],
         compare_rows, [0.2, 0.14, 0.14, 0.14, 0.14, 0.12, 0.12], bold)


if __name__ == "__main__":
    main()
