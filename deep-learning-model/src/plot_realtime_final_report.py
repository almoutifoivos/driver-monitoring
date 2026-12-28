"""Final-report PNGs for the real-time results (PNG only).

Reads the live test written by ``live_replay_eval.py``: the live CNN, rules and
hybrid on whole recordings, each with the models of the fold that held the
driver out.  Nothing is run or scored again here.

Writes to ``outputs/final_report/realtime/``:
* ``realtime_results.png``     frame level, then events with the main alarm rule
* ``realtime_2_vs_3_samples.png``  2 and 3 samples in a row for every alarm
* ``realtime_confusion_events.png``  events and alert periods, all systems
* ``realtime_confusion_decisions.png``  every decision, all systems
* ``realtime_speed.png``       FPS, latency, CPU load and memory from ``live_speed.py``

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
import numpy as np  # noqa: E402

from alarm_rule import ALARM_SAMPLES  # noqa: E402
from wfml_config import PROJECT_ROOT, RESULTS_DIR  # noqa: E402

SOURCE = RESULTS_DIR / "live_replay" / "live_alarms.csv"
CONFUSION = RESULTS_DIR / "live_replay" / "confusion.json"
SPEED = RESULTS_DIR / "live_speed.json"
OUT_DIR = PROJECT_ROOT.parent / "outputs" / "final_report" / "realtime"
ALARMS = {"drowsy": "Drowsy", "yawning": "Yawning", "distracted": "Distracted"}
SYSTEMS = {"cnn": "CNN", "rules": "EAR/MAR system", "hybrid": "Hybrid"}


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


def draw(name: str, title: str, header: list[str],
         rows: list[list[str]], widths: list[float],
         bold: set[tuple[int, int]], height: float = 5.9, note: str = "") -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    figure = plt.figure(figsize=(12.5, height), facecolor="white")
    figure.text(0.5, 1 - 0.3 / height, title, ha="center", fontsize=14, fontweight="bold",
                color="#1f2d3d")
    bottom = 0.3 + (0.2 * (note.count("\n") + 1) if note else 0)
    axis = figure.add_axes([0.02, bottom / height, 0.96, 1 - (bottom + 0.53) / height])
    fill_table(axis, header, rows, widths, bold)
    if note:
        figure.text(0.02, (bottom - 0.1) / height, note, ha="left", va="top",
                    fontsize=9, color="#444444", linespacing=1.4)
    figure.savefig(OUT_DIR / name, dpi=220, facecolor="white")
    plt.close(figure)
    print(f"Wrote {OUT_DIR / name}")


def fill_table(axis, header: list[str], rows: list[list[str]], widths: list[float],
               bold: set[tuple[int, int]]) -> None:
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
        if rows[row - 1][0].startswith("Majority baseline"):
            cell.set_text_props(fontstyle="italic", ha="left" if column == 0 else "center")
        elif column == 0:
            cell.set_text_props(ha="left", fontweight="bold")
        elif (row, column) in bold:
            cell.set_text_props(fontweight="bold")


def draw_sections(name: str, title: str, sections: list[tuple]) -> None:
    """Several tables in one figure, top to bottom.

    ``sections``: heading, header, rows, column widths, bold cells.
    """
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    row_height, heading, between, top, bottom = 0.42, 0.45, 0.35, 0.6, 0.2
    heights = [row_height * (len(rows) + 1.3) for _, _, rows, _, _ in sections]
    height = (top + bottom + sum(heights) + heading * len(sections)
              + between * (len(sections) - 1))
    figure = plt.figure(figsize=(12.5, height), facecolor="white")
    figure.text(0.5, 1 - 0.3 / height, title, ha="center", va="center", fontsize=14,
                fontweight="bold", color="#1f2d3d")
    position = height - top
    for (label, header, rows, widths, bold), size in zip(sections, heights):
        figure.text(0.02, (position - heading / 2) / height, label, ha="left",
                    va="center", fontsize=12.5, fontweight="bold", color="#1f2d3d")
        position -= heading
        axis = figure.add_axes([0.02, (position - size) / height, 0.96, size / height])
        fill_table(axis, header, rows, widths, bold)
        position -= size + between
    figure.savefig(OUT_DIR / name, dpi=220, facecolor="white")
    plt.close(figure)
    print(f"Wrote {OUT_DIR / name}")


def draw_speed() -> None:
    document = json.loads(SPEED.read_text(encoding="utf-8"))
    # First the versions behind the detection figures, then the faster option.
    labels = {"cnn": "CNN, 3 FPS",
              "rules": "EAR/MAR system, every frame",
              "hybrid": "Hybrid, rules on every frame",
              "rules_3fps": "Faster option: EAR/MAR system, 3 FPS",
              "hybrid_3fps": "Faster option: Hybrid, rules at 3 FPS"}
    rows = []
    for system, label in labels.items():
        value = document["systems"][system]
        latency, cost = value["latency_decision_frame"], value["cost"]
        rows.append([
            label, f"{value['max_fps']:.0f}",
            f"{value['busy_per_frame']['mean_ms']:.1f}",
            f"{latency['p50_ms']:.0f}", f"{latency['p95_ms']:.0f}",
            f"{latency['max_ms']:.0f}",
            f"{cost['cpu_percent_as_run']:.0f}%",
            f"{cost['cpu_percent_no_idle_wait']:.0f}%", f"{cost['memory_mb']:.0f}",
        ])
    draw("realtime_speed.png", "CNN, EAR/MAR system and Hybrid - Speed and Cost "
         "(Real-time, CPU: AMD Ryzen 5 5600, no GPU)",
         ["System", "Maximum\nFPS", "Mean time per\nframe (ms)",
          "Latency (ms)\nmedian", "Latency (ms)\n95%", "Latency (ms)\nmaximum",
          "CPU load\nas run", "CPU load, no\nidle waiting", "Memory\n(MB)"],
         rows, [0.29, 0.08, 0.11, 0.095, 0.095, 0.095, 0.075, 0.095, 0.065], set(),
         height=4.9,
         note="The detection results come from the first three rows. The faster option "
              "analyses 3 frames per second and detects fewer events.\n"
              "Maximum FPS counts all video frames, although the CNN analyses only 1 in 10. "
              "Latency: the frames on which a decision is made (3 per second).\n"
              "FPS and latency: the EAR/MAR system also draws its window. CPU load and "
              "memory: separate runs without a window, video decoding included.\n"
              "CPU load is in % of one core (100% = one full core). No idle waiting: the "
              "PyTorch threads sleep between decisions instead of spinning.\n"
              "The EAR/MAR system does not use PyTorch: its two CPU loads differ only by "
              "variation between runs (up to about 10 points).")


def draw_confusion(name: str, title: str, columns: list[tuple], width: float) -> None:
    """One row per system.  ``columns``: title, row names, column names, matrices."""
    figure, axes = plt.subplots(len(SYSTEMS), len(columns), figsize=(width, 12.4),
                                facecolor="white", squeeze=False)
    figure.subplots_adjust(left=0.15, right=0.98, top=0.88, bottom=0.05,
                           wspace=0.5, hspace=0.38)
    figure.text(0.5, 0.97, title, ha="center", va="center", fontsize=18,
                fontweight="bold", color="#1f2d3d")
    for row, (system, label) in enumerate(SYSTEMS.items()):
        for column, (head, names, predicted, matrices) in enumerate(columns):
            axis = axes[row, column]
            matrix = matrices[system]
            share = matrix / matrix.sum(axis=1, keepdims=True)
            axis.imshow(share, cmap="Blues", vmin=0, vmax=1)
            axis.set_xticks(range(len(predicted)), predicted, fontsize=10.5)
            axis.set_yticks(range(len(names)), names, fontsize=10.5)
            axis.set_title(f"{label} — {head}", fontsize=13, fontweight="bold",
                           color="#1f2d3d", pad=9)
            for (i, j), count in np.ndenumerate(matrix):
                color = "white" if share[i, j] > 0.55 else "#1f2d3d"
                axis.text(j, i, f"{100 * share[i, j]:.1f}%", ha="center",
                          va="center", fontsize=13, fontweight="bold", color=color)
            axis.spines[:].set_visible(False)
    figure.savefig(OUT_DIR / name, dpi=200, facecolor="white")
    plt.close(figure)
    print(f"Wrote {OUT_DIR / name}")


def frame_metrics(matrix: np.ndarray) -> tuple[float, float, float]:
    """Accuracy, macro-F1 and FPR of one confusion matrix (row 0 = alert)."""
    tp = np.diag(matrix).astype(float)
    denominator = matrix.sum(0) + matrix.sum(1)
    present = denominator > 0
    macro_f1 = float(np.mean(2 * tp[present] / denominator[present]))
    accuracy = float(tp.sum() / matrix.sum())
    fpr = float(1 - matrix[0, 0] / matrix[0].sum())
    return accuracy, macro_f1, fpr


def frame_rows() -> list[list[str]]:
    """Frame-level numbers of the live decisions, mean ± SD over the 5 folds."""
    data = json.loads(CONFUSION.read_text(encoding="utf-8"))
    rows = []
    for task, key, majority, majority_name in (
            ("Drowsiness", "drowsiness_samples_by_fold", 0, "always alert"),
            ("Distraction", "distraction_samples_by_fold", 1, "always distracted")):
        tables = {system: [np.asarray(m) for m in data[system][key].values()]
                  for system in SYSTEMS}
        # The majority baseline predicts one class for every decision.
        baseline = []
        for matrix in tables["cnn"]:
            only = np.zeros_like(matrix)
            only[:, majority] = matrix.sum(1)
            baseline.append(only)
        for label, matrices in [*((f"{task} — {name}", tables[system])
                                  for system, name in SYSTEMS.items()),
                                (f"Majority baseline ({task.lower()}, {majority_name})",
                                 baseline)]:
            values = np.asarray([frame_metrics(matrix) for matrix in matrices])
            rows.append([label, *(f"{mean:.3f} ± {sd:.3f}" for mean, sd in
                                  zip(values.mean(0), values.std(0, ddof=1)))])
    return rows


def event_column(key: str, alarm: str, matrices: dict) -> tuple:
    """One column of the event figure, alert first as in every matrix."""
    return (alarm, ("Alert\nperiod", f"{alarm}\nevent"), ("No alarm", "Alarm"),
            {system: matrix[::-1, ::-1] for system, matrix in matrices.items()})


def draw_confusions() -> None:
    data = json.loads(CONFUSION.read_text(encoding="utf-8"))

    def matrices(*keys: str) -> dict:
        output = {}
        for system in SYSTEMS:
            value = data[system]
            for key in keys:
                value = value[key]
            output[system] = np.asarray(value, dtype=int)
        return output

    draw_confusion(
        "realtime_confusion_events.png",
        "CNN, EAR/MAR system and Hybrid - Event Level (Real-time)",
        [event_column(key, alarm, matrices("events", key))
         for key, alarm in ALARMS.items()], 14.5)
    draw_confusion(
        "realtime_confusion_decisions.png",
        "CNN, EAR/MAR system and Hybrid - Frame Level (Real-time)",
        [("Drowsiness state", ("alert", "drowsy", "yawning"),
          ("alert", "drowsy", "yawning"), matrices("drowsiness_samples")),
         ("Distraction", ("alert", "distracted"), ("alert", "distracted"),
          matrices("distraction_samples"))], 11.5)


def main() -> None:
    draw_speed()
    draw_confusions()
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
                label, *(f"{100 * float(row['recall']):.0f}%" for row in (two, three)),
                *(str(row["false_alarms"]) for row in (two, three)),
                *(f"{float(row['median_delay']):.2f}" for row in (two, three)),
            ])
            shift = ALARM_SAMPLES[alarm] - 2
            bold |= {(len(compare_rows), column + shift) for column in (1, 3, 5)}
    draw_sections(
        "realtime_results.png",
        "CNN, EAR/MAR system and Hybrid - Frame and Event Level (Real-time)",
        [("Frame level", ["Model", "Accuracy", "Macro-F1", "FPR"], frame_rows(),
          [0.46, 0.18, 0.18, 0.18], set()),
         ("Event level", ["Alarm", "Events found", "Event recall\n(mean ± SD)",
                          "Within 1 s\n(mean ± SD)", "Median\ndelay (s)", "False alarms\n(count)",
                          "False alarms / min\n(mean ± SD)"],
          main_rows, [0.25, 0.13, 0.135, 0.135, 0.09, 0.10, 0.16], set())])
    draw("realtime_2_vs_3_samples.png",
         "CNN, EAR/MAR system and Hybrid - Event Level, 2 vs 3 Samples (Real-time)",
         ["Alarm", "Events found\n2 samples", "Events found\n3 samples",
          "False alarms (count)\n2 samples", "False alarms (count)\n3 samples",
          "Median delay (s)\n2 samples", "Median delay (s)\n3 samples"],
         compare_rows, [0.25, 0.105, 0.105, 0.145, 0.145, 0.125, 0.125], bold)


if __name__ == "__main__":
    main()
