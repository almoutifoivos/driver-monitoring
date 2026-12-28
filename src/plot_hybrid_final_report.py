"""Final-report PNGs for the hybrid (CNN + live rules) system.

Reads the saved outer evaluation written by ``src/rgh_eval.py`` in
``deep-learning-model/experiments/hybrid/eval/``. Nothing is refitted or
evaluated again here, so the images always show the reported results.

Writes two PNGs to ``outputs/final_report/offline/`` (PNG-only):
* ``hybrid_tables.png``
* ``hybrid_confusion_matrices.png``

Run from the repository root with the rule-based environment::

    .\\venv\\Scripts\\python.exe src\\plot_hybrid_final_report.py
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

THESIS_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = THESIS_ROOT / "deep-learning-model" / "experiments" / "hybrid" / "eval"
OUT_DIR = THESIS_ROOT / "outputs" / "final_report" / "offline"

CNN_ARM = "cnn_current"
RULE_ARM = "rule_current"
HYBRID_ARM = "rgh_live"
FOLDS = 5
STATE_CLASSES = ("alert", "drowsy", "yawning")
DISTRACTION_CLASSES = ("alert", "distracted")

HEADER = "#2f4b7c"
INK = "#1f2d3d"
GRID = "#cfcfcf"
STRIPE = "#f3f7fa"
HIGHLIGHT = "#dce9f6"
HIGHLIGHT_INK = "#1b3f6b"


FRAME_TABLE = (THESIS_ROOT / "deep-learning-model" / "experiments" / "whole_frame_multilabel"
               / "results" / "report_tables" / "frame_level_3fps_mean_sd.csv")


def majority_baselines() -> dict[str, list[str]]:
    """Majority-baseline frame rows ("drowsiness", "distraction") from the frame table.

    They are scored on the same frames as every system here and depend only on
    the labels; ``deep-learning-model/src/frame_level_mean_sd.py`` writes them.
    """
    if not FRAME_TABLE.is_file():
        raise SystemExit(f"missing {FRAME_TABLE}: run frame_level_mean_sd.py first")
    values: dict[str, dict[str, str]] = {}
    with FRAME_TABLE.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["model"].startswith("Majority baseline"):
                values.setdefault(row["model"], {})[row["metric"]] = (
                    f"{float(row['mean']):.3f} ± {float(row['sd']):.3f}")
    output = {}
    for label, cells in values.items():
        task = "drowsiness" if "drowsiness" in label else "distraction"
        output[task] = [label, cells["Accuracy"], cells["Macro-F1"], cells["FPR"]]
    if set(output) != {"drowsiness", "distraction"}:
        raise SystemExit(f"majority baselines missing in {FRAME_TABLE}")
    return output


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"missing {path}; run src/rgh_eval.py first")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fold_rows(rows: list[dict], arm: str) -> list[dict]:
    selected = [row for row in rows if row["arm"] == arm]
    if sorted(int(row["fold"]) for row in selected) != list(range(1, FOLDS + 1)):
        raise SystemExit(f"{arm}: expected folds 1-{FOLDS} in the per-fold results")
    return selected


def pooled_row(rows: list[dict], arm: str) -> dict:
    selected = [row for row in rows if row["system"] == arm]
    if len(selected) != 1:
        raise SystemExit(f"{arm}: expected one pooled row, found {len(selected)}")
    return selected[0]


def mean_sd(rows: list[dict], key: str) -> str:
    values = [float(row[key]) for row in rows]
    if not all(math.isfinite(value) for value in values):
        raise SystemExit(f"{key}: a fold has no value")
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def count(row: dict, key: str) -> int:
    return int(float(row[key]))


def frame_matrices(eval_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Pooled frame confusion matrices of the hybrid from its saved predictions."""
    state = np.zeros((3, 3), dtype=np.int64)
    for row in read_csv(eval_dir / "rgh_predictions_drowsiness.csv"):
        state[STATE_CLASSES.index(row["state_true"]),
              STATE_CLASSES.index(row["state_pred"])] += 1
    distraction = np.zeros((2, 2), dtype=np.int64)
    for row in read_csv(eval_dir / "rgh_predictions_distraction.csv"):
        if int(row["m_scorable"]):
            distraction[int(row["y_distracted"]), int(row["alarm"])] += 1
    return state, distraction


def check_matrices(state: np.ndarray, distraction: np.ndarray,
                   drowsy: dict, distracted: dict) -> None:
    """The saved predictions must give the reported pooled metrics."""
    recall = np.diag(state) / state.sum(axis=1)
    pairs = {
        "drowsiness frames": (state.sum(), drowsy["frames_scored"]),
        "alert recall": (recall[0], drowsy["alert_recall"]),
        "drowsy recall": (recall[1], drowsy["drowsy_recall"]),
        "yawning recall": (recall[2], drowsy["yawning_recall"]),
        "distraction frames": (distraction.sum(), distracted["rows"]),
        "distraction recall": (
            distraction[1, 1] / distraction[1].sum(), distracted["recall"]),
        "distraction FPR": (
            distraction[0, 1] / distraction[0].sum(), distracted["fpr"]),
    }
    for name, (found, reported) in pairs.items():
        if abs(float(found) - float(reported)) > 1e-9:
            raise SystemExit(f"{name}: predictions give {found}, report says {reported}")


def event_matrix(events: int, detected: int, episodes: int, false_alarms: int) -> np.ndarray:
    return np.asarray([
        [detected, events - detected],
        [false_alarms, episodes - false_alarms],
    ], dtype=np.int64)


def draw_table(figure, rect, header, body, widths, *, header_height, fontsize) -> None:
    axis = figure.add_axes(rect)
    axis.set_axis_off()
    table = axis.table(cellText=body, colLabels=header, cellLoc="center",
                       colWidths=widths, bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    row_height = (1.0 - header_height) / len(body)
    for (row, col), cell in table.get_celld().items():
        cell.set_height(header_height if row == 0 else row_height)
        cell.set_linewidth(0.8)
        cell.set_edgecolor("white" if row == 0 else GRID)
        if row == 0:
            cell.set_facecolor(HEADER)
            cell.set_text_props(color="white", fontweight="bold")
            continue
        label = body[row - 1][0]
        hybrid = "Hybrid" in label
        baseline = label.startswith("Majority baseline")
        cell.set_facecolor(HIGHLIGHT if hybrid else (STRIPE if "EAR/MAR" in label else "white"))
        if col == 0:
            cell.PAD = 0.05
            cell.set_text_props(ha="left", fontweight="normal" if baseline else "bold",
                                style="italic" if baseline else "normal",
                                color=HIGHLIGHT_INK if hybrid else INK)


def plot_tables(drowsy_folds: list[dict], distraction_folds: list[dict],
                drowsy: dict, distracted: dict, hybrid_arm: str, out_dir: Path) -> None:
    arms = ((CNN_ARM, "CNN only"), (RULE_ARM, "EAR/MAR system"),
            (hybrid_arm, "Hybrid"))
    frame_body, event_body = [], []
    baselines = majority_baselines()
    for task, rows, keys in (
        ("Drowsiness", drowsy_folds, ("accuracy", "macro_f1", "fpr_any")),
        ("Distraction", distraction_folds, ("accuracy", "macro_f1", "fpr")),
    ):
        for arm, label in arms:
            folds = fold_rows(rows, arm)
            frame_body.append([f"{task} — {label}", *(mean_sd(folds, key) for key in keys)])
        frame_body.append(baselines[task.lower()])
    for event, rows, total, keys in (
        ("Drowsy", drowsy_folds, count(drowsy, "event_drowsy_events"),
         ("event_drowsy_recall", "event_drowsy_within_1s_rate",
          "event_drowsy_false_alarm_rate")),
        ("Yawning", drowsy_folds, count(drowsy, "event_yawning_events"),
         ("event_yawning_recall", "event_yawning_within_1s_rate",
          "event_yawning_false_alarm_rate")),
        ("Distracted", distraction_folds, count(distracted, "scoped_events"),
         ("event_recall", "event_within_1s", "event_false_alarm_rate")),
    ):
        for arm, label in arms:
            folds = fold_rows(rows, arm)
            event_body.append([f"{event} — {label}",
                               *(mean_sd(folds, key) for key in keys)])

    figure = plt.figure(figsize=(15.4, 12.2), facecolor="white")
    figure.text(0.5, 0.955, "Hybrid - Frame and Event Level",
                ha="center", va="center", fontsize=19, fontweight="bold", color=INK)
    figure.text(0.01, 0.912, "Frame-level metrics", va="center", fontsize=15,
                fontweight="bold", color=INK)
    draw_table(figure, [0.01, 0.632, 0.98, 0.262],
               ["Model", "Accuracy", "Macro-F1", "FPR"], frame_body,
               [0.46, 0.18, 0.18, 0.18], header_height=0.145, fontsize=12)
    figure.text(0.01, 0.590, "Event-level metrics", va="center", fontsize=15,
                fontweight="bold", color=INK)
    draw_table(figure, [0.01, 0.092, 0.98, 0.480],
               ["Event", "Event recall\n(mean ± SD)",
                "Within 1 s\n(mean ± SD)",
                "Alert periods with a\nfalse alarm (mean ± SD)"], event_body,
               [0.43, 0.18, 0.18, 0.21], header_height=0.115, fontsize=12)
    figure.savefig(out_dir / "hybrid_tables.png", dpi=220, facecolor="white",
                   bbox_inches="tight", pad_inches=0.25)
    plt.close(figure)


def draw_matrix(axis, matrix: np.ndarray, rows, cols, title: str) -> None:
    share = matrix / matrix.sum(axis=1, keepdims=True)
    axis.imshow(share, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(cols)), cols, fontsize=11)
    axis.set_yticks(range(len(rows)), rows, fontsize=11)
    axis.set_xlabel("Predicted", fontsize=11.5)
    axis.set_ylabel("True", fontsize=11.5)
    axis.set_title(title, fontsize=14, fontweight="bold", color=INK, pad=11)
    for (i, j), value in np.ndenumerate(matrix):
        color = "white" if share[i, j] > 0.55 else INK
        axis.text(j, i, f"{100 * share[i, j]:.1f}%", ha="center", va="center",
                  fontsize=13.5, fontweight="bold", color=color)
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot_matrices(state: np.ndarray, distraction: np.ndarray,
                  drowsy: dict, distracted: dict, out_dir: Path) -> None:
    events = {
        "Drowsy": event_matrix(
            count(drowsy, "event_drowsy_events"), count(drowsy, "event_drowsy_detected"),
            count(drowsy, "event_alert_episodes"),
            count(drowsy, "event_false_alarms_drowsy")),
        "Yawning": event_matrix(
            count(drowsy, "event_yawning_events"), count(drowsy, "event_yawning_detected"),
            count(drowsy, "event_alert_episodes"),
            count(drowsy, "event_false_alarms_yawning")),
        "Distracted": event_matrix(
            count(distracted, "scoped_events"), count(distracted, "detected"),
            count(distracted, "alert_episodes"), count(distracted, "false_alarms")),
    }

    figure = plt.figure(figsize=(15.4, 12.6), facecolor="white")
    top = figure.add_gridspec(1, 2, left=0.10, right=0.97, top=0.885, bottom=0.565,
                              wspace=0.22)
    bottom = figure.add_gridspec(1, 3, left=0.10, right=0.97, top=0.455, bottom=0.135,
                                 wspace=0.38)
    figure.text(0.5, 0.955, "Hybrid - Frame and Event Level",
                ha="center", va="center", fontsize=19, fontweight="bold", color=INK)
    draw_matrix(figure.add_subplot(top[0]), state, STATE_CLASSES, STATE_CLASSES,
                "Frame level — Drowsiness state")
    draw_matrix(figure.add_subplot(top[1]), distraction,
                DISTRACTION_CLASSES, DISTRACTION_CLASSES,
                "Frame level — Distraction")
    # Every matrix: alert first.
    for column, (alarm, matrix) in enumerate(events.items()):
        draw_matrix(figure.add_subplot(bottom[column]), matrix[::-1, ::-1],
                    ("Alert\nperiod", f"{alarm}\nevent"), ("No alarm", "Alarm"),
                    f"Event level — {alarm}")

    figure.savefig(out_dir / "hybrid_confusion_matrices.png", dpi=220, facecolor="white",
                   bbox_inches="tight", pad_inches=0.25)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--arm", default=HYBRID_ARM, help="hybrid arm to report")
    args = parser.parse_args()

    drowsy = pooled_row(read_csv(args.eval_dir / "drowsiness_pooled.csv"), args.arm)
    distracted = pooled_row(read_csv(args.eval_dir / "distraction_pooled.csv"), args.arm)
    state, distraction = frame_matrices(args.eval_dir)
    check_matrices(state, distraction, drowsy, distracted)

    plt.rcParams["font.family"] = "DejaVu Sans"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_tables(read_csv(args.eval_dir / "drowsiness_per_fold.csv"),
                read_csv(args.eval_dir / "distraction_per_fold.csv"),
                drowsy, distracted, args.arm, args.out_dir)
    plot_matrices(state, distraction, drowsy, distracted, args.out_dir)
    print(f"Wrote hybrid_tables.png and hybrid_confusion_matrices.png -> {args.out_dir}")


if __name__ == "__main__":
    main()
