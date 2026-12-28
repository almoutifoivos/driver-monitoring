"""Final-report PNGs for the rule-based system.

The drowsiness branch reads the frozen per-fold rule experts and causal
decoders from
``deep-learning-model/experiments/rule_based_cv/rule_features/selected_config.json``
and evaluates them once on the outer-test folds (no refitting).  The
distraction rule branch is the deterministic threshold rule
``rule_head_pose_perfold`` (head pose only) from
``src/rule_head_pose.py``, with per-fold thresholds selected on non-test
drivers; its frozen outer predictions are read from
``deep-learning-model/outputs/rule_based_cv/distraction/head_pose_predictions.csv``.

Writes four PNGs to ``outputs/final_report/offline/`` (PNG-only):
* ``rule_based_frame_level_numbers.png``
* ``rule_based_event_level_numbers.png``
* ``rule_based_frame_level_matrix.png``
* ``rule_based_event_level_matrix.png``

Run from the repository root with the rule-based environment::

    .\\venv\\Scripts\\python.exe src\\plot_rule_based_final_report.py
"""

from __future__ import annotations

import csv
import json
import math
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

THESIS_ROOT = Path(__file__).resolve().parents[1]
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
for _path in (str(THESIS_ROOT / "src"), str(THESIS_ROOT)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import rgh_common as common  # noqa: E402
import rgh_select as rs  # noqa: E402
import rule_cv as rc  # noqa: E402
from hybrid import apply_decoder_offline  # noqa: E402
from hybrid.alarm import state_event_masks  # noqa: E402

SELECTED_CONFIG = (
    DEEP_ROOT / "experiments" / "rule_based_cv" / "rule_features"
    / "selected_config.json"
)
OUT_DIR = THESIS_ROOT / "outputs" / "final_report" / "offline"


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
DATA_DUMP = (
    DEEP_ROOT / "experiments" / "rule_based_cv" / "rule_features"
    / "final_report_data.json"
)
DISTRACTION_RULE_MODEL = "rule_head_pose_perfold"
DISTRACTION_PREDICTIONS = (
    DEEP_ROOT / "outputs" / "rule_based_cv" / "distraction"
    / "head_pose_predictions.csv"
)
STATE_CLASSES = ("alert", "drowsy", "yawning")
DISTRACTION_CLASSES = ("alert", "distracted")
ACCENT = "#2f4b7c"


def _subset_rule_matrix(data: rs.HeadData, model: dict) -> np.ndarray:
    lookup = {name: index for index, name in enumerate(data.rule_names)}
    cols = [lookup[name] for name in model["features"]]
    return data.rule_values[:, cols]


def _apply_rule(data: rs.HeadData, model: dict) -> np.ndarray:
    X = _subset_rule_matrix(data, model)
    p = common.apply_rule_expert_numpy(model, X)
    return np.where(data.rule_valid, p, 0.0)


def _runs(values) -> list[tuple[int, int]]:
    return rc.runs(values)


def collect_distraction_predictions() -> list[dict]:
    """Read the frozen outer predictions of the distraction threshold rule."""
    if not DISTRACTION_PREDICTIONS.is_file():
        raise SystemExit(
            f"missing distraction rule predictions: {DISTRACTION_PREDICTIONS}"
        )
    folds: dict[int, dict] = {}
    with DISTRACTION_PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            if (
                record.get("mode") != "native"
                or record.get("model") != DISTRACTION_RULE_MODEL
            ):
                continue
            fold = int(record["fold"])
            entry = folds.setdefault(
                fold, {"fold": fold, "rows": [], "preds": []}
            )
            entry["rows"].append({
                "driver": record["driver"],
                "session": record["session"],
                "frame_index": int(record["frame_index"]),
                "timestamp": record["timestamp"],
                "y_distracted": int(record["y_distracted"]),
            })
            entry["preds"].append(int(record["state_pred"]))
    if not folds:
        raise SystemExit(
            f"no outer rows for {DISTRACTION_RULE_MODEL} in {DISTRACTION_PREDICTIONS}"
        )
    output = []
    for fold in sorted(folds):
        entry = folds[fold]
        entry["preds"] = np.asarray(entry["preds"], dtype=np.int64)
        output.append(entry)
    return output


def collect_outer_predictions(config: dict) -> dict:
    manifest = common.load_manifest()
    aux = common.load_aux()
    folds = json.loads(common.FOLDS_PATH.read_text(encoding="utf-8"))
    drowsy_folds: list[dict] = []
    distraction_folds: list[dict] = collect_distraction_predictions()

    for fold in range(1, 6):
        state_heads = rs.load_state_fold_heads(
            manifest, fold, folds, None, keep_splits=(2,)
        )
        drowsy_data = state_heads["drowsy"]
        yawn_data = state_heads["yawning"]
        state_doc = config["drowsiness"]["folds"][str(fold)]
        drowsy_params = state_doc["drowsy"]["decoder"]
        yawn_params = state_doc["yawning"]["decoder"]
        p_drowsy = _apply_rule(drowsy_data, state_doc["drowsy"]["rule_expert"])
        p_yawn = _apply_rule(yawn_data, state_doc["yawning"]["rule_expert"])
        drowsy_alarms = apply_decoder_offline(
            p_drowsy, drowsy_data.sessions,
            drowsy_data.frame_indices.tolist(), drowsy_params,
        )
        yawn_alarms = apply_decoder_offline(
            p_yawn, yawn_data.sessions,
            yawn_data.frame_indices.tolist(), yawn_params,
        )
        rows, states = [], []
        for row, d_alarm, y_alarm in zip(
            drowsy_data.rows, drowsy_alarms, yawn_alarms
        ):
            truth = common.true_state(row)
            if not truth:
                continue
            state = "yawning" if y_alarm else ("drowsy" if d_alarm else "alert")
            rows.append(row)
            states.append(state)
        drowsy_folds.append({
            "fold": fold, "rows": rows, "states": states,
        })

    return {
        "drowsiness": drowsy_folds,
        "distraction": distraction_folds,
        "aux": aux,
    }


def _state_metrics(rows: list[dict], states: list[str]) -> dict:
    return common.drowsiness_frame_event_metrics(rows, states)


def _dist_frame_metrics(rows: list[dict], preds: np.ndarray, aux: dict) -> dict:
    y, p = [], []
    for row, pred in zip(rows, preds):
        key = (row["session"], int(row["frame_index"]))
        entry = aux[key]
        if not entry["m_scorable"]:
            continue
        y.append(int(row["y_distracted"]))
        p.append(int(pred))
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=int)
    tp = int(((y == 1) & (p == 1)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    alert_precision = tn / (tn + fn) if tn + fn else 0.0
    alert_recall = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    alert_f1 = (2 * alert_precision * alert_recall / (alert_precision + alert_recall)
                if alert_precision + alert_recall else 0.0)
    return {
        "accuracy": (tp + tn) / max(len(y), 1),
        "macro_f1": (f1 + alert_f1) / 2.0,
        "precision": precision,
        "recall": recall,
        "fpr": fp / max(fp + tn, 1),
    }


def _dist_metrics(rows: list[dict], preds: np.ndarray, aux: dict) -> dict:
    return common.distraction_metrics_from_arrays(rows, preds, aux)


def _mean_sd(values: list[float]) -> tuple[float, float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return float("nan"), float("nan")
    if len(clean) == 1:
        return clean[0], 0.0
    return stats.mean(clean), stats.stdev(clean)


def _fmt(v: float, digits: int = 3) -> str:
    return "-" if not math.isfinite(float(v)) else f"{float(v):.{digits}f}"


def _fmt_ms(pair: tuple[float, float], digits: int = 3) -> str:
    return f"{pair[0]:.{digits}f} ± {pair[1]:.{digits}f}"


def drowsy_detection_matrix(rows_states_by_fold: list[dict]) -> np.ndarray:
    matrix = np.zeros((3, 3), dtype=np.int64)
    min_seconds = rc.EVENT_MIN_EVENT_SECONDS
    for fold in rows_states_by_fold:
        grouped_rows: dict[str, list[tuple[dict, str]]] = defaultdict(list)
        for row, state in zip(fold["rows"], fold["states"]):
            grouped_rows[str(row["session"])].append((row, state))
        for pairs in grouped_rows.values():
            pairs.sort(key=lambda item: int(item[0]["frame_index"]))
            rows = [item[0] for item in pairs]
            states = [item[1] for item in pairs]
            times = np.asarray([float(row["timestamp"]) for row in rows])
            gt_drowsy = np.asarray([
                bool(row["y_drowsy"]) and int(row["m_drowsy"]) == 1
                for row in rows
            ], dtype=bool)
            gt_yawn = np.asarray([
                bool(row["y_yawning"]) and int(row["m_yawning_loose"]) == 1
                for row in rows
            ], dtype=bool)
            masks = state_event_masks(states)
            pred_drowsy = np.asarray(masks["drowsy"], dtype=bool)
            pred_yawn = np.asarray(masks["yawning"], dtype=bool)
            for start, end in _runs(gt_drowsy):
                if times[end] - times[start] < min_seconds:
                    continue
                if pred_drowsy[start:end + 1].any():
                    matrix[0, 0] += 1
                elif pred_yawn[start:end + 1].any():
                    matrix[0, 1] += 1
                else:
                    matrix[0, 2] += 1
            for start, end in _runs(gt_yawn):
                if times[end] - times[start] < min_seconds:
                    continue
                if pred_yawn[start:end + 1].any():
                    matrix[1, 1] += 1
                elif pred_drowsy[start:end + 1].any():
                    matrix[1, 0] += 1
                else:
                    matrix[1, 2] += 1
            alert = ~(gt_drowsy | gt_yawn)
            for start, end in _runs(alert):
                duration = times[end] - times[start] if end > start else 0.0
                if duration < min_seconds:
                    continue
                if pred_drowsy[start:end + 1].any():
                    matrix[2, 0] += 1
                elif pred_yawn[start:end + 1].any():
                    matrix[2, 1] += 1
                else:
                    matrix[2, 2] += 1
    return matrix


def frame_confusion_state(rows_states: list[dict]) -> np.ndarray:
    index = {name: i for i, name in enumerate(STATE_CLASSES)}
    matrix = np.zeros((3, 3), dtype=np.int64)
    for fold in rows_states:
        for row, state in zip(fold["rows"], fold["states"]):
            matrix[index[common.true_state(row)], index[state]] += 1
    return matrix


def frame_confusion_distraction(
    dist_folds: list[dict], aux: dict
) -> np.ndarray:
    matrix = np.zeros((2, 2), dtype=np.int64)
    for fold in dist_folds:
        for row, pred in zip(fold["rows"], fold["preds"]):
            entry = aux[(row["session"], int(row["frame_index"]))]
            if not entry["m_scorable"]:
                continue
            matrix[int(row["y_distracted"]), int(pred)] += 1
    return matrix


def draw_matrix(axis, matrix: np.ndarray, row_labels, col_labels, title):
    """Hybrid-report style: row-normalised percentage with count underneath."""
    totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix.astype(float), totals, out=np.zeros_like(matrix, dtype=float),
        where=totals > 0,
    )
    axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(col_labels)))
    axis.set_yticks(range(len(row_labels)))
    axis.set_xticklabels(col_labels, fontsize=9.0)
    axis.set_yticklabels(row_labels, fontsize=9.0)
    axis.set_xlabel("Predicted", fontsize=9.5)
    axis.set_ylabel("True", fontsize=9.5)
    axis.set_title(title, fontsize=11.0, fontweight="bold", pad=10)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if normalized[i, j] > 0.55 else "black"
            axis.text(
                j, i,
                f"{100.0 * normalized[i, j]:.1f}%",
                ha="center", va="center", fontsize=10.5,
                fontweight="bold", color=color,
            )
    for spine in axis.spines.values():
        spine.set_visible(False)


def _style_table(table, header_rows=1, fontsize=9.2):
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#cfcfcf")
        cell.set_linewidth(0.5)
        if row < header_rows:
            cell.set_facecolor(ACCENT)
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#f5f8fc" if row % 2 else "#e8f0f8")
            if col == 0:
                cell.set_text_props(ha="left", fontweight="bold")


def plot_frame_numbers(data: dict) -> None:
    baselines = majority_baselines()
    drowsy = data["drowsiness"]
    dist = data["distraction"]
    body = [
        ["Drowsiness — EAR/MAR system",
         _fmt_ms(drowsy["fold_ms"]["accuracy"]),
         _fmt_ms(drowsy["fold_ms"]["macro_f1"]),
         _fmt_ms(drowsy["fold_ms"]["fpr_any"])],
        baselines["drowsiness"],
        ["Distraction — EAR/MAR system",
         _fmt_ms(dist["fold_ms"]["accuracy"]),
         _fmt_ms(dist["fold_ms"]["macro_f1"]),
         _fmt_ms(dist["fold_ms"]["fpr"])],
        baselines["distraction"],
    ]
    header = ["Model", "Accuracy", "Macro-F1", "FPR"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    figure, axis = plt.subplots(figsize=(12.4, 4.4), facecolor="white")
    axis.set_axis_off()
    table = axis.table(
        cellText=body, colLabels=header, cellLoc="center",
        colWidths=[0.49, 0.17, 0.17, 0.17],
        bbox=[0.01, 0.04, 0.98, 0.90],
    )
    _style_table(table, fontsize=10.4)
    for row in range(1, len(body) + 1):
        baseline = body[row - 1][0].startswith("Majority baseline")
        for col in range(4):
            cell = table[row, col]
            cell.set_facecolor("white")
            if col == 0:
                cell.set_text_props(ha="left",
                                    fontweight="normal" if baseline else "bold",
                                    style="italic" if baseline else "normal")
    axis.set_title("EAR/MAR system - Frame Level", fontsize=15, fontweight="bold",
                   color="#1f2d3d", pad=6)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        OUT_DIR / "rule_based_frame_level_numbers.png",
        dpi=220, bbox_inches="tight", facecolor="white",
    )
    plt.close(figure)


def plot_event_numbers(data: dict) -> None:
    drowsy = data["drowsiness"]
    dist = data["distraction"]
    dm = drowsy["fold_ms"]
    pm = dist["fold_ms"]
    body = [
        ["Drowsy — EAR/MAR system",
         _fmt_ms(dm["event_drowsy_recall"]),
         _fmt_ms(dm["event_drowsy_within_1s_rate"]),
         _fmt_ms(dm["event_drowsy_false_alarm_rate"])],
        ["Yawning — EAR/MAR system",
         _fmt_ms(dm["event_yawning_recall"]),
         _fmt_ms(dm["event_yawning_within_1s_rate"]),
         _fmt_ms(dm["event_yawning_false_alarm_rate"])],
        ["Distracted — EAR/MAR system",
         _fmt_ms(pm["event_recall"]),
         _fmt_ms(pm["event_within_1s"]),
         _fmt_ms(pm["event_false_alarm_rate"])],
    ]
    header = [
        "Event", "Event recall\n(mean ± SD)",
        "Within 1 s\n(mean ± SD)", "Alert periods with a\nfalse alarm (mean ± SD)",
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    figure, axis = plt.subplots(figsize=(12.2, 3.6), facecolor="white")
    axis.set_axis_off()
    table = axis.table(
        cellText=body, colLabels=header, cellLoc="center",
        colWidths=[0.34, 0.20, 0.20, 0.26],
        bbox=[0.01, 0.04, 0.98, 0.90],
    )
    _style_table(table, fontsize=10.2)
    for row in range(1, 4):
        for col in range(4):
            cell = table[row, col]
            cell.set_facecolor("#eef4fa" if row % 2 == 0 else "white")
            if col == 0:
                cell.set_text_props(ha="left", fontweight="bold")
    axis.set_title("EAR/MAR system - Event Level", fontsize=15, fontweight="bold",
                   color="#1f2d3d", pad=6)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        OUT_DIR / "rule_based_event_level_numbers.png",
        dpi=220, bbox_inches="tight", facecolor="white",
    )
    plt.close(figure)


def plot_frame_matrix(data: dict) -> None:
    state_matrix = np.asarray(data["drowsiness"]["frame_matrix"], dtype=np.int64)
    dist_matrix = np.asarray(data["distraction"]["frame_matrix"], dtype=np.int64)
    figure, axes = plt.subplots(1, 2, figsize=(11.6, 5.0),
                               gridspec_kw={"width_ratios": [1.15, 1.0]})
    draw_matrix(axes[0], state_matrix, STATE_CLASSES, STATE_CLASSES,
                "Drowsiness state")
    draw_matrix(axes[1], dist_matrix, DISTRACTION_CLASSES, DISTRACTION_CLASSES,
                "Distraction")
    figure.suptitle(
        "EAR/MAR system - Frame Level",
        fontsize=15.5, fontweight="bold", y=1.02,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        OUT_DIR / "rule_based_frame_level_matrix.png",
        dpi=220, bbox_inches="tight", facecolor="white",
    )
    plt.close(figure)


def plot_event_matrix(data: dict) -> None:
    # One matrix per alarm, alert first, as in the CNN and hybrid figures.
    drowsy, dist = data["drowsiness"]["pooled"], data["distraction"]["pooled"]
    counts = {
        "Drowsy": (drowsy["event_drowsy_events"], drowsy["event_drowsy_detected"],
                   drowsy["event_alert_episodes"], drowsy["event_false_alarms_drowsy"]),
        "Yawning": (drowsy["event_yawning_events"], drowsy["event_yawning_detected"],
                    drowsy["event_alert_episodes"], drowsy["event_false_alarms_yawning"]),
        "Distracted": (dist["scoped_events"], dist["detected"],
                       dist["alert_episodes"], dist["false_alarms"]),
    }
    figure, axes = plt.subplots(1, 3, figsize=(15.0, 5.0))
    for axis, (alarm, (events, detected, episodes, false)) in zip(axes, counts.items()):
        matrix = np.asarray([[episodes - false, false], [events - detected, detected]],
                            dtype=np.int64)
        draw_matrix(axis, matrix, ["Alert\nperiod", f"{alarm}\nevent"],
                    ["No alarm", "Alarm"], alarm)
    figure.suptitle(
        "EAR/MAR system - Event Level",
        fontsize=15.5, fontweight="bold", y=1.02,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        OUT_DIR / "rule_based_event_level_matrix.png",
        dpi=220, bbox_inches="tight", facecolor="white",
    )
    plt.close(figure)


def build_data(config: dict) -> dict:
    raw = collect_outer_predictions(config)
    aux = raw["aux"]

    drowsy_rows = [row for fold in raw["drowsiness"] for row in fold["rows"]]
    drowsy_states = [state for fold in raw["drowsiness"] for state in fold["states"]]
    d_pooled = _state_metrics(drowsy_rows, drowsy_states)
    d_folds = [_state_metrics(fold["rows"], fold["states"])
               for fold in raw["drowsiness"]]
    d_keys = (
        "accuracy", "macro_f1", "drowsy_f1", "drowsy_precision", "drowsy_recall",
        "drowsy_fpr", "yawning_f1", "yawning_precision", "yawning_recall",
        "fpr_any", "event_drowsy_events", "event_drowsy_detected",
        "event_drowsy_recall", "event_drowsy_within_1s_rate",
        "event_yawning_events", "event_yawning_detected",
        "event_yawning_recall", "event_yawning_within_1s_rate",
        "event_alert_episodes", "event_false_alarms_drowsy",
        "event_false_alarms_yawning", "event_false_alarms_any",
        "event_drowsy_false_alarm_rate", "event_yawning_false_alarm_rate",
        "event_false_alarm_rate", "event_false_alarms_per_min",
    )
    d_fold_ms = {
        key: _mean_sd([float(m[key]) for m in d_folds])
        for key in d_keys if key in d_pooled
    }

    dist_rows = [row for fold in raw["distraction"] for row in fold["rows"]]
    dist_preds = np.concatenate([fold["preds"] for fold in raw["distraction"]])
    p_pooled = _dist_metrics(dist_rows, dist_preds, aux)
    p_folds = [
        _dist_metrics(fold["rows"], fold["preds"], aux)
        for fold in raw["distraction"]
    ]
    p_frame_folds = [
        _dist_frame_metrics(fold["rows"], fold["preds"], aux)
        for fold in raw["distraction"]
    ]
    # Use frame metric definitions per fold for frame mean/SD; event metrics per fold
    # for event mean/SD.
    p_fold_ms = {}
    for key in ("accuracy", "macro_f1", "precision", "recall", "fpr"):
        p_fold_ms[key] = _mean_sd([m[key] for m in p_frame_folds])
    for key in (
        "event_recall", "event_within_1s", "event_coverage_50",
        "event_false_alarm_rate", "event_false_alarms_per_min",
    ):
        p_fold_ms[key] = _mean_sd([m[key] for m in p_folds])

    d_event_matrix = drowsy_detection_matrix(raw["drowsiness"])
    d_frame_matrix = frame_confusion_state(raw["drowsiness"])
    p_frame_matrix = frame_confusion_distraction(raw["distraction"], aux)
    p_event_matrix = np.asarray([
        [int(p_pooled["detected"]), int(p_pooled["scoped_events"]) - int(p_pooled["detected"])],
        [int(p_pooled["false_alarms"]), int(p_pooled["alert_episodes"]) - int(p_pooled["false_alarms"])],
    ], dtype=np.int64)

    return {
        "drowsiness": {
            "pooled": {k: float(d_pooled[k]) for k in d_keys if k in d_pooled},
            "fold_ms": {k: [float(v) for v in pair] for k, pair in d_fold_ms.items()},
            "frame_matrix": d_frame_matrix.tolist(),
            "event_matrix": d_event_matrix.tolist(),
        },
        "distraction": {
            "pooled": {
                key: float(p_pooled[key]) for key in (
                    "accuracy", "macro_f1", "precision", "recall", "fpr",
                    "scoped_events", "detected", "event_recall",
                    "event_within_1s", "event_coverage_50", "alert_episodes",
                    "false_alarms", "event_false_alarm_rate",
                    "event_false_alarms_per_min",
                ) if key in p_pooled
            },
            "fold_ms": {k: [float(v) for v in pair] for k, pair in p_fold_ms.items()},
            "frame_matrix": p_frame_matrix.tolist(),
            "event_matrix": p_event_matrix.tolist(),
        },
        "methods": {
            "drowsiness": config["drowsiness"]["method"],
            "distraction": DISTRACTION_RULE_MODEL,
            "distraction_objective": "head_pose_threshold",
        },
    }


def main() -> None:
    config = json.loads(SELECTED_CONFIG.read_text(encoding="utf-8"))
    data = build_data(config)
    DATA_DUMP.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("Frame drowsiness:", {k: round(v, 4) for k, v in data["drowsiness"]["pooled"].items() if k in ("accuracy", "macro_f1", "fpr_any")})
    print("Frame distraction:", {k: round(v, 4) for k, v in data["distraction"]["pooled"].items() if k in ("accuracy", "macro_f1", "precision", "recall", "fpr")})
    print("Event drowsiness:", {k: round(v, 4) for k, v in data["drowsiness"]["pooled"].items() if k.startswith("event_")})
    print("Event distraction:", {k: round(v, 4) for k, v in data["distraction"]["pooled"].items() if k.startswith("event_")})
    print("Drowsiness frame matrix:\n", np.asarray(data["drowsiness"]["frame_matrix"]))
    print("Distraction frame matrix:\n", np.asarray(data["distraction"]["frame_matrix"]))
    print("Drowsiness event matrix:\n", np.asarray(data["drowsiness"]["event_matrix"]))
    print("Distraction event matrix:\n", np.asarray(data["distraction"]["event_matrix"]))
    plot_frame_numbers(data)
    plot_event_numbers(data)
    plot_frame_matrix(data)
    plot_event_matrix(data)
    print(f"Wrote PNGs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
