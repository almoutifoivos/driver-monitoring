"""Comprehensive DMD benchmark: deployed CNN vs fold-majority baseline.

Reads the saved out-of-fold predictions used by the final report and writes
``outputs/final_report/dmd_benchmark_full.{md,csv}``.

Sources:
* Drowsiness: ``results/drowsiness_realtime/records.csv``,
  primary protocol ``gated_ewma_raw_drowsy_z_yawning_f1_fpr05``.
* Distraction: ``results/predictions_face_aux.csv``,
  fixed 0.5 threshold on ``p_distracted_smooth``.
* Baseline: most frequent *training* class of each fold, applied to the
  outer-test rows.
"""

from __future__ import annotations

import csv
import json
import statistics as stats
from collections import defaultdict
from pathlib import Path

import numpy as np

from plot_final_report_bundle import (
    DISTRACTION_CLASSES,
    DISTRACTION_THRESHOLD,
    DROWSY_PROTOCOL,
    STATE_CLASSES,
    _fold_majorities,
)
from wfml_metrics import auroc, average_precision, cohen_kappa, multiclass_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
RESULTS = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
OUT_DIR = REPO_ROOT / "outputs" / "final_report"
STATE_INDEX = {name: index for index, name in enumerate(STATE_CLASSES)}
DIST_INDEX = {name: index for index, name in enumerate(DISTRACTION_CLASSES)}


def state_records():
    state_majority, _ = _fold_majorities()
    model, baseline = [], []
    with (RESULTS / "drowsiness_realtime" / "records.csv").open(
            newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["protocol"] != DROWSY_PROTOCOL:
                continue
            if row["state_true"] not in STATE_CLASSES:
                continue
            record = {
                "fold": int(row["fold"]),
                "driver": row["driver"],
                "truth": STATE_INDEX[row["state_true"]],
                "pred": STATE_INDEX[row["state_pred"]],
                "scores": {
                    "drowsy": (int(row["y_drowsy"]), float(row["p_drowsy"])),
                    "yawning": (int(row["y_yawning"]), float(row["p_yawning"])),
                },
            }
            model.append(record)
            baseline.append({**record, "pred": STATE_INDEX[state_majority[record["fold"]]],
                             "scores": {}})
    return model, baseline


def distraction_records():
    _, distraction_majority = _fold_majorities()
    model, baseline = [], []
    with (RESULTS / "predictions_face_aux.csv").open(
            newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["task"] != "distraction" or row["m_distracted"] != "1":
                continue
            fold = int(row["fold"])
            truth = int(row["y_distracted"])
            score = float(row["p_distracted_smooth"])
            model.append({
                "fold": fold,
                "driver": row["driver"],
                "truth": truth,
                "pred": int(score >= DISTRACTION_THRESHOLD),
                "scores": {"distracted": (truth, score)},
            })
            baseline.append({
                "fold": fold,
                "driver": row["driver"],
                "truth": truth,
                "pred": distraction_majority[fold],
                "scores": {},
            })
    return model, baseline


def multiclass_mcc(matrix: np.ndarray) -> float:
    total = matrix.sum()
    if total == 0:
        return float("nan")
    true = matrix.sum(axis=1)
    pred = matrix.sum(axis=0)
    correct = float(np.trace(matrix))
    denominator = np.sqrt(
        (total ** 2 - float(np.sum(pred ** 2)))
        * (total ** 2 - float(np.sum(true ** 2)))
    )
    if denominator == 0:
        return 0.0
    return float((correct * total - float(np.sum(pred * true))) / denominator)


def bundle(records, classes, label_names):
    truth = [record["truth"] for record in records]
    prediction = [record["pred"] for record in records]
    report = multiclass_report(truth, prediction, classes)
    matrix = np.asarray(report["confusion_matrix"], dtype=np.int64)
    total = int(matrix.sum())
    result = {
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro_f1"]),
        "balanced_accuracy": float(np.mean([row["recall"] for row in report["per_class"]])),
        "cohen_kappa": cohen_kappa(truth, prediction, len(classes)),
        "mcc": multiclass_mcc(matrix),
        "support": total,
    }
    for row in report["per_class"]:
        name = row["class"]
        result[f"{name}_precision"] = float(row["precision"])
        result[f"{name}_recall"] = float(row["recall"])
        result[f"{name}_f1"] = float(row["f1"])
        support = int(matrix[classes.index(name), :].sum())
        fp = int(matrix[:, classes.index(name)].sum()) - int(
            matrix[classes.index(name), classes.index(name)])
        result[f"{name}_fpr"] = float(fp / max(total - support, 1))
    if "alert" in classes:
        alert = classes.index("alert")
        alert_total = int(matrix[alert, :].sum())
        result["fpr_any"] = float(
            (alert_total - int(matrix[alert, alert])) / max(alert_total, 1))
    for label in label_names:
        pairs = [record["scores"][label] for record in records if label in record["scores"]]
        if pairs:
            y = [int(pair[0]) for pair in pairs]
            score = [float(pair[1]) for pair in pairs]
            result[f"{label}_auc"] = auroc(y, score)
            result[f"{label}_ap"] = average_precision(y, score)
        else:
            positives = [record["truth"] for record in records
                         if record["truth"] == classes.index(label)]
            result[f"{label}_auc"] = 0.5
            result[f"{label}_ap"] = len(positives) / max(len(records), 1)
    if len(label_names) > 1:
        result["macro_auc"] = float(np.mean([result[f"{label}_auc"] for label in label_names]))
    return result


def aggregate(records, classes, label_names, group_key):
    groups = sorted({record[group_key] for record in records})
    per_group = [bundle([r for r in records if r[group_key] == group], classes, label_names)
                 for group in groups]
    result = {"groups": len(groups)}
    for key in per_group[0]:
        if key in ("support", "groups"):
            continue
        values = [float(row[key]) for row in per_group if np.isfinite(row[key])]
        result[key] = (stats.mean(values), stats.stdev(values) if len(values) > 1 else 0.0)
    return result


def pooled(records, classes, label_names):
    result = bundle(records, classes, label_names)
    return {key: (float(value), 0.0) if isinstance(value, (int, float)) else value
            for key, value in result.items()}


def fmt(pair, decimals=3):
    if pair is None:
        return "—"
    mean, sd = pair
    if not np.isfinite(mean):
        return "—"
    return f"{mean:.{decimals}f} ± {sd:.{decimals}f}"


def add_rows(rows, task, metric, model, baseline):
    rows.append({
        "task": task,
        "metric": metric,
        "cnn_mean": model[0],
        "cnn_sd": model[1],
        "baseline_mean": baseline[0],
        "baseline_sd": baseline[1],
    })


def main() -> None:
    state_model, state_base = state_records()
    dist_model, dist_base = distraction_records()

    state_labels = ["drowsy", "yawning"]
    dist_labels = ["distracted"]

    scopes = {}
    for name, key in (("per_fold", "fold"), ("per_driver", "driver")):
        scopes[name] = {
            "state_model": aggregate(state_model, STATE_CLASSES, state_labels, key),
            "state_base": aggregate(state_base, STATE_CLASSES, state_labels, key),
            "dist_model": aggregate(dist_model, DISTRACTION_CLASSES, dist_labels, key),
            "dist_base": aggregate(dist_base, DISTRACTION_CLASSES, dist_labels, key),
        }
    scopes["pooled"] = {
        "state_model": pooled(state_model, STATE_CLASSES, state_labels),
        "state_base": pooled(state_base, STATE_CLASSES, state_labels),
        "dist_model": pooled(dist_model, DISTRACTION_CLASSES, dist_labels),
        "dist_base": pooled(dist_base, DISTRACTION_CLASSES, dist_labels),
    }

    state_metrics = [
        ("Accuracy", "accuracy"),
        ("Macro-F1", "macro_f1"),
        ("Balanced accuracy", "balanced_accuracy"),
        ("Cohen kappa", "cohen_kappa"),
        ("MCC", "mcc"),
        ("Drowsy F1", "drowsy_f1"),
        ("Drowsy precision", "drowsy_precision"),
        ("Drowsy recall", "drowsy_recall"),
        ("Drowsy FPR", "drowsy_fpr"),
        ("Yawn F1", "yawning_f1"),
        ("Yawn precision", "yawning_precision"),
        ("Yawn recall", "yawning_recall"),
        ("Yawn FPR", "yawning_fpr"),
        ("Alert F1", "alert_f1"),
        ("Alert precision", "alert_precision"),
        ("Alert recall", "alert_recall"),
        ("FPR (any non-alert)", "fpr_any"),
        ("Drowsy AUC", "drowsy_auc"),
        ("Yawn AUC", "yawning_auc"),
        ("Macro AUC (drowsy/yawn)", "macro_auc"),
        ("Drowsy AP", "drowsy_ap"),
        ("Yawn AP", "yawning_ap"),
    ]
    dist_metrics = [
        ("Accuracy", "accuracy"),
        ("Macro-F1", "macro_f1"),
        ("Balanced accuracy", "balanced_accuracy"),
        ("Cohen kappa", "cohen_kappa"),
        ("MCC", "mcc"),
        ("Alert F1", "alert_f1"),
        ("Alert precision", "alert_precision"),
        ("Alert recall", "alert_recall"),
        ("Distracted F1", "distracted_f1"),
        ("Distracted precision", "distracted_precision"),
        ("Distracted recall", "distracted_recall"),
        ("FPR", "distracted_fpr"),
        ("AUC", "distracted_auc"),
        ("AP", "distracted_ap"),
    ]

    rows = []
    for scope in ("per_fold", "per_driver", "pooled"):
        for label, key in state_metrics:
            add_rows(rows, f"state/{scope}", label,
                     scopes[scope]["state_model"].get(key, (float("nan"), 0.0)),
                     scopes[scope]["state_base"].get(key, (float("nan"), 0.0)))
        for label, key in dist_metrics:
            add_rows(rows, f"distraction/{scope}", label,
                     scopes[scope]["dist_model"].get(key, (float("nan"), 0.0)),
                     scopes[scope]["dist_base"].get(key, (float("nan"), 0.0)))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "dmd_benchmark_full.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def table(scope, metrics, task):
        lines = [
            f"### {task} — {scope}",
            "",
            "| Metric | CNN | Majority baseline |",
            "|---|---:|---:|",
        ]
        prefix = "state" if task.startswith("Drowsiness") else "dist"
        for label, key in metrics:
            model = scopes[scope][f"{prefix}_model"].get(key, (float("nan"), 0.0))
            base = scopes[scope][f"{prefix}_base"].get(key, (float("nan"), 0.0))
            if scope == "pooled":
                lines.append(f"| {label} | {model[0]:.3f} | {base[0]:.3f} |")
            else:
                lines.append(f"| {label} | {fmt(model)} | {fmt(base)} |")
        lines.append("")
        return lines

    def matrix_lines(label, matrix, classes):
        lines = [f"**{label}**", "",
                 "| true \\ pred | " + " | ".join(classes) + " |",
                 "|---|" + "---:|" * len(classes)]
        for index, name in enumerate(classes):
            lines.append("| " + name + " | " + " | ".join(
                str(int(value)) for value in matrix[index]) + " |")
        lines.append("")
        return lines

    event_path = RESULTS / "drowsiness_realtime" / "events.json"
    events = json.loads(event_path.read_text(encoding="utf-8"))[DROWSY_PROTOCOL]
    latency_path = RESULTS / "latency.json"
    latency = json.loads(latency_path.read_text(encoding="utf-8"))
    realtime_path = RESULTS / "realtime.json"
    realtime = json.loads(realtime_path.read_text(encoding="utf-8"))

    lines = [
        "# DMD benchmark: deployed CNN vs majority baseline",
        "",
        "Driver-disjoint 5-fold cross-validation. Values are mean ± sample SD.",
        "The majority baseline predicts the most frequent training class of each fold",
        "(alert for state, distracted for distraction).",
        "",
        "## Per-fold mean ± SD (n = 5)",
        "",
    ]
    lines += table("per_fold", state_metrics, "Drowsiness (3-class)")
    lines += table("per_fold", dist_metrics, "Distraction (binary)")
    lines += [
        "## Pooled out-of-fold",
        "",
    ]
    lines += table("pooled", state_metrics, "Drowsiness (3-class)")
    lines += table("pooled", dist_metrics, "Distraction (binary)")
    lines += [
        "## Per-driver mean ± SD",
        "",
    ]
    lines += table("per_driver", state_metrics, "Drowsiness (3-class)")
    lines += table("per_driver", dist_metrics, "Distraction (binary)")

    # The aggregate dict drops the confusion matrix; rebuild pooled matrices.
    state_cm = np.asarray(multiclass_report(
        [r["truth"] for r in state_model], [r["pred"] for r in state_model],
        STATE_CLASSES)["confusion_matrix"], dtype=np.int64)
    state_bcm = np.asarray(multiclass_report(
        [r["truth"] for r in state_base], [r["pred"] for r in state_base],
        STATE_CLASSES)["confusion_matrix"], dtype=np.int64)
    dist_cm = np.asarray(multiclass_report(
        [r["truth"] for r in dist_model], [r["pred"] for r in dist_model],
        DISTRACTION_CLASSES)["confusion_matrix"], dtype=np.int64)
    dist_bcm = np.asarray(multiclass_report(
        [r["truth"] for r in dist_base], [r["pred"] for r in dist_base],
        DISTRACTION_CLASSES)["confusion_matrix"], dtype=np.int64)

    lines += ["## Pooled confusion matrices", ""]
    lines += matrix_lines("Drowsiness — CNN", state_cm, STATE_CLASSES)
    lines += matrix_lines("Drowsiness — majority baseline", state_bcm, STATE_CLASSES)
    lines += matrix_lines("Distraction — CNN", dist_cm, DISTRACTION_CLASSES)
    lines += matrix_lines("Distraction — majority baseline", dist_bcm, DISTRACTION_CLASSES)

    lines += [
        "## Event level (primary drowsiness protocol)",
        "",
        "| event | total | detected | detected rate | median lag (s) | median recovery (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in ("drowsy", "yawning"):
        entry = events[label]
        lines.append(
            f"| {label} | {entry['events']} | {entry['detected']} | "
            f"{entry['detected_rate']:.3f} | {entry['median_lag']:.3f} | "
            f"{entry['median_recovery']:.3f} |"
        )
    lines += [
        "",
        "The majority baseline never predicts drowsy or yawning, so its event",
        "detection rate is 0.",
        "",
        "## Latency / throughput (CPU, measured)",
        "",
        "| path | stride | p50 (ms) | p95 (ms) | processed FPS | real-time factor |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, label in (("wfml", "WF-ML whole-frame"), ("v2", "V2 multi-crop")):
        for stride in ("stride1", "stride3"):
            entry = latency[name][stride]
            lines.append(
                f"| {label} | {stride.replace('stride', '')} | "
                f"{entry['total_ms_p50']:.1f} | {entry['total_ms_p95']:.1f} | "
                f"{entry['processed_fps']:.1f} | {entry['video_fps'] / 30.0:.2f}x |"
            )
    lines += [
        "",
        "Hardware: AMD Ryzen 5 5600 (6C/12T), 32 GB, CPU-only, 6 PyTorch threads.",
        "The distraction face-crop head was not separately latency-benchmarked.",
        "",
        "### End-to-end video decode + model",
        "",
        "| path | p50 (ms) | p95 (ms) | achieved FPS | within 30 fps budget |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, label in (("whole_frame", "WF-ML whole-frame"), ("multi_crop", "V2 multi-crop")):
        entry = realtime["results"][name]
        lines.append(
            f"| {label} | {entry['total']['p50_ms']:.1f} | "
            f"{entry['total']['p95_ms']:.1f} | {entry['achieved_fps']:.1f} | "
            f"{'yes' if entry['p95_within_budget'] else 'no'} |"
        )
    lines += [
        "",
        "**Sampling-rate note.** The DMS samples at 3 fps, so the per-sample",
        "budget is 333 ms. Both paths have roughly 8-10x headroom at that rate.",
        "If the requirement is every source frame at 30 fps, V2 is marginal on",
        "this CPU: its end-to-end p50 is about 34 ms against a 33.6 ms budget.",
        "",
        "## Files",
        "",
        "- `dmd_benchmark_full.csv` - long-format values for all scopes",
        "- `dmd_benchmark_full.md` - this report",
    ]

    (OUT_DIR / "dmd_benchmark_full.md").write_text(
        "\n".join(lines).replace("±", "+/-").replace("—", "-") + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUT_DIR / 'dmd_benchmark_full.md'}")
    print(f"Wrote {csv_path}")
    print("\nPer-fold headline:")
    for label, key in (("state accuracy", "accuracy"), ("state macro-F1", "macro_f1"),
                       ("distraction accuracy", "accuracy"), ("distraction macro-F1", "macro_f1")):
        task = "state_model" if label.startswith("state") else "dist_model"
        base = task.replace("model", "base")
        print(f"  {label:24s} CNN {fmt(scopes['per_fold'][task][key])}  "
              f"baseline {fmt(scopes['per_fold'][base][key])}")


if __name__ == "__main__":
    main()
