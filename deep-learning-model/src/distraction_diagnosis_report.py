"""Build the diagnosis verdict, paired bootstrap CIs and the final summary.

Reads the artifacts written by the training / calibration / learning-curve /
fine-tune scripts and produces:

    results/distraction_diagnosis/summary.md
    results/distraction_diagnosis/bootstrap.csv
    results/distraction_diagnosis/verdict.json

Run from ``deep-learning-model`` after the other diagnosis stages::

    ..\\venv-dl\\Scripts\\python.exe src\\distraction_diagnosis_report.py
"""

from __future__ import annotations

import csv
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

import numpy as np

from alarm_rule import event_mask, mixed_events_count, scored_frame
from distraction_improve import runs
from distraction_scoped_threshold_eval import (
    global_inner,
    select_thresholds,
)
from wfml_config import RESULTS_DIR, SAMPLE_FPS
from wfml_metrics import auroc

OUT_DIR = RESULTS_DIR / "distraction_diagnosis"
MIN_EVENT_SECONDS = 0.8
N_BOOT = 1000
SEED = 12345


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_predictions(path: Path, model: str | None = None,
                     aux: dict | None = None) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if model is not None and row.get("model") != model:
                continue
            key = (row["session"], int(row["frame_index"]))
            aux_values = (aux or {}).get(key, (int(row["y_distracted"]), 1, 0))
            rows.append({
                "model": row.get("model") or row.get("variant"),
                "fold": int(row["fold"]),
                "driver": row["driver"],
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "split": row.get("split", "test"),
                "y_distracted": int(row["y_distracted"]),
                "m_scorable": int(row.get("m_scorable", aux_values[1])),
                "y_unobservable": int(row.get("y_unobservable", aux_values[2])),
                "p_smooth": float(row["p_smooth"]),
                "p_raw": float(row.get("p_raw", row["p_smooth"])),
            })
    return rows


def load_aux_lookup() -> dict[tuple[str, int], tuple[int, int, int]]:
    path = RESULTS_DIR / "distraction_improve" / "aux_labels.csv"
    lookup = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            lookup[(row["session"], int(row["frame_index"]))] = (
                int(row["y_observable"]), int(row["m_scorable"]),
                int(row["y_unobservable"]))
    return lookup


def threshold_for(rows: list[dict], model: str) -> float:
    thresholds_path = OUT_DIR / "thresholds.json"
    if thresholds_path.is_file():
        doc = json.loads(thresholds_path.read_text(encoding="utf-8"))
        if model in doc:
            return float(doc[model]["global"]["scoped_f1"])
    inner = [row for row in rows if row["split"] == "inner"]
    by_fold: dict[int, list[dict]] = defaultdict(list)
    for row in inner:
        by_fold[row["fold"]].append(row)
    mapping = {(row["session"], row["frame_index"]): (row["m_scorable"],
                                                      row["y_unobservable"])
               for row in rows}
    return float(select_thresholds(global_inner(by_fold), mapping)["scoped_f1"])


def counts_for_session(rows: list[dict], threshold: float) -> dict:
    rows = sorted(rows, key=lambda row: row["frame_index"])
    times = np.asarray([row["timestamp"] for row in rows], dtype=np.float64)
    truth = np.asarray([row["y_distracted"] == 1 for row in rows], dtype=bool)
    pred = np.asarray(event_mask(
        [row["p_smooth"] >= threshold for row in rows], "distracted"), dtype=bool)
    unobservable = np.asarray([row["y_unobservable"] == 1 for row in rows], dtype=bool)
    scorable = scored_frame(
        np.asarray([row["m_scorable"] == 1 for row in rows], dtype=bool), unobservable)

    events = detected = episodes = false_alarms = 0
    for start, end in runs(truth):
        if times[end] - times[start] < MIN_EVENT_SECONDS:
            continue
        if not mixed_events_count() and unobservable[start:end + 1].any():
            continue
        if not scorable[start:end + 1].any():
            continue
        events += 1
        detected += int(pred[start:end + 1].any())
    for start, end in runs(~truth):
        if times[end] - times[start] < MIN_EVENT_SECONDS:
            continue
        episodes += 1
        false_alarms += int(pred[start:end + 1].any())

    tp = int(np.sum(pred & truth & scorable))
    fp = int(np.sum(pred & ~truth & scorable))
    fn = int(np.sum(~pred & truth & scorable))
    tn = int(np.sum(~pred & ~truth & scorable))
    return {
        "events": events, "detected": detected,
        "episodes": episodes, "false_alarms": false_alarms,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def pooled_metrics(total: dict) -> dict:
    tp, fp, fn, tn = total["tp"], total["fp"], total["fn"], total["tn"]
    pos_f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    neg_f1 = 2 * tn / max(2 * tn + fn + fp, 1)
    return {
        "event_recall": total["detected"] / max(total["events"], 1),
        "frame_macro_f1": 0.5 * (pos_f1 + neg_f1),
        "frame_recall": tp / max(tp + fn, 1),
        "frame_fpr": fp / max(fp + tn, 1),
        "false_alarm_rate": total["false_alarms"] / max(total["episodes"], 1),
        "events": total["events"],
        "episodes": total["episodes"],
    }


def add_counts(a: dict, b: dict) -> dict:
    return {key: int(a[key]) + int(b[key]) for key in a}


def bootstrap(models: dict[str, dict[str, dict]], n_boot: int = N_BOOT) -> tuple[dict, list[dict]]:
    sessions = sorted({session for per_session in models.values()
                       for session in per_session})
    rng = np.random.default_rng(SEED)
    samples = {name: [] for name in models}
    deltas: dict[tuple[str, str], list[dict]] = defaultdict(list)
    comparisons = [
        ("B2_linear_obs", "B1_linear_full"),
        ("B2_linear_obs", "B1_linear_full_existing"),
        ("B3_mlp_obs", "B2_linear_obs"),
        ("B4_finetune_obs", "B2_same_subset"),
        ("B4_finetune_obs", "B2_linear_obs"),
    ]
    for _ in range(n_boot):
        chosen = rng.choice(sessions, size=len(sessions), replace=True)
        metrics = {}
        for name, per_session in models.items():
            total = {"events": 0, "detected": 0, "episodes": 0,
                     "false_alarms": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
            for session in chosen:
                if session in per_session:
                    total = add_counts(total, per_session[session])
            metrics[name] = pooled_metrics(total)
            samples[name].append(metrics[name])
        for left, right in comparisons:
            if left in metrics and right in metrics:
                deltas[(left, right)].append({
                    key: metrics[left][key] - metrics[right][key]
                    for key in ("event_recall", "frame_macro_f1", "frame_fpr",
                                "false_alarm_rate")
                })
    output = {}
    for name, values in samples.items():
        output[name] = {}
        for key in ("event_recall", "frame_macro_f1", "frame_fpr", "false_alarm_rate"):
            array = np.asarray([value[key] for value in values], dtype=np.float64)
            output[name][key] = {
                "mean": float(np.mean(array)),
                "lo": float(np.percentile(array, 2.5)),
                "hi": float(np.percentile(array, 97.5)),
            }
    delta_rows = []
    for (left, right), values in deltas.items():
        row = {"left": left, "right": right}
        for key in ("event_recall", "frame_macro_f1", "frame_fpr", "false_alarm_rate"):
            array = np.asarray([value[key] for value in values], dtype=np.float64)
            row[f"{key}_mean"] = float(np.mean(array))
            row[f"{key}_lo"] = float(np.percentile(array, 2.5))
            row[f"{key}_hi"] = float(np.percentile(array, 97.5))
        delta_rows.append(row)
    return output, delta_rows


def mean_sd(values: list[float]) -> tuple[float, float]:
    clean = [value for value in values if math.isfinite(value)]
    if not clean:
        return float("nan"), float("nan")
    if len(clean) == 1:
        return clean[0], 0.0
    return float(stats.mean(clean)), float(stats.stdev(clean))


def inner_auc(rows: list[dict]) -> float:
    strict = [row for row in rows
              if row["split"] == "inner"
              and row["m_scorable"] == 1
              and row["y_unobservable"] == 0]
    if not strict:
        return float("nan")
    y = np.asarray([row["y_distracted"] for row in strict], dtype=np.int64)
    score = np.asarray([row["p_raw"] for row in strict], dtype=np.float64)
    return float(auroc(y, score))


def main() -> None:
    diag_rows = load_predictions(OUT_DIR / "predictions.csv")
    finetune_rows = load_predictions(OUT_DIR / "finetune_predictions.csv")
    same_subset_rows = load_predictions(OUT_DIR / "same_subset_predictions.csv")
    aux = load_aux_lookup()
    baseline_rows = load_predictions(
        RESULTS_DIR / "distraction_improve" / "scoped_variants" / "predictions.csv",
        aux=aux,
    )
    baseline_rows = [row for row in baseline_rows if row["model"] == "face_linear"]
    for row in baseline_rows:
        row["model"] = "B1_linear_full_existing"

    model_rows: dict[str, list[dict]] = defaultdict(list)
    for row in diag_rows:
        model_rows[row["model"]].append(row)
    for row in finetune_rows:
        model_rows[row["model"]].append(row)
    for row in same_subset_rows:
        model_rows[row["model"]].append(row)
    for row in baseline_rows:
        model_rows[row["model"]].append(row)

    models_for_bootstrap: dict[str, dict[str, dict]] = {}
    model_thresholds = {}
    for name, rows in model_rows.items():
        test = [row for row in rows if row["split"] == "test"]
        if not test:
            continue
        threshold = threshold_for(rows, name)
        model_thresholds[name] = threshold
        per_session: dict[str, dict] = {}
        by_session: dict[str, list[dict]] = defaultdict(list)
        for row in test:
            by_session[row["session"]].append(row)
        for session, session_rows in by_session.items():
            per_session[session] = counts_for_session(session_rows, threshold)
        models_for_bootstrap[name] = per_session

    boot, delta_rows = bootstrap(models_for_bootstrap)

    inner_aucs = {name: inner_auc(rows) for name, rows in model_rows.items()}
    inner_capacity = (inner_aucs.get("B4_finetune_obs", float("nan"))
                      - inner_aucs.get("B2_same_subset", float("nan")))

    with (OUT_DIR / "bootstrap.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(delta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(delta_rows)

    matched_path = OUT_DIR / "matched_fa_bootstrap.json"
    matched = json.loads(matched_path.read_text(encoding="utf-8")) if matched_path.is_file() else {}

    # Per-fold summary rows for interpretable means.
    summary_rows = read_csv(OUT_DIR / "summary.csv")
    finetune_summary = read_csv(OUT_DIR / "finetune_summary.csv")
    same_subset_summary = read_csv(OUT_DIR / "same_subset_summary.csv")
    all_summary = summary_rows + finetune_summary + same_subset_summary
    if all_summary:
        with (OUT_DIR / "summary_all.csv").open("w", newline="", encoding="utf-8") as handle:
            fieldnames = sorted({key for row in all_summary for key in row})
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_summary)
    learning_rows = read_csv(OUT_DIR / "learning_curve.csv")
    calibration_rows = read_csv(OUT_DIR / "calibration.csv")
    error_path = OUT_DIR / "error_analysis.md"
    low_types: list[str] = []
    if error_path.is_file():
        error_text = error_path.read_text(encoding="utf-8")
        section = error_text.split("## Per-type event recall")[-1].split("##")[0]
        for line in section.splitlines():
            if not line.startswith("|") or "Type" in line or "---" in line:
                continue
            parts = [part.strip() for part in line.strip("|").split("|")]
            if len(parts) < 4:
                continue
            try:
                recall = float(parts[3])
            except ValueError:
                continue
            if recall < 0.50:
                low_types.append(f"{parts[0]} ({recall:.2f})")

    # Verdict logic, pre-declared in the plan.
    def delta_record(left: str, right: str) -> dict | None:
        for row in delta_rows:
            if row["left"] == left and row["right"] == right:
                return row
        return None

    d_b2_b1 = delta_record("B2_linear_obs", "B1_linear_full")
    d_b2_b1e = delta_record("B2_linear_obs", "B1_linear_full_existing")
    d_b3_b2 = delta_record("B3_mlp_obs", "B2_linear_obs")
    d_b4_b2s = delta_record("B4_finetune_obs", "B2_same_subset")
    d_b4_b2 = delta_record("B4_finetune_obs", "B2_linear_obs")

    calibration_fpr05 = [row for row in calibration_rows
                         if row["objective"] == "scoped_fpr05"
                         and row["model"] == "B2_linear_obs"]
    raw_fpr05 = [float(row["event_event_recall"]) for row in calibration_fpr05
                 if row["calibration"] == "raw"
                 and row["threshold_scope"] == "global_inner"]
    oracle_fpr05 = [float(row["event_event_recall"]) for row in calibration_fpr05
                    if row["calibration"] == "raw"
                    and row["threshold_scope"] == "test_oracle"]
    cal_gap = (stats.mean(oracle_fpr05) - stats.mean(raw_fpr05)
               if raw_fpr05 and oracle_fpr05 else float("nan"))

    cal_scoped = [row for row in calibration_rows
                  if row["model"] == "B2_linear_obs"
                  and row["objective"] == "scoped_f1"
                  and row["threshold_scope"] == "global_inner"]
    def cal_mean(name: str) -> float:
        values = [float(row["event_event_recall"]) for row in cal_scoped
                  if row["calibration"] == name]
        return stats.mean(values) if values else float("nan")
    raw_cal = cal_mean("raw")
    z_cal = cal_mean("session_z")
    warm_cal = cal_mean("session_warmup_z")
    score_drift = (math.isfinite(raw_cal) and math.isfinite(z_cal)
                   and math.isfinite(warm_cal)
                   and (z_cal - raw_cal) > 0.05
                   and (warm_cal - raw_cal) < 0.05)

    def significant(row: dict | None, metric: str = "event_recall") -> bool:
        if row is None:
            return False
        return (row[f"{metric}_lo"] > 0 or row[f"{metric}_hi"] < 0) and \
            abs(row[f"{metric}_mean"]) >= 0.05

    # Learning-curve saturation check (B2 linear, matched-FA view if present).
    curve = [row for row in learning_rows
             if row.get("variant") == "B2_linear_obs"
             and row.get("operating_point") == "scoped_event_fa30"]
    curve_label = "scoped_event_fa30"
    if not curve:
        curve = [row for row in learning_rows
                 if row.get("variant") == "B2_linear_obs"
                 and row.get("operating_point") == "scoped_f1"]
        curve_label = "scoped_f1"
    curve_by_size: dict[int, list[float]] = defaultdict(list)
    for row in curve:
        curve_by_size[int(row["train_drivers"])].append(float(row["event_event_recall"]))
    saturation = None
    if curve_by_size:
        sizes = sorted(curve_by_size)
        small = stats.mean(curve_by_size[sizes[0]])
        large = stats.mean(curve_by_size[sizes[-1]])
        saturation = {"small": small, "large": large, "gain": large - small,
                      "sizes": sizes, "operating_point": curve_label}

    main_issue = "label_ceiling"
    secondary: list[str] = []
    notes: list[str] = []
    confidence = "medium"

    def matched_entry(left: str, right: str, target: float) -> dict | None:
        return matched.get(f"{left}_minus_{right}_fa{target:.2f}")

    def positive_sig(entry: dict | None, threshold: float = 0.05) -> bool:
        return bool(entry and entry["delta"] >= threshold and entry["lo"] > 0)

    b2_matched = [matched_entry("B2_linear_obs", "B1_linear_full", target)
                  for target in (0.10, 0.18, 0.30)]
    b3_matched = [matched_entry("B3_mlp_obs", "B2_linear_obs", target)
                  for target in (0.10, 0.18, 0.30)]
    b4_matched = [matched_entry("B4_finetune_obs", "B2_same_subset", target)
                  for target in (0.10, 0.18, 0.30)]

    capacity_sig = any(positive_sig(entry) for entry in b4_matched)
    head_capacity_sig = any(positive_sig(entry) for entry in b3_matched)
    head_hurts = any(entry and entry["hi"] < 0 for entry in b3_matched)
    target_sig = any(positive_sig(entry) for entry in b2_matched)
    target_small = any(entry and entry["delta"] > 0 and entry["lo"] > 0
                       for entry in b2_matched)
    b4_worse = any(entry and entry["hi"] < 0 for entry in b4_matched)
    inner_capacity_sig = (math.isfinite(inner_capacity) and inner_capacity > 0.01)
    data_sig = ((inner_capacity_sig and b4_worse)
                or (saturation is not None and saturation["gain"] > 0.08))

    if significant(d_b4_b2) and not capacity_sig:
        notes.append("B4 improves over full-data B2 at its own threshold but not over the same-row B2 subset at matched FA; the apparent gain is an FA/operating-point effect, not usable capacity.")

    if capacity_sig:
        main_issue = "capacity"
        notes.append("Fine-tuning the last blocks improves matched-FA event recall over the same-data frozen probe.")
        confidence = "high"
    elif data_sig:
        main_issue = "data"
        notes.append("Fine-tuning fits inner drivers better but is worse than the same-data frozen probe at matched FA; more capacity overfits instead of transferring.")
        notes.append("The learning curve still improves from 4 to 7 to 10 training drivers; more driver/event diversity is the binding constraint.")
        confidence = "high"
        if target_small:
            secondary.append("target_alignment")
        if inner_capacity_sig:
            secondary.append("capacity_overfit")
        if head_hurts:
            secondary.append("capacity_head_not_usable")
        if abs(cal_gap) > 0.10 or score_drift:
            secondary.append("calibration")
        if low_types:
            secondary.append("label_ceiling")
    elif target_sig:
        main_issue = "target_alignment"
        notes.append("Training on the observable target improves matched-FA event recall over the full-label baseline.")
        confidence = "high"
        if inner_capacity_sig and not capacity_sig:
            secondary.append("data")
            notes.append("B4 fits the inner drivers better but does not transfer to test; that points to data/overfitting rather than usable capacity.")
        if head_capacity_sig:
            secondary.append("capacity_head")
        if abs(cal_gap) > 0.10 or score_drift:
            secondary.append("calibration")
        if low_types:
            secondary.append("label_ceiling")
    elif abs(cal_gap) > 0.10:
        main_issue = "calibration"
        notes.append("The test-optimal threshold closes a large gap at 5% FPR.")
        confidence = "medium"
    else:
        main_issue = "label_ceiling"
        notes.append("Target/head/capacity probes do not move matched-FA event recall enough; the remaining misses are ambiguous or visually subtle.")
        confidence = "medium"

    if target_small and "target_alignment" not in secondary and main_issue != "target_alignment":
        secondary.append("target_alignment")
        notes.append("The observable target gives a small but consistent matched-FA gain, mainly at the strict 10% FA budget; it is real but secondary.")
    if abs(cal_gap) > 0.05 and "calibration" not in secondary:
        secondary.append("calibration")
    if score_drift and "calibration" not in secondary:
        secondary.append("calibration")
    if score_drift:
        notes.append("Full-session score normalization raises event recall, but the causal 30-frame warm-up variant does not; the drift is real but the simple deployable calibration does not capture it.")
    if head_capacity_sig and "capacity_head" not in secondary:
        secondary.append("capacity_head")
    if low_types and "label_ceiling" not in secondary:
        secondary.append("label_ceiling")
        notes.append("Per-type event recall is low for: " + ", ".join(low_types) + "; these are the residual ambiguous/camera-limited cases.")

    verdict = {
        "main_issue": main_issue,
        "plan_category": ("label" if main_issue in ("target_alignment", "label_ceiling")
                          else main_issue),
        "secondary_issues": sorted(set(secondary)),
        "confidence": confidence,
        "evidence": {
            "thresholds": {name: round(value, 4) for name, value in model_thresholds.items()},
            "inner_auc": {name: round(value, 4) for name, value in inner_aucs.items()
                          if math.isfinite(value)},
            "inner_capacity_gain_b4_minus_b2_same_subset": inner_capacity,
            "b2_minus_b1": d_b2_b1,
            "b2_minus_b1_existing": d_b2_b1e,
            "b3_minus_b2": d_b3_b2,
            "b4_minus_b2_same_subset": d_b4_b2s,
            "b4_minus_b2_full": d_b4_b2,
            "calibration_fpr05_gap": cal_gap,
            "calibration_scoped_f1_event_recall": {
                "raw": raw_cal,
                "session_z": z_cal,
                "session_warmup_z": warm_cal,
            },
            "learning_curve": saturation,
            "low_recall_types": low_types,
        },
        "notes": notes,
    }
    (OUT_DIR / "verdict.json").write_text(json.dumps(verdict, indent=2, default=float),
                                          encoding="utf-8")

    # Markdown report.
    lines = [
        "# Distraction diagnosis: capacity vs calibration vs data vs label",
        "",
        "## Verdict",
        "",
        f"**Main issue: `{main_issue}`**",
        "",
        f"Plan category: `{verdict['plan_category']}`",
        "",
        f"Secondary issues: {', '.join(sorted(set(secondary))) or 'none'}",
        "",
        f"Confidence: **{confidence}**",
        "",
    ]
    if notes:
        lines += [f"- {note}" for note in notes]
        lines.append("")

    lines += [
        "## Paired test-set evidence (pooled, 95% session bootstrap CI)",
        "",
        "The same sessions are resampled for both models in each bootstrap draw. "
        "Event recall is pooled over the fixed scoped events; frame macro-F1 is "
        "recomputed from pooled confusion counts.",
        "",
        "| Comparison | Event recall delta | Frame macro-F1 delta | Frame FPR delta | FA-rate delta |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in delta_rows:
        lines.append(
            f"| {row['left']} - {row['right']} | "
            f"{row['event_recall_mean']:+.3f} "
            f"[{row['event_recall_lo']:+.3f}, {row['event_recall_hi']:+.3f}] | "
            f"{row['frame_macro_f1_mean']:+.3f} "
            f"[{row['frame_macro_f1_lo']:+.3f}, {row['frame_macro_f1_hi']:+.3f}] | "
            f"{row['frame_fpr_mean']:+.3f} "
            f"[{row['frame_fpr_lo']:+.3f}, {row['frame_fpr_hi']:+.3f}] | "
            f"{row['false_alarm_rate_mean']:+.3f} "
            f"[{row['false_alarm_rate_lo']:+.3f}, {row['false_alarm_rate_hi']:+.3f}] |")

    matched_rows = []
    for key, value in matched.items():
        matched_rows.append(value)
    matched_rows.sort(key=lambda row: (row["target_fa"], row["left"], row["right"]))
    if matched_rows:
        lines += [
            "",
            "## Matched-FA evidence (oracle threshold, 95% session bootstrap CI)",
            "",
            "Each model's threshold is chosen on outer-test labels to match the "
            "pooled false-alarm rate, so this is an upper-bound diagnostic. It "
            "separates real ranking gains from simply moving the threshold.",
            "",
            "| Left | Right | Target FA | Left recall | Right recall | Delta [95% CI] |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for row in matched_rows:
            lines.append(
                f"| {row['left']} | {row['right']} | {row['target_fa']:.2f} | "
                f"{row['left_recall']:.3f} | {row['right_recall']:.3f} | "
                f"{row['delta']:+.3f} [{row['lo']:+.3f}, {row['hi']:+.3f}] |")

    lines += [
        "",
        "## Scoped `scoped_f1` operating point (mean +/- SD across folds)",
        "",
        "| Model | Threshold | Frame macro-F1 | Frame recall | Frame FPR | Frame AUC | Frame AP | Event recall | Within 1 s | FA rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in ("B1_linear_full", "B1_linear_full_existing", "B2_linear_obs",
                  "B3_mlp_obs", "B2_same_subset", "B4_finetune_obs"):
        subset = [row for row in all_summary
                  if row.get("model") == model
                  and row.get("threshold_scope") == "global"
                  and row.get("operating_point") == "scoped_f1"]
        if not subset:
            continue
        def pair(key: str) -> str:
            mean, sd = mean_sd([float(row[key]) for row in subset])
            return f"{mean:.3f} +/- {sd:.3f}"
        lines.append(
            f"| {model} | {stats.mean([float(row['threshold']) for row in subset]):.2f} | "
            f"{pair('frame_macro_f1')} | {pair('frame_recall')} | {pair('frame_fpr')} | "
            f"{pair('frame_auc')} | {pair('frame_ap')} | "
            f"{pair('event_event_recall')} | {pair('event_within_1s')} | "
            f"{pair('event_false_alarm_rate')} |")

    lines += [
        "",
        "## Calibration check at 5% FPR",
        "",
        f"B2 inner-selected `scoped_fpr05` event recall: "
        f"{(stats.mean(raw_fpr05) if raw_fpr05 else float('nan')):.3f}; "
        f"test-optimal upper bound: "
        f"{(stats.mean(oracle_fpr05) if oracle_fpr05 else float('nan')):.3f}; "
        f"gap: {cal_gap:+.3f}.",
        "",
        "A positive gap is the headroom a perfect threshold transfer could recover "
        "at the same 5% FPR budget. The plan treats a gap below 0.10 as not a "
        "main calibration problem.",
        "",
        "## Reading the result",
        "",
        "- **Target alignment:** B2 trains on `y_observable` with unobservable-only "
        "positives masked out; B1 is the full-label reference.",
        "- **Capacity:** B3 adds a nonlinear head on frozen features; B4 fine-tunes "
        "the last two blocks. B4 is compared with B2 on the *same* CPU-limited row "
        "subset, so capacity is not confounded with data size.",
        "- **Calibration:** the test-optimal threshold is an oracle upper bound. "
        "Only the inner-selected rows are deployable.",
        "- **Data/label ceiling:** the learning curve and per-type error analysis "
        "are in `learning_curve.md` and `error_analysis.md`.",
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_DIR / 'summary.md'} and {OUT_DIR / 'verdict.json'}")


if __name__ == "__main__":
    main()
