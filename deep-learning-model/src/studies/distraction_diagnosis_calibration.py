"""E2: calibration analysis for the scoped distraction diagnosis.

Reads the predictions written by ``distraction_diagnosis.py`` (and the existing
``face_linear`` baseline) and compares:

* inner-selected threshold (the honest operating point),
* test-optimal threshold (an upper bound, diagnostic only),
* simple label-free calibration: Platt scaling, per-session z-score, causal
  warm-up z-score and per-session rank.

The target and test set are the fixed 307-event scoped observable set.  No
test labels are used to choose the thresholds that are reported as deployable;
the test-optimal row is explicitly marked as an oracle upper bound.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_diagnosis_calibration.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from distraction_observable_eval import frame_metrics, scoped_event_metrics
from distraction_scoped_threshold_eval import (
    choose_event_threshold,
    choose_frame_threshold,
    global_inner,
)
from wfml_config import RESULTS_DIR, WARMUP_FRAMES

OUT_DIR = RESULTS_DIR / "distraction_diagnosis"
DIAG_PREDICTIONS = OUT_DIR / "predictions.csv"
BASELINE_PREDICTIONS = RESULTS_DIR / "distraction_improve" / "scoped_variants" / "predictions.csv"
AUX_PATH = RESULTS_DIR / "distraction_improve" / "aux_labels.csv"
OUT_CSV = OUT_DIR / "calibration.csv"
OUT_MD = OUT_DIR / "calibration.md"
MODELS = ("B1_linear_full", "B1_linear_full_existing", "B2_linear_obs", "B3_mlp_obs")
OBJECTIVES = ("scoped_f1", "scoped_fpr05", "scoped_event_fa30")
CALIBRATIONS = ("raw", "platt", "session_z", "session_warmup_z", "session_rank")


def load_aux() -> dict[tuple[str, int], tuple[int, int, int]]:
    lookup = {}
    with AUX_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            lookup[(row["session"], int(row["frame_index"]))] = (
                int(row["y_observable"]), int(row["m_scorable"]), int(row["y_unobservable"]))
    return lookup


def load_predictions(path: Path, aux: dict, model_filter: str | None = None) -> list[dict]:
    rows: list[dict] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if model_filter is not None and row["variant"] != model_filter:
                continue
            key = (row["session"], int(row["frame_index"]))
            aux_values = aux.get(key, (int(row["y_distracted"]), 1, 0))
            rows.append({
                "model": row.get("model") or row.get("variant"),
                "fold": int(row["fold"]),
                "driver": row["driver"],
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "split": row.get("split", "test"),
                "y_distracted": int(row["y_distracted"]),
                "y_observable": int(row.get("y_observable", aux_values[0])),
                "m_scorable": int(row.get("m_scorable", aux_values[1])),
                "y_unobservable": int(row.get("y_unobservable", aux_values[2])),
                "p_smooth": float(row["p_smooth"]),
            })
    return rows


def strict(rows: list[dict]) -> list[dict]:
    return [row for row in rows
            if row["m_scorable"] == 1 and row["y_unobservable"] == 0]


def scorable_map(rows: list[dict]) -> dict[tuple[str, int], tuple[int, int]]:
    return {(row["session"], row["frame_index"]): (row["m_scorable"], row["y_unobservable"])
            for row in rows}


def logit(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 1e-6, 1 - 1e-6)
    return np.log(values / (1 - values))


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -50, 50)))


def fit_platt(scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x = torch.tensor(logit(scores), dtype=torch.float64)
    target = torch.tensor(y.astype(np.float64), dtype=torch.float64)
    a = torch.zeros((), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([a, b], lr=0.5, max_iter=200,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a * x + b, target)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(a.detach()), float(b.detach())


def apply_platt(scores: np.ndarray, params: tuple[float, float]) -> np.ndarray:
    a, b = params
    return sigmoid(a * logit(scores) + b)


def session_mean_std(rows: list[dict], scores: np.ndarray,
                     warmup: int | None = None) -> dict[str, tuple[float, float]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["session"]].append(index)
    output = {}
    for session, indices in groups.items():
        indices.sort(key=lambda i: rows[i]["frame_index"])
        use = indices[:warmup] if warmup else indices
        values = np.asarray([scores[i] for i in use], dtype=np.float64)
        output[session] = (float(values.mean()), max(float(values.std()), 1e-6))
    return output


def calibrate_session_z(rows: list[dict], scores: np.ndarray,
                        warmup: int | None = None) -> np.ndarray:
    stats_by_session = session_mean_std(rows, scores, warmup)
    output = np.empty(len(scores), dtype=np.float64)
    for index, row in enumerate(rows):
        mean, std = stats_by_session[row["session"]]
        output[index] = sigmoid(np.asarray([(scores[index] - mean) / std]))[0]
    return output


def calibrate_session_rank(rows: list[dict], scores: np.ndarray) -> np.ndarray:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["session"]].append(index)
    output = np.empty(len(scores), dtype=np.float64)
    for indices in groups.values():
        indices.sort(key=lambda i: scores[i])
        n = len(indices)
        for rank, index in enumerate(indices):
            output[index] = (rank + 0.5) / max(n, 1)
    return output


def calibrate(rows: list[dict], scores: np.ndarray, name: str,
              platt_params: tuple[float, float]) -> np.ndarray:
    if name == "platt":
        return apply_platt(scores, platt_params)
    if name == "session_z":
        return calibrate_session_z(rows, scores)
    if name == "session_warmup_z":
        return calibrate_session_z(rows, scores, WARMUP_FRAMES)
    if name == "session_rank":
        return calibrate_session_rank(rows, scores)
    return scores


def select_threshold(rows: list[dict], scores: np.ndarray,
                     objective: str) -> tuple[float, dict]:
    records = [{**row, "p_smooth": float(score)} for row, score in zip(rows, scores)]
    mapping = scorable_map(records)
    if objective == "scoped_f1":
        return choose_frame_threshold(records, mapping, None, "f1")
    if objective == "scoped_fpr05":
        return choose_frame_threshold(records, mapping, 0.05, "recall")
    return choose_event_threshold(records, mapping, 0.30)


def evaluate_at(rows: list[dict], scores: np.ndarray, threshold: float) -> dict:
    mapping = scorable_map(rows)
    pred = (scores >= threshold).astype(np.int64)
    keep = np.array([i for i, row in enumerate(rows)
                     if row["m_scorable"] == 1 and row["y_unobservable"] == 0],
                    dtype=np.int64)
    y = np.asarray([rows[i]["y_distracted"] for i in keep], dtype=np.int64)
    frame = frame_metrics(y, pred[keep], scores[keep])
    event = scoped_event_metrics(rows, pred, mapping, strict=True)
    return {**{f"frame_{key}": value for key, value in frame.items()},
            **{f"event_{key}": value for key, value in event.items()}}


def mean_sd(values: list[float]) -> tuple[float, float]:
    clean = [value for value in values if math.isfinite(value)]
    if not clean:
        return float("nan"), float("nan")
    if len(clean) == 1:
        return clean[0], 0.0
    return float(stats.mean(clean)), float(stats.stdev(clean))


def main() -> None:
    aux = load_aux()
    rows = load_predictions(DIAG_PREDICTIONS, aux)
    rows += load_predictions(BASELINE_PREDICTIONS, aux, model_filter="face_linear")
    for row in rows:
        if row["model"] == "face_linear":
            row["model"] = "B1_linear_full_existing"

    by_model: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["model"] in MODELS:
            by_model[row["model"]].append(row)

    output: list[dict] = []
    for model in MODELS:
        model_rows = by_model.get(model, [])
        if not model_rows:
            continue
        inner = [row for row in model_rows if row["split"] == "inner"]
        test = [row for row in model_rows if row["split"] == "test"]
        inner_by_fold: dict[int, list[dict]] = defaultdict(list)
        for row in inner:
            inner_by_fold[row["fold"]].append(row)
        global_rows = global_inner(inner_by_fold)
        inner_scoped = strict(global_rows)
        global_scores = np.asarray([row["p_smooth"] for row in global_rows], dtype=np.float64)
        scoped_scores = np.asarray([row["p_smooth"] for row in inner_scoped], dtype=np.float64)
        scoped_y = np.asarray([row["y_distracted"] for row in inner_scoped], dtype=np.int64)
        platt_params = fit_platt(scoped_scores, scoped_y)

        for objective in OBJECTIVES:
            raw_threshold, _ = select_threshold(global_rows, global_scores, objective)
            calibrated_inner = {
                name: calibrate(global_rows, global_scores, name, platt_params)
                for name in CALIBRATIONS if name != "raw"
            }
            calibrated_thresholds = {
                name: select_threshold(global_rows, values, objective)[0]
                for name, values in calibrated_inner.items()
            }

            for fold in sorted({row["fold"] for row in test}):
                fold_test = [row for row in test if row["fold"] == fold]
                test_scores = np.asarray([row["p_smooth"] for row in fold_test], dtype=np.float64)

                metrics = evaluate_at(fold_test, test_scores, raw_threshold)
                output.append({
                    "model": model, "objective": objective, "calibration": "raw",
                    "threshold_scope": "global_inner", "fold": fold,
                    "threshold": raw_threshold, "note": "",
                    **{k: v for k, v in metrics.items()},
                })

                oracle_threshold, _ = select_threshold(fold_test, test_scores, objective)
                metrics = evaluate_at(fold_test, test_scores, oracle_threshold)
                output.append({
                    "model": model, "objective": objective, "calibration": "raw",
                    "threshold_scope": "test_oracle", "fold": fold,
                    "threshold": oracle_threshold,
                    "note": "upper bound; uses test labels",
                    **{k: v for k, v in metrics.items()},
                })

                for name in CALIBRATIONS:
                    if name == "raw":
                        continue
                    test_cal = calibrate(fold_test, test_scores, name, platt_params)
                    threshold = calibrated_thresholds[name]
                    metrics = evaluate_at(fold_test, test_cal, threshold)
                    output.append({
                        "model": model, "objective": objective, "calibration": name,
                        "threshold_scope": "global_inner", "fold": fold,
                        "threshold": threshold, "note": "",
                        **{k: v for k, v in metrics.items()},
                    })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0].keys()))
        writer.writeheader()
        writer.writerows(output)

    lines = [
        "# Calibration diagnosis",
        "",
        "`raw` uses the inner-selected threshold on the raw scores. `test_oracle` "
        "chooses the threshold on outer-test labels and is an upper bound only. "
        "`platt`, `session_z`, `session_warmup_z` and `session_rank` are fitted "
        "on inner drivers only (or use test scores without labels) and apply the "
        "inner-selected threshold to test.",
        "",
        "| Model | Objective | Calibration | Scope | Threshold | Frame macro-F1 | Event recall | Within 1 s | FA rate | Note |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for model in MODELS:
        for objective in OBJECTIVES:
            for calibration, scope in (
                ("raw", "global_inner"),
                ("platt", "global_inner"),
                ("session_z", "global_inner"),
                ("session_warmup_z", "global_inner"),
                ("session_rank", "global_inner"),
                ("raw", "test_oracle"),
            ):
                subset = [row for row in output
                          if row["model"] == model and row["objective"] == objective
                          and row["calibration"] == calibration
                          and row["threshold_scope"] == scope]
                if not subset:
                    continue
                def pair(key: str) -> str:
                    mean, sd = mean_sd([float(row[key]) for row in subset])
                    return f"{mean:.3f} +/- {sd:.3f}"
                lines.append(
                    f"| {model} | {objective} | {calibration} | {scope} | "
                    f"{stats.mean([float(row['threshold']) for row in subset]):.2f} | "
                    f"{pair('frame_macro_f1')} | {pair('event_event_recall')} | "
                    f"{pair('event_within_1s')} | {pair('event_false_alarm_rate')} | "
                    f"{subset[0]['note']} |")
    (OUT_MD).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT_MD}")


if __name__ == "__main__":
    main()
