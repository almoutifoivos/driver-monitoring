
"""Small sklearn-free metric helpers for the WF-ML experiment."""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

import numpy as np


def _as_arrays(y_true: Sequence, y_score: Sequence) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(y_true, dtype=np.int64), np.asarray(y_score, dtype=np.float64)


def binary_metrics(y_true: Sequence, y_score: Sequence, threshold: float) -> Dict[str, object]:
    truth, score = _as_arrays(y_true, y_score)
    prediction = (score >= threshold).astype(np.int64)
    tp = int(np.sum((prediction == 1) & (truth == 1)))
    fp = int(np.sum((prediction == 1) & (truth == 0)))
    fn = int(np.sum((prediction == 0) & (truth == 1)))
    tn = int(np.sum((prediction == 0) & (truth == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(specificity),
        "balanced_accuracy": float((recall + specificity) / 2.0),
        "accuracy": float((tp + tn) / max(tp + fp + fn + tn, 1)),
        "support": int(len(truth)),
        "positives": int(truth.sum()),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    index = 0
    n = len(values)
    while index < n:
        end = index
        while end + 1 < n and sorted_values[end + 1] == sorted_values[index]:
            end += 1
        average_rank = (index + end + 2) / 2.0
        ranks[order[index:end + 1]] = average_rank
        index = end + 1
    return ranks


def auroc(y_true: Sequence, y_score: Sequence) -> float:
    truth, score = _as_arrays(y_true, y_score)
    positives = int(truth.sum())
    negatives = int(len(truth) - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = _rankdata(score)
    rank_sum = float(ranks[truth == 1].sum())
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def average_precision(y_true: Sequence, y_score: Sequence) -> float:
    truth, score = _as_arrays(y_true, y_score)
    positives = int(truth.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    truth = truth[order]
    tp = np.cumsum(truth)
    fp = np.cumsum(1 - truth)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / positives
    mrecall = np.concatenate(([0.0], recall, [1.0]))
    mprecision = np.concatenate(([1.0], precision, [0.0]))
    for index in range(len(mprecision) - 2, -1, -1):
        mprecision[index] = max(mprecision[index], mprecision[index + 1])
    changes = np.where(mrecall[1:] != mrecall[:-1])[0]
    return float(np.sum((mrecall[changes + 1] - mrecall[changes]) * mprecision[changes + 1]))


def best_threshold(
    y_true: Sequence,
    y_score: Sequence,
    grid: Iterable[float],
    metric: str = "f1",
) -> tuple[float, float]:
    best_value = -1.0
    best_cut = 0.5
    for cut in grid:
        value = float(binary_metrics(y_true, y_score, cut)[metric])
        if value > best_value:
            best_value = value
            best_cut = float(cut)
    return best_cut, best_value


def best_fusion(
    eye_probs: Sequence,
    mouth_probs: Sequence,
    y_true: Sequence,
    weight_grid: Iterable[float],
    threshold_grid: Iterable[float],
) -> tuple[float, float, float]:
    eye = np.asarray(eye_probs, dtype=np.float64)
    mouth = np.asarray(mouth_probs, dtype=np.float64)
    truth = np.asarray(y_true, dtype=np.int64)
    best_f1 = -1.0
    best_weight = 0.5
    best_threshold_value = 0.5
    for weight in weight_grid:
        fused = weight * eye + (1.0 - weight) * mouth
        cut, value = best_threshold(truth, fused, threshold_grid, metric="f1")
        if value > best_f1:
            best_f1 = value
            best_weight = float(weight)
            best_threshold_value = float(cut)
    return best_weight, best_threshold_value, best_f1


def multiclass_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> Dict[str, object]:
    truth = np.asarray(y_true, dtype=np.int64)
    prediction = np.asarray(y_pred, dtype=np.int64)
    num_classes = len(class_names)
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(truth, prediction):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            matrix[t, p] += 1

    per_class = []
    for index, name in enumerate(class_names):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum() - tp)
        fn = int(matrix[index, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class.append({
            "class": name,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(matrix[index, :].sum()),
        })

    present = [row for row in per_class if row["support"] > 0]
    total = int(matrix.sum())
    return {
        "accuracy": float(np.trace(matrix) / total) if total else 0.0,
        "macro_f1": float(np.mean([row["f1"] for row in present])) if present else 0.0,
        "macro_precision": float(np.mean([row["precision"] for row in present])) if present else 0.0,
        "macro_recall": float(np.mean([row["recall"] for row in present])) if present else 0.0,
        "per_class": per_class,
        "support": total,
        "confusion_matrix": matrix.tolist(),
    }


def mcc(y_true: Sequence, y_pred: Sequence) -> float:
    truth = np.asarray(y_true, dtype=np.int64)
    prediction = np.asarray(y_pred, dtype=np.int64)
    tp = float(np.sum((truth == 1) & (prediction == 1)))
    tn = float(np.sum((truth == 0) & (prediction == 0)))
    fp = float(np.sum((truth == 0) & (prediction == 1)))
    fn = float(np.sum((truth == 1) & (prediction == 0)))
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denominator == 0:
        return 0.0
    return float((tp * tn - fp * fn) / denominator)


def cohen_kappa(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> float:
    truth = np.asarray(y_true, dtype=np.int64)
    prediction = np.asarray(y_pred, dtype=np.int64)
    matrix = np.zeros((num_classes, num_classes), dtype=np.float64)
    for t, p in zip(truth, prediction):
        matrix[t, p] += 1
    total = matrix.sum()
    if total == 0:
        return 0.0
    observed = np.trace(matrix) / total
    expected = float((matrix.sum(axis=0) * matrix.sum(axis=1)).sum() / (total * total))
    if expected >= 1.0:
        return 0.0
    return float((observed - expected) / (1.0 - expected))


def smooth_sequence(values: Sequence[float], window: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    window = max(1, int(window))
    if window <= 1 or len(array) == 0:
        return array
    left = window // 2
    right = window - 1 - left
    padded = np.pad(array, (left, right), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(padded, kernel, mode="valid")


def smooth_by_session(
    rows: Sequence[dict],
    probabilities: Sequence[float],
    window: int,
) -> np.ndarray:
    """Smooth each session independently, preserving the input row order."""
    output = np.zeros(len(rows), dtype=np.float64)
    by_session: Dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_session.setdefault(row["session"], []).append(index)
    for indices in by_session.values():
        indices = sorted(indices, key=lambda i: int(rows[i]["frame_index"]))
        values = smooth_sequence([probabilities[i] for i in indices], window)
        for position, index in enumerate(indices):
            output[index] = values[position]
    return output


def majority_baseline(y_true: Sequence[int]) -> float:
    truth = np.asarray(y_true, dtype=np.int64)
    if len(truth) == 0:
        return 0.0
    return float(max(truth.mean(), 1.0 - truth.mean()))


def macro_f1(labels: Dict[str, Dict[str, object]]) -> float:
    present = [value["f1"] for value in labels.values()
               if value.get("support", 0) and not np.isnan(value["f1"])]
    return float(np.mean(present)) if present else 0.0
