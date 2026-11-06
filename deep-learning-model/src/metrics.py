"""Classification metrics implemented with NumPy only.

Keeping this dependency-free means the training environment does not need
scikit-learn; the numbers are identical to ``sklearn.metrics`` definitions.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int,
) -> np.ndarray:
    """Rows = ground truth, columns = prediction."""
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, prediction in zip(y_true, y_pred):
        matrix[int(truth), int(prediction)] += 1
    return matrix


def classification_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> Dict[str, object]:
    """Accuracy + per-class and macro averaged precision / recall / F1."""
    num_classes = len(class_names)
    matrix = confusion_matrix(y_true, y_pred, num_classes)

    per_class: List[Dict[str, object]] = []
    for index, name in enumerate(class_names):
        true_positive = matrix[index, index]
        false_positive = matrix[:, index].sum() - true_positive
        false_negative = matrix[index, :].sum() - true_positive
        support = int(matrix[index, :].sum())

        precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
        recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        per_class.append(
            {
                "class": name,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "support": support,
            }
        )

    total = int(matrix.sum())
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    # Macro averages over present classes only, so an empty class folder does
    # not drag the score down to zero.
    present = [row for row in per_class if row["support"] > 0]
    macro_precision = float(np.mean([row["precision"] for row in present])) if present else 0.0
    macro_recall = float(np.mean([row["recall"] for row in present])) if present else 0.0
    macro_f1 = float(np.mean([row["f1"] for row in present])) if present else 0.0

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "support": total,
        "confusion_matrix": matrix.tolist(),
    }


def format_report(report: Dict[str, object]) -> str:
    """Pretty console table for a ``classification_report`` result."""
    lines = []
    header = f"{'class':<16}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}"
    lines.append(header)
    lines.append("-" * len(header))
    for row in report["per_class"]:  # type: ignore[index]
        lines.append(
            f"{row['class']:<16}{row['precision']:>10.3f}{row['recall']:>10.3f}"
            f"{row['f1']:>10.3f}{row['support']:>10d}"
        )
    lines.append("-" * len(header))
    lines.append(
        f"{'macro avg':<16}{report['macro_precision']:>10.3f}"
        f"{report['macro_recall']:>10.3f}{report['macro_f1']:>10.3f}"
        f"{report['support']:>10d}"
    )
    lines.append(
        f"{'accuracy':<16}{'':>10}{'':>10}{report['accuracy']:>10.3f}"
        f"{report['support']:>10d}"
    )
    return "\n".join(lines)


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: Sequence[str],
    output_path,
    title: str = "Confusion matrix",
) -> None:
    """Save a labelled confusion-matrix heatmap (matplotlib, Agg backend)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=11,
            )

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
