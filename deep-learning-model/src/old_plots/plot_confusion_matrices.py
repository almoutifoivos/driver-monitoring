"""Confusion matrices for the corrected state results and the distraction branch.

State and distraction both use per-session normalised predictions (the reported
condition), with raw state predictions kept as a reference.

Outputs under results/normalized_eval/confusion/:
  - summary_state_norm.png/.pdf     2x2: state (norm) and distraction (norm)
  - state_{arm}_norm.png/.pdf       individual pooled state panels
  - state_{arm}_raw.png/.pdf        raw reference
  - distraction_{arm}.png/.pdf
  - per_driver_state_{arm}_norm.png/.pdf
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wfml_config import RESULTS_DIR
from wfml_metrics import multiclass_report

NORM_DIR = RESULTS_DIR / "normalized_eval"
OUT_DIR = NORM_DIR / "confusion"
ARMS = ["wfml", "v2"]
NAMES = {"wfml": "Whole frame CNN", "v2": "Multi crop CNN"}
SLUGS = {"wfml": "whole_frame", "v2": "multi_crop"}
STATE_CLASSES = ("alert", "drowsy", "yawning")
DISTRACTION_CLASSES = ("alert", "distracted")


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def matrix_from(records, truth_field, pred_field, labels):
    index = {name: i for i, name in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for row in records:
        matrix[index[row[truth_field]], index[row[pred_field]]] += 1
    return matrix


def report(matrix, labels):
    return multiclass_report(
        [i for i in range(len(labels)) for _ in range(int(matrix[i].sum()))],
        [j for i in range(len(labels)) for j in range(len(labels))
         for _ in range(int(matrix[i, j]))],
        labels,
    )


def panel(axis, matrix, labels, title):
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float),
                           where=row_sums > 0)
    axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels(labels, fontsize=9)
    axis.set_yticklabels(labels, fontsize=9)
    axis.set_xlabel("Predicted", fontsize=9)
    axis.set_ylabel("True", fontsize=9)
    axis.set_title(title, fontsize=10.5, fontweight="bold")
    for i in range(len(labels)):
        for j in range(len(labels)):
            count = int(matrix[i, j])
            pct = 100.0 * normalized[i, j]
            color = "white" if normalized[i, j] > 0.55 else "black"
            axis.text(j, i, f"{count}\n{pct:.1f}%", ha="center", va="center",
                      fontsize=8, color=color)


def metrics_title(matrix, labels, prefix) -> str:
    report_ = multiclass_report(
        [i for i in range(len(labels)) for _ in range(int(matrix[i].sum()))],
        [j for i in range(len(labels)) for j in range(len(labels))
         for _ in range(int(matrix[i, j]))],
        labels,
    )
    return (f"{prefix}\nacc={report_['accuracy']:.3f}  "
            f"macro-F1={report_['macro_f1']:.3f}  n={int(matrix.sum())}")


def save(figure, stem):
    figure.savefig(OUT_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    figure.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)
    print(f"  {stem}.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = {arm: load_csv(NORM_DIR / f"records_{arm}.csv") for arm in ARMS}

    state_norm = {arm: matrix_from(records[arm], "state_true", "pred_norm", STATE_CLASSES)
                  for arm in ARMS}
    state_raw = {arm: matrix_from(records[arm], "state_true", "pred_raw", STATE_CLASSES)
                 for arm in ARMS}

    distraction = {}
    fixed_path = NORM_DIR / "distraction_threshold" / "records.csv"
    for arm in ARMS:
        matrix = np.zeros((2, 2), dtype=np.int64)
        if fixed_path.is_file():
            for row in load_csv(fixed_path):
                if row["arm"] != arm:
                    continue
                matrix[int(row["y"]), 1 if row["pred_z_bal"] == "distracted" else 0] += 1
        else:
            normalized = NORM_DIR / f"distraction_records_{arm}.csv"
            if normalized.is_file():
                index = {name: i for i, name in enumerate(DISTRACTION_CLASSES)}
                for row in load_csv(normalized):
                    matrix[int(row["y_distracted"]), index[row["pred_norm"]]] += 1
            else:
                rows = [r for r in load_csv(RESULTS_DIR / f"predictions_{arm}.csv")
                        if r["task"] == "distraction" and int(r["m_distracted"]) == 1]
                for row in rows:
                    matrix[int(row["y_distracted"]), int(row["distracted_pred"])] += 1
        distraction[arm] = matrix

    print("Writing pooled matrices")
    # 2x2 summary: state (normalised) top, distraction bottom.
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 9.5))
    panel(axes[0, 0], state_norm["wfml"], STATE_CLASSES,
          metrics_title(state_norm["wfml"], STATE_CLASSES, "Whole frame CNN state (normalised, pooled)"))
    panel(axes[0, 1], state_norm["v2"], STATE_CLASSES,
          metrics_title(state_norm["v2"], STATE_CLASSES, "Multi crop CNN state (normalised, pooled)"))
    panel(axes[1, 0], distraction["wfml"], DISTRACTION_CLASSES,
          metrics_title(distraction["wfml"], DISTRACTION_CLASSES,
                        "Whole frame CNN distraction (norm + BalAcc, pooled)"))
    panel(axes[1, 1], distraction["v2"], DISTRACTION_CLASSES,
          metrics_title(distraction["v2"], DISTRACTION_CLASSES,
                        "Multi crop CNN distraction (norm + BalAcc, pooled)"))
    figure.suptitle("Confusion matrices (rows = true, columns = predicted)", fontsize=13,
                    fontweight="bold")
    figure.text(0.5, 0.01,
                "Pooled matrices. State uses per-session normalised predictions and an F1 "
                "threshold; distraction uses per-session normalisation with a balanced-accuracy "
                "threshold. Per-driver state matrices are in the appendix. "
                "Cell text: count / row-normalised percentage.",
                ha="center", va="bottom", fontsize=8.5, color="#444444")
    figure.tight_layout(rect=(0, 0.03, 1, 0.96))
    save(figure, "summary_state_norm")

    for arm in ARMS:
        for condition, matrix in (("norm", state_norm[arm]), ("raw", state_raw[arm])):
            figure, axis = plt.subplots(figsize=(6.2, 5.4))
            panel(axis, matrix, STATE_CLASSES,
                  metrics_title(matrix, STATE_CLASSES,
                                f"{NAMES[arm]} — state ({condition}, pooled)"))
            figure.tight_layout()
            save(figure, f"state_{SLUGS[arm]}_{condition}")

        figure, axis = plt.subplots(figsize=(5.6, 5.0))
        panel(axis, distraction[arm], DISTRACTION_CLASSES,
              metrics_title(distraction[arm], DISTRACTION_CLASSES,
                            f"{NAMES[arm]} - distraction (norm + BalAcc, pooled)"))
        figure.tight_layout()
        save(figure, f"distraction_{SLUGS[arm]}")

    print("Writing per-driver state matrices")
    for arm in ARMS:
        drivers = sorted({r["driver"] for r in records[arm]})
        columns = 4
        rows = int(np.ceil(len(drivers) / columns))
        figure, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.9 * rows))
        axes = np.atleast_1d(axes).ravel()
        for axis, driver in zip(axes, drivers):
            subset = [r for r in records[arm] if r["driver"] == driver]
            matrix = matrix_from(subset, "state_true", "pred_norm", STATE_CLASSES)
            report_ = multiclass_report(
                [STATE_CLASSES.index(r["state_true"]) for r in subset],
                [STATE_CLASSES.index(r["pred_norm"]) for r in subset],
                STATE_CLASSES,
            )
            panel(axis, matrix, STATE_CLASSES,
                  f"{driver}  acc={report_['accuracy']:.2f}")
        for axis in axes[len(drivers):]:
            axis.axis("off")
        figure.suptitle(f"{NAMES[arm]} — per-driver state confusion (normalised)",
                        fontsize=13, fontweight="bold")
        figure.tight_layout(rect=(0, 0, 1, 0.96))
        save(figure, f"per_driver_state_{SLUGS[arm]}_norm")

    for arm in ARMS:
        print(f"\n{arm} state norm:\n{state_norm[arm]}")
        print(f"{arm} distraction:\n{distraction[arm]}")


if __name__ == "__main__":
    main()
