"""Threshold sensitivity for the label-free EAR calibration.

Reads ``experiments/annotated_all/ear/per_frame.csv`` (produced by
``annotated_all_ear_eval.py``) and recomputes frame metrics for several
``alpha`` values. No re-extraction and no target labels are used to pick a
value; the table is a transparency check.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
from pathlib import Path

import numpy as np

from annotated_external_eval import auc, mean_sd, metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EAR_DIR = PROJECT_ROOT / "experiments" / "annotated_all" / "ear"
FOLDS = (1, 2, 3, 4, 5)
MIN_EAR = 0.20
MAX_EAR = 0.28


def load():
    with (EAR_DIR / "per_frame.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fold_metrics(rows, alpha, min_ear, max_ear, source="other_testing"):
    y = [int(row["eye_label"]) for row in rows
         if row["source"] == source and row["eye_label"] not in ("", "None")
         and np.isfinite(float(row["ear"])) and np.isfinite(float(row["ear_baseline"]))]
    pred = [int(float(row["ear"]) < float(np.clip(alpha * float(row["ear_baseline"]),
                                                  min_ear, max_ear)))
            for row in rows
            if row["source"] == source and row["eye_label"] not in ("", "None")
            and np.isfinite(float(row["ear"])) and np.isfinite(float(row["ear_baseline"]))]
    if not y:
        return None
    result = metrics(y, pred)
    result["auc"] = auc(y, [-float(row["ear"]) for row in rows
                            if row["source"] == source
                            and row["eye_label"] not in ("", "None")
                            and np.isfinite(float(row["ear"]))
                            and np.isfinite(float(row["ear_baseline"]))])
    result["n_frames"] = len(y)
    return result


def main() -> None:
    rows = load()
    out = []
    for alpha in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        entry = {"alpha": alpha}
        result = fold_metrics(rows, alpha, MIN_EAR, MAX_EAR)
        for field in ("accuracy", "macro_f1", "f1", "precision", "recall", "auc"):
            entry[f"{field}_mean"], entry[f"{field}_sd"] = mean_sd([result[field]])
        entry["n_frames"] = result["n_frames"]
        out.append(entry)

    with (EAR_DIR / "alpha_sensitivity.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0].keys()))
        writer.writeheader()
        writer.writerows(out)

    lines = [
        "# EAR calibration threshold sensitivity",
        "",
        "Label-free calibration: baseline = 90th percentile of the first 30",
        "samples per video, threshold = clamp(alpha x baseline, 0.20, 0.28).",
        "Values are pooled `other_testing` frames, not selected on target labels.",
        "",
        "| alpha | accuracy | macro-F1 | F1 | precision | recall | AUC |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in out:
        lines.append(
            f"| {row['alpha']:.2f} | "
            f"{row['accuracy_mean']:.3f} ± {row['accuracy_sd']:.3f} | "
            f"{row['macro_f1_mean']:.3f} ± {row['macro_f1_sd']:.3f} | "
            f"{row['f1_mean']:.3f} ± {row['f1_sd']:.3f} | "
            f"{row['precision_mean']:.3f} ± {row['precision_sd']:.3f} | "
            f"{row['recall_mean']:.3f} ± {row['recall_sd']:.3f} | "
            f"{row['auc_mean']:.3f} ± {row['auc_sd']:.3f} |"
        )
    (EAR_DIR / "alpha_sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
