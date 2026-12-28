"""Video-level bootstrap confidence intervals for the EAR branch.

The EAR row has no DMD-fold variability (there are no learned fold-dependent
parameters), so the table reports a 95% bootstrap interval over the 47 held-out
videos instead of a fold SD.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from annotated_external_eval import auc, metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EAR_DIR = PROJECT_ROOT / "experiments" / "annotated_all" / "ear"
ITERATIONS = 500
SEED = 0


def main() -> None:
    frame = pd.read_csv(EAR_DIR / "per_frame.csv")
    frame = frame[
        (frame["source"] == "other_testing")
        & frame["eye_label"].notna()
        & frame["ear"].notna()
    ].copy()
    videos = sorted(frame["video"].unique())
    rng = np.random.default_rng(SEED)
    values = {key: [] for key in
              ("accuracy", "macro_f1", "f1", "precision", "recall", "auc")}
    for _ in range(ITERATIONS):
        picked = rng.choice(videos, len(videos), replace=True)
        sample = pd.concat([frame[frame["video"] == video] for video in picked])
        y = sample["eye_label"].astype(int).tolist()
        pred = sample["ear_calibrated"].astype(int).tolist()
        entry = metrics(y, pred)
        entry["auc"] = auc(y, (-sample["ear"]).tolist())
        for key in values:
            values[key].append(entry[key])

    rows = []
    for key, samples in values.items():
        lower, upper = np.percentile(samples, [2.5, 97.5])
        rows.append({
            "metric": key,
            "mean": float(np.mean(samples)),
            "ci_low": float(lower),
            "ci_high": float(upper),
        })
    with (EAR_DIR / "bootstrap_ci.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {EAR_DIR / 'bootstrap_ci.csv'}")


if __name__ == "__main__":
    main()
