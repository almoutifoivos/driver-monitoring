"""Distraction thresholds that never use the drivers they are tested on.

The multi-seed CV run picks one "global" threshold from the pooled inner
drivers of all five folds.  Most of those drivers are test drivers of another
fold, so that threshold has seen the test data.  This script replaces it for
the held-out evaluation.

For every seed and outer fold, the thresholds are selected on all drivers that
are not in the fold's test set:

* the fold's two inner drivers, scored by the fold model (saved CV scores);
* its training drivers, scored by a 5-group cross-fit inside the training set,
  so no driver is scored by a model trained on that driver.

No test driver of the fold is used to train these models or to pick the
threshold.  The selection rules are those of ``select_thresholds``.

The deployed threshold (0.592) is not changed here: the deployed model is
trained on all drivers and has no test fold.

Output: ``results/distraction_final/nested_thresholds.json`` and the scores
used for the selection in ``nested_dev_scores.npz``.

Run from ``deep-learning-model`` before ``build_final_distraction_report.py``::

    ..\\venv-dl\\Scripts\\python.exe src\\distraction_nested_threshold.py
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from wfml_config import FOLDS_PATH, RESULTS_DIR

MODEL = "F6_gated_ebsqrt"
SEEDS = (42, 43, 44, 45, 46)
FOLDS = (1, 2, 3, 4, 5)
GROUPS = 5
EPOCHS = 20
FINAL_RESULTS = RESULTS_DIR / "distraction_final"
PREDICTIONS = FINAL_RESULTS / "predictions.csv"
THRESHOLDS = FINAL_RESULTS / "nested_thresholds.json"
SCORES = FINAL_RESULTS / "nested_dev_scores.npz"


def load_inner_scores() -> dict[tuple[int, int], list[dict]]:
    """Saved fold-model scores of each fold's own inner drivers."""
    output: dict[tuple[int, int], list[dict]] = {}
    with PREDICTIONS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["variant"] != MODEL or row["split"] != "inner":
                continue
            output.setdefault((int(row["seed"]), int(row["fold"])), []).append({
                "driver": row["driver"],
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "y_distracted": int(row["y_distracted"]),
                "p_smooth": float(row["p_smooth"]),
            })
    return output


@lru_cache(maxsize=1)
def load_inputs() -> dict:
    """Features, labels and saved scores, loaded once per worker process."""
    import torch

    import rgh_crossfit as cf
    from distraction_multicrop_fusion import make_scorable

    torch.set_num_threads(1)
    data = cf.load_dataset()
    rows = data["rows"]
    return {
        "data": data,
        "rows": rows,
        "scorable": make_scorable(rows, data["m_scorable"], data["y_unobs"]),
        "weights": cf.event_duration_weights(rows, data["y_full"], "inv_sqrt"),
        "blocks": [torch.from_numpy(np.ascontiguousarray(data["blocks"][view]))
                   for view in cf.VIEWS],
        "drivers": np.asarray([row["driver"] for row in rows], dtype=object),
        "folds": json.loads(FOLDS_PATH.read_text(encoding="utf-8")),
        "inner_scores": load_inner_scores(),
    }


def run_fold(job: tuple[int, int]) -> tuple[int, int, dict, list[dict]]:
    """Cross-fit one fold's training drivers and select its thresholds."""
    import torch

    import rgh_crossfit as cf
    from distraction_multicrop_fusion import WINDOW
    from distraction_scoped_threshold_eval import select_thresholds

    seed, fold = job
    inputs = load_inputs()
    data, rows, drivers = inputs["data"], inputs["rows"], inputs["drivers"]
    blocks, weights = inputs["blocks"], inputs["weights"]
    device = torch.device("cpu")
    trainable = data["m_scorable"] == 1
    # The saved inner scores cover scorable, observable frames only.
    scored = trainable & (data["y_unobs"] == 0)

    split = cf.fold_driver_splits(inputs["folds"], fold)
    dev = list(inputs["inner_scores"][(seed, fold)])
    for group, held_out in enumerate(
            cf.nested_driver_groups(split["train"], GROUPS)):
        fit_drivers = sorted(set(split["train"]) - set(held_out))
        fit = np.where(np.isin(drivers, fit_drivers) & trainable)[0]
        model = cf.train_f6_nested(
            blocks, fit, data["y_obs"], weights[fit], epochs=EPOCHS,
            seed_value=seed + fold * 100 + group, device=device)
        index = np.where(np.isin(drivers, held_out) & scored)[0]
        group_rows = [rows[int(i)] for i in index]
        raw = cf.predict_binary(model, blocks, index, device)
        smooth = cf.smooth_by_session(group_rows, raw, WINDOW)
        dev += [{
            "driver": row["driver"],
            "session": row["session"],
            "frame_index": int(row["frame_index"]),
            "timestamp": float(row["timestamp"]),
            "y_distracted": int(data["y_full"][int(i)]),
            "p_smooth": float(score),
        } for i, row, score in zip(index, group_rows, smooth)]

    used = sorted({row["driver"] for row in dev})
    if used != sorted(split["train"] + split["inner"]):
        raise SystemExit(f"seed {seed} fold {fold}: wrong drivers {used}")
    if set(used) & set(split["test"]):
        raise SystemExit(f"seed {seed} fold {fold}: test driver in selection")
    chosen = {**select_thresholds(dev, inputs["scorable"]), "drivers": used}
    return seed, fold, chosen, [{**row, "seed": seed, "fold": fold} for row in dev]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    started = time.time()
    document: dict = {MODEL: {str(seed): {} for seed in SEEDS}}
    records: list[dict] = []
    jobs = [(seed, fold) for seed in SEEDS for fold in FOLDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for seed, fold, chosen, rows in pool.map(run_fold, jobs):
            document[MODEL][str(seed)][str(fold)] = chosen
            records += rows
            print(f"seed {seed} fold {fold}: "
                  f"{chosen['scoped_event_fa30']:.2f} from "
                  f"{len(chosen['drivers'])} drivers "
                  f"({time.time() - started:.0f}s)", flush=True)

    THRESHOLDS.write_text(json.dumps(document, indent=2), encoding="utf-8")
    np.savez_compressed(SCORES, **{
        key: np.asarray([row[key] for row in records])
        for key in ("seed", "fold", "driver", "session", "frame_index",
                    "y_distracted", "p_smooth")
    })
    print(f"Wrote {THRESHOLDS}")


if __name__ == "__main__":
    main()
