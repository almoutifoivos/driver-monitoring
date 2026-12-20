"""Save the five held-out distraction models behind the offline tables.

The 5-fold CV run (``distraction_multicrop_fusion.py``) saved its scores but
not its models.  This script repeats the seed-42 part of that run in the same
order, so the random state is the same, and saves ``F6_gated_ebsqrt`` for each
fold.  The live system loads the model of the fold that held a driver out.

Each model is checked against the saved CV scores before anything is written.
A mismatch stops the script.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\train_fold_distraction_f6.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from distraction_multicrop_fusion import (
    VARIANTS,
    VIEW_DIMS,
    WINDOW,
    build_model,
    event_duration_weights,
    fold_indices,
    load_dataset,
    predict_binary,
    train_binary_model,
)
from wfml_config import FOLDS_PATH, RESULTS_DIR
from wfml_metrics import smooth_by_session

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "checkpoints" / "distraction_folds"
FINAL_RESULTS = RESULTS_DIR / "distraction_final"
MODEL = "F6_gated_ebsqrt"
# The CV run trained F0 first; it uses the random state before F6 starts.
VARIANT_ORDER = ("F0_face_linear", MODEL)
SEED = 42
OPERATING_POINT = "scoped_event_fa30"
FOLDS = (1, 2, 3, 4, 5)
# Same settings as the CV run.
TRAIN_ARGS = SimpleNamespace(
    head_hidden=0, dropout=0.3, epochs=20, patience=4, batch_size=1024,
    lr=1e-3, weight_decay=1e-2,
)


def saved_scores() -> dict[tuple[int, str, int], tuple[float, float]]:
    """Saved CV test scores: (fold, session, frame) -> (raw, smoothed)."""
    output = {}
    with (FINAL_RESULTS / "predictions.csv").open(
            newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row["variant"] == MODEL and int(row["seed"]) == SEED
                    and row["split"] == "test"):
                output[(int(row["fold"]), row["session"],
                        int(row["frame_index"]))] = (
                    float(row["p_raw"]), float(row["p_smooth"]))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tolerance", type=float, default=1e-4,
                        help="Largest allowed score difference from the CV run.")
    args = parser.parse_args()
    device = torch.device("cpu")

    data = load_dataset()
    rows, blocks = data["rows"], data["blocks"]
    y_full, y_obs = data["y_full"], data["y_obs"]
    trainable, unobservable = data["m_scorable"] == 1, data["y_unobs"] == 1
    fold_doc = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    thresholds = json.loads(
        (FINAL_RESULTS / "nested_thresholds.json").read_text(encoding="utf-8")
    )[MODEL][str(SEED)]
    weights = event_duration_weights(rows, y_full, "inv_sqrt")
    saved = saved_scores()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    checkpoints: dict[int, dict] = {}
    checks = []
    for name in VARIANT_ORDER:
        config = VARIANTS[name]
        views = list(config["views"])
        dims = [VIEW_DIMS[view] for view in views]
        inputs = [torch.from_numpy(blocks[view]) for view in views]
        for fold in FOLDS:
            train, inner, test = fold_indices(rows, fold_doc, fold)
            train = train[trainable[train]]
            inner = inner[trainable[inner] & ~unobservable[inner]]
            model, info = train_binary_model(
                build_model(config["fusion"], dims, TRAIN_ARGS), inputs,
                train, inner, y_obs[train], y_full[inner], TRAIN_ARGS, device,
                fold, SEED, name,
                train_weights=weights[train] if "weight_mode" in config else None)
            if name != MODEL:
                continue

            raw = predict_binary(model, inputs, test, device)
            test_rows = [rows[i] for i in test]
            smooth = smooth_by_session(test_rows, raw, WINDOW)
            expected = np.array([
                saved[(fold, row["session"], int(row["frame_index"]))]
                for row in test_rows])
            threshold = float(thresholds[str(fold)][OPERATING_POINT])
            split = fold_doc["folds"][str(fold)]
            train_drivers = sorted({rows[i]["driver"] for i in train})
            used = set(train_drivers) | set(split["inner_val_drivers"])
            if used & set(split["test_drivers"]):
                raise SystemExit(f"fold {fold}: a test driver was used in training")
            checks.append({
                "fold": fold,
                "test_rows": len(test),
                "max_raw_difference": float(np.abs(raw - expected[:, 0]).max()),
                "max_smooth_difference": float(
                    np.abs(smooth - expected[:, 1]).max()),
                "changed_decisions": int(np.sum(
                    (smooth >= threshold) != (expected[:, 1] >= threshold))),
            })
            checkpoints[fold] = {
                "model": MODEL,
                "fold": fold,
                "state_dict": {key: value.cpu()
                               for key, value in model.state_dict().items()},
                "views": views,
                "dims": dims,
                "l2_normalize_views": True,
                "threshold": threshold,
                "operating_point": OPERATING_POINT,
                "seed": SEED,
                "train_drivers": train_drivers,
                "inner_drivers": sorted(split["inner_val_drivers"]),
                "test_drivers": sorted(split["test_drivers"]),
                "best_epoch": int(info["best_epoch"]),
                "inner_auc": float(info["inner_auc"]),
                "gates": [float(value) for value in model.gate_values()],
            }

    for check in checks:
        print(check)
    if max(check["max_raw_difference"] for check in checks) > args.tolerance:
        raise SystemExit("scores differ from the saved CV run; nothing was saved")

    args.out.mkdir(parents=True, exist_ok=True)
    for fold, checkpoint in checkpoints.items():
        torch.save(checkpoint, args.out / f"fold_{fold}.pt")
    card = {
        "note": "Held-out fold models of the offline distraction tables.",
        "match_with_cv_scores": checks,
        "folds": {str(fold): {key: value for key, value in checkpoint.items()
                              if key != "state_dict"}
                  for fold, checkpoint in checkpoints.items()},
    }
    (args.out / "model_card.json").write_text(
        json.dumps(card, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
