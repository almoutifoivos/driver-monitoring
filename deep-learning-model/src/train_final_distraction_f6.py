"""Train and save the final deployment head: F6 gated + event-balanced fusion.

This is an all-driver deployment fit, not a held-out estimate.  The thesis
estimate remains the driver-disjoint 5-fold CV in
``fusion_eventbal_multiseed`` (event recall 0.717, fold SD 0.102, at 0.267,
fold SD 0.092, event FA; seeds 42-46).  The smaller seed-only SD is not the
deployment uncertainty.

The finalist architecture/weighting was selected on pooled unique inner
drivers only (maximum inner event recall at the global inner
``scoped_event_fa30`` threshold, subject to inner event FA <= 0.30); the outer
test folds were used only for the final evaluation.  See
``results/distraction_final/selection.md``.

The checkpoint contains only the three linear view heads and the softmax gate
logits.  Inputs are L2-normalised 1280-d MobileNetV4 features for the
``face224``, ``eye224`` and ``mouth224`` crops.  The frozen backbone and crop
extraction are unchanged.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\train_final_distraction_f6.py
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from distraction_multicrop_fusion import (
    GatedLinearFusion,
    VIEWS,
    VIEW_DIMS,
    event_duration_weights,
    load_dataset,
    train_binary_model,
)
from utils import describe_device, get_device

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "checkpoints" / "distraction_final" / "f6_gated_ebsqrt.pt"
CV_SUMMARY = (PROJECT_ROOT / "experiments" / "whole_frame_multilabel"
              / "results" / "distraction_final" / "summary.csv")
THRESHOLD = 0.592
CV_VARIANT = "F6_gated_ebsqrt"


def stratified_inner(rows: list[dict], labels: np.ndarray, fraction: float,
                     seed: int) -> np.ndarray:
    """Stratified random inner subset for deployment early stopping."""
    rng = np.random.default_rng(seed)
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[(row["driver"], int(labels[index]))].append(index)
    chosen = []
    for indices in groups.values():
        n = max(1, int(round(fraction * len(indices))))
        chosen.extend(rng.choice(indices, size=min(n, len(indices)),
                                 replace=False).tolist())
    return np.asarray(sorted(chosen), dtype=np.int64)


def load_cv_metrics() -> dict:
    """Read the finalist's 5-seed CV row from the saved summary."""
    import csv
    import math
    from collections import defaultdict

    with CV_SUMMARY.open(newline="", encoding="utf-8") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["model"] == CV_VARIANT
            and row["threshold_scope"] == "global"
            and row["operating_point"] == "scoped_event_fa30"
        ]
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_seed[int(row["seed"])].append(row)

    keys = (
        "threshold", "frame_macro_f1", "frame_recall", "frame_fpr", "frame_auc",
        "event_event_recall", "event_within_1s", "event_coverage_50",
        "event_false_alarm_rate", "event_false_alarms_per_min",
    )
    output = {}
    for key in keys:
        values = [float(row[key]) for row in rows
                  if math.isfinite(float(row[key]))]
        if key == "threshold":
            # Threshold is per seed and constant across that seed's folds.
            values = [
                float(np.mean([float(row[key]) for row in seed_rows]))
                for seed_rows in by_seed.values()
            ]
            basis = "seed"
        else:
            basis = "fold"
        output[key] = {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "sd_basis": basis,
        }
    output["seeds"] = sorted(by_seed)
    output["n_folds"] = int(len({int(row["fold"]) for row in rows}))
    output["n_cells"] = int(len(rows))
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--inner-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")

    data = load_dataset()
    rows = data["rows"]
    blocks = data["blocks"]
    y_obs = data["y_obs"]
    y_full = data["y_full"]
    m_scorable = data["m_scorable"]

    indices = np.where(m_scorable == 1)[0]
    if not len(indices):
        raise SystemExit("no scorable distraction rows")
    inner = stratified_inner([rows[i] for i in indices], y_obs[indices],
                             args.inner_fraction, args.seed)
    inner = indices[inner]
    print(f"rows: {len(indices)} | positives: {int(y_obs[indices].sum())} "
          f"| inner: {len(inner)}")

    inputs = [torch.from_numpy(blocks[view]) for view in VIEWS]
    dims = [VIEW_DIMS[view] for view in VIEWS]
    model = GatedLinearFusion(dims, dropout=0.3)
    weights = event_duration_weights(rows, y_full, "inv_sqrt")[indices]
    train_args = SimpleNamespace(
        epochs=args.epochs, batch_size=args.batch_size, patience=args.patience,
        lr=args.lr, weight_decay=args.weight_decay,
    )
    model, info = train_binary_model(
        model, inputs, indices, inner,
        y_obs[indices], y_full[inner], train_args, device,
        fold=0, seed=args.seed, label="final_f6_gated_ebsqrt",
        train_weights=weights,
    )
    model.eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model": "F6_gated_ebsqrt",
        "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
        "views": list(VIEWS),
        "dims": dims,
        "l2_normalize_views": True,
        "threshold": THRESHOLD,
        "weight_mode": "inv_sqrt",
        "target": "y_observable, unobservable-only positives masked",
        "event_rule": "predicted >= 2 frames, truth >= 0.8 s",
        "operating_point": "scoped_event_fa30",
        "scope": "observable-only, 307/813 events",
        "selection": (
            "Selected on pooled unique inner drivers only (max inner event "
            "recall at the global inner scoped_event_fa30 threshold, subject "
            "to inner event FA <= 0.30); outer test folds used only for the "
            "final evaluation. See results/distraction_final/selection.md."
        ),
        "seed": args.seed,
        "training_rows": int(len(indices)),
        "positives": int(y_obs[indices].sum()),
        "inner_rows": int(len(inner)),
        "best_epoch": int(info["best_epoch"]),
        "inner_auc": float(info["inner_auc"]),
        "gates": [float(value) for value in model.gate_values()],
        "cv": load_cv_metrics(),
        "note": ("All-driver deployment fit. Threshold 0.592 is the mean "
                 "global inner scoped_event_fa30 threshold from the 5-seed CV; "
                 "use the CV result as the held-out estimate."),
    }
    torch.save(checkpoint, args.out)
    model_card = {key: value for key, value in checkpoint.items()
                  if key != "state_dict"}
    (args.out.with_name("model_card.json")).write_text(
        json.dumps(model_card, indent=2, default=float), encoding="utf-8")
    (args.out.with_name("training.json")).write_text(
        json.dumps(info, indent=2, default=float), encoding="utf-8")
    print(f"Wrote {args.out}")
    print(f"Wrote {args.out.with_name('model_card.json')}")
    print(f"Wrote {args.out.with_name('training.json')}")


if __name__ == "__main__":
    main()
