"""Train the final deployed face-crop head on the observable target.

This is step 1 of ``distraction_data_efficiency_plan.md``.  Unlike the old
deployment fit, it trains on all 14 drivers, uses ``y_observable`` and masks
unobservable-only positives out of the loss.  The old checkpoint is left
untouched; the new one is written under ``checkpoints/face_distraction_observable``.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\train_face_distraction_observable_final.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from config import CROP_MARGIN, IMG_SIZE, PROJECT_ROOT
from model import build_model, save_checkpoint
from utils import describe_device, get_device
from wfml_baseline import train_binary
from wfml_data import load_dense_features, load_manifest

DEFAULT_OUT = PROJECT_ROOT / "checkpoints" / "face_distraction_observable" / "best.pt"
AUX_PATH = (PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
            / "distraction_improve" / "aux_labels.csv")


def load_aux() -> dict[tuple[str, int], tuple[int, int]]:
    lookup = {}
    with AUX_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            lookup[(row["session"], int(row["frame_index"]))] = (
                int(row["y_observable"]), int(row["m_scorable"]))
    return lookup


def stratified_inner(rows: list[dict], labels: np.ndarray, fraction: float,
                     seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[(row["driver"], int(labels[index]))].append(index)
    chosen = []
    for indices in groups.values():
        n = max(1, int(round(fraction * len(indices))))
        chosen.extend(rng.choice(indices, size=min(n, len(indices)), replace=False).tolist())
    return np.asarray(sorted(chosen), dtype=np.int64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-fraction", type=float, default=0.10)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")

    rows = load_manifest()
    features, has_row = load_dense_features("face224", len(rows))
    aux = load_aux()

    indices = []
    missing_aux = 0
    for index, row in enumerate(rows):
        if not (row["m_distracted"] and row["v2_valid"] and row.get("face_path")
                and has_row[index]):
            continue
        values = aux.get((row["session"], int(row["frame_index"])))
        if values is None:
            missing_aux += 1
            continue
        y_observable, m_scorable = values
        if not m_scorable:
            # Unobservable-only positive: mask it out of the loss.
            continue
        indices.append(index)
    if not indices:
        raise SystemExit("No observable distraction rows with cached face224 features.")

    labels = np.asarray([aux[(rows[i]["session"], int(rows[i]["frame_index"]))][0]
                         for i in indices], dtype=np.int64)
    inner = stratified_inner([rows[i] for i in indices], labels,
                             args.inner_fraction, args.seed)
    inner = np.asarray([indices[i] for i in inner], dtype=np.int64)
    inner_labels = np.asarray([aux[(rows[i]["session"], int(rows[i]["frame_index"]))][0]
                               for i in inner], dtype=np.int64)

    print(f"Rows: {len(indices)} | positives: {int(labels.sum())} "
          f"| inner subset: {len(inner)} | missing aux: {missing_aux}")

    head, history, metrics = train_binary(
        features[indices], labels,
        features[inner], inner_labels,
        args=SimpleNamespace(
            epochs=args.epochs, batch_size=args.batch_size,
            patience=args.patience, seed=args.seed,
        ),
        device=device,
        negative_name="alert", positive_name="distracted",
    )

    model = build_model(num_classes=2, freeze_base=True)
    model.head.load_state_dict(head.state_dict())
    model.to(device)
    model.eval()
    path = save_checkpoint(
        args.out,
        model,
        class_names=("alert", "distracted"),
        img_size=IMG_SIZE,
        crop_margin=CROP_MARGIN,
        metrics={
            "rows": len(indices),
            "positives": int(labels.sum()),
            "inner_rows": len(inner),
            "train": metrics,
            "target": "y_observable, unobservable-only positives masked",
            "source": "face224 cached features, observable distraction, all 14 drivers",
            "missing_aux": missing_aux,
        },
    )
    history_path = Path(path).with_name("training.json")
    history_path.write_text(json.dumps({
        "metrics": metrics,
        "history": history,
        "rows": len(indices),
        "positives": int(labels.sum()),
        "inner_rows": len(inner),
        "target": "y_observable",
        "masked_unobservable_only": True,
    }, indent=2), encoding="utf-8")
    print(f"Wrote {path}")
    print(f"Wrote {history_path}")


if __name__ == "__main__":
    main()
