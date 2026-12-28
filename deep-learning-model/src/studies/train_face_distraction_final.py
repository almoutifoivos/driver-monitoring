"""Train the deployment face-crop distraction head (224x224).

This fits one binary alert/distracted linear head on the cached ``face224``
features, then wraps it with the frozen MobileNetV4 backbone and saves a normal
``DriverStateClassifier`` checkpoint for deployment.

The reported thesis estimate remains the driver-level 5-fold CV; this file is a
deployment fit on all labelled distraction frames.

    python src/studies/train_face_distraction_final.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from config import CROP_MARGIN, IMG_SIZE, PROJECT_ROOT
from model import build_model, save_checkpoint
from utils import describe_device, get_device
from wfml_baseline import train_binary
from wfml_data import load_dense_features, load_manifest

DEFAULT_OUT = PROJECT_ROOT / "checkpoints" / "face_distraction" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")

    rows = load_manifest()
    features, has_row = load_dense_features("face224", len(rows))
    indices = [
        index for index, row in enumerate(rows)
        if row["m_distracted"] and row["v2_valid"] and row.get("face_path") and has_row[index]
    ]
    if not indices:
        raise SystemExit("No distraction rows with cached face224 features.")

    labels = np.asarray([rows[index]["y_distracted"] for index in indices], dtype=np.int64)
    # Early stopping on a regular subset of the same data; the head still sees all rows.
    inner = indices[::10]
    inner_labels = np.asarray([rows[index]["y_distracted"] for index in inner], dtype=np.int64)
    print(f"Rows: {len(indices)} | positives: {int(labels.sum())} "
          f"| inner subset: {len(inner)}")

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
            "source": "face224 cached features, distraction rows, all drivers",
        },
    )
    history_path = Path(path).with_name("training.json")
    history_path.write_text(json.dumps({
        "metrics": metrics,
        "history": history,
        "rows": len(indices),
        "positives": int(labels.sum()),
        "face224_features": True,
    }, indent=2), encoding="utf-8")
    print(f"Wrote {path}")
    print(f"Wrote {history_path}")


if __name__ == "__main__":
    main()
