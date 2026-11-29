"""Train the final all-driver WF-ML checkpoint after cross-validation.

This model is for deployment/demo only. The reported estimate is the driver-level
5-fold cross-validation, not this fit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from wfml_config import (
    CHECKPOINT_DIR,
    DROPOUT,
    EPOCHS,
    FOLDS_PATH,
    GRAD_CLIP_NORM,
    HEAD_LR,
    LABEL_NAMES,
    POS_WEIGHT_MAX,
    POS_WEIGHT_MIN,
    RESULTS_DIR,
    SEED,
    WEIGHT_DECAY,
)
from wfml_data import load_dense_features, load_manifest, target_matrix
from wfml_model import build_head, save_head_checkpoint
from utils import describe_device, get_device, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit the final all-driver WF-ML checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--view", type=str, default="whole448")
    parser.add_argument("--epochs", type=int, default=0,
                        help="0 = median best epoch from the CV summary.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def primary_indices(rows: list[dict]) -> list[int]:
    return [
        index for index, row in enumerate(rows)
        if row["v2_valid"] == 1 and row["face_path"]
        and (row["m_drowsy"] or row["m_yawning"] or row["m_distracted"])
    ]


def pos_weights(targets: np.ndarray, masks: np.ndarray) -> np.ndarray:
    weights = np.ones(targets.shape[1], dtype=np.float32)
    for label in range(targets.shape[1]):
        valid = masks[:, label] > 0
        positives = float(targets[valid, label].sum()) if valid.any() else 0.0
        negatives = float(valid.sum()) - positives
        if positives > 0:
            weights[label] = np.clip(negatives / positives, POS_WEIGHT_MIN, POS_WEIGHT_MAX)
    return weights


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")

    rows = load_manifest()
    features, has_view = load_dense_features(args.view, len(rows))
    indices = [index for index in primary_indices(rows) if has_view[index]]
    x = features[indices]
    targets, masks = target_matrix([rows[index] for index in indices])
    weights = pos_weights(targets, masks)
    print(f"Final WF-ML fit on {len(indices)} frames from "
          f"{len({rows[i]['driver'] for i in indices})} drivers")
    print(f"pos_weight: {weights.round(3).tolist()}")

    cv_summary_path = RESULTS_DIR / "training_wfml.json"
    thresholds = {"drowsy": 0.5, "yawning": 0.5, "distracted": 0.5}
    best_epochs = []
    if cv_summary_path.is_file():
        cv_summary = json.loads(cv_summary_path.read_text(encoding="utf-8"))
        thresholds = cv_summary.get("thresholds_mean", thresholds)
        best_epochs = [int(info["training"]["best_epoch"])
                       for info in cv_summary["folds"].values()]
    epochs = args.epochs or (int(np.median(best_epochs)) if best_epochs else EPOCHS)
    print(f"Epochs: {epochs} | thresholds: {thresholds}")

    seed_everything(SEED)
    head = build_head(feature_dim=x.shape[1], num_labels=3, dropout=DROPOUT).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=HEAD_LR, weight_decay=WEIGHT_DECAY)
    pos_weight = torch.tensor(weights, dtype=torch.float32, device=device)

    X = torch.from_numpy(x)
    y = torch.from_numpy(targets)
    m = torch.from_numpy(masks)
    n = len(X)
    for epoch in range(1, epochs + 1):
        head.train()
        permutation = torch.randperm(n)
        running = 0.0
        for start in range(0, n, args.batch_size):
            index = permutation[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = head(X[index].to(device))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, y[index].to(device), reduction="none", pos_weight=pos_weight,
            )
            loss = (loss * m[index].to(device)).sum() / m[index].to(device).sum().clamp(min=1.0)
            loss.backward()
            if GRAD_CLIP_NORM:
                torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            running += float(loss.item()) * len(index)
        print(f"  epoch {epoch:02d}/{epochs:02d} | loss {running / max(n, 1):.4f}")

    output_path = CHECKPOINT_DIR / "wfml_final" / "best.pt"
    save_head_checkpoint(
        output_path,
        head,
        feature_dim=x.shape[1],
        label_names=LABEL_NAMES,
        feature_view=args.view,
        img_size=448,
        thresholds=thresholds,
        fold=None,
        train_drivers=sorted({rows[i]["driver"] for i in indices}),
        pos_weight=weights.tolist(),
        best_epoch=epochs,
        metrics={"rows": len(indices), "drivers": len({rows[i]['driver'] for i in indices})},
    )
    metadata = {
        "checkpoint": str(output_path),
        "view": args.view,
        "rows": len(indices),
        "drivers": sorted({rows[i]["driver"] for i in indices}),
        "epochs": epochs,
        "thresholds": thresholds,
        "pos_weight": weights.tolist(),
        "note": "Final deployment fit. The reported estimate is driver-level 5-fold CV.",
    }
    (CHECKPOINT_DIR / "wfml_final" / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Final checkpoint -> {output_path}")


if __name__ == "__main__":
    main()
