"""Pack each fold's drowsiness and distraction heads into merged checkpoints.

Each merged checkpoint contains all trained heads + deployment configs for one
fold, none of them trained on that fold's test drivers, and reuses the single
frozen MobileNetV4-ConvSmall backbone.
The original checkpoints and evaluation artifacts are not modified.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\merge_driver_models.py
    ..\\venv-dl\\Scripts\\python.exe src\\merge_driver_models.py --folds 1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from unified_driver_model import (
    DISTRACTION_FOLD_DIR,
    FORMAT_VERSION,
    MERGED_DIR,
    UnifiedDriverModel,
)
from wfml_config import MODEL_NAME


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=str, default="1,2,3,4,5",
                        help="Comma-separated fold numbers.")
    parser.add_argument("--out-dir", type=Path, default=MERGED_DIR)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    folds = [int(value.strip()) for value in args.folds.split(",") if value.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for fold in folds:
        model = UnifiedDriverModel.from_checkpoints(fold, args.device)
        path = args.out_dir / f"fold_{fold}.pt"
        model.save_merged_checkpoint(path)
        outputs.append({
            "fold": fold,
            "path": str(path.relative_to(args.out_dir.parent.parent)),
            "drowsiness_thresholds": {
                "drowsy": model.drowsiness_config["threshold_drowsy"],
                "yawning": model.drowsiness_config["threshold_yawning"],
            },
            "distraction_threshold": model.distraction_threshold,
            "distraction_gates": model.distraction_gates,
        })
        print(
            f"fold {fold}: wrote {path} | "
            f"drowsy={model.drowsiness_config['threshold_drowsy']:.2f} "
            f"yawn={model.drowsiness_config['threshold_yawning']:.2f} "
            f"distracted={model.distraction_threshold:.3f} "
            f"gates={[round(value, 3) for value in model.distraction_gates]}"
        )

    card = {
        "format": FORMAT_VERSION,
        "model_name": MODEL_NAME,
        "backbone": "mobilenetv4_conv_small.e2400_r224_in1k (frozen, shared)",
        "crops": ["face224", "eye224", "mouth224"],
        "drowsiness_branch": {
            "heads": ["eye_state", "mouth_yawn"],
            "views": ["eye224", "mouth224"],
            "config_source": "results/drowsiness_realtime/deploy_config.json",
        },
        "distraction_branch": {
            "head": "F6_gated_ebsqrt",
            "views": ["face224", "eye224", "mouth224"],
            "checkpoint_source": (
                DISTRACTION_FOLD_DIR.relative_to(
                    DISTRACTION_FOLD_DIR.parents[1]).as_posix()
                + "/fold_{fold}.pt"
            ),
        },
        "checkpoints": outputs,
    }
    card_path = args.out_dir / "model_card.json"
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(f"wrote {card_path}")


if __name__ == "__main__":
    main()
