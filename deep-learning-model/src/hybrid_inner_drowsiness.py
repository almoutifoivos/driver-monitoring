"""Generate inner-validation drowsiness rows for hybrid policy selection.

``drowsiness_realtime/records.csv`` contains only outer-test rows. The
reliability-gated hybrid (RGH) needs inner-validation rows for the
current-decoder CNN-only inner baseline and decoder-selection FA budget, so
this script applies the current frozen primary drowsiness protocol
(``gated_ewma_raw_drowsy_z_yawning_f1_fpr05``) to the inner-validation drivers
of each fold using the existing cached features, trained fold heads and deploy
thresholds.

No threshold is tuned here and no outer-test row is written. The output is
consumed by ``src/rgh_select.py`` only.

Run from the repository root with the deep-learning environment::

    .\\venv-dl\\Scripts\\python.exe deep-learning-model\\src\\hybrid_inner_drowsiness.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path


def _preselect_profile() -> None:
    profile = None
    for index, argument in enumerate(sys.argv):
        if argument == "--profile" and index + 1 < len(sys.argv):
            profile = sys.argv[index + 1]
        elif argument.startswith("--profile="):
            profile = argument.split("=", 1)[1]
    os.environ["WFML_SAMPLING_PROFILE"] = profile or "3fps"


_preselect_profile()

DEEP_SRC = Path(__file__).resolve().parent
if str(DEEP_SRC) not in sys.path:
    sys.path.insert(0, str(DEEP_SRC))

import torch  # noqa: E402

import drowsiness_realtime_eval as dre  # noqa: E402
from utils import describe_device, get_device  # noqa: E402
from wfml_baseline import true_state  # noqa: E402
from wfml_config import (  # noqa: E402
    EWMA_HALF_LIFE_FRAMES,
    FOLDS_PATH,
    PROFILE_SUFFIX,
    PROJECT_ROOT,
    SAMPLE_FPS,
    WARMUP_SECONDS,
)
from wfml_data import load_dense_features, load_manifest  # noqa: E402

DEFAULT_OUT = PROJECT_ROOT / "experiments" / "hybrid" / "inner_drowsiness_records.csv"
FIELDS = [
    "protocol", "fold", "driver", "session", "frame_index", "timestamp", "task",
    "state_true", "state_pred", "p_drowsy", "p_yawning", "y_drowsy", "m_drowsy",
    "y_yawning", "m_yawning", "m_yawning_loose",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("3fps", "10fps"), default="3fps")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = args.out
    deploy_path = (
        PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "results"
        / f"drowsiness_realtime{PROFILE_SUFFIX}" / "deploy_config.json"
    )
    deploy = json.loads(deploy_path.read_text(encoding="utf-8"))
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    device = get_device(args.device)
    print(f"Device: {describe_device(device)} | profile: {dre.SAMPLING_PROFILE}")
    print(f"Deploy thresholds: {deploy_path}")

    rows = load_manifest()
    eye_features, eye_has = load_dense_features("eye224", len(rows))
    mouth_features, mouth_has = load_dense_features("mouth224", len(rows))

    records: list[dict] = []
    for fold in sorted(int(key) for key in folds["folds"]):
        print(f"Fold {fold}: scoring inner-validation drivers", flush=True)
        data = dre.fold_scores(
            fold, rows, folds, eye_features, eye_has,
            mouth_features, mouth_has, device,
        )
        cfg = deploy["folds"][str(fold)]
        warmup = int(cfg.get("warmup_frames", round(WARMUP_SECONDS * SAMPLE_FPS)))
        half_life = float(cfg.get("ewma_half_life_frames", EWMA_HALF_LIFE_FRAMES))
        inner_rows = data["inner_rows"]
        raw_drowsy = dre.transform_scores(
            inner_rows, data["inner_closed"], "raw",
            float(cfg["fallback_mean_drowsy"]), float(cfg["fallback_std_drowsy"]),
            warmup, half_life,
        )
        gate_kind = str(deploy.get("drowsy_z_gate_transform") or "z_expanding")
        gate_transform = "z_ewma" if gate_kind == "ewma" else "z_expanding"
        z_gate = dre.transform_scores(
            inner_rows, data["inner_closed"], gate_transform,
            float(cfg["fallback_mean_drowsy"]), float(cfg["fallback_std_drowsy"]),
            warmup, half_life,
        )
        z_gate_value = deploy.get("drowsy_z_gate")
        z_yawning = dre.transform_scores(
            inner_rows, data["inner_yawn"], "z_expanding",
            float(cfg["fallback_mean_yawning"]), float(cfg["fallback_std_yawning"]),
            warmup, half_life,
        )
        for position, row in enumerate(inner_rows):
            truth = true_state(row)
            if not truth:
                continue
            drowsy_hit = float(raw_drowsy[position]) >= float(cfg["threshold_drowsy"])
            if z_gate_value is not None:
                drowsy_hit = drowsy_hit and (float(z_gate[position]) >= float(z_gate_value))
            yawn_hit = float(z_yawning[position]) >= float(cfg["threshold_yawning"])
            state_pred = "yawning" if yawn_hit else ("drowsy" if drowsy_hit else "alert")
            records.append({
                "protocol": f"inner_{deploy.get('primary_protocol', 'gated_ewma_raw_drowsy_z_yawning_f1_fpr05')}",
                "fold": fold,
                "driver": row["driver"],
                "session": row["session"],
                "frame_index": int(row["frame_index"]),
                "timestamp": float(row["timestamp"]),
                "task": "state",
                "state_true": truth,
                "state_pred": state_pred,
                "p_drowsy": float(raw_drowsy[position]),
                "p_yawning": float(z_yawning[position]),
                "y_drowsy": int(row["y_drowsy"]),
                "m_drowsy": int(row["m_drowsy"]),
                "y_yawning": int(row["y_yawning"]),
                "m_yawning": int(row["m_yawning"]),
                "m_yawning_loose": int(row["m_yawning_loose"]),
            })

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    n_drivers = len({row["driver"] for row in records})
    n_sessions = len({(row["driver"], row["session"]) for row in records})
    print(
        f"Inner drowsiness rows: {len(records)} | drivers: {n_drivers} | "
        f"sessions: {n_sessions} -> {out}"
    )


if __name__ == "__main__":
    main()
