"""Refresh the CNN column of the state benchmark from the integrated export.

The AI/rule columns are kept from the frozen AI run; only the CNN predictions
and the CNN metrics are recomputed from ``dual_frames_integrated_state``.  This
is the step that propagates the clean eye checkpoint and the removal of the
face-state head into the Chapter 4 D1 numbers.

Usage:
    .\\venv-agents\\Scripts\\python.exe -m cockpit_decision_engine.update_state_benchmark_integrated
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from . import config
from .eval_utils import _load_csv, score


OUT_JSON = config.OUTPUT_DIR / "state_benchmark_test.json"
OUT_CSV = config.OUTPUT_DIR / "state_benchmark_test.csv"


def main() -> None:
    payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    rows = payload["rows"]

    cnn_by_target: dict[str, dict[int, str]] = {}
    for key, target in config.AI_TEST_TARGETS.items():
        cnn_csv = Path(target["cnn_csv"])
        cnn_by_target[key] = {
            int(row["frame"]): str(row["cnn_state"]).upper()
            for row in _load_csv(cnn_csv)
        }

    missing = 0
    for row in rows:
        key = row["target"]
        frame = int(row["frame"])
        prediction = cnn_by_target.get(key, {}).get(frame)
        if prediction is None:
            missing += 1
            prediction = "UNKNOWN"
        row["cnn"] = prediction

    gts = [row["ground_truth"] for row in rows]
    payload["methods"]["cnn"] = score([row["cnn"] for row in rows], gts)
    for key, target_payload in payload.get("per_target", {}).items():
        target_rows = [row for row in rows if row["target"] == key]
        target_gts = [row["ground_truth"] for row in target_rows]
        target_payload["methods"]["cnn"] = score(
            [row["cnn"] for row in target_rows], target_gts
        )

    payload["cnn_source"] = "dual_frames_integrated_state (four-head, clean eye split)"
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    cnn = payload["methods"]["cnn"]
    print(
        f"Updated CNN column: acc={cnn['accuracy']:.4f} macro-F1={cnn['macro_f1']:.4f} "
        f"drowsyR={cnn['drowsy_recall']:.4f} yawnR={cnn['yawning_recall']:.4f} "
        f"(missing frames: {missing})"
    )


if __name__ == "__main__":
    main()
