"""Replace the state benchmark's CNN column with the integrated state output.

The AI state benchmark was run on the original dual-crop state stream.  The
integrated pipeline keeps the same state heads, so the AI/rule columns are
still valid; this script only updates the CNN predictions from the final
``dual_frames_integrated_state`` export and regenerates the figure.

Usage::

    venv-agents\\Scripts\\python.exe -m cockpit_decision_engine.update_state_benchmark_integrated
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from . import config
from .evaluate_ai_split import plot_state
from .evaluate_state import _load_csv, score


def main() -> None:
    json_path = config.OUTPUT_DIR / "state_benchmark_test.json"
    csv_path = config.OUTPUT_DIR / "state_benchmark_test.csv"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    rows = payload["rows"]

    cnn_by_target: dict[str, dict[int, str]] = {}
    for key, target in config.AI_TEST_TARGETS.items():
        cnn_by_target[key] = {
            int(row["frame"]): str(row["cnn_state"]).upper()
            for row in _load_csv(target["cnn_csv"])
        }

    for row in rows:
        key = row["target"]
        frame = int(row["frame"])
        row["cnn"] = cnn_by_target.get(key, {}).get(frame, row["cnn"])

    gts = [row["ground_truth"] for row in rows]
    payload["methods"]["cnn"] = score([row["cnn"] for row in rows], gts)
    for key, target_payload in payload.get("per_target", {}).items():
        target_rows = [row for row in rows if row["target"] == key]
        target_gts = [row["ground_truth"] for row in target_rows]
        target_payload["methods"]["cnn"] = score(
            [row["cnn"] for row in target_rows], target_gts
        )

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_state(payload, config.OUTPUT_DIR / "state_comparison_test.png")
    print("Updated state benchmark CNN column from integrated state export.")


if __name__ == "__main__":
    main()
