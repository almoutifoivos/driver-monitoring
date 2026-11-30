"""Validate the WF-ML manifest and folds before training."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from wfml_config import FOLDS_PATH, MANIFEST_PATH, PROJECT_ROOT, SUMMARY_PATH


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise SystemExit(f"Missing manifest: {MANIFEST_PATH}. Run wfml_prepare.py first.")
    if not FOLDS_PATH.is_file():
        raise SystemExit(f"Missing folds: {FOLDS_PATH}. Run wfml_folds.py first.")

    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    print(f"Manifest: {MANIFEST_PATH}")
    print(f"Rows: {len(rows)} | sessions: {len({r['session'] for r in rows})} | "
          f"drivers: {len({r['driver'] for r in rows})}")

    problems: list[str] = []

    duplicates = Counter((r["session"], r["frame_index"]) for r in rows)
    duplicate_count = sum(1 for value in duplicates.values() if value > 1)
    if duplicate_count:
        problems.append(f"{duplicate_count} duplicate (session, frame) keys")

    expected_fold = {str(k): int(v) for k, v in folds["driver_to_fold"].items()}
    for row in rows:
        if expected_fold.get(row["driver"]) != int(row["fold"]):
            problems.append(
                f"driver {row['driver']} in fold {row['fold']} but folds.json says "
                f"{expected_fold.get(row['driver'])}"
            )
            break

    for row in rows[:: max(1, len(rows) // 300)]:
        for field in ("path", "eye_path", "mouth_path", "face_path"):
            value = row.get(field, "")
            if value and not (PROJECT_ROOT / value).is_file():
                problems.append(f"missing {field}: {value}")
                break

    per_fold: dict[str, dict] = defaultdict(Counter)
    per_driver: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        fold = row["fold"]
        driver = row["driver"]
        per_fold[fold]["rows"] += 1
        per_driver[driver]["rows"] += 1
        per_fold[fold]["v2_valid"] += int(row["v2_valid"])
        per_driver[driver]["v2_valid"] += int(row["v2_valid"])
        for target, mask in (
            ("y_drowsy", "m_drowsy"),
            ("y_yawning", "m_yawning"),
            ("y_yawning", "m_yawning_loose"),
            ("y_distracted", "m_distracted"),
        ):
            if int(row[mask]) == 1:
                per_fold[fold][f"{target}__{mask}"] += int(row[target])
                per_driver[driver][f"{target}__{mask}"] += int(row[target])
        if int(row["m_state"]) == 1 and row["annotation_type"] != "drowsiness":
            problems.append("m_state=1 on a non-drowsiness row")
        if int(row["m_distraction"]) == 1 and row["annotation_type"] == "drowsiness":
            problems.append("m_distraction=1 on a drowsiness row")

    print("\nPer fold:")
    print(f"{'fold':<5}{'drivers':<24}{'rows':>8}{'v2':>8}{'drowsy':>8}"
          f"{'yawn':>7}{'yawn_loose':>11}{'distracted':>11}")
    for fold in sorted(per_fold, key=int):
        drivers = sorted({r["driver"] for r in rows if r["fold"] == fold})
        values = per_fold[fold]
        print(f"{fold:<5}{','.join(drivers):<24}{values['rows']:>8}{values['v2_valid']:>8}"
              f"{values['y_drowsy__m_drowsy']:>8}{values['y_yawning__m_yawning']:>7}"
              f"{values['y_yawning__m_yawning_loose']:>11}"
              f"{values['y_distracted__m_distracted']:>11}")
        for key in ("y_drowsy__m_drowsy", "y_yawning__m_yawning",
                    "y_distracted__m_distracted"):
            if values[key] == 0:
                problems.append(f"fold {fold} has no positives for {key}")

    print("\nPer driver:")
    for driver in sorted(per_driver):
        values = per_driver[driver]
        print(f"  {driver:<8} rows={values['rows']:>6} v2={values['v2_valid']:>6} "
              f"drowsy={values['y_drowsy__m_drowsy']:>5} "
              f"yawn={values['y_yawning__m_yawning']:>4} "
              f"yawn_loose={values['y_yawning__m_yawning_loose']:>5} "
              f"distracted={values['y_distracted__m_distracted']:>6}")

    if problems:
        print("\nPROBLEMS:")
        for problem in sorted(set(problems)):
            print(f"  - {problem}")
        raise SystemExit(1)
    print("\nValidation OK")


if __name__ == "__main__":
    main()
