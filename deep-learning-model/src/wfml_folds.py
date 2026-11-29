
"""Build and validate the driver-level 5-fold split for all WF-ML arms.

The fold file is created before frame extraction and is shared by:
  * WF-ML (whole frame, 448),
  * the driver-square ablation,
  * the shared-backbone face-crop control,
  * the retrained V2 four-head baseline.

Run from deep-learning-model:
    python src/wfml_folds.py
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from wfml_config import (
    ALL_DRIVERS,
    CATALOG_PATH,
    DMD_DIR,
    DRIVER_FOLDS,
    FOLDS_PATH,
    INNER_VAL_DRIVERS,
)
from wfml_labels import (
    driver_from_path,
    drowsiness_labels,
    load_openlabel,
)


def read_catalog() -> list[dict]:
    with CATALOG_PATH.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def drowsiness_metadata() -> dict[str, dict]:
    metadata: dict[str, dict] = defaultdict(lambda: {
        "recordings": 0,
        "drowsy_frames": 0,
        "yawn_frames": 0,
        "frame_end": 0,
    })
    annotations = sorted(DMD_DIR.glob("g*/*/s*/*_ann_drowsiness.json"))
    if not annotations:
        raise SystemExit(f"No drowsiness annotations under {DMD_DIR}")

    for annotation in annotations:
        data = load_openlabel(annotation)
        driver = driver_from_path(annotation, DMD_DIR)
        eye_label, in_yawn = drowsiness_labels(data, fps=29.76)
        metadata[driver]["recordings"] += 1
        metadata[driver]["drowsy_frames"] += int((eye_label == 1).sum())
        metadata[driver]["yawn_frames"] += int(in_yawn.sum())
        metadata[driver]["frame_end"] += len(eye_label)
    return dict(metadata)


def catalog_metadata(rows: list[dict]) -> dict[str, dict]:
    metadata: dict[str, dict] = defaultdict(lambda: {
        "sessions": 0,
        "distraction_sessions": 0,
        "gaze_sessions": 0,
        "glasses": False,
    })
    for row in rows:
        driver = row["participant"]
        metadata[driver]["sessions"] += 1
        if row.get("ann_distraction"):
            metadata[driver]["distraction_sessions"] += 1
        else:
            metadata[driver]["gaze_sessions"] += 1
        if str(row.get("glasses", "")).lower() == "true":
            metadata[driver]["glasses"] = True
    return dict(metadata)


def build_folds() -> dict:
    catalog = read_catalog()
    gaze = catalog_metadata(catalog)
    drowsy = drowsiness_metadata()

    assigned = [driver for fold in DRIVER_FOLDS.values() for driver in fold]
    duplicates = [driver for driver, count in Counter(assigned).items() if count > 1]
    missing = sorted(set(ALL_DRIVERS) - set(assigned))
    unknown = sorted(set(assigned) - set(ALL_DRIVERS))
    if duplicates or missing or unknown:
        raise SystemExit(
            "Invalid fold assignment: "
            f"duplicates={duplicates}, missing={missing}, unknown={unknown}"
        )

    driver_metadata: dict[str, dict] = {}
    for driver in ALL_DRIVERS:
        info = {
            "glasses": bool(gaze.get(driver, {}).get("glasses", False)),
            "sessions": int(gaze.get(driver, {}).get("sessions", 0)),
            "distraction_sessions": int(gaze.get(driver, {}).get("distraction_sessions", 0)),
            "gaze_sessions": int(gaze.get(driver, {}).get("gaze_sessions", 0)),
            "drowsiness_recordings": int(drowsy.get(driver, {}).get("recordings", 0)),
            "drowsy_frames_native": int(drowsy.get(driver, {}).get("drowsy_frames", 0)),
            "yawn_frames_native": int(drowsy.get(driver, {}).get("yawn_frames", 0)),
        }
        if info["sessions"] == 0:
            raise SystemExit(f"Driver {driver} has no gaze/distraction sessions in the catalog")
        if info["drowsiness_recordings"] == 0 and driver != "gE_28":
            print(f"WARNING: {driver} has no drowsiness recording")
        driver_metadata[driver] = info

    folds: dict[str, dict] = {}
    validation: dict[str, dict] = {}
    driver_to_fold: dict[str, int] = {}

    for fold, drivers in DRIVER_FOLDS.items():
        inner = INNER_VAL_DRIVERS[fold]
        if len(drivers) < 2 or len(drivers) > 3:
            raise SystemExit(f"Fold {fold} has {len(drivers)} test drivers (expected 2-3)")
        overlap = set(drivers) & set(inner)
        if overlap:
            raise SystemExit(f"Fold {fold}: inner-val drivers overlap outer test: {overlap}")
        remaining = set(ALL_DRIVERS) - set(drivers)
        if not set(inner) <= remaining:
            raise SystemExit(f"Fold {fold}: inner-val drivers are not in the training pool")

        for driver in drivers:
            driver_to_fold[driver] = fold

        drowsy_drivers = [d for d in drivers if driver_metadata[d]["drowsiness_recordings"] > 0]
        yawn_drivers = [d for d in drivers if driver_metadata[d]["yawn_frames_native"] > 0]
        distraction_drivers = [d for d in drivers if driver_metadata[d]["distraction_sessions"] > 0]
        inner_drowsy = [d for d in inner if driver_metadata[d]["drowsiness_recordings"] > 0]
        inner_yawn = [d for d in inner if driver_metadata[d]["yawn_frames_native"] > 0]
        inner_distraction = [d for d in inner if driver_metadata[d]["distraction_sessions"] > 0]

        fold_validation = {
            "test_drivers": list(drivers),
            "inner_val_drivers": list(inner),
            "test_drivers_with_drowsiness": drowsy_drivers,
            "test_drivers_with_yawn_frames": yawn_drivers,
            "test_drivers_with_distraction": distraction_drivers,
            "inner_drivers_with_drowsiness": inner_drowsy,
            "inner_drivers_with_yawn_frames": inner_yawn,
            "inner_drivers_with_distraction": inner_distraction,
            "sessions": sum(driver_metadata[d]["sessions"] for d in drivers),
            "glasses_test_drivers": [d for d in drivers if driver_metadata[d]["glasses"]],
        }
        if not drowsy_drivers:
            raise SystemExit(f"Fold {fold} has no outer-test drowsiness driver")
        if not yawn_drivers:
            raise SystemExit(f"Fold {fold} has no outer-test yawn frames")
        if not distraction_drivers:
            raise SystemExit(f"Fold {fold} has no outer-test distraction driver")
        if not inner_drowsy or not inner_yawn or not inner_distraction:
            raise SystemExit(f"Fold {fold} inner validation misses a task: {fold_validation}")

        folds[str(fold)] = {
            "test_drivers": list(drivers),
            "inner_val_drivers": list(inner),
        }
        validation[str(fold)] = fold_validation

    glasses_folds = [int(fold) for fold, info in validation.items()
                     if info["glasses_test_drivers"]]
    if len(glasses_folds) < 3:
        raise SystemExit(f"Glasses drivers are concentrated in too few folds: {glasses_folds}")

    payload = {
        "seed": 42,
        "n_folds": len(folds),
        "drivers": list(ALL_DRIVERS),
        "folds": folds,
        "driver_to_fold": driver_to_fold,
        "driver_metadata": driver_metadata,
        "validation": validation,
        "notes": [
            "Driver-level split: all sessions and frames of a driver stay in one fold.",
            "Multiple recordings per driver stay together.",
            "Glasses is driver-level (any session with glasses=true).",
            "gE_28 has no drowsiness recording; drowsy/yawn metrics do not apply to it.",
            "Inner validation drivers are held out from the outer training set only.",
        ],
    }

    FOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FOLDS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def print_summary(payload: dict) -> None:
    metadata = payload["driver_metadata"]
    print(f"Drivers: {len(payload['drivers'])} | folds: {payload['n_folds']}")
    print(f"{'fold':<5}{'drivers':<28}{'sessions':>9}{'glasses':>9}"
          f"{'drowsy rec':>12}{'yawn frames':>13}")
    for fold, info in payload["validation"].items():
        drivers = ", ".join(info["test_drivers"])
        drowsy_rec = sum(metadata[d]["drowsiness_recordings"] for d in info["test_drivers"])
        yawn = sum(metadata[d]["yawn_frames_native"] for d in info["test_drivers"])
        print(f"{fold:<5}{drivers:<28}{info['sessions']:>9}"
              f"{len(info['glasses_test_drivers']):>9}{drowsy_rec:>12}{yawn:>13}")
    print("\nInner validation:")
    for fold, info in payload["validation"].items():
        print(f"  fold {fold}: {', '.join(info['inner_val_drivers'])}")
    print(f"\nWrote {FOLDS_PATH}")


if __name__ == "__main__":
    print_summary(build_folds())
