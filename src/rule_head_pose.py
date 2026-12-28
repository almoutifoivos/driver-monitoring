"""Distraction branch of the EAR/MAR system: head pose only.

``distracted = head turned (yaw or pitch from solvePnP) OR face lost``.  A lost
face counts because the detector also loses the face when the head turns away.
The mouth is not used.

Yaw, pitch, dwell and hold are chosen for each fold on its non-test drivers: the
most events found with an event false-alarm rate of at most 0.30, on visible and
mixed events.  This is the head-pose-only search that ``src/rule_pose_mouth.py``
already ran as its reference, and the script stops if it does not find the same
settings again.  They are written to ``head_pose_rule.json`` before the fold's
test drivers are scored.

The reported predictions come from the live system (``hybrid/rule_live.py``) and
must equal the offline rule on every frame.

Run from the repository root with the rule-based environment::

    .\\venv\\Scripts\\python.exe src\\rule_head_pose.py
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import rule_pose_mouth as rpm
from rule_pose_mouth import rdc
from hybrid.alarm import selection_scoring

MODEL = "rule_head_pose_perfold"
RULE_PATH = rdc.DEFAULT_OUT / "head_pose_rule.json"
REPORT_PATH = rdc.DEFAULT_OUT / "head_pose_report.md"
PREDICTIONS_PATH = rdc.PREDICTIONS_DIR / "head_pose_predictions.csv"
NAMES = ("yaw_threshold", "pitch_threshold", "pose_dwell_s", "pose_hold_s")


@selection_scoring(mixed=True)
def select(scorer: rpm.Scorer, drivers: set[str]) -> dict:
    """Head-pose settings of one fold and their result on ``drivers``."""
    params = rpm.select_pose(scorer, drivers)
    ids = scorer.session_ids(drivers)
    prediction = scorer.pose(params)
    recall, false_alarms = scorer.event_rates(prediction, ids)
    frame = scorer.frame(prediction, scorer.row_mask(ids))
    return {
        "params": params,
        "selection": {
            "event_recall": recall, "event_false_alarm_rate": false_alarms,
            "macro_f1": frame["macro_f1"], "recall": frame["recall"],
            "fpr": frame["fpr"],
        },
    }


def main() -> None:
    started = time.time()
    folds, sessions = rpm.load_sessions()
    scorer = rpm.Scorer(sessions)
    rpm.fill_pose_grid(scorer)
    fold_ids = sorted(int(key) for key in folds["folds"])
    tests = {fold: set(folds["folds"][str(fold)]["test_drivers"])
             for fold in fold_ids}

    # ---- Selection on the non-test drivers ----
    choices = {fold: select(scorer, set(folds["drivers"]) - tests[fold])
               for fold in fold_ids}
    earlier = json.loads(rpm.RULE_PATH.read_text(encoding="utf-8"))["folds"]
    for fold, choice in choices.items():
        expected = earlier[str(fold)]["selection"]["pose_only_params"]
        if list(choice["params"]) != expected:
            raise SystemExit(f"fold {fold}: selected {choice['params']}, but the "
                             f"earlier head-pose-only search gave {expected}")
    RULE_PATH.write_text(json.dumps(rdc.jsonable({
        "format": "rule_head_pose_v1",
        "model": MODEL,
        "rule": "head turned (yaw or pitch) OR face lost",
        "protocol": (
            "Per-fold thresholds selected on the non-test drivers only; written "
            "before the fold's test drivers were scored."
        ),
        "criteria": {
            "objective": "max event recall, then frame macro-F1",
            "event_fa_budget": rpm.EVENT_FA_BUDGET,
            "events": "visible and mixed",
        },
        "folds": {
            str(fold): {
                "test_drivers": sorted(tests[fold]),
                "params": dict(zip(NAMES, choice["params"])),
                "selection": choice["selection"],
            }
            for fold, choice in choices.items()
        },
    }), indent=2) + "\n", encoding="utf-8")
    print(f"frozen thresholds -> {RULE_PATH} ({time.time() - started:.0f} s)")

    # ---- Outer evaluation with the live system ----
    offline = np.zeros(len(scorer.truth), dtype=bool)
    for fold in fold_ids:
        mask = scorer.row_mask(scorer.session_ids(tests[fold]))
        offline[mask] = scorer.pose(choices[fold]["params"])[mask]
    with ProcessPoolExecutor(max_workers=rpm.JOBS) as pool:
        live = np.concatenate(list(pool.map(rpm.live_decisions, [
            (s.fold, s.cache_path, [int(row["frame_index"]) for row in s.rows], False)
            for s in sessions])))
    if not np.array_equal(live, offline):
        raise SystemExit(f"live and offline differ on {(live != offline).sum()} frames")
    print(f"check: live and offline agree on all {len(live)} frames")

    categories, predictions = rpm.category_rows(
        scorer, live, rpm._load_annotation_masks(), MODEL)
    rdc.write_csv(PREDICTIONS_PATH, predictions, list(predictions[0]))
    pooled = scorer.full(live, range(len(sessions)))
    per_fold = {fold: scorer.full(live, scorer.session_ids(tests[fold]))
                for fold in fold_ids}

    def across(part: int, key: str) -> str:
        return rpm.mean_sd([result[part][key] for result in per_fold.values()])

    lines = [
        "# EAR/MAR system, distraction branch: head pose only",
        "",
        "`distracted = head turned (yaw or pitch) OR face lost`. The mouth is not "
        "used. Thresholds are selected per fold on non-test drivers only (most "
        f"events with event FA <= {rpm.EVENT_FA_BUDGET:.2f}) and frozen in "
        "`head_pose_rule.json`. The live system gives the same decision as the "
        "offline rule on every frame.",
        "",
        "## Outer test folds",
        "", *rpm.METRIC_HEADER,
        rpm.metric_row("Head pose only, pooled", *pooled),
        "",
        "| | Accuracy | Macro-F1 | Recall | FPR | Event recall | Within 1 s | Event FA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        "| Mean ± SD over 5 folds | " + " | ".join(
            [across(0, key) for key in ("accuracy", "macro_f1", "recall", "fpr")]
            + [across(1, key) for key in ("event_recall", "event_within_1s",
                                          "event_false_alarm_rate")]) + " |",
        "",
        "## Per fold",
        "",
        "| Fold | Test drivers | Yaw | Pitch | Dwell (s) | Hold (s) | Macro-F1 | "
        "Recall | FPR | Event recall | Event FA |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fold, (frame, event) in per_fold.items():
        yaw, pitch, dwell, hold = choices[fold]["params"]
        lines.append(
            f"| {fold} | {', '.join(sorted(tests[fold]))} | {yaw:.0f} | {pitch:.0f} | "
            f"{dwell} | {hold} | {frame['macro_f1']:.3f} | {frame['recall']:.3f} | "
            f"{frame['fpr']:.3f} | {event['event_recall']:.3f} | "
            f"{event['event_false_alarm_rate']:.3f} |")
    lines += [
        "",
        "## Recall by DMD category (categories overlap)",
        "",
        "Frame recall here counts alarms only (2 rows in a row).",
        "",
        "| Category | Positive frames | Frame recall | Events | Event recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in sorted(categories.items(),
                            key=lambda item: -item[1]["positive_frames"]):
        recall = f"{row['frame_recall']:.3f}" if row["positive_frames"] else "-"
        lines.append(f"| {name} | {row['positive_frames']} | {recall} | "
                     f"{row['events']} | {row['event_recall']:.3f} |")
    lines += [
        "",
        "## Limits",
        "",
        "- Distraction without a head turn, such as talking or a phone call with "
        "the face forward, is mostly missed.",
        "- Outer DMD folds were inspected in earlier development; external data is "
        "still needed.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[4:]))
    print(f"Wrote {REPORT_PATH}\nWrote {PREDICTIONS_PATH} "
          f"({time.time() - started:.0f} s)")


if __name__ == "__main__":
    main()
