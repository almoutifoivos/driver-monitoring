"""The live rule system must reproduce the reported offline predictions."""

from __future__ import annotations

import csv
import math
import re
import sys
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from hybrid.rule_live import (  # noqa: E402
    MouthActivityMonitor,
    RuleBasedSystem,
    fold_for_video,
)

OUTPUTS = ROOT / "deep-learning-model" / "outputs" / "rule_based_cv"
MANIFEST = (
    ROOT / "deep-learning-model" / "experiments" / "whole_frame_multilabel"
    / "manifest.csv"
)
PREDICTIONS = OUTPUTS / "distraction" / "head_pose_predictions.csv"


def _float(raw: object) -> float:
    return float(raw) if raw not in ("", None) else math.nan


def replay(cache: Path, fold: int, **options) -> dict:
    system = RuleBasedSystem(fold, **options)
    outputs = {}
    with cache.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            ear, mar = _float(row["ear"]), _float(row["mar"])
            found = (
                bool(int(row["face_found"])) if "face_found" in row
                else math.isfinite(ear)
            )
            outputs[int(row["frame"])] = system.update(
                float(row["time_s"]), face_found=found, ear=ear, mar=mar,
                yaw=_float(row["yaw"]), pitch=_float(row["pitch"]),
            )
    return outputs


def true_state(row: dict) -> str | None:
    """Same label definition as ``rgh_common.true_state``."""
    if int(float(row["m_yawning"])) and int(float(row["y_yawning"])):
        return "yawning"
    if int(float(row["m_drowsy"])):
        return "drowsy" if int(float(row["y_drowsy"])) else "alert"
    return None


def cache_name(driver: str, session: str) -> str:
    stem = re.sub(r"_rgb_ann_drowsiness$", "", session.rsplit("/", 1)[-1])
    return f"{driver}__{re.sub(r'[^0-9A-Za-z]+', '_', stem).strip('_')}.csv"


class LiveRuleTests(unittest.TestCase):
    def test_fold_for_video(self) -> None:
        self.assertEqual(fold_for_video("x/gA_1_s5_2019-03-14_rgb_face.mp4"), 1)
        self.assertEqual(fold_for_video("gB_9_s1_2019_rgb_face.mp4"), 4)
        self.assertIsNone(fold_for_video("my_drive.mp4"))

    def test_mouth_hold_and_reset(self) -> None:
        mouth = MouthActivityMonitor(5.0, 0.7, 0.0)
        for index in range(330):
            self.assertFalse(mouth.update(index / 30, 0.2))
        self.assertTrue(mouth.update(11.0, 0.8))
        self.assertTrue(mouth.update(11.5, 0.2))
        self.assertFalse(mouth.update(11.8, 0.2))
        self.assertTrue(mouth.update(12.0, 0.8))
        self.assertFalse(mouth.update(12.1, math.nan))
        self.assertFalse(mouth.update(12.2, 0.2))

    def test_mouth_is_not_a_distraction_cue(self) -> None:
        for fold in range(1, 6):
            system = RuleBasedSystem(fold, fps=30.0)
            earlier_rule = RuleBasedSystem(fold, fps=30.0, mouth_cue=True)
            self.assertFalse(any("mouth" in name for name in system.params))
            ours, theirs = [], []
            for index in range(600):  # neutral for 15 s, then a talking mouth
                mar = 0.05 if index < 450 or index % 10 < 5 else 0.5
                signals = dict(face_found=True, ear=0.3, mar=mar, yaw=0.0, pitch=0.0)
                ours.append(system.update(index / 30, **signals))
                theirs.append(earlier_rule.update(index / 30, **signals))
            self.assertFalse(any(o.distracted or o.mouth_active for o in ours))
            self.assertTrue(any(o.mouth_active for o in theirs))
            # The mouth still drives the yawning branch in the same way.
            self.assertEqual([(o.state, o.p_yawning) for o in ours],
                             [(o.state, o.p_yawning) for o in theirs])

    def test_short_glance_does_not_linger_at_3fps(self) -> None:
        for fold in range(1, 6):
            system = RuleBasedSystem(fold, fps=30.0, sample_every=10)
            wait = system.params["pose_dwell_s"] + system.params["pose_hold_s"]
            outputs = [system.update(i / 3, face_found=True, ear=0.3, mar=0.05,
                                     yaw=80.0 if i == 30 else 0.0, pitch=0.0)
                       for i in range(60)]
            late = [output.distracted for i, output in enumerate(outputs)
                    if (i - 30) / 3 > wait + 1 / 3]
            self.assertFalse(any(late))

    def test_face_loss_is_distraction(self) -> None:
        system = RuleBasedSystem(4, fps=30.0)
        wait = round(system.params["pose_dwell_s"] * 30)
        outputs = [system.update(i / 30, face_found=False)
                   for i in range(wait + 3)]
        self.assertFalse(any(output.distracted for output in outputs[:wait - 1]))
        self.assertTrue(outputs[-1].distracted and outputs[-1].face_lost)
        self.assertEqual(outputs[-1].state, "alert")

    @unittest.skipUnless(MANIFEST.is_file() and (OUTPUTS / "native").is_dir(),
                         "drowsiness caches not available")
    def test_drowsiness_matches_reported_matrix(self) -> None:
        with MANIFEST.open(newline="", encoding="utf-8") as handle:
            rows = [r for r in csv.DictReader(handle)
                    if r["annotation_type"] == "drowsiness"
                    and float(r["v2_valid"]) == 1]
        sessions = defaultdict(list)
        for row in rows:
            sessions[(row["driver"], row["session"])].append(row)
        names = ("alert", "drowsy", "yawning")
        matrix = [[0] * 3 for _ in names]
        for (driver, session), items in sessions.items():
            outputs = replay(OUTPUTS / "native" / cache_name(driver, session),
                             fold_for_video(session.rsplit("/", 1)[-1]))
            for row in items:
                label = true_state(row)
                if label is None:
                    continue
                truth = names.index(label)
                state = outputs[int(float(row["frame_index"]))].state
                matrix[truth][names.index(state)] += 1
        print("\nlive drowsiness matrix", matrix)
        reported = [[5081, 38, 83], [252, 799, 6], [35, 4, 540]]
        # The live decoder also steps on sampled frames that have no label, so
        # only the two-sample smoothing of fold 4 may differ, by a few frames.
        for live_row, reported_row in zip(matrix, reported):
            self.assertEqual(sum(live_row), sum(reported_row))
            for live, expected in zip(live_row, reported_row):
                self.assertLessEqual(abs(live - expected), 10)

    @unittest.skipUnless(PREDICTIONS.is_file(), "distraction CSV not available")
    def test_distraction_matches_reported_predictions(self) -> None:
        # One driver per fold keeps this quick; every fold's thresholds are used.
        drivers = {"gA_1", "gC_14", "gE_29", "gB_9", "gB_6"}
        sessions = defaultdict(list)
        with PREDICTIONS.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["driver"] in drivers:
                    sessions[(row["driver"], row["session"])].append(row)
        folds = set()
        for (driver, session), items in sessions.items():
            fold = int(items[0]["fold"])
            folds.add(fold)
            outputs = replay(
                OUTPUTS / "distraction" / "native" / cache_name(driver, session),
                fold)
            for row in items:
                self.assertEqual(
                    int(outputs[int(row["frame_index"])].distracted),
                    int(row["state_pred"]), (session, row["frame_index"]))
        print("\nfolds checked", sorted(folds))


if __name__ == "__main__":
    unittest.main()
