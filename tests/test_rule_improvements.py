from __future__ import annotations

import csv
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np  # noqa: E402

from dual_metrics import (  # noqa: E402
    distraction_dual_metrics,
    drowsiness_dual_metrics,
)
from hybrid import (  # noqa: E402
    DISTRACTION_RULE_FEATURES,
    DROWSINESS_RULE_FEATURES,
    CausalPoseCalibrator,
    DistractionMonitor,
    DistractionRuleFeatureExtractor,
    DistractionThresholds,
    DrowsinessMonitor,
    DrowsinessRuleFeatureExtractor,
    DrowsinessThresholds,
    PoseCalibrationFallback,
    RelativeDistractionMonitor,
    ears_from_landmarks,
    ear_from_landmarks,
)
from hybrid.features import CausalScalarCalibrator  # noqa: E402
from metrics.ear import eyes_closed_from_ear, mean_ear  # noqa: E402
from rule_engine import RuleThresholds, simulate_arrays  # noqa: E402

DISTRACTION_CACHE = (
    ROOT / "deep-learning-model" / "outputs" / "rule_based_cv"
    / "distraction" / "native"
)
FEATURE_STORE = (
    ROOT / "deep-learning-model" / "experiments" / "hybrid" / "rgh" / "features"
)


def _float(raw: object) -> float:
    return float(raw) if raw not in ("", None) else float("nan")


class EarUnificationTests(unittest.TestCase):
    def _landmarks(self):
        landmarks = [(0.0, 0.0)] * 468
        # Left eye nearly closed: small vertical opening.
        left = [
            (33, 0.20, 0.40), (160, 0.25, 0.395), (158, 0.35, 0.395),
            (133, 0.40, 0.40), (153, 0.35, 0.405), (144, 0.25, 0.405),
        ]
        # Right eye wide open: large vertical opening.
        right = [
            (362, 0.60, 0.40), (385, 0.65, 0.35), (387, 0.75, 0.35),
            (263, 0.80, 0.40), (373, 0.75, 0.45), (380, 0.65, 0.45),
        ]
        for index, x, y in left + right:
            landmarks[index] = (x, y)
        return landmarks

    def test_one_eye_below_one_above_uses_mean_everywhere(self):
        landmarks = self._landmarks()
        left, right = ears_from_landmarks(landmarks)
        self.assertLess(left, 0.15)
        self.assertGreater(right, 0.15)
        mean_value = ear_from_landmarks(landmarks)
        self.assertAlmostEqual(mean_value, mean_ear(left, right), places=12)
        threshold = (left + right) / 2.0 + 0.01
        expected_closed = eyes_closed_from_ear(mean_value, threshold)
        self.assertTrue(expected_closed)
        # The old live/batch both-eyes rule would have disagreed.
        self.assertFalse(left < threshold and right < threshold)

        # Offline simulate_arrays uses the mean EAR decision.
        thresholds = RuleThresholds(
            ear=threshold, mar=0.6, yawn_duration_s=1.0,
            microsleep_duration_s=-1.0, perclos=1.0, perclos_window_s=10.0,
        )
        states = simulate_arrays(
            [0], [0.0], [mean_value], [0.2], thresholds, fps=30.0
        )
        self.assertEqual(str(states[0]), "drowsy")

        # Streaming monitor uses the exact same mean-ear decision.
        monitor = DrowsinessMonitor(
            DrowsinessThresholds(
                ear=threshold, mar=0.6, yawn_duration_s=1.0,
                microsleep_duration_s=-1.0, perclos=1.0,
                perclos_window_s=10.0,
            ),
            fps=30.0,
        )
        signal = monitor.update(0.0, mean_value, 0.2)
        self.assertEqual(signal.eyes_closed, expected_closed)
        self.assertEqual(signal.state, "drowsy")
        # With the same mean EAR, simulate_arrays and monitor agree.
        self.assertEqual(str(states[0]), signal.state)

    def test_native_cache_schema_and_replay_unchanged(self):
        cache_files = sorted(DISTRACTION_CACHE.glob("*.csv"))
        if not cache_files:
            self.skipTest("native distraction cache not available")
        path = sorted((ROOT / "deep-learning-model" / "outputs"
                       / "rule_based_cv" / "native").glob("*.csv"))
        if not path:
            self.skipTest("native drowsiness cache not available")
        with path[0].open(encoding="utf-8") as handle:
            header = next(csv.reader(handle))
        # New caches write the per-eye columns; existing legacy caches remain readable.
        self.assertIn("ear", header)


class PoseCalibrationTests(unittest.TestCase):
    def test_calibration_is_strictly_causal(self):
        samples = [
            (i * 0.1, True, 10.0 + 0.2 * math.sin(i * 0.3),
             5.0 + 0.1 * math.cos(i * 0.2))
            for i in range(200)
        ]
        cut = 120
        full = CausalPoseCalibrator(warmup_s=5.0, min_samples=30)
        partial = CausalPoseCalibrator(warmup_s=5.0, min_samples=30)
        snapshot_at_cut = None
        for i, (t, face, yaw, pitch) in enumerate(samples):
            full.update(t, face, yaw, pitch)
            if i == cut:
                snapshot_at_cut = full.snapshot(t)
            if i <= cut:
                partial.update(t, face, yaw, pitch)
        self.assertIsNotNone(snapshot_at_cut)
        a = snapshot_at_cut
        b = partial.snapshot(samples[cut][0])
        for key in ("calibration_ready", "calibration_progress", "yaw_center",
                    "pitch_center", "yaw_scale", "pitch_scale"):
            va, vb = a[key], b[key]
            if isinstance(va, float) and isinstance(vb, float):
                self.assertAlmostEqual(va, vb, places=12, msg=key)
            else:
                self.assertEqual(va, vb, msg=key)

    def test_missing_faces_never_change_or_reset_baseline(self):
        calibrator = CausalPoseCalibrator(warmup_s=2.0, min_samples=10)
        for i in range(30):
            calibrator.update(i * 0.1, True, 10.0 + 0.05 * (i % 3), 5.0)
        self.assertTrue(calibrator.ready)
        before = calibrator.snapshot(3.0)
        # Missing face frames must not update or reset the calibrator.
        for i in range(10):
            calibrator.update(3.1 + i * 0.1, False, 90.0, -90.0)
        after = calibrator.snapshot(4.0)
        self.assertTrue(calibrator.ready)
        self.assertAlmostEqual(before["yaw_center"], after["yaw_center"], places=12)
        self.assertAlmostEqual(before["pitch_center"], after["pitch_center"], places=12)
        # Brief face loss does not reset the warm-up once ready.
        calibrator.update(4.1, True, 10.1, 5.0)
        self.assertTrue(calibrator.ready)

    def test_warmup_fallback_before_first_valid_pose(self):
        fallback = PoseCalibrationFallback(
            yaw_center=12.0, pitch_center=-3.0, yaw_scale=4.0,
            pitch_scale=3.0, abs_yaw=(1.0, 5.0, 10.0),
            abs_pitch=(0.5, 2.0, 6.0),
        )
        calibrator = CausalPoseCalibrator(
            warmup_s=10.0, min_samples=30, fallback=fallback
        )
        # Session starts without a face for a while.
        for i in range(5):
            self.assertFalse(calibrator.update(i * 0.1, False, 999.0, 999.0))
        state = calibrator.snapshot(0.5)
        self.assertEqual(state["yaw_center"], 12.0)
        self.assertEqual(state["pitch_center"], -3.0)
        self.assertEqual(state["yaw_scale"], 4.0)
        self.assertFalse(calibrator.ready)
        features = calibrator.calibration_features(
            0.5, 16.0, -1.0, pose_ok=True
        )
        self.assertAlmostEqual(features["yaw_z"], (16.0 - 12.0) / 4.0)
        self.assertAlmostEqual(features["pitch_z"], (-1.0 + 3.0) / 3.0)
        self.assertGreaterEqual(features["abs_yaw_warmup_rank"], 0.0)
        # Once valid pose frames arrive, expanding median replaces the fallback.
        calibrator.update(1.0, True, 20.0, 2.0)
        state = calibrator.snapshot(1.0)
        self.assertAlmostEqual(state["yaw_center"], 20.0)
        self.assertAlmostEqual(state["pitch_center"], 2.0)

    def test_relative_monitor_and_extractor_calibrated_pose_match(self):
        cache_files = sorted(DISTRACTION_CACHE.glob("*.csv"))
        if not cache_files:
            self.skipTest("native distraction cache not available")
        with cache_files[0].open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        rows = rows[:180]
        thresholds = DistractionThresholds(yaw=40.0, pitch=20.0, duration_s=0.5)
        monitor = RelativeDistractionMonitor(thresholds, grace_frames=10)
        extractor = DistractionRuleFeatureExtractor(thresholds, grace_frames=10)
        compared = 0
        for row in rows:
            time_s = float(row["time_s"])
            face = bool(int(float(row.get("face_found", 0) or 0)))
            yaw = _float(row.get("yaw"))
            pitch = _float(row.get("pitch"))
            signal = monitor.update(time_s, face, yaw, pitch)
            snapshot = extractor.update(
                time_s, face, yaw, pitch, emit=True
            )
            if snapshot is None:
                continue
            if face and math.isfinite(yaw) and math.isfinite(pitch):
                self.assertAlmostEqual(
                    snapshot["yaw_rel_calibrated"], signal.yaw_relative,
                    places=10,
                )
                self.assertAlmostEqual(
                    snapshot["pitch_rel_calibrated"], signal.pitch_relative,
                    places=10,
                )
                self.assertEqual(snapshot["calibration_ready"],
                                 float(signal.calibration_ready))
                compared += 1
        self.assertGreater(compared, 20)

    def test_relative_monitor_thresholds_and_dwell(self):
        thresholds = DistractionThresholds(yaw=10.0, pitch=10.0, duration_s=0.2)
        monitor = RelativeDistractionMonitor(
            thresholds, grace_frames=3,
            calibration_fallback=PoseCalibrationFallback(
                yaw_center=100.0, pitch_center=0.0, yaw_scale=2.5,
                pitch_scale=2.5,
            ),
        )
        # Raw yaw 100 is far above the absolute 10 deg threshold but has zero
        # relative pose: online calibration must prevent a false alarm.
        for i in range(10):
            signal = monitor.update(i * 0.1, True, 100.0, 0.0)
            self.assertFalse(signal.pose_distracted)
        # Relative +13 deg held > 0.2 s triggers the dwell.
        for i in range(10, 16):
            signal = monitor.update(i * 0.1, True, 113.0, 0.0)
        self.assertTrue(signal.pose_distracted)
        self.assertTrue(signal.yaw_high)


class TemporalRuleHoldTests(unittest.TestCase):
    def test_hold_extends_alarm_after_trigger_without_lookahead(self):
        from rule_distraction_cv import simulate_distraction
        times = [i / 30.0 for i in range(60)]
        face = [1] * 60
        yaw = [0.0] * 60
        pitch = [0.0] * 60
        # One short high excursion around frames 10..22, then neutral.
        for i in range(10, 23):
            yaw[i] = 50.0
        base = simulate_distraction(
            times, face, yaw, pitch, 40.0, 20.0, 0.25, 10, hold_s=0.0
        )
        held = simulate_distraction(
            times, face, yaw, pitch, 40.0, 20.0, 0.25, 10, hold_s=0.67
        )
        self.assertTrue(base.any())
        self.assertTrue(held.any())
        # Hold only extends the alarm after the same trigger point.
        self.assertTrue((held | base).sum() >= base.sum())
        first_base = int(np.argmax(base))
        first_held = int(np.argmax(held))
        self.assertEqual(first_base, first_held)
        self.assertGreater(held.sum(), base.sum())
        # Truncating future frames cannot change earlier decisions.
        cut = 25
        truncated = simulate_distraction(
            times[:cut], face[:cut], yaw[:cut], pitch[:cut],
            40.0, 20.0, 0.25, 10, hold_s=0.67,
        )
        self.assertEqual(held[:cut].tolist(), truncated.tolist())

    def test_distraction_monitor_hold_s_matches_offline_and_face_loss_resets(self):
        from rule_distraction_cv import simulate_distraction
        times = [i / 30.0 for i in range(50)]
        face = [1] * 50
        yaw = [0.0] * 50
        pitch = [0.0] * 50
        for i in range(8, 18):
            yaw[i] = 50.0
        face[30] = 0
        thresholds = DistractionThresholds(
            yaw=40.0, pitch=20.0, duration_s=0.25, hold_s=0.67
        )
        monitor = DistractionMonitor(thresholds, grace_frames=10)
        actual = []
        for t, f, y, p in zip(times, face, yaw, pitch):
            signal = monitor.update(t, bool(f), y, p)
            actual.append(bool(signal.pose_distracted))
        offline = simulate_distraction(
            times, face, yaw, pitch, 40.0, 20.0, 0.25, 10, hold_s=0.67
        )
        self.assertEqual(actual, offline.tolist())
        # Missing face resets hold/dwell state (no held pose alarm during gap).
        self.assertFalse(actual[30])


class DualMetricTests(unittest.TestCase):
    def _distraction_rows(self):
        rows = []
        n = 18
        truth = [0] * n
        for i in range(1, 5):
            truth[i] = 1       # event 1: partly visible
        for i in range(11, 15):
            truth[i] = 1       # event 2: never visible
        visible = [False] * n
        visible[1] = True
        visible[2] = True
        for i in range(n):
            rows.append({
                "driver": "d1", "session": "s1", "frame_index": i,
                "timestamp": i / 3.0, "y_distracted": truth[i],
                "m_scorable": 1, "y_unobservable": 0,
            })
        prediction = np.zeros(n, dtype=bool)
        # Event 1: alarm only on non-visible frames inside the event.
        prediction[3] = True
        prediction[4] = True
        # Alert episode frames 5..9 (>=0.8 s): fallback alarm on no-face frames.
        prediction[5] = True
        prediction[6] = True
        # Event 2: alarm on unseen event frames (full detection).
        prediction[12] = True
        prediction[13] = True
        return rows, prediction, visible

    def test_distraction_full_vs_visible_and_unseen_accounting(self):
        rows, prediction, visible = self._distraction_rows()
        metrics = distraction_dual_metrics(
            rows, prediction, None, visibility=visible
        )
        self.assertEqual(metrics["rows"], 18)
        self.assertEqual(metrics["visible_rows"], 2)
        self.assertEqual(metrics["frames_total"], 18)
        self.assertEqual(metrics["frames_visible"], 2)
        self.assertEqual(metrics["frames_no_face"], 16)
        self.assertEqual(metrics["scoped_events"], 2)
        self.assertEqual(metrics["events_total_scoped"], 2)
        self.assertEqual(metrics["events_with_visible_frames"], 1)
        self.assertEqual(metrics["events_unseen"], 1)
        self.assertEqual(metrics["events_unseen_detected_full"], 1)
        self.assertEqual(metrics["events_missed_due_to_not_seen"], 0)
        self.assertEqual(metrics["detected"], 2)  # full score detects both
        self.assertEqual(metrics["event_recall"], 1.0)
        # Visible-only detection must ignore alarms on no-face frames.
        self.assertEqual(metrics["visible_detected"], 0)
        self.assertEqual(metrics["visible_event_recall"], 0.0)
        self.assertAlmostEqual(metrics["full_vs_visible_recall_delta"], 1.0)
        # No-face fallback alarm on the alert episode is attributed separately.
        self.assertEqual(metrics["visible_false_alarms"], 0)
        self.assertEqual(metrics["no_face_fallback_false_alarms"], 1)
        self.assertEqual(metrics["false_alarms"], 1)

    def test_distraction_visible_score_excludes_unseen_events(self):
        rows, prediction, visible = self._distraction_rows()
        # Detecting event 1 on a visible frame makes visible recall 1/1.
        prediction[1] = True
        prediction[2] = True
        metrics = distraction_dual_metrics(
            rows, prediction, None, visibility=visible
        )
        self.assertEqual(metrics["visible_scoped_events"], 1)
        self.assertEqual(metrics["visible_detected"], 1)
        self.assertEqual(metrics["visible_event_recall"], 1.0)
        self.assertEqual(metrics["events_unseen"], 1)

    def test_drowsiness_dual_and_missed_due_to_not_seen(self):
        n = 15
        rows = []
        states = ["alert"] * n
        visible = [True] * n
        for i in range(n):
            y_drowsy = 1 if 1 <= i <= 4 else 0
            y_yawning = 1 if 7 <= i <= 10 else 0
            rows.append({
                "driver": "d1", "session": "s1", "frame_index": i,
                "timestamp": i / 3.0,
                "y_drowsy": y_drowsy, "m_drowsy": 1,
                "y_yawning": y_yawning, "m_yawning": y_yawning,
                "m_yawning_loose": y_yawning,
                "m_state": 1, "y_yawning_loose": y_yawning,
            })
        for i in range(7, 11):
            visible[i] = False
        for i in range(2, 5):  # three in a row: the drowsy alarm rule
            states[i] = "drowsy"
        # Unseen yawn event is never predicted -> missed due to not seen.
        metrics = drowsiness_dual_metrics(rows, states, visibility=visible)
        self.assertEqual(metrics["frames_total"], n)
        self.assertEqual(metrics["frames_visible"], n - 4)
        self.assertEqual(metrics["frames_no_face"], 4)
        self.assertEqual(metrics["drowsy_events_total_scoped"], 1)
        self.assertEqual(metrics["drowsy_events_with_visible_frames"], 1)
        self.assertEqual(metrics["drowsy_events_unseen"], 0)
        self.assertEqual(metrics["yawning_events_unseen"], 1)
        self.assertEqual(metrics["events_unseen"], 1)
        self.assertEqual(metrics["events_unseen_detected_full"], 0)
        self.assertEqual(metrics["events_missed_due_to_not_seen"], 1)
        self.assertAlmostEqual(metrics["missed_due_to_not_seen_rate"], 1.0)
        self.assertEqual(metrics["visible_event_drowsy_recall"], 1.0)
        self.assertEqual(metrics["event_drowsy_recall"], 1.0)
        # Full score includes the no-face yawn frames; visible excludes them.
        self.assertEqual(metrics["frames_scored"], n)
        self.assertEqual(metrics["visible_frames_scored"], n - 4)


class FeatureEnrichmentTests(unittest.TestCase):
    def test_timestamp_perclos_and_independent_validity(self):
        thresholds = DrowsinessThresholds(
            ear=0.2, mar=0.6, yawn_duration_s=0.2,
            microsleep_duration_s=0.2, perclos=0.4, perclos_window_s=10.0,
        )
        extractor = DrowsinessRuleFeatureExtractor(thresholds, fps=30.0)
        last = None
        for i in range(45):
            # EAR closed but MAR missing: coupled monitor is invalid while
            # the independent eye stream still tracks closure.
            last = extractor.update(i / 30.0, 0.1, float("nan"))
        assert last is not None
        self.assertEqual(last["monitor_valid"], 0.0)
        self.assertGreater(last["independent_eye_closed_duration_s"], 0.5)
        self.assertGreater(last["perclos_time_10s"], 0.9)
        for i in range(45):
            last = extractor.update(1.5 + i / 30.0, 0.3, 0.8)
        self.assertGreater(last["independent_yawn_duration_s"], 0.5)
        self.assertEqual(last["ear_valid"], 1.0)
        self.assertEqual(last["mar_valid"], 1.0)

    def test_blink_definition_short_closures_only(self):
        thresholds = DrowsinessThresholds(
            ear=0.2, mar=0.6, yawn_duration_s=1.0,
            microsleep_duration_s=0.4, perclos=1.0, perclos_window_s=10.0,
        )
        extractor = DrowsinessRuleFeatureExtractor(thresholds, fps=30.0)
        # Short closure (~0.1 s) followed by reopen.
        last = None
        for i in range(3):
            last = extractor.update(i / 30.0, 0.1, 0.2)
        for i in range(3, 6):
            last = extractor.update(i / 30.0, 0.3, 0.2)
        # Long closure (1 s) followed by reopen: not a blink.
        for i in range(6, 36):
            last = extractor.update(i / 30.0, 0.1, 0.2)
        for i in range(36, 39):
            last = extractor.update(i / 30.0, 0.3, 0.2)
        assert last is not None
        self.assertEqual(last["short_blink_count_30s"], 1.0)
        self.assertEqual(last["blink_count_30s"], 2.0)
        self.assertGreater(last["short_blink_rate_30s_observed"], 0.0)
        self.assertLessEqual(last["observed_ear_duration_30s"], 30.0)

    def test_drowsiness_baseline_drift_rules(self):
        thresholds = DrowsinessThresholds(
            ear=0.2, mar=0.6, yawn_duration_s=1.0,
            microsleep_duration_s=0.4, perclos=1.0, perclos_window_s=10.0,
        )
        extractor = DrowsinessRuleFeatureExtractor(
            thresholds, fps=30.0, baseline_warmup_s=1.0,
            baseline_min_samples=30,
        )
        last = None
        for i in range(35):
            last = extractor.update(i / 30.0, 0.30, 0.2)
        assert last is not None
        self.assertAlmostEqual(last["ear_baseline"], 0.30, places=12)
        # Quiet-frame drift within the 0.05 neutral band updates very slowly.
        for i in range(35, 45):
            last = extractor.update(i / 30.0, 0.34, 0.2)
        assert last is not None
        drifted = last["ear_baseline"]
        self.assertGreater(drifted, 0.30)
        self.assertLess(drifted, 0.31)
        # Deviation outside the neutral band must not move the baseline.
        for i in range(45, 55):
            last = extractor.update(i / 30.0, 0.80, 0.2)
        assert last is not None
        self.assertAlmostEqual(last["ear_baseline"], drifted, places=12)

    def test_distraction_ear_mar_and_geometry_features(self):
        thresholds = DistractionThresholds(yaw=40.0, pitch=20.0, duration_s=0.5)
        extractor = DistractionRuleFeatureExtractor(thresholds)
        snapshot = None
        for i in range(40):
            snapshot = extractor.update(
                i * 0.1,
                True,
                10.0 + 0.1 * i,
                5.0,
                ear=0.18 if i > 20 else 0.3,
                mar=0.5 if i > 20 else 0.2,
                roll=1.0 + 0.1 * i,
                rotation=[1, 0, 0, 0, 1, 0, 0, 0, 1],
                translation=[0.1, 0.2, 1.0],
                face_scale=[0.2, 0.3],
            )
        assert snapshot is not None
        self.assertAlmostEqual(snapshot["ear"], 0.18)
        self.assertAlmostEqual(snapshot["mar"], 0.5)
        self.assertEqual(snapshot["ear_valid"], 1.0)
        self.assertEqual(snapshot["mar_valid"], 1.0)
        self.assertAlmostEqual(snapshot["rot_00"], 1.0)
        self.assertAlmostEqual(snapshot["trans_z"], 1.0)
        self.assertAlmostEqual(snapshot["face_scale_w"], 0.2)
        self.assertTrue(math.isfinite(snapshot["ear_z"]))
        self.assertTrue(math.isfinite(snapshot["roll_z"]))
        self.assertTrue(math.isfinite(snapshot["dyaw_dt"]))
        self.assertAlmostEqual(snapshot["dyaw_dt"], 1.0, places=6)

    def test_feature_store_includes_enriched_columns(self):
        if not FEATURE_STORE.is_dir():
            self.skipTest("RGH feature store not built")
        drowsy = np.load(FEATURE_STORE / "drowsiness_rule_fold1.npz")
        dist = np.load(FEATURE_STORE / "distraction_rule.npz")
        self.assertEqual(drowsy["values"].shape[1], len(DROWSINESS_RULE_FEATURES))
        self.assertEqual(dist["values"].shape[1], len(DISTRACTION_RULE_FEATURES))
        dist_names = {str(name) for name in dist["feature_names"]}
        drowsy_names = {str(name) for name in drowsy["feature_names"]}
        for name in ("ear_z", "mar_std_3s", "roll_z", "yaw_rel_gt_30_3s",
                     "dyaw_dt", "pose_valid", "gaze_valid", "gaze_offcentre"):
            self.assertIn(name, dist_names)
        for name in ("perclos_time_10s", "short_blink_count_30s",
                     "independent_yawn_duration_s"):
            self.assertIn(name, drowsy_names)

    def test_scalar_calibrator_causal_and_missing_safe(self):
        calibrator = CausalScalarCalibrator(warmup_s=0.5, min_samples=5)
        state_before = calibrator.update(0.0, float("nan"))
        self.assertFalse(state_before)
        for i in range(10):
            calibrator.update(i * 0.1, 0.3 + 0.001 * i)
        self.assertTrue(calibrator.ready)
        center = calibrator.snapshot(1.0)["center"]
        calibrator.update(2.0, float("nan"))
        self.assertAlmostEqual(calibrator.snapshot(2.0)["center"], center, places=12)


class RuleExpertRobustnessTests(unittest.TestCase):
    def test_platt_fit_stays_finite_on_separable_data(self):
        import rgh_select as rs
        x = np.asarray([-8.0, -4.0, 0.0, 4.0, 8.0], dtype=np.float64)
        y = np.asarray([0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64)
        a, b = rs.fit_platt_1d(x, y)
        self.assertTrue(math.isfinite(a) and math.isfinite(b))
        probabilities = 1.0 / (1.0 + np.exp(-(a * x + b)))
        self.assertTrue(np.all(np.isfinite(probabilities)))
        self.assertGreater(probabilities[-1], probabilities[0])

    def test_event_duration_invsqrt_weights_reweight_longer_events(self):
        import rgh_select as rs
        from types import SimpleNamespace
        # Session s1: 6-frame positive event; s2: 1-frame positive event.
        labels = np.asarray(
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            dtype=np.float64,
        )
        data = SimpleNamespace(
            sessions=["s1"] * 10 + ["s2"] * 5,
            frame_indices=list(range(10)) + list(range(5)),
            labels=labels,
        )
        train_idx = np.arange(len(labels))
        base = rs.event_duration_balanced_weights(
            data, train_idx, labels, "class_balanced"
        )
        weighted = rs.event_duration_balanced_weights(
            data, train_idx, labels, "event_invsqrt"
        )
        self.assertAlmostEqual(float(weighted.mean()), 1.0, places=9)
        self.assertAlmostEqual(
            float(weighted[labels == 1].sum()),
            float(base[labels == 1].sum()),
            places=9,
        )
        # Short event positive has a larger weight than long-event positives.
        self.assertGreater(weighted[10], weighted[0])

    def test_feature_set_masks_keep_v2_columns_and_add_enriched(self):
        import rgh_select as rs
        names = tuple(DISTRACTION_RULE_FEATURES)
        v2 = rs.rule_feature_keep_indices(
            names, drop_multiscale=False, head="distracted", feature_set="v2"
        )
        enriched = rs.rule_feature_keep_indices(
            names, drop_multiscale=False, head="distracted",
            feature_set="enriched",
        )
        self.assertEqual(len(v2), 59)
        self.assertGreater(len(enriched), len(v2))
        no_geometry = rs.rule_feature_keep_indices(
            names, drop_multiscale=False, head="distracted",
            feature_set="enriched", drop_groups=("geometry",),
        )
        kept_names = {names[i] for i in no_geometry}
        self.assertNotIn("roll_z", kept_names)
        self.assertIn("ear_z", kept_names)
        no_gaze = rs.rule_feature_keep_indices(
            names, drop_multiscale=False, head="distracted",
            feature_set="enriched", drop_groups=("gaze",),
        )
        gaze_kept_names = {names[i] for i in no_gaze}
        self.assertNotIn("gaze_offcentre", gaze_kept_names)
        self.assertNotIn("gaze_x", gaze_kept_names)
        self.assertIn("ear_z", gaze_kept_names)
        self.assertIn("roll_z", gaze_kept_names)
        drowsy_names = tuple(DROWSINESS_RULE_FEATURES)
        no_blink = rs.rule_feature_keep_indices(
            drowsy_names, drop_multiscale=False, head="drowsy",
            feature_set="enriched", drop_groups=("drowsy_blink",),
        )
        drowsy_kept = {drowsy_names[i] for i in no_blink}
        self.assertNotIn("short_blink_count_30s", drowsy_kept)
        self.assertIn("perclos_time_10s", drowsy_kept)


if __name__ == "__main__":
    unittest.main()
