from __future__ import annotations

import csv
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

from hybrid import (  # noqa: E402
    DISTRACTION_RULE_FEATURES,
    DROWSINESS_RULE_FEATURES,
    BinaryDecoder,
    CnnCalibration,
    CnnFeatureTracker,
    DecoderParams,
    DistractionMonitor,
    DistractionRuleFeatureExtractor,
    DistractionSignal,
    DistractionThresholds,
    DrowsinessMonitor,
    DrowsinessRuleFeatureExtractor,
    DrowsinessSignal,
    DrowsinessThresholds,
    GateHistoryTracker,
    ReliabilityGateModel,
    RuleExpertModel,
    STATE_CLASSES,
    apply_decoder_offline,
    drowsiness_state_from_alarms,
    ear_from_landmarks,
    gaze_from_landmarks,
    load_config,
    mar_from_landmarks,
    rule_valid_from_features,
)
from hybrid.rgh import RGHHeadConfig, RGHHeadRunner  # noqa: E402
from metrics.ear import calculate_ear  # noqa: E402
from metrics.mar import calculate_mar  # noqa: E402
from rule_distraction_cv import simulate_distraction  # noqa: E402
from rule_engine import RuleThresholds, simulate_arrays  # noqa: E402

CONFIG_PATH = ROOT / "deep-learning-model" / "experiments" / "hybrid" / "config.json"
DROWSY_CACHE = ROOT / "deep-learning-model" / "outputs" / "rule_based_cv" / "native"
DISTRACTION_CACHE = (
    ROOT / "deep-learning-model" / "outputs" / "rule_based_cv" / "distraction" / "native"
)


def _float(raw: object) -> float:
    return float(raw) if raw not in ("", None) else float("nan")


def _load_native(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: int(row["frame"]))
    return {
        "frames": [int(row["frame"]) for row in rows],
        "times": [float(row["time_s"]) for row in rows],
        "face": [int(row.get("face_found", row["ear"] not in ("", None))) for row in rows],
        "ear": [_float(row.get("ear")) for row in rows],
        "mar": [_float(row.get("mar")) for row in rows],
        "yaw": [_float(row.get("yaw")) for row in rows],
        "pitch": [_float(row.get("pitch")) for row in rows],
        "rows": rows,
    }


class FeatureCausalityTests(unittest.TestCase):
    def _native_rows(self, path: Path) -> list[dict]:
        data = _load_native(path)
        rows = data["rows"]
        return rows

    def test_drowsiness_rule_features_use_only_past_frames(self) -> None:
        config = load_config(CONFIG_PATH)
        path = sorted(DROWSY_CACHE.glob("*.csv"))[0]
        rows = self._native_rows(path)
        cut_index = len(rows) // 2
        cut_frame = int(rows[cut_index]["frame"])

        full = config.new_drowsiness_extractor(1)
        target_full = None
        for row in rows:
            frame = int(row["frame"])
            emit = frame == cut_frame
            snapshot = full.update(
                float(row["time_s"]), _float(row.get("ear")),
                _float(row.get("mar")), emit=emit,
            )
            if emit:
                target_full = snapshot
        self.assertIsNotNone(target_full)
        self.assertEqual(set(DROWSINESS_RULE_FEATURES) - set(target_full), set())

        truncated = config.new_drowsiness_extractor(1)
        target_truncated = None
        for row in rows:
            frame = int(row["frame"])
            if frame > cut_frame:
                break
            emit = frame == cut_frame
            snapshot = truncated.update(
                float(row["time_s"]), _float(row.get("ear")),
                _float(row.get("mar")), emit=emit,
            )
            if emit:
                target_truncated = snapshot
        self.assertIsNotNone(target_truncated)
        for name in DROWSINESS_RULE_FEATURES:
            a = target_full[name]
            b = target_truncated[name]
            if math.isnan(a) and math.isnan(b):
                continue
            self.assertAlmostEqual(a, b, places=12, msg=name)

    def test_distraction_rule_features_use_only_past_frames(self) -> None:
        config = load_config(CONFIG_PATH)
        path = sorted(DISTRACTION_CACHE.glob("*.csv"))[0]
        rows = self._native_rows(path)
        cut_index = len(rows) // 2
        cut_frame = int(rows[cut_index]["frame"])

        def replay(limit: int | None):
            extractor = config.new_distraction_extractor()
            target = None
            for row in rows:
                frame = int(row["frame"])
                if limit is not None and frame > limit:
                    break
                emit = frame == cut_frame
                snapshot = extractor.update(
                    float(row["time_s"]),
                    bool(int(float(row.get("face_found", 0) or 0))),
                    _float(row.get("yaw")),
                    _float(row.get("pitch")),
                    emit=emit,
                )
                if emit:
                    target = snapshot
            return target

        full = replay(None)
        truncated = replay(cut_frame)
        self.assertIsNotNone(full)
        self.assertIsNotNone(truncated)
        self.assertEqual(set(DISTRACTION_RULE_FEATURES) - set(full), set())
        for name in DISTRACTION_RULE_FEATURES:
            a = full[name]
            b = truncated[name]
            if math.isnan(a) and math.isnan(b):
                continue
            self.assertAlmostEqual(a, b, places=12, msg=name)

    def test_distraction_calibration_phase_features(self) -> None:
        config = load_config(CONFIG_PATH)
        path = sorted(DISTRACTION_CACHE.glob("*.csv"))[0]
        rows = self._native_rows(path)
        extractor = config.new_distraction_extractor()
        first = last = None
        ready_seen = False
        for row in rows:
            snapshot = extractor.update(
                float(row["time_s"]),
                bool(int(float(row.get("face_found", 0) or 0))),
                _float(row.get("yaw")),
                _float(row.get("pitch")),
                emit=True,
            )
            if first is None:
                first = snapshot
            last = snapshot
            if snapshot["calibration_ready"] >= 0.5:
                ready_seen = True
                self.assertGreater(snapshot["yaw_scale"], 0.0)
                self.assertGreater(snapshot["pitch_scale"], 0.0)
                self.assertGreaterEqual(snapshot["abs_yaw_warmup_rank"], 0.0)
                self.assertLessEqual(snapshot["abs_yaw_warmup_rank"], 1.0)
                break
        self.assertIsNotNone(first)
        self.assertLessEqual(0.0, first["calibration_progress"])
        self.assertLessEqual(first["calibration_progress"], 1.0)
        self.assertTrue(ready_seen, "calibration phase never completed")

    def test_feature_store_shapes(self) -> None:
        store = (
            ROOT / "deep-learning-model" / "experiments" / "hybrid" / "rgh"
            / "features"
        )
        if not store.is_dir():
            self.skipTest("RGH feature store not built")
        drowsy_path = store / "drowsiness_rule_fold1.npz"
        dist_path = store / "distraction_rule.npz"
        if drowsy_path.is_file():
            data = np.load(drowsy_path)
            self.assertEqual(data["values"].shape[0], len(data["row_ids"]))
            self.assertEqual(data["values"].shape[1], len(DROWSINESS_RULE_FEATURES))
        if dist_path.is_file():
            data = np.load(dist_path)
            self.assertEqual(data["values"].shape[0], len(data["row_ids"]))
            self.assertEqual(data["values"].shape[1], len(DISTRACTION_RULE_FEATURES))


class MonitorParityTests(unittest.TestCase):
    FPS = 29.76

    def _drowsy_thresholds(self) -> DrowsinessThresholds:
        return DrowsinessThresholds(
            ear=0.2, mar=0.6, yawn_duration_s=0.2,
            microsleep_duration_s=0.2, perclos=0.4, perclos_window_s=10.0,
        )

    def test_drowsiness_synthetic_parity_with_simulate_arrays(self) -> None:
        thresholds = self._drowsy_thresholds()
        n = 60
        times = [index / self.FPS for index in range(n)]
        ears = [0.35] * n
        mars = [0.2] * n
        for index in range(5, 16):
            ears[index] = 0.08
        for index in range(22, 25):
            ears[index] = float("nan")
        for index in range(30, 48):
            mars[index] = 0.8
        for index in range(50, 55):
            mars[index] = float("nan")
        frames = list(range(n))
        expected = simulate_arrays(
            frames, times, ears, mars,
            RuleThresholds(
                ear=thresholds.ear, mar=thresholds.mar,
                yawn_duration_s=thresholds.yawn_duration_s,
                microsleep_duration_s=thresholds.microsleep_duration_s,
                perclos=thresholds.perclos,
                perclos_window_s=thresholds.perclos_window_s,
            ),
            fps=self.FPS, grace_frames=5, yawn_grace_frames=5,
        )
        monitor = DrowsinessMonitor(thresholds, fps=self.FPS)
        actual = [monitor.update(t, e, m).state for t, e, m in zip(times, ears, mars)]
        self.assertEqual(actual, [str(value) for value in expected])

    def test_drowsiness_cached_native_parity(self) -> None:
        thresholds = self._drowsy_thresholds()
        reference = RuleThresholds(
            ear=thresholds.ear, mar=thresholds.mar,
            yawn_duration_s=thresholds.yawn_duration_s,
            microsleep_duration_s=thresholds.microsleep_duration_s,
            perclos=thresholds.perclos,
            perclos_window_s=thresholds.perclos_window_s,
        )
        paths = sorted(DROWSY_CACHE.glob("*.csv"))[:4]
        self.assertTrue(paths, "no cached native drowsiness signals found")
        for path in paths:
            data = _load_native(path)
            expected = simulate_arrays(
                data["frames"], data["times"], data["ear"], data["mar"],
                reference, fps=self.FPS,
            )
            monitor = DrowsinessMonitor(thresholds, fps=self.FPS)
            actual = [
                monitor.update(t, e, m).state
                for t, e, m in zip(data["times"], data["ear"], data["mar"])
            ]
            self.assertEqual(actual, [str(value) for value in expected], msg=path.name)

    def test_distraction_synthetic_parity_with_simulate_distraction(self) -> None:
        thresholds = DistractionThresholds(yaw=40.0, pitch=20.0, duration_s=0.5)
        n = 90
        times = [index / self.FPS for index in range(n)]
        face = [1] * n
        yaw = [0.0] * n
        pitch = [0.0] * n
        for index in range(10, 40):
            yaw[index] = -50.0
        for index in range(42, 44):
            face[index] = 0
        for index in range(50, 80):
            pitch[index] = 25.0
        for index in range(80, 90):
            face[index] = 0
        for index in range(86, 88):
            pitch[index] = float("nan")
        expected = simulate_distraction(
            times, face, yaw, pitch, thresholds.yaw, thresholds.pitch,
            thresholds.duration_s, grace_frames=10,
        )
        monitor = DistractionMonitor(thresholds, grace_frames=10)
        signals = [
            monitor.update(t, bool(f), y, p)
            for t, f, y, p in zip(times, face, yaw, pitch)
        ]
        self.assertEqual([signal.raw_state for signal in signals], expected.tolist())

    def test_distraction_cached_native_parity(self) -> None:
        thresholds = DistractionThresholds(yaw=40.0, pitch=20.0, duration_s=0.5)
        paths = sorted(DISTRACTION_CACHE.glob("*.csv"))[:3]
        self.assertTrue(paths, "no cached native distraction signals found")
        for path in paths:
            data = _load_native(path)
            expected = simulate_distraction(
                data["times"], data["face"], data["yaw"], data["pitch"],
                thresholds.yaw, thresholds.pitch, thresholds.duration_s,
                grace_frames=10,
            )
            monitor = DistractionMonitor(thresholds, grace_frames=10)
            actual = [
                monitor.update(t, bool(f), y, p).raw_state
                for t, f, y, p in zip(data["times"], data["face"], data["yaw"], data["pitch"])
            ]
            self.assertEqual(actual, expected.tolist(), msg=path.name)


class LandmarkTests(unittest.TestCase):
    def test_ear_and_mar_match_rule_functions(self) -> None:
        landmarks = [(0.0, 0.0)] * 468
        coordinates = [
            (33, 0.30, 0.40), (160, 0.33, 0.38), (158, 0.37, 0.38),
            (133, 0.40, 0.40), (153, 0.37, 0.42), (144, 0.33, 0.42),
            (362, 0.60, 0.40), (385, 0.63, 0.385), (387, 0.67, 0.385),
            (263, 0.70, 0.40), (373, 0.67, 0.415), (380, 0.63, 0.415),
            (61, 0.45, 0.70), (37, 0.48, 0.66), (13, 0.50, 0.65),
            (291, 0.55, 0.70), (14, 0.52, 0.67), (84, 0.48, 0.72),
        ]
        for index, x, y in coordinates:
            landmarks[index] = (x, y)
        left = calculate_ear([(landmarks[i][0], landmarks[i][1]) for i in (33, 160, 158, 133, 153, 144)])
        right = calculate_ear([(landmarks[i][0], landmarks[i][1]) for i in (362, 385, 387, 263, 373, 380)])
        mouth = calculate_mar([(landmarks[i][0], landmarks[i][1]) for i in (61, 37, 13, 291, 14, 84)])
        self.assertAlmostEqual(ear_from_landmarks(landmarks), (left + right) / 2.0, places=12)
        self.assertAlmostEqual(mar_from_landmarks(landmarks), mouth, places=12)

    def test_missing_landmarks_are_nan(self) -> None:
        self.assertTrue(math.isnan(ear_from_landmarks(None)))
        self.assertTrue(math.isnan(mar_from_landmarks([(0.0, 0.0)])))
        gx, gy = gaze_from_landmarks(None)
        self.assertTrue(math.isnan(gx) and math.isnan(gy))
        gx, gy = gaze_from_landmarks([(0.0, 0.0)] * 100)
        self.assertTrue(math.isnan(gx) and math.isnan(gy))

    def test_iris_gaze_from_landmarks_and_temporal_features(self) -> None:
        landmarks = [(0.0, 0.0)] * 478
        landmarks[33] = (0.30, 0.40)
        landmarks[133] = (0.40, 0.40)
        landmarks[362] = (0.60, 0.40)
        landmarks[263] = (0.70, 0.40)
        landmarks[468] = (0.37, 0.41)
        landmarks[473] = (0.67, 0.41)
        gx, gy = gaze_from_landmarks(landmarks, 100.0, 100.0)
        self.assertAlmostEqual(gx, 0.2, places=9)
        self.assertAlmostEqual(gy, 0.1, places=9)

        config = load_config(CONFIG_PATH)
        extractor = config.new_distraction_extractor()
        first = extractor.update(
            0.0, True, 0.0, 0.0, emit=True, gaze_x=0.0, gaze_y=0.0
        )
        self.assertEqual(first["gaze_valid"], 1.0)
        self.assertEqual(first["gaze_offcentre"], 0.0)
        self.assertEqual(first["gaze_offcentre_fraction_1s"], 0.0)
        second = extractor.update(
            1.0, True, 0.0, 0.0, emit=True, gaze_x=0.3, gaze_y=0.0
        )
        self.assertEqual(second["gaze_offcentre"], 1.0)
        self.assertAlmostEqual(second["gaze_saccade_speed"], 0.3, places=9)
        self.assertAlmostEqual(second["gaze_offcentre_fraction_1s"], 0.5, places=9)
        third = extractor.update(
            2.0, True, 0.0, 0.0, emit=True, gaze_x=0.3, gaze_y=0.0
        )
        self.assertAlmostEqual(third["gaze_saccade_speed"], 0.0, places=9)
        self.assertAlmostEqual(third["gaze_fixation_duration_s"], 1.0, places=9)
        self.assertAlmostEqual(third["gaze_offcentre_fraction_3s"], 2.0 / 3.0, places=9)

        # Causal replay: truncating future gaze samples must not change t=2.
        truncated = config.new_distraction_extractor()
        truncated.update(0.0, True, 0.0, 0.0, emit=True, gaze_x=0.0, gaze_y=0.0)
        truncated.update(1.0, True, 0.0, 0.0, emit=True, gaze_x=0.3, gaze_y=0.0)
        target = truncated.update(2.0, True, 0.0, 0.0, emit=True, gaze_x=0.3, gaze_y=0.0)
        for name in ("gaze_x", "gaze_y", "gaze_saccade_speed",
                     "gaze_fixation_duration_s", "gaze_offcentre_fraction_3s"):
            self.assertAlmostEqual(third[name], target[name], places=12, msg=name)


class RGHMathTests(unittest.TestCase):
    def test_rule_expert_and_cnn_calibration_shapes(self) -> None:
        rule = RuleExpertModel(
            features=("a", "b"), mean=(0.0, 0.0), scale=(1.0, 1.0),
            weights=(1.0, -1.0), bias=0.0, platt_a=1.0, platt_b=0.0,
        )
        p, logit_value = rule.predict({"a": 1.0, "b": 0.0})
        self.assertGreater(p, 0.5)
        self.assertAlmostEqual(logit_value, 1.0, places=9)
        self.assertEqual(p, 1.0 / (1.0 + math.exp(-1.0)))
        nan_p, _ = rule.predict({"a": float("nan"), "b": float("nan")})
        self.assertAlmostEqual(nan_p, 0.5, places=9)

        cal = CnnCalibration(transform="z", a=2.0, b=-1.0)
        self.assertAlmostEqual(cal.probability(0.5), 0.5, places=9)
        cal_logit = CnnCalibration(transform="logit", a=1.0, b=0.0)
        self.assertAlmostEqual(cal_logit.probability(0.25), 0.25, places=6)

    def test_gate_forced_to_cnn_when_rule_invalid(self) -> None:
        gate = ReliabilityGateModel(
            features=("x",), mean=(0.0,), scale=(1.0,), weights=(1.0,),
            bias=0.0, b_final=0.0, force_cnn_on_invalid=True,
            final_a=1.0, final_b=0.0,
        )
        g1, z1, p1 = gate.fuse_with_gate(
            {"x": 0.0}, p_cnn=0.2, p_rule=0.9, rule_valid=False,
        )
        g2, z2, p2 = gate.fuse_with_gate(
            {"x": 0.0}, p_cnn=0.2, p_rule=0.1, rule_valid=False,
        )
        self.assertEqual(g1, 1.0)
        self.assertEqual(g2, 1.0)
        self.assertAlmostEqual(z1, z2, places=12)
        self.assertAlmostEqual(p1, p2, places=12)
        # Valid rule participates in fusion.
        _, _, valid_p = gate.fuse_with_gate(
            {"x": 0.0}, p_cnn=0.2, p_rule=0.9, rule_valid=True,
        )
        self.assertGreater(valid_p, p1)

    def test_gate_without_inputs_is_a_fixed_weight(self) -> None:
        gate = ReliabilityGateModel(
            features=(), mean=(), scale=(), weights=(),
            bias=math.log(0.65 / 0.35), force_cnn_on_invalid=True,
        )
        for value in (0.0, 5.0, float("nan")):
            g, _, _ = gate.fuse_with_gate(
                {"x": value}, p_cnn=0.2, p_rule=0.9, rule_valid=True,
            )
            self.assertAlmostEqual(g, 0.65, places=12)
        g, _, _ = gate.fuse_with_gate(
            {"x": 0.0}, p_cnn=0.2, p_rule=0.9, rule_valid=False,
        )
        self.assertEqual(g, 1.0)

    def test_gate_forced_cnn_is_not_applied_when_disabled(self) -> None:
        gate = ReliabilityGateModel(
            features=("x",), mean=(0.0,), scale=(1.0,), weights=(0.0,),
            bias=0.0, force_cnn_on_invalid=False,
        )
        g, _, _ = gate.fuse_with_gate(
            {"x": 0.0}, p_cnn=0.2, p_rule=0.9, rule_valid=False,
        )
        self.assertAlmostEqual(g, 0.5, places=9)

    def test_rule_validity_per_head(self) -> None:
        features = {"ear_valid": 1.0, "mar_valid": 0.0, "pose_valid": 1.0}
        self.assertTrue(rule_valid_from_features("drowsy", features))
        self.assertFalse(rule_valid_from_features("yawning", features))
        self.assertTrue(rule_valid_from_features("distracted", features))

    def test_decoder_hysteresis_and_min_run(self) -> None:
        decoder = BinaryDecoder(DecoderParams(window=2, min_run=2, tau_on=0.7, tau_off=0.4))
        outputs = []
        for value in (0.8, 0.8, 0.65, 0.65, 0.65, 0.3, 0.3):
            alarm, smoothed, _ = decoder.update(value)
            outputs.append((alarm, round(smoothed, 3)))
        # First two 0.8 give smoothed 0.8 twice -> alarm on second sample.
        self.assertFalse(outputs[0][0])
        self.assertTrue(outputs[1][0])
        # Smoothed remains >= tau_on, no release; then 0.3 catches release.
        self.assertTrue(outputs[4][0])
        self.assertTrue(outputs[5][0])
        self.assertFalse(outputs[6][0])

    def test_apply_decoder_offline_is_session_causal(self) -> None:
        sessions = ["a", "a", "a", "b", "b"]
        frames = [0, 10, 20, 0, 10]
        p_values = [0.9, 0.9, 0.9, 0.1, 0.2]
        params = DecoderParams(window=1, min_run=1, tau_on=0.7, tau_off=0.5)
        alarms = apply_decoder_offline(p_values, sessions, frames, params)
        self.assertEqual(alarms, [1, 1, 1, 0, 0])
        # Truncating future rows cannot change earlier decoded alarms.
        short = apply_decoder_offline([0.9, 0.9], ["a", "a"], [0, 10], params)
        self.assertEqual(short, [1, 1])

    def test_cnn_and_gate_history_trackers_are_causal(self) -> None:
        def run(limit: int) -> list[tuple[dict, dict]]:
            cnn = CnnFeatureTracker("distracted")
            history = GateHistoryTracker()
            output = []
            series = [
                (0.0, 0.2, 0.2, 0.2, False),
                (0.33, 0.4, 0.5, 0.5, True),
                (0.67, 0.1, 0.1, 0.1, False),
                (1.0, 0.6, 0.6, 0.6, True),
            ]
            for index, (t, raw, smooth, score, valid) in enumerate(series):
                if index > limit:
                    break
                cnn_feats = cnn.update(
                    t, raw_prob=raw, smooth_prob=smooth, score=score,
                    threshold=0.5, has_eye=True, has_mouth=True, has_face=True,
                    view_gates=(0.5, 0.3, 0.2),
                )
                hist = history.update(t, p_cnn=raw, p_rule=score, rule_valid=valid)
                output.append((cnn_feats, hist))
            return output

        full = run(3)
        truncated = run(2)
        for section in range(2):
            for key, value in full[2][section].items():
                other = truncated[2][section][key]
                if isinstance(value, float) and math.isnan(value) and math.isnan(other):
                    continue
                self.assertAlmostEqual(value, other, places=12, msg=key)

    def test_head_runner_end_to_end(self) -> None:
        rule = RuleExpertModel(
            features=("ear_valid",), mean=(0.0,), scale=(1.0,),
            weights=(0.5,), bias=0.0,
        )
        gate = ReliabilityGateModel(
            features=("cnn_prob", "rule_prob", "rule_valid"),
            mean=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0),
            weights=(0.0, 0.0, 0.0), bias=0.0, b_final=0.0,
            force_cnn_on_invalid=True,
        )
        config = RGHHeadConfig(
            head="drowsy",
            rule_expert=rule,
            cnn_calibration=CnnCalibration(transform="z", a=1.0, b=0.0),
            gate=gate,
            decoder=DecoderParams(window=1, min_run=1, tau_on=0.5),
            rule_validity_feature="ear_valid",
        )
        runner = RGHHeadRunner(config)
        out = runner.step(
            0.0, raw_prob=0.8, smooth_prob=0.8, score=1.5, threshold=1.0,
            rule_features={"ear_valid": 1.0},
            has_eye=True, has_mouth=True, has_face=True,
        )
        self.assertIn("p_cnn", out)
        self.assertIn("p_rule", out)
        self.assertIn("gate", out)
        self.assertIn("p_final", out)
        self.assertTrue(0.0 <= out["p_final"] <= 1.0)
        self.assertEqual(drowsiness_state_from_alarms(False, False), "alert")
        self.assertEqual(drowsiness_state_from_alarms(True, False), "drowsy")
        self.assertEqual(drowsiness_state_from_alarms(True, True), "yawning")


class ConfigTests(unittest.TestCase):
    def test_config_thresholds_and_rgh_folds(self) -> None:
        config = load_config(CONFIG_PATH)
        drowsy_source = json.loads(
            (
                ROOT / "deep-learning-model" / "experiments" / "rule_based_cv"
                / "thresholds.json"
            ).read_text(encoding="utf-8")
        )
        native = next(row for row in drowsy_source["results"] if row["mode"] == "native")
        for fold in native["folds"]:
            expected = fold["selection"]["macro_f1"]["thresholds"]
            self.assertEqual(
                config.drowsiness_spec(int(fold["fold"])).thresholds.to_dict(),
                expected,
            )
        distraction_source = json.loads(
            (
                ROOT / "deep-learning-model" / "experiments" / "rule_based_cv"
                / "distraction" / "thresholds.json"
            ).read_text(encoding="utf-8")
        )
        dist_native = next(
            row for row in distraction_source["results"] if row["mode"] == "native"
        )
        temporal = distraction_source.get("temporal_fix", {})
        params = temporal.get("candidate_params", {})
        if params:
            expected = (
                float(params["yaw_threshold"]),
                float(params["pitch_threshold"]),
                float(params["duration_s"]),
                float(params.get("hold_s", 0.0)),
            )
        else:
            yaw, pitch, duration = dist_native["global"]["event_fa30"]["params"]
            expected = (float(yaw), float(pitch), float(duration), 0.0)
        thresholds = config.distraction.thresholds
        self.assertEqual(
            (thresholds.yaw, thresholds.pitch, thresholds.duration_s,
             thresholds.hold_s),
            expected,
        )
        self.assertEqual(config.distraction.grace_frames, 10)
        if config.rgh_folds:
            self.assertEqual(sorted(config.rgh_folds), [1, 2, 3, 4, 5])
            for fold, spec in config.rgh_folds.items():
                self.assertEqual(sorted(spec.heads), ["distracted", "drowsy", "yawning"])
                runner = config.new_rgh_runner(fold, "drowsy")
                self.assertIn("p_final", runner.step(
                    0.0, raw_prob=0.5, smooth_prob=0.5, score=0.0, threshold=1.0,
                    rule_features={name: 0.0 for name in runner.config.rule_expert.features},
                    has_eye=True, has_mouth=True, has_face=True,
                ))


if __name__ == "__main__":
    unittest.main()
