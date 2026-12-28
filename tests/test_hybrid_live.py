"""The streaming hybrid must use the live rules and match its offline evaluation."""

from __future__ import annotations

import copy
import csv
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np  # noqa: E402

import rgh_build_features as build  # noqa: E402
import rgh_common as common  # noqa: E402
from hybrid import load_config  # noqa: E402
from hybrid.config import HybridConfig  # noqa: E402
from hybrid.features import (  # noqa: E402
    DISTRACTION_GEOMETRY_FEATURES,
    DISTRACTION_LIVE_RULE_FEATURES,
    DISTRACTION_RULE_FEATURES,
    DROWSINESS_RULE_FEATURES,
)
from hybrid.hybrid_live import (  # noqa: E402
    CnnScore,
    HybridSystem,
    check_rule_sync,
    live_distraction_params,
    resolve_fold,
)
from hybrid.rgh import HEADS  # noqa: E402
from hybrid.rule_live import DROWSINESS_CONFIG  # noqa: E402

FOLDS = (1, 2, 3, 4, 5)
CONFIG = load_config(common.CONFIG_PATH)
NAN = float("nan")
FPS = 30.0
NEUTRAL = {"ear": 0.30, "mar": 0.05, "yaw": 0.0, "pitch": 0.0,
           "gaze_x": 0.0, "gaze_y": 0.0}


def cnn_scores(drowsy: float = 0.02, yawning: float = -1.0,
               distracted: float = 0.05) -> dict[str, CnnScore]:
    return {
        "drowsy": CnnScore(drowsy, drowsy, drowsy, 0.5),
        "yawning": CnnScore(0.05, 0.05, yawning, 1.5),
        "distracted": CnnScore(distracted, distracted, distracted, 0.5),
    }


def drive(system: HybridSystem, start: int, frames: int, *, face: bool = True,
          cnn: dict | None = None, **signals) -> list:
    """Feed constant frames at 30 fps; returns the sampled decisions."""
    outputs = []
    values = {**NEUTRAL, **signals}
    for index in range(start, start + frames):
        output = system.update(
            index / FPS, face_found=face, sample=index % 10 == 0, cnn=cnn, **values
        )
        if output is not None:
            outputs.append(output)
    return outputs


class RuleSyncTests(unittest.TestCase):
    def test_rule_side_is_the_live_rule_system(self) -> None:
        live = json.loads(DROWSINESS_CONFIG.read_text(encoding="utf-8"))[
            "drowsiness"]["folds"]
        for fold in FOLDS:
            document = CONFIG.document["rgh"]["folds"][str(fold)]
            self.assertEqual(document["selected_arm"], "rgh_live")
            self.assertEqual(
                document["live_rule_params"], live_distraction_params(fold))
            for head in ("drowsy", "yawning"):
                ours = document["heads"][head]["rule_expert"]
                theirs = live[str(fold)][head]["rule_expert"]
                self.assertEqual(ours["features"], theirs["features"])
                for key in ("mean", "scale", "weights", "bias", "platt_a", "platt_b"):
                    np.testing.assert_allclose(ours[key], theirs[key], rtol=1e-6,
                                               atol=1e-8, err_msg=f"{fold} {head} {key}")
                # Same tuning on the same scores must give the live decoder too.
                self.assertEqual(
                    document["arm_decoders"]["rule_matched"][head],
                    live[str(fold)][head]["decoder"], (fold, head))
            self.assertTrue(set(DISTRACTION_LIVE_RULE_FEATURES) <= set(
                document["heads"]["distracted"]["rule_expert"]["features"]))

    def test_distraction_has_a_fixed_weight(self) -> None:
        """Only drowsy and yawning have a learned gate."""
        for path in (common.CONFIG_PATH, common.HYBRID_DIR / "deploy_config.json"):
            document = json.loads(Path(path).read_text(encoding="utf-8"))
            for fold, fold_doc in document["rgh"]["folds"].items():
                with self.subTest(config=Path(path).name, fold=fold):
                    heads = fold_doc["heads"]
                    self.assertEqual(heads["distracted"]["gate"]["features"], [])
                    self.assertTrue(
                        0.0 < heads["distracted"]["gate"]["cnn_weight"] < 1.0)
                    for head in ("drowsy", "yawning"):
                        self.assertTrue(heads[head]["gate"]["features"])

    def test_distraction_rule_expert_uses_head_pose_only(self) -> None:
        for fold in FOLDS:
            names = CONFIG.rgh_spec(fold).heads["distracted"].rule_expert.features
            self.assertEqual([
                name for name in names
                if any(part in name for part in ("mar_", "mouth", "ear_", "gaze"))
                or name in ("ear", "mar")], [])
            scores = [
                [output.heads["distracted"]["p_final"] for output in drive(
                    HybridSystem(CONFIG, fold, fps=FPS), 0, 300,
                    cnn=cnn_scores(), **signals)]
                for signals in ({}, {"mar": 0.9}, {"ear": 0.05},
                                {"gaze_x": 0.4, "gaze_y": 0.4}, {"yaw": 60.0})]
            for other in scores[1:4]:
                self.assertEqual(scores[0], other)
            self.assertNotEqual(scores[0], scores[4])  # the head still counts

    def test_changed_live_rules_are_refused(self) -> None:
        document = copy.deepcopy(CONFIG.document)
        document["rgh"]["folds"]["4"]["live_rule_params"]["yaw_threshold"] += 5.0
        stale = HybridConfig(
            CONFIG.drowsiness_folds, CONFIG.distraction, CONFIG.rgh_folds, document)
        check_rule_sync(CONFIG, 4)
        with self.assertRaises(ValueError):
            check_rule_sync(stale, 4)
        with self.assertRaises(ValueError):
            HybridSystem(stale, 4)

    def test_fold_choice(self) -> None:
        self.assertEqual(resolve_fold("x/gA_1_s5_2019-03-14_rgb_face.mp4"), 1)
        self.assertEqual(resolve_fold("my_drive.mp4"), 4)
        self.assertEqual(resolve_fold("gA_1_s5_2019-03-14_rgb_face.mp4", 3), 3)

    def test_live_stream_supplies_every_model_feature(self) -> None:
        state = set(DROWSINESS_RULE_FEATURES)
        distraction = (
            set(DISTRACTION_RULE_FEATURES) - set(DISTRACTION_GEOMETRY_FEATURES)
        ) | set(DISTRACTION_LIVE_RULE_FEATURES)
        for fold in FOLDS:
            heads = CONFIG.rgh_spec(fold).heads
            self.assertLessEqual(set(heads["drowsy"].rule_expert.features), state)
            self.assertLessEqual(set(heads["yawning"].rule_expert.features), state)
            self.assertLessEqual(
                set(heads["distracted"].rule_expert.features), distraction)


class CnnThresholdTests(unittest.TestCase):
    def test_gate_ignores_the_cnn_fold_threshold(self) -> None:
        """The CNN threshold differs per fold; the gate must not see that."""
        results = []
        for threshold in (0.59, 0.63):
            score = CnnScore(0.7, 0.7, 0.7, threshold)
            idle = CnnScore(0.05, 0.05, 0.05, 0.5)
            cnn = {"drowsy": idle, "yawning": idle, "distracted": score}
            outputs = drive(HybridSystem(CONFIG, 4, fps=FPS), 0, 150, cnn=cnn)
            results.append([o.heads["distracted"]["p_final"] for o in outputs])
        self.assertEqual(results[0], results[1])


class FallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.system = HybridSystem(CONFIG, 4, fps=FPS)
        drive(self.system, 0, 450, cnn=cnn_scores())

    def test_yawning_uses_the_rule_score(self) -> None:
        for fold in FOLDS:
            runner = CONFIG.new_rgh_runner(fold, "yawning")
            self.assertFalse(runner.config.cnn_single_expert)
            expert = runner.config.rule_expert
            means = dict(zip(expert.features, expert.mean))
            results = []
            for sign in (-1.0, 1.0):
                features = {
                    name: means[name] + sign * scale * (1.0 if weight > 0 else -1.0)
                    for name, scale, weight in zip(
                        expert.features, expert.scale, expert.weights)
                }
                features["mar_valid"] = 1.0
                results.append(CONFIG.new_rgh_runner(fold, "yawning").step(
                    0.0, raw_prob=0.5, smooth_prob=0.5, score=0.5, threshold=1.5,
                    rule_features=features, has_eye=True, has_mouth=True,
                    has_face=True)["p_final"])
            self.assertGreater(results[1] - results[0], 0.2, fold)

    def test_missing_cnn_uses_the_rules_alone(self) -> None:
        output = drive(self.system, 450, 300, cnn=None, ear=0.05)[-1]
        self.assertFalse(output.cnn_available)
        self.assertFalse(output.face_lost)
        for head in HEADS:
            self.assertEqual(output.heads[head]["gate"], 0.0)
            self.assertTrue(math.isnan(output.heads[head]["p_cnn"]))
        self.assertEqual(output.state, "drowsy")
        self.assertEqual(output.rule.state, "drowsy")

    def test_lost_face_is_distraction_and_ends_old_alarms(self) -> None:
        before = drive(self.system, 450, 300, cnn=cnn_scores(drowsy=0.99), ear=0.05)
        self.assertEqual(before[-1].state, "drowsy")
        lost = drive(self.system, 750, 60, face=False)
        # Samples are 1/3 s apart; the face counts as lost after the rules' wait.
        wait = math.floor(live_distraction_params(4)["pose_dwell_s"] * 3) + 1
        self.assertFalse(any(output.face_lost for output in lost[:wait]))
        self.assertTrue(lost[wait].face_lost and lost[wait].distracted)
        self.assertEqual(lost[-1].state, "alert")
        back = drive(self.system, 810, 90, cnn=cnn_scores())
        self.assertFalse(back[0].face_lost)
        self.assertFalse(back[-1].distracted)

    def test_cnn_score_means_the_face_is_not_lost(self) -> None:
        outputs = drive(self.system, 450, 60, face=False, cnn=cnn_scores())
        self.assertFalse(any(output.face_lost for output in outputs))
        self.assertTrue(all(output.heads["drowsy"]["gate"] == 1.0
                            for output in outputs))


class OfflineParityTests(unittest.TestCase):
    """Frame-by-frame replay equals the predictions written by rgh_eval.py."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = {
            task: common.EVAL_DIR / f"rgh_predictions_{task}.csv"
            for task in ("drowsiness", "distraction")
        }
        if not all(path.is_file() for path in cls.paths.values()):
            raise unittest.SkipTest("hybrid evaluation not available")
        cls.manifest = common.load_manifest()
        cls.gaze = dict(zip(
            np.load(build.GAZE_INDICES_PATH).tolist(),
            np.load(build.GAZE_FEATURES_PATH).tolist(),
        ))

    def _sessions(self, task: str) -> dict[int, tuple[str, dict[int, dict]]]:
        """The shortest evaluated session of every fold."""
        sessions: dict[tuple[int, str], dict[int, dict]] = {}
        with self.paths[task].open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (int(row["fold"]), row["session"])
                sessions.setdefault(key, {})[int(row["frame_index"])] = row
        chosen = {}
        for (fold, session), rows in sessions.items():
            if fold not in chosen or len(rows) < len(chosen[fold][1]):
                chosen[fold] = (session, rows)
        return chosen

    def _replay(self, task: str, fold: int, session: str) -> dict[int, object]:
        data = np.load(common.FEATURES_DIR / f"{task}_crossfit_fold{fold}.npz")
        data = {name: data[name] for name in data.files}
        samples = {}
        for position, row_id in enumerate(data["row_ids"]):
            row = self.manifest[int(row_id)]
            if row["session"] == session:
                samples[int(row["frame_index"])] = (position, int(row_id), row)
        row = next(iter(samples.values()))[2]
        stem = session.rsplit("/", 1)[-1].removesuffix("_rgb_ann_drowsiness")
        cache = build.DROWSY_CACHE if task == "drowsiness" else build.DISTRACTION_CACHE
        name = f"{build.safe_name(row['driver'])}__{build.safe_name(stem)}.csv"
        system = HybridSystem(CONFIG, fold)
        outputs = {}
        for native in build._read_native(cache / name):
            frame = int(native["frame"])
            signals = {key: build._float_or_nan(native.get(key))
                       for key in ("ear", "mar", "yaw", "pitch")}
            found = (bool(int(float(native["face_found"])))
                     if native.get("face_found") not in ("", None)
                     else math.isfinite(signals["ear"]))
            sample = samples.get(frame)
            scores, flags = None, {}
            if sample is not None:
                position, row_id, row = sample
                idle = CnnScore(0.5, 0.5, 0.5, 0.5)
                scores = dict.fromkeys(HEADS, idle)
                if task == "drowsiness":
                    for head in ("drowsy", "yawning"):
                        scores[head] = CnnScore(*(
                            float(data[f"{head}_{field}"][position])
                            for field in ("raw_prob", "smooth_prob", "score", "threshold")
                        ))
                    flags = {f"has_{part}": bool(data[f"has_{part}"][position])
                             for part in ("eye", "mouth", "face")}
                else:
                    smooth = float(data["smooth_prob"][position])
                    scores["distracted"] = CnnScore(
                        float(data["raw_prob"][position]), smooth, smooth,
                        float(data["threshold"][position]))
                    flags = {"has_eye": row["v2_valid"] == 1,
                             "has_mouth": row["mar_available"] == 1,
                             "has_face": row["face_found"] == 1}
                    system.view_gates = [
                        float(data[f"gate_{part}"][position])
                        for part in ("face", "eye", "mouth")]
                    gaze = self.gaze.get(row_id)
                    if gaze is not None and found:
                        signals.update(gaze_x=gaze[0], gaze_y=gaze[1])
            output = system.update(
                float(native["time_s"]), face_found=found,
                sample=sample is not None, cnn=scores, **signals, **flags)
            if output is not None:
                outputs[frame] = output
        return outputs

    def test_drowsiness_replay_matches_evaluation(self) -> None:
        checked = 0
        for fold, (session, rows) in sorted(self._sessions("drowsiness").items()):
            outputs = self._replay("drowsiness", fold, session)
            for frame, row in rows.items():
                output = outputs[frame]
                where = (fold, session, frame)
                for head in ("drowsy", "yawning"):
                    self.assertAlmostEqual(
                        output.heads[head]["p_final"], float(row[f"p_final_{head}"]),
                        places=3, msg=str(where))
                self.assertEqual(output.state, row["state_pred"], where)
                checked += 1
        print(f"\ndrowsiness rows checked: {checked}")

    def test_distraction_replay_matches_evaluation(self) -> None:
        checked = 0
        for fold, (session, rows) in sorted(self._sessions("distraction").items()):
            outputs = self._replay("distraction", fold, session)
            for frame, row in rows.items():
                output = outputs[frame]
                where = (fold, session, frame)
                self.assertAlmostEqual(
                    output.heads["distracted"]["p_final"], float(row["p_final"]),
                    places=3, msg=str(where))
                self.assertEqual(int(output.distracted), int(row["alarm"]), where)
                checked += 1
        print(f"\ndistraction rows checked: {checked}")


if __name__ == "__main__":
    unittest.main()
