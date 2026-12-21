"""One alarm rule, live and offline."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hybrid.alarm import (  # noqa: E402
    ALARM_SAMPLES,
    AlarmRule,
    Alarms,
    alarm_mask,
    event_mask,
    event_samples,
    event_scoring,
    mixed_events_count,
    scored_frame,
    selection_scoring,
    state_event_masks,
)
from hybrid.rule_live import RuleBasedSystem  # noqa: E402

DROWSY = "drowsy"


class AlarmRuleTests(unittest.TestCase):
    def test_fixed_rule(self) -> None:
        self.assertEqual(
            dict(ALARM_SAMPLES), {"drowsy": 3, "yawning": 2, "distracted": 2})

    def test_alarm_starts_at_the_confirming_sample(self) -> None:
        active = [0, 1, 1, 1, 1, 0, 1, 1]
        self.assertEqual(alarm_mask(active, 3), [0, 0, 0, 1, 1, 0, 0, 0])
        self.assertEqual(alarm_mask(active, 2), [0, 0, 1, 1, 1, 0, 0, 1])

    def test_counts_can_be_changed(self) -> None:
        rule = AlarmRule({"drowsy": 2, "distracted": 3})
        results = [rule.update(DROWSY, True) for _ in range(3)]
        self.assertEqual([r.drowsy for r in results], [False, True, True])
        self.assertEqual([r.distracted for r in results], [False, False, True])

    def test_lost_face_restarts_drowsy_and_yawning(self) -> None:
        for state in ("drowsy", "yawning"):
            rule = AlarmRule()
            for _ in range(5):
                before = rule.update(state, False)
            self.assertTrue(getattr(before, state))
            self.assertEqual(rule.update(state, None, face_found=False), Alarms())
            self.assertFalse(getattr(rule.update(state, False), state))

    def test_lost_face_can_still_be_distraction(self) -> None:
        rule = AlarmRule()
        rule.update("alert", True, face_found=False)
        self.assertTrue(rule.update("alert", True, face_found=False).distracted)

    def test_skipped_distraction_sample_keeps_the_count(self) -> None:
        rule = AlarmRule()
        rule.update("alert", True)
        self.assertFalse(rule.update("no_face", None, face_found=False).distracted)
        self.assertTrue(rule.update("alert", True).distracted)


class LiveEqualsOfflineTests(unittest.TestCase):
    def test_same_decisions_give_the_same_alarms(self) -> None:
        rng = random.Random(0)
        for samples in (None, 2, 3):
            setting = ALARM_SAMPLES if samples is None else samples
            states = [rng.choice(["alert", "drowsy", "drowsy", "yawning"])
                      for _ in range(3000)]
            distracted = [rng.random() < 0.6 for _ in states]
            rule = AlarmRule(None if samples is None
                             else dict.fromkeys(ALARM_SAMPLES, samples))
            live = [rule.update(s, d) for s, d in zip(states, distracted)]
            with event_scoring(setting):
                masks = state_event_masks(states)
                offline_distracted = event_mask(distracted, "distracted")
            self.assertEqual([a.drowsy for a in live], masks["drowsy"])
            self.assertEqual([a.yawning for a in live], masks["yawning"])
            self.assertEqual([a.distracted for a in live], offline_distracted)
            self.assertEqual([a.drowsy or a.yawning for a in live], masks["any"])

    def test_selection_keeps_the_earlier_scoring(self) -> None:
        @selection_scoring()
        def earlier() -> tuple:
            return (event_mask([1, 1, 0, 1], "distracted"),
                    state_event_masks(["drowsy", "yawning", "alert"])["any"])

        self.assertEqual(earlier(), ([1, 1, 0, 0], [1, 1, 0]))
        self.assertEqual(event_mask([1, 1, 0, 1], "distracted"), [0, 1, 0, 0])

    def test_rules_count_on_decision_frames(self) -> None:
        system = RuleBasedSystem(4, fps=30.0)
        rule = AlarmRule()
        for index in range(120):
            output = system.update(index / 30, face_found=False)
            if index % 10 == 0:
                expected = rule.update(
                    output.state, output.distracted, face_found=False)
            self.assertEqual(output.alarms, expected)
        self.assertTrue(output.alarms.distracted)


class EventScopeTests(unittest.TestCase):
    def test_mixed_events_count_in_reports_but_not_in_selection(self) -> None:
        import numpy as np

        scorable, hidden = np.array([True, True, False]), np.array([False, True, True])
        self.assertEqual(scored_frame(scorable, hidden).tolist(), [True, True, False])
        with event_scoring(1):
            self.assertTrue(mixed_events_count())
        with selection_scoring():
            self.assertFalse(mixed_events_count())
            self.assertEqual(
                scored_frame(scorable, hidden).tolist(), [True, False, False])

    def test_ear_mar_and_hybrid_selection_counts_mixed_events(self) -> None:
        with selection_scoring(mixed=True):
            self.assertTrue(mixed_events_count())
            self.assertEqual(event_samples("distracted"), 2)
        self.assertTrue(mixed_events_count())


if __name__ == "__main__":
    unittest.main()
