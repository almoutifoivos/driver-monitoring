"""The alarm rule shared by the CNN, the rules and the hybrid.

Each system makes one decision per sample at 3 fps.  A decision becomes an
alarm only after enough samples in a row:

* drowsy: 3 samples, from the 0.8 s closure definition of the labels
  (0.8 s x 3 fps = 2.4, rounded up);
* yawning and distraction: 2 samples.

The alarm starts at the sample that confirms it and ends with the run.  Live
scripts use ``AlarmRule`` one sample at a time.  The offline tables use
``event_mask`` and ``state_event_masks``, which run the same counter.
"""

from __future__ import annotations

from contextlib import ContextDecorator
from dataclasses import dataclass
from typing import Mapping, Sequence

KINDS = ("drowsy", "yawning", "distracted")
ALARM_SAMPLES: Mapping[str, int] = {"drowsy": 3, "yawning": 2, "distracted": 2}


class AlarmCounter:
    """On once the last ``samples`` decisions in a row were positive."""

    def __init__(self, samples: int) -> None:
        self.samples = int(samples)
        if self.samples < 1:
            raise ValueError("samples must be >= 1")
        self.count = 0

    def reset(self) -> None:
        self.count = 0

    def update(self, active: bool) -> bool:
        self.count = self.count + 1 if active else 0
        return self.count >= self.samples


@dataclass(frozen=True)
class Alarms:
    drowsy: bool = False
    yawning: bool = False
    distracted: bool = False


class AlarmRule:
    """Turns one video's sampled decisions into alarms."""

    def __init__(self, samples: Mapping[str, int] | None = None) -> None:
        samples = {**ALARM_SAMPLES, **(samples or {})}
        self._counters = {kind: AlarmCounter(samples[kind]) for kind in KINDS}

    def update(
        self, state: str, distracted: bool | None, *, face_found: bool = True
    ) -> Alarms:
        """Add one sample.

        Without a face the drowsy and yawning counts restart.  Pass
        ``distracted=None`` when the system has no distraction decision for
        this sample: there is no alarm, and the count continues afterwards, as
        in the offline tables, which skip such samples.
        """
        return Alarms(
            drowsy=self._counters["drowsy"].update(
                face_found and state == "drowsy"),
            yawning=self._counters["yawning"].update(
                face_found and state == "yawning"),
            distracted=(
                False if distracted is None
                else self._counters["distracted"].update(bool(distracted))
            ),
        )


def alarm_mask(active: Sequence[bool], samples: int) -> list[bool]:
    """Alarm at every sample of one session."""
    counter = AlarmCounter(samples)
    return [counter.update(bool(value)) for value in active]


def _whole_run_mask(active: Sequence[bool], samples: int) -> list[bool]:
    """Earlier scoring: a long enough run counts from its first sample."""
    mask = alarm_mask(active, samples)
    for index in range(len(mask) - 2, -1, -1):
        mask[index] = mask[index] or (mask[index + 1] and bool(active[index]))
    return mask


class event_scoring(ContextDecorator):
    """Change how ``event_mask`` counts alarms, as a ``with`` block or decorator."""

    # (samples per alarm, whole-run counting, mixed distraction events count)
    _stack: list[tuple[dict[str, int], bool, bool]] = [
        (dict(ALARM_SAMPLES), False, True)]

    def __init__(self, samples: Mapping[str, int] | int, *,
                 whole_run: bool = False, mixed: bool | None = None) -> None:
        if isinstance(samples, int):
            samples = dict.fromkeys(KINDS, samples)
        if mixed is None:
            mixed = not whole_run
        self.setting = ({**ALARM_SAMPLES, **samples}, bool(whole_run), bool(mixed))

    def __enter__(self) -> "event_scoring":
        self._stack.append(self.setting)
        return self

    def __exit__(self, *_) -> None:
        self._stack.pop()


def selection_scoring(mixed: bool = False) -> event_scoring:
    """Scoring used when the models and thresholds were chosen.

    Any code that picks a model, threshold or rule setting must use it, so
    that the choices stay the same as before the shared alarm rule.  The CNN
    keeps ``mixed=False``, its earlier scope (its selection data hold no frame
    with a hidden cue, so mixed events already counted through their visible
    frames).  The EAR/MAR system and the hybrid are chosen with ``mixed=True``:
    on the same 776 visible and mixed events as the reports.
    """
    return event_scoring(2, whole_run=True, mixed=mixed)


def mixed_events_count() -> bool:
    """Whether distraction events that are only partly visible are counted.

    The reports count every distraction event with at least one frame whose cue
    the camera can see: fully visible and mixed events (776 of 813).  Only fully
    undetectable events are left out.  See ``selection_scoring`` for the scope
    used when settings were chosen.
    """
    return event_scoring._stack[-1][2]


def scored_frame(scorable, unobservable):
    """Distraction frames that count, for single values or numpy arrays.

    ``scorable``: alert, or a visible cue.  ``unobservable``: there is (also) a
    cue outside the camera's view.
    """
    if mixed_events_count():
        return scorable
    return scorable & (unobservable == 0)


def event_samples(kind: str) -> int:
    """Samples in a row that the current event scoring needs."""
    return event_scoring._stack[-1][0][kind]


def event_mask(active: Sequence[bool], kind: str) -> list[bool]:
    """Alarm mask of one session for the event tables."""
    samples, whole_run, _ = event_scoring._stack[-1]
    mask = _whole_run_mask if whole_run else alarm_mask
    return mask(active, samples[kind])


def state_event_masks(states: Sequence[str]) -> dict[str, list[bool]]:
    """Drowsy, yawning and either-of-the-two alarm masks of one session."""
    masks = {kind: event_mask([state == kind for state in states], kind)
             for kind in ("drowsy", "yawning")}
    if event_scoring._stack[-1][1]:
        # The earlier scoring counted any non-alert run, even a mixed one.
        masks["any"] = event_mask([state != "alert" for state in states], "yawning")
    else:
        masks["any"] = [a or b for a, b in zip(masks["drowsy"], masks["yawning"])]
    return masks


__all__ = [
    "ALARM_SAMPLES",
    "AlarmCounter",
    "AlarmRule",
    "Alarms",
    "KINDS",
    "alarm_mask",
    "event_mask",
    "event_samples",
    "event_scoring",
    "mixed_events_count",
    "scored_frame",
    "selection_scoring",
    "state_event_masks",
]
