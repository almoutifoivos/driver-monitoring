"""Gives the CNN scripts the shared alarm rule of ``hybrid/alarm.py``."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.append(_ROOT)

from hybrid.alarm import (  # noqa: E402,F401
    ALARM_SAMPLES,
    AlarmRule,
    Alarms,
    event_mask,
    event_samples,
    event_scoring,
    mixed_events_count,
    scored_frame,
    selection_scoring,
    state_event_masks,
)
