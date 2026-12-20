"""No-face-aware full vs visible-only scoring and missed-due-to-not-seen accounting.

All functions here are pure metric helpers: they do not fit, tune or select
anything.  The full score keeps the existing evaluation frame/event denominator
so previously reported numbers remain comparable.  The visible-only score is a
secondary diagnostic that removes frames where the face/required geometry is
not visible and excludes scoped events with zero visible frames.

Visibility definitions (causal, per evaluation frame):

* distraction: ``face_found and pose_valid`` (finite yaw/pitch);
* drowsiness: ``face_found and ear_valid and mar_valid`` (finite EAR/MAR).

The helpers accept an explicit visibility mask when the caller already has the
authoritative validity flags (for example the native-rate rule feature store).
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

STATE_CLASSES = ("alert", "drowsy", "yawning")
STATE_INDEX = {name: index for index, name in enumerate(STATE_CLASSES)}
EVENT_MIN_EVENT_SECONDS = 0.8
EVENT_MIN_PRED_FRAMES = 2
SAMPLE_FPS = 3.0


def _float(value: object) -> float:
    try:
        if value in ("", None):
            return float("nan")
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")


def _rate(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return float("nan")
    return float(numerator) / float(denominator)


def _truth_state(row: Mapping[str, object]) -> str:
    m_yawning = row.get("m_yawning", 0)
    y_yawning = row.get("y_yawning", 0)
    m_drowsy = row.get("m_drowsy", 0)
    y_drowsy = row.get("y_drowsy", 0)
    if int(float(m_yawning or 0)) and int(float(y_yawning or 0)):
        return "yawning"
    if int(float(m_drowsy or 0)):
        return "drowsy" if int(float(y_drowsy or 0)) else "alert"
    return ""


def drowsiness_visibility(
    rows: Sequence[Mapping[str, object]],
    visibility: Sequence[bool] | None = None,
) -> list[bool]:
    """Causal drowsiness visibility: face found + finite EAR + finite MAR."""
    if visibility is not None:
        return [bool(value) for value in visibility]
    output: list[bool] = []
    for row in rows:
        face = row.get("face_found", 1)
        face_value = _float(face)
        face_ok = True if math.isnan(face_value) else bool(face_value >= 0.5)
        ear = _float(row.get("ear"))
        mar = _float(row.get("mar"))
        output.append(bool(face_ok and math.isfinite(ear) and math.isfinite(mar)))
    return output


def distraction_visibility(
    rows: Sequence[Mapping[str, object]],
    pose_valid: Sequence[bool] | None = None,
) -> list[bool]:
    """Causal distraction visibility: face found + valid yaw/pitch."""
    if pose_valid is not None:
        return [bool(value) for value in pose_valid]
    output: list[bool] = []
    for row in rows:
        face = row.get("face_found", 1)
        face_value = _float(face)
        face_ok = True if math.isnan(face_value) else bool(face_value >= 0.5)
        if "pose_valid" in row and row.get("pose_valid") not in ("", None):
            pose_ok = _float(row.get("pose_valid")) >= 0.5
        elif "yaw" in row and "pitch" in row:
            pose_ok = math.isfinite(_float(row.get("yaw"))) and math.isfinite(
                _float(row.get("pitch"))
            )
        else:
            pose_ok = True
        output.append(bool(face_ok and pose_ok))
    return output


# ---------------------------------------------------------------------------
# Drowsiness
# ---------------------------------------------------------------------------


def _drowsiness_event_block(
    rows: Sequence[dict],
    states: Sequence[str],
    visible: Sequence[bool],
) -> dict:
    """Visible-only event metrics + missed-due-to-not-seen accounting."""
    rc = __import__("rule_cv")
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[(str(row["driver"]), str(row["session"]))].append(index)

    totals = {
        "drowsy_events": 0,
        "drowsy_detected_full": 0,
        "drowsy_detected_visible": 0,
        "drowsy_within_visible": 0,
        "drowsy_events_visible": 0,
        "drowsy_events_unseen": 0,
        "drowsy_unseen_detected_full": 0,
        "yawning_events": 0,
        "yawning_detected_full": 0,
        "yawning_detected_visible": 0,
        "yawning_within_visible": 0,
        "yawning_events_visible": 0,
        "yawning_events_unseen": 0,
        "yawning_unseen_detected_full": 0,
        "alert_episodes": 0,
        "alert_episodes_visible": 0,
        "alert_seconds": 0.0,
        "visible_alert_seconds": 0.0,
        "false_alarms_any": 0,
        "false_alarms_drowsy": 0,
        "false_alarms_yawning": 0,
        "visible_false_alarms_any": 0,
        "visible_false_alarms_drowsy": 0,
        "visible_false_alarms_yawning": 0,
        "no_face_only_false_alarms": 0,
    }
    for indices in groups.values():
        indices.sort(key=lambda i: int(rows[i]["frame_index"]))
        times = [float(rows[i]["timestamp"]) for i in indices]
        session_states = [states[i] for i in indices]
        session_visible = np.asarray([visible[i] for i in indices], dtype=bool)
        drowsy_truth = [
            bool(int(rows[i].get("y_drowsy", 0) or 0))
            and int(rows[i].get("m_drowsy", 0) or 0) == 1
            for i in indices
        ]
        yawn_truth = [
            bool(int(rows[i].get("y_yawning", 0) or 0))
            and int(rows[i].get("m_yawning_loose", 0) or 0) == 1
            for i in indices
        ]
        pred_drowsy_full = np.asarray(
            rc.sustained_mask([s == "drowsy" for s in session_states],
                              EVENT_MIN_PRED_FRAMES),
            dtype=bool,
        )
        pred_yawn_full = np.asarray(
            rc.sustained_mask([s == "yawning" for s in session_states],
                              EVENT_MIN_PRED_FRAMES),
            dtype=bool,
        )
        pred_non_alert_full = np.asarray(
            rc.sustained_mask([s != "alert" for s in session_states],
                              EVENT_MIN_PRED_FRAMES),
            dtype=bool,
        )
        pred_drowsy_vis = pred_drowsy_full & session_visible
        pred_yawn_vis = pred_yawn_full & session_visible
        pred_non_alert_vis = pred_non_alert_full & session_visible

        for name, truth, pred_full, pred_vis in (
            ("drowsy", drowsy_truth, pred_drowsy_full, pred_drowsy_vis),
            ("yawning", yawn_truth, pred_yawn_full, pred_yawn_vis),
        ):
            for start, end in rc.runs(truth):
                if times[end] - times[start] < EVENT_MIN_EVENT_SECONDS:
                    continue
                totals[f"{name}_events"] += 1
                full_inside = pred_full[start:end + 1]
                if full_inside.any():
                    totals[f"{name}_detected_full"] += 1
                vis_inside = session_visible[start:end + 1]
                if not vis_inside.any():
                    totals[f"{name}_events_unseen"] += 1
                    if full_inside.any():
                        totals[f"{name}_unseen_detected_full"] += 1
                    continue
                totals[f"{name}_events_visible"] += 1
                visible_pred = pred_vis[start:end + 1]
                if visible_pred.any():
                    totals[f"{name}_detected_visible"] += 1
                    first = start + int(np.argmax(visible_pred))
                    if times[first] <= times[start] + 1.0:
                        totals[f"{name}_within_visible"] += 1

        alert_truth = [
            not (bool(d) or bool(y)) for d, y in zip(drowsy_truth, yawn_truth)
        ]
        for start, end in rc.runs(alert_truth):
            duration = times[end] - times[start] if end > start else 0.0
            if duration < EVENT_MIN_EVENT_SECONDS:
                continue
            totals["alert_episodes"] += 1
            totals["alert_seconds"] += duration
            vis_inside = session_visible[start:end + 1]
            if vis_inside.any():
                totals["alert_episodes_visible"] += 1
                totals["visible_alert_seconds"] += duration
            full_any = bool(pred_non_alert_full[start:end + 1].any())
            vis_any = bool(pred_non_alert_vis[start:end + 1].any())
            if full_any:
                totals["false_alarms_any"] += 1
            if vis_any:
                totals["visible_false_alarms_any"] += 1
            if full_any and not vis_any:
                totals["no_face_only_false_alarms"] += 1
            if bool(pred_drowsy_full[start:end + 1].any()):
                totals["false_alarms_drowsy"] += 1
            if bool(pred_yawn_full[start:end + 1].any()):
                totals["false_alarms_yawning"] += 1
            if bool(pred_drowsy_vis[start:end + 1].any()):
                totals["visible_false_alarms_drowsy"] += 1
            if bool(pred_yawn_vis[start:end + 1].any()):
                totals["visible_false_alarms_yawning"] += 1

    drowsy_events = totals["drowsy_events"]
    yawn_events = totals["yawning_events"]
    drowsy_visible = totals["drowsy_events_visible"]
    yawn_visible = totals["yawning_events_visible"]
    visible_metrics = {
        "visible_event_drowsy_events": drowsy_visible,
        "visible_event_drowsy_detected": totals["drowsy_detected_visible"],
        "visible_event_drowsy_recall": _rate(
            totals["drowsy_detected_visible"], drowsy_visible
        ),
        "visible_event_drowsy_within_1s_rate": _rate(
            totals["drowsy_within_visible"], drowsy_visible
        ),
        "visible_event_yawning_events": yawn_visible,
        "visible_event_yawning_detected": totals["yawning_detected_visible"],
        "visible_event_yawning_recall": _rate(
            totals["yawning_detected_visible"], yawn_visible
        ),
        "visible_event_yawning_within_1s_rate": _rate(
            totals["yawning_within_visible"], yawn_visible
        ),
        "visible_event_alert_episodes": totals["alert_episodes_visible"],
        "visible_event_false_alarms_drowsy": totals["visible_false_alarms_drowsy"],
        "visible_event_false_alarms_yawning": totals["visible_false_alarms_yawning"],
        "visible_event_false_alarms_any": totals["visible_false_alarms_any"],
        "visible_event_drowsy_false_alarm_rate": _rate(
            totals["visible_false_alarms_drowsy"],
            totals["alert_episodes_visible"],
        ),
        "visible_event_yawning_false_alarm_rate": _rate(
            totals["visible_false_alarms_yawning"],
            totals["alert_episodes_visible"],
        ),
        "visible_event_false_alarm_rate": _rate(
            totals["visible_false_alarms_any"],
            totals["alert_episodes_visible"],
        ),
        "visible_event_false_alarms_per_min": _rate(
            totals["visible_false_alarms_any"],
            totals["visible_alert_seconds"] / 60.0,
        ),
    }
    events_total = drowsy_events + yawn_events
    events_visible = drowsy_visible + yawn_visible
    events_unseen = (
        totals["drowsy_events_unseen"] + totals["yawning_events_unseen"]
    )
    unseen_detected = (
        totals["drowsy_unseen_detected_full"]
        + totals["yawning_unseen_detected_full"]
    )
    missed = events_unseen - unseen_detected
    full_recall_combined = _rate(
        totals["drowsy_detected_full"] + totals["yawning_detected_full"],
        events_total,
    )
    visible_recall_combined = _rate(
        totals["drowsy_detected_visible"] + totals["yawning_detected_visible"],
        events_visible,
    )
    full_drowsy_recall = _rate(totals["drowsy_detected_full"], drowsy_events)
    full_yawn_recall = _rate(totals["yawning_detected_full"], yawn_events)
    accounting = {
        "events_total_scoped": events_total,
        "events_with_visible_frames": events_visible,
        "events_unseen": events_unseen,
        "events_unseen_detected_full": unseen_detected,
        "events_missed_due_to_not_seen": missed,
        "missed_due_to_not_seen_rate": _rate(missed, events_unseen),
        "missed_due_to_not_seen_rate_total": _rate(missed, events_total),
        "full_vs_visible_recall_delta": (
            full_recall_combined - visible_recall_combined
            if math.isfinite(full_recall_combined)
            and math.isfinite(visible_recall_combined)
            else float("nan")
        ),
        "full_vs_visible_drowsy_recall_delta": (
            full_drowsy_recall - visible_metrics["visible_event_drowsy_recall"]
            if math.isfinite(full_drowsy_recall)
            and math.isfinite(visible_metrics["visible_event_drowsy_recall"])
            else float("nan")
        ),
        "full_vs_visible_yawning_recall_delta": (
            full_yawn_recall - visible_metrics["visible_event_yawning_recall"]
            if math.isfinite(full_yawn_recall)
            and math.isfinite(visible_metrics["visible_event_yawning_recall"])
            else float("nan")
        ),
        "drowsy_events_total_scoped": drowsy_events,
        "drowsy_events_with_visible_frames": drowsy_visible,
        "drowsy_events_unseen": totals["drowsy_events_unseen"],
        "drowsy_events_unseen_detected_full": totals["drowsy_unseen_detected_full"],
        "drowsy_events_missed_due_to_not_seen": (
            totals["drowsy_events_unseen"] - totals["drowsy_unseen_detected_full"]
        ),
        "yawning_events_total_scoped": yawn_events,
        "yawning_events_with_visible_frames": yawn_visible,
        "yawning_events_unseen": totals["yawning_events_unseen"],
        "yawning_events_unseen_detected_full": totals["yawning_unseen_detected_full"],
        "yawning_events_missed_due_to_not_seen": (
            totals["yawning_events_unseen"]
            - totals["yawning_unseen_detected_full"]
        ),
        "no_face_fallback_false_alarms": totals["no_face_only_false_alarms"],
        "no_face_only_false_alarms": totals["no_face_only_false_alarms"],
    }
    return {**visible_metrics, **accounting}


def drowsiness_dual_metrics(
    rows: Sequence[dict],
    states: Sequence[str],
    visibility: Sequence[bool] | None = None,
) -> dict:
    """Full + visible-only drowsiness metrics with not-seen accounting."""
    rc = __import__("rule_cv")
    if len(rows) != len(states):
        raise ValueError("rows and states must have equal length")
    vis = drowsiness_visibility(rows, visibility)
    # Keep the existing scored-row convention (ignore unscored rows).
    keep = [index for index, row in enumerate(rows) if _truth_state(row)]
    scored_rows = [rows[i] for i in keep]
    scored_states = [states[i] for i in keep]
    scored_vis = [vis[i] for i in keep]
    truth = np.asarray(
        [STATE_INDEX[_truth_state(row)] for row in scored_rows], dtype=np.int8
    )
    counts = rc.score_counts(list(range(len(scored_rows))), scored_states, truth)
    flat = rc.flat_metrics(counts)
    events = rc.empty_events()
    by_session: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(scored_rows):
        by_session[(row["driver"], row["session"])].append(index)
    for indices in by_session.values():
        indices.sort(key=lambda i: int(scored_rows[i]["frame_index"]))
        session_rows = [scored_rows[i] for i in indices]
        session_states = [scored_states[i] for i in indices]
        rc.merge_events(events, rc.session_events(session_rows, session_states))
    full_rates = {f"event_{key}": value for key, value in rc.event_rates(events).items()}
    full = {**flat, **full_rates}

    visible_indices = [i for i, flag in enumerate(scored_vis) if flag]
    visible_truth = truth[visible_indices]
    visible_states = [scored_states[i] for i in visible_indices]
    visible_counts = rc.score_counts(
        list(range(len(visible_indices))), visible_states, visible_truth
    )
    visible_flat = {
        f"visible_{key}": value
        for key, value in rc.flat_metrics(visible_counts).items()
    }
    event_block = _drowsiness_event_block(
        scored_rows, scored_states, scored_vis
    )
    frames_total = len(scored_rows)
    frames_visible = int(sum(scored_vis))
    accounting = {
        "frames_total": frames_total,
        "frames_visible": frames_visible,
        "frames_no_face": frames_total - frames_visible,
    }
    return {**full, **visible_flat, **event_block, **accounting}


# ---------------------------------------------------------------------------
# Distraction
# ---------------------------------------------------------------------------


def _aux_pair(row: Mapping[str, object], aux: Mapping | None) -> tuple[bool, bool]:
    if aux is not None:
        key = (str(row["session"]), int(row["frame_index"]))
        value = aux.get(key)
        if isinstance(value, Mapping):
            return bool(int(value.get("m_scorable", 1))), bool(
                int(value.get("y_unobservable", 0))
            )
        if isinstance(value, (tuple, list)) and len(value) >= 2:
            return bool(int(value[0])), bool(int(value[1]))
    return bool(int(row.get("m_scorable", 1) or 0)), bool(
        int(row.get("y_unobservable", 0) or 0)
    )


def distraction_dual_metrics(
    rows: Sequence[dict],
    prediction: Sequence[int] | np.ndarray,
    aux_lookup: Mapping | None = None,
    visibility: Sequence[bool] | None = None,
) -> dict:
    """Full + visible-only distraction metrics with not-seen accounting."""
    rdc = __import__("rule_distraction_cv")
    pred = np.asarray(prediction, dtype=bool)
    if len(pred) != len(rows):
        raise ValueError("rows and prediction must have equal length")
    vis = np.asarray(distraction_visibility(rows, visibility), dtype=bool)
    y = np.asarray([int(row["y_distracted"]) for row in rows], dtype=bool)
    scorable = np.asarray([_aux_pair(row, aux_lookup)[0] for row in rows], dtype=bool)
    unobservable = np.asarray([_aux_pair(row, aux_lookup)[1] for row in rows], dtype=bool)
    lookup: dict[tuple[str, int], tuple[int, int]] = {
        (str(row["session"]), int(row["frame_index"])): (
            int(_aux_pair(row, aux_lookup)[0]),
            int(_aux_pair(row, aux_lookup)[1]),
        )
        for row in rows
    }
    frame_full = rdc.frame_metrics(y, pred, scorable, unobservable)
    event_full = rdc.scoped_event_metrics(rows, pred, lookup, strict=True)
    frame_visible = rdc.frame_metrics(
        y, pred, scorable, unobservable, visible=vis
    )
    visible_frame = {
        f"visible_{key}": value for key, value in frame_visible.items()
    }

    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row["session"])].append(index)
    totals = {
        "events": 0,
        "events_visible": 0,
        "events_unseen": 0,
        "unseen_detected_full": 0,
        "detected_visible": 0,
        "within_visible": 0,
        "coverage_visible": 0,
        "lags_visible": [],
        "alert_episodes": 0,
        "alert_episodes_visible": 0,
        "alert_seconds": 0.0,
        "visible_alert_seconds": 0.0,
        "false_alarms": 0,
        "visible_false_alarms": 0,
        "no_face_only_false_alarms": 0,
    }
    for indices in groups.values():
        indices.sort(key=lambda i: int(rows[i]["frame_index"]))
        times = np.asarray([float(rows[i]["timestamp"]) for i in indices])
        truth = y[indices]
        pred_sess = np.asarray(
            rdc.sustained_mask(pred[indices], rdc.MIN_PRED_FRAMES), dtype=bool
        )
        visible_sess = vis[indices]
        mask_sess = scorable[indices]
        unobs_sess = unobservable[indices]
        for start, end in rdc.runs(truth):
            if times[end] - times[start] < rdc.MIN_EVENT_SECONDS:
                continue
            if not mask_sess[start:end + 1].any():
                continue
            if unobs_sess[start:end + 1].any():
                continue
            totals["events"] += 1
            full_inside = pred_sess[start:end + 1]
            vis_inside = visible_sess[start:end + 1]
            if not vis_inside.any():
                totals["events_unseen"] += 1
                if full_inside.any():
                    totals["unseen_detected_full"] += 1
                continue
            totals["events_visible"] += 1
            visible_pred = full_inside & vis_inside
            if visible_pred.any():
                totals["detected_visible"] += 1
                first_local = int(np.argmax(visible_pred))
                lag = float(times[start + first_local] - times[start])
                totals["lags_visible"].append(lag)
                if lag <= 1.0:
                    totals["within_visible"] += 1
                if visible_pred.sum() >= 0.5 * vis_inside.sum():
                    totals["coverage_visible"] += 1
        for start, end in rdc.runs(~truth):
            if times[end] - times[start] < rdc.MIN_EVENT_SECONDS:
                continue
            totals["alert_episodes"] += 1
            totals["alert_seconds"] += float((~truth[start:end + 1]).sum()) / rdc.SAMPLE_FPS
            vis_inside = visible_sess[start:end + 1]
            if vis_inside.any():
                totals["alert_episodes_visible"] += 1
                totals["visible_alert_seconds"] += float(vis_inside.sum()) / rdc.SAMPLE_FPS
            full_any = bool(pred_sess[start:end + 1].any())
            vis_any = bool((pred_sess[start:end + 1] & vis_inside).any())
            if full_any:
                totals["false_alarms"] += 1
            if vis_any:
                totals["visible_false_alarms"] += 1
            if full_any and not vis_any:
                totals["no_face_only_false_alarms"] += 1

    events = totals["events"]
    events_visible = totals["events_visible"]
    events_unseen = totals["events_unseen"]
    unseen_detected = totals["unseen_detected_full"]
    missed = events_unseen - unseen_detected
    visible_event = {
        "visible_scoped_events": events_visible,
        "visible_detected": totals["detected_visible"],
        "visible_event_recall": _rate(totals["detected_visible"], events_visible),
        "visible_event_within_1s": _rate(totals["within_visible"], events_visible),
        "visible_event_coverage_50": _rate(
            totals["coverage_visible"], events_visible
        ),
        "visible_alert_episodes": totals["alert_episodes_visible"],
        "visible_false_alarms": totals["visible_false_alarms"],
        "visible_event_false_alarm_rate": _rate(
            totals["visible_false_alarms"], totals["alert_episodes_visible"]
        ),
        "visible_event_false_alarms_per_min": _rate(
            totals["visible_false_alarms"], totals["visible_alert_seconds"] / 60.0
        ),
        "visible_alert_seconds": totals["visible_alert_seconds"],
        "visible_median_lag": (
            float(np.median(totals["lags_visible"]))
            if totals["lags_visible"]
            else float("nan")
        ),
    }
    full_event_recall = float(event_full.get("event_recall", float("nan")))
    visible_event_recall = visible_event["visible_event_recall"]
    frames_total = int(np.sum(scorable & ~unobservable))
    frames_visible = int(np.sum(scorable & ~unobservable & vis))
    accounting = {
        "frames_total": frames_total,
        "frames_visible": frames_visible,
        "frames_no_face": frames_total - frames_visible,
        "events_total_scoped": events,
        "events_with_visible_frames": events_visible,
        "events_unseen": events_unseen,
        "events_unseen_detected_full": unseen_detected,
        "events_missed_due_to_not_seen": missed,
        "missed_due_to_not_seen_rate": _rate(missed, events_unseen),
        "missed_due_to_not_seen_rate_total": _rate(missed, events),
        "full_vs_visible_recall_delta": (
            full_event_recall - visible_event_recall
            if math.isfinite(full_event_recall)
            and math.isfinite(visible_event_recall)
            else float("nan")
        ),
        "no_face_fallback_false_alarms": totals["no_face_only_false_alarms"],
        "no_face_only_false_alarms": totals["no_face_only_false_alarms"],
    }
    return {
        **frame_full,
        **event_full,
        **visible_frame,
        **visible_event,
        **accounting,
    }


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------


ACCOUNTING_KEYS = (
    "frames_total",
    "frames_visible",
    "frames_no_face",
    "events_total_scoped",
    "events_with_visible_frames",
    "events_unseen",
    "events_unseen_detected_full",
    "events_missed_due_to_not_seen",
    "missed_due_to_not_seen_rate",
    "missed_due_to_not_seen_rate_total",
    "full_vs_visible_recall_delta",
    "no_face_fallback_false_alarms",
)


def dual_table_row(task: str, system: str, metrics: Mapping[str, object]) -> dict:
    """Flatten one system's dual metrics into a CSV-friendly row."""
    row: dict[str, object] = {"task": task, "system": system}
    for key, value in metrics.items():
        row[str(key)] = value
    return row


__all__ = [
    "ACCOUNTING_KEYS",
    "distraction_dual_metrics",
    "distraction_visibility",
    "drowsiness_dual_metrics",
    "drowsiness_visibility",
    "dual_table_row",
]
