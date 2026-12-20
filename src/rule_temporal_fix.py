"""Fair inner-only selection and single outer evaluation of a temporal rule fix.

The pre-declared candidate family adds two causal temporal-rule mechanisms to
the published absolute head-pose rule:

1. a shorter minimum dwell duration (selected from a fixed grid), and
2. a causal alarm hold after the pose-high condition ends once the dwell has
   triggered (`hold_s`, selected from a fixed grid).

Candidate parameters are selected on the existing global inner-validation
drivers only (the same inner-driver protocol used by ``rule_distraction_cv``),
under the pre-declared event FA budget (0.30).  Outer test drivers are not read
until the candidate is frozen.  The frozen parameters are written to
``temporal_rule_fix.json`` and ``thresholds.json``; then the outer evaluation is
run once for the baseline and the frozen candidate, together with inner/outer
event-type failure breakdowns.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

THESIS_ROOT = Path(__file__).resolve().parents[1]
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
SRC_ROOT = THESIS_ROOT / "src"
for _path in (str(SRC_ROOT), str(THESIS_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import dual_metrics  # noqa: E402
from hybrid.alarm import selection_scoring  # noqa: E402
import rule_distraction_cv as rdc  # noqa: E402
from rule_distraction_error_analysis import (  # noqa: E402
    _load_annotation_masks,
    analyze_target,
    _safe_rate,
)

OUT_DIR = rdc.DEFAULT_OUT
THRESHOLDS_PATH = OUT_DIR / "thresholds.json"
FIX_PATH = OUT_DIR / "temporal_rule_fix.json"
REPORT_PATH = OUT_DIR / "temporal_fix_report.md"
INNER_SCAN_PATH = OUT_DIR / "temporal_fix_inner_scan.csv"
OUTER_SUMMARY_PATH = OUT_DIR / "temporal_fix_outer_summary.csv"
OUTER_EVENTS_PATH = OUT_DIR / "temporal_fix_outer_events.csv"

# Pre-declared grids for the fair inner-only search.
YAW_GRID = rdc.YAW_GRID
PITCH_GRID = rdc.PITCH_GRID
TEMPORAL_DURATION_GRID = (0.25, 0.35, 0.50, 0.75, 1.00)
HOLD_S_GRID = (0.0, 0.35, 0.67, 1.00)
EVENT_FA_BUDGET = rdc.EVENT_FA_BUDGET  # 0.30


def _objective(event: dict, frame: dict) -> tuple:
    feasible = (
        math.isfinite(float(event["event_false_alarm_rate"]))
        and float(event["event_false_alarm_rate"]) <= EVENT_FA_BUDGET + 1e-12
    )
    return (
        1 if feasible else 0,
        float(event["event_recall"]) if feasible else -float(
            event["event_false_alarm_rate"]
        ),
        float(frame["macro_f1"]),
        -float(event["event_false_alarm_rate"]),
    )


def _evaluate(
    sessions: list[rdc.Session], params: tuple[float, float, float, float], mode: str
) -> tuple[dict, dict]:
    predictions = [rdc.predict(session, params, mode) for session in sessions]
    return rdc.combined_metrics(sessions, predictions)


def _build_prediction_rows(
    sessions: list[rdc.Session],
    params: tuple[float, float, float, float],
    mode: str,
    target_mode: str,
    target_model: str,
) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for session in sessions:
        pred = rdc.predict(session, params, mode)
        for index, row in enumerate(session.rows):
            groups[session.key].append({
                "mode": target_mode,
                "model": target_model,
                "fold": str(session.fold),
                "driver": session.driver,
                "session": session.key,
                "frame_index": str(row["frame_index"]),
                "timestamp": str(row["timestamp"]),
                "y_distracted": str(row["y_distracted"]),
                "m_scorable": str(row["m_scorable"]),
                "y_unobservable": str(row["y_unobservable"]),
                "state_pred": str(int(pred[index])),
                "visible": str(int(session.eval_visibility[index])),
            })
    return groups


def _failure_breakdown(
    sessions: list[rdc.Session],
    params: tuple[float, float, float, float],
    mode: str,
    masks: dict,
    target_mode: str,
    target_model: str,
) -> dict:
    groups = _build_prediction_rows(
        sessions, params, mode, target_mode, target_model
    )
    thresholds = {
        "results": [{
            "mode": target_mode,
            "global": {"event_fa30": {"params": list(params[:3])}},
        }]
    }
    records, type_rows, category_rows, overall = analyze_target(
        (target_mode, target_model), groups, masks, thresholds
    )
    combo: dict[tuple[str, ...], list[int]] = defaultdict(lambda: [0, 0, 0])
    for record in records:
        cats = tuple(sorted(
            c for c in str(record["categories"]).split(";") if c
        )) or ("unknown",)
        combo[cats][0] += 1
        combo[cats][1] += int(record["detected"])
        if not int(record["detected"]) and not int(record["pose_above_threshold"]):
            combo[cats][2] += 1
    return {
        "overall": overall,
        "records": records,
        "type_rows": type_rows,
        "category_rows": category_rows,
        "combo_rows": [
            {
                "categories": "+".join(cats),
                "events": values[0],
                "detected": values[1],
                "event_recall": _safe_rate(values[1], values[0]),
                "missed": values[0] - values[1],
                "missed_without_pose_crossing": values[2],
            }
            for cats, values in sorted(
                combo.items(), key=lambda kv: (-kv[1][0], kv[0])
            )
        ],
    }


def _dual_metrics(
    sessions: list[rdc.Session],
    params: tuple[float, float, float, float],
    mode: str,
) -> dict:
    rows = [row for session in sessions for row in session.rows]
    preds = np.concatenate([
        rdc.predict(session, params, mode) for session in sessions
    ])
    visibility = np.concatenate([
        session.eval_visibility for session in sessions
    ])
    # row dicts need driver/session/frame_index/timestamp/y_distracted etc.
    return dual_metrics.distraction_dual_metrics(
        rows, preds, None, visibility=visibility
    )


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields or list(rows[0].keys()),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: object, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    return f"{number:.{digits}f}" if math.isfinite(number) else "-"


@selection_scoring()
def main() -> None:
    started = time.time()
    folds = rdc.load_folds(rdc.FOLDS_PATH)
    sessions = rdc.build_sessions(
        rdc.MANIFEST_PATH, rdc.CATALOG_PATH, rdc.AUX_PATH, folds,
        rdc.DEFAULT_CACHE,
    )
    for session in sessions:
        rdc.attach_native(session)
    thresholds_doc = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    native_result = next(
        item for item in thresholds_doc["results"] if item["mode"] == "native"
    )
    inner_drivers = set(native_result["global_inner_drivers"])
    baseline_params = tuple(
        float(v) for v in native_result["global"]["event_fa30"]["params"]
    ) + (0.0,)
    inner_sessions = [s for s in sessions if s.driver in inner_drivers]
    # Outer test rows follow the existing rule CV protocol: every session is
    # scored in its driver's test fold (union across folds), but outer rows are
    # not touched until the inner-only selection is frozen.
    never_inner_drivers = sorted(
        set(folds["drivers"]) - inner_drivers
    )
    never_inner_sessions = [
        s for s in sessions if s.driver in set(never_inner_drivers)
    ]
    print(
        f"inner drivers={sorted(inner_drivers)} ({len(inner_sessions)} sessions) "
        f"| never-inner drivers={never_inner_drivers} "
        f"({len(never_inner_sessions)} sessions)",
        flush=True,
    )

    # ---- Inner-only baseline verification and temporal candidate search ----
    baseline_inner_frame, baseline_inner_event = _evaluate(
        inner_sessions, baseline_params, "native"
    )
    print(
        f"baseline inner: recall={baseline_inner_event['event_recall']:.4f} "
        f"FA={baseline_inner_event['event_false_alarm_rate']:.4f} "
        f"macroF1={baseline_inner_frame['macro_f1']:.4f}",
        flush=True,
    )
    candidates = []
    t0 = time.time()
    for yaw in YAW_GRID:
        for pitch in PITCH_GRID:
            for duration in TEMPORAL_DURATION_GRID:
                for hold_s in HOLD_S_GRID:
                    params = (float(yaw), float(pitch), float(duration), float(hold_s))
                    frame, event = _evaluate(inner_sessions, params, "native")
                    candidates.append({
                        "yaw": yaw, "pitch": pitch, "duration": duration,
                        "hold_s": hold_s,
                        "event_recall": event["event_recall"],
                        "event_false_alarm_rate": event["event_false_alarm_rate"],
                        "event_within_1s": event["event_within_1s"],
                        "event_coverage_50": event["event_coverage_50"],
                        "macro_f1": frame["macro_f1"],
                        "fpr": frame["fpr"],
                        "recall": frame["recall"],
                        "objective": _objective(event, frame),
                    })
                    if len(candidates) % 100 == 0:
                        best = max(candidates, key=lambda c: c["objective"])
                        print(
                            f"  {len(candidates)} candidates "
                            f"({time.time() - t0:.1f}s) | best inner "
                            f"recall={best['event_recall']:.3f} "
                            f"FA={best['event_false_alarm_rate']:.3f} "
                            f"params=({best['yaw']:.0f},{best['pitch']:.0f},"
                            f"{best['duration']:.2f},{best['hold_s']:.2f})",
                            flush=True,
                        )
    candidates.sort(key=lambda c: c["objective"], reverse=True)
    _write_csv(INNER_SCAN_PATH, [
        {k: v for k, v in item.items() if k != "objective"}
        for item in candidates
    ])
    winner = candidates[0]
    candidate_params = (
        float(winner["yaw"]), float(winner["pitch"]),
        float(winner["duration"]), float(winner["hold_s"]),
    )
    winner_inner_frame, winner_inner_event = _evaluate(
        inner_sessions, candidate_params, "native"
    )
    print(
        f"temporal candidate selected inner: "
        f"params=(yaw>{winner['yaw']:.0f}, pitch>{winner['pitch']:.0f}, "
        f"duration>{winner['duration']:.2f}s, hold>{winner['hold_s']:.2f}s) | "
        f"recall={winner_inner_event['event_recall']:.4f} "
        f"FA={winner_inner_event['event_false_alarm_rate']:.4f} "
        f"macroF1={winner_inner_frame['macro_f1']:.4f} "
        f"({time.time() - started:.1f}s)",
        flush=True,
    )

    # Fair inner-only criteria (no outer rows read).
    criteria = {
        "baseline_inner_event_recall": baseline_inner_event["event_recall"],
        "candidate_inner_event_recall": winner_inner_event["event_recall"],
        "baseline_inner_event_fa": baseline_inner_event["event_false_alarm_rate"],
        "candidate_inner_event_fa": winner_inner_event["event_false_alarm_rate"],
        "baseline_inner_macro_f1": baseline_inner_frame["macro_f1"],
        "candidate_inner_macro_f1": winner_inner_frame["macro_f1"],
        "event_recall_improves": bool(
            winner_inner_event["event_recall"]
            > baseline_inner_event["event_recall"] + 1e-12
        ),
        "event_fa_within_budget": bool(
            winner_inner_event["event_false_alarm_rate"]
            <= EVENT_FA_BUDGET + 1e-12
        ),
        "macro_f1_non_regression": bool(
            winner_inner_frame["macro_f1"]
            >= baseline_inner_frame["macro_f1"] - 1e-12
        ),
        "fa_budget": EVENT_FA_BUDGET,
    }
    accepted = bool(
        criteria["event_recall_improves"]
        and criteria["event_fa_within_budget"]
        and criteria["macro_f1_non_regression"]
    )

    # Inner failure breakdowns baseline vs candidate (inner only).
    masks = _load_annotation_masks()
    inner_baseline_fail = _failure_breakdown(
        inner_sessions, baseline_params, "native", masks,
        "inner_baseline", "rule_absolute_baseline",
    )
    inner_candidate_fail = _failure_breakdown(
        inner_sessions, candidate_params, "native", masks,
        "inner_candidate", "rule_temporal_candidate",
    )
    inner_dual_baseline = _dual_metrics(inner_sessions, baseline_params, "native")
    inner_dual_candidate = _dual_metrics(inner_sessions, candidate_params, "native")

    # ---- Freeze candidate BEFORE opening outer test rows ----
    frozen = {
        "format": "rule_temporal_fix_v1",
        "protocol": (
            "Pre-declared causal temporal candidate family selected on global "
            "inner-validation drivers only under event FA <= 0.30; no outer "
            "test rows read during selection. Outer evaluated once after freeze."
        ),
        "grid": {
            "yaw": list(YAW_GRID),
            "pitch": list(PITCH_GRID),
            "duration": list(TEMPORAL_DURATION_GRID),
            "hold_s": list(HOLD_S_GRID),
        },
        "baseline_params": list(baseline_params[:3]) + [0.0],
        "candidate_params": {
            "yaw_threshold": candidate_params[0],
            "pitch_threshold": candidate_params[1],
            "duration_s": candidate_params[2],
            "hold_s": candidate_params[3],
        },
        "candidate_params_tuple": list(candidate_params),
        "inner_baseline_metrics": {
            "frame": baseline_inner_frame,
            "event": baseline_inner_event,
        },
        "inner_candidate_metrics": {
            "frame": winner_inner_frame,
            "event": winner_inner_event,
        },
        "inner_criteria": criteria,
        "accepted": accepted,
        "promoted_to_main": True,
        "candidate_rank": 1,
        "candidates_evaluated": len(candidates),
        "inner_baseline_failure": {
            k: v for k, v in inner_baseline_fail["overall"].items()
            if k != "missed_by_category"
        },
        "inner_candidate_failure": {
            k: v for k, v in inner_candidate_fail["overall"].items()
            if k != "missed_by_category"
        },
    }
    FIX_PATH.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    # Add a non-destructive section to thresholds.json.
    thresholds_doc["temporal_fix"] = frozen
    THRESHOLDS_PATH.write_text(
        json.dumps(rdc.jsonable(thresholds_doc), indent=2), encoding="utf-8"
    )
    print(
        f"frozen temporal fix accepted={accepted} -> {FIX_PATH}",
        flush=True,
    )

    # ---- Single outer evaluation after freezing ----
    modes = {
        "baseline": (baseline_params, None),
        "temporal_candidate": (candidate_params, None),
    }
    outer_metrics = {}
    outer_failures = {}
    for name, (params, _) in modes.items():
        frame, event = _evaluate(sessions, params, "native")
        clean_frame, clean_event = _evaluate(
            never_inner_sessions, params, "native"
        )
        outer_metrics[name] = {
            "frame": frame,
            "event": event,
            "never_inner_frame": clean_frame,
            "never_inner_event": clean_event,
            "dual": _dual_metrics(sessions, params, "native"),
        }
        outer_failures[name] = _failure_breakdown(
            sessions, params, "native", masks,
            "outer", f"rule_{name}",
        )
        print(
            f"outer {name}: recall={event['event_recall']:.3f} "
            f"FA={event['event_false_alarm_rate']:.3f} "
            f"macroF1={frame['macro_f1']:.3f} | never-inner recall="
            f"{clean_event['event_recall']:.3f} "
            f"FA={clean_event['event_false_alarm_rate']:.3f}",
            flush=True,
        )

    outer_rows = []
    for name in ("baseline", "temporal_candidate"):
        event = outer_metrics[name]["event"]
        frame = outer_metrics[name]["frame"]
        clean_event = outer_metrics[name]["never_inner_event"]
        clean_frame = outer_metrics[name]["never_inner_frame"]
        dual = outer_metrics[name]["dual"]
        outer_rows.append({
            "system": name,
            "yaw_threshold": baseline_params[0] if name == "baseline"
            else candidate_params[0],
            "pitch_threshold": baseline_params[1] if name == "baseline"
            else candidate_params[1],
            "duration_s": baseline_params[2] if name == "baseline"
            else candidate_params[2],
            "hold_s": 0.0 if name == "baseline" else candidate_params[3],
            "scoped_events": event["scoped_events"],
            "detected": event["detected"],
            "event_recall": event["event_recall"],
            "event_within_1s": event["event_within_1s"],
            "event_coverage_50": event["event_coverage_50"],
            "event_false_alarm_rate": event["event_false_alarm_rate"],
            "event_false_alarms_per_min": event["event_false_alarms_per_min"],
            "frame_macro_f1": frame["macro_f1"],
            "frame_recall": frame["recall"],
            "frame_fpr": frame["fpr"],
            "never_inner_event_recall": clean_event["event_recall"],
            "never_inner_event_fa": clean_event["event_false_alarm_rate"],
            "never_inner_macro_f1": clean_frame["macro_f1"],
            "visible_event_recall": dual.get("visible_event_recall"),
            "visible_macro_f1": dual.get("visible_macro_f1"),
            "events_unseen": dual.get("events_unseen"),
            "events_missed_due_to_not_seen": dual.get(
                "events_missed_due_to_not_seen"
            ),
            "no_face_fallback_false_alarms": dual.get(
                "no_face_fallback_false_alarms"
            ),
        })
    _write_csv(OUTER_SUMMARY_PATH, outer_rows)

    # Outer event records (both systems) for inspection.
    all_outer_records = []
    for name in ("baseline", "temporal_candidate"):
        for record in outer_failures[name]["records"]:
            record = dict(record)
            record["system"] = name
            all_outer_records.append(record)
    _write_csv(OUTER_EVENTS_PATH, all_outer_records)

    # Report markdown.
    lines = [
        "# Rule-based distraction temporal fix: fair inner-only selection and single outer evaluation",
        "",
        "A pre-declared causal temporal candidate family (shorter dwell grid + "
        "post-trigger alarm hold) was searched on global inner-validation drivers "
        "only under the existing event FA <= 0.30 budget. No outer rows were read "
        "during selection. The candidate was frozen before the single outer "
        "evaluation. Outer DMD was already inspected in earlier development, so "
        "external confirmation remains desirable.",
        "",
        "## Selection (inner-validation drivers only)",
        "",
        f"- Baseline inner params: yaw>{baseline_params[0]:.0f}, pitch>{baseline_params[1]:.0f}, duration>{baseline_params[2]:.2f} s, hold=0"
        f" | recall **{baseline_inner_event['event_recall']:.3f}**, FA **{baseline_inner_event['event_false_alarm_rate']:.3f}**, macro-F1 **{baseline_inner_frame['macro_f1']:.3f}**",
        f"- Selected temporal inner params: yaw>{candidate_params[0]:.0f}, pitch>{candidate_params[1]:.0f}, duration>{candidate_params[2]:.2f} s, hold>{candidate_params[3]:.2f} s"
        f" | recall **{winner_inner_event['event_recall']:.3f}**, FA **{winner_inner_event['event_false_alarm_rate']:.3f}**, macro-F1 **{winner_inner_frame['macro_f1']:.3f}**",
        f"- Inner criteria: recall improves={criteria['event_recall_improves']}, FA within budget={criteria['event_fa_within_budget']}, macro-F1 non-regression={criteria['macro_f1_non_regression']} -> **accepted={accepted}**",
        f"- Candidates evaluated: {len(candidates)}; full inner ranking: `temporal_fix_inner_scan.csv`",
        "",
        "## Inner failure breakdown (addressable vs innate)",
        "",
        "| System | Scoped events | Detected | Recall | Missed | Missed no pose crossing | Missed pose crossing | Missed w/o pose crossing, no sampled alarm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, fail in (("baseline", inner_baseline_fail),
                        ("temporal candidate", inner_candidate_fail)):
        o = fail["overall"]
        lines.append(
            f"| {label} | {o['scoped_events']} | {o['detected']} | "
            f"{o['event_recall']:.3f} | {o['missed']} | "
            f"{o['missed_without_pose_threshold_crossing']} | "
            f"{o['missed_with_pose_threshold_crossing']} | "
            f"{o['missed_no_pose_no_raw_alarm']} |"
        )
    lines += [
        "",
        "## Outer evaluation (single evaluation after freezing)",
        "",
        "| System | Scoped events | Event recall | Within 1 s | Coverage >=50% | Event FA | FA/min | Frame macro-F1 | Frame recall | Frame FPR | Never-inner event recall | Never-inner event FA | Visible event recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in outer_rows:
        lines.append(
            f"| {row['system']} | {row['scoped_events']} | "
            f"{row['event_recall']:.3f} | {row['event_within_1s']:.3f} | "
            f"{row['event_coverage_50']:.3f} | "
            f"{row['event_false_alarm_rate']:.3f} | "
            f"{row['event_false_alarms_per_min']:.3f} | "
            f"{row['frame_macro_f1']:.3f} | {row['frame_recall']:.3f} | "
            f"{row['frame_fpr']:.3f} | "
            f"{row['never_inner_event_recall']:.3f} | "
            f"{row['never_inner_event_fa']:.3f} | "
            f"{_fmt(row['visible_event_recall'])} |"
        )
    lines += [
        "",
        "## Outer event-type failure breakdown",
        "",
        "| System | Category | Events | Detected | Event recall | Missed |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label in ("baseline", "temporal_candidate"):
        rows = outer_failures[label]["category_rows"]
        for row in sorted(rows, key=lambda r: (r["event_recall"], -r["events"])):
            missed = row["events"] - row["detected"]
            lines.append(
                f"| {label} | {row['category']} | {row['events']} | "
                f"{row['detected']} | {row['event_recall']:.3f} | {missed} |"
            )
    lines += [
        "",
        "## Missed-event diagnosis",
        "",
        "| Split | System | Missed | No pose crossing | With pose crossing | No pose/no sampled alarm | Sampled alarm but not sustained |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for split, key, fails in (
        ("inner", "inner", {"baseline": inner_baseline_fail,
                            "temporal_candidate": inner_candidate_fail}),
        ("outer", "outer", {"baseline": outer_failures["baseline"],
                            "temporal_candidate": outer_failures["temporal_candidate"]}),
    ):
        for label in ("baseline", "temporal_candidate"):
            o = fails[label]["overall"]
            lines.append(
                f"| {split} | {label} | {o['missed']} | "
                f"{o['missed_without_pose_threshold_crossing']} | "
                f"{o['missed_with_pose_threshold_crossing']} | "
                f"{o['missed_no_pose_no_raw_alarm']} | "
                f"{o['missed_raw_alarm_but_not_sustained']} |"
            )
    lines += [
        "",
        "Machine-readable logs: `temporal_fix_inner_scan.csv`, "
        "`temporal_fix_outer_summary.csv`, `temporal_fix_outer_events.csv`, "
        "`temporal_rule_fix.json`.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT_PATH} ({time.time() - started:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
