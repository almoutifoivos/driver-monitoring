"""How often the hybrid falls back to one system, and how much each system counts.

Replays the live hybrid on all recordings from face signals and the saved CNN
scores (``live_replay_eval.py``), with the models of the fold that held the driver
out.  The script stops if any decision differs from the saved live run.  For the
videos, the live face detector runs once and its signals are saved without rounding
in ``outputs/live_replay/hybrid_signals`` (a few minutes); later runs reuse them.

For every sample (3 per second) and alarm:

* **mode**: both systems used, CNN only (the rules have no face), rules only (the
  CNN has no face), or neither;
* **CNN share**: the hybrid adds ``g * logit(p_cnn)`` and ``(1-g) * logit(p_rule)``,
  where g is the CNN weight.  The share is the size of the CNN's term divided by
  the size of both terms.  0.5 means that both counted equally;
* **decided by**: what each system's evidence alone would give through the same
  calibration, threshold and decoder.  If the two disagree, the system that the
  final decision follows decided it.

Drowsy and yawning use the 16 drowsiness videos, distraction the 65 sessions.
Session frames outside the labelled dataset have no saved crop, so the CNN never saw
them.  They are replayed but not counted: that is not a missing face.

Run from ``deep-learning-model`` after ``live_replay_eval.py``::

    ..\\venv-dl\\Scripts\\python.exe src\\hybrid_influence.py
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import live_replay_eval as replay
from hybrid.features import logit
from hybrid.rgh import BinaryDecoder

TASK_HEADS = {"drowsiness": ("drowsy", "yawning"), "distraction": ("distracted",)}
MODES = ("both", "cnn_only", "rules_only", "none")
MOSTLY = 0.60  # share from which a system counts as the main influence
CATEGORIES = ("mostly_cnn", "balanced", "mostly_rules")
DECIDED = ("agree", "cnn", "rules")
JOBS = 5
SIGNALS = replay.DECISIONS / "hybrid_signals"
DECISIONS_PATH = replay.DECISIONS / "hybrid_influence_decisions.csv"
TABLE_PATH = replay.OUT_DIR / "hybrid_influence.csv"
REPORT_PATH = replay.OUT_DIR / "hybrid_influence.md"
FIGURE = "hybrid_influence.png"
TITLES = {"drowsy": "Drowsy", "yawning": "Yawning", "distracted": "Distraction"}


def cnn_share(gate: float, p_cnn: float, p_rule: float) -> float:
    """Part of the combined evidence that comes from the CNN."""
    cnn = abs(gate * logit(p_cnn))
    rules = abs((1.0 - gate) * logit(p_rule))
    return cnn / (cnn + rules) if cnn + rules > 0 else 0.5


def category(share: float) -> str:
    if share >= MOSTLY:
        return "mostly_cnn"
    return "mostly_rules" if share <= 1.0 - MOSTLY else "balanced"


def video_signals(item: dict) -> dict:
    """The recording with the signals that the live hybrid measures on its video."""
    path = SIGNALS / replay.decision_path("hybrid", item).name
    if not path.is_file():
        import cv2

        import hybrid_realtime as live

        cv2.setNumThreads(1)
        capture = cv2.VideoCapture(str(item["source"]))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        locator = live.FaceLocator(margin=0.35)
        rows = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            locator.largest_face(frame)
            points = locator.last_landmarks
            row = {"frame": len(rows), "time_s": len(rows) / max(fps, 1e-6),
                   "face_found": int(points is not None), "ear": "", "mar": "",
                   "yaw": "", "pitch": "", "gaze_x": "", "gaze_y": ""}
            if points is not None:
                row.update(ear=live.ear_from_landmarks(points),
                           mar=live.mar_from_landmarks(points))
                try:
                    row["pitch"], row["yaw"] = live.head_pose_from_landmarks(
                        points, width, height)
                except Exception:  # same as the live system: no pose
                    pass
                if len(rows) % replay.STRIDE == 0:
                    row["gaze_x"], row["gaze_y"] = live.gaze_from_landmarks(
                        points, width, height)
            rows.append(row)
        capture.release()
        partial = path.with_suffix(".part")
        replay.write_csv(partial, rows)
        partial.replace(path)
    gaze = {(item["session"], int(row["frame"])):
            (float(row["gaze_x"]), float(row["gaze_y"]))
            for row in replay.read_csv(path) if row["gaze_x"]}
    return {**item, "signals": path, "gaze": gaze}


def replay_recording(item: dict) -> list[dict]:
    if item["task"] == "drowsiness":
        item = video_signals(item)
    heads = TASK_HEADS[item["task"]]
    models = {head: replay.hybrid_config().rgh_spec(item["fold"]).heads[head]
              for head in heads}
    alone = {(head, name): BinaryDecoder(models[head].decoder)
             for head in heads for name in ("cnn", "rules")}
    saved = {row["frame"]: row for row in replay.decisions("hybrid", item)}
    seen = {int(row["frame"]) for row in replay.read_csv(replay.decision_path("cnn", item))}
    rows = []
    for frame, time_s, found, visible, output in replay.replay_hybrid_signals(item):
        expected = saved.pop(frame)
        now = (output.state, output.distracted,
               [int(getattr(output.alarms, kind)) for kind in replay.HEADS])
        if now != (expected["state"], expected["distracted"], expected["saved"]):
            raise SystemExit(f"{item['session']} frame {frame}: the replay differs "
                             "from the saved live run")
        if frame not in seen:
            for decoder in alone.values():
                decoder.update(0.0)
            continue
        for head in heads:
            out = output.heads[head]
            valid = bool(out["rule_valid"])
            mode = (("both" if valid else "cnn_only") if output.cnn_available
                    else ("rules_only" if valid else "none"))
            gate = models[head].gate
            single = {}
            for name, weight, usable in (("cnn", 1.0, output.cnn_available),
                                         ("rules", 0.0, valid)):
                p = gate.combine(weight, p_cnn=out["p_cnn"] if output.cnn_available
                                 else 0.5, p_rule=out["p_rule"])[1] if usable else 0.0
                single[name] = bool(alone[head, name].update(p)[0])
            decision = bool(out["alarm"])
            row = {
                "task": item["task"], "session": item["session"],
                "driver": item["driver"], "fold": item["fold"], "frame": frame,
                "timestamp": round(time_s, 3), "alarm": head,
                "cnn_face": int(visible), "rules_face": int(found), "mode": mode,
                "decision": int(decision),
                "face_lost_distraction": int(head == "distracted" and output.face_lost),
                "cnn_weight": "", "cnn_share": "", "influence": "", "decided_by": "",
                "p_cnn": out["p_cnn"], "p_rule": out["p_rule"],
                "p_final": out["p_final"],
            }
            if mode == "both":
                share = cnn_share(out["gate"], out["p_cnn"], out["p_rule"])
                if single["cnn"] == single["rules"]:
                    decided = "agree"
                else:
                    decided = "cnn" if decision == single["cnn"] else "rules"
                row.update(cnn_weight=out["gate"], cnn_share=share,
                           influence=category(share), decided_by=decided,
                           cnn_alone=int(single["cnn"]), rules_alone=int(single["rules"]))
            else:
                row.update(cnn_alone="", rules_alone="")
            rows.append(row)
    if saved:
        raise SystemExit(f"{item['session']}: {len(saved)} saved samples not replayed")
    return rows


def summarise(rows: list[dict], alarm: str, fold, decisions: str) -> dict:
    both = [row for row in rows if row["mode"] == "both"]
    total, used = len(rows), max(len(both), 1)
    shares = np.asarray([row["cnn_share"] for row in both], dtype=float)
    result = {"alarm": alarm, "fold": fold, "decisions": decisions, "samples": total}
    for mode in MODES:
        result[f"n_{mode}"] = sum(row["mode"] == mode for row in rows)
    result["n_cnn_no_face"] = sum(not row["cnn_face"] for row in rows)
    result["n_rules_no_face"] = sum(not row["rules_face"] for row in rows)
    result["n_face_lost_distraction"] = sum(row["face_lost_distraction"] for row in rows)
    result["mean_cnn_weight"] = (
        float(np.mean([row["cnn_weight"] for row in both])) if both else math.nan)
    result["mean_cnn_share"] = float(shares.mean()) if both else math.nan
    for name in CATEGORIES:
        result[f"share_{name}"] = sum(row["influence"] == name for row in both) / used
    for name in DECIDED:
        result[f"n_{name}"] = sum(row["decided_by"] == name for row in both)
    return result


def percent(value: float, total: float) -> str:
    share = 100.0 * value / total if total else 0.0
    return f"{share:.2f}%" if 0 < share < 1 else f"{share:.1f}%"


def tables(summary: list[dict]) -> list[tuple]:
    pooled = {(row["alarm"], row["decisions"]): row
              for row in summary if row["fold"] == "all"}
    fallback, influence, decided = [], [], []
    for head, title in TITLES.items():
        row = pooled[head, "all"]
        n = row["samples"]
        fallback.append([title, f"{n}", *(
            f"{row[f'n_{mode}']} ({percent(row[f'n_{mode}'], n)})" for mode in MODES)])
        for key, label in (("all", "all decisions"), ("positive", "alarm state only")):
            row = pooled[head, key]
            share = row["mean_cnn_share"]
            influence.append([
                f"{title}, {label}", f"{row['n_both']}",
                f"{100 * row['mean_cnn_weight']:.0f}%",
                f"{100 * share:.0f}% / {100 * (1 - share):.0f}%",
                *(f"{100 * row[f'share_{name}']:.0f}%" for name in CATEGORIES)])
            decided.append([
                f"{title}, {label}", f"{row['n_both']}",
                *(f"{row[f'n_{name}']} ({percent(row[f'n_{name}'], row['n_both'])})"
                  for name in DECIDED)])
    return [
        ("Fallback: which system had a face",
         ["Alarm", "Samples", "Both used", "CNN only", "Rules only", "Neither"],
         fallback, [0.20, 0.12, 0.17, 0.17, 0.17, 0.17]),
        ("Influence when both are used",
         ["Decision", "Samples", "CNN weight", "Influence\nCNN / rules",
          "Mostly CNN", "Balanced", "Mostly rules"],
         influence, [0.28, 0.10, 0.12, 0.16, 0.115, 0.11, 0.115]),
        ("Which system decided when they disagree",
         ["Decision", "Samples", "Both agree", "Followed CNN", "Followed rules"],
         decided, [0.28, 0.12, 0.20, 0.20, 0.20]),
    ]


def report(sections: list[tuple], summary: list[dict], skipped: int) -> str:
    lines = [
        "# Hybrid: fallback and influence of each system", "",
        "Live runs on whole recordings, 3 samples per second, with the models of the "
        "fold that held the driver out. Drowsy and yawning: 16 videos. Distraction: "
        "65 sessions. Every replayed decision equals the saved live run.", "",
        f"Not counted: {skipped} session samples outside the labelled dataset. They "
        "have no saved crop, so the CNN never saw them.",
    ]
    for heading, header, rows, _ in sections:
        lines += ["", f"## {heading}", "",
                  "| " + " | ".join(cell.replace("\n", " ") for cell in header) + " |",
                  "|---|" + "---:|" * (len(header) - 1)]
        lines += ["| " + " | ".join(row) + " |" for row in rows]
    lost = next(row for row in summary if row["alarm"] == "distracted"
                and row["fold"] == "all" and row["decisions"] == "all")
    lines += [
        "", "## Definitions", "",
        "- **CNN only / Rules only:** the other system had no usable face at that "
        "sample, so the hybrid used one system.",
        "- **Neither:** no system had a face. Drowsy and yawning are off. If the loss "
        "lasts, it is reported as distraction "
        f"({lost['n_face_lost_distraction']} samples in the distraction sessions).",
        "- **CNN weight:** mean weight that the hybrid gives to the CNN. The rules get "
        "the rest.",
        "- **Influence:** size of each system's weighted evidence, `g*logit(p_cnn)` and "
        "`(1-g)*logit(p_rule)`, as a share of both. A system that is unsure (p near "
        "0.5) has little influence even with a large weight.",
        f"- **Mostly CNN / Mostly rules:** at least {100 * MOSTLY:.0f}% of the "
        "influence. Balanced: in between. The limit is a choice for the presentation.",
        "- **Alarm state only:** samples where the hybrid's decision is positive, "
        "before the rule of 2 or 3 samples in a row.",
        "- **Followed CNN / rules:** the evidence of the two alone gives different "
        "decisions with the hybrid's own calibration and threshold, and the final "
        "decision equals that system's. These are not the decisions of the separate "
        "CNN and rule systems, which have their own thresholds.",
        "", "## Limit", "",
        "- In the distraction sessions the CNN ran on the saved 3 fps crops and the "
        "rules on face signals cached from the full-rate videos. A face found by only "
        "one of them can come from this difference.",
        "", "Per fold: `hybrid_influence.csv`. Per decision: "
        "`outputs/live_replay/hybrid_influence_decisions.csv`.", "",
    ]
    return "\n".join(lines)


def main() -> None:
    started = time.time()
    items = replay.recordings()
    rows = []
    replayed = sum(len(replay.decisions("hybrid", item)) for item in items
                   if item["task"] == "distraction")
    with ProcessPoolExecutor(max_workers=JOBS) as pool:
        for part in pool.map(replay_recording, items):
            rows += part
    skipped = replayed - sum(row["task"] == "distraction" for row in rows)
    print(f"{len(items)} recordings, {len(rows)} decisions counted, all equal to the "
          f"saved live run ({time.time() - started:.0f} s)")
    replay.write_csv(DECISIONS_PATH, rows)

    summary = []
    for head in TITLES:
        chosen = [row for row in rows if row["alarm"] == head]
        for fold in (*sorted({row["fold"] for row in chosen}), "all"):
            part = [row for row in chosen if fold in ("all", row["fold"])]
            summary.append(summarise(part, head, fold, "all"))
            summary.append(summarise(
                [row for row in part if row["decision"]], head, fold, "positive"))
    replay.write_csv(TABLE_PATH, summary)
    sections = tables(summary)
    text = report(sections, summary, skipped)
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(text)

    from plot_realtime_final_report import draw_sections

    draw_sections(FIGURE, "Hybrid (real time): fallback and influence of each system",
                  [(*section, set()) for section in sections])


if __name__ == "__main__":
    main()
