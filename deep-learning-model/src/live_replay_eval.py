"""Live test of the CNN, the rules and the hybrid on whole recordings.

Every recording is run by the live code of the fold that held its driver out.
Nothing is skipped, so blinks and lost faces are seen as in a car.

| Part        | Drowsiness (16 videos)          | Distraction (65 sessions)      |
|-------------|---------------------------------|--------------------------------|
| cnn         | live script on the video        | live script on the 3 fps crops |
|             |                                 | saved from the videos          |
| rules       | live rule system on the full-rate face signals cached from the   |
|             | videos with the detector settings of ``src/main.py``             |
| hybrid      | live script on the video        | live hybrid on the cached face |
|             |                                 | signals and the live CNN scores|

The full-rate distraction videos are no longer on disk, which is why that
column uses saved crops and cached signals.

The decisions are saved once.  Alarms are then counted with the main rule
(drowsy 3 samples, the others 2) and with 2 and 3 samples for every alarm.

Run from ``deep-learning-model`` (``--parts report`` only rebuilds the tables)::

    ..\\venv-dl\\Scripts\\python.exe src\\live_replay_eval.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from alarm_rule import ALARM_SAMPLES, AlarmRule, event_scoring
from distraction_observable_eval import scoped_event_metrics
from hybrid import HEADS, load_config as load_hybrid_config
from hybrid.hybrid_live import CnnScore, HybridSystem
from hybrid.rule_live import RuleBasedSystem, fold_for_video
from wfml_config import (
    EVENT_MIN_EVENT_SECONDS,
    MANIFEST_PATH,
    PROJECT_ROOT,
    RESULTS_DIR,
)
from wfml_labels import drowsiness_labels, load_openlabel

VIDEO_ROOT = PROJECT_ROOT / "raw" / "dmd"
RULE_CACHE = PROJECT_ROOT / "outputs" / "rule_based_cv"
SIGNAL_CACHE = {
    "drowsiness": RULE_CACHE / "native",
    "distraction": RULE_CACHE / "distraction" / "native",
}
HYBRID_CONFIG = PROJECT_ROOT / "experiments" / "hybrid" / "config.json"
FEATURES = PROJECT_ROOT / "experiments" / "whole_frame_multilabel" / "features"
AUX_LABELS = RESULTS_DIR / "distraction_final" / "aux_labels.csv"
DECISIONS = PROJECT_ROOT / "outputs" / "live_replay"
OUT_DIR = RESULTS_DIR / "live_replay"
SYSTEMS = ("cnn", "rules", "hybrid")
LABELS = {"cnn": "CNN", "rules": "Rules", "hybrid": "Hybrid"}
STRIDE = 10  # native frames per 3 fps sample
NAN = float("nan")
RULES_TO_TRY = (
    ("main", dict(ALARM_SAMPLES)),
    ("2 samples", dict.fromkeys(ALARM_SAMPLES, 2)),
    ("3 samples", dict.fromkeys(ALARM_SAMPLES, 3)),
)


# ---------------------------------------------------------------------------
# Recordings
# ---------------------------------------------------------------------------

def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def signal_path(task: str, driver: str, stem: str) -> Path:
    name = re.sub(r"[^0-9A-Za-z]+", "_", stem).strip("_")
    return SIGNAL_CACHE[task] / f"{driver}__{name}.csv"


def recordings() -> list[dict]:
    """All recordings with the fold that held the driver out."""
    output = []
    for video in sorted(VIDEO_ROOT.rglob("*_rgb_face.mp4")):
        stem = video.name.removesuffix("_rgb_face.mp4")
        driver = "_".join(stem.split("_")[:2])
        output.append({
            "task": "drowsiness", "session": stem, "driver": driver,
            "fold": fold_for_video(video), "source": video,
            "signals": signal_path("drowsiness", driver, stem),
        })
    seen = {}
    for row in read_csv(MANIFEST_PATH):
        if row["annotation_type"] != "drowsiness":
            seen.setdefault(row["session"], row)
    for session, row in sorted(seen.items()):
        stem = session.rsplit("/", 1)[-1]
        fold = fold_for_video(stem)
        if fold != int(row["fold"]):
            raise SystemExit(f"{session}: fold {fold} is not the held-out fold")
        output.append({
            "task": "distraction", "session": session, "driver": row["driver"],
            "fold": fold, "source": (PROJECT_ROOT / row["path"]).parent,
            "signals": signal_path("distraction", row["driver"], stem),
        })
    missing = [item["session"] for item in output
               if item["fold"] is None or not item["signals"].is_file()]
    if missing:
        raise SystemExit(f"no fold or no cached signals for {missing}")
    return output


def decision_path(system: str, item: dict) -> Path:
    name = re.sub(r"[^0-9A-Za-z]+", "_", item["session"]).strip("_")
    return DECISIONS / system / f"{name}.csv"


# ---------------------------------------------------------------------------
# Live runs
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def cnn_model(fold: int):
    import torch

    import drowsiness_realtime_predict as live

    torch.set_num_threads(2)
    config = live.load_config(live.DEFAULT_CONFIG, fold)
    model = live.load_models(fold, torch.device("cpu"),
                             config_path=live.DEFAULT_CONFIG,
                             drowsiness_config=config)
    return config, model


@lru_cache(maxsize=1)
def hybrid_config():
    return load_hybrid_config(HYBRID_CONFIG)


def live_args(item: dict, output: Path) -> SimpleNamespace:
    """The live scripts' own options: no overrides, CSV output only."""
    is_video = item["task"] == "drowsiness"
    return SimpleNamespace(
        video=item["source"] if is_video else None, image=None,
        frames_dir=None if is_video else item["source"],
        fold=item["fold"], target_fps=3.0, stride=0, dwell=1, max_frames=0,
        output=output.with_suffix(".mp4"), no_video=True, rule_log=None,
        rule_config=HYBRID_CONFIG,
    )


def run_cnn(item: dict) -> None:
    import torch

    import drowsiness_realtime_predict as live

    config, model = cnn_model(item["fold"])
    live.run(live_args(item, decision_path("cnn", item)), config, model,
             torch.device("cpu"))


def read_signals(path: Path):
    """(frame, time, signals) for every native frame of the cached signals."""
    for row in read_csv(path):
        signals = {key: float(row[key]) if row[key] not in ("", None) else NAN
                   for key in ("ear", "mar", "yaw", "pitch")}
        found = (bool(int(float(row["face_found"])))
                 if row.get("face_found") not in ("", None)
                 else math.isfinite(signals["ear"]))
        yield int(row["frame"]), float(row["time_s"]), found, signals


def run_rules(item: dict) -> None:
    system = RuleBasedSystem(item["fold"])
    rows = []
    for frame, time_s, found, signals in read_signals(item["signals"]):
        output = system.update(time_s, face_found=found, **signals)
        if frame % STRIDE == 0:
            rows.append({
                "frame": frame, "timestamp": round(time_s, 3),
                "face_found": int(found), "state": output.state,
                "distracted": int(output.distracted),
                **{f"{kind}_alarm": int(getattr(output.alarms, kind))
                   for kind in HEADS},
            })
    write_csv(decision_path("rules", item), rows)


@lru_cache(maxsize=1)
def saved_gaze() -> dict[tuple[str, int], list[float]]:
    values = dict(zip(np.load(FEATURES / "gaze_indices.npy").tolist(),
                      np.load(FEATURES / "gaze_features.npy").tolist()))
    return {(row["session"], int(row["frame_index"])): values[index]
            for index, row in enumerate(read_csv(MANIFEST_PATH))
            if index in values}


@lru_cache(maxsize=1)
def has_landmarks() -> dict[tuple[str, int], bool]:
    return {(row["session"], int(row["frame_index"])): row["mar_available"] == "1"
            for row in read_csv(MANIFEST_PATH)}


def run_hybrid_video(item: dict) -> None:
    import torch

    import hybrid_realtime as live

    config, model = cnn_model(item["fold"])
    path = decision_path("hybrid", item)
    live.run(live_args(item, path), config, model, torch.device("cpu"),
             hybrid_config())


def replay_hybrid_signals(item: dict):
    """Hybrid on the cached face signals and saved CNN scores of one recording.

    Yields (frame, time, rules found a face, CNN scored a face, output) per sample.
    """
    from drowsiness_realtime_predict import DEFAULT_CONFIG, load_config

    fold = item["fold"]
    card = json.loads((PROJECT_ROOT / "checkpoints" / "distraction_folds"
                       / "model_card.json").read_text(encoding="utf-8"))["folds"]
    config = load_config(DEFAULT_CONFIG, fold)
    threshold = {
        "drowsy": config["threshold_drowsy"],
        "yawning": config["threshold_yawning"],
        "distracted": card[str(fold)]["threshold"],
    }
    cnn = {int(row["frame"]): row
           for row in read_csv(decision_path("cnn", item))}
    system = HybridSystem(hybrid_config(), fold,
                          view_gates=card[str(fold)]["gates"])
    for frame, time_s, found, signals in read_signals(item["signals"]):
        sample = frame % STRIDE == 0
        row = cnn.get(frame) if sample else None
        scores = None
        if row is not None and row["p_drowsy"]:
            scores = {head: CnnScore(
                float(row[f"p_{head}"]), float(row[f"smooth_{head}"]),
                float(row[f"score_{head}"]), float(threshold[head]))
                for head in HEADS}
        if sample and found:
            gaze = (item.get("gaze") or saved_gaze()).get((item["session"], frame))
            if gaze is not None:
                signals.update(gaze_x=gaze[0], gaze_y=gaze[1])
        visible = scores is not None
        mouth = visible and (found if item["task"] == "drowsiness"
                             else has_landmarks()[(item["session"], frame)])
        output = system.update(
            time_s, face_found=found, sample=sample, cnn=scores,
            has_eye=visible, has_mouth=mouth, has_face=visible, **signals)
        if output is not None:
            yield frame, time_s, found, visible, output


def run_hybrid_signals(item: dict) -> None:
    write_csv(decision_path("hybrid", item), [{
        "frame": frame, "timestamp": round(time_s, 3),
        "face_found": int(found or visible), "final_state": output.state,
        "final_distracted": int(output.distracted),
        **{f"raised_{kind}": int(getattr(output.alarms, kind)) for kind in HEADS},
    } for frame, time_s, found, visible, output in replay_hybrid_signals(item)])


def run_hybrid(item: dict) -> None:
    (run_hybrid_video if item["task"] == "drowsiness" else run_hybrid_signals)(item)


def run_group(system: str, items: list[dict]) -> int:
    for item in items:
        path = decision_path(system, item)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        {"cnn": run_cnn, "rules": run_rules, "hybrid": run_hybrid}[system](item)
    return len(items)


def run_system(system: str, items: list[dict], jobs: int) -> None:
    """Groups of recordings of one fold, so each worker loads few models."""
    started = time.time()
    by_fold = defaultdict(list)
    for item in items:
        by_fold[(item["task"], item["fold"])].append(item)
    size = {"drowsiness": 2, "distraction": 4}
    groups = [members[i:i + size[task]]
              for (task, _), members in sorted(by_fold.items())
              for i in range(0, len(members), size[task])]
    done = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run_group, system, group) for group in groups]
        for future in as_completed(futures):
            done += future.result()
            print(f"{system}: {done}/{len(items)} recordings "
                  f"({time.time() - started:.0f} s)", flush=True)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def decisions(system: str, item: dict) -> list[dict]:
    """Saved decisions in one form for all systems."""
    output = []
    for row in read_csv(decision_path(system, item)):
        if system == "hybrid":
            face = (int(row["face_found"]) if "face_found" in row
                    else int(not int(row["no_face"]) or int(row["cnn_available"])))
            state, distracted = row["final_state"], bool(int(row["final_distracted"]))
            saved = [int(row[f"raised_{kind}"]) for kind in HEADS]
        else:
            face = (int(row["face_found"]) if system == "rules"
                    else int(row["state"] != "no_face"))
            state, distracted = row["state"], bool(int(row["distracted"]))
            if system == "cnn" and not face:
                distracted = None
            saved = [int(row[f"{kind}_alarm"]) for kind in HEADS]
        output.append({
            "frame": int(row["frame"]), "time": float(row["timestamp"]),
            "face": bool(face), "state": state, "distracted": distracted,
            "saved": saved,
        })
    return output


def alarms(rows: list[dict], samples: dict[str, int]) -> dict[str, list[bool]]:
    rule = AlarmRule(samples)
    raised = [rule.update(row["state"], row["distracted"], face_found=row["face"])
              for row in rows]
    if samples == dict(ALARM_SAMPLES):
        live = [[int(getattr(value, kind)) for kind in HEADS] for value in raised]
        if live != [row["saved"] for row in rows]:
            raise SystemExit("recounted alarms differ from the live script's alarms")
    return {kind: [getattr(value, kind) for value in raised] for kind in HEADS}


def runs(values) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(values, int), [0]))))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def drowsiness_truth(item: dict, fps: float = 29.76) -> tuple[np.ndarray, np.ndarray]:
    """Per native frame: annotated long closure, annotated yawn."""
    path = item["source"].with_name(
        item["source"].name.replace("_rgb_face.mp4", "_rgb_ann_drowsiness.json"))
    eye, yawn = drowsiness_labels(load_openlabel(path), fps)
    return eye == 1, yawn


def score_drowsiness(item: dict, rows: list[dict], raised: dict,
                     samples: dict[str, int], fps: float = 29.76) -> dict:
    """Events come from the annotations; alarms from the live samples."""
    closed, yawn = drowsiness_truth(item, fps)
    rows = [row for row in rows if row["frame"] < len(closed)]
    frames = np.asarray([row["frame"] for row in rows])
    event = closed | yawn
    result = {"alert_minutes": float((~event).sum()) / fps / 60.0}
    for kind, truth in (("drowsy", closed), ("yawning", yawn)):
        mask = np.asarray(raised[kind][:len(rows)], dtype=bool)
        found, lags = 0, []
        spans = [(a, b) for a, b in runs(truth)
                 if (b - a + 1) / fps >= EVENT_MIN_EVENT_SECONDS]
        for start, end in spans:
            hits = frames[mask & (frames >= start) & (frames <= end)]
            if len(hits):
                found += 1
                lags.append(float(hits[0] - start) / fps)
        # False: neither the alarm nor the samples that confirm it touch an event.
        false = sum(
            not event[frames[max(0, a - samples[kind] + 1)]:frames[b] + 1].any()
            for a, b in runs(mask))
        result[kind] = {"events": len(spans), "found": found, "false": false,
                        "lags": lags}
    return result


def total_drowsiness(parts: list[dict], kind: str) -> dict:
    events = sum(part[kind]["events"] for part in parts)
    found = sum(part[kind]["found"] for part in parts)
    false = sum(part[kind]["false"] for part in parts)
    lags = [lag for part in parts for lag in part[kind]["lags"]]
    minutes = sum(part["alert_minutes"] for part in parts)
    return {
        "events": events, "found": found, "recall": found / max(events, 1),
        "within_1s": sum(lag <= 1.0 for lag in lags) / max(events, 1),
        "false_alarms": false, "alert_minutes": minutes,
        "false_per_minute": false / max(minutes, 1e-9),
        "median_delay": float(np.median(lags)) if lags else NAN,
    }


def total_distraction(rows: list[dict], scorable: dict, samples: int) -> dict:
    # The alarms are already confirmed, so each one counts from its own sample.
    with event_scoring(1):
        report = scoped_event_metrics(
            rows, np.asarray([row["alarm"] for row in rows]), scorable)
    alert = sum(row["y_distracted"] == 0 for row in rows) / 3.0 / 60.0
    by_session = defaultdict(list)
    for row in rows:
        by_session[row["session"]].append(row)
    false = 0
    for session in by_session.values():
        truth = np.asarray([row["y_distracted"] == 1 for row in session])
        # False: neither the alarm nor the samples that confirm it touch an event.
        false += sum(not truth[max(0, a - samples + 1):b + 1].any()
                     for a, b in runs([row["alarm"] for row in session]))
    return {
        "events": report["events"], "found": report["detected"],
        "recall": report["event_recall"], "within_1s": report["within_1s"],
        "false_alarms": false, "alert_minutes": alert,
        "false_per_minute": false / max(alert, 1e-9),
        "median_delay": report["median_lag"],
        "episodes": report["episodes"], "episodes_flagged": report["false_alarms"],
    }


def state_scores(items: list[dict], system: str) -> dict:
    """Frame-level live result on every sample, blinks counted as alert."""
    matrix = np.zeros((3, 3), dtype=int)
    names = ("alert", "drowsy", "yawning")
    for item in items:
        closed, yawn = drowsiness_truth(item)
        for row in decisions(system, item):
            if row["frame"] < len(closed):
                truth = 2 if yawn[row["frame"]] else int(closed[row["frame"]])
                state = row["state"] if row["state"] in names else "alert"
                matrix[truth, names.index(state)] += 1
    f1 = 2 * np.diag(matrix) / (matrix.sum(0) + matrix.sum(1))
    return {"samples": int(matrix.sum()), "macro_f1": float(f1.mean()),
            "matrix": matrix.tolist()}


def drowsiness_episodes(item: dict, rows: list[dict], raised: dict,
                        fps: float = 29.76) -> dict:
    """Alert periods of at least 0.8 s, and those with an alarm in them."""
    closed, yawn = drowsiness_truth(item, fps)
    rows = [row for row in rows if row["frame"] < len(closed)]
    frames = np.asarray([row["frame"] for row in rows])
    spans = [(a, b) for a, b in runs(~(closed | yawn))
             if (b - a + 1) / fps >= EVENT_MIN_EVENT_SECONDS]
    output = {"episodes": len(spans)}
    for kind in ("drowsy", "yawning"):
        alarm = frames[np.asarray(raised[kind][:len(rows)], dtype=bool)]
        output[kind] = sum(
            bool(((alarm >= a) & (alarm <= b)).any()) for a, b in spans)
    return output


def confusion(videos: list[dict], sessions: list[dict], table: list[dict],
              labels: dict, scorable: dict, system: str) -> dict:
    """Live confusion matrices of one system with the main alarm rule.

    Events: rows event / alert period, columns alarm / no alarm.  Samples: rows
    truth, columns decision.  An alarm that lasts into an alert period counts
    there, as in the offline matrices.
    """
    total = {row["alarm"]: row for row in table if row["system"] == system
             and row["rule"] == "main" and row["fold"] == "all"}
    periods = []
    for item in videos:
        rows = decisions(system, item)
        periods.append(drowsiness_episodes(
            item, rows, alarms(rows, dict(ALARM_SAMPLES))))
    events = {}
    for kind in HEADS:
        row = total[kind]
        if kind == "distracted":
            episodes, flagged = row["episodes"], row["episodes_flagged"]
        else:
            episodes = sum(part["episodes"] for part in periods)
            flagged = sum(part[kind] for part in periods)
        events[kind] = [[row["found"], row["events"] - row["found"]],
                        [flagged, episodes - flagged]]
    by_fold = defaultdict(lambda: np.zeros((2, 2), dtype=int))
    for item in sessions:
        for row in decisions(system, item):
            key = (item["session"], row["frame"])
            if key in labels and scorable[key][0]:
                by_fold[item["fold"]][labels[key][0], int(bool(row["distracted"]))] += 1
    samples = sum(by_fold.values())
    folds = sorted({item["fold"] for item in videos})
    return {"events": events, "distraction_samples": samples.tolist(),
            "drowsiness_samples": state_scores(videos, system)["matrix"],
            # Per test fold, for the frame-level mean and SD.
            "distraction_samples_by_fold": {
                str(fold): matrix.tolist() for fold, matrix in sorted(by_fold.items())},
            "drowsiness_samples_by_fold": {
                str(fold): state_scores(
                    [item for item in videos if item["fold"] == fold], system)["matrix"]
                for fold in folds}}


def cnn_offline_match(items: list[dict]) -> dict:
    """Live CNN distraction against the offline test scores, frame by frame."""
    saved = {}
    with (RESULTS_DIR / "distraction_final" / "predictions.csv").open(
            newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row["variant"], row["seed"], row["split"]) == (
                    "F6_gated_ebsqrt", "42", "test"):
                saved[(row["session"], int(row["frame_index"]))] = (
                    float(row["p_smooth"]),
                    float(row["p_smooth"]) >= float(row["threshold_scoped_event_fa30"]))
    differences, changed, missing = [], 0, 0
    for item in items:
        for row in read_csv(decision_path("cnn", item)):
            expected = saved.pop((item["session"], int(row["frame"])), None)
            if expected is None or not row["smooth_distracted"]:
                missing += expected is not None
                continue
            differences.append(abs(float(row["smooth_distracted"]) - expected[0]))
            changed += bool(int(row["distracted"])) != expected[1]
    return {
        "frames": len(differences), "median_difference": float(np.median(differences)),
        "p99_difference": float(np.percentile(differences, 99)),
        "max_difference": max(differences), "changed_decisions": changed,
        "offline_frames_without_live_score": missing + len(saved),
    }


def cnn_video_match(videos: list[dict]) -> dict:
    """Live CNN scores on the videos against the stored offline features."""
    import torch

    from wfml_data import load_dense_features

    manifest = read_csv(MANIFEST_PATH)
    views = [load_dense_features(view, len(manifest))
             for view in ("face224", "eye224", "mouth224")]
    index = defaultdict(list)
    for position, row in enumerate(manifest):
        if row["annotation_type"] == "drowsiness" and all(
                present[position] for _, present in views):
            stem = row["session"].rsplit("/", 1)[-1].removesuffix("_rgb_ann_drowsiness")
            index[stem].append(position)
    result = {"frames": 0, "frames_without_live_score": 0}
    differences = {head: [] for head in HEADS}
    for item in sorted(videos, key=lambda value: value["fold"]):
        positions = index[item["session"]]
        _, model = cnn_model(item["fold"])
        with torch.inference_mode():
            offline = model.forward_features(**{
                name: torch.from_numpy(np.asarray(values[positions], np.float32))
                for name, (values, _) in zip(("face", "eye", "mouth"), views)})
        live = {int(row["frame"]): row
                for row in read_csv(decision_path("cnn", item))}
        for number, position in enumerate(positions):
            row = live[int(manifest[position]["frame_index"])]
            if not row["p_drowsy"]:
                result["frames_without_live_score"] += 1
                continue
            result["frames"] += 1
            for head in HEADS:
                differences[head].append(
                    abs(float(row[f"p_{head}"]) - float(offline[f"p_{head}"][number])))
    for head in HEADS:
        result[f"max_difference_{head}"] = max(differences[head])
    return result


def report(items: list[dict], systems: tuple[str, ...]) -> None:
    videos = [item for item in items if item["task"] == "drowsiness"]
    sessions = [item for item in items if item["task"] == "distraction"]
    scorable, labels = {}, {}
    for row in read_csv(AUX_LABELS):
        key = (row["session"], int(row["frame_index"]))
        scorable[key] = (int(row["m_scorable"]), int(row["y_unobservable"]))
    for row in read_csv(MANIFEST_PATH):
        if row["m_distracted"] == "1" and row["v2_valid"] == "1":
            labels[(row["session"], int(row["frame_index"]))] = (
                int(row["y_distracted"]), float(row["timestamp"]))

    table = []
    for system in systems:
        saved = {item["session"]: decisions(system, item) for item in items}
        for name, samples in RULES_TO_TRY:
            parts, frames = defaultdict(list), defaultdict(list)
            for item in videos:
                rows = saved[item["session"]]
                parts[item["fold"]].append(score_drowsiness(
                    item, rows, alarms(rows, samples), samples))
            for item in sessions:
                rows = saved[item["session"]]
                for row, alarm in zip(rows, alarms(rows, samples)["distracted"]):
                    label = labels.get((item["session"], row["frame"]))
                    if label is not None:
                        frames[item["fold"]].append({
                            "session": item["session"], "frame_index": row["frame"],
                            "timestamp": label[1], "y_distracted": label[0],
                            "alarm": int(alarm)})
            for fold in (*sorted(parts), "all"):
                chosen = sorted(parts) if fold == "all" else [fold]
                for kind in HEADS:
                    if kind == "distracted":
                        values = total_distraction(
                            [row for f in chosen for row in frames[f]], scorable,
                            samples[kind])
                    else:
                        values = total_drowsiness(
                            [part for f in chosen for part in parts[f]], kind)
                    table.append({
                        "alarm": kind, "system": system, "rule": name,
                        "samples": samples[kind], "fold": fold,
                        "episodes": "", "episodes_flagged": "", **values})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / "live_alarms.csv", table)
    (OUT_DIR / "confusion.json").write_text(json.dumps({
        system: confusion(videos, sessions, table, labels, scorable, system)
        for system in systems}, indent=2, default=int), encoding="utf-8")
    checks = {
        "cnn_videos_live_vs_offline": cnn_video_match(videos),
        "cnn_distraction_live_vs_offline": cnn_offline_match(sessions),
        "drowsiness_frames_live": {
            system: state_scores(videos, system) for system in systems},
    }
    (OUT_DIR / "checks.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8")
    (OUT_DIR / "summary.md").write_text(
        "\n".join(summary(table, checks, systems)) + "\n", encoding="utf-8")
    print((OUT_DIR / "summary.md").read_text(encoding="utf-8"))


def summary(table: list[dict], checks: dict, systems: tuple[str, ...]) -> list[str]:
    lines = [
        "# Live alarms on whole recordings",
        "",
        "Each recording was run by the live code with the models and settings of "
        "the fold that held its driver out. Blinks and lost faces are included. "
        "These are the fold models, the same as in the offline tables.",
        "",
        "The main rule was fixed before this test: 3 samples in a row for drowsy, "
        "2 for yawning and distraction (3 fps). The other count is a comparison "
        "and was not used to choose the rule.",
        "",
        "- **Found:** the alarm was on during the event.",
        "- **False alarm:** an alarm that does not touch any event, including the "
        "samples that confirm it.",
        "- **Delay:** from the start of the event to the alarm, for events found.",
    ]
    titles = {"drowsy": "Drowsy (16 videos)", "yawning": "Yawning (16 videos)",
              "distracted": "Distraction (65 sessions, visible and mixed events)"}
    for kind in HEADS:
        lines += [
            "", f"## {titles[kind]}", "",
            "| System | Samples | Found | Within 1 s | False alarms | "
            "False alarms per alert minute | Median delay (s) | "
            "Recall per fold, mean ± SD |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for system in systems:
            for count in (2, 3):
                rule = f"{count} samples"
                rows = [row for row in table if row["alarm"] == kind
                        and row["system"] == system and row["rule"] == rule]
                row = next(row for row in rows if row["fold"] == "all")
                folds = [r["recall"] for r in rows if r["fold"] != "all"]
                main = count == ALARM_SAMPLES[kind]
                cells = [
                    LABELS[system], f"{count} (main rule)" if main else str(count),
                    f"{row['found']}/{row['events']} ({row['recall']:.3f})",
                    f"{row['within_1s']:.3f}", str(row["false_alarms"]),
                    f"{row['false_per_minute']:.2f}", f"{row['median_delay']:.2f}",
                    f"{np.mean(folds):.3f} ± {np.std(folds, ddof=1):.3f}",
                ]
                if main:
                    cells = [f"**{cell}**" for cell in cells]
                lines.append("| " + " | ".join(cells) + " |")
    match = checks["cnn_distraction_live_vs_offline"]
    video = checks["cnn_videos_live_vs_offline"]
    lines += [
        "", "## Checks", "",
        f"- **CNN scores on the videos, live against offline:** {video['frames']} "
        "frames, largest difference " + ", ".join(
            f"{head} {video[f'max_difference_{head}']:.4f}" for head in HEADS)
        + f"; {video['frames_without_live_score']} offline frames without a live score.",
        f"- **CNN distraction, live against offline:** {match['frames']} frames, "
        f"median score difference {match['median_difference']:.4f}, 99th percentile "
        f"{match['p99_difference']:.4f}, largest {match['max_difference']:.4f}; "
        f"{match['changed_decisions']} decisions differ.",
        "- **Frame-level state with blinks counted as alert (macro-F1):** "
        + ", ".join(f"{LABELS[name]} {values['macro_f1']:.3f}" for name, values
                    in checks["drowsiness_frames_live"].items()) + ".",
        "", "## Limits", "",
        "- The 2 and 3 sample rules had already been compared for drowsy alarms on "
        "these 16 videos, so this is not independent proof of the choice of 3.",
        "- The full-rate distraction videos are no longer on disk. For distraction, "
        "the CNN ran on the 3 fps crops saved from them; the rules and the hybrid ran "
        "on the face signals cached from the full-rate videos.",
        "- A live system for new drivers may behave differently: all 14 drivers "
        "come from one dataset.",
        "", "Per-fold values: `live_alarms.csv`.",
    ]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", default="cnn,rules,hybrid,report")
    parser.add_argument("--task", choices=("drowsiness", "distraction"),
                        help="Run one task only (not for the report).")
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    items = recordings()
    parts = args.parts.split(",")
    for system in SYSTEMS:
        if system in parts:
            run_system(system, [item for item in items
                                if args.task in (None, item["task"])], args.jobs)
    if "report" in parts:
        report(items, SYSTEMS)


if __name__ == "__main__":
    main()
