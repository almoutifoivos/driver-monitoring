from __future__ import annotations
import argparse
import csv
import json
import re
import statistics
import time
from pathlib import Path
import numpy as np
from . import config
from .fair_prompt import (
    DISTRACTION_SYSTEM,
    FAIR_SYSTEM,
    MINIMAL_SYSTEM,
    build_distraction_user,
    build_fair_user,
    build_minimal_user,
)
from .fair_utils import _float, _load_csv, _norm_state, build_ground_truth, score
from .llm import OllamaStructuredClient, StructuredLLMError
from .llm_schemas import DistractionDecision, LLMDecision
from .window_features import DEFAULT_WINDOW_S, WindowSource, flatten_payload
DEV_EXCLUDE = {"gB_9", "gE_29"}
CLASS_NAMES = ["ALERT", "DROWSY", "YAWNING"]
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=config.OUTPUT_DIR)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=config.OUTPUT_DIR / "state_benchmark_test.json",
        help="Existing deployment-prompt benchmark used to align samples for Arm B.",
    )
    parser.add_argument("--window-s", type=float, default=DEFAULT_WINDOW_S)
    parser.add_argument("--sample-seconds", type=float, default=1.0)
    parser.add_argument("--model", default=None)
    parser.add_argument("--no-llm", action="store_true",
                        help="Skip Arm A; still trains and scores the ceiling baseline.")
    parser.add_argument("--limit-samples", type=int, default=0,
                        help="Smoke-test only: cap the number of test samples.")
    parser.add_argument("--knn-k", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replot", action="store_true",
                        help="Regenerate the figure from an existing fair_state_benchmark.json.")
    parser.add_argument("--distraction", action="store_true",
                        help="Run the fair arm on the 328 D2 distraction samples and exit.")
    parser.add_argument("--prompt", choices=("semantics", "minimal"), default="semantics",
                        help="D1 prompt variant: semantics (fair) or minimal (ablation).")
    parser.add_argument("--distraction-prompt", choices=("binary", "state"), default="binary",
                        help="D2 prompt: binary (task-appropriate) or state (four-class ablation).")
    parser.add_argument("--tag", default="",
                        help="Suffix for output filenames, e.g. _minimal.")
    return parser.parse_args()
def _fps_from_rows(rows: list[dict], default: float = 29.76) -> float:
    times = []
    for row in rows:
        value = _float(row.get("time_s"), float("nan"))
        if value == value:
            times.append(value)
    if len(times) < 3:
        return default
    diffs = np.diff(np.array(times[:500], dtype=float))
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return default
    return round(1.0 / float(np.median(diffs)), 2)
def _baseline_yaw(rows: list[dict]) -> float:
    values = [_float(row.get("yaw"), float("nan")) for row in rows[:300]]
    values = [value for value in values if value == value]
    return round(statistics.median(values), 2) if values else config.DEFAULT_YAW_BASELINE_DEG
def _neutral_yaw(rows: list[dict]) -> float:
    all_values: list[float] = []
    alert_values: list[float] = []
    for row in rows:
        value = _float(row.get("yaw"), float("nan"))
        if value != value:
            continue
        all_values.append(value)
        if str(row.get("state", "")).strip().lower() == "alert":
            alert_values.append(value)
    if len(alert_values) >= 30:
        return round(statistics.median(alert_values), 2)
    if all_values:
        return round(statistics.median(all_values), 2)
    return config.DEFAULT_YAW_BASELINE_DEG
def load_dev_videos() -> list[dict]:
    root = config.DEEP_ROOT / "outputs" / "rule_based"
    if not root.is_dir():
        raise FileNotFoundError(f"Missing rule export directory: {root}")
    videos: list[dict] = []
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        if folder.name in DEV_EXCLUDE:
            continue
        metrics_path = folder / "metrics.json"
        csv_path = folder / "frames.csv"
        if not (metrics_path.is_file() and csv_path.is_file()):
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        annotation = Path(metrics.get("annotation", ""))
        if not annotation.is_file():
            continue
        videos.append({
            "key": folder.name,
            "csv": csv_path,
            "annotation": annotation,
        })
    if not videos:
        raise FileNotFoundError(f"No usable development videos under {root}")
    return videos
def build_dev_samples(window_s: float, sample_seconds: float) -> tuple[np.ndarray, np.ndarray, list[str]]:
    features: list[list[float]] = []
    labels: list[int] = []
    used: list[str] = []
    for video in load_dev_videos():
        rows = _load_csv(video["csv"])
        if not rows:
            continue
        fps = _fps_from_rows(rows)
        baseline = _baseline_yaw(rows)
        source = WindowSource(rows, baseline)
        gt = build_ground_truth(video["annotation"], fps)
        frames = set(int(frame) for frame in source.frames)
        step = max(1, int(round(fps * sample_seconds)))
        frame_end = min(len(gt) - 1, int(source.frames[-1]))
        before = len(features)
        for frame in range(0, frame_end + 1, step):
            if int(gt[frame]) < 0 or frame not in frames:
                continue
            payload = source.at(frame, fps, window_s=window_s)
            features.append(flatten_payload(payload))
            labels.append(int(gt[frame]))
        if len(features) > before:
            used.append(video["key"])
    if not features:
        raise RuntimeError("No development samples were built.")
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=int), used
def load_test_samples(
    benchmark_path: Path,
    window_s: float,
    limit: int,
) -> tuple[list[dict], np.ndarray, list[str]]:
    if not benchmark_path.is_file():
        raise FileNotFoundError(
            f"Missing deployment benchmark: {benchmark_path}\n"
            "Run: venv-agents\\Scripts\\python.exe -m cockpit_decision_engine.evaluate_ai_split"
        )
    payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    if not rows:
        raise RuntimeError(f"No rows in {benchmark_path}")
    if limit > 0:
        rows = rows[:limit]
    sources: dict[str, WindowSource] = {}
    for key in sorted({row["target"] for row in rows}):
        target = config.AI_TEST_TARGETS[key]
        rule_rows = _load_csv(target["rule_csv"])
        sources[key] = WindowSource(rule_rows, _baseline_yaw(rule_rows))
    features: list[list[float]] = []
    window_payloads: list[dict] = []
    for row in rows:
        key = row["target"]
        fps = float(config.AI_TEST_TARGETS[key]["fps"])
        window = sources[key].at(
            int(row["frame"]), fps, window_s=window_s
        )
        window_payloads.append(window)
        features.append(flatten_payload(window))
    return rows, np.asarray(features, dtype=float), window_payloads
def _standardise(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std < 1e-9] = 1.0
    return (train - mean) / std, (test - mean) / std
def train_softmax(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    *,
    epochs: int = 1500,
    lr: float = 0.08,
    l2: float = 1e-3,
) -> tuple[np.ndarray, dict]:
    x_train, x_test = _standardise(train_x, test_x)
    x_train = np.hstack([x_train, np.ones((len(x_train), 1))])
    x_test = np.hstack([x_test, np.ones((len(x_test), 1))])
    targets = np.eye(len(CLASS_NAMES))[train_y]
    counts = targets.sum(axis=0)
    weights = len(train_y) / (len(CLASS_NAMES) * np.maximum(counts, 1.0))
    weights_matrix = np.zeros((x_train.shape[1], len(CLASS_NAMES)))
    for _ in range(epochs):
        logits = x_train @ weights_matrix
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        grad = x_train.T @ ((probs - targets) * weights) / len(train_y)
        grad += l2 * weights_matrix
        weights_matrix -= lr * grad
    preds = np.argmax(x_test @ weights_matrix, axis=1)
    return preds, {"epochs": epochs, "lr": lr, "l2": l2}
def predict_knn(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    *,
    k: int = 7,
) -> np.ndarray:
    x_train, x_test = _standardise(train_x, test_x)
    k = max(1, min(k, len(x_train)))
    distances = (
        (x_test ** 2).sum(axis=1)[:, None]
        + (x_train ** 2).sum(axis=1)[None, :]
        - 2.0 * x_test @ x_train.T
    )
    distances = np.maximum(distances, 0.0)
    nearest = np.argpartition(distances, k - 1, axis=1)[:, :k]
    preds = np.empty(len(x_test), dtype=int)
    for index, neighbours in enumerate(nearest):
        vote = np.zeros(len(CLASS_NAMES))
        for neighbour in neighbours:
            weight = 1.0 / (float(np.sqrt(distances[index, neighbour])) + 1e-6)
            vote[int(train_y[neighbour])] += weight
        preds[index] = int(np.argmax(vote))
    return preds
def run_fair_llm(
    payloads: list[dict],
    *,
    model_name: str | None,
    system: str = FAIR_SYSTEM,
    user_builder=build_fair_user,
    schema=LLMDecision,
) -> tuple[list[str], list[float], int, list[str]]:
    client = OllamaStructuredClient(model_name=model_name)
    states: list[str] = []
    latencies: list[float] = []
    reasoning: list[str] = []
    failures = 0
    for index, payload in enumerate(payloads, start=1):
        user = user_builder(payload)
        started = time.perf_counter()
        try:
            result = client.structured(schema, system, user)
            raw_state = result.value.driver_state
            state = _norm_state(
                raw_state.value if hasattr(raw_state, "value") else str(raw_state)
            )
            text = result.value.reasoning
        except StructuredLLMError:
            state = "UNKNOWN"
            text = ""
            failures += 1
        latencies.append((time.perf_counter() - started) * 1000.0)
        states.append(state)
        reasoning.append(text)
        if index % 10 == 0 or index == len(payloads):
            print(f"  fair LLM {index}/{len(payloads)} | {state}", flush=True)
    return states, latencies, failures, reasoning
def _fatigue(state: str) -> str:
    return "ALERT" if state == "DISTRACTED" else state
def summarise(rows: list[dict]) -> dict:
    gts = [row["ground_truth"] for row in rows]
    methods: dict[str, dict] = {}
    for name, key, fatigue in (
        ("cnn", "cnn", False),
        ("ear_mar", "ear_mar", False),
        ("llm_deployment", "llm_deployment", True),
        ("llm_fair", "llm_fair", True),
        ("baseline_logistic", "baseline_logistic", False),
        ("baseline_knn", "baseline_knn", False),
    ):
        if all(row.get(key) is None for row in rows):
            continue
        preds = [
            _fatigue(_norm_state(row[key])) if fatigue else _norm_state(row[key])
            for row in rows
        ]
        methods[name] = score(preds, gts)
    majority = max(CLASS_NAMES, key=lambda name: gts.count(name))
    methods["majority_class"] = score([majority] * len(gts), gts)
    return {"samples": len(rows), "class_counts": _counts(gts), "methods": methods}
def _counts(gts: list[str]) -> dict:
    return {name: sum(1 for value in gts if value == name) for name in CLASS_NAMES}
def plot_comparison(payload: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = payload["methods"]
    metrics = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("alert_recall", "Alert\nrecall"),
        ("drowsy_recall", "Drowsy\nrecall"),
        ("yawning_recall", "Yawning\nrecall"),
    ]
    series = [
        ("CNN (integrated)", "cnn", "#2f7fb8"),
        ("EAR/MAR (tuned)", "ear_mar", "#e08a1e"),
        ("LLM deployment prompt (B)", "llm_deployment", "#8c8c8c"),
        ("LLM fair window (A)", "llm_fair", "#2e8b57"),
    ]
    baseline_keys = [key for key in ("baseline_logistic", "baseline_knn") if key in methods]
    series = [item for item in series if item[1] in methods]
    width = 0.8 / max(len(series), 1)
    x = np.arange(len(metrics))
    fig = plt.figure(figsize=(14.4, 7.8))
    ax = fig.add_axes([0.07, 0.22, 0.90, 0.62])
    offset = -(len(series) - 1) / 2.0
    for index, (label, key, color) in enumerate(series):
        values = [methods[key][metric] for metric, _ in metrics]
        bars = ax.bar(
            x + (offset + index) * width, values, width=width,
            color=color, edgecolor="white", linewidth=0.7, label=label, zorder=2,
        )
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2.0, value + 0.015,
                    f"{value:.3f}", ha="center", va="bottom", fontsize=7.0, zorder=5)
    if baseline_keys:
        best = max(baseline_keys, key=lambda key: methods[key]["accuracy"])
        ceiling_values = [methods[best][metric] for metric, _ in metrics]
        ax.scatter(x, ceiling_values, marker="x", s=70, color="#b33",
                   linewidth=1.8, zorder=6,
                   label=f"Input ceiling ({best.replace('baseline_', '')})")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=9.0)
    ax.set_ylim(0.0, 1.08)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_ylabel("Score vs DMD frame-level ground truth", fontsize=10.0)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=8.2, ncol=2)
    counts = payload["class_counts"]
    fig.text(0.5, 0.955, "Fair driver-state comparison: measurement-only input",
             ha="center", va="center", fontsize=15.0, fontweight="bold")
    fig.text(
        0.5, 0.918,
        f"{payload['samples']} one-second samples (gB_9 + gE_29) · same frames and DMD labels "
        f"for every arm · ALERT={counts['ALERT']}, DROWSY={counts['DROWSY']}, "
        f"YAWNING={counts['YAWNING']}",
        ha="center", va="center", fontsize=8.4, color="#444444",
    )
    fig.text(
        0.5, 0.012,
        "A = LLM on a threshold-free 10 s measurement window, rubric-free prompt. "
        "B = frozen deployment prompt (thresholds + thresholded durations). "
        "Ceiling = logistic/kNN trained on the 14 development videos over the same vector.",
        ha="center", va="bottom", fontsize=7.6, color="#555555",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {out_path}")
DISTRACTION_RULE_DIR = config.DEEP_ROOT / "outputs" / "distraction_rule"
def _distraction_rule_csv(session: str) -> Path:
    key = re.sub(r"[^A-Za-z0-9]+", "_", session)
    path = DISTRACTION_RULE_DIR / f"{key}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing distraction rule stream for {session}: {path}")
    return path
def _binary_distraction(pairs: list[tuple[str, str]]) -> dict:
    n = len(pairs)
    y_true = [1 if truth == "distracted" else 0 for truth, _ in pairs]
    y_pred = [1 if str(pred).upper() == "DISTRACTED" else 0 for _, pred in pairs]
    per_class = {}
    f1s = []
    for index, name in enumerate(("alert", "distracted")):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == index and p == index)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != index and p == index)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == index and p != index)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        f1s.append(f1)
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(1 for value in y_true if value == index),
        }
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(n, 1)
    return {
        "samples": n,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(statistics.mean(f1s), 4),
        "balanced_accuracy": round(
            statistics.mean([
                per_class["alert"]["recall"],
                per_class["distracted"]["recall"],
            ]),
            4,
        ),
        "false_alarm_rate": round(1.0 - per_class["alert"]["recall"], 4),
        "per_class": per_class,
    }
def run_distraction(args: argparse.Namespace) -> None:
    source = config.OUTPUT_DIR / "distraction_model_comparison.json"
    if not source.is_file():
        raise FileNotFoundError(f"Missing distraction benchmark: {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    rows = payload["rows"]
    if args.limit_samples > 0:
        rows = rows[: args.limit_samples]
    sources: dict[str, tuple[WindowSource, float]] = {}
    for session in sorted({row["session"] for row in rows}):
        csv_rows = _load_csv(_distraction_rule_csv(session))
        sources[session] = (
            WindowSource(csv_rows, _neutral_yaw(csv_rows)),
            _fps_from_rows(csv_rows),
        )
    windows = []
    for row in rows:
        source_obj, fps = sources[row["session"]]
        windows.append(source_obj.at(int(row["frame"]), fps, window_s=args.window_s))
    if args.distraction_prompt == "binary":
        system = DISTRACTION_SYSTEM
        user_builder = build_distraction_user
        schema = DistractionDecision
        suffix = ""
    else:
        system = FAIR_SYSTEM
        user_builder = build_fair_user
        schema = LLMDecision
        suffix = "_state"
    if args.no_llm:
        states: list[str | None] = [None] * len(rows)
        latencies: list[float] = []
        failures = 0
    else:
        print(f"Running fair LLM on {len(rows)} distraction samples...")
        states, latencies, failures, _ = run_fair_llm(
            windows,
            model_name=args.model,
            system=system,
            user_builder=user_builder,
            schema=schema,
        )
    for row, state, window in zip(rows, states, windows):
        row["llm_fair"] = state
        row["window"] = window["window"]
    pairs = [(row["ground_truth"], row["llm_fair"]) for row in rows if row["llm_fair"]]
    result = {
        "description": (
            f"Fair measurement-only LLM arm (A), {args.distraction_prompt} prompt, "
            "on the D2 distraction samples."
        ),
        "sample_seconds": payload.get("sample_seconds", 5.0),
        "samples": len(rows),
        "class_counts": {
            "alert": sum(1 for r in rows if r["ground_truth"] == "alert"),
            "distracted": sum(1 for r in rows if r["ground_truth"] == "distracted"),
        },
        "llm": _binary_distraction(pairs) if pairs else None,
        "neighbors": {
            key: payload["methods"][key]
            for key in ("cnn", "ear_mar")
            if key in payload["methods"]
        },
        "llm_latency_ms": {
            "mean": round(statistics.mean(latencies), 2) if latencies else None,
            "median": round(statistics.median(latencies), 2) if latencies else None,
        },
        "llm_failures": failures,
        "protocol": {
            "input": "threshold-free 10 s window of ear/mar/yaw/pitch",
            "prompt": (
                "fair_prompt.DISTRACTION_SYSTEM (binary ALERT/DISTRACTED)"
                if args.distraction_prompt == "binary"
                else "fair_prompt.FAIR_SYSTEM (four-class ALERT/DISTRACTED/DROWSY/YAWNING)"
            ),
            "positive": "DISTRACTED; ALERT is the negative class",
            "baseline_yaw": "median of rule-alert frames per session (_neutral_yaw)",
            "excluded": ["perclos", "durations", "cnn_*", "rule thresholds"],
        },
        "rows": rows,
    }
    out_json = args.out_dir / f"fair_distraction_benchmark{suffix}{args.tag}.json"
    out_csv = args.out_dir / f"fair_distraction_benchmark{suffix}{args.tag}.csv"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    fields = [
        "session", "participant", "frame", "seconds", "ground_truth",
        "cnn", "ear_mar", "llm_fair",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if result["llm"]:
        m = result["llm"]
        print(
            f"\nD2 fair arm: acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f} "
            f"distracted-R={m['per_class']['distracted']['recall']:.4f} "
            f"FPR={m['false_alarm_rate']:.4f}"
        )
    print(f"JSON: {out_json}")
    print(f"CSV:  {out_csv}")
def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.replot:
        path = args.out_dir / f"fair_state_benchmark{args.tag}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing benchmark JSON: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("rows", [])
        if rows:
            summary = summarise(rows)
            payload["samples"] = summary["samples"]
            payload["class_counts"] = summary["class_counts"]
            payload["methods"] = summary["methods"]
            payload["per_target"] = {
                key: summarise([row for row in rows if row["target"] == key])
                for key in sorted({row["target"] for row in rows})
            }
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        plot_comparison(payload, args.out_dir / f"fair_state_comparison{args.tag}.png")
        return
    if args.distraction:
        run_distraction(args)
        return
    print("Building development samples (14 videos)...")
    dev_x, dev_y, used = build_dev_samples(args.window_s, args.sample_seconds)
    print(
        f"  development: {len(dev_x)} samples from {len(used)} videos "
        f"{' '.join(used)}"
    )
    print("  class counts: " + ", ".join(
        f"{name}={sum(1 for value in dev_y if int(value) == index)}"
        for index, name in enumerate(CLASS_NAMES)
    ))
    rows, test_x, payloads = load_test_samples(
        args.benchmark, args.window_s, args.limit_samples
    )
    print(f"  test: {len(rows)} samples aligned to {args.benchmark.name}")
    logistic_preds, logistic_meta = train_softmax(dev_x, dev_y, test_x)
    knn_preds = predict_knn(dev_x, dev_y, test_x, k=args.knn_k)
    fair_states: list[str | None] = [None] * len(rows)
    latencies: list[float] = []
    failures = 0
    reasonings: list[str] = [""] * len(rows)
    if args.no_llm:
        print("  Arm A skipped (--no-llm)")
    else:
        print("Running fair LLM arm...")
        system = MINIMAL_SYSTEM if args.prompt == "minimal" else FAIR_SYSTEM
        user_builder = build_minimal_user if args.prompt == "minimal" else build_fair_user
        fair_states, latencies, failures, reasonings = run_fair_llm(
            payloads,
            model_name=args.model,
            system=system,
            user_builder=user_builder,
        )
    for index, row in enumerate(rows):
        row["baseline_logistic"] = CLASS_NAMES[int(logistic_preds[index])]
        row["baseline_knn"] = CLASS_NAMES[int(knn_preds[index])]
        row["llm_deployment"] = _norm_state(row.get("ai_raw", "UNKNOWN"))
        row["llm_fair"] = fair_states[index]
        row["llm_fair_reasoning"] = reasonings[index]
        row["window"] = payloads[index]["window"]
        row["window_ear"] = payloads[index]["ear"]
        row["window_mar"] = payloads[index]["mar"]
        row["window_yaw"] = payloads[index]["yaw_deg"]
        row["window_pitch"] = payloads[index]["pitch_deg"]
    summary = summarise(rows)
    per_target = {}
    for key in sorted({row["target"] for row in rows}):
        subset = [row for row in rows if row["target"] == key]
        per_target[key] = summarise(subset)
    payload = {
        "protocol": {
            "window_s": args.window_s,
            "sample_seconds": args.sample_seconds,
            "prompt": args.prompt,
            "development": "14 DMD CNN train/validation videos (rule_based exports)",
            "test": "gB_9 + gE_29, frames reused from state_benchmark_test.json",
            "arm_a": {
                "input": "threshold-free window statistics of ear/mar/yaw/pitch",
                "excluded": ["perclos", "microsleep_duration_sec",
                             "yawn_duration_sec", "distraction_duration_sec",
                             "cnn_*", "rule thresholds", "scenario name"],
                "claim": "LLM state inference from measurements only",
            },
            "arm_b": {
                "input": "frozen deployment prompt (nodes.risk_evaluator)",
                "claim": "shadow-layer value downstream of the DMS",
            },
            "arm_c": {
                "input": "same flattened window vector as Arm A",
                "train": "14 development videos",
                "claim": "how much accuracy the input itself permits",
            },
            "hard_override": "not applied to any arm; it is system behaviour, not classifier performance",
        },
        "samples": summary["samples"],
        "class_counts": summary["class_counts"],
        "methods": summary["methods"],
        "per_target": per_target,
        "baseline": {
            "logistic": logistic_meta,
            "knn_k": args.knn_k,
            "dev_samples": int(len(dev_y)),
            "dev_videos": used,
        },
        "llm_fair": {
            "model": args.model or config.MODEL_NAME,
            "failures": failures,
            "latency_ms": {
                "mean": round(statistics.mean(latencies), 2) if latencies else 0.0,
                "median": round(statistics.median(latencies), 2) if latencies else 0.0,
            },
        },
        "rows": rows,
    }
    json_path = args.out_dir / f"fair_state_benchmark{args.tag}.json"
    csv_path = args.out_dir / f"fair_state_benchmark{args.tag}.csv"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fields = [
        "target", "frame", "time_s", "ground_truth", "cnn", "ear_mar",
        "llm_deployment", "llm_fair", "baseline_logistic", "baseline_knn",
        "llm_fair_reasoning",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print("\nFair three-way comparison (same frames, same labels)")
    print(f"  {'method':<24}{'acc':>8}{'macro-F1':>10}{'alert-R':>9}"
          f"{'drowsy-R':>10}{'yawn-R':>8}")
    for label, key in (
        ("CNN (integrated)", "cnn"),
        ("EAR/MAR (tuned)", "ear_mar"),
        ("LLM deployment (B)", "llm_deployment"),
        ("LLM fair window (A)", "llm_fair"),
        ("Ceiling logistic (C)", "baseline_logistic"),
        ("Ceiling kNN (C)", "baseline_knn"),
        ("Majority-class (ref)", "majority_class"),
    ):
        if key not in summary["methods"]:
            continue
        method = summary["methods"][key]
        print(
            f"  {label:<24}{method['accuracy']:>8.3f}{method['macro_f1']:>10.3f}"
            f"{method['alert_recall']:>9.3f}{method['drowsy_recall']:>10.3f}"
            f"{method['yawning_recall']:>8.3f}"
        )
    if "llm_fair" in summary["methods"] and "baseline_logistic" in summary["methods"]:
        gap = (
            summary["methods"]["llm_fair"]["accuracy"]
            - summary["methods"]["baseline_logistic"]["accuracy"]
        )
        print(
            f"\n  A - C accuracy gap: {gap:+.3f} "
            f"({'input-limited' if gap > -0.05 else 'model-limited'})"
        )
    print(f"\nJSON: {json_path}")
    print(f"CSV:  {csv_path}")
    plot_comparison(payload, args.out_dir / f"fair_state_comparison{args.tag}.png")
if __name__ == "__main__":
    main()
