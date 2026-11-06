"""Run the EAR/MAR rule-based pipeline on every DMD video and aggregate scores.

The rule-based implementation lives in ``src/rule_based_eval.py`` (MediaPipe
EAR/MAR/head-pose, ``--preset dmd`` thresholds, distraction disabled because the
DMD drowsiness subset has no distraction labels). This wrapper runs it once per
video, collects the JSON metrics it now writes, and produces the same per-video
CSV/JSON used for the CNN benchmarks.

Run with the MediaPipe environment::

    venv\\Scripts\\python.exe src\\benchmark_rule_based.py

Outputs (default):
    deep-learning-model/outputs/rule_based_per_video.csv
    deep-learning-model/outputs/rule_based_per_video.json
    deep-learning-model/outputs/rule_based/<label>/... (per-video CSV/plot/JSON)
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

THESIS_ROOT = Path(__file__).resolve().parents[1]
DEEP_ROOT = THESIS_ROOT / "deep-learning-model"
DEFAULT_DMD = DEEP_ROOT / "raw" / "dmd" / "dmd"
DEFAULT_OUT = DEEP_ROOT / "outputs" / "rule_based"
DEFAULT_CSV = DEEP_ROOT / "outputs" / "rule_based_per_video.csv"
DEFAULT_JSON = DEEP_ROOT / "outputs" / "rule_based_per_video.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark the EAR/MAR rule-based pipeline on all DMD videos.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dmd-dir", type=Path, default=DEFAULT_DMD)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--agg-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--agg-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--preset", choices=["default", "dmd"], default="dmd")
    parser.add_argument("--only-participants", type=str, default="",
                        help="Comma-separated participant IDs (e.g. gE_29,gB_9).")
    parser.add_argument("--limit", type=int, default=0, help="0 = all videos.")
    parser.add_argument("--resume", action="store_true",
                        help="Skip videos already present in the aggregate CSV.")
    return parser.parse_args()


def load_split_map() -> dict[str, str]:
    manifest = DEEP_ROOT / "outputs" / "dataset_manifest.csv"
    splits: dict[str, str] = {}
    if manifest.is_file():
        with manifest.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                group = row.get("group", "")
                if group.startswith("dmd_"):
                    splits[group] = row.get("split", "unknown")
    return splits


def discover(dmd_dir: Path, split_map: dict[str, str]) -> list[dict]:
    entries = []
    for video in sorted(dmd_dir.rglob("*_rgb_face.mp4")):
        annotation = video.with_name(
            video.name.replace("_rgb_face.mp4", "_rgb_ann_drowsiness.json")
        )
        if not annotation.is_file():
            print(f"  WARNING: no annotation for {video.name}; skipping")
            continue
        parts = video.relative_to(dmd_dir).parts
        participant = "_".join(parts[:2]) if len(parts) >= 2 else video.stem
        entries.append({
            "key": str(video.relative_to(dmd_dir)).replace("\\", "/"),
            "video": video,
            "annotation": annotation,
            "participant": participant,
            "split": split_map.get(f"dmd_{participant}", "unknown"),
        })

    counts: Counter = Counter(entry["participant"] for entry in entries)
    seen: Counter = Counter()
    for entry in entries:
        seen[entry["participant"]] += 1
        label = entry["participant"]
        if counts[entry["participant"]] > 1:
            label += f" #{seen[entry['participant']]}"
        entry["label"] = label
    return entries


def write_aggregate(rows: list[dict], csv_path: Path, json_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "label", "participant", "split", "frames_scored", "accuracy", "macro_f1",
        "alert_recall", "alert_precision", "drowsy_recall", "drowsy_precision",
        "yawning_recall", "yawning_precision",
        "drowsy_fp_open_eyes", "drowsy_fp_yawns", "duration_s",
        "key", "video", "annotation",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    json_path.write_text(json.dumps({"videos": rows}, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    split_map = load_split_map()
    entries = discover(args.dmd_dir, split_map)
    if args.only_participants:
        wanted = {value.strip() for value in args.only_participants.split(",") if value.strip()}
        entries = [entry for entry in entries if entry["participant"] in wanted]
    if args.limit > 0:
        entries = entries[:args.limit]
    if not entries:
        raise SystemExit("No videos selected.")

    rows: list[dict] = []
    if args.resume and args.agg_csv.is_file():
        with args.agg_csv.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        done = {row["key"] for row in rows}
        entries = [entry for entry in entries if entry["key"] not in done]
        print(f"Resume: {len(done)} video(s) already done")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for position, entry in enumerate(entries, start=1):
        label_dir = args.out_dir / entry["label"].replace(" ", "_").replace("#", "s")
        label_dir.mkdir(parents=True, exist_ok=True)
        csv_path = label_dir / "frames.csv"
        plot_path = label_dir / "diagnostic.png"
        json_path = label_dir / "metrics.json"

        print(f"\n[{position}/{len(entries)}] {entry['label']} "
              f"({entry['split']}) - {entry['video'].name}", flush=True)
        command = [
            sys.executable, str(THESIS_ROOT / "src" / "rule_based_eval.py"),
            "--video", str(entry["video"]),
            "--annotation", str(entry["annotation"]),
            "--preset", args.preset,
            "--no-distraction",
            "--out-csv", str(csv_path),
            "--out-plot", str(plot_path),
            "--out-json", str(json_path),
        ]
        started = time.perf_counter()
        subprocess.run(command, cwd=str(THESIS_ROOT), check=True)
        elapsed = time.perf_counter() - started

        metrics = json.loads(json_path.read_text(encoding="utf-8"))
        per_class = metrics["per_class"]
        row = {
            "label": entry["label"],
            "participant": entry["participant"],
            "split": entry["split"],
            "frames_scored": metrics["frames_scored"],
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "alert_recall": per_class["alert"]["recall"],
            "alert_precision": per_class["alert"]["precision"],
            "drowsy_recall": per_class["drowsy"]["recall"],
            "drowsy_precision": per_class["drowsy"]["precision"],
            "yawning_recall": per_class["yawning"]["recall"],
            "yawning_precision": per_class["yawning"]["precision"],
            "drowsy_fp_open_eyes": metrics["drowsy_fp_open_eyes"],
            "drowsy_fp_yawns": metrics["drowsy_fp_yawns"],
            "duration_s": round(elapsed, 1),
            "key": entry["key"],
            "video": str(entry["video"]),
            "annotation": str(entry["annotation"]),
        }
        rows.append(row)
        print(f"    accuracy {row['accuracy']:.3f} | macro-F1 {row['macro_f1']:.3f} "
              f"| drowsy R {row['drowsy_recall']:.3f} | yawn R {row['yawning_recall']:.3f} "
              f"| {elapsed:.0f}s", flush=True)
        write_aggregate(rows, args.agg_csv, args.agg_json)

    print("\nRule-based per-video results")
    for row in sorted(rows, key=lambda item: str(item["label"])):
        print(f"  {row['label']:<14} {row['split']:<5} acc={float(row['accuracy']):.3f} "
              f"f1={float(row['macro_f1']):.3f} drowsyR={float(row['drowsy_recall']):.2f} "
              f"yawnR={float(row['yawning_recall']):.2f}")

    for split in ("train", "val", "test"):
        subset = [row for row in rows if row["split"] == split]
        if subset:
            accuracy = sum(float(row["accuracy"]) for row in subset) / len(subset)
            macro = sum(float(row["macro_f1"]) for row in subset) / len(subset)
            print(f"  {split:<5} mean accuracy {accuracy:.3f}  mean macro-F1 {macro:.3f}")

    print(f"\nCSV:  {args.agg_csv}")
    print(f"JSON: {args.agg_json}")


if __name__ == "__main__":
    main()
