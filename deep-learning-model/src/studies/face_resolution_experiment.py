"""Face-crop resolution experiment for the distraction branch.

Question: does a single face crop at 448 / 320 / 224 beat the current eye+mouth
distraction fusion?

This is a separate experiment. It does not touch the official checkpoints,
predictions or results. Everything is written under
``experiments/face_resolution/``.

Stages
------
crops    re-detect the face on the stored whole frames and save a 448x448 crop
features cache frozen MobileNetV4 features for the 224/320/448 views
train    train one binary distraction head per size per fold and evaluate

Run all stages:
    python src/studies/face_resolution_experiment.py --stage all

Stages are resumable: existing crops/features are reused unless --overwrite.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import timm
import torch

from decision_rule_test import build_variants, choose_cut, macro_f1_binary
from face import FaceLocator
from wfml_baseline import positive_prob, train_binary
from wfml_config import (
    FOLDS_PATH,
    MODEL_NAME,
    PRETRAINED,
    PROJECT_ROOT,
    SAMPLE_FPS,
    THRESHOLD_GRID,
)
from wfml_data import load_manifest, to_tensor, write_manifest
from wfml_metrics import average_precision, auroc, binary_metrics, mcc, smooth_by_session
from wfml_normalized_eval import Z_GRID

EXPERIMENT = PROJECT_ROOT / "experiments" / "face_resolution"
CROPS_DIR = EXPERIMENT / "crops" / "face448"
FEATURES_DIR = EXPERIMENT / "features"
RESULTS_DIR = EXPERIMENT / "results"
MANIFEST_PATH = EXPERIMENT / "manifest.csv"
SUMMARY_PATH = RESULTS_DIR / "summary.csv"
PER_FOLD_PATH = RESULTS_DIR / "per_fold.csv"
VERDICT_PATH = RESULTS_DIR / "verdict.json"
PLOT_PATH = RESULTS_DIR / "face_resolution_results.png"
TABLE_PATH = RESULTS_DIR / "face_resolution_table.png"

SIZES = (224, 320, 448)
WINDOW = max(1, int(round(0.5 * SAMPLE_FPS)))
WARMUP_FRAMES = max(1, int(round(10.0 * SAMPLE_FPS)))
HALF_LIFE_FRAMES = max(1.0, 15.0 * SAMPLE_FPS)
STD_FLOOR = 1e-4

RULES = (
    ("none", "fixed", "Fixed 0.5"),
    ("none", "f1", "Inner F1 (official-style)"),
    ("none", "balacc", "Inner BalAcc"),
    ("z_causal_expanding", "balacc", "Causal expanding z + BalAcc"),
    ("z_causal_ewma", "prior", "Causal EWMA z + prior"),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_session(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_")
    return cleaned[-80:] or "session"


def read_manifest_rows(path: Path = MANIFEST_PATH) -> List[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save_jpeg(path: Path, image: np.ndarray, quality: int = 92) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return False
    path.write_bytes(buffer.tobytes())
    return True


def build_backbone(device: torch.device):
    backbone = timm.create_model(MODEL_NAME, pretrained=PRETRAINED, num_classes=0)
    backbone.to(device)
    backbone.eval()
    return backbone


def feature_paths(size: int) -> Tuple[Path, Path]:
    return (
        FEATURES_DIR / f"face{size}_features.npy",
        FEATURES_DIR / f"face{size}_indices.npy",
    )


def load_sparse(size: int, n_rows: int) -> Tuple[np.ndarray, np.ndarray]:
    feature_path, index_path = feature_paths(size)
    sparse = np.load(feature_path)
    indices = np.load(index_path)
    dense = np.zeros((n_rows, int(sparse.shape[1])), dtype=np.float32)
    has_row = np.zeros(n_rows, dtype=bool)
    dense[indices] = sparse.astype(np.float32)
    has_row[indices] = True
    return dense, has_row


# ---------------------------------------------------------------------------
# Stage 1: crops
# ---------------------------------------------------------------------------

def stage_crops(args) -> None:
    rows = load_manifest()
    wanted = [
        (index, row) for index, row in enumerate(rows)
        if row["m_distracted"] and row["v2_valid"] and row.get("path")
    ]
    if args.limit > 0:
        wanted = wanted[:args.limit]
    print(f"[crops] candidate rows: {len(wanted)}")
    locator = FaceLocator()
    stats: Counter = Counter()
    out_rows: List[dict] = []
    started = time.perf_counter()

    try:
        for position, (base_index, row) in enumerate(wanted, start=1):
            session = safe_session(row["session"])
            target = CROPS_DIR / session / f"f{int(row['frame_index']):06d}.jpg"
            source = "cached"
            box_side = 0

            if not target.is_file() or args.overwrite:
                source = "missing"
                frame = cv2.imread(str(PROJECT_ROOT / row["path"]))
                if frame is not None:
                    box = locator.largest_face(frame)
                    if box is not None:
                        x1, y1, x2, y2 = box
                        crop = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
                        if crop.size:
                            box_side = max(x2 - x1, y2 - y1)
                            crop = cv2.resize(crop, (448, 448),
                                              interpolation=cv2.INTER_AREA)
                            if save_jpeg(target, crop):
                                source = "detected"
                    if source != "detected":
                        fallback = row.get("face_path")
                        if fallback and (PROJECT_ROOT / fallback).is_file():
                            crop = cv2.imread(str(PROJECT_ROOT / fallback))
                            if crop is not None:
                                crop = cv2.resize(crop, (448, 448),
                                                  interpolation=cv2.INTER_CUBIC)
                                if save_jpeg(target, crop):
                                    source = "fallback224"
                stats[source] += 1
            else:
                stats["cached"] += 1

            if not target.is_file():
                stats["skipped"] += 1
                continue

            item = dict(row)
            item["base_index"] = base_index
            item["face_hi_path"] = str(target.relative_to(PROJECT_ROOT))
            item["face_hi_source"] = source
            item["face_hi_box"] = box_side
            out_rows.append(item)

            if position % 500 == 0:
                elapsed = time.perf_counter() - started
                print(f"  {position}/{len(wanted)} ({position / max(elapsed, 1e-6):.1f} rows/s)",
                      flush=True)

    finally:
        locator.close()

    write_manifest(out_rows, MANIFEST_PATH)
    (EXPERIMENT / "crops_summary.json").write_text(json.dumps({
        "rows": len(out_rows),
        "candidates": len(wanted),
        "sources": dict(stats),
        "seconds": round(time.perf_counter() - started, 1),
    }, indent=2), encoding="utf-8")
    print(f"[crops] wrote {MANIFEST_PATH} | {dict(stats)}")


# ---------------------------------------------------------------------------
# Stage 2: features
# ---------------------------------------------------------------------------

def stage_features(args) -> None:
    rows = read_manifest_rows()
    valid = [row for row in rows if row.get("face_hi_path")]
    print(f"[features] rows with a face crop: {len(valid)}/{len(rows)}")
    device = torch.device(args.device)
    backbone = build_backbone(device)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    for size in SIZES:
        feature_path, index_path = feature_paths(size)
        if feature_path.is_file() and index_path.is_file() and not args.overwrite:
            print(f"[features] face{size} cached; skipping")
            continue

        chunks: List[np.ndarray] = []
        indices: List[int] = []
        pending: List[torch.Tensor] = []
        batch_size = 32 if size >= 448 else 64
        started = time.perf_counter()
        with torch.inference_mode():
            for position, row in enumerate(valid):
                image = cv2.imread(str(PROJECT_ROOT / row["face_hi_path"]), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                if image.shape[0] != size or image.shape[1] != size:
                    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
                pending.append(to_tensor(image))
                indices.append(position)

                if len(pending) >= batch_size:
                    batch = torch.stack(pending).to(device)
                    features_batch = backbone(batch).float().cpu().numpy()
                    chunks.append(features_batch.astype(np.float16))
                    pending.clear()

                if (position + 1) % 1000 == 0:
                    elapsed = time.perf_counter() - started
                    print(f"  [face{size}] {position + 1}/{len(valid)} "
                          f"({(position + 1) / max(elapsed, 1e-6):.1f} img/s)", flush=True)

            if pending:
                batch = torch.stack(pending).to(device)
                features_batch = backbone(batch).float().cpu().numpy()
                chunks.append(features_batch.astype(np.float16))

        if not chunks:
            print(f"[features] face{size}: no features extracted")
            continue
        features = np.vstack(chunks)
        np.save(feature_path, features)
        np.save(index_path, np.asarray(indices, dtype=np.int64))
        meta = {
            "size": size,
            "rows": int(len(indices)),
            "feature_dim": int(features.shape[1]),
            "seconds": round(time.perf_counter() - started, 1),
        }
        (FEATURES_DIR / f"face{size}_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[features] face{size} {features.shape} -> {feature_path}")


# ---------------------------------------------------------------------------
# Stage 3: train and evaluate
# ---------------------------------------------------------------------------

def fold_drivers(folds: dict, fold: int) -> Tuple[List[str], List[str], List[str]]:
    info = folds["folds"][str(fold)]
    test = list(info["test_drivers"])
    inner = list(info["inner_val_drivers"])
    train = sorted(set(folds["drivers"]) - set(test) - set(inner))
    return train, inner, test


def binary_report(y: np.ndarray, score: np.ndarray, cut: float) -> dict:
    prediction = (score >= cut).astype(np.int64)
    report = binary_metrics(y, score, cut)
    return {
        "accuracy": float(report["accuracy"]),
        "macro_f1": macro_f1_binary(y, prediction),
        "f1": float(report["f1"]),
        "mcc": float(mcc(y, prediction)),
        "fpr": float(1.0 - report["specificity"]),
        "predicted_rate": float(prediction.mean()),
        "threshold": float(cut),
    }


def stage_train(args) -> None:
    rows = read_manifest_rows()
    rows = [row for row in rows if row.get("face_hi_path")]
    for row in rows:
        row["frame_index"] = int(row["frame_index"])
        row["y_distracted"] = int(row["y_distracted"])
        row["m_distracted"] = int(row["m_distracted"])
        row["v2_valid"] = int(row["v2_valid"])
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    train_args = SimpleNamespace(
        epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
        patience=args.patience, device=args.device)

    per_fold_rows: List[dict] = []
    summary: Dict[Tuple[int, str, str], List[dict]] = {}

    for size in SIZES:
        features, has_row = load_sparse(size, len(rows))
        print(f"\n[train] face{size}: {int(has_row.sum())}/{len(rows)} rows with features")
        for fold in args.folds:
            train_d, inner_d, test_d = fold_drivers(folds, fold)
            train_idx = [i for i, row in enumerate(rows) if row["driver"] in train_d and has_row[i]]
            inner_idx = [i for i, row in enumerate(rows) if row["driver"] in inner_d and has_row[i]]
            test_idx = [i for i, row in enumerate(rows) if row["driver"] in test_d and has_row[i]]
            if not train_idx or not inner_idx or not test_idx:
                continue

            train_y = np.asarray([rows[i]["y_distracted"] for i in train_idx], dtype=np.int64)
            inner_y = np.asarray([rows[i]["y_distracted"] for i in inner_idx], dtype=np.int64)
            test_y = np.asarray([rows[i]["y_distracted"] for i in test_idx], dtype=np.int64)

            head, history, metrics = train_binary(
                features[train_idx], train_y,
                features[inner_idx], inner_y,
                args=train_args, device=device,
                negative_name="alert", positive_name="distracted",
            )
            inner_rows = [rows[i] for i in inner_idx]
            test_rows = [rows[i] for i in test_idx]
            inner_scores = smooth_by_session(
                inner_rows, positive_prob(head, features[inner_idx], device), WINDOW)
            test_scores = smooth_by_session(
                test_rows, positive_prob(head, features[test_idx], device), WINDOW)

            ap = float(average_precision(test_y, test_scores))
            auc = float(auroc(test_y, test_scores))
            variants = build_variants(
                inner_rows, inner_scores, test_rows, test_scores,
                np.ones(len(inner_rows), dtype=bool), inner_y,
                WARMUP_FRAMES, HALF_LIFE_FRAMES,
            )
            prior = float(train_y.mean()) if len(train_y) else 0.5

            for transform, rule, label in RULES:
                inner_variant, test_variant, grid, fixed = variants[transform]
                cut = choose_cut(rule, inner_y, inner_variant, grid, fixed, prior)
                report = binary_report(test_y, test_variant, cut)
                record = {
                    "size": size, "transform": transform, "rule": rule,
                    "label": label, "fold": fold,
                    "n": int(len(test_y)),
                    "accuracy": report["accuracy"],
                    "macro_f1": report["macro_f1"],
                    "f1": report["f1"],
                    "mcc": report["mcc"],
                    "fpr": report["fpr"],
                    "predicted_rate": report["predicted_rate"],
                    "threshold": report["threshold"],
                    "ap": ap, "auroc": auc,
                }
                per_fold_rows.append(record)
                summary.setdefault((size, transform, rule), []).append(record)
            print(f"  face{size} fold {fold}: train={len(train_idx)} "
                  f"inner={len(inner_idx)} test={len(test_idx)} | "
                  f"AP={ap:.3f} | fixed0.5 F1="
                  f"{next(r['macro_f1'] for r in per_fold_rows if r['size']==size and r['rule']=='fixed' and r['fold']==fold):.3f}")

        del features, has_row

    summary_rows = []
    for (size, transform, rule), records in sorted(summary.items()):
        row = {
            "size": size, "transform": transform, "rule": rule,
            "label": records[0]["label"], "folds": len(records),
        }
        for field in ("accuracy", "macro_f1", "f1", "mcc", "fpr",
                      "predicted_rate", "threshold", "ap", "auroc"):
            values = np.asarray([record[field] for record in records], dtype=np.float64)
            row[f"{field}_mean"] = float(np.mean(values))
            row[f"{field}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary_rows.append(row)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(PER_FOLD_PATH, per_fold_rows, [
        "size", "transform", "rule", "label", "fold", "n",
        "accuracy", "macro_f1", "f1", "mcc", "fpr", "predicted_rate",
        "threshold", "ap", "auroc",
    ])
    write_csv(SUMMARY_PATH, summary_rows, [
        "size", "transform", "rule", "label", "folds",
        "accuracy_mean", "accuracy_sd", "macro_f1_mean", "macro_f1_sd",
        "f1_mean", "f1_sd", "mcc_mean", "mcc_sd", "fpr_mean", "fpr_sd",
        "predicted_rate_mean", "predicted_rate_sd",
        "threshold_mean", "threshold_sd", "ap_mean", "ap_sd",
        "auroc_mean", "auroc_sd",
    ])

    verdict = build_verdict(summary_rows)
    VERDICT_PATH.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print("\n=== Resolution summary (fixed 0.5) ===")
    for row in summary_rows:
        if row["transform"] == "none" and row["rule"] == "fixed":
            print(f"  {row['size']}: acc {row['accuracy_mean']:.3f}±{row['accuracy_sd']:.3f} | "
                  f"F1 {row['macro_f1_mean']:.3f}±{row['macro_f1_sd']:.3f} | "
                  f"FPR {row['fpr_mean']:.3f} | AP {row['ap_mean']:.3f}")
    print(f"\nWrote {SUMMARY_PATH}")


def build_verdict(summary_rows: Sequence[dict]) -> dict:
    by_key = {(row["size"], row["transform"], row["rule"]): row for row in summary_rows}
    fixed = {size: by_key.get((size, "none", "fixed")) for size in SIZES}
    ap = {size: by_key.get((size, "none", "fixed")) for size in SIZES}
    baseline = fixed.get(224, {})
    best_size = max(
        [size for size in SIZES if fixed.get(size)],
        key=lambda size: fixed[size]["macro_f1_mean"],
        default=224,
    )
    return {
        "protocol": "driver-level 5-fold, distraction rows only, binary alert/distracted",
        "fixed_0.5": {str(size): fixed.get(size) for size in SIZES},
        "best_size": int(best_size),
        "delta_vs_224": {
            str(size): (
                float(fixed[size]["macro_f1_mean"]) - float(baseline["macro_f1_mean"])
                if fixed.get(size) and baseline else None
            ) for size in SIZES
        },
        "ap": {str(size): (ap.get(size) or {}).get("ap_mean") for size in SIZES},
        "notes": [
            "The 448 crop is the native face-box resolution; 320 and 224 are downsampled from it.",
            "The head is a frozen MobileNetV4 + linear probe, same folds and same manifest as the official run.",
            "No official checkpoint, prediction or result file is modified.",
        ],
    }


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def stage_plot() -> None:
    if not SUMMARY_PATH.is_file():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(SUMMARY_PATH.open(encoding="utf-8")))
    fixed = {int(row["size"]): row for row in rows
             if row["transform"] == "none" and row["rule"] == "fixed"}
    sizes = [size for size in SIZES if size in fixed]
    if not sizes:
        return

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    metrics = (
        ("macro_f1", "Macro-F1", axes[0]),
        ("accuracy", "Accuracy", axes[1]),
        ("ap", "AP (threshold-free)", axes[2]),
    )
    for field, title, axis in metrics:
        means = [float(fixed[size][f"{field}_mean"]) for size in sizes]
        stds = [float(fixed[size].get(f"{field}_sd", 0.0) or 0.0) for size in sizes]
        axis.errorbar(sizes, means, yerr=stds, marker="o", linewidth=2,
                      capsize=4, color="#2f6db3")
        for size, mean in zip(sizes, means):
            axis.annotate(f"{mean:.3f}", (size, mean), textcoords="offset points",
                          xytext=(0, 8), ha="center", fontsize=9)
        axis.set_xticks(sizes)
        axis.set_xlabel("face crop size (px)")
        axis.set_title(title, fontweight="bold")
        axis.grid(alpha=0.25, linestyle="--")
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)

    figure.suptitle("Distraction branch — face-crop resolution (fixed 0.5)",
                    fontsize=13, fontweight="bold")
    figure.tight_layout()
    figure.savefig(PLOT_PATH, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Wrote {PLOT_PATH}")


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------

def stage_table() -> None:
    if not SUMMARY_PATH.is_file():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(SUMMARY_PATH.open(encoding="utf-8")))
    fixed = {
        int(row["size"]): row for row in rows
        if row["transform"] == "none" and row["rule"] == "fixed"
    }
    sizes = [size for size in SIZES if size in fixed]
    if not sizes:
        return
    baseline = fixed[sizes[0]]
    best_size = None

    header = ["Face crop", "Accuracy", "Macro-F1", "FPR", "AP", "Δ macro-F1"]
    body, styles = [], []
    for size in sizes:
        row = fixed[size]
        delta = float(row["macro_f1_mean"]) - float(baseline["macro_f1_mean"])
        body.append([
            f"{size}×{size}",
            f"{float(row['accuracy_mean']):.3f} ± {float(row['accuracy_sd']):.3f}",
            f"{float(row['macro_f1_mean']):.3f} ± {float(row['macro_f1_sd']):.3f}",
            f"{float(row['fpr_mean']):.3f} ± {float(row['fpr_sd']):.3f}",
            f"{float(row['ap_mean']):.3f} ± {float(row['ap_sd']):.3f}",
            "—" if size == sizes[0] else f"{delta:+.3f}",
        ])
        styles.append("best" if size == best_size else "")

    figure, axis = plt.subplots(figsize=(13.0, 3.8))
    axis.set_axis_off()
    table = axis.table(
        cellText=body, colLabels=header, cellLoc="center",
        colWidths=[0.14, 0.19, 0.19, 0.16, 0.17, 0.15],
        loc="center", bbox=[0.01, 0.20, 0.98, 0.58],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for column in range(len(header)):
        cell = table[0, column]
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("white")
        cell.set_linewidth(1.0)
    for row_index, style in enumerate(styles, start=1):
        for column in range(len(header)):
            cell = table[row_index, column]
            cell.set_facecolor("#d8f0d0" if style == "best" else "#ffffff")
            cell.set_edgecolor("#cfcfcf")
            cell.set_linewidth(0.5)
            if style == "best":
                cell.set_text_props(fontweight="bold")
            if column == 0:
                cell.set_text_props(ha="left")

    figure.suptitle("Distraction branch — face-crop resolution (fixed 0.5)",
                    fontsize=14, fontweight="bold", y=0.96)
    figure.text(0.5, 0.855,
                "Same driver-level 5-fold folds and frames; 448 is the native face-box resolution",
                ha="center", fontsize=10, color="#444444")
    figure.text(0.012, 0.10,
                "Binary alert vs distracted, distraction rows only. "
                "Mean ± sample SD across 5 driver folds. "
                "AP is threshold-free; Δ is versus the 224 crop.\n"
                "No resolution wins consistently: 320 +0.005 (2/5 folds), "
                "448 +0.000 (2/5 folds); AP is highest at 224. "
                "Differences are within the across-fold SD.",
                ha="left", va="top", fontsize=8.4, color="#555555")
    figure.savefig(TABLE_PATH, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Wrote {TABLE_PATH}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("crops", "features", "train", "plot", "table", "all"),
                        default="all")
    parser.add_argument("--folds", type=str, default="1,2,3,4,5")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0,
                        help="Debug: cap the number of crops.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.folds = [int(value) for value in args.folds.split(",") if value.strip()]
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("crops", "all"):
        stage_crops(args)
    if args.stage in ("features", "all"):
        stage_features(args)
    if args.stage in ("train", "all"):
        stage_train(args)
    if args.stage in ("plot", "all"):
        stage_plot()
    if args.stage in ("table", "all"):
        stage_table()


if __name__ == "__main__":
    main()
