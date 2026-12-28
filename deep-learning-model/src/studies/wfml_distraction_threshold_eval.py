"""Distraction threshold experiment: score normalisation x threshold objective.

Conditions:
  raw_f1   raw smoothed score, F1 threshold (official reproduction)
  raw_bal  raw smoothed score, balanced-accuracy threshold
  z_f1     per-session z-score, F1 threshold
  z_bal    per-session z-score, balanced-accuracy threshold (primary fix)

Thresholds are tuned on inner-validation drivers only, per fold. The Multi crop
fusion weight stays at the official value; only the threshold changes.

Outputs under results/normalized_eval/distraction_threshold/.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from wfml_config import CHECKPOINT_DIR, FOLDS_PATH, RESULTS_DIR, THRESHOLD_GRID
from wfml_data import load_dense_features, load_manifest, predict_logits
from wfml_metrics import best_threshold, multiclass_report, smooth_by_session
from wfml_model import load_binary_head_checkpoint, load_head_checkpoint
from wfml_baseline import positive_prob, primary_indices
from wfml_train import primary_rows
from wfml_normalized_eval import (
    WINDOW,
    Z_GRID,
    normalize_by_session,
    sigmoid,
    v2_fold_thresholds,
)

OUT_DIR = RESULTS_DIR / "normalized_eval" / "distraction_threshold"
CONDITIONS = ["raw_f1", "raw_bal", "z_f1", "z_bal"]
LABELS = {
    "raw_f1": "raw + F1",
    "raw_bal": "raw + BalAcc",
    "z_f1": "z + F1",
    "z_bal": "z + BalAcc",
}
NAMES = {"wfml": "Whole frame CNN", "v2": "Multi crop CNN"}


def mcc(y, p) -> float:
    y = np.asarray(y); p = np.asarray(p)
    tp = np.sum((y == 1) & (p == 1)); tn = np.sum((y == 0) & (p == 0))
    fp = np.sum((y == 0) & (p == 1)); fn = np.sum((y == 1) & (p == 0))
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else float((tp * tn - fp * fn) / den)


def tune(y, scores, grid, metric: str) -> float:
    y = np.asarray(y)
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return 0.5
    cut, _ = best_threshold(y, scores, grid, metric=metric)
    return float(cut)


def wfml_fold(fold, rows, folds, features, has_view, device):
    info = folds["folds"][str(fold)]
    inner_idx = [i for i in primary_rows(rows, info["inner_val_drivers"]) if has_view[i]]
    test_idx = [i for i in primary_rows(rows, info["test_drivers"]) if has_view[i]]
    inner_rows = [rows[i] for i in inner_idx]
    test_rows = [rows[i] for i in test_idx]

    head, checkpoint = load_head_checkpoint(CHECKPOINT_DIR / "wfml" / f"fold_{fold}.pt", device)
    inner_probs = sigmoid(predict_logits(head, features[inner_idx], device))
    test_probs = sigmoid(predict_logits(head, features[test_idx], device))

    inner_s = smooth_by_session(inner_rows, inner_probs[:, 2], WINDOW)
    test_s = smooth_by_session(test_rows, test_probs[:, 2], WINDOW)
    inner_z = normalize_by_session(inner_rows, inner_s)
    test_z = normalize_by_session(test_rows, test_s)

    mask = [i for i, row in enumerate(inner_rows) if row["m_distracted"]]
    y = np.asarray([inner_rows[i]["y_distracted"] for i in mask], dtype=np.int64)
    thresholds = {
        "raw_f1": tune(y, inner_s[mask], THRESHOLD_GRID, "f1"),
        "raw_bal": tune(y, inner_s[mask], THRESHOLD_GRID, "balanced_accuracy"),
        "z_f1": tune(y, inner_z[mask], Z_GRID, "f1"),
        "z_bal": tune(y, inner_z[mask], Z_GRID, "balanced_accuracy"),
    }
    thresholds["official"] = checkpoint.get("thresholds", {}).get("distracted")

    records = []
    for position, row in enumerate(test_rows):
        if not row["m_distracted"]:
            continue
        record = {
            "arm": "wfml", "fold": fold, "driver": row["driver"],
            "session": row["session"], "frame_index": row["frame_index"],
            "y": int(row["y_distracted"]),
            "p_raw": float(test_s[position]), "p_z": float(test_z[position]),
        }
        for condition in CONDITIONS:
            grid_score = test_s[position] if condition.startswith("raw") else test_z[position]
            record[f"pred_{condition}"] = "distracted" if grid_score >= thresholds[condition] else "alert"
        records.append(record)
    return records, thresholds


def v2_fold(fold, rows, folds, eye_features, eye_has, mouth_features, mouth_has, device):
    info = folds["folds"][str(fold)]
    inner_base = primary_indices(rows, info["inner_val_drivers"])
    test_base = primary_indices(rows, info["test_drivers"])
    inner_dist = [i for i in inner_base
                  if rows[i]["m_distracted"] and eye_has[i] and mouth_has[i]]
    inner_rows = [rows[i] for i in inner_dist]
    test_rows = [rows[i] for i in test_base]

    deye, _ = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "distraction_eye.pt", device)
    dmouth, _ = load_binary_head_checkpoint(
        CHECKPOINT_DIR / "v2" / f"fold_{fold}" / "distraction_mouth.pt", device)
    window = v2_fold_thresholds(fold)
    weight = window["fusion_weight"]

    eye_inner = smooth_by_session(inner_rows, positive_prob(deye, eye_features[inner_dist], device), WINDOW)
    mouth_inner = smooth_by_session(inner_rows, positive_prob(dmouth, mouth_features[inner_dist], device), WINDOW)
    fused_inner = weight * eye_inner + (1.0 - weight) * mouth_inner
    fused_inner_z = normalize_by_session(inner_rows, fused_inner)

    y = np.asarray([row["y_distracted"] for row in inner_rows], dtype=np.int64)
    thresholds = {
        "raw_f1": tune(y, fused_inner, THRESHOLD_GRID, "f1"),
        "raw_bal": tune(y, fused_inner, THRESHOLD_GRID, "balanced_accuracy"),
        "z_f1": tune(y, fused_inner_z, Z_GRID, "f1"),
        "z_bal": tune(y, fused_inner_z, Z_GRID, "balanced_accuracy"),
    }
    thresholds["official"] = window["distracted"]
    thresholds["fusion_weight"] = weight

    p_eye = np.zeros(len(test_base), dtype=np.float64)
    p_mouth = np.zeros(len(test_base), dtype=np.float64)
    eye_positions = [p for p, i in enumerate(test_base) if eye_has[i]]
    mouth_positions = [p for p, i in enumerate(test_base) if mouth_has[i]]
    if eye_positions:
        matrix = eye_features[[test_base[p] for p in eye_positions]]
        for p, value in zip(eye_positions, positive_prob(deye, matrix, device)):
            p_eye[p] = value
    if mouth_positions:
        matrix = mouth_features[[test_base[p] for p in mouth_positions]]
        for p, value in zip(mouth_positions, positive_prob(dmouth, matrix, device)):
            p_mouth[p] = value

    eye_smooth = smooth_by_session(test_rows, p_eye, WINDOW)
    mouth_smooth = smooth_by_session(test_rows, p_mouth, WINDOW)
    fused = weight * eye_smooth + (1.0 - weight) * mouth_smooth
    fused_z = normalize_by_session(test_rows, fused)

    records = []
    for position, row in enumerate(test_rows):
        if not row["m_distracted"]:
            continue
        record = {
            "arm": "v2", "fold": fold, "driver": row["driver"],
            "session": row["session"], "frame_index": row["frame_index"],
            "y": int(row["y_distracted"]),
            "p_raw": float(fused[position]), "p_z": float(fused_z[position]),
        }
        for condition in CONDITIONS:
            grid_score = fused[position] if condition.startswith("raw") else fused_z[position]
            record[f"pred_{condition}"] = "distracted" if grid_score >= thresholds[condition] else "alert"
        records.append(record)
    return records, thresholds


def evaluate(records, field) -> dict:
    y = np.asarray([r["y"] for r in records], dtype=np.int64)
    p = np.asarray([1 if r[field] == "distracted" else 0 for r in records], dtype=np.int64)
    groups = defaultdict(list)
    for r in records:
        groups[r["session"]].append(r)
    accs, mccs, near = [], [], 0
    for members in groups.values():
        yy = np.asarray([r["y"] for r in members], dtype=np.int64)
        pp = np.asarray([1 if r[field] == "distracted" else 0 for r in members], dtype=np.int64)
        accuracy = float(np.mean(yy == pp))
        accs.append(accuracy)
        mccs.append(mcc(yy, pp))
        if 0.45 <= accuracy <= 0.55:
            near += 1
    driver_f1 = []
    for driver in sorted({r["driver"] for r in records}):
        subset = [r for r in records if r["driver"] == driver]
        report = multiclass_report(
            [r["y"] for r in subset],
            [1 if r[field] == "distracted" else 0 for r in subset],
            ("alert", "distracted"),
        )
        driver_f1.append(float(report["macro_f1"]))
    return {
        "n_frames": len(records),
        "n_sessions": len(groups),
        "near_chance": near,
        "mean_session_accuracy": float(np.mean(accs)),
        "mean_session_mcc": float(np.mean(mccs)),
        "pooled_mcc": mcc(y, p),
        "predicted_rate": float(p.mean()),
        "per_driver_macro_f1": float(np.mean(driver_f1)),
    }


def official_distraction() -> dict[tuple[str, str], float]:
    path = RESULTS_DIR / "requested_per_driver.csv"
    mapping = {"Whole frame CNN": "wfml", "Multi crop CNN": "v2"}
    out = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            arm = mapping.get(row["arm"])
            if arm and row["Distraction macro-F1"]:
                out[(arm, row["driver"])] = float(row["Distraction macro-F1"])
    return out


def write_csv(path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()),
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    device = torch.device("cpu")
    rows = load_manifest()
    folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
    fold_numbers = sorted(int(k) for k in folds["folds"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_records = {}
    thresholds_rows = []

    for arm in ("wfml", "v2"):
        print(f"\n=== {arm} ===")
        records = []
        if arm == "wfml":
            features, has_view = load_dense_features("whole448", len(rows))
            for fold in fold_numbers:
                fold_records, info = wfml_fold(fold, rows, folds, features, has_view, device)
                records.extend(fold_records)
                thresholds_rows.append({"arm": arm, "fold": fold, **info})
                print(f"  fold {fold}: {len(fold_records)} frames | {info}")
            del features
        else:
            eye_features, eye_has = load_dense_features("eye224", len(rows))
            mouth_features, mouth_has = load_dense_features("mouth224", len(rows))
            for fold in fold_numbers:
                fold_records, info = v2_fold(fold, rows, folds, eye_features, eye_has,
                                             mouth_features, mouth_has, device)
                records.extend(fold_records)
                thresholds_rows.append({"arm": arm, "fold": fold, **info})
                print(f"  fold {fold}: {len(fold_records)} frames | {info}")
            del eye_features, mouth_features
        all_records[arm] = records

    write_csv(OUT_DIR / "thresholds.csv", thresholds_rows)
    write_csv(OUT_DIR / "records.csv",
              [{**r} for arm in ("wfml", "v2") for r in all_records[arm]])

    official = official_distraction()
    results = {arm: {c: evaluate(all_records[arm], f"pred_{c}") for c in CONDITIONS}
               for arm in ("wfml", "v2")}

    diffs = []
    for arm in ("wfml", "v2"):
        per_driver = defaultdict(list)
        for r in all_records[arm]:
            per_driver[r["driver"]].append(r)
        for driver, members in per_driver.items():
            report = multiclass_report(
                [r["y"] for r in members],
                [1 if r["pred_raw_f1"] == "distracted" else 0 for r in members],
                ("alert", "distracted"),
            )
            if (arm, driver) in official:
                diffs.append(abs(float(report["macro_f1"]) - official[(arm, driver)]))
    max_diff = max(diffs) if diffs else float("nan")

    lines = [
        "# Distraction threshold experiment",
        "",
        "Protocol: `preregistration_distraction_threshold.md`. Thresholds tuned on "
        "inner-validation drivers only. Multi crop fusion weight fixed at the official value.",
        "",
        f"Reproduction: max |raw+F1 per-driver macro-F1 - official| = {max_diff:.4f}",
        "",
    ]
    for arm in ("wfml", "v2"):
        lines += [
            f"## {NAMES[arm]}",
            "",
            "| condition | near-chance | mean session acc | mean session MCC | pooled MCC | pred rate | per-driver macro-F1 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for c in CONDITIONS:
            r = results[arm][c]
            lines.append(
                f"| {LABELS[c]} | {r['near_chance']}/65 | {r['mean_session_accuracy']:.3f} | "
                f"{r['mean_session_mcc']:.3f} | {r['pooled_mcc']:.3f} | "
                f"{r['predicted_rate']:.3f} | {r['per_driver_macro_f1']:.3f} |")
        lines.append("")
    lines += [
        "## Pre-registered decision",
        "",
        "The fix (z + BalAcc) is accepted only if it reduces near-chance sessions "
        "relative to z + F1 and raw + F1 without lowering mean session MCC.",
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x = np.arange(len(CONDITIONS))
    width = 0.36
    colors = {"wfml": "#2f6db3", "v2": "#c23b3b"}
    for position, arm in enumerate(("wfml", "v2")):
        offsets = x + (position - 0.5) * width
        near = [results[arm][c]["near_chance"] for c in CONDITIONS]
        acc = [results[arm][c]["mean_session_accuracy"] for c in CONDITIONS]
        mccv = [results[arm][c]["pooled_mcc"] for c in CONDITIONS]
        for axis, values in zip(axes, (near, acc, mccv)):
            bars = axis.bar(offsets, values, width=width, label=NAMES[arm],
                            color=colors[arm], edgecolor="white", linewidth=0.8)
            for bar, value in zip(bars, values):
                axis.text(bar.get_x() + bar.get_width() / 2, value + 0.01,
                          f"{value:.0f}" if axis is axes[0] else f"{value:.3f}",
                          ha="center", va="bottom", fontsize=8)
    for axis, title in zip(
        axes,
        ("Near-chance sessions (lower is better)", "Mean session accuracy", "Pooled MCC"),
    ):
        axis.set_xticks(x)
        axis.set_xticklabels([LABELS[c] for c in CONDITIONS], fontsize=9)
        axis.set_title(title, fontsize=11, fontweight="bold")
        axis.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.6)
        axis.set_axisbelow(True)
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
    axes[0].set_ylim(0, 22)
    axes[1].set_ylim(0, 0.85)
    axes[2].set_ylim(0, 0.5)
    axes[0].legend(frameon=False, fontsize=9)
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(OUT_DIR / f"distraction_threshold_comparison.{suffix}",
                       dpi=220, bbox_inches="tight")
    plt.close(figure)

    print("\n" + "\n".join(lines))
    print(f"\nWrote {OUT_DIR}")


if __name__ == "__main__":
    main()
