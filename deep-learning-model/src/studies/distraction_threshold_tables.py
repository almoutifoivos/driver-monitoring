"""Per-driver / per-fold dispersion for the distraction threshold experiment."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from wfml_config import RESULTS_DIR
from wfml_metrics import multiclass_report

BASE = RESULTS_DIR / "normalized_eval" / "distraction_threshold"
CONDITIONS = ["raw_f1", "raw_bal", "z_f1", "z_bal"]
LABELS = {
    "raw_f1": "raw + F1",
    "raw_bal": "raw + BalAcc",
    "z_f1": "z + F1",
    "z_bal": "z + BalAcc",
}
NAMES = {"wfml": "Whole frame CNN", "v2": "Multi crop CNN"}


def load(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mcc(y, p) -> float:
    y = np.asarray(y); p = np.asarray(p)
    tp = np.sum((y == 1) & (p == 1)); tn = np.sum((y == 0) & (p == 0))
    fp = np.sum((y == 0) & (p == 1)); fn = np.sum((y == 1) & (p == 0))
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else float((tp * tn - fp * fn) / den)


def block_metrics(records: list[dict], field: str) -> dict:
    y = [int(r["y"]) for r in records]
    p = [1 if r[field] == "distracted" else 0 for r in records]
    report = multiclass_report(y, p, ("alert", "distracted"))
    return {
        "n": len(records),
        "macro_f1": float(report["macro_f1"]),
        "accuracy": float(report["accuracy"]),
        "mcc": mcc(y, p),
        "predicted_rate": float(np.mean(p)),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = load(BASE / "records.csv")
    driver_rows, fold_rows = [], []
    dispersion = [
        "# Distraction threshold: mean ± sample SD (n-1)",
        "",
        "Raw + F1 is the official protocol. z + BalAcc was pre-registered as the proposed fix; "
        "it also changes the threshold objective to balanced accuracy, so its gain is not "
        "attributable to normalization alone.",
        "",
    ]

    for arm in ("wfml", "v2"):
        arm_rows = [r for r in rows if r["arm"] == arm]
        dispersion += [
            f"## {NAMES[arm]}",
            "",
            "| condition | macro-F1 (drivers) | macro-F1 (folds) | accuracy (drivers) | MCC (drivers) |",
            "|---|---:|---:|---:|---:|",
        ]
        for condition in CONDITIONS:
            field = f"pred_{condition}"
            by_driver = defaultdict(list)
            for r in arm_rows:
                by_driver[r["driver"]].append(r)
            by_fold = defaultdict(list)
            for r in arm_rows:
                by_fold[r["fold"]].append(r)

            driver_metrics = []
            for driver, members in sorted(by_driver.items()):
                metrics = block_metrics(members, field)
                driver_rows.append({"arm": arm, "condition": condition,
                                    "driver": driver, "fold": members[0]["fold"], **metrics})
                driver_metrics.append(metrics)

            fold_metrics = []
            for fold, members in sorted(by_fold.items(), key=lambda kv: int(kv[0])):
                metrics = block_metrics(members, field)
                fold_rows.append({"arm": arm, "condition": condition,
                                  "fold": int(fold), **metrics})
                fold_metrics.append(metrics)

            f1d = np.asarray([m["macro_f1"] for m in driver_metrics])
            f1f = np.asarray([m["macro_f1"] for m in fold_metrics])
            acc = np.asarray([m["accuracy"] for m in driver_metrics])
            mccv = np.asarray([m["mcc"] for m in driver_metrics])
            dispersion.append(
                f"| {LABELS[condition]} | {f1d.mean():.3f} ± {f1d.std(ddof=1):.3f} | "
                f"{f1f.mean():.3f} ± {f1f.std(ddof=1):.3f} | "
                f"{acc.mean():.3f} ± {acc.std(ddof=1):.3f} | "
                f"{mccv.mean():.3f} ± {mccv.std(ddof=1):.3f} |")
        dispersion.append("")

    write_csv(BASE / "per_driver.csv", driver_rows)
    write_csv(BASE / "per_fold.csv", fold_rows)
    (BASE / "dispersion.md").write_text("\n".join(dispersion) + "\n", encoding="utf-8")
    print("\n".join(dispersion))
    print(f"\nWrote {BASE / 'per_driver.csv'}")
    print(f"Wrote {BASE / 'per_fold.csv'}")
    print(f"Wrote {BASE / 'dispersion.md'}")


if __name__ == "__main__":
    main()
