"""Evaluate eye-open/closed checkpoints on groups from the eyes manifest.

The DMD eye crops in ``data_eyes`` are grouped by participant in
``outputs/eyes_manifest.csv`` (``group`` column, e.g. ``eye_gE_29``). This script
evaluates one or more checkpoints on any subset of those groups, which makes it
possible to rerun a test for a single driver without rebuilding an ImageFolder.

Example (old DMD-trained model vs new MRL-glasses model on gE_29)::

    python src/evaluate_eye_subset.py --groups eye_gE_29 \
        --checkpoint checkpoints/eyes/best.pt \
        --checkpoint checkpoints/eyes_glasses/best.pt
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config import IMG_SIZE, OUTPUT_DIR, PROJECT_ROOT
from data import build_transforms
from metrics import classification_report, format_report
from model import load_checkpoint
from utils import describe_device, get_device


class EyeCrops(Dataset):
    def __init__(self, rows, transform, class_index):
        self.rows = rows
        self.transform = transform
        self.class_index = class_index

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = Path(row["path"])
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        image = Image.open(path).convert("RGB")
        return self.transform(image), self.class_index[row["class"]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate eye checkpoints on participant groups from the eyes manifest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, action="append", required=True,
                        help="Repeat to compare several checkpoints.")
    parser.add_argument("--manifest", type=Path,
                        default=OUTPUT_DIR / "eyes_manifest.csv")
    parser.add_argument("--groups", nargs="+", default=["eye_gE_29"],
                        help="Group names from the manifest (e.g. eye_gE_29).")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "eyes_glasses")
    parser.add_argument("--tag", type=str, default="gE29")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def checkpoint_label(path: Path, class_names) -> str:
    parent = path.parent.name
    if parent == "eyes":
        return "old DMD-trained eye model"
    if parent == "eyes_glasses":
        return "new MRL-glasses eye model"
    return f"{parent}/{path.stem}"


@torch.no_grad()
def evaluate(model, rows, class_names, transform, device, batch_size):
    class_index = {name: index for index, name in enumerate(class_names)}
    dataset = EyeCrops(rows, transform, class_index)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda")
    y_true, y_pred = [], []
    for images, targets in loader:
        images = images.to(device)
        logits = model(images)
        y_true.extend(targets.tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    return classification_report(y_true, y_pred, class_names)


def _class_value(report, class_name: str, metric: str) -> float:
    for item in report["per_class"]:
        if item["class"] == class_name:
            return float(item[metric])
    return 0.0


def plot_comparison(results, group, output_path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [
        ("accuracy", lambda report: report["accuracy"]),
        ("macro-F1", lambda report: report["macro_f1"]),
        ("closed recall", lambda report: _class_value(report, "closed", "recall")),
        ("closed precision", lambda report: _class_value(report, "closed", "precision")),
        ("open recall", lambda report: _class_value(report, "open", "recall")),
        ("open precision", lambda report: _class_value(report, "open", "precision")),
    ]
    labels = list(results.keys())
    x = np.arange(len(metrics))
    width = 0.8 / max(len(labels), 1)
    colors = ["#8a8a8a", "#2f7fb8", "#d1495b", "#f0a234"]

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    for index, label in enumerate(labels):
        values = [getter(results[label][group]) for _, getter in metrics]
        offsets = x - 0.4 + width * (index + 0.5)
        bars = ax.bar(offsets, values, width=width, label=label,
                      color=colors[index % len(colors)], edgecolor="white")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2.0, value + 0.012,
                    f"{value:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in metrics])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score vs DMD eye-state ground truth")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.suptitle(f"Eye-state test on {group} (woman with glasses, "
                 f"n={results[labels[0]][group]['support']})",
                 fontsize=13, fontweight="bold", y=0.975)
    fig.text(0.5, 0.925,
             "Old model: gE_29 crops were in its training split (in-sample) · "
             "New model: trained on MRL glasses only, gE_29 unseen",
             ha="center", fontsize=8.5, color="#555555")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    print(f"Device: {describe_device(device)}")

    with args.manifest.open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))

    rows_by_group = {
        group: [row for row in manifest if row.get("group") == group]
        for group in args.groups
    }
    group_splits = {
        group: sorted({row.get("split", "?") for row in rows})
        for group, rows in rows_by_group.items()
    }
    for group, rows in rows_by_group.items():
        if not rows:
            raise SystemExit(f"No manifest rows for group {group!r}")
        print(f"Group {group}: {len(rows)} eye crops, manifest split={group_splits[group]}")

    results: dict[str, dict[str, object]] = {}
    for checkpoint_path in args.checkpoint:
        model, checkpoint = load_checkpoint(checkpoint_path, device=device)
        class_names = list(checkpoint["class_names"])
        img_size = int(checkpoint.get("img_size", IMG_SIZE))
        _, transform = build_transforms(img_size=img_size)
        label = checkpoint_label(checkpoint_path, class_names)

        results[label] = {}
        print(f"\n=== {label} ({checkpoint_path}) classes={class_names} ===")
        for group, rows in rows_by_group.items():
            report = evaluate(model, rows, class_names, transform, device,
                              args.batch_size)
            results[label][group] = report
            print(f"\n[{group}]")
            print(format_report(report))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "manifest": str(args.manifest),
        "groups": args.groups,
        "group_splits": group_splits,
        "checkpoints": [str(path) for path in args.checkpoint],
        "results": results,
    }
    report_path = args.output_dir / f"report_eye_{args.tag}.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nSummary")
    for label, per_group in results.items():
        for group, report in per_group.items():
            print(f"  {label:<28} {group:<12} n={report['support']:4d} "
                  f"acc={report['accuracy']:.3f} macroF1={report['macro_f1']:.3f} "
                  f"closedR={_class_value(report, 'closed', 'recall'):.3f} "
                  f"openR={_class_value(report, 'open', 'recall'):.3f}")

    if not args.no_plot and len(args.groups) == 1:
        group = args.groups[0]
        plot_path = args.output_dir / f"eye_test_{args.tag}.png"
        plot_comparison(results, group, plot_path)
        print(f"\nPlot: {plot_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
