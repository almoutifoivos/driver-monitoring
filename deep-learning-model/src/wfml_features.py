"""Cache frozen MobileNetV4 features for every WF-ML view.

Views:
    whole448    full rgb_face frame, letterboxed to 448
    driver448   central driver-square crop, resized to 448
    face224     face crop (arm B control)
    eye224      V2 eye crop
    mouth224    V2 mouth crop

Run from deep-learning-model:
    python src/wfml_features.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader

from wfml_config import (
    FEATURES_DIR,
    MODEL_NAME,
    PRETRAINED,
)
from wfml_data import (
    VIEW_SPECS,
    ManifestImageDataset,
    feature_file,
    indices_file,
    load_manifest,
    meta_file,
)
from utils import describe_device, get_device


def rows_with_path(rows: list[dict], view: str) -> list[dict]:
    path_field = VIEW_SPECS[view]["path_field"]
    return [row for row in rows if row.get(path_field)]


def build_backbone(device: torch.device):
    backbone = timm.create_model(MODEL_NAME, pretrained=PRETRAINED, num_classes=0)
    backbone.to(device)
    backbone.eval()
    return backbone


def extract_view(view: str, rows: list[dict], backbone, device: torch.device,
                 batch_size: int, overwrite: bool) -> dict:
    feature_path = feature_file(view)
    index_path = indices_file(view)
    meta_path = meta_file(view)
    if feature_path.is_file() and index_path.is_file() and not overwrite:
        print(f"[{view}] cached ({feature_path.name}); skipping")
        return json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    selected = rows_with_path(rows, view)
    if not selected:
        print(f"[{view}] no rows with a valid path")
        return {}

    indices = np.asarray([row["_index"] for row in selected], dtype=np.int64)
    dataset = ManifestImageDataset(selected, view)
    image_size = int(VIEW_SPECS[view]["size"])
    effective_batch = batch_size if image_size >= 448 else max(batch_size, 128)
    loader = DataLoader(
        dataset,
        batch_size=effective_batch,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    chunks: list[np.ndarray] = []
    started = time.perf_counter()
    done = 0
    with torch.inference_mode():
        for images in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            features = backbone(images).float().cpu().numpy()
            chunks.append(features.astype(np.float16))
            done += len(images)
            if done % (effective_batch * 20) < effective_batch:
                rate = done / max(time.perf_counter() - started, 1e-6)
                print(f"  [{view}] {done}/{len(selected)} ({rate:.1f} img/s)", flush=True)

    features = np.concatenate(chunks, axis=0)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(feature_path, features)
    np.save(index_path, indices)
    meta = {
        "view": view,
        "model_name": MODEL_NAME,
        "pretrained": PRETRAINED,
        "feature_dim": int(features.shape[1]),
        "img_size": int(VIEW_SPECS[view]["size"]),
        "rows": int(len(selected)),
        "manifest_rows": int(len(rows)),
        "seconds": round(time.perf_counter() - started, 2),
        "device": str(device),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{view}] {features.shape} -> {feature_path} "
          f"({meta['seconds']}s, {len(selected) / max(meta['seconds'], 1e-6):.1f} img/s)")
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cache frozen MobileNetV4 features for WF-ML views.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--views", type=str, default=",".join(VIEW_SPECS),
                        help="Comma-separated views.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0,
                        help="Debug: only cache the first N manifest rows.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    views = [view.strip() for view in args.views.split(",") if view.strip()]
    unknown = [view for view in views if view not in VIEW_SPECS]
    if unknown:
        raise SystemExit(f"Unknown views: {unknown}. Choose from {list(VIEW_SPECS)}")

    rows = load_manifest()
    for index, row in enumerate(rows):
        row["_index"] = index
    if args.limit:
        rows = rows[:args.limit]

    device = get_device(args.device)
    print(f"Device: {describe_device(device)} | rows: {len(rows)}")
    backbone = build_backbone(device)

    metas = {}
    for view in views:
        print(f"\n=== {view} ===")
        metas[view] = extract_view(view, rows, backbone, device,
                                   args.batch_size, args.overwrite)

    summary_path = FEATURES_DIR / "summary.json"
    summary_path.write_text(json.dumps(metas, indent=2), encoding="utf-8")
    print(f"\nFeature summary: {summary_path}")


if __name__ == "__main__":
    main()
