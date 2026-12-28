"""Extract two deterministic TTA feature views for the face224 crops.

Views:
  tta1: small fixed translation + scale
  tta2: mild brightness/contrast shift

The clean ``face224`` features remain the training view; TTA features are used
only at inference and averaged with the clean score.

Run from ``deep-learning-model``::

    ..\\venv-dl\\Scripts\\python.exe src\\studies\\distraction_tta_features.py
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
import time
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from wfml_config import FEATURES_DIR, MODEL_NAME, PRETRAINED
from wfml_data import ManifestImageDataset, load_dense_features, load_manifest


class TTADataset(Dataset):
    def __init__(self, rows: list[dict], view: str):
        self.base = ManifestImageDataset(rows, "face224")
        self.view = view

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = self.base[index]
        if self.view == "tta1":
            image = TF.affine(image, angle=0.0, translate=[5, 5], scale=1.02,
                              shear=[0.0, 0.0], fill=0.0)
        elif self.view == "tta2":
            image = TF.adjust_brightness(image, 1.10)
            image = TF.adjust_contrast(image, 1.08)
        return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--views", type=str, default="tta1,tta2")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    views = [value.strip() for value in args.views.split(",") if value.strip()]

    rows = load_manifest()
    features, has_row = load_dense_features("face224", len(rows))
    indices = np.array([
        i for i, row in enumerate(rows)
        if row["m_distracted"] and row.get("face_path") and has_row[i]
    ], dtype=np.int64)
    selected_rows = [rows[i] for i in indices]
    print(f"rows: {len(selected_rows)} | views: {views}")

    device = torch.device(args.device)
    backbone = timm.create_model(MODEL_NAME, pretrained=PRETRAINED, num_classes=0)
    backbone.to(device)
    backbone.eval()

    for view in views:
        dataset = TTADataset(selected_rows, view)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=0)
        output = []
        start = time.time()
        with torch.no_grad():
            for step, images in enumerate(loader, 1):
                output.append(backbone(images.to(device)).cpu().numpy())
                if step % 100 == 0:
                    print(f"  {view}: {step}/{len(loader)}", flush=True)
        matrix = np.concatenate(output, axis=0).astype(np.float32)
        np.save(FEATURES_DIR / f"face224_{view}_features.npy", matrix)
        np.save(FEATURES_DIR / f"face224_{view}_indices.npy", indices)
        meta = {
            "view": f"face224_{view}",
            "model_name": MODEL_NAME,
            "pretrained": PRETRAINED,
            "feature_dim": int(matrix.shape[1]),
            "img_size": 224,
            "rows": int(len(indices)),
            "manifest_rows": len(rows),
            "seconds": time.time() - start,
            "device": str(device),
        }
        (FEATURES_DIR / f"face224_{view}_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8")
        print(f"wrote {view}: {matrix.shape} in {meta['seconds']:.1f}s")


if __name__ == "__main__":
    main()
