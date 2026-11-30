"""Manifest loading, image views and cached-feature helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from wfml_config import (
    FEATURES_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MANIFEST_PATH,
    PROJECT_ROOT,
)

INT_FIELDS = {
    "frame_index", "y_drowsy", "y_yawning", "y_distracted",
    "m_state", "m_distraction", "m_drowsy", "m_yawning", "m_yawning_loose",
    "m_distracted", "native_label", "in_yawn", "face_found", "mar_available",
    "v2_valid", "glasses", "fold", "y_eye_closed", "m_eye_closed",
}
FLOAT_FIELDS = {"timestamp", "ear", "mar"}


def typed_row(row: dict) -> dict:
    result = dict(row)
    for field in INT_FIELDS:
        value = result.get(field, "")
        result[field] = int(value) if value not in ("", None) else 0
    for field in FLOAT_FIELDS:
        value = result.get(field, "")
        result[field] = float(value) if value not in ("", None) else float("nan")
    return result


def load_manifest(path: Path = MANIFEST_PATH) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"Missing manifest: {path}. Run src/wfml_prepare.py first.")
    with path.open(newline="", encoding="utf-8") as handle:
        return [typed_row(row) for row in csv.DictReader(handle)]


def write_manifest(rows: Sequence[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def rows_for_drivers(rows: Sequence[dict], drivers: Sequence[str]) -> list[dict]:
    wanted = set(drivers)
    return [row for row in rows if row["driver"] in wanted]


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def letterbox_rgb(image: np.ndarray, size: int, pad_value: int = 0) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(size / max(width, 1), size / max(height, 1))
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    left = (size - new_width) // 2
    top = (size - new_height) // 2
    canvas[top:top + new_height, left:left + new_width] = resized
    return canvas


def center_square_rgb(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape[:2]
    side = min(height, width)
    left = (width - side) // 2
    top = (height - side) // 2
    crop = image[top:top + side, left:left + side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def to_tensor(image: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


VIEW_SPECS = {
    "whole448": {"size": 448, "path_field": "path", "prepare": "letterbox"},
    "driver448": {"size": 448, "path_field": "path", "prepare": "square"},
    "face224": {"size": 224, "path_field": "face_path", "prepare": "resize"},
    "eye224": {"size": 224, "path_field": "eye_path", "prepare": "resize"},
    "mouth224": {"size": 224, "path_field": "mouth_path", "prepare": "resize"},
}


class ManifestImageDataset(Dataset):
    def __init__(self, rows: Sequence[dict], view: str) -> None:
        if view not in VIEW_SPECS:
            raise ValueError(f"unknown view: {view}")
        self.rows = list(rows)
        self.view = view
        self.spec = VIEW_SPECS[view]
        self.size = int(self.spec["size"])
        self.path_field = str(self.spec["path_field"])
        self.prepare = str(self.spec["prepare"])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        row = self.rows[index]
        path = PROJECT_ROOT / row[self.path_field]
        image = read_rgb(path)
        if self.prepare == "letterbox":
            image = letterbox_rgb(image, self.size)
        elif self.prepare == "square":
            image = center_square_rgb(image, self.size)
        else:
            image = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return to_tensor(image)


def feature_file(view: str) -> Path:
    return FEATURES_DIR / f"{view}_features.npy"


def indices_file(view: str) -> Path:
    return FEATURES_DIR / f"{view}_indices.npy"


def meta_file(view: str) -> Path:
    return FEATURES_DIR / f"{view}_meta.json"


def load_feature_meta(view: str) -> dict:
    path = meta_file(view)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def load_sparse_features(view: str) -> tuple[np.ndarray, np.ndarray]:
    features = np.load(feature_file(view))
    indices = np.load(indices_file(view))
    return features, indices


def load_dense_features(
    view: str,
    n_rows: int,
    output_dir: Path = FEATURES_DIR,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (features, has_row) aligned with the manifest row order."""
    feature_path = output_dir / f"{view}_features.npy"
    index_path = output_dir / f"{view}_indices.npy"
    if not feature_path.is_file() or not index_path.is_file():
        raise SystemExit(f"Missing cached features for {view} in {output_dir}")
    sparse = np.load(feature_path)
    indices = np.load(index_path)
    dimension = int(sparse.shape[1])
    dense = np.zeros((n_rows, dimension), dtype=np.float32)
    has_row = np.zeros(n_rows, dtype=bool)
    dense[indices] = sparse.astype(np.float32)
    has_row[indices] = True
    return dense, has_row


def predict_logits(model, features: np.ndarray, device: torch.device,
                   batch_size: int = 1024) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(features[start:start + batch_size]).to(device)
            outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 0), dtype=np.float32)


def target_matrix(rows: Sequence[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Return (targets, masks) for (drowsy, yawning, distracted)."""
    targets = np.zeros((len(rows), 3), dtype=np.float32)
    masks = np.zeros((len(rows), 3), dtype=np.float32)
    for index, row in enumerate(rows):
        targets[index] = [
            row["y_drowsy"], row["y_yawning"], row["y_distracted"],
        ]
        masks[index] = [
            row["m_drowsy"], row["m_yawning"], row["m_distracted"],
        ]
    return targets, masks
