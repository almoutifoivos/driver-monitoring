"""Landmark-derived auxiliary inputs for the V2 eye-state head.

The frozen eye-crop features fail on closed eyes with a tilted head (e.g. the
gF_23 test driver in the inner-diagnostic fold).  Adding the canonical EAR/MAR
values computed from the same landmarks used to build the eye crop fixes that
failure while keeping a single linear eye-state head.

The five auxiliary columns are:
    ear, ear_valid, min(ear, 0.35), mar, mar_valid
Standardization statistics are fitted on each fold's training rows only and
stored inside the ``eye_state.pt`` checkpoint.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

AUX_NAMES = ("ear", "ear_valid", "ear_clip035", "mar", "mar_valid")


def raw_aux_vector(ear: Optional[float], mar: Optional[float]) -> np.ndarray:
    ear_value = float(ear) if ear is not None and np.isfinite(ear) else np.nan
    mar_value = float(mar) if mar is not None and np.isfinite(mar) else np.nan
    ear_valid = 1.0 if np.isfinite(ear_value) else 0.0
    mar_valid = 1.0 if np.isfinite(mar_value) else 0.0
    ear_clip = min(ear_value, 0.35) if np.isfinite(ear_value) else np.nan
    return np.asarray([ear_value, ear_valid, ear_clip, mar_value, mar_valid],
                      dtype=np.float32)


def raw_aux_matrix(rows: Sequence[dict]) -> np.ndarray:
    return np.stack([
        raw_aux_vector(row.get("ear", np.nan), row.get("mar", np.nan))
        for row in rows
    ], axis=0).astype(np.float32)


def fit_normalizer(aux: np.ndarray, train_indices: Sequence[int]) -> dict:
    indices = np.asarray(train_indices, dtype=np.int64)
    medians: list[float] = []
    means: list[float] = []
    stds: list[float] = []
    for column in range(aux.shape[1]):
        values = aux[indices, column]
        finite = np.isfinite(values)
        median = float(np.median(values[finite])) if finite.any() else 0.0
        filled = np.where(np.isfinite(aux[:, column]), aux[:, column], median)
        medians.append(median)
        means.append(float(filled[indices].mean()))
        stds.append(float(filled[indices].std()) + 1e-6)
    return {
        "aux_names": list(AUX_NAMES),
        "aux_medians": medians,
        "aux_mean": means,
        "aux_std": stds,
    }


def meta_from_checkpoint(checkpoint: dict) -> Optional[dict]:
    if not checkpoint.get("aux_names"):
        return None
    return {
        "aux_names": list(checkpoint["aux_names"]),
        "aux_medians": [float(value) for value in checkpoint["aux_medians"]],
        "aux_mean": [float(value) for value in checkpoint["aux_mean"]],
        "aux_std": [float(value) for value in checkpoint["aux_std"]],
    }


def normalize_aux(aux: np.ndarray, meta: dict) -> np.ndarray:
    output = np.asarray(aux, dtype=np.float32).copy()
    medians = np.asarray(meta["aux_medians"], dtype=np.float32)
    mean = np.asarray(meta["aux_mean"], dtype=np.float32)
    std = np.asarray(meta["aux_std"], dtype=np.float32)
    for column in range(output.shape[-1]):
        values = output[..., column]
        bad = ~np.isfinite(values)
        if bad.any():
            values[bad] = medians[column]
            output[..., column] = values
    return ((output - mean) / std).astype(np.float32)


def augment_eye_features(rows: Sequence[dict], eye_features: np.ndarray,
                         meta: Optional[dict]) -> np.ndarray:
    base = np.asarray(eye_features, dtype=np.float32)
    if meta is None:
        return base
    normalized = normalize_aux(raw_aux_matrix(rows), meta)
    return np.concatenate([base, normalized], axis=1).astype(np.float32)


def augment_eye_features_for_indices(rows: Sequence[dict], eye_features: np.ndarray,
                                     indices: Sequence[int],
                                     meta: Optional[dict]) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64)
    base = np.asarray(eye_features, dtype=np.float32)[idx]
    if meta is None:
        return base
    normalized = normalize_aux(raw_aux_matrix([rows[i] for i in idx]), meta)
    return np.concatenate([base, normalized], axis=1).astype(np.float32)


def normalized_aux_from_landmarks(ear: Optional[float], mar: Optional[float],
                                  meta: Optional[dict]) -> Optional[np.ndarray]:
    if meta is None:
        return None
    raw = raw_aux_vector(ear, mar).reshape(1, -1)
    return normalize_aux(raw, meta)
