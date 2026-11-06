"""Small shared helpers (device selection, seeding, formatting)."""

from __future__ import annotations

import random
import time

import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Make training runs as reproducible as possible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # cuDNN is only relevant on NVIDIA GPUs but harmless elsewhere.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(preferred: str = "auto") -> torch.device:
    """Pick the best available device.

    ``preferred`` can be ``auto``, ``cpu``, ``cuda``, ``cuda:1``, ``mps``...
    Note: AMD GPUs on Windows have no CUDA/ROCm support in PyTorch, so they
    fall back to CPU automatically.
    """
    if preferred and preferred != "auto":
        return torch.device(preferred)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"CUDA ({torch.cuda.get_device_name(device)})"
    if device.type == "mps":
        return "Apple Metal (MPS)"
    return "CPU"


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


class Timer:
    """Tiny context manager for timing blocks."""

    def __init__(self) -> None:
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info) -> None:
        self.elapsed = time.perf_counter() - self._start
