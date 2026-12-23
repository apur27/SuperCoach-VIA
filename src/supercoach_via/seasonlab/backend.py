"""Pick the array library: CuPy on a CUDA GPU, NumPy on the CPU otherwise."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np


def get_array_module(*, prefer_gpu: bool = True) -> tuple[Any, str]:
    """Return ``(xp, name)``. ``xp`` is ``cupy`` when a CUDA device is usable, else ``numpy``."""
    if prefer_gpu:
        try:
            cp = importlib.import_module("cupy")
            if cp.cuda.runtime.getDeviceCount() > 0:
                return cp, "cupy-cuda"
        except Exception:  # noqa: BLE001, S110 - any CuPy/driver failure means "no GPU"
            pass
    return np, "numpy-cpu"


def to_numpy(arr: Any) -> np.ndarray:
    """Copy a CuPy array to the host; pass NumPy arrays through unchanged."""
    if isinstance(arr, np.ndarray):
        return arr
    get = getattr(arr, "get", None)
    return get() if callable(get) else np.asarray(arr)
