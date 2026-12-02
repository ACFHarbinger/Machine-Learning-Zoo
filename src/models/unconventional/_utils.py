"""Shared helpers for the unconventional learners (random-state handling, input conversion and checks)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ...exceptions import DataError

SeedLike = int | np.random.Generator | None
"""An integer seed, an existing ``np.random.Generator`` or ``None`` (fresh OS entropy)."""


def as_generator(seed: SeedLike) -> np.random.Generator:
    """Return a ``np.random.Generator`` without touching numpy's global RNG.

    Args:
        seed: An integer seed, an existing generator (returned as is, so its state is shared) or ``None``.

    Returns:
        A ``np.random.Generator``.
    """
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def child_generator(rng: np.random.Generator) -> np.random.Generator:
    """Derive an independent generator from ``rng`` (deterministic given the parent state).

    Args:
        rng: The parent generator; it is advanced by one draw.

    Returns:
        A new, independently seeded generator.
    """
    return np.random.default_rng(int(rng.integers(0, 2**63 - 1)))


def to_numpy(x: Any) -> np.ndarray:
    """Convert array-likes and torch tensors (any device, with or without grad) to a numpy array.

    Args:
        x: A numpy array, torch tensor, list or scalar.

    Returns:
        A numpy array (no copy when ``x`` already is one).
    """
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def check_2d(X: np.ndarray, name: str = "X") -> np.ndarray:
    """Convert ``X`` to a 2-D float array and validate it.

    Args:
        X: Array-like of shape ``(n_samples, n_features)``.
        name: Name used in error messages.

    Returns:
        ``X`` as a 2-D ``float64`` array.

    Raises:
        DataError: If ``X`` is not 2-D, is empty or contains non-finite values.
    """
    arr = to_numpy(X).astype(np.float64, copy=False)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise DataError(f"{name} must be a non-empty 2-D array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise DataError(f"{name} contains NaN or inf values.")
    return arr
