"""Shared input checks for the native helper algorithms (clustering, factorisation, manifolds)."""

from __future__ import annotations

from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray

from ...exceptions import ConfigurationError, DataError

T = TypeVar("T")


def as_float_matrix(X: Any, name: str = "X", min_samples: int = 1) -> NDArray[np.float64]:
    """Convert ``X`` to a finite 2-D float64 array.

    Args:
        X: Array-like of shape ``(n_samples, n_features)``. Torch tensors are accepted through ``np.asarray``.
        name: Name used in error messages.
        min_samples: Minimum number of rows required.

    Returns:
        A C-contiguous float64 copy (or view) of ``X``.

    Raises:
        DataError: If ``X`` is not 2-D, has too few rows or contains NaN/inf.
    """
    arr = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    if arr.ndim != 2:
        raise DataError(f"{name} must be a 2-D array of shape (n_samples, n_features); got shape {arr.shape}.")
    if arr.shape[0] < min_samples:
        raise DataError(f"{name} needs at least {min_samples} samples; got {arr.shape[0]}.")
    if not np.all(np.isfinite(arr)):
        raise DataError(f"{name} contains NaN or infinite values.")
    return arr


def check_n_features(X: NDArray[np.float64], expected: int, name: str = "X") -> None:
    """Check that ``X`` has the number of columns seen during ``fit``.

    Args:
        X: Input matrix.
        expected: Number of features seen during fitting.
        name: Name used in error messages.

    Raises:
        DataError: If the column count differs.
    """
    if X.shape[1] != expected:
        raise DataError(f"{name} has {X.shape[1]} features, but the model was fitted with {expected}.")


def require_fitted(value: T | None, estimator: str) -> T:
    """Return a fitted attribute, raising if it is still ``None``.

    Args:
        value: The fitted attribute to check.
        estimator: Estimator name used in the error message.

    Returns:
        ``value``, narrowed to its non-``None`` type.

    Raises:
        DataError: If ``value`` is ``None``.
    """
    if value is None:
        raise DataError(f"{estimator} is not fitted yet; call fit() first.")
    return value


def check_positive(value: float, name: str, allow_zero: bool = False) -> None:
    """Validate a positive (or non-negative) hyperparameter.

    Args:
        value: Value to check.
        name: Parameter name used in the error message.
        allow_zero: Accept ``0`` as valid.

    Raises:
        ConfigurationError: If the value is out of range.
    """
    ok = value >= 0 if allow_zero else value > 0
    if not ok or not np.isfinite(value):
        bound = ">= 0" if allow_zero else "> 0"
        raise ConfigurationError(f"{name} must be {bound}; got {value}.")
