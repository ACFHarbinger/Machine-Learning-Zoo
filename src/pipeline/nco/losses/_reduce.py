"""Shared reduction helper of the imitation / distillation losses.

Attributes:
    reduce_loss: Apply a ``reduction`` name to per-sample losses.
"""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor

from ....exceptions import ConfigurationError


def reduce_loss(values: Tensor, reduction: str, allowed: Sequence[str]) -> Tensor:
    """Reduce per-sample losses.

    Args:
        values: Per-sample losses (first dimension = batch).
        reduction: ``"mean"``, ``"sum"``, ``"batchmean"`` (sum / batch size) or ``"none"``.
        allowed: Reductions the calling loss accepts.

    Returns:
        The reduced loss (``values`` itself for ``"none"``).

    Raises:
        ConfigurationError: For a reduction outside ``allowed``.
    """
    if reduction not in allowed:
        raise ConfigurationError(f"Invalid reduction: {reduction!r}. Use one of {list(allowed)}.")
    if reduction == "mean":
        return values.mean()
    if reduction == "sum":
        return values.sum()
    if reduction == "batchmean":
        return values.sum() / values.size(0)
    return values


__all__ = ["reduce_loss"]
