"""Optimizer and learning-rate scheduler construction for the NCO algorithms.

Adapted from WSmart-Route ``logic/src/pipeline/learning/common/base/optimization.py`` (``OptimizationMixin``),
as functions over a parameter list instead of a Lightning mixin.

Attributes:
    build_optimizer: ``adam`` / ``adamw`` / ``rmsprop``.
    build_lr_scheduler: ``cosine`` / ``step`` / ``lambda`` / ``exp`` / ``plateau`` (or None).

Example:
    >>> opt = build_optimizer(policy.parameters(), "adam", {"lr": 1e-4})
    >>> sched = build_lr_scheduler(opt, "exp", {"gamma": 0.99})
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from ...exceptions import ConfigurationError

_OPTIMIZERS: dict[str, type[torch.optim.Optimizer]] = {
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "rmsprop": torch.optim.RMSprop,
}


def build_optimizer(
    params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
    name: str = "adam",
    kwargs: dict[str, Any] | None = None,
) -> torch.optim.Optimizer:
    """Build an optimizer.

    Args:
        params: Parameters or parameter groups.
        name: ``adam``, ``adamw`` or ``rmsprop``.
        kwargs: Optimizer arguments (default ``{"lr": 1e-4}``, the upstream default).

    Returns:
        The optimizer.

    Raises:
        ConfigurationError: For an unknown name.
    """
    key = name.lower()
    if key not in _OPTIMIZERS:
        raise ConfigurationError(f"Unknown optimizer: {name}. Available: {sorted(_OPTIMIZERS)}")
    return _OPTIMIZERS[key](params, **(kwargs if kwargs is not None else {"lr": 1e-4}))


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer, name: str | None = None, kwargs: dict[str, Any] | None = None
) -> Any:
    """Build a learning-rate scheduler.

    Args:
        optimizer: Optimizer.
        name: ``cosine``, ``step``, ``lambda`` (``gamma ** epoch``), ``exp``, ``plateau`` or None.
        kwargs: Scheduler arguments. ``plateau`` defaults to ``mode="max"`` (rewards are maximised) and drops a
            ``monitor`` entry.

    Returns:
        The scheduler, or None.

    Raises:
        ConfigurationError: For an unknown name.
    """
    if name is None:
        return None
    kwargs = dict(kwargs or {})
    key = name.lower()
    if key == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **kwargs)
    if key == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, **kwargs)
    if key == "lambda":
        gamma = kwargs.get("gamma", 1.0)
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: gamma**epoch)
    if key == "exp":
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=kwargs.get("gamma", 0.99))
    if key == "plateau":
        monitor = kwargs.pop("monitor", "val/reward")
        if "reward" in monitor:
            kwargs.setdefault("mode", "max")
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **kwargs)
    raise ConfigurationError(f"Unknown scheduler: {name}")


__all__ = ["build_lr_scheduler", "build_optimizer"]
