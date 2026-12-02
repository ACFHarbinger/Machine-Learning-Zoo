"""Objective arithmetic shared by the routing environments.

Adapted from WSmart-Route ``logic/src/envs/common/objectives.py``. Inputs must already use compatible units;
the functions keep tensor shapes, devices and gradients.

Attributes:
    profit_objective: Revenue of the collected quantity minus the travel cost.
    distance_objective: Negative travelled distance (the reward of a cost-minimisation problem).

Example:
    >>> import torch
    >>> distance_objective(torch.tensor([2.0]))
    tensor([-2.])
"""

from __future__ import annotations

from typing import Any


def profit_objective(
    collected: Any,
    distance: Any,
    overflows: Any = 0.0,
    revenue: Any = 1.0,
    cost: Any = 1.0,
) -> Any:
    """Return the net profit ``collected * revenue - distance * cost``.

    Args:
        collected: Collected quantity (scalar, array or tensor).
        distance: Travelled distance.
        overflows: Reported separately by callers; not penalised here.
        revenue: Revenue per collected unit.
        cost: Cost per distance unit.

    Returns:
        Net profit with the broadcast shape of the inputs.
    """
    return collected * revenue - distance * cost


def distance_objective(distance: Any, **kwargs: Any) -> Any:
    """Return the negative distance (rewards are maximised, distances minimised).

    Args:
        distance: Travelled distance.
        kwargs: Ignored (uniform objective signature).

    Returns:
        ``-distance``.
    """
    return -distance


__all__ = ["distance_objective", "profit_objective"]
