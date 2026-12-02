"""Action selection from probabilities.

Adapted from WSmart-Route ``logic/src/models/subnets/decoders/common/selection.py``. Fix: upstream clamped
every probability to at least 1e-8 before sampling, so a masked action could still be drawn; the clamp now
applies to feasible actions only.

Mask convention: **True = feasible**.

Attributes:
    select_action: Greedy or sampled action from probabilities.
    select_action_log_prob: The same from log-probabilities.

Example:
    >>> select_action(torch.tensor([[0.2, 0.8]]), torch.tensor([[True, False]]))
    tensor([0])
"""

from __future__ import annotations

import torch

NUMERICAL_EPSILON = 1e-8


def select_action(
    probs: torch.Tensor,
    mask: torch.Tensor | None = None,
    strategy: str = "greedy",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Select an action per row.

    Args:
        probs: ``[B, N]``.
        mask: Feasible actions ``[B, N]``.
        strategy: ``"greedy"`` or anything else for sampling.
        generator: Torch generator for sampling.

    Returns:
        Long ``[B]``.
    """
    if mask is not None:
        probs = probs.masked_fill(~mask, 0.0)
        probs = probs / (probs.sum(dim=-1, keepdim=True) + NUMERICAL_EPSILON)
    if strategy == "greedy":
        return probs.argmax(dim=-1)
    probs = probs.clamp(min=NUMERICAL_EPSILON)
    if mask is not None:
        probs = probs.masked_fill(~mask, 0.0)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def select_action_log_prob(
    log_probs: torch.Tensor,
    mask: torch.Tensor | None = None,
    strategy: str = "greedy",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Select an action per row from log-probabilities.

    Args:
        log_probs: ``[B, N]``.
        mask: Feasible actions ``[B, N]``.
        strategy: ``"greedy"`` or sampling.
        generator: Torch generator for sampling.

    Returns:
        Long ``[B]``.
    """
    return select_action(log_probs.exp(), mask=mask, strategy=strategy, generator=generator)


__all__ = ["select_action", "select_action_log_prob"]
