"""Weighted negative log-likelihood loss for advantage-weighted imitation.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/losses/weighted_nll_loss.py``.

Attributes:
    weighted_nll_loss: ``-w * log p(expert actions)``.

Example:
    >>> loss = weighted_nll_loss(log_ll, expert_reward - agent_reward)
"""

from __future__ import annotations

from torch import Tensor

from ._reduce import reduce_loss


def weighted_nll_loss(
    log_likelihood: Tensor,
    weights: Tensor,
    reduction: str = "mean",
    normalize_weights: bool = False,
) -> Tensor:
    """Per-sample weighted negative log-likelihood.

    The weights (e.g. ``expert_reward - agent_reward``) focus the loss on the instances where the expert is much
    better than the policy.

    Args:
        log_likelihood: Log-probabilities of the actions ``[B]``.
        weights: Per-sample weights ``[B]``.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.
        normalize_weights: Divide the weights by the absolute value of their mean.

    Returns:
        The loss (per sample for ``"none"``).

    Raises:
        ConfigurationError: For an unknown reduction.
    """
    if normalize_weights and weights.numel() > 1:
        weights = weights / (weights.mean().abs() + 1e-8)
    return reduce_loss(-log_likelihood * weights, reduction, ("mean", "sum", "none"))


__all__ = ["weighted_nll_loss"]
