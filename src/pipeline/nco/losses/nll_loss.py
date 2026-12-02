"""Negative log-likelihood loss for behaviour cloning.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/losses/nll_loss.py``.

Attributes:
    nll_loss: ``-log p(expert actions)``.

Example:
    >>> log_ll = policy(td, env, actions=expert_actions)["log_likelihood"]
    >>> loss = nll_loss(log_ll)
"""

from __future__ import annotations

from torch import Tensor

from ._reduce import reduce_loss


def nll_loss(log_likelihood: Tensor, reduction: str = "mean") -> Tensor:
    """Negative log-likelihood of the expert actions under the policy.

    Args:
        log_likelihood: Log-probabilities of the actions, ``[B]`` or ``[B, L]``.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Returns:
        The loss (per sample for ``"none"``).

    Raises:
        ConfigurationError: For an unknown reduction.
    """
    return reduce_loss(-log_likelihood, reduction, ("mean", "sum", "none"))


__all__ = ["nll_loss"]
