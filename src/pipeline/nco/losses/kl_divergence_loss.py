"""KL divergence losses for policy distillation.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/losses/kl_divergence_loss.py``.

Attributes:
    kl_divergence_loss: Forward KL, ``KL(target || policy)`` (mean-seeking).
    reverse_kl_divergence_loss: Reverse KL, ``KL(policy || target)`` (mode-seeking).

Example:
    >>> kl = kl_divergence_loss(policy_logits.log_softmax(-1), expert_logits.log_softmax(-1))
"""

from __future__ import annotations

from torch import Tensor

from ._reduce import reduce_loss

_REDUCTIONS = ("mean", "sum", "batchmean", "none")


def kl_divergence_loss(log_probs: Tensor, target_log_probs: Tensor, reduction: str = "mean") -> Tensor:
    """``KL(target || policy) = sum(target * (log target - log policy))`` over the last dimension.

    Args:
        log_probs: Policy log-probabilities ``[B, A]``.
        target_log_probs: Target log-probabilities ``[B, A]``.
        reduction: ``"mean"``, ``"sum"``, ``"batchmean"`` or ``"none"``.

    Returns:
        The loss (per sample for ``"none"``).

    Raises:
        ConfigurationError: For an unknown reduction.
    """
    target_probs = target_log_probs.exp()
    kl = (target_probs * (target_log_probs - log_probs)).sum(dim=-1)
    return reduce_loss(kl, reduction, _REDUCTIONS)


def reverse_kl_divergence_loss(log_probs: Tensor, target_log_probs: Tensor, reduction: str = "mean") -> Tensor:
    """``KL(policy || target) = sum(policy * (log policy - log target))`` over the last dimension.

    Args:
        log_probs: Policy log-probabilities ``[B, A]``.
        target_log_probs: Target log-probabilities ``[B, A]``.
        reduction: ``"mean"``, ``"sum"``, ``"batchmean"`` or ``"none"``.

    Returns:
        The loss (per sample for ``"none"``).

    Raises:
        ConfigurationError: For an unknown reduction.
    """
    probs = log_probs.exp()
    kl = (probs * (log_probs - target_log_probs)).sum(dim=-1)
    return reduce_loss(kl, reduction, _REDUCTIONS)


__all__ = ["kl_divergence_loss", "reverse_kl_divergence_loss"]
