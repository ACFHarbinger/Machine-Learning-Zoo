"""Jensen-Shannon divergence loss for policy distillation.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/losses/js_divergence_loss.py``.

Attributes:
    js_divergence_loss: ``JS(P || Q) = 0.5 KL(P || M) + 0.5 KL(Q || M)`` with ``M = (P + Q) / 2``.

Example:
    >>> js = js_divergence_loss(policy_logits.log_softmax(-1), expert_logits.log_softmax(-1))
"""

from __future__ import annotations

from torch import Tensor

from ._reduce import reduce_loss


def js_divergence_loss(log_probs: Tensor, target_log_probs: Tensor, reduction: str = "mean") -> Tensor:
    """Jensen-Shannon divergence over the last dimension (symmetric, always finite).

    Args:
        log_probs: Policy log-probabilities ``[B, A]``.
        target_log_probs: Target log-probabilities ``[B, A]``.
        reduction: ``"mean"``, ``"sum"``, ``"batchmean"`` or ``"none"``.

    Returns:
        The loss (per sample for ``"none"``).

    Raises:
        ConfigurationError: For an unknown reduction.
    """
    p = log_probs.exp()
    q = target_log_probs.exp()
    log_m = (0.5 * (p + q)).log()
    kl_p_m = (p * (log_probs - log_m)).sum(dim=-1)
    kl_q_m = (q * (target_log_probs - log_m)).sum(dim=-1)
    return reduce_loss(0.5 * (kl_p_m + kl_q_m), reduction, ("mean", "sum", "batchmean", "none"))


__all__ = ["js_divergence_loss"]
