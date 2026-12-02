"""SAPO (soft adaptive policy optimisation) for the NCO policies.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/sapo.py``. Method: "Soft Adaptive Policy
Optimization" (2025, arXiv:2511.20347).

SAPO replaces the hard ratio clipping of the clipped-surrogate (PPO) step with a soft sigmoid gate whose
temperature depends on the sign of the advantage::

    tau = tau_pos if A > 0 else tau_neg
    f(r) = (4 / tau) * sigmoid(tau * (r - 1))
    loss_actor = -mean(f(r) * A)

Everything else (advantages, critic, epochs, mini-batches) is the step of
:class:`~src.pipeline.nco.clipped_surrogate.ClippedSurrogateTrainer`.

Attributes:
    SAPO: The algorithm (registered as ``"sapo"``).

Example:
    >>> algo = SAPO(env, policy, tau_pos=0.1, tau_neg=1.0)
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .clipped_surrogate import ClippedSurrogateTrainer
from .registry import register_nco_algorithm


@register_nco_algorithm("sapo")
class SAPO(ClippedSurrogateTrainer):
    """Soft-gated surrogate with sign-dependent temperatures.

    Attributes:
        tau_pos: Gate temperature for positive advantages.
        tau_neg: Gate temperature for non-positive advantages.
    """

    def __init__(self, env: Any, policy: nn.Module, tau_pos: float = 0.1, tau_neg: float = 1.0, **kwargs: Any) -> None:
        """Build the trainer.

        Args:
            env: Routing environment.
            policy: Policy.
            tau_pos: Temperature for positive advantages (default 0.1).
            tau_neg: Temperature for non-positive advantages (default 1.0).
            kwargs: :class:`ClippedSurrogateTrainer` arguments.
        """
        super().__init__(env, policy, **kwargs)
        self.tau_pos = tau_pos
        self.tau_neg = tau_neg

    def calculate_actor_loss(self, ratio: torch.Tensor, advantage: torch.Tensor) -> torch.Tensor:
        """Negative soft-gated objective ``-mean(f(r) * A)``.

        Args:
            ratio: Importance ratios ``[b]``.
            advantage: Advantages ``[b]``.

        Returns:
            Scalar loss.
        """
        tau = torch.where(
            advantage > 0,
            torch.full_like(advantage, self.tau_pos),
            torch.full_like(advantage, self.tau_neg),
        )
        f_ratio = (4.0 / tau) * torch.sigmoid(tau * (ratio - 1.0))
        return -(f_ratio * advantage).mean()


__all__ = ["SAPO"]
