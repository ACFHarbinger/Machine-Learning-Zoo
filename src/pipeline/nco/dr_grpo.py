"""DR-GRPO ("GRPO done right") for the NCO policies.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/dr_grpo.py``. Method: "Understanding R1-Zero-Like
Training: A Critical Perspective" (2025, arXiv:2503.20783).

Changes from the clipped-surrogate (PPO) step of :class:`~src.pipeline.nco.clipped_surrogate.ClippedSurrogateTrainer`:

* the advantage is the group-centred reward without standard-deviation scaling, ``A = R - mean(R)``, with the
  mini-batch as the group (the critic value is not used in the advantage; the critic is still trained, as upstream);
* the importance ratio has no sequence-length normalisation, ``exp(log p_new - log p_old)``.

Attributes:
    DRGRPO: The algorithm (registered as ``"dr_grpo"``).

Example:
    >>> algo = DRGRPO(env, policy, ppo_epochs=2, mini_batch_size=0.5)
    >>> metrics = algo.train_step(env.generator(batch_size=[64]))
"""

from __future__ import annotations

import torch

from .clipped_surrogate import ClippedSurrogateTrainer
from .registry import register_nco_algorithm


@register_nco_algorithm("dr_grpo")
class DRGRPO(ClippedSurrogateTrainer):
    """DR-GRPO: centred (unscaled) group advantages and an unnormalised importance ratio."""

    def calculate_advantages(self, rewards: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Centred advantage ``R - mean(R)`` (the mini-batch is the group).

        Args:
            rewards: Rewards ``[b]``.
            values: Critic values ``[b]`` (unused).

        Returns:
            Advantages ``[b]``.
        """
        return rewards - rewards.mean()

    def calculate_ratio(self, new_log_p: torch.Tensor, old_log_p: torch.Tensor) -> torch.Tensor:
        """Importance ratio without sequence-length normalisation.

        Args:
            new_log_p: Current log-likelihoods ``[b]``.
            old_log_p: Sampling log-likelihoods ``[b]``.

        Returns:
            Ratios ``[b]``.
        """
        return torch.exp(new_log_p - old_log_p.detach())


__all__ = ["DRGRPO"]
