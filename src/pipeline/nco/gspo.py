"""GSPO (group sequence policy optimisation) for the NCO policies.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/gspo.py``. Method: "Group Sequence Policy
Optimization" (2025, arXiv:2507.18071).

Changes from the clipped-surrogate (PPO) step of :class:`~src.pipeline.nco.clipped_surrogate.ClippedSurrogateTrainer`:

* sequence-level importance ratio ``r = exp((log p_new - log p_old) / L)``, where ``L`` is the number of
  non-depot actions of the sampled solution (at least 1), computed once from the rollout as upstream
  (``use_sequence_normalization=False`` gives the PPO ratio, for ablations);
* group-normalised advantage ``(A - mean(A)) / (std(A) + 1e-8)`` with ``A = R - V`` over the mini-batch (the same
  formula as the PPO step, kept as an explicit override as upstream).

The diagnostics add ``avg_seq_length`` of the last mini-batch.

Inherited from upstream (kept on purpose): ``L`` counts ``actions != 0``, i.e. it treats node 0 as the depot. On
depot-less envs such as TSP, where node 0 is an ordinary city, the visit to node 0 is not counted, so ``L`` is one
less than the tour length there.

Attributes:
    GSPO: The algorithm (registered as ``"gspo"``).

Example:
    >>> algo = GSPO(env, policy, use_sequence_normalization=True)
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn

from .clipped_surrogate import ClippedSurrogateTrainer
from .registry import register_nco_algorithm


@register_nco_algorithm("gspo")
class GSPO(ClippedSurrogateTrainer):
    """Clipped surrogate with a sequence-length-normalised importance ratio.

    Attributes:
        use_sequence_normalization: Divide the log-ratio by the sequence length.
    """

    def __init__(self, env: Any, policy: nn.Module, use_sequence_normalization: bool = True, **kwargs: Any) -> None:
        """Build the trainer.

        Args:
            env: Routing environment.
            policy: Policy.
            use_sequence_normalization: Normalise the importance ratio by the sequence length.
            kwargs: :class:`ClippedSurrogateTrainer` arguments.
        """
        super().__init__(env, policy, **kwargs)
        self.use_sequence_normalization = use_sequence_normalization

    def rollout_extras(self, old_out: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Sequence lengths of the sampled solutions: non-depot actions, at least 1.

        Args:
            old_out: Policy output of the sampling rollout.

        Returns:
            ``{"seq_lengths": [B]}``.
        """
        actions = cast(torch.Tensor, old_out["actions"])
        log_p = cast(torch.Tensor, old_out["log_likelihood"])
        if actions.dim() == 2:
            seq_lengths = torch.clamp((actions != 0).sum(dim=1).float(), min=1.0)
        else:
            seq_lengths = torch.ones(log_p.size(0), device=log_p.device)
        return {"seq_lengths": seq_lengths}

    def calculate_ratio_gspo(
        self, new_log_p: torch.Tensor, old_log_p: torch.Tensor, seq_lengths: torch.Tensor
    ) -> torch.Tensor:
        """Sequence-level importance ratio ``exp((log p_new - log p_old) / L)``.

        Args:
            new_log_p: Current log-likelihoods ``[b]``.
            old_log_p: Sampling log-likelihoods ``[b]``.
            seq_lengths: Sequence lengths ``[b]``.

        Returns:
            Ratios ``[b]``.
        """
        if self.use_sequence_normalization:
            return torch.exp((new_log_p - old_log_p.detach()) / seq_lengths)
        return torch.exp(new_log_p - old_log_p.detach())

    def mini_batch_ratio(
        self, new_log_p: torch.Tensor, old_log_p: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """GSPO ratio of a mini-batch.

        Args:
            new_log_p: Current log-likelihoods ``[b]``.
            old_log_p: Sampling log-likelihoods ``[b]``.
            extras: ``{"seq_lengths": [b]}``.

        Returns:
            Ratios ``[b]``.
        """
        return self.calculate_ratio_gspo(new_log_p, old_log_p, extras["seq_lengths"])

    def calculate_advantages(self, rewards: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Group-normalised advantage of ``R - V`` (the mini-batch is the group).

        Args:
            rewards: Rewards ``[b]``.
            values: Critic values ``[b]``.

        Returns:
            Advantages ``[b]``.
        """
        advantage = rewards - values.detach()
        if advantage.size(0) > 1:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        return advantage

    def mini_batch_metrics(self, extras: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Mean sequence length of the last mini-batch.

        Args:
            extras: ``{"seq_lengths": [b]}``.

        Returns:
            ``{"avg_seq_length": scalar}``.
        """
        return {"avg_seq_length": extras["seq_lengths"].mean()}


__all__ = ["GSPO"]
