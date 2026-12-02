"""MDAM training: REINFORCE over every decoder path plus a KL diversity bonus.

Adapted from WSmart-Route ``logic/src/models/core/mdam/model.py`` (``MDAM.calculate_loss``,
``mdam_rollout``). Paper: "Multi-Decoder Attention Model with Embedding Glimpse for Solving Vehicle Routing
Problems" (AAAI 2021, arXiv:2012.10638).

Per batch: the policy samples one solution per path (rows ``B * P``); the rewards and log-likelihoods are reshaped
to ``[B, P]``; the baseline (default ``rollout``) gives one value per instance, broadcast over the paths; then::

    loss = -mean((R - b) * log p) - kl_weight * KL + critic terms of REINFORCE

where ``KL`` is the mean pairwise KL divergence between the paths' first-step distributions (the policy output's
``kl_divergence``). With ``num_starts=1`` the MDAM policy returns the best path of each instance, so the rollout
baseline's greedy evaluation is the maximum reward over the paths, which is upstream's ``mdam_rollout`` patch.

Difference from upstream: upstream read the KL term from the policy output's ``entropy`` key, which the MDAM
policy never set, so the diversity bonus was always 0; here it reads ``kl_divergence``.

Attributes:
    MDAM: The algorithm (registered as ``"mdam"``).

Example:
    >>> algo = MDAM(env, MDAMPolicy(env_name="cvrp", num_paths=5), baseline="rollout", kl_weight=0.01)
    >>> metrics = algo.train_step(env.generator(batch_size=[64]))
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ...exceptions import ConfigurationError
from .baselines import Baseline
from .registry import register_nco_algorithm
from .reinforce import REINFORCE


@register_nco_algorithm("mdam")
class MDAM(REINFORCE):
    """REINFORCE for the MDAM policy (one sampled solution per decoder path).

    Attributes:
        kl_weight: Weight of the KL diversity bonus.
        num_paths: Decoder paths of the policy.
    """

    def __init__(
        self,
        env: Any,
        policy: nn.Module,
        baseline: str | Baseline = "rollout",
        kl_weight: float = 0.01,
        **kwargs: Any,
    ) -> None:
        """Build the algorithm.

        Args:
            env: Routing environment.
            policy: An MDAM policy (needs ``num_paths``).
            baseline: Baseline name or object (upstream default ``"rollout"``).
            kl_weight: KL bonus weight (upstream default 0.01).
            kwargs: :class:`REINFORCE` options (``optimizer_kwargs``, ``max_grad_norm``, ``seed``, ...).

        Raises:
            ConfigurationError: If the policy has no ``num_paths``.
        """
        num_paths = getattr(policy, "num_paths", None)
        if num_paths is None:
            raise ConfigurationError("MDAM training needs a policy with num_paths (an MDAMPolicy)")
        kwargs.setdefault("num_starts", int(num_paths))
        super().__init__(env, policy, baseline=baseline, **kwargs)
        self.kl_weight = kl_weight
        self.num_paths = int(num_paths)

    def rollout(self, td: TensorDictBase, phase: str = "train") -> dict[str, Any]:
        """Sample every path in training; best path per instance otherwise.

        Args:
            td: Reset state ``[B]``.
            phase: ``"train"``, ``"val"`` or ``"test"``.

        Returns:
            Policy output plus ``num_starts`` (``P`` in training, 1 otherwise).
        """
        if phase != "train":
            return super().rollout(td, phase)
        out = dict(self.policy(td, self.env, strategy=self.train_strategy, num_starts=self.num_paths))
        out["num_starts"] = self.num_paths
        return out

    def calculate_loss(
        self,
        td: TensorDictBase,
        out: dict[str, Any],
        env: Any = None,
        baseline_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """REINFORCE loss minus the weighted KL diversity term.

        Args:
            td: Reset state ``[B]``.
            out: Output of :meth:`rollout`.
            env: Environment.
            baseline_val: Precomputed baseline values.

        Returns:
            ``(loss, metrics)``; metrics add ``kl_divergence``.
        """
        loss, metrics = super().calculate_loss(td, out, env, baseline_val)
        kl = out.get("kl_divergence")
        if kl is not None:
            kl = cast(torch.Tensor, kl)
            loss = loss - self.kl_weight * kl
            metrics["kl_divergence"] = kl.detach()
        return loss, metrics


__all__ = ["MDAM"]
