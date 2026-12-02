"""GDPO (group reward-decoupled normalisation policy optimisation) for the NCO policies.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/gdpo.py``. GDPO is a REINFORCE variant for several
reward components: each component is standardised over the batch on its own, before the weighted sum, so a
component with a large scale cannot swamp the others::

    Z_k = (R_k - mean(R_k)) / (std(R_k) + 1e-8)          # per objective k, over the batch (the group)
    Z_k = Z_k * condition                                # optional gate, e.g. feasibility (1 = optimise)
    A = sum_k w_k * Z_k                                  # re-standardised when renormalize is on
    loss = -mean(A.detach() * log p(actions)) - entropy_weight * mean(entropy)

Interface changes:

* An objective (or the condition) is looked up in the policy output, then in the final state ``out["td"]`` (the
  policies of :mod:`src.models.nco` return it and do not modify the reset state, which upstream read instead),
  then in the reset state. A missing objective counts as zeros, as upstream, and is reported once with a warning.
  A missing condition disables the gate, as upstream; a condition whose shape differs from the reward raises
  :class:`~src.exceptions.TrainingError` (upstream failed in ``expand_as``).
* The parent baseline defaults to ``"none"``: the GDPO loss does not use a baseline.
* ``"reward"`` is a valid objective key, and every numeric state key works (e.g. ``"tour_length"`` with a negative
  weight).
* Multistart rollouts (``num_starts > 1``) are treated as one group of ``B * S`` solutions, as the batch is upstream.

Attributes:
    GDPO: The algorithm (registered as ``"gdpo"``).

Example:
    >>> algo = GDPO(env, policy, gdpo_objective_keys=["current_total_prize", "tour_length"],
    ...             gdpo_objective_weights=[1.0, -0.5])
"""

from __future__ import annotations

import logging
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ...exceptions import ConfigurationError, TrainingError
from .registry import register_nco_algorithm
from .reinforce import REINFORCE

logger = logging.getLogger(__name__)


def _lookup(key: str, out: dict[str, Any], td: TensorDictBase) -> torch.Tensor | None:
    """Find ``key`` in the policy output, its final state, or the reset state.

    Args:
        key: Key to look up.
        out: Policy output.
        td: Reset state.

    Returns:
        The tensor (flattened to ``[B']`` when it has a trailing singleton dimension) or None.
    """
    final = out.get("td")
    for source in (out, final, td):
        if source is None:
            continue
        if isinstance(source, dict):
            value = source.get(key)
        else:
            value = cast(TensorDictBase, source).get(key, None)
        if isinstance(value, torch.Tensor):
            return value.reshape(value.size(0), -1).squeeze(-1) if value.dim() > 1 and value.size(-1) == 1 else value
    return None


@register_nco_algorithm("gdpo")
class GDPO(REINFORCE):
    """REINFORCE on per-objective standardised, weighted rewards.

    Attributes:
        objective_keys: Reward-component keys.
        objective_weights: Weight of each component.
        conditional_key: Optional gate key (1 = optimise the sample).
        renormalize_aggregated: Re-standardise the aggregated advantage.
        weights_tensor: ``objective_weights`` as a float tensor.
    """

    def __init__(
        self,
        env: Any,
        policy: nn.Module,
        gdpo_objective_keys: list[str],
        gdpo_objective_weights: list[float] | None = None,
        gdpo_conditional_key: str | None = None,
        gdpo_renormalize: bool = True,
        **kwargs: Any,
    ) -> None:
        """Build the trainer.

        Args:
            env: Routing environment.
            policy: Policy.
            gdpo_objective_keys: Reward-component keys (policy output or state keys).
            gdpo_objective_weights: Weights matching the keys (default: all 1).
            gdpo_conditional_key: Optional gate key; samples whose gate is 0 get a zero advantage.
            gdpo_renormalize: Re-standardise the weighted sum.
            kwargs: :class:`REINFORCE` arguments (``baseline`` defaults to ``"none"``).

        Raises:
            ConfigurationError: Without objectives, or when the weights do not match the keys.
        """
        if not gdpo_objective_keys:
            raise ConfigurationError("GDPO needs at least one objective key")
        weights = (
            list(gdpo_objective_weights) if gdpo_objective_weights is not None else [1.0] * len(gdpo_objective_keys)
        )
        if len(weights) != len(gdpo_objective_keys):
            raise ConfigurationError(f"Weights length {len(weights)} != Objectives length {len(gdpo_objective_keys)}")
        kwargs.setdefault("baseline", "none")
        super().__init__(env, policy, **kwargs)
        self.objective_keys = list(gdpo_objective_keys)
        self.objective_weights = weights
        self.conditional_key = gdpo_conditional_key
        self.renormalize_aggregated = gdpo_renormalize
        self.weights_tensor = torch.tensor(weights, dtype=torch.float32, device=self.device)
        self._warned: set[str] = set()

    def _component(self, key: str, out: dict[str, Any], td: TensorDictBase, like: torch.Tensor) -> torch.Tensor:
        """One reward component (zeros, with a one-time warning, when missing).

        Args:
            key: Component key.
            out: Policy output.
            td: Reset state.
            like: Reward tensor (shape and device of the result).

        Returns:
            ``[B']`` float tensor.
        """
        value = _lookup(key, out, td)
        if value is None or value.shape != like.shape:
            if key not in self._warned:
                self._warned.add(key)
                logger.warning("GDPO: objective %r not found with the reward's shape; using zeros", key)
            return torch.zeros_like(like)
        return value.to(like.dtype)

    def calculate_loss(
        self,
        td: TensorDictBase,
        out: dict[str, Any],
        env: Any = None,
        baseline_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """GDPO loss of a decoded batch.

        Args:
            td: Reset state ``[B]``.
            out: Output of :meth:`rollout`.
            env: Unused.
            baseline_val: Unused.

        Returns:
            ``(loss, metrics)`` with ``policy_loss``, ``advantage``, ``reward``, ``log_likelihood``, per objective
            ``<key>_raw_mean`` and ``<key>_norm_std``, and ``entropy`` when weighted.
        """
        reward = cast(torch.Tensor, out["reward"])
        log_likelihood = cast(torch.Tensor, out["log_likelihood"])
        raw_rewards = torch.stack([self._component(k, out, td, reward) for k in self.objective_keys], dim=1)
        means = raw_rewards.mean(dim=0, keepdim=True)
        stds = raw_rewards.std(dim=0, keepdim=True)
        normalized = (raw_rewards - means) / (stds + 1e-8)
        if self.conditional_key is not None:
            condition = _lookup(self.conditional_key, out, td)
            if condition is None:
                condition = torch.ones_like(reward, dtype=torch.bool)
            elif condition.shape != reward.shape:
                raise TrainingError(
                    f"GDPO conditional key {self.conditional_key!r} has shape {tuple(condition.shape)}, "
                    f"expected the reward shape {tuple(reward.shape)}"
                )
            normalized = normalized * condition.unsqueeze(-1).expand_as(normalized).float()
        aggregated = (normalized * self.weights_tensor.to(normalized.device)).sum(dim=1)
        if self.renormalize_aggregated:
            aggregated = (aggregated - aggregated.mean()) / (aggregated.std() + 1e-8)
        policy_loss = -(aggregated.detach() * log_likelihood).mean()
        loss = policy_loss
        metrics: dict[str, torch.Tensor] = {
            "policy_loss": policy_loss.detach(),
            "advantage": aggregated.mean().detach(),
            "reward": reward.mean().detach(),
            "log_likelihood": log_likelihood.mean().detach(),
        }
        if self.entropy_weight > 0 and "entropy" in out:
            entropy = cast(torch.Tensor, out["entropy"]).mean()
            loss = loss - self.entropy_weight * entropy
            metrics["entropy"] = entropy.detach()
        for i, key in enumerate(self.objective_keys):
            metrics[f"{key}_raw_mean"] = raw_rewards[:, i].mean().detach()
            metrics[f"{key}_norm_std"] = normalized[:, i].std().detach()
        return loss, metrics


__all__ = ["GDPO"]
