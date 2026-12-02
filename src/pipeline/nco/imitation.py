"""Imitation learning (behaviour cloning of an expert solver) for the NCO policies.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/imitation.py``. The policy is trained to reproduce an
expert's solutions: the expert solves each batch, and the loss is computed on the policy's teacher-forced
log-likelihood of the expert's actions::

    expert = expert_policy(td, env)                       # no gradient
    log p = policy(td, env, actions=expert["actions"])["log_likelihood"]
    loss = nll(log p)                                     # or weighted_nll (weights = expert reward), kl/js

As upstream, the policy's own sampled rollout still runs each step (it is reported as ``reward``; its graph is
detached before the teacher-forced pass).

Interface changes:

* The expert is any callable ``expert(td, env) -> {"actions": [B, L], "reward": [B], ...}`` passed as
  ``expert_policy`` (e.g. a nearest-neighbour :class:`~src.models.nco.common.AutoregressivePolicy` without
  parameters, or a wrapped classical solver). Upstream built it from a simulator policy config with a factory of
  its classical solvers, which this zoo does not have.
* Not ported (waste-collection time training): ``fill_from``, ``expert_cache`` (``CachedExpert``) and
  ``precompute``, which carry bin fill levels between training days.
* An unknown ``loss_fn`` raises :class:`~src.exceptions.ConfigurationError` (upstream fell back to NLL silently).
  ``kl`` / ``reverse_kl`` / ``js`` need the expert to return ``log_probs``; without them the loss falls back to
  NLL with a warning, as upstream.
* Inherited from upstream (kept on purpose): ``kl`` / ``reverse_kl`` / ``js`` receive the per-instance sequence
  log-likelihood ``[B]`` of the policy and the expert's ``log_probs``; the losses sum over the last dimension, so on
  ``[B]`` inputs they sum over the batch rather than over a per-step action distribution.

Attributes:
    ImitationLearning: The algorithm (registered as ``"imitation"``).

Example:
    >>> expert = nearest_neighbour_policy("tsp")
    >>> algo = ImitationLearning(env, policy, expert_policy=expert, loss_fn="nll")
    >>> metrics = algo.train_step(env.generator(batch_size=[64]))
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ...exceptions import ConfigurationError, TrainingError
from .losses import IMITATION_LOSSES, nll_loss, weighted_nll_loss
from .registry import register_nco_algorithm
from .reinforce import REINFORCE

logger = logging.getLogger(__name__)

ExpertPolicy = Callable[[TensorDictBase, Any], dict[str, Any]]


def solve_with_expert(expert_policy: ExpertPolicy | None, td: TensorDictBase, env: Any) -> dict[str, Any]:
    """Run the expert on a reset state without gradients.

    Args:
        expert_policy: The expert.
        td: Reset state ``[B]``.
        env: Routing environment.

    Returns:
        The expert's output (``actions`` and usually ``reward``).

    Raises:
        TrainingError: Without an expert, or when the expert returns no actions.
    """
    if expert_policy is None:
        raise TrainingError("expert_policy must be provided for imitation learning")
    with torch.no_grad():
        out = dict(expert_policy(td, env))
    if "actions" not in out:
        raise TrainingError("the expert output has no 'actions'")
    return out


@register_nco_algorithm("imitation")
class ImitationLearning(REINFORCE):
    """Behaviour cloning of an expert solver.

    Attributes:
        expert_policy: The expert.
        loss_fn_name: ``"nll"``, ``"weighted_nll"``, ``"kl"``, ``"reverse_kl"`` or ``"js"``.
        loss_fn: The loss function.
    """

    def __init__(
        self,
        env: Any,
        policy: nn.Module,
        expert_policy: ExpertPolicy,
        loss_fn: str = "nll",
        **kwargs: Any,
    ) -> None:
        """Build the trainer.

        Args:
            env: Routing environment.
            policy: Policy (must accept teacher-forced ``actions``).
            expert_policy: Expert ``(td, env) -> {"actions", "reward", ...}``.
            loss_fn: Loss name.
            kwargs: :class:`REINFORCE` arguments (``optimizer_kwargs``, ``max_grad_norm``, ``seed``, ...); the
                baseline is ``"none"``.

        Raises:
            ConfigurationError: For an unknown loss name.
        """
        if loss_fn not in IMITATION_LOSSES:
            raise ConfigurationError(f"Unknown imitation loss {loss_fn!r}. Available: {sorted(IMITATION_LOSSES)}")
        kwargs["baseline"] = "none"
        super().__init__(env, policy, **kwargs)
        self.expert_policy = expert_policy
        self.loss_fn_name = loss_fn
        self.loss_fn = IMITATION_LOSSES[loss_fn]

    def calculate_loss(
        self,
        td: TensorDictBase,
        out: dict[str, Any],
        env: Any = None,
        baseline_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Imitation loss on the expert's solutions of the batch.

        Args:
            td: Reset state ``[B]``.
            out: The policy's own rollout (reported only).
            env: Environment (default :attr:`env`).
            baseline_val: Unused.

        Returns:
            ``(loss, metrics)`` with ``reward`` (the policy's rollout), ``log_likelihood`` (of the expert actions),
            ``expert_reward`` and, when the expert reports it, ``expert_cost``.
        """
        env = env if env is not None else self.env
        for key in ("log_likelihood", "entropy"):
            if isinstance(out.get(key), torch.Tensor):
                out[key] = cast(torch.Tensor, out[key]).detach()
        expert_out = solve_with_expert(self.expert_policy, td, env)
        teacher_out = self.policy(td, env, actions=expert_out["actions"])
        log_likelihood = cast(torch.Tensor, teacher_out["log_likelihood"])
        if self.loss_fn_name == "weighted_nll":
            expert_reward = expert_out.get("reward", torch.ones_like(log_likelihood))
            loss = weighted_nll_loss(log_likelihood, weights=cast(torch.Tensor, expert_reward), reduction="mean")
        elif self.loss_fn_name in ("kl", "reverse_kl", "js"):
            target_log_probs = expert_out.get("log_probs")
            if target_log_probs is None:
                logger.warning(
                    "ImitationLearning: %s needs the expert's log_probs; falling back to NLL", self.loss_fn_name
                )
                loss = nll_loss(log_likelihood, reduction="mean")
            else:
                loss = self.loss_fn(log_likelihood, target_log_probs, reduction="mean")
        else:
            loss = nll_loss(log_likelihood, reduction="mean")
        metrics: dict[str, torch.Tensor] = {
            "reward": cast(torch.Tensor, out["reward"]).mean().detach(),
            "log_likelihood": log_likelihood.mean().detach(),
        }
        for key in ("reward", "cost"):
            value = expert_out.get(key)
            if isinstance(value, torch.Tensor):
                metrics[f"expert_{key}"] = value.float().mean().detach()
        return loss, metrics


__all__ = ["ExpertPolicy", "ImitationLearning", "solve_with_expert"]
