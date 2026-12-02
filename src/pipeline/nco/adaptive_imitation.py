"""Adaptive imitation: REINFORCE plus an annealed imitation term towards an expert solver.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/adaptive_imitation.py``.

Loss per batch::

    loss = loss_REINFORCE + il_weight_t * loss_IL

* ``loss_REINFORCE`` is :meth:`REINFORCE.calculate_loss` with the configured baseline.
* ``loss_IL`` is the imitation loss on the policy's teacher-forced log-likelihood of the expert's actions; with the
  default ``weighted_nll`` the per-instance weight is ``expert_reward - policy_reward``.
* The imitation term is skipped for a batch when the expert does not beat the policy by a margin:
  ``max(expert_reward) <= min(policy_reward) + threshold``.

Schedule of ``il_weight_t`` (called at the end of every epoch, with the validation reward from :meth:`fit`):

1. When ``il_weight_t <= threshold`` the imitation stops for good.
2. Otherwise, with a validation reward: an improvement over the best one by more than ``epsilon`` resets the
   patience counter, else it is incremented. Once ``patience`` epochs pass without improvement the weight is
   re-heated to its initial value; on every other epoch it decays by ``il_decay``.

Interface changes:

* The expert is any callable ``expert(td, env) -> {"actions", "reward", ...}`` (see
  :mod:`src.pipeline.nco.imitation`); upstream built it from a simulator policy config.
* Unknown ``loss_fn`` names raise :class:`~src.exceptions.ConfigurationError` (upstream fell back silently).
* The schedule lives in :meth:`on_epoch_end` (upstream ``on_train_epoch_end`` reading ``val/reward``) and is
  saved by :meth:`state_dict` (upstream ``on_save_checkpoint``). Messages go to the logger instead of ``print``.
* ``decay_step`` is stored but unused, as upstream.
* With multistart training the policy reward of each instance is the best of its starts, so the comparison and the
  weights stay per instance (upstream assumed one solution per instance).
* Inherited from upstream (kept on purpose): ``kl`` / ``reverse_kl`` / ``js`` receive the per-instance sequence
  log-likelihood ``[B]`` of the policy and the expert's ``log_probs``; the losses sum over the last dimension, so on
  ``[B]`` inputs they sum over the batch rather than over a per-step action distribution.

Attributes:
    AdaptiveImitation: The algorithm (registered as ``"adaptive_imitation"``).

Example:
    >>> algo = AdaptiveImitation(env, policy, expert_policy=expert, baseline="exponential")
    >>> history = algo.fit(epochs=5, train_size=1024, batch_size=64, val_data=val)
"""

from __future__ import annotations

import logging
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ...exceptions import ConfigurationError
from .imitation import ExpertPolicy, solve_with_expert
from .losses import IMITATION_LOSSES, nll_loss, weighted_nll_loss
from .registry import register_nco_algorithm
from .reinforce import REINFORCE

logger = logging.getLogger(__name__)

#: Loss names accepted by :class:`AdaptiveImitation`. Upstream accepted ``js`` in the loss branch but left it out
#: of its loss map (a KeyError when the expert returned ``log_probs``); the port maps it.
ADAPTIVE_IL_LOSSES = ("nll", "weighted_nll", "kl", "reverse_kl", "js")


@register_nco_algorithm("adaptive_imitation")
class AdaptiveImitation(REINFORCE):
    """REINFORCE + annealed imitation of an expert.

    Attributes:
        expert_policy: The expert.
        il_weight: Initial imitation weight.
        initial_il_weight: Re-heating value.
        il_decay: Per-epoch decay factor.
        patience: Epochs without validation improvement before re-heating.
        threshold: Stop weight, and the expert's required margin per batch.
        decay_step: Stored for compatibility (unused, as upstream).
        epsilon: Minimum validation improvement.
        loss_fn_name: Imitation loss name.
        stop_il: Imitation permanently disabled.
        wait: Epochs since the last validation improvement.
        best_reward: Best validation reward seen.
        current_il_weight: Current imitation weight.
    """

    def __init__(
        self,
        env: Any,
        policy: nn.Module,
        expert_policy: ExpertPolicy,
        il_weight: float = 1.0,
        il_decay: float = 0.95,
        patience: int = 5,
        threshold: float = 0.05,
        decay_step: int = 1,
        epsilon: float = 1e-5,
        loss_fn: str = "weighted_nll",
        **kwargs: Any,
    ) -> None:
        """Build the trainer.

        Args:
            env: Routing environment.
            policy: Policy.
            expert_policy: Expert ``(td, env) -> {"actions", "reward", ...}``.
            il_weight: Initial imitation weight.
            il_decay: Per-epoch decay factor.
            patience: Epochs without validation improvement before re-heating.
            threshold: Stop weight, and the expert's required margin per batch.
            decay_step: Unused (kept from upstream).
            epsilon: Minimum validation improvement.
            loss_fn: ``"nll"``, ``"weighted_nll"``, ``"kl"``, ``"reverse_kl"`` or ``"js"``.
            kwargs: :class:`REINFORCE` arguments (``baseline``, ``optimizer_kwargs``, ...).

        Raises:
            ConfigurationError: For an unknown loss name.
        """
        if loss_fn not in ADAPTIVE_IL_LOSSES:
            raise ConfigurationError(f"Unknown imitation loss {loss_fn!r}. Available: {list(ADAPTIVE_IL_LOSSES)}")
        super().__init__(env, policy, **kwargs)
        self.expert_policy = expert_policy
        self.il_weight = il_weight
        self.initial_il_weight = il_weight
        self.il_decay = il_decay
        self.patience = patience
        self.threshold = threshold
        self.decay_step = decay_step
        self.epsilon = epsilon
        self.loss_fn_name = loss_fn
        self.loss_fn = IMITATION_LOSSES[loss_fn]
        self.stop_il = False
        self.wait = 0
        self.best_reward = float("-inf")
        self.current_il_weight = il_weight

    def _imitation_loss(
        self,
        log_likelihood: torch.Tensor,
        expert_out: dict[str, Any],
        expert_reward: torch.Tensor | None,
        current_reward: torch.Tensor | None,
    ) -> torch.Tensor:
        """Imitation loss for the configured loss name (upstream branch order and fallbacks).

        Args:
            log_likelihood: Teacher-forced log-likelihood of the expert actions ``[B]``.
            expert_out: Expert output.
            expert_reward: Expert rewards ``[B]`` or None.
            current_reward: Policy rewards ``[B]`` or None.

        Returns:
            Scalar loss.
        """
        have_rewards = expert_reward is not None and current_reward is not None
        if self.loss_fn_name == "weighted_nll" and have_rewards:
            weights = cast(torch.Tensor, expert_reward) - cast(torch.Tensor, current_reward)
            return weighted_nll_loss(log_likelihood, weights=weights, reduction="mean")
        if self.loss_fn_name == "nll":
            return nll_loss(log_likelihood, reduction="mean")
        if self.loss_fn_name in ("kl", "reverse_kl", "js"):
            target_log_probs = expert_out.get("log_probs")
            if target_log_probs is not None:
                return self.loss_fn(log_likelihood, target_log_probs, reduction="mean")
        if have_rewards:
            weights = cast(torch.Tensor, expert_reward) - cast(torch.Tensor, current_reward)
            return weighted_nll_loss(log_likelihood, weights, reduction="mean")
        return nll_loss(log_likelihood, reduction="mean")

    def calculate_loss(
        self,
        td: TensorDictBase,
        out: dict[str, Any],
        env: Any = None,
        baseline_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """REINFORCE loss plus the weighted imitation loss.

        Args:
            td: Reset state ``[B]``.
            out: Output of :meth:`rollout`.
            env: Environment (default :attr:`env`).
            baseline_val: Precomputed baseline values.

        Returns:
            ``(loss, metrics)``: the REINFORCE metrics plus ``rl_loss``, ``il_loss``, ``il_weight``,
            ``imitated`` (1 when the imitation term ran) and ``expert_reward`` / ``expert_cost`` when known.
        """
        env = env if env is not None else self.env
        rl_loss, metrics = super().calculate_loss(td, out, env, baseline_val)
        expert_out: dict[str, Any] | None = None
        expert_reward: torch.Tensor | None = None
        if not self.stop_il:
            expert_out = solve_with_expert(self.expert_policy, td, env)
            raw = expert_out.get("reward")
            expert_reward = cast(torch.Tensor, raw).detach() if isinstance(raw, torch.Tensor) else None

        current_reward = cast(torch.Tensor | None, out.get("reward"))
        num_starts = int(out.get("num_starts", 1))
        if current_reward is not None:
            current_reward = current_reward.detach()
            if num_starts > 1:
                current_reward = current_reward.reshape(-1, num_starts).max(dim=1).values

        do_imitation = not self.stop_il
        if (
            do_imitation
            and expert_reward is not None
            and current_reward is not None
            and bool(expert_reward.max() <= current_reward.min() + self.threshold)
        ):
            do_imitation = False
            logger.debug("AdaptiveImitation: skipping imitation for this batch (no expert improvement)")

        if do_imitation and expert_out is not None:
            il_out = self.policy(td, env, actions=expert_out["actions"])
            log_likelihood = cast(torch.Tensor, il_out["log_likelihood"])
            il_loss = self._imitation_loss(log_likelihood, expert_out, expert_reward, current_reward)
        else:
            il_loss = torch.zeros((), device=rl_loss.device)

        loss = rl_loss + self.current_il_weight * il_loss
        metrics.update(
            rl_loss=rl_loss.detach(),
            il_loss=il_loss.detach(),
            il_weight=torch.tensor(float(self.current_il_weight)),
            imitated=torch.tensor(float(do_imitation and expert_out is not None)),
        )
        if expert_reward is not None:
            metrics["expert_reward"] = expert_reward.float().mean()
        if expert_out is not None and isinstance(expert_out.get("cost"), torch.Tensor):
            metrics["expert_cost"] = cast(torch.Tensor, expert_out["cost"]).float().mean().detach()
        return loss, metrics

    def update_schedule(self, val_reward: float | None) -> None:
        """Anneal the imitation weight after an epoch (see the module docstring).

        Args:
            val_reward: Mean validation reward of the epoch, or None.
        """
        if self.current_il_weight <= self.threshold:
            self.stop_il = True
        if val_reward is None or self.stop_il:
            return
        if val_reward > self.best_reward + self.epsilon:
            self.best_reward = float(val_reward)
            self.wait = 0
        else:
            self.wait += 1
        if self.wait >= self.patience:
            self.current_il_weight = self.initial_il_weight
            self.wait = 0
            logger.info("AdaptiveImitation: re-heating the imitation weight to %s", self.initial_il_weight)
        else:
            self.current_il_weight *= self.il_decay
            logger.info("AdaptiveImitation: imitation weight decayed to %s", self.current_il_weight)

    def on_epoch_end(self, epoch: int | None = None, val_dataset: Any = None, val_metric: float | None = None) -> None:
        """REINFORCE epoch end, then the imitation schedule with the validation reward.

        Args:
            epoch: Epoch index.
            val_dataset: Validation dataset.
            val_metric: Mean validation reward (``fit`` passes it when ``val_data`` is given).
        """
        super().on_epoch_end(epoch, val_dataset=val_dataset, val_metric=val_metric)
        self.update_schedule(val_metric)

    def state_dict(self) -> dict[str, Any]:
        """Checkpoint state, including the annealing schedule.

        Returns:
            State.
        """
        state = super().state_dict()
        state["adaptive_imitation_schedule"] = {
            "current_il_weight": self.current_il_weight,
            "stop_il": self.stop_il,
            "wait": self.wait,
            "best_reward": self.best_reward,
        }
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a checkpoint; a checkpoint without a schedule keeps the constructor values.

        Args:
            state: Checkpoint state.
        """
        super().load_state_dict(state)
        schedule = state.get("adaptive_imitation_schedule")
        if schedule is not None:
            self.current_il_weight = float(schedule["current_il_weight"])
            self.stop_il = bool(schedule["stop_il"])
            self.wait = int(schedule["wait"])
            self.best_reward = float(schedule["best_reward"])


__all__ = ["ADAPTIVE_IL_LOSSES", "AdaptiveImitation"]
