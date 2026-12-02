"""Clipped-surrogate (PPO-style) training step shared by the GRPO-family trainers (DR-GRPO, GSPO, SAPO).

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/ppo.py`` (``PPO.training_step`` and its
``calculate_*`` hooks), which DR-GRPO, GSPO and SAPO subclass upstream. Method: "Proximal Policy Optimization
Algorithms" (2017, arXiv:1707.06347).

One training step on a batch of ``B`` instances:

1. Sample one solution per instance with the current policy (no gradient): actions, ``log p_old``, reward ``R``.
2. For ``ppo_epochs`` epochs, over shuffled mini-batches of ``mini_batch_size`` (an int, or a fraction of ``B``):
   re-score the stored actions with the current policy (teacher forcing) and the critic, then::

       A = calculate_advantages(R, V)            # PPO: (R - V) standardised over the mini-batch
       ratio = calculate_ratio(log p, log p_old) # PPO: exp(log p - log p_old)
       loss = calculate_actor_loss(ratio, A) + value_loss_weight * MSE(V, R) - entropy_weight * mean(entropy)

   followed by one optimizer step (Adam over the policy and the critic) with gradient clipping.

This module is the shared base only and registers no algorithm name: the subclasses register ``dr_grpo``, ``gspo``
and ``sapo``. Interface changes from upstream:

* Plain torch instead of a Lightning module with manual optimisation; the trainer is a
  :class:`~src.pipeline.nco.reinforce.REINFORCE` subclass (``fit`` / ``validate`` / checkpoints) whose parent
  baseline is ``"none"``.
* The old log-probabilities, rewards and actions are kept as tensors indexed by the mini-batch (upstream wrote them
  into the state TensorDict under ``logprobs`` / ``reward`` / ``action``, which collides with the env's ``action``
  key here), and the shuffle uses the trainer's seeded generator instead of the global RNG.
* Upstream required a ``critic`` argument; here it defaults to the A2C critic
  (:func:`~src.pipeline.nco.a2c.build_default_critic`).
* Gradient clipping: upstream's Lightning ``clip_gradients`` clipped every parameter of the (single, joint)
  optimizer to ``max_grad_norm``; the port does the same (one group, policy and critic together).
* Upstream also evaluated the critic once on the full batch before the epochs and discarded the value; the port
  skips that dead call.

Attributes:
    ClippedSurrogateTrainer: Base of the GRPO-family trainers.

Example:
    >>> class MyVariant(ClippedSurrogateTrainer):
    ...     def calculate_actor_loss(self, ratio, advantage): ...
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase
from torch import nn

from ...exceptions import ConfigurationError, TrainingError
from .reinforce import REINFORCE


class ClippedSurrogateTrainer(REINFORCE):
    """PPO-style multi-epoch training on sampled solutions with a learned critic.

    Attributes:
        critic: State-value network ``td -> [B, 1]``.
        ppo_epochs: Optimisation epochs per batch of rollouts.
        eps_clip: Ratio clipping range.
        value_loss_weight: Critic MSE weight.
        mini_batch_size: Mini-batch size (int) or fraction of the batch (float).
    """

    def __init__(
        self,
        env: Any,
        policy: nn.Module,
        critic: nn.Module | None = None,
        ppo_epochs: int = 10,
        eps_clip: float = 0.2,
        value_loss_weight: float = 0.5,
        entropy_weight: float = 0.0,
        max_grad_norm: float = 0.5,
        mini_batch_size: float = 0.25,
        optimizer: str = "adam",
        optimizer_kwargs: dict[str, Any] | None = None,
        critic_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the trainer.

        Args:
            env: Routing environment.
            policy: Policy (must accept teacher-forced ``actions``).
            critic: Value network (default: the A2C critic, see :func:`~src.pipeline.nco.a2c.build_default_critic`).
            ppo_epochs: Optimisation epochs per batch.
            eps_clip: Ratio clipping range.
            value_loss_weight: Critic loss weight.
            entropy_weight: Entropy bonus weight.
            max_grad_norm: Clipping norm over all optimised parameters (0 disables clipping).
            mini_batch_size: Mini-batch size (int) or fraction of the batch (float, default 0.25).
            optimizer: Optimizer name (one optimizer over the policy and the critic).
            optimizer_kwargs: Optimizer arguments (default ``{"lr": 1e-4}``).
            critic_kwargs: Default-critic arguments (ignored when ``critic`` is given).
            kwargs: :class:`REINFORCE` arguments (``seed``, ``device``, ``val_strategy``, ...); ``baseline`` is
                ``"none"``.

        Raises:
            ConfigurationError: For a non-positive ``ppo_epochs`` or ``mini_batch_size``.
        """
        from .a2c import build_default_critic

        if int(ppo_epochs) < 1:
            raise ConfigurationError(f"ppo_epochs must be >= 1, got {ppo_epochs}")
        if mini_batch_size <= 0:
            raise ConfigurationError(f"mini_batch_size must be > 0, got {mini_batch_size}")
        kwargs.pop("baseline", None)
        # Set before the parent builds the optimizer (and scheduler) over :meth:`parameters`.
        self.critic: nn.Module = critic if critic is not None else build_default_critic(env, policy, critic_kwargs)
        super().__init__(
            env,
            policy,
            baseline="none",
            optimizer=optimizer,
            optimizer_kwargs=optimizer_kwargs,
            entropy_weight=entropy_weight,
            max_grad_norm=max_grad_norm,
            **kwargs,
        )
        self.ppo_epochs = int(ppo_epochs)
        self.eps_clip = float(eps_clip)
        self.value_loss_weight = float(value_loss_weight)
        self.mini_batch_size = mini_batch_size

    # ------------------------------------------------------------------ parameters

    def parameters(self) -> list[nn.Parameter]:
        """Policy and critic parameters.

        Returns:
            Parameters (the optimizer covers both, as upstream ``configure_optimizers``).
        """
        params = list(super().parameters())
        seen = {id(p) for p in params}
        for p in self.critic.parameters():
            if id(p) not in seen and p.requires_grad:
                seen.add(id(p))
                params.append(p)
        return params

    def clip_gradients(self) -> torch.Tensor:
        """Clip every optimised parameter (policy and critic) as one group, as upstream.

        Returns:
            Norm of all gradients before clipping.
        """
        params = self.parameters()
        if self.max_grad_norm > 0:
            return torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
        grads = [p.grad.detach().norm() for p in params if p.grad is not None]
        return torch.stack(grads).norm() if grads else torch.zeros(())

    # ------------------------------------------------------------------ hooks

    def calculate_advantages(self, rewards: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """PPO advantage: ``R - V``, standardised over the mini-batch.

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

    def calculate_ratio(self, new_log_p: torch.Tensor, old_log_p: torch.Tensor) -> torch.Tensor:
        """Importance ratio ``exp(log p_new - log p_old)``.

        Args:
            new_log_p: Log-likelihoods under the current policy ``[b]``.
            old_log_p: Log-likelihoods under the sampling policy ``[b]``.

        Returns:
            Ratios ``[b]``.
        """
        return torch.exp(new_log_p - old_log_p.detach())

    def calculate_actor_loss(self, ratio: torch.Tensor, advantage: torch.Tensor) -> torch.Tensor:
        """Negative clipped surrogate objective.

        Args:
            ratio: Importance ratios ``[b]``.
            advantage: Advantages ``[b]``.

        Returns:
            Scalar loss.
        """
        surr1 = ratio * advantage
        surr2 = torch.clamp(ratio, 1.0 - self.eps_clip, 1.0 + self.eps_clip) * advantage
        return -torch.min(surr1, surr2).mean()

    def calculate_critic_loss(self, values: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
        """Critic MSE loss.

        Args:
            values: Critic values ``[b]``.
            rewards: Rewards ``[b]``.

        Returns:
            Scalar loss.
        """
        return nn.functional.mse_loss(values, rewards)

    def rollout_extras(self, old_out: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Per-instance tensors computed once from the sampled rollout and sliced per mini-batch.

        Args:
            old_out: Policy output of the sampling rollout.

        Returns:
            Name -> ``[B]`` tensor (none for PPO).
        """
        return {}

    def mini_batch_ratio(
        self, new_log_p: torch.Tensor, old_log_p: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Importance ratio of a mini-batch (subclasses may use the :meth:`rollout_extras`).

        Args:
            new_log_p: Current log-likelihoods ``[b]``.
            old_log_p: Sampling log-likelihoods ``[b]``.
            extras: Mini-batch slices of :meth:`rollout_extras`.

        Returns:
            Ratios ``[b]``.
        """
        return self.calculate_ratio(new_log_p, old_log_p)

    def _mini_batch_size(self, batch_size: int) -> int:
        """Resolve :attr:`mini_batch_size` against a batch size.

        Args:
            batch_size: Rollout batch size.

        Returns:
            Mini-batch size in ``[1, batch_size]``.
        """
        mbs = self.mini_batch_size
        if isinstance(mbs, float):
            mbs = max(1, int(batch_size * mbs))
        return min(int(mbs), batch_size)

    # ------------------------------------------------------------------ step

    def calculate_loss(
        self,
        td: TensorDictBase,
        out: dict[str, Any],
        env: Any = None,
        baseline_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Not used: the loss is computed per mini-batch inside :meth:`train_step` (as upstream).

        Args:
            td: Reset state.
            out: Policy output.
            env: Environment.
            baseline_val: Unused.

        Raises:
            TrainingError: Always.
        """
        raise TrainingError(f"{type(self).__name__} computes its loss per mini-batch inside train_step")

    def train_step(self, batch: TensorDictBase) -> dict[str, float]:
        """Sample once, then run ``ppo_epochs`` epochs of clipped-surrogate updates on mini-batches.

        Args:
            batch: Instances ``[B]``.

        Returns:
            Metrics as floats (last mini-batch, as upstream logs them): ``loss``, ``actor_loss``, ``critic_loss``,
            ``advantage``, ``grad_norm``, ``clip_fraction``, ``approx_kl``, ``ratio``, the rollout ``reward``
            (batch mean) and, with an entropy bonus, ``entropy``.

        Raises:
            TrainingError: If a loss is not finite.
        """
        self.policy.train()
        self.critic.train()
        instances, _ = self.baseline.unwrap_batch(batch)
        td = cast(TensorDict, self.env.reset(cast(TensorDictBase, instances).to(self.device)))
        with torch.no_grad():
            old_out = dict(self.policy(td, self.env, strategy=self.train_strategy))
        old_actions = cast(torch.Tensor, old_out["actions"])
        old_log_p = cast(torch.Tensor, old_out["log_likelihood"]).detach()
        old_reward = cast(torch.Tensor, old_out["reward"]).detach()
        extras = self.rollout_extras(old_out)

        bs = int(td.batch_size[0])
        mbs = self._mini_batch_size(bs)
        metrics: dict[str, torch.Tensor] = {}
        for _ in range(self.ppo_epochs):
            perm = torch.randperm(bs, generator=self.data_generator).to(old_reward.device)
            for start in range(0, bs, mbs):
                idx = perm[start : start + mbs]
                sub_td = td[idx]
                previous_reward = old_reward[idx]
                new_out = self.policy(sub_td, self.env, actions=old_actions[idx])
                new_log_p = cast(torch.Tensor, new_out["log_likelihood"])
                new_values = self.critic(sub_td).squeeze(-1)
                advantage = self.calculate_advantages(previous_reward, new_values)
                ratio = self.mini_batch_ratio(new_log_p, old_log_p[idx], {k: v[idx] for k, v in extras.items()})
                actor_loss = self.calculate_actor_loss(ratio, advantage)
                critic_loss = self.calculate_critic_loss(new_values, previous_reward)
                loss = actor_loss + self.value_loss_weight * critic_loss
                if self.entropy_weight > 0 and "entropy" in new_out:
                    entropy = cast(torch.Tensor, new_out["entropy"]).mean()
                    loss = loss - self.entropy_weight * entropy
                    metrics["entropy"] = entropy.detach()
                if not bool(torch.isfinite(loss)):
                    raise TrainingError(f"non-finite {type(self).__name__} loss {loss.item()}")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = self.clip_gradients()
                self.optimizer.step()
                with torch.no_grad():
                    metrics.update(
                        loss=loss.detach(),
                        actor_loss=actor_loss.detach(),
                        critic_loss=critic_loss.detach(),
                        advantage=advantage.mean().detach(),
                        grad_norm=grad_norm.detach(),
                        clip_fraction=((ratio - 1.0).abs() > self.eps_clip).float().mean(),
                        approx_kl=(old_log_p[idx] - new_log_p).mean().detach(),
                        ratio=ratio.mean().detach(),
                    )
                    metrics.update(self.mini_batch_metrics({k: v[idx] for k, v in extras.items()}))
        result = {key: float(value) for key, value in metrics.items()}
        result["reward"] = float(old_reward.mean())
        return result

    def mini_batch_metrics(self, extras: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Extra diagnostics of the last mini-batch (none for PPO).

        Args:
            extras: Mini-batch slices of :meth:`rollout_extras`.

        Returns:
            Name -> scalar tensor.
        """
        return {}

    # ------------------------------------------------------------------ checkpoints

    def state_dict(self) -> dict[str, Any]:
        """Checkpoint state, including the critic.

        Returns:
            State.
        """
        state = super().state_dict()
        state["critic"] = self.critic.state_dict()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a checkpoint from :meth:`state_dict`.

        Args:
            state: Checkpoint state.
        """
        self.critic.load_state_dict(state["critic"])
        super().load_state_dict(state)


__all__ = ["ClippedSurrogateTrainer"]
