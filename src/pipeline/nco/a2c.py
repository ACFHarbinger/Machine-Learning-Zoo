"""Advantage actor-critic (A2C) for the NCO policies, in plain torch.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/a2c.py``. Method: the synchronous variant of
"Asynchronous Methods for Deep Reinforcement Learning" (2016, arXiv:1602.01783), applied to whole constructed
solutions (one decision = one episode, so the state value is ``V(s_0)``).

Loss per batch (rewards: higher is better)::

    A = R - V(s_0).detach()                          # standardised over the batch when normalize_advantage
    loss = -mean(A * log p(actions)) + value_loss_coef * MSE(V(s_0), R) - entropy_coef * mean(entropy)

The actor and the critic have separate optimizers (``actor_optimizer`` / ``actor_lr`` and ``critic_optimizer`` /
``critic_lr``), both stepped on the same combined loss, as upstream.

Interface changes:

* The trainer is a :class:`~src.pipeline.nco.reinforce.REINFORCE` subclass (``train_step`` / ``fit`` /
  ``validate``) instead of a Lightning module with manual optimisation.
* Upstream forced ``baseline="critic"`` on the parent module, whose (untrained, zero) baseline the A2C loss never
  read. The port uses ``baseline="none"`` for the parent; the A2C critic is :attr:`A2C.critic`.
* The default critic is ``CriticNetwork(env.name, embed_dim=policy.embed_dim, hidden_dim=256, n_layers=3,
  normalization="batch")`` as upstream; ``critic_kwargs`` overrides those sizes (upstream had no override and
  fell back to the ``"ptp"`` embedding when the env had no name).
* Optimizer names go through :func:`~src.pipeline.nco.optim.build_optimizer` (``adam``, ``adamw``, ``rmsprop``);
  upstream accepted ``adam`` / ``adamw``.
* Upstream A2C (manual optimisation) never clips gradients, so ``max_grad_norm`` defaults to ``0`` (no clipping)
  here too. A positive ``max_grad_norm`` opts in to :meth:`REINFORCE.clip_gradients`, which clips the policy and the
  critic as two groups.
* Multistart training (``num_starts > 1``) compares every start with the value of its instance.

Attributes:
    A2C: The algorithm (registered as ``"a2c"``).

Example:
    >>> algo = A2C(env, policy, actor_lr=1e-4, critic_lr=1e-3)
    >>> metrics = algo.train_step(env.generator(batch_size=[64]))
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase
from torch import nn

from ...exceptions import TrainingError
from .optim import build_optimizer
from .registry import register_nco_algorithm
from .reinforce import REINFORCE, align_baseline

#: Default critic sizes (upstream values).
A2C_CRITIC_DEFAULTS: dict[str, Any] = {"hidden_dim": 256, "n_layers": 3, "normalization": "batch"}


def build_default_critic(env: Any, policy: nn.Module, critic_kwargs: dict[str, Any] | None = None) -> nn.Module:
    """Build the default state-value critic of the actor-critic trainers.

    Args:
        env: Routing environment (its ``name`` selects the init embedding).
        policy: Actor (its ``embed_dim`` is the default critic width and its device the critic's device).
        critic_kwargs: Overrides of :data:`A2C_CRITIC_DEFAULTS` and other ``CriticNetwork`` arguments.

    Returns:
        A :class:`~src.models.nco.common.CriticNetwork`.
    """
    from ...models.nco.common import CriticNetwork

    kwargs = {**A2C_CRITIC_DEFAULTS, **(critic_kwargs or {})}
    env_name = kwargs.pop("env_name", getattr(env, "name", None) or getattr(policy, "env_name", None))
    kwargs.setdefault("embed_dim", getattr(policy, "embed_dim", 128))
    critic = CriticNetwork(env_name, **kwargs)
    first = next(iter(policy.parameters()), None)
    return critic.to(first.device) if first is not None else critic


@register_nco_algorithm("a2c")
class A2C(REINFORCE):
    """Advantage actor-critic with separate actor and critic optimizers.

    Attributes:
        critic: State-value network ``V(s_0)`` ``[B, 1]``.
        critic_optimizer: Optimizer of the critic (the actor's is :attr:`optimizer`).
        entropy_coef: Weight of the entropy bonus.
        value_loss_coef: Weight of the critic MSE loss.
        normalize_advantage: Standardise the advantage over the batch.
    """

    def __init__(
        self,
        env: Any,
        policy: nn.Module,
        critic: nn.Module | None = None,
        actor_optimizer: str = "adam",
        actor_lr: float = 1e-4,
        critic_optimizer: str = "adam",
        critic_lr: float = 1e-3,
        entropy_coef: float = 0.01,
        value_loss_coef: float = 0.5,
        normalize_advantage: bool = True,
        critic_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the actor-critic.

        Args:
            env: Routing environment.
            policy: Actor.
            critic: Value network ``td -> [B, 1]`` (default: see :func:`build_default_critic`).
            actor_optimizer: Actor optimizer name.
            actor_lr: Actor learning rate.
            critic_optimizer: Critic optimizer name.
            critic_lr: Critic learning rate.
            entropy_coef: Entropy bonus weight.
            value_loss_coef: Critic loss weight.
            normalize_advantage: Standardise the advantage (``(A - mean) / (std + 1e-8)``).
            critic_kwargs: Default-critic arguments (ignored when ``critic`` is given).
            kwargs: :class:`REINFORCE` arguments (``max_grad_norm``, ``num_starts``, ``seed``, ``device``, ...);
                ``baseline``, ``optimizer`` and ``optimizer_kwargs`` are set by A2C. ``max_grad_norm`` defaults to
                ``0`` (no clipping, as upstream).
        """
        for key in ("baseline", "optimizer", "optimizer_kwargs", "entropy_weight", "normalize_advantage"):
            kwargs.pop(key, None)
        kwargs.setdefault("max_grad_norm", 0.0)
        super().__init__(
            env,
            policy,
            baseline="none",
            optimizer=actor_optimizer,
            optimizer_kwargs={"lr": actor_lr},
            entropy_weight=entropy_coef,
            normalize_advantage=normalize_advantage,
            **kwargs,
        )
        self.critic: nn.Module = critic if critic is not None else build_default_critic(env, policy, critic_kwargs)
        self.critic_optimizer = build_optimizer(
            [p for p in self.critic.parameters() if p.requires_grad], critic_optimizer, {"lr": critic_lr}
        )
        self.entropy_coef = entropy_coef
        self.value_loss_coef = value_loss_coef

    def baseline_only_parameters(self) -> list[nn.Parameter]:
        """Critic parameters (clipped as their own group by :meth:`clip_gradients`).

        Returns:
            Parameters the policy does not own.
        """
        policy_ids = {id(p) for p in self.policy.parameters()}
        return [p for p in self.critic.parameters() if p.requires_grad and id(p) not in policy_ids]

    def calculate_loss(
        self,
        td: TensorDictBase,
        out: dict[str, Any],
        env: Any = None,
        baseline_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """A2C loss of a decoded batch.

        Args:
            td: Reset state ``[B]`` (the critic input).
            out: Output of :meth:`rollout`.
            env: Unused (interface of :meth:`REINFORCE.calculate_loss`).
            baseline_val: Unused (A2C has no precomputed baseline).

        Returns:
            ``(loss, metrics)`` with ``actor_loss``, ``critic_loss``, ``entropy``, ``advantage``,
            ``log_likelihood``, ``value`` and ``reward``.
        """
        num_starts = int(out.get("num_starts", 1))
        reward = cast(torch.Tensor, out["reward"])
        log_likelihood = cast(torch.Tensor, out["log_likelihood"])
        if num_starts > 1:
            reward = reward.reshape(-1, num_starts)
            log_likelihood = log_likelihood.reshape(-1, num_starts)
        value = align_baseline(self.critic(td).squeeze(-1), reward)
        advantage = reward - value.detach()
        if self.normalize_advantage:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        actor_loss = -(advantage * log_likelihood).mean()
        critic_loss = nn.functional.mse_loss(value, reward)
        entropy = (
            cast(torch.Tensor, out["entropy"]).mean() if "entropy" in out else torch.zeros((), device=reward.device)
        )
        loss = actor_loss + self.value_loss_coef * critic_loss - self.entropy_coef * entropy
        metrics = {
            "actor_loss": actor_loss.detach(),
            "critic_loss": critic_loss.detach(),
            "entropy": entropy.detach(),
            "advantage": advantage.mean().detach(),
            "log_likelihood": log_likelihood.mean().detach(),
            "value": value.mean().detach(),
            "reward": reward.mean().detach(),
        }
        return loss, metrics

    def train_step(self, batch: TensorDictBase) -> dict[str, float]:
        """One actor step and one critic step on a batch of instances.

        Args:
            batch: Instances ``[B]``.

        Returns:
            Metrics as floats: ``loss``, ``grad_norm`` (actor, before clipping) and those of
            :meth:`calculate_loss`.

        Raises:
            TrainingError: If the loss is not finite.
        """
        self.policy.train()
        self.critic.train()
        instances, _ = self.baseline.unwrap_batch(batch)
        td = cast(TensorDict, self.env.reset(cast(TensorDictBase, instances).to(self.device)))
        out = self.rollout(td, "train")
        loss, metrics = self.calculate_loss(td, out, self.env)
        if not bool(torch.isfinite(loss)):
            raise TrainingError(f"non-finite A2C loss {loss.item()}")
        self.optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = self.clip_gradients()
        self.optimizer.step()
        self.critic_optimizer.step()
        result = {key: float(value) for key, value in metrics.items()}
        result["loss"] = float(loss.detach())
        result["grad_norm"] = float(grad_norm)
        return result

    def state_dict(self) -> dict[str, Any]:
        """Checkpoint state, including the critic and its optimizer.

        Returns:
            State.
        """
        state = super().state_dict()
        state["critic"] = self.critic.state_dict()
        state["critic_optimizer"] = self.critic_optimizer.state_dict()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a checkpoint from :meth:`state_dict`.

        Args:
            state: Checkpoint state.
        """
        super().load_state_dict(state)
        self.critic.load_state_dict(state["critic"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])


__all__ = ["A2C", "A2C_CRITIC_DEFAULTS", "build_default_critic"]
