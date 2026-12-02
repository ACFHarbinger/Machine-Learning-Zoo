"""Proximal Policy Optimization (PPO) for the NCO policies, in plain torch.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/ppo.py``. Algorithm: "Proximal Policy Optimization
Algorithms" (2017, arXiv:1707.06347).

One :meth:`PPO.train_step` on a batch of instances:

1. Reset the batch and roll the policy out once with sampling, without gradients; keep the actions, their
   log-likelihood (the behaviour policy) and the episode reward.
2. For ``ppo_epochs`` epochs, over shuffled mini-batches of ``mini_batch_size`` instances (an int, or a float
   fraction of the batch): re-score the stored actions with the current policy (``policy(td, env, actions=...)``),
   evaluate the critic ``V(s_0)`` on the reset state, and minimise::

       A     = normalise(R - V.detach())                     # batch mean 0, std 1 (when more than one row)
       ratio = exp(log p_new - log p_old)
       loss  = -mean(min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A))
               + value_loss_weight * MSE(V, R) - entropy_weight * mean(entropy)

   with one optimiser step per mini-batch, after clipping the gradient norm to ``max_grad_norm``.

The PPO here is episode-level: the whole rollout (a constructive tour, or every move of an improvement trajectory)
is one action whose log-likelihood is the sum of the step log-probabilities, and ``R`` is the final reward. This
is what the upstream module implements; it has no per-step rewards, GAE or n-step returns.

Defaults are upstream's: ``ppo_epochs=10``, ``eps_clip=0.2``, ``value_loss_weight=0.5``, ``entropy_weight=0``,
``max_grad_norm=0.5``, ``mini_batch_size=0.25``, one Adam optimizer over the policy and critic parameters.

Differences from upstream, at the interface level:

* Plain torch, no Lightning manual optimisation; :meth:`PPO.train_step` / :meth:`PPO.fit` run the loop.
  :class:`~src.pipeline.nco.lightning_module.NCOLightningModule` (automatic optimisation) cannot host it, and
  :meth:`PPO.calculate_loss` raises.
* The critic defaults to :func:`~src.models.nco.common.create_critic_from_actor` with a 512-unit value head, which
  is the critic the upstream training factory built (``_create_critic_helper``).
* Gradient clipping covers every optimised parameter (policy and critic) as one group, as Lightning's
  ``clip_gradients(optimizer)`` did upstream; ``grad_norm`` is that joint pre-clip norm.
* The critic sees the reset state (upstream also evaluated it once on the raw batch and discarded the result).
  A policy that rewrites the start state in its own ``prepare_state`` is not seen by the critic: N2S replaces a
  precedence-infeasible random tour by the canonical pickup/delivery tour, so for N2S ``V(s_0)`` is computed on
  the env's tour, not the one the policy improves. Upstream has the same mismatch; it is kept.
* :func:`evaluate_improvement_policy` (and so :meth:`PPO.validate`) draws the initial tours of instances without a
  ``solution`` from a generator seeded with ``solution_seed`` (default 0) afresh on every call, so validation on
  fixed data starts from the same tours every epoch (as upstream's fixed-seed generator did), while training
  resets keep drawing new tours from the env's advancing generator.
* Improvement policies replay their stored moves exactly: their ``forward`` takes ``actions`` (see
  :mod:`src.models.nco.improvement_moves`) and ``tsp_kopt`` keeps the stored initial tour on reset. Upstream's
  improvement policies ignored ``actions`` and decoded new moves, so their ratio compared unrelated trajectories.
* :meth:`PPO.validate` decodes improvement policies itself (greedy, final tour cost from ``env.evaluate``):
  :func:`~src.pipeline.nco.evaluate.evaluate_policy` replays constructive action sequences.

Attributes:
    PPO: The algorithm (registered as ``"ppo"``).
    evaluate_improvement_policy: Greedy evaluation of an improvement policy on an improvement environment.

Example:
    >>> algo = PPO(env, policy, ppo_epochs=2, mini_batch_size=0.5, optimizer_kwargs={"lr": 1e-4})
    >>> metrics = algo.train_step(env.generator(batch_size=[32]))
"""

from __future__ import annotations

import time
from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase
from torch import nn

from ...exceptions import ConfigurationError, TrainingError
from ...models.nco.common.critic_network import create_critic_from_actor
from .data import TensorDictDataset, iterate_batches
from .evaluate import optimality_gap
from .registry import register_nco_algorithm
from .reinforce import REINFORCE


def _is_improvement_env(env: Any) -> bool:
    """Whether ``env`` is an improvement environment (holds a ``solution`` it edits).

    Args:
        env: Environment.

    Returns:
        True for subclasses of :class:`~src.envs.routing.improvement.ImprovementEnvBase`.
    """
    from ...envs.routing.improvement import ImprovementEnvBase

    return isinstance(env, ImprovementEnvBase)


@torch.no_grad()
def evaluate_improvement_policy(
    policy: nn.Module,
    env: Any,
    data: TensorDictBase | TensorDictDataset,
    strategy: str = "greedy",
    batch_size: int = 256,
    reference_cost: torch.Tensor | None = None,
    solution_seed: int | None = 0,
    **decode_kwargs: Any,
) -> dict[str, Any]:
    """Run an improvement policy on every instance and report the final tours' quality.

    Instances without a ``solution`` start from random tours drawn from a generator seeded with
    ``solution_seed`` afresh on every call (when the env offers ``with_initial_solutions``), so repeated
    evaluations of the same data and ``batch_size`` start from the same tours and are comparable across epochs.

    Args:
        policy: Improvement policy returning ``reward`` and ``solution``.
        env: Improvement environment with ``evaluate(td, solution)``.
        data: Instances.
        strategy: Move selection strategy.
        batch_size: Instances per batch.
        reference_cost: Reference costs ``[N]`` for the gap.
        solution_seed: Seed of the initial tours (None: use the env's own advancing generator).
        decode_kwargs: Policy options (``max_steps``, ...).

    Returns:
        ``reward``, ``cost``, ``valid``, ``solution``, ``mean_reward``, ``mean_cost``, ``duration`` and, with
        ``reference_cost``, ``gap`` / ``mean_gap``.

    Raises:
        ConfigurationError: For a reference of the wrong length.
    """
    dataset = data if isinstance(data, TensorDictDataset) else TensorDictDataset(data)
    if reference_cost is not None and reference_cost.numel() != len(dataset):
        raise ConfigurationError(f"{reference_cost.numel()} reference costs for {len(dataset)} instances")
    was_training = policy.training
    policy.eval()
    rewards: list[torch.Tensor] = []
    costs: list[torch.Tensor] = []
    valid: list[torch.Tensor] = []
    solutions: list[torch.Tensor] = []
    attach = getattr(env, "with_initial_solutions", None)
    tour_generator: torch.Generator | None = None
    if solution_seed is not None and attach is not None:
        tour_generator = torch.Generator(device=env.device).manual_seed(int(solution_seed))
    start = time.perf_counter()
    try:
        for batch in iterate_batches(dataset, batch_size):
            if tour_generator is not None and "solution" not in batch:
                batch = attach(batch, tour_generator)
            td = env.reset(batch)
            out = policy(td, env, strategy=strategy, **decode_kwargs)
            solution = cast(torch.Tensor, out["solution"])
            ev = env.evaluate(td, solution)
            rewards.append(cast(torch.Tensor, out["reward"]).detach().cpu())
            costs.append(ev["cost"].detach().cpu())
            valid.append(ev["valid"].cpu())
            solutions.append(solution.detach().cpu())
    finally:
        policy.train(was_training)
    reward_all = torch.cat(rewards)
    cost = torch.cat(costs)
    result: dict[str, Any] = {
        "reward": reward_all,
        "cost": cost,
        "valid": torch.cat(valid),
        "solution": torch.cat(solutions),
        "mean_reward": float(reward_all.mean()),
        "mean_cost": float(cost.mean()),
        "duration": time.perf_counter() - start,
    }
    if reference_cost is not None:
        gap = optimality_gap(cost, reference_cost.reshape(-1).cpu())
        result["gap"] = gap
        result["mean_gap"] = float(gap.nanmean())
    return result


@register_nco_algorithm("ppo")
class PPO(REINFORCE):
    """Episode-level PPO with a learned critic.

    Attributes:
        critic: Value network ``V(s_0)`` (``[B, 1]`` or ``[B]``).
        ppo_epochs: Optimisation epochs per batch of rollouts.
        eps_clip: Ratio clipping parameter.
        value_loss_weight: Weight of the critic loss.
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
        critic_kwargs: dict[str, Any] | None = None,
        optimizer: str = "adam",
        optimizer_kwargs: dict[str, Any] | None = None,
        lr_scheduler: str | None = None,
        lr_scheduler_kwargs: dict[str, Any] | None = None,
        train_strategy: str = "sampling",
        val_strategy: str = "greedy",
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        """Build the algorithm, its critic and its optimizer.

        Args:
            env: Environment.
            policy: Policy; its ``forward`` must accept ``actions=`` (teacher forcing / move replay).
            critic: Value network (default: a copy of the policy's encoder with a value head).
            ppo_epochs: Optimisation epochs per batch.
            eps_clip: Ratio clipping parameter.
            value_loss_weight: Critic loss weight.
            entropy_weight: Entropy bonus weight (used when the policy returns ``entropy``).
            max_grad_norm: Gradient clipping norm (0 disables clipping).
            mini_batch_size: Mini-batch size or fraction of the batch.
            critic_kwargs: Arguments of the default critic (``hidden_dim`` defaults to 512).
            optimizer: Optimizer name.
            optimizer_kwargs: Optimizer arguments (default ``{"lr": 1e-4}``).
            lr_scheduler: Scheduler name or None.
            lr_scheduler_kwargs: Scheduler arguments.
            train_strategy: Rollout strategy.
            val_strategy: Validation strategy.
            seed: Seed of the mini-batch shuffling.
            device: Device of the episodes.

        Raises:
            ConfigurationError: For a non-positive ``ppo_epochs`` or ``mini_batch_size``.
        """
        if int(ppo_epochs) < 1:
            raise ConfigurationError(f"ppo_epochs must be >= 1, got {ppo_epochs}")
        if mini_batch_size <= 0:
            raise ConfigurationError(f"mini_batch_size must be positive, got {mini_batch_size}")
        if critic is None:
            kwargs = {"hidden_dim": 512, **(critic_kwargs or {})}
            critic = create_critic_from_actor(policy, **kwargs)
        self.critic = critic.to(torch.device(device))
        self.ppo_epochs = int(ppo_epochs)
        self.eps_clip = float(eps_clip)
        self.value_loss_weight = float(value_loss_weight)
        self.mini_batch_size = mini_batch_size
        super().__init__(
            env,
            policy,
            baseline="none",
            optimizer=optimizer,
            optimizer_kwargs=optimizer_kwargs,
            lr_scheduler=lr_scheduler,
            lr_scheduler_kwargs=lr_scheduler_kwargs,
            entropy_weight=entropy_weight,
            max_grad_norm=max_grad_norm,
            train_strategy=train_strategy,
            val_strategy=val_strategy,
            seed=seed,
            device=device,
        )

    # ------------------------------------------------------------------ parameters

    def parameters(self) -> list[nn.Parameter]:
        """Optimised parameters: the policy's and the critic's.

        Returns:
            Parameters (deduplicated).
        """
        seen: set[int] = set()
        params: list[nn.Parameter] = []
        for p in [*self.policy.parameters(), *self.critic.parameters()]:
            if id(p) not in seen and p.requires_grad:
                seen.add(id(p))
                params.append(p)
        return params

    def baseline_only_parameters(self) -> list[nn.Parameter]:
        """Critic parameters the policy does not own.

        Returns:
            Parameters.
        """
        policy_ids = {id(p) for p in self.policy.parameters()}
        return [p for p in self.critic.parameters() if id(p) not in policy_ids and p.requires_grad]

    def clip_gradients(self) -> torch.Tensor:
        """Clip all optimised parameters (policy and critic) as one group, as upstream.

        Returns:
            Joint gradient norm before clipping.
        """
        params = self.parameters()
        if self.max_grad_norm > 0:
            return torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
        grads = [p.grad.detach().norm() for p in params if p.grad is not None]
        return torch.stack(grads).norm() if grads else torch.zeros(())

    # ------------------------------------------------------------------ PPO pieces (upstream names)

    @staticmethod
    def calculate_advantages(rewards: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """``R - V`` (critic detached), normalised over the mini-batch when it has more than one row.

        Args:
            rewards: Rewards ``[B]``.
            values: Values ``[B]``.

        Returns:
            Advantages ``[B]``.
        """
        advantage = rewards - values.detach()
        if advantage.size(0) > 1:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        return advantage

    @staticmethod
    def calculate_ratio(new_log_p: torch.Tensor, old_log_p: torch.Tensor) -> torch.Tensor:
        """Importance ratio ``exp(log p_new - log p_old)``.

        Args:
            new_log_p: Current log-likelihoods.
            old_log_p: Behaviour log-likelihoods.

        Returns:
            Ratios.
        """
        return torch.exp(new_log_p - old_log_p.detach())

    def calculate_actor_loss(self, ratio: torch.Tensor, advantage: torch.Tensor) -> torch.Tensor:
        """Negative clipped surrogate objective.

        Args:
            ratio: Importance ratios.
            advantage: Advantages.

        Returns:
            Scalar loss.
        """
        surr1 = ratio * advantage
        surr2 = torch.clamp(ratio, 1.0 - self.eps_clip, 1.0 + self.eps_clip) * advantage
        return -torch.min(surr1, surr2).mean()

    @staticmethod
    def calculate_critic_loss(values: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
        """Mean squared error of the values.

        Args:
            values: Values.
            rewards: Targets.

        Returns:
            Scalar loss.
        """
        return nn.functional.mse_loss(values, rewards)

    def calculate_loss(
        self,
        td: TensorDictBase,
        out: dict[str, Any],
        env: Any = None,
        baseline_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Not available: PPO optimises inside :meth:`train_step` (several steps per batch).

        Args:
            td: Unused.
            out: Unused.
            env: Unused.
            baseline_val: Unused.

        Raises:
            ConfigurationError: Always.
        """
        raise ConfigurationError("PPO runs its own optimisation loop; use train_step()/fit(), not calculate_loss()")

    def _mini_batch_size(self, batch: int) -> int:
        """Mini-batch size for a batch of ``batch`` rows.

        Args:
            batch: Rows.

        Returns:
            Size in ``[1, batch]``.
        """
        mbs = self.mini_batch_size
        size = max(1, int(batch * mbs)) if isinstance(mbs, float) else int(mbs)
        return max(1, min(size, batch))

    # ------------------------------------------------------------------ step

    def train_step(self, batch: TensorDictBase) -> dict[str, float]:
        """Roll out once, then run ``ppo_epochs`` epochs of clipped-surrogate updates.

        Args:
            batch: Instances ``[B]``.

        Returns:
            Metrics of the last mini-batch (as upstream logs them): ``loss``, ``actor_loss``, ``critic_loss``,
            ``advantage``, ``clip_fraction``, ``approx_kl``, ``ratio``, ``grad_norm`` (and ``entropy`` with an
            entropy bonus), plus the rollout ``reward`` and the number of optimiser ``updates``.

        Raises:
            TrainingError: If a loss is not finite.
        """
        self.policy.train()
        self.critic.train()
        instances, _ = self.baseline.unwrap_batch(batch)
        td = cast(TensorDict, self.env.reset(cast(TensorDictBase, instances).to(self.device)))
        with torch.no_grad():
            out = self.policy(td, self.env, strategy=self.train_strategy)
        old_actions = cast(torch.Tensor, out["actions"]).detach()
        old_log_p = cast(torch.Tensor, out["log_likelihood"]).detach()
        old_reward = cast(torch.Tensor, out["reward"]).detach().float()
        bs = td.batch_size[0]
        mbs = self._mini_batch_size(bs)

        metrics: dict[str, torch.Tensor] = {}
        updates = 0
        for _ in range(self.ppo_epochs):
            order = torch.randperm(bs, generator=self.data_generator).to(td.device)
            for start in range(0, bs, mbs):
                rows = order[start : start + mbs]
                sub_td = cast(TensorDict, td[rows])
                previous_reward = old_reward[rows]
                sub_old_log_p = old_log_p[rows]
                new_out = self.policy(sub_td, self.env, actions=old_actions[rows])
                new_log_p = cast(torch.Tensor, new_out["log_likelihood"])
                new_values = self.critic(sub_td).reshape(-1)
                advantage = self.calculate_advantages(previous_reward, new_values)
                ratio = self.calculate_ratio(new_log_p, sub_old_log_p)
                actor_loss = self.calculate_actor_loss(ratio, advantage)
                critic_loss = self.calculate_critic_loss(new_values, previous_reward)
                loss = actor_loss + self.value_loss_weight * critic_loss
                entropy = new_out.get("entropy") if isinstance(new_out, dict) else None
                if self.entropy_weight > 0 and entropy is not None:
                    loss = loss - self.entropy_weight * cast(torch.Tensor, entropy).mean()
                if not bool(torch.isfinite(loss)):
                    raise TrainingError(f"non-finite PPO loss {loss.item()}")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = self.clip_gradients()
                self.optimizer.step()
                updates += 1
                with torch.no_grad():
                    metrics = {
                        "loss": loss.detach(),
                        "actor_loss": actor_loss.detach(),
                        "critic_loss": critic_loss.detach(),
                        "advantage": advantage.mean().detach(),
                        "clip_fraction": ((ratio - 1.0).abs() > self.eps_clip).float().mean(),
                        "approx_kl": (sub_old_log_p - new_log_p).mean().detach(),
                        "ratio": ratio.mean().detach(),
                        "grad_norm": grad_norm.detach(),
                    }
                    if self.entropy_weight > 0 and entropy is not None:
                        metrics["entropy"] = cast(torch.Tensor, entropy).mean().detach()
        result = {key: float(value) for key, value in metrics.items()}
        result["reward"] = float(old_reward.mean())
        result["updates"] = float(updates)
        return result

    # ------------------------------------------------------------------ evaluation and checkpoints

    def validate(self, data: TensorDictBase | TensorDictDataset, **kwargs: Any) -> dict[str, Any]:
        """Evaluate the policy with :attr:`val_strategy`.

        Improvement environments use :func:`evaluate_improvement_policy`; constructive ones
        :func:`~src.pipeline.nco.evaluate.evaluate_policy`.

        Args:
            data: Instances.
            kwargs: Evaluation options.

        Returns:
            Evaluation results (with ``mean_reward``).
        """
        if _is_improvement_env(self.env):
            kwargs.setdefault("strategy", self.val_strategy)
            return evaluate_improvement_policy(self.policy, self.env, data, **kwargs)
        return super().validate(data, **kwargs)

    def state_dict(self) -> dict[str, Any]:
        """Checkpoint state (REINFORCE's plus the critic).

        Returns:
            State.
        """
        state = super().state_dict()
        state["critic"] = self.critic.state_dict()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a checkpoint from :meth:`state_dict`.

        Args:
            state: State.
        """
        self.critic.load_state_dict(state["critic"])
        super().load_state_dict(state)


__all__ = ["PPO", "evaluate_improvement_policy"]
