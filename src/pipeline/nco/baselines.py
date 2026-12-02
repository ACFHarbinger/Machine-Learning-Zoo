"""REINFORCE baselines: none, exponential, mean, POMO (shared multistart mean), rollout, critic, shared critic, warmup.

Adapted from WSmart-Route ``logic/src/pipeline/learning/common/baselines``. Every baseline maps the reset state
``td`` and the decoded rewards to a baseline value of the same shape as the rewards (or one broadcastable to it):

* rewards are ``[B]`` for single-start decoding and ``[B, S]`` for multistart decoding (start ``s`` of instance
  ``b`` at row ``b * S + s`` before the reshape);
* baselines that only see instances (rollout, critic) return ``[B]``; the REINFORCE loss broadcasts it over the
  starts.

Changes from upstream (interface level): the baselines use this package's datasets and plain mini-batching instead
of the WSmart-Route data loaders; :class:`CriticBaseline` and :class:`SharedBaseline` build their critic from the
policy in :meth:`Baseline.setup` when none is given (upstream's :class:`CriticBaseline` silently returned zeros
without one); every baseline declares :attr:`Baseline.requires_multistart`; the rollout baseline's
waste-collection fast path (``prepare_uncached_dataset``) is not ported.

Attributes:
    Baseline: Abstract baseline.
    NoBaseline, ExponentialBaseline, MeanBaseline, POMOBaseline, RolloutBaseline, CriticBaseline,
    SharedBaseline, WarmupBaseline: Baselines (registered as ``none``, ``exponential``, ``mean``, ``pomo``,
    ``rollout``, ``critic``, ``shared``, ``warmup``).
    get_baseline: Build a baseline by name.
    global_batch_mean: Batch mean across processes.

Example:
    >>> baseline = get_baseline("rollout", policy)
    >>> baseline.configure_comparison(env, sample_size=256, seed=1)
    >>> value = baseline.eval(td, reward, env)  # greedy reward of the frozen policy copy
"""

from __future__ import annotations

import copy
import logging
import random
from abc import ABC, abstractmethod
from typing import Any, cast

import numpy as np
import torch
from tensordict import TensorDict, TensorDictBase
from torch import nn

from ...exceptions import ConfigurationError
from .data import BaselineDataset, TensorDictDataset, iterate_batches
from .registry import NCO_BASELINE_REGISTRY, register_nco_baseline

logger = logging.getLogger(__name__)

DEFAULT_ROLLOUT_BATCH_SIZE = 256


def global_batch_mean(reward: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    """Mean reward over the whole batch, across processes when ``torch.distributed`` is initialised.

    Args:
        reward: This process's rewards (detached by the caller when needed).
        dim: Dimension to average over (``None``: all elements), as in ``Tensor.mean``.

    Returns:
        The mean, with ``keepdim=True`` when ``dim`` is given.
    """
    local = reward.mean() if dim is None else reward.mean(dim=dim, keepdim=True)
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return local
    world = torch.distributed.get_world_size()
    if world == 1:
        return local
    total = local.detach().clone()
    torch.distributed.all_reduce(total, op=torch.distributed.ReduceOp.SUM)
    return total / world


class Baseline(nn.Module, ABC):
    """Base class of the baselines.

    Attributes:
        requires_multistart: The baseline is only meaningful with multistart rewards ``[B, S]``.
    """

    requires_multistart: bool = False

    @abstractmethod
    def eval(self, td: TensorDictBase | None, reward: torch.Tensor, env: Any = None) -> torch.Tensor:  # type: ignore[override]
        """Baseline value.

        Args:
            td: Reset state of the batch ``[B]``.
            reward: Rewards ``[B]`` or ``[B, S]``.
            env: Environment.

        Returns:
            Baseline values (same shape as ``reward``, ``[B]`` or a scalar).
        """

    def unwrap_batch(self, batch: Any) -> tuple[Any, torch.Tensor | None]:
        """Split a :class:`BaselineDataset` batch into instances and baseline values.

        Args:
            batch: Batch.

        Returns:
            ``(instances, baseline values or None)``.
        """
        if isinstance(batch, TensorDictBase) and "data" in batch and "baseline" in batch:
            return batch["data"], cast(torch.Tensor, batch["baseline"])
        return batch, None

    def unwrap_dataset(self, dataset: Any) -> Any:
        """The instances of a wrapped dataset.

        Args:
            dataset: Dataset.

        Returns:
            The unwrapped dataset.
        """
        return dataset.dataset if isinstance(dataset, BaselineDataset) else dataset

    def epoch_callback(self, policy: nn.Module, epoch: int, val_dataset: Any = None, env: Any = None) -> None:
        """Hook at the end of each training epoch (no-op by default).

        Args:
            policy: Current policy.
            epoch: Epoch index (0-based).
            val_dataset: Validation dataset.
            env: Environment.
        """

    def wrap_dataset(self, dataset: Any, policy: nn.Module | None = None, env: Any = None) -> Any:
        """Pair the dataset with precomputed baseline values (identity by default).

        Args:
            dataset: Dataset.
            policy: Policy.
            env: Environment.

        Returns:
            The dataset.
        """
        return dataset

    def setup(self, policy: nn.Module) -> None:
        """Bind the baseline to the policy (no-op by default).

        Args:
            policy: Policy.
        """

    def get_learnable_parameters(self) -> list[nn.Parameter]:
        """Parameters the training algorithm must optimise (e.g. a critic).

        Returns:
            Parameters (empty by default).
        """
        return []


@register_nco_baseline("none")
class NoBaseline(Baseline):
    """No baseline (vanilla REINFORCE)."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialise.

        Args:
            kwargs: Ignored.
        """
        super().__init__()

    def eval(self, td: TensorDictBase | None, reward: torch.Tensor, env: Any = None) -> torch.Tensor:  # type: ignore[override]
        """Zeros.

        Args:
            td: Unused.
            reward: Rewards.
            env: Unused.

        Returns:
            ``zeros_like(reward)``.
        """
        return torch.zeros_like(reward)


@register_nco_baseline("exponential")
class ExponentialBaseline(Baseline):
    """Exponential moving average of the batch mean reward.

    Attributes:
        beta: Decay of the moving average.
        running_mean: Current average (None before the first batch).
    """

    def __init__(self, beta: float = 0.8, exp_beta: float | None = None, **kwargs: Any) -> None:
        """Initialise.

        Args:
            beta: Decay factor.
            exp_beta: Alias of ``beta`` (configuration name).
            kwargs: Ignored.
        """
        super().__init__()
        self.beta = exp_beta if exp_beta is not None else beta
        self.running_mean: torch.Tensor | None = None

    def eval(self, td: TensorDictBase | None, reward: torch.Tensor, env: Any = None) -> torch.Tensor:  # type: ignore[override]
        """Update the average with this batch and return it.

        Args:
            td: Unused.
            reward: Rewards.
            env: Unused.

        Returns:
            The running mean expanded to ``reward``'s shape.
        """
        batch_mean = global_batch_mean(reward.detach())
        if self.running_mean is None:
            self.running_mean = batch_mean
        else:
            self.running_mean = self.beta * self.running_mean + (1 - self.beta) * batch_mean
        return self.running_mean.expand_as(reward)


@register_nco_baseline("mean")
class MeanBaseline(Baseline):
    """Mean reward of the current batch (per start column for ``[B, S]`` rewards)."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialise.

        Args:
            kwargs: Ignored.
        """
        super().__init__()

    def eval(self, td: TensorDictBase | None, reward: torch.Tensor, env: Any = None) -> torch.Tensor:  # type: ignore[override]
        """Batch mean.

        Args:
            td: Unused.
            reward: Rewards ``[B]`` or ``[B, S]``.
            env: Unused.

        Returns:
            The mean over dim 0 expanded to ``reward``'s shape.
        """
        if reward.dim() > 1:
            return global_batch_mean(reward, dim=0).expand_as(reward)
        return global_batch_mean(reward).expand_as(reward)


@register_nco_baseline("pomo")
class POMOBaseline(Baseline):
    """Shared multistart baseline: the mean reward over the starts of the same instance.

    Used with multistart decoding (``[B, S]`` rewards), as in "POMO: Policy Optimization with Multiple Optima
    for Reinforcement Learning" (2020, arXiv:2010.16011).
    """

    requires_multistart = True

    def __init__(self, **kwargs: Any) -> None:
        """Initialise.

        Args:
            kwargs: Ignored.
        """
        super().__init__()

    def eval(self, td: TensorDictBase | None, reward: torch.Tensor, env: Any = None) -> torch.Tensor:  # type: ignore[override]
        """Mean over the starts.

        Args:
            td: Unused.
            reward: Rewards ``[B, S]`` (``[B]`` falls back to the batch mean).
            env: Unused.

        Returns:
            Baseline of ``reward``'s shape (a scalar for ``[B]``).
        """
        if reward.dim() > 1:
            return reward.mean(dim=1, keepdim=True).expand_as(reward)
        return reward.mean()


def _rank0_decision(flag: bool) -> bool:
    """Rank 0's ``flag`` on every process (the local flag when not distributed).

    Args:
        flag: Local decision.

    Returns:
        The shared decision.
    """
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return flag
    if torch.distributed.get_world_size() == 1:
        return flag
    payload = [flag]
    torch.distributed.broadcast_object_list(payload, src=0)
    return bool(payload[0])


def _policy_device(policy: nn.Module) -> torch.device:
    """Device of the policy's first parameter (CPU without parameters).

    Args:
        policy: Policy.

    Returns:
        The device.
    """
    param = next(iter(policy.parameters()), None)
    return param.device if param is not None else torch.device("cpu")


def _is_reset_state(td: TensorDictBase) -> bool:
    """Whether ``td`` is already a reset state (has an action mask).

    Args:
        td: Instances or state.

    Returns:
        True for a reset state.
    """
    return "action_mask" in td


@register_nco_baseline("rollout")
class RolloutBaseline(Baseline):
    """Greedy rollout of a frozen policy copy, replaced when the current policy is significantly better.

    From "Attention, Learn to Solve Routing Problems!" (2018, arXiv:1803.08475). At the end of every
    ``update_every``-th epoch the current policy and the frozen copy decode a private comparison pool greedily;
    when the current policy's mean reward is higher and a one-sided paired t-test gives ``p < bl_alpha``, the copy
    is replaced and a fresh pool is drawn.

    Attributes:
        update_every: Epochs between comparisons.
        bl_alpha: Significance level of the t-test.
        baseline_policy: Frozen greedy policy copy.
        comparison_dataset: Private comparison pool.
        comparison_env: Environment of the pool (deep copy of the training env).
        comparison_seed: Seed of the first pool.
        comparison_generation: Number of pools drawn after the first (the pool seed is ``seed + generation``).
        comparison_size: Pool size.
        rollout_batch_size: Batch size of dataset rollouts.
    """

    comparison_env: Any

    def __init__(
        self,
        policy: nn.Module | None = None,
        update_every: int = 1,
        bl_alpha: float = 0.05,
        rollout_batch_size: int = DEFAULT_ROLLOUT_BATCH_SIZE,
        **kwargs: Any,
    ) -> None:
        """Initialise.

        Args:
            policy: Policy to copy as the first baseline policy.
            update_every: Epochs between comparisons.
            bl_alpha: Significance level.
            rollout_batch_size: Batch size of dataset rollouts.
            kwargs: Ignored.
        """
        super().__init__()
        self.update_every = update_every
        self.bl_alpha = bl_alpha
        self.rollout_batch_size = rollout_batch_size
        self.comparison_dataset: TensorDictDataset | None = None
        object.__setattr__(self, "comparison_env", None)  # runtime state, not a child module
        self.comparison_seed = 0
        self.comparison_generation = 0
        self.comparison_size = 0
        self._comparison_restored = False
        self.baseline_policy: nn.Module | None = None
        if policy is not None:
            self.setup(policy)

    def setup(self, policy: nn.Module) -> None:
        """Freeze a deep copy of ``policy`` as the baseline policy.

        Args:
            policy: Policy.
        """
        self.baseline_policy = copy.deepcopy(policy)
        self.baseline_policy.eval()
        for param in self.baseline_policy.parameters():
            param.requires_grad = False

    def configure_comparison(self, env: Any, sample_size: int, seed: int = 0) -> None:
        """Create the private comparison pool from the training distribution.

        Calling it again keeps the existing pool (a new training distribution needs a new baseline).

        Args:
            env: Training environment (deep-copied).
            sample_size: Pool size (at least 2).
            seed: Seed of the first pool.

        Raises:
            ConfigurationError: If ``sample_size < 2``.
        """
        if sample_size < 2:
            raise ConfigurationError("Rollout comparison requires at least two instances")
        if self.comparison_env is not None:
            return
        object.__setattr__(self, "comparison_env", copy.deepcopy(env))
        if not self._comparison_restored:
            self.comparison_size = sample_size
            self.comparison_seed = int(seed)
            self.comparison_generation = 0
        self.comparison_dataset = self._generate_comparison(self.comparison_generation)

    def get_extra_state(self) -> dict[str, int]:
        """Pool identity for checkpoints (the instances are regenerated from it).

        Returns:
            ``seed``, ``generation`` and ``size``.
        """
        return {"seed": self.comparison_seed, "generation": self.comparison_generation, "size": self.comparison_size}

    def set_extra_state(self, state: dict[str, int]) -> None:
        """Restore the pool identity; the pool is regenerated once the environment is configured.

        Args:
            state: Output of :meth:`get_extra_state`.
        """
        if state.get("size", 0) >= 2:
            self.comparison_seed = state["seed"]
            self.comparison_generation = state["generation"]
            self.comparison_size = state["size"]
            self.comparison_dataset = None
            self._comparison_restored = True

    def _generate_comparison(self, generation: int) -> TensorDictDataset:
        """Draw a pool reproducibly without consuming the training generator's RNG streams.

        Args:
            generation: Pool generation.

        Returns:
            The pool.
        """
        generator = copy.deepcopy(self.comparison_env.generator)
        seed = self.comparison_seed + generation
        if hasattr(generator, "rng"):
            generator.rng = np.random.default_rng(seed)
        if isinstance(getattr(generator, "generator", None), torch.Generator):
            device = generator.generator.device
            generator.generator = torch.Generator(device=device).manual_seed(seed)
        py_state, np_state = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                random.seed(seed)
                np.random.seed(seed % (2**32))
                data = generator(batch_size=[self.comparison_size])
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
        return TensorDictDataset(cast(TensorDict, data))

    def train(self, mode: bool = True) -> RolloutBaseline:
        """Set the mode, keeping the baseline policy in eval mode.

        Args:
            mode: Training mode.

        Returns:
            Self.
        """
        super().train(mode)
        if self.baseline_policy is not None:
            self.baseline_policy.eval()
        return self

    @staticmethod
    def _invoke_greedy(policy: nn.Module, td: TensorDictBase, env: Any) -> dict[str, Any]:
        """Greedy decoding of a batch.

        Args:
            policy: Policy.
            td: Instances or reset state.
            env: Environment.

        Returns:
            Policy output.

        Raises:
            ConfigurationError: Without an environment.
        """
        if env is None:
            raise ConfigurationError("RolloutBaseline needs the environment")
        state = td if _is_reset_state(td) else env.reset(td)
        return cast(dict[str, Any], policy(state, env, strategy="greedy"))

    def _rollout(self, policy: nn.Module, td_or_dataset: Any, env: Any = None) -> torch.Tensor:
        """Greedy rewards of a batch or of a whole dataset.

        Args:
            policy: Policy.
            td_or_dataset: TensorDict or :class:`TensorDictDataset`.
            env: Environment.

        Returns:
            Rewards ``[N]``.
        """
        was_training = policy.training
        policy.eval()
        device = _policy_device(policy)
        try:
            with torch.no_grad():
                if isinstance(td_or_dataset, TensorDictDataset):
                    rewards = [
                        self._invoke_greedy(policy, batch.to(device), env)["reward"].cpu()
                        for batch in iterate_batches(td_or_dataset, self.rollout_batch_size)
                    ]
                    return torch.cat(rewards) if rewards else torch.zeros(0)
                return cast(torch.Tensor, self._invoke_greedy(policy, td_or_dataset.to(device), env)["reward"])
        finally:
            policy.train(was_training)

    def wrap_dataset(self, dataset: Any, policy: nn.Module | None = None, env: Any = None) -> Any:
        """Pair ``dataset`` with the frozen policy's greedy rewards.

        Args:
            dataset: :class:`TensorDictDataset`.
            policy: Fallback policy before :meth:`setup`.
            env: Environment (without one the dataset is returned unchanged).

        Returns:
            A :class:`BaselineDataset` (or ``dataset``).
        """
        dataset = self.unwrap_dataset(dataset)
        p = self.baseline_policy if self.baseline_policy is not None else policy
        if env is None or p is None or not isinstance(dataset, TensorDictDataset):
            return dataset
        return BaselineDataset(dataset, self._rollout(p, dataset, env).view(-1, 1))

    def eval(self, td: TensorDictBase | None, reward: torch.Tensor, env: Any = None) -> torch.Tensor:  # type: ignore[override]
        """Greedy reward of the frozen policy on this batch.

        Args:
            td: Reset state ``[B]``.
            reward: Rewards (shape fallback without a baseline policy).
            env: Environment.

        Returns:
            ``[B]`` (zeros like ``reward`` before :meth:`setup`).

        Raises:
            ConfigurationError: Without ``td``.
        """
        if self.baseline_policy is None:
            return torch.zeros_like(reward)
        if td is None:
            raise ConfigurationError("RolloutBaseline.eval needs the batch TensorDict")
        return self._rollout(self.baseline_policy, td, env).to(reward.device)

    def epoch_callback(self, policy: nn.Module, epoch: int, val_dataset: Any = None, env: Any = None) -> None:
        """Replace the frozen policy when ``policy`` is significantly better on the comparison pool.

        Args:
            policy: Current policy.
            epoch: Epoch index (0-based).
            val_dataset: Unused (validation never decides promotion).
            env: Unused (the pool has its own environment).
        """
        from scipy import stats  # scipy ships with scikit-learn; only this method needs it

        if (epoch + 1) % self.update_every != 0:
            return
        if self.comparison_dataset is None and self.comparison_env is not None and self._comparison_restored:
            self.comparison_dataset = self._generate_comparison(self.comparison_generation)
        if self.comparison_dataset is None or self.comparison_env is None or self.baseline_policy is None:
            logger.warning("Skipping rollout promotion: comparison pool or baseline is not initialised")
            return
        candidate = self._rollout(policy, self.comparison_dataset, self.comparison_env).reshape(-1)
        reference = self._rollout(self.baseline_policy, self.comparison_dataset, self.comparison_env).reshape(-1)
        promote, p_val = False, float("nan")
        candidate_mean = reference_mean = float("nan")
        if (
            candidate.shape != reference.shape
            or candidate.numel() != self.comparison_size
            or not torch.isfinite(candidate).all()
            or not torch.isfinite(reference).all()
        ):
            logger.warning("Skipping rollout promotion: invalid paired rewards")
        else:
            candidate_mean, reference_mean = candidate.mean().item(), reference.mean().item()
            if candidate_mean > reference_mean:
                _, p_val = stats.ttest_rel(candidate.cpu().numpy(), reference.cpu().numpy())
                promote = bool(np.isfinite(p_val) and p_val / 2 < self.bl_alpha)
        promote = _rank0_decision(promote)
        self.last_comparison = {"candidate": candidate_mean, "baseline": reference_mean, "p": p_val / 2}
        if promote:
            next_generation = self.comparison_generation + 1
            dataset = self._generate_comparison(next_generation)
            self.setup(policy)
            self.comparison_dataset = dataset
            self.comparison_generation = next_generation
            logger.info("Update baseline: %.4f -> %.4f (p=%.4f)", reference_mean, candidate_mean, p_val / 2)


class _CriticBaselineBase(Baseline):
    """Shared code of the critic baselines.

    Attributes:
        critic: Value network ``critic(td) -> [B, 1]``.
    """

    def __init__(self, critic: nn.Module | None = None, **critic_kwargs: Any) -> None:
        """Initialise.

        Args:
            critic: Value network (built in :meth:`setup` when None).
            critic_kwargs: Arguments of the critic built in :meth:`setup`.
        """
        super().__init__()
        self.critic = critic
        self.critic_kwargs = critic_kwargs

    def eval(self, td: TensorDictBase | None, reward: torch.Tensor, env: Any = None) -> torch.Tensor:  # type: ignore[override]
        """Critic value of the batch (keeps the graph so the critic can be trained).

        Args:
            td: Reset state ``[B]``.
            reward: Rewards (shape fallback without a critic).
            env: Unused.

        Returns:
            ``[B]``.

        Raises:
            ConfigurationError: Without ``td``.
        """
        if self.critic is None:
            return torch.zeros_like(reward)
        if td is None:
            raise ConfigurationError(f"{type(self).__name__}.eval needs the batch TensorDict")
        return cast(torch.Tensor, self.critic(td.to(_policy_device(self.critic)))).squeeze(-1)

    def get_learnable_parameters(self) -> list[nn.Parameter]:
        """The critic's parameters.

        Returns:
            Parameters.
        """
        return list(self.critic.parameters()) if self.critic is not None else []


_CRITIC_KWARGS = {
    "embed_dim",
    "hidden_dim",
    "n_layers",
    "n_heads",
    "normalization",
    "dropout_rate",
    "aggregation",
    "env_name",
}


@register_nco_baseline("critic")
class CriticBaseline(_CriticBaselineBase):
    """Learned critic ``V(s)`` with its own encoder (a :class:`~src.models.nco.common.CriticNetwork`)."""

    def __init__(self, critic: nn.Module | None = None, **kwargs: Any) -> None:
        """Initialise.

        Args:
            critic: Value network; when None, :meth:`setup` builds a ``CriticNetwork`` for the policy's problem.
            kwargs: ``CriticNetwork`` arguments (``embed_dim``, ``hidden_dim``, ``n_layers``, ``n_heads``,
                ``normalization``, ``dropout_rate``, ``env_name``); others are ignored.
        """
        super().__init__(critic, **{k: v for k, v in kwargs.items() if k in _CRITIC_KWARGS})

    def setup(self, policy: nn.Module) -> None:
        """Build a critic for the policy's problem when none was given.

        Args:
            policy: Policy (its ``env_name`` and ``embed_dim`` are the defaults).
        """
        if self.critic is not None:
            return
        from ...models.nco.common import CriticNetwork

        kwargs = dict(self.critic_kwargs)
        env_name = kwargs.pop("env_name", getattr(policy, "env_name", None))
        if env_name is None:
            logger.warning("CriticBaseline: policy has no env_name; the baseline stays zero")
            return
        kwargs.setdefault("embed_dim", getattr(policy, "embed_dim", 128))
        self.critic = CriticNetwork(env_name, **kwargs).to(_policy_device(policy))


@register_nco_baseline("shared")
class SharedBaseline(_CriticBaselineBase):
    """Critic whose backbone is a copy of the actor's encoder (``create_critic_from_actor``)."""

    def __init__(self, critic: nn.Module | None = None, **kwargs: Any) -> None:
        """Initialise.

        Args:
            critic: Pre-built critic; when None, :meth:`setup` builds one from the policy's encoder.
            kwargs: ``CriticNetwork`` arguments of the built critic (``hidden_dim``, ``aggregation``, ...); others
                are ignored.
        """
        super().__init__(critic, **{k: v for k, v in kwargs.items() if k in _CRITIC_KWARGS})

    def setup(self, policy: nn.Module) -> None:
        """Build the critic from the actor's encoder.

        Args:
            policy: Actor with an ``encoder``.
        """
        if self.critic is not None:
            return
        from ...models.nco.common import create_critic_from_actor

        self.critic = create_critic_from_actor(policy, **self.critic_kwargs)


@register_nco_baseline("warmup")
class WarmupBaseline(Baseline):
    """Blend from an exponential baseline to a target baseline over the first epochs.

    Attributes:
        baseline: Target baseline.
        warmup_epochs: Epochs of the blend.
        warmup_baseline: Exponential baseline used at the start.
        alpha: Weight of the target baseline (0 -> 1).
    """

    def __init__(
        self,
        baseline: Baseline,
        warmup_epochs: int = 1,
        bl_warmup_epochs: int | None = None,
        beta: float = 0.8,
        exp_beta: float | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialise.

        Args:
            baseline: Target baseline.
            warmup_epochs: Epochs of the blend.
            bl_warmup_epochs: Alias of ``warmup_epochs``.
            beta: Decay of the exponential baseline.
            exp_beta: Alias of ``beta``.
            kwargs: Ignored.
        """
        super().__init__()
        self.baseline = baseline
        self.warmup_epochs = bl_warmup_epochs if bl_warmup_epochs is not None else warmup_epochs
        self.warmup_baseline = ExponentialBaseline(beta=beta, exp_beta=exp_beta)
        self.alpha = 0.0
        self.requires_multistart = baseline.requires_multistart

    def configure_comparison(self, env: Any, sample_size: int, seed: int = 0) -> None:
        """Forward the comparison pool setup to a rollout target.

        Args:
            env: Environment.
            sample_size: Pool size.
            seed: Pool seed.
        """
        configure = getattr(self.baseline, "configure_comparison", None)
        if configure is not None:
            configure(env, sample_size, seed)

    def setup(self, policy: nn.Module) -> None:
        """Set up the target baseline.

        Args:
            policy: Policy.
        """
        self.baseline.setup(policy)

    def eval(self, td: TensorDictBase | None, reward: torch.Tensor, env: Any = None) -> torch.Tensor:  # type: ignore[override]
        """``alpha * target + (1 - alpha) * exponential``.

        Args:
            td: Reset state.
            reward: Rewards.
            env: Environment.

        Returns:
            Blended baseline.
        """
        if self.alpha >= 1.0:
            return self.baseline.eval(td, reward, env)
        if self.alpha <= 0.0:
            return self.warmup_baseline.eval(td, reward, env)
        v_target = self.baseline.eval(td, reward, env)
        v_warmup = self.warmup_baseline.eval(td, reward, env)
        if v_target.dim() < v_warmup.dim():
            v_target = v_target.reshape(*v_target.shape, *([1] * (v_warmup.dim() - v_target.dim())))
        return self.alpha * v_target + (1 - self.alpha) * v_warmup

    def unwrap_batch(self, batch: Any) -> tuple[Any, torch.Tensor | None]:
        """Unwrap with the target baseline.

        Args:
            batch: Batch.

        Returns:
            ``(instances, baseline values or None)``.
        """
        return self.baseline.unwrap_batch(batch)

    def wrap_dataset(self, dataset: Any, policy: nn.Module | None = None, env: Any = None) -> Any:
        """Wrap with the target baseline once the warmup is over.

        Args:
            dataset: Dataset.
            policy: Policy.
            env: Environment.

        Returns:
            The (wrapped) dataset.
        """
        if self.alpha >= 1.0:
            return self.baseline.wrap_dataset(dataset, policy, env)
        return self.unwrap_dataset(dataset)

    def epoch_callback(self, policy: nn.Module, epoch: int, val_dataset: Any = None, env: Any = None) -> None:
        """Advance ``alpha`` and run the target's callback.

        Args:
            policy: Policy.
            epoch: Epoch index (0-based).
            val_dataset: Validation dataset.
            env: Environment.
        """
        self.baseline.epoch_callback(policy, epoch, val_dataset, env)
        self.alpha = (epoch + 1) / float(self.warmup_epochs) if epoch < self.warmup_epochs else 1.0

    def get_learnable_parameters(self) -> list[nn.Parameter]:
        """The target's learnable parameters.

        Returns:
            Parameters.
        """
        return self.baseline.get_learnable_parameters()


def get_baseline(name: str | Baseline, policy: nn.Module | None = None, **kwargs: Any) -> Baseline:
    """Build the baseline registered as ``name`` and bind it to ``policy``.

    Args:
        name: Baseline name (``none``, ``exponential``, ``mean``, ``pomo``, ``rollout``, ``critic``, ``shared``)
            or a ready baseline (only :meth:`Baseline.setup` is called).
        policy: Policy passed to :meth:`Baseline.setup`.
        kwargs: Constructor arguments.

    Returns:
        The baseline.

    Raises:
        ConfigurationError: For an unknown name or ``"warmup"`` (wrap a baseline with :class:`WarmupBaseline`).
    """
    if isinstance(name, Baseline):
        baseline = name
    else:
        key = name.lower()
        if key == "warmup" or key not in NCO_BASELINE_REGISTRY.list_available():
            raise ConfigurationError(
                f"Unknown baseline {name!r}. Available: {[n for n in NCO_BASELINE_REGISTRY.list_available() if n != 'warmup']}"
            )
        kwargs.pop("policy", None)
        baseline = cast(Baseline, NCO_BASELINE_REGISTRY.get(key)(**kwargs))
    if policy is not None:
        baseline.setup(policy)
    return baseline


__all__ = [
    "DEFAULT_ROLLOUT_BATCH_SIZE",
    "Baseline",
    "CriticBaseline",
    "ExponentialBaseline",
    "MeanBaseline",
    "NoBaseline",
    "POMOBaseline",
    "RolloutBaseline",
    "SharedBaseline",
    "WarmupBaseline",
    "get_baseline",
    "global_batch_mean",
]
