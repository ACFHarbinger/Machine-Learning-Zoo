"""POMO: REINFORCE with multistart decoding and the shared (mean over starts) baseline.

Adapted from WSmart-Route ``logic/src/pipeline/learning/core/pomo.py``. Algorithm from "POMO: Policy Optimization
with Multiple Optima for Reinforcement Learning" (2020, arXiv:2010.16011). Every training instance is decoded
``S`` times by sampling, each trajectory forced to start at a different node, and the advantage of a trajectory is
its reward minus the mean reward of the ``S`` trajectories of the same instance::

    A[b, s] = R[b, s] - mean_s R[b, s]
    loss = -mean(A.detach() * log p[b, s]) - entropy_weight * mean(entropy)

Training metrics report the best start of each instance as ``reward`` (as upstream's rollout does) and the mean over
all trajectories as ``baseline``.

Augmentation: as upstream, the constructor builds a :class:`~src.pipeline.nco.augmentation.StateAugmentation`
(``num_augment`` copies, ``"dihedral8"`` by default) but the training loss does not use it; upstream's POMO never
applied it (only Sym-NCO augments its training batches). The port exposes it for inference through
:meth:`POMO.evaluate_augmented` (the POMO paper's x8 instance augmentation: best over augmentations and starts,
the reduction of upstream Sym-NCO's validation step). :meth:`POMO.validate` stays the plain greedy validation of
upstream.

Differences from upstream (interface level):

* The starts are distinct: the zoo's :class:`~src.models.nco.common.autoregressive.policy.AutoregressivePolicy`
  forces start ``s`` to ``env.select_start_nodes`` whenever ``num_starts > 1``. Upstream's fallback passed
  ``start_nodes=None``, so its "starts" were independent samples from the same first node distribution.
  ``select_start_nodes`` cycles over the customers feasible at the first step, so a start repeats when fewer are
  feasible than ``num_starts`` (e.g. pdp with the default ``S = N``: only the ``N / 2`` pickups are feasible, so each
  appears twice).
* ``mandatory_starts_only`` and the start selection by the largest per-node quantity are waste-collection specific
  and not ported.

Attributes:
    POMO: The algorithm (registered as ``"pomo"``).
    augmented_evaluate: Best-of (augmentations x starts) evaluation.

Example:
    >>> algo = POMO(env, policy, optimizer_kwargs={"lr": 1e-4})
    >>> metrics = algo.train_step(env.generator(batch_size=[64]))
"""

from __future__ import annotations

import time
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from .augmentation import AugmentFn, StateAugmentation
from .data import TensorDictDataset, iterate_batches
from .registry import register_nco_algorithm
from .reinforce import REINFORCE


@torch.no_grad()
def augmented_evaluate(
    policy: nn.Module,
    env: Any,
    data: TensorDictBase | TensorDictDataset,
    augmentation: StateAugmentation | None,
    num_starts: int | None = None,
    strategy: str = "multistart_greedy",
    batch_size: int = 256,
) -> dict[str, Any]:
    """Decode every augmented copy with every start and keep the best solution of each instance.

    The reduction (max over starts, then over augmentations) is the validation step of WSmart-Route
    ``logic/src/pipeline/learning/core/symnco.py``.

    Args:
        policy: Policy (put in eval mode during the call).
        env: Environment.
        data: Instances ``[N]``.
        augmentation: Augmentation (None: no augmentation).
        num_starts: Starts per copy (default ``env.get_num_starts``).
        strategy: Multistart strategy.
        batch_size: Instances per decoding batch (before augmentation).

    Returns:
        ``reward`` ``[N]`` (best training reward), ``cost`` ``[N]`` (``env.evaluate`` cost of the best solution on the
        original instance), ``actions`` ``[N, L]``, ``valid`` ``[N]``, ``mean_reward``, ``mean_cost`` and
        ``duration``.
    """
    dataset = data if isinstance(data, TensorDictDataset) else TensorDictDataset(data)
    num_augment = augmentation.num_augment if augmentation is not None else 1
    was_training = policy.training
    policy.eval()
    rewards: list[torch.Tensor] = []
    costs: list[torch.Tensor] = []
    valid: list[torch.Tensor] = []
    actions: list[torch.Tensor] = []
    start = time.perf_counter()
    try:
        for batch in iterate_batches(dataset, batch_size):
            td = env.reset(batch)
            bs = td.batch_size[0]
            starts = int(num_starts) if num_starts is not None else int(env.get_num_starts(td))
            td_in = augmentation(td) if augmentation is not None else td
            out = policy(td_in, env, strategy=strategy, num_starts=starts)
            reward = cast(torch.Tensor, out["reward"]).view(bs, num_augment * starts)
            best_reward, best = reward.max(dim=-1)
            acts = cast(torch.Tensor, out["actions"])
            best_actions = acts.view(bs, num_augment * starts, -1)[torch.arange(bs, device=acts.device), best]
            evaluation = env.evaluate(batch, best_actions)
            rewards.append(best_reward.cpu())
            costs.append(evaluation["cost"].cpu())
            valid.append(evaluation["valid"].cpu())
            actions.append(best_actions.cpu())
    finally:
        policy.train(was_training)
    width = max(a.size(1) for a in actions)
    padded = [torch.nn.functional.pad(a, (0, width - a.size(1))) for a in actions]
    reward_all = torch.cat(rewards)
    cost = torch.cat(costs).to(reward_all.dtype)
    return {
        "reward": reward_all,
        "cost": cost,
        "actions": torch.cat(padded),
        "valid": torch.cat(valid),
        "mean_reward": float(reward_all.mean()),
        "mean_cost": float(cost.mean()),
        "duration": time.perf_counter() - start,
    }


@register_nco_algorithm("pomo")
class POMO(REINFORCE):
    """POMO training: multistart sampling with the mean-over-starts shared baseline.

    Attributes:
        num_augment: Augmented copies for :meth:`evaluate_augmented`.
        augment_fn: Augmentation name or callable.
        augmentation: The augmentation (None when ``num_augment <= 1``).
    """

    def __init__(
        self,
        env: Any,
        policy: nn.Module,
        num_augment: int = 8,
        augment_fn: str | AugmentFn = "dihedral8",
        first_aug_identity: bool = True,
        num_starts: int | None = None,
        augment_seed: int = 0,
        **kwargs: Any,
    ) -> None:
        """Build the algorithm.

        Args:
            env: Routing environment.
            policy: Policy (must support multistart decoding).
            num_augment: Augmented copies (upstream default 8).
            augment_fn: ``"dihedral8"`` (upstream default), ``"symmetric"`` or a callable.
            first_aug_identity: Keep copy 0 of every instance unchanged.
            num_starts: Starts per instance (default ``env.get_num_starts``).
            augment_seed: Seed of the random augmentation transforms.
            kwargs: :class:`REINFORCE` arguments; ``baseline`` is forced to ``"none"`` (the shared baseline is
                computed in :meth:`calculate_loss`, as upstream).
        """
        kwargs["baseline"] = "none"
        super().__init__(env, policy, num_starts=num_starts, **kwargs)
        self.num_augment = num_augment
        self.augment_fn = augment_fn
        self.augmentation: StateAugmentation | None = (
            StateAugmentation(
                num_augment=num_augment, augment_fn=augment_fn, first_aug_identity=first_aug_identity, seed=augment_seed
            )
            if num_augment > 1
            else None
        )

    def _resolve_starts(self, td: TensorDictBase) -> int:
        """Training starts per instance (``num_starts`` or ``env.get_num_starts``).

        Args:
            td: Reset state.

        Returns:
            Number of starts.
        """
        if self.num_starts is not None:
            return int(self.num_starts)
        return int(self.env.get_num_starts(td))

    def rollout(self, td: TensorDictBase, phase: str = "train") -> dict[str, Any]:
        """Multistart sampling in training; the base greedy decoding otherwise.

        Args:
            td: Reset state ``[B]``.
            phase: ``"train"``, ``"val"`` or ``"test"``.

        Returns:
            In training: the best start's ``reward``, ``log_likelihood`` and ``actions`` ``[B]``, all starts'
            ``reward_all`` / ``log_likelihood_all`` ``[B, S]``, ``entropy`` ``[B * S]`` and ``num_starts``.
        """
        if phase != "train":
            return super().rollout(td, phase)
        bs = td.batch_size[0]
        num_starts = self._resolve_starts(td)
        strategy = self.train_strategy if self.train_strategy.startswith("multistart") else "multistart_sampling"
        out = self.policy(td, self.env, strategy=strategy, num_starts=num_starts)
        reward = cast(torch.Tensor, out["reward"]).reshape(bs, num_starts)
        log_likelihood = cast(torch.Tensor, out["log_likelihood"]).reshape(bs, num_starts)
        best = reward.argmax(dim=-1)
        rows = torch.arange(bs, device=reward.device)
        acts = cast(torch.Tensor, out["actions"])
        result: dict[str, Any] = {
            "reward": reward[rows, best],
            "log_likelihood": log_likelihood[rows, best],
            "actions": acts.reshape(bs, num_starts, *acts.shape[1:])[rows, best],
            "reward_all": reward,
            "log_likelihood_all": log_likelihood,
            "num_starts": num_starts,
        }
        if "entropy" in out:
            result["entropy"] = out["entropy"]
        return result

    def calculate_loss(
        self,
        td: TensorDictBase,
        out: dict[str, Any],
        env: Any = None,
        baseline_val: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """POMO loss with the mean reward of an instance's starts as the shared baseline.

        Args:
            td: Reset state (unused).
            out: Output of :meth:`rollout` (``reward_all``, ``log_likelihood_all``).
            env: Unused.
            baseline_val: Unused (the baseline is the mean over the starts).

        Returns:
            ``(loss, metrics)``.
        """
        reward = cast(torch.Tensor, out["reward_all"])
        log_likelihood = cast(torch.Tensor, out["log_likelihood_all"])
        shared = reward.mean(dim=-1, keepdim=True)
        advantage = reward - shared
        weight = advantage.detach()
        if self.advantage_scaler is not None:
            weight = self.advantage_scaler(weight)
        if self.normalize_advantage and weight.numel() > 1:
            weight = weight / weight.std().clamp_min(1e-8)
        policy_loss = -(weight * log_likelihood).mean()
        loss = policy_loss
        metrics: dict[str, torch.Tensor] = {
            "policy_loss": policy_loss.detach(),
            "advantage": advantage.abs().mean().detach(),
            "baseline": reward.mean().detach(),
            "reward": cast(torch.Tensor, out["reward"]).mean().detach(),
            "log_likelihood": log_likelihood.mean().detach(),
        }
        if self.entropy_weight > 0 and "entropy" in out:
            entropy = cast(torch.Tensor, out["entropy"]).mean()
            loss = loss - self.entropy_weight * entropy
            metrics["entropy"] = entropy.detach()
        return loss, metrics

    def evaluate_augmented(
        self,
        data: TensorDictBase | TensorDictDataset,
        num_starts: int | None = None,
        strategy: str = "multistart_greedy",
        batch_size: int = 256,
    ) -> dict[str, Any]:
        """Inference with instance augmentation: best over the augmented copies and the starts.

        Args:
            data: Instances.
            num_starts: Starts per copy (default :attr:`num_starts`, else ``env.get_num_starts``).
            strategy: Multistart strategy.
            batch_size: Instances per decoding batch.

        Returns:
            See :func:`augmented_evaluate`.
        """
        return augmented_evaluate(
            self.policy,
            self.env,
            data,
            self.augmentation,
            num_starts=num_starts if num_starts is not None else self.num_starts,
            strategy=strategy,
            batch_size=batch_size,
        )


__all__ = ["POMO", "augmented_evaluate"]
