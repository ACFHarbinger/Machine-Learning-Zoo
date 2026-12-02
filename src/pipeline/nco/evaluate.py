"""Evaluation of an NCO policy: greedy, best-of-N sampling, multistart or beam search, with the gap to a reference.

Costs come from the environment's problem-level evaluator, ``env.evaluate(instances, actions)["cost"]`` (lower is
better for every problem). This matters for PCTSP: its RL training reward (ported unchanged from upstream) counts the
penalties twice, so ``-reward`` is not the literature cost there. For TSP, CVRP and OP the two agree. An environment
without ``evaluate`` falls back to ``cost = -reward``. The gap of an instance is ``(cost - reference_cost) / |reference_cost|``: 0 when the policy matches the
reference, positive when it is worse.

Attributes:
    EVAL_STRATEGIES: Strategies accepted by :func:`evaluate_policy`.
    evaluate_policy: Decode a dataset and report rewards, costs, validity and gap.
    optimality_gap: Per-instance gap.

Example:
    >>> res = evaluate_policy(policy, env, instances, strategy="multistart_greedy", reference_cost=ref)
    >>> res["mean_gap"], res["valid"].all()
"""

from __future__ import annotations

import time
from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase
from torch import nn

from ...exceptions import ConfigurationError
from ...models.nco.common.decoding import batchify
from .data import TensorDictDataset, iterate_batches

EVAL_STRATEGIES = ("greedy", "sampling", "multistart_greedy", "multistart_sampling", "beam_search")


def optimality_gap(cost: torch.Tensor, reference_cost: torch.Tensor) -> torch.Tensor:
    """``(cost - reference) / |reference|`` per instance.

    Args:
        cost: Costs ``[N]``.
        reference_cost: Reference costs ``[N]``.

    Returns:
        Gaps ``[N]`` (``nan`` where the reference is 0).
    """
    ref = reference_cost.to(cost.dtype).to(cost.device)
    return torch.where(ref != 0, (cost - ref) / ref.abs(), torch.full_like(cost, float("nan")))


def _pad_cat(chunks: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate action chunks of different lengths, padding with 0 (the depot).

    Args:
        chunks: ``[n_i, L_i]`` tensors.

    Returns:
        ``[sum n_i, max L_i]``.
    """
    width = max(c.size(1) for c in chunks)
    return torch.cat([nn.functional.pad(c, (0, width - c.size(1))) for c in chunks], dim=0)


@torch.no_grad()
def _decode(
    policy: nn.Module, env: Any, td: TensorDictBase, strategy: str, num_samples: int, **decode_kwargs: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode one batch, keeping the best solution of each instance.

    Args:
        policy: Policy.
        env: Environment.
        td: Reset state ``[B]``.
        strategy: Evaluation strategy.
        num_samples: Samples per instance (``sampling``) or beam width (``beam_search``).
        decode_kwargs: Extra policy options.

    Returns:
        ``(reward [B], actions [B, L])``.
    """
    batch = td.batch_size[0]
    if strategy == "greedy":
        out = policy(td, env, strategy="greedy", **decode_kwargs)
    elif strategy == "sampling":
        rows = cast(TensorDict, batchify(td, num_samples))
        out = policy(rows, env, strategy="sampling", **decode_kwargs)
        if num_samples > 1:
            best = out["reward"].view(batch, num_samples).argmax(dim=1)
            flat = torch.arange(batch, device=best.device) * num_samples + best
            return out["reward"][flat], out["actions"][flat]
    elif strategy.startswith("multistart"):
        out = policy(td, env, strategy=strategy, select_best=True, **decode_kwargs)
    elif strategy == "beam_search":
        out = policy(td, env, strategy="beam_search", beam_width=num_samples, **decode_kwargs)
    else:
        raise ConfigurationError(f"Unknown evaluation strategy {strategy!r}; use one of {EVAL_STRATEGIES}")
    return out["reward"], out["actions"]


@torch.no_grad()
def _cost_and_validity(
    env: Any, instances: TensorDictBase, actions: torch.Tensor, reward: torch.Tensor, check: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Problem-level cost (and validity) of decoded solutions from one ``env.evaluate`` replay.

    Args:
        env: Environment.
        instances: Instances ``[B]``.
        actions: Solutions ``[B, L]``.
        reward: Policy rewards ``[B]`` (fallback: ``cost = -reward``).
        check: Also return the validity flags.

    Returns:
        ``(cost [B], valid [B] or None)``; lower cost is better.
    """
    evaluate = getattr(env, "evaluate", None)
    out = evaluate(instances, actions) if evaluate is not None else None
    cost = out.get("cost") if isinstance(out, dict) else None
    cost = -reward if cost is None else cast(torch.Tensor, cost).reshape(-1).to(reward.device)
    if not check:
        return cost, None
    valid = out.get("valid") if isinstance(out, dict) else None
    if valid is None:
        valid = env.check_solution(instances, actions)
    return cost, cast(torch.Tensor, valid).reshape(-1)


def evaluate_policy(
    policy: nn.Module,
    env: Any,
    data: TensorDictBase | TensorDictDataset,
    strategy: str = "greedy",
    num_samples: int = 1,
    batch_size: int = 256,
    reference_cost: torch.Tensor | None = None,
    check_solutions: bool = True,
    **decode_kwargs: Any,
) -> dict[str, Any]:
    """Decode every instance and report the solution quality.

    Args:
        policy: Policy (put in eval mode during the call).
        env: Environment.
        data: Instances (a TensorDict ``[N]`` or a :class:`TensorDictDataset`).
        strategy: ``greedy``, ``sampling`` (best of ``num_samples``), ``multistart_greedy`` /
            ``multistart_sampling`` (best start), or ``beam_search`` (width ``num_samples``).
        num_samples: Samples per instance or beam width.
        batch_size: Instances per decoding batch.
        reference_cost: Reference costs ``[N]`` (e.g. from an exact solver) for the gap.
        check_solutions: Report validity (``env.evaluate``'s ``valid``, i.e. ``env.check_solution``).
        decode_kwargs: Extra policy options (``temperature``, ...).

    Returns:
        ``reward`` (the policy's training reward), ``cost`` ``[N]`` (``env.evaluate``'s problem cost), ``actions`` ``[N, L]``, ``valid`` ``[N]`` (when checked), ``mean_reward``,
        ``mean_cost``, ``duration`` (seconds), and with ``reference_cost`` also ``gap`` ``[N]`` and ``mean_gap``.

    Raises:
        ConfigurationError: For an unknown strategy or a reference of the wrong length.
    """
    if strategy not in EVAL_STRATEGIES:
        raise ConfigurationError(f"Unknown evaluation strategy {strategy!r}; use one of {EVAL_STRATEGIES}")
    dataset = data if isinstance(data, TensorDictDataset) else TensorDictDataset(data)
    if reference_cost is not None and reference_cost.numel() != len(dataset):
        raise ConfigurationError(f"{reference_cost.numel()} reference costs for {len(dataset)} instances")
    was_training = policy.training
    policy.eval()
    rewards: list[torch.Tensor] = []
    actions: list[torch.Tensor] = []
    valid: list[torch.Tensor] = []
    costs: list[torch.Tensor] = []
    start = time.perf_counter()
    try:
        for batch in iterate_batches(dataset, batch_size):
            td = env.reset(batch)
            reward, act = _decode(policy, env, td, strategy, max(1, num_samples), **decode_kwargs)
            rewards.append(reward.detach().cpu())
            actions.append(act.detach().cpu())
            cost_batch, valid_batch = _cost_and_validity(env, batch, act, reward, check_solutions)
            costs.append(cost_batch.detach().cpu())
            if valid_batch is not None:
                valid.append(valid_batch.cpu())
    finally:
        policy.train(was_training)
    reward_all = torch.cat(rewards)
    cost = torch.cat(costs).to(reward_all.dtype)
    result: dict[str, Any] = {
        "reward": reward_all,
        "cost": cost,
        "actions": _pad_cat(actions),
        "mean_reward": float(reward_all.mean()),
        "mean_cost": float(cost.mean()),
        "duration": time.perf_counter() - start,
    }
    if check_solutions:
        result["valid"] = torch.cat(valid)
    if reference_cost is not None:
        gap = optimality_gap(cost, reference_cost.reshape(-1).cpu())
        result["gap"] = gap
        result["mean_gap"] = float(gap.nanmean())
    return result


__all__ = ["EVAL_STRATEGIES", "evaluate_policy", "optimality_gap"]
