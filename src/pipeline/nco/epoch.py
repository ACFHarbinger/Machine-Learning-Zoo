"""Epoch-level helpers of NCO training: baseline wrapping, dataset regeneration, validation metrics.

Adapted from WSmart-Route ``logic/src/pipeline/learning/common/epoch.py``. Only the problem-agnostic part is
ported: the time-based training of the multi-day collection problems (``current_day`` injection, fill updates,
overflow and efficiency metrics) is domain-specific and is not.

Attributes:
    prepare_epoch: Wrap the training dataset with baseline values when the baseline precomputes them.
    regenerate_dataset: Draw a fresh training dataset from the environment's generator.
    compute_validation_metrics: Mean reward plus the problem's evaluation metrics.

Example:
    >>> dataset = prepare_epoch(policy, env, baseline, regenerate_dataset(env, 1024))
"""

from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDictBase
from torch import nn

from .data import TensorDictDataset


def prepare_epoch(
    policy: nn.Module,
    env: Any,
    baseline: Any,
    dataset: Any,
    phase: str = "train",
    precompute_baseline: bool = True,
) -> Any:
    """Prepare the dataset of a new epoch.

    Args:
        policy: Current policy.
        env: Environment.
        baseline: Baseline (its ``wrap_dataset`` pairs instances with precomputed values, e.g. rollout).
        dataset: Training dataset (possibly wrapped by a previous epoch).
        phase: Only ``"train"`` wraps.
        precompute_baseline: Wrap with precomputed baseline values; when False the baseline is evaluated per
            batch instead.

    Returns:
        The dataset to iterate.
    """
    if phase != "train" or not hasattr(baseline, "wrap_dataset"):
        return dataset
    if hasattr(baseline, "unwrap_dataset"):
        dataset = baseline.unwrap_dataset(dataset)
    if not precompute_baseline:
        return dataset
    return baseline.wrap_dataset(dataset, policy=policy, env=env)


def regenerate_dataset(env: Any, size: int) -> TensorDictDataset:
    """Draw ``size`` instances from the environment's generator.

    Args:
        env: Environment with a ``generator``.
        size: Number of instances.

    Returns:
        The dataset.
    """
    return TensorDictDataset(env.generator(batch_size=[size]))


def compute_validation_metrics(out: dict[str, Any], batch: TensorDictBase, env: Any) -> dict[str, float]:
    """Mean reward plus the means of the problem's evaluation outputs.

    Args:
        out: Policy output with ``reward`` and ``actions`` (one row per instance of ``batch``).
        batch: Instances or reset states.
        env: Environment (its ``evaluate(batch, actions)`` supplies ``cost``, ``length``, ``valid``, ...).

    Returns:
        ``{"val/reward": ..., "val/<metric>": ...}``.
    """
    metrics: dict[str, float] = {}
    if "reward" in out:
        metrics["val/reward"] = float(out["reward"].float().mean())
    if "actions" in out and hasattr(env, "evaluate"):
        for key, value in env.evaluate(batch, out["actions"]).items():
            if isinstance(value, torch.Tensor):
                metrics[f"val/{key}"] = float(value.float().mean())
    return metrics


__all__ = ["compute_validation_metrics", "prepare_epoch", "regenerate_dataset"]
