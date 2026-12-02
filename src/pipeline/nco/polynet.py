"""PolyNet training: ``K`` strategy-conditioned samples per instance with the population-mean baseline.

Adapted from WSmart-Route ``logic/src/models/core/polynet/model.py`` (``PolyNet.shared_step``,
``calculate_loss``). Paper: "PolyNet: Learning Diverse Solution Strategies for Neural Combinatorial Optimization"
(2024, arXiv:2402.14048).

Per batch: the policy samples ``K`` solutions per instance without forced first moves, solution ``s`` conditioned
on strategy vector ``s`` (rows ``B * K``); the rewards and log-likelihoods are reshaped to ``[B, K]`` and the
baseline is the mean over the ``K`` solutions of each instance (upstream's loss, which is the foundation's
``pomo`` baseline)::

    loss = -mean((R - mean_K(R)) * log p)

Validation keeps the best of ``val_num_solutions`` strategy-conditioned solutions per instance.

Differences from upstream: upstream's ``num_augment`` repeated each instance ``num_augment`` times without any
transformation, which only multiplied the number of samples and broke its own ``[B, K]`` reshape; it is not
ported. Validation decodes greedily per strategy by default (``val_strategy="greedy"``); upstream sampled 800
solutions.

Attributes:
    PolyNet: The algorithm (registered as ``"polynet"``).

Example:
    >>> algo = PolyNet(env, PolyNetPolicy(k=16, env_name="tsp"), optimizer_kwargs={"lr": 1e-4})
    >>> metrics = algo.train_step(env.generator(batch_size=[32]))
"""

from __future__ import annotations

from typing import Any

from tensordict import TensorDictBase
from torch import nn

from ...exceptions import ConfigurationError
from .baselines import Baseline
from .data import TensorDictDataset
from .evaluate import evaluate_policy
from .registry import register_nco_algorithm
from .reinforce import REINFORCE


@register_nco_algorithm("polynet")
class PolyNet(REINFORCE):
    """REINFORCE with ``K`` strategy-conditioned samples per instance.

    Attributes:
        k: Solutions (strategies) per training instance.
        val_num_solutions: Solutions per validation instance.
    """

    def __init__(
        self,
        env: Any,
        policy: nn.Module,
        baseline: str | Baseline = "pomo",
        k: int | None = None,
        val_num_solutions: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the algorithm.

        Args:
            env: Routing environment.
            policy: A PolyNet policy (``k`` defaults to ``policy.k``).
            baseline: Baseline (default ``"pomo"``: the mean over the ``K`` solutions, upstream's loss).
            k: Training solutions per instance (default ``policy.k``).
            val_num_solutions: Validation solutions per instance (default ``k``).
            kwargs: :class:`REINFORCE` options.

        Raises:
            ConfigurationError: If ``k`` is unknown or < 2.
        """
        k = k if k is not None else getattr(policy, "k", None)
        if k is None or int(k) < 2:
            raise ConfigurationError(f"PolyNet training needs k >= 2 solutions per instance, got {k}")
        kwargs.setdefault("num_starts", int(k))
        super().__init__(env, policy, baseline=baseline, **kwargs)
        self.k = int(k)
        self.val_num_solutions = int(val_num_solutions) if val_num_solutions is not None else self.k

    def rollout(self, td: TensorDictBase, phase: str = "train") -> dict[str, Any]:
        """``K`` free samples per instance in training; best of ``val_num_solutions`` otherwise.

        Args:
            td: Reset state ``[B]``.
            phase: ``"train"``, ``"val"`` or ``"test"``.

        Returns:
            Policy output plus ``num_starts`` (``K`` in training, 1 otherwise).
        """
        if phase != "train":
            out = dict(
                self.policy(
                    td, self.env, strategy=self.val_strategy, num_starts=self.val_num_solutions, select_best=True
                )
            )
            out["num_starts"] = 1
            return out
        out = dict(self.policy(td, self.env, strategy=self.train_strategy, num_starts=self.k))
        out["num_starts"] = self.k
        return out

    def validate(self, data: TensorDictBase | TensorDictDataset, **kwargs: Any) -> dict[str, Any]:
        """Evaluate the best of ``val_num_solutions`` greedy strategy-conditioned solutions per instance.

        Args:
            data: Instances.
            kwargs: :func:`~src.pipeline.nco.evaluate.evaluate_policy` options.

        Returns:
            Evaluation results.
        """
        kwargs.setdefault("strategy", "greedy")
        kwargs.setdefault("num_starts", self.val_num_solutions)
        kwargs.setdefault("select_best", True)
        return evaluate_policy(self.policy, self.env, data, **kwargs)


__all__ = ["PolyNet"]
