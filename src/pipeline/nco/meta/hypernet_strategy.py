"""Weight-adjustment strategy backed by the reward-weight hypernetwork.

Adapted from WSmart-Route ``logic/src/pipeline/learning/meta/hypernet_strategy.py``. Each feedback stores
``(metric vector, time index, weights used, -reward)`` in the
:class:`~src.models.nco.hypernet.HyperNetworkOptimizer` buffer and runs one training epoch; each proposal asks the
hypernetwork for the weights of the last observed costs (the initial weights until the buffer holds 5 entries).

Vocabulary changes: the cost keys are ``violations``, ``collected``, ``length`` and ``lost`` (upstream
``overflows``, ``kg``, ``km``, ``kg_lost``; see :mod:`src.models.nco.hypernet.optimizer`), the time index is
``time_index`` (upstream ``day``) and ``period`` replaces the fixed 365 days. A mapping (upstream: an
``ITraversable``) of metrics updates the cached costs; a sequence falls back to upstream's placeholder vector
``[reward, 0, 1, 1, 0, 0]``.

Attributes:
    HyperNetworkStrategy: The strategy (registered as ``"hypernet"``).

Example:
    >>> strategy = HyperNetworkStrategy(initial_weights={"collection": 0.5, "cost": 0.5}, seed=0)
    >>> strategy.feedback(1.0, {"collected": 3.0, "length": 2.0})
    >>> strategy.propose_weights()
    {'collection': 0.5, 'cost': 0.5}
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from ....models.nco.hypernet import HyperNetworkOptimizer, metric_vector
from .weight_strategy import WeightAdjustmentStrategy


class HyperNetworkStrategy(WeightAdjustmentStrategy):
    """Hypernetwork-driven reward weights.

    Attributes:
        cost_weight_keys: Weight names.
        device: Device of the hypernetwork.
        optimizer: The :class:`HyperNetworkOptimizer`.
        current_weights: Current weights.
        last_costs: Last observed costs (upstream placeholders until the first mapping feedback).
        current_time_index: Current time index.
    """

    def __init__(
        self,
        initial_weights: dict[str, float],
        device: str | torch.device = "cpu",
        lr: float = 1e-4,
        constraint_value: float = 1.0,
        buffer_size: int = 100,
        period: int = 365,
        seed: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the strategy.

        Args:
            initial_weights: Initial weights (returned until the hypernetwork is used).
            device: Device.
            lr: Hypernetwork learning rate.
            constraint_value: Sum of the generated weights.
            buffer_size: Replay buffer size.
            period: Cycle length of the time index.
            seed: Seed of the hypernetwork and of its mini-batch sampling.
            kwargs: Ignored (shared strategy arguments such as ``history_length``).
        """
        self.cost_weight_keys = list(initial_weights.keys())
        self.device = torch.device(device)
        self.optimizer = HyperNetworkOptimizer(
            cost_weight_keys=self.cost_weight_keys,
            constraint_value=constraint_value,
            device=self.device,
            lr=lr,
            buffer_size=buffer_size,
            period=period,
            seed=seed,
        )
        self.current_weights = dict(initial_weights)
        self.last_costs: dict[str, torch.Tensor] = {
            "violations": torch.tensor(0.0),
            "collected": torch.tensor(100.0),
            "length": torch.tensor(10.0),
            "lost": torch.tensor(0.0),
        }
        self.current_time_index = 0

    def propose_weights(self, context: dict[str, Any] | None = None) -> dict[str, float]:
        """Hypernetwork weights for the context's (or the cached) costs.

        Args:
            context: Optional ``time_index`` and ``costs``.

        Returns:
            The weights.
        """
        context = context or {}
        time_index = int(context.get("time_index", self.current_time_index))
        costs = context.get("costs", self.last_costs)
        self.current_weights = self.optimizer.get_weights(
            all_costs=costs, time_index=time_index, default_weights=self.current_weights
        )
        return self.current_weights

    def feedback(self, reward: float, metrics: Any, time_index: int | None = None, step: int | None = None) -> None:
        """Store the outcome (performance ``-reward``) and train the hypernetwork for one epoch.

        Args:
            reward: Observed reward.
            metrics: Mapping of costs, or a sequence (placeholder metric vector).
            time_index: Current time index.
            step: Unused.
        """
        if time_index is not None:
            self.current_time_index = time_index
        if isinstance(metrics, Mapping):
            for key in self.last_costs:
                if key in metrics:
                    self.last_costs[key] = torch.as_tensor(metrics[key], dtype=torch.float32)
            metric_tensor = metric_vector(metrics, self.current_time_index, self.optimizer.period, self.device)
        elif isinstance(metrics, (list, tuple)):
            metric_tensor = torch.tensor([reward, 0.0, 1.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
        else:
            return
        weights_tensor = torch.tensor(
            [self.current_weights.get(k, 1.0) for k in self.cost_weight_keys], dtype=torch.float32, device=self.device
        )
        self.optimizer.update_buffer(
            metrics=metric_tensor, time_index=self.current_time_index, weights=weights_tensor, performance=-reward
        )
        self.optimizer.train(epochs=1)

    def get_current_weights(self) -> dict[str, float]:
        """Current weights.

        Returns:
            Weight name -> value.
        """
        return self.current_weights


__all__ = ["HyperNetworkStrategy"]
