"""Training and inference loop of the reward-weight :class:`~src.models.nco.hypernet.hypernetwork.HyperNetwork`.

Adapted from WSmart-Route ``logic/src/models/meta/hypernet/optimizer.py``. The optimizer keeps a replay buffer of
``(metrics, time index, weights used, performance)`` and trains the hypernetwork to reproduce the weights of the
best-performing entry of each sampled mini-batch ("target mimicking"), each sample's error weighted by how close
its performance was to the best (lower performance is better).

Vocabulary changes (the 6-entry metric vector keeps its order and formulas):

=====================  ==================  =====================================================
upstream               here                meaning
=====================  ==================  =====================================================
``efficiency``         ``efficiency``      ``collected / (length + 1e-8)``
``overflows``          ``violations``      mean count of constraint violations
``kg``                 ``collected``       mean quantity collected
``km``                 ``length``          mean route length
``kg_lost``            ``lost``            mean quantity lost (optional, default 0)
``day_progress``       ``progress``        ``time_index / period``
``n_days`` / ``day``   ``period`` / ``time_index``
=====================  ==================  =====================================================

The constructor's ``problem`` argument of upstream was unused and is dropped.

Difference from upstream in :func:`metric_vector`: upstream indexed ``overflows``, ``kg`` and ``km`` directly (a
missing key raised ``KeyError``); here a missing ``violations`` reads as 0 and a missing ``collected`` or ``length``
as 1.0, so callers that only track some metrics (e.g. the ``meta_rl`` trainer, which passes no ``violations``) still
get a vector. Pass every key when the defaults would mislead the hypernetwork.

Attributes:
    METRIC_NAMES: Order of the metric vector.
    metric_vector: Build the 6-entry metric vector from a mapping of per-batch tensors or floats.
    HyperNetworkOptimizer: Replay buffer, target-mimicking training and weight generation.

Example:
    >>> opt = HyperNetworkOptimizer(["collected", "length"], constraint_value=1.0)
    >>> opt.get_weights({"violations": 0.0, "collected": 3.0, "length": 2.0}, 4, {"collected": 0.5, "length": 0.5})
    {'collected': 0.5, 'length': 0.5}
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from .hypernetwork import HyperNetwork

METRIC_NAMES: tuple[str, ...] = ("efficiency", "violations", "collected", "length", "lost", "progress")


def _mean(value: Any, default: float) -> float:
    """Mean of a tensor / number, or ``default`` when it is None.

    Args:
        value: Tensor, number or None.
        default: Value used for None.

    Returns:
        The mean as a float.
    """
    if value is None:
        return default
    return float(torch.as_tensor(value, dtype=torch.float32).mean().item())


def metric_vector(costs: Mapping[str, Any], time_index: int, period: int, device: Any = "cpu") -> torch.Tensor:
    """The hypernetwork's 6-entry input ``[efficiency, violations, collected, length, lost, progress]``.

    Args:
        costs: ``violations``, ``collected``, ``length`` and ``lost`` (tensors are averaged). Missing keys default to
            ``violations = 0``, ``collected = 1``, ``length = 1``, ``lost = 0`` (upstream required the first three).
        time_index: Current time index.
        period: Cycle length of the time index.
        device: Device of the result.

    Returns:
        Float tensor ``[6]``.
    """
    violations = _mean(costs.get("violations"), 0.0)
    collected = _mean(costs.get("collected"), 1.0)
    length = _mean(costs.get("length"), 1.0)
    lost = _mean(costs.get("lost"), 0.0)
    efficiency = collected / (length + 1e-8)
    progress = time_index / period
    return torch.tensor(
        [efficiency, violations, collected, length, lost, progress], dtype=torch.float32, device=torch.device(device)
    )


class HyperNetworkOptimizer:
    """Lifecycle of a reward-weight hypernetwork: buffer, training and generation.

    Attributes:
        input_dim: Metric vector size (6).
        output_dim: Number of weights.
        cost_weight_keys: Names of the weighted reward components.
        constraint_value: Sum the generated weights are normalised to.
        device: Device of the hypernetwork.
        period: Cycle length of the time index.
        hypernetwork: The weight generator.
        optimizer: Adam over the hypernetwork.
        buffer: Replay entries (``metrics``, ``time_index``, ``weights``, ``performance``).
        buffer_size: Maximum buffer length (oldest entries are dropped).
        best_performance: Lowest performance seen.
        best_weights: Weights of the lowest performance.
        generator: Private RNG of the mini-batch sampling.
    """

    def __init__(
        self,
        cost_weight_keys: list[str],
        constraint_value: float,
        device: str | torch.device = "cpu",
        lr: float = 1e-4,
        buffer_size: int = 100,
        period: int = 365,
        hidden_dim: int = 64,
        seed: int | None = None,
    ) -> None:
        """Build the hypernetwork and its optimizer.

        Args:
            cost_weight_keys: Names of the weighted reward components.
            constraint_value: Sum the generated weights are normalised to.
            device: Computation device.
            lr: Adam learning rate.
            buffer_size: Maximum replay buffer length.
            period: Cycle length of the time index (upstream fixed 365).
            hidden_dim: Hypernetwork width (upstream fixed 64).
            seed: Seed of the parameters and of the mini-batch sampling (None: global RNG, as upstream). The
                parameter seeding runs in a forked RNG, so the caller's global RNG state is left unchanged.
        """
        self.input_dim = len(METRIC_NAMES)
        self.output_dim = len(cost_weight_keys)
        self.cost_weight_keys = list(cost_weight_keys)
        self.constraint_value = constraint_value
        self.device = torch.device(device)
        self.period = period
        # A seed initialises the parameters without touching the caller's global RNG state.
        with torch.random.fork_rng(devices=[], enabled=seed is not None):
            if seed is not None:
                torch.manual_seed(seed)
            self.hypernetwork = HyperNetwork(
                input_dim=self.input_dim, output_dim=self.output_dim, period=period, hidden_dim=hidden_dim
            ).to(self.device)
        self.optimizer = torch.optim.Adam(self.hypernetwork.parameters(), lr=lr)
        self.buffer: list[dict[str, Any]] = []
        self.buffer_size = buffer_size
        self.best_performance = float("inf")
        self.best_weights: torch.Tensor | None = None
        self.generator: torch.Generator | None = None
        if seed is not None:
            self.generator = torch.Generator().manual_seed(seed)

    def update_buffer(self, metrics: torch.Tensor, time_index: int, weights: torch.Tensor, performance: float) -> None:
        """Store an outcome (lower ``performance`` is better).

        Args:
            metrics: Metric vector ``[6]``.
            time_index: Time index.
            weights: Weights used ``[output_dim]``.
            performance: Scalar objective (minimised).
        """
        self.buffer.append(
            {"metrics": metrics, "time_index": time_index, "weights": weights, "performance": performance}
        )
        if len(self.buffer) > self.buffer_size:
            self.buffer.pop(0)
        if performance < self.best_performance:
            self.best_performance = performance
            self.best_weights = weights.clone()

    def train(self, epochs: int = 10) -> float | None:
        """Target-mimicking training on mini-batches of at most 16 buffer entries (needs 10 entries).

        The loss is the MSE between the normalised predicted weights and the weights of the mini-batch's best
        entry, each row weighted by ``1 - (perf - min) / (max - min + 1e-8)``.

        Args:
            epochs: Gradient steps.

        Returns:
            The last loss, or None when the buffer holds fewer than 10 entries.
        """
        if len(self.buffer) < 10:
            return None
        self.hypernetwork.train()
        last_loss: float | None = None
        for _ in range(epochs):
            indices = torch.randperm(len(self.buffer), generator=self.generator)[: min(16, len(self.buffer))]
            entries = [self.buffer[int(i)] for i in indices]
            metrics_batch = torch.stack([e["metrics"] for e in entries]).to(self.device)
            time_batch = torch.tensor([e["time_index"] for e in entries], dtype=torch.long, device=self.device)
            weights_batch = torch.stack([e["weights"] for e in entries]).to(self.device)
            performance_batch = torch.tensor([e["performance"] for e in entries], dtype=torch.float32).to(self.device)

            pred_weights = self.hypernetwork(metrics_batch, time_batch)
            pred_weights = pred_weights * (self.constraint_value / pred_weights.sum(dim=1, keepdim=True))

            best_idx = performance_batch.argmin()
            target_weights = weights_batch[best_idx].unsqueeze(0).expand_as(pred_weights)
            perf_min = performance_batch.min()
            perf_max = performance_batch.max()
            perf_diff = (performance_batch - perf_min) / (perf_max - perf_min + 1e-8)
            perf_weights = 1.0 - perf_diff.unsqueeze(1).expand_as(pred_weights)

            loss = (F.mse_loss(pred_weights, target_weights, reduction="none") * perf_weights).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            last_loss = float(loss.detach())
        return last_loss

    def get_weights(
        self, all_costs: Mapping[str, Any], time_index: int, default_weights: dict[str, float]
    ) -> dict[str, float]:
        """Weights for the current period (``default_weights`` until the buffer holds 5 entries).

        Args:
            all_costs: ``violations``, ``collected``, ``length`` and optionally ``lost`` (see :func:`metric_vector`).
            time_index: Current time index.
            default_weights: Returned while the buffer is too small.

        Returns:
            Weight name -> value, summing to :attr:`constraint_value`.
        """
        if len(self.buffer) < 5:
            return default_weights
        with torch.no_grad():
            self.hypernetwork.eval()
            metrics = metric_vector(all_costs, time_index, self.period, self.device).unsqueeze(0)
            time_tensor = torch.tensor([time_index], dtype=torch.long, device=self.device)
            weights = self.hypernetwork(metrics, time_tensor).squeeze(0)
            normalized = weights * (self.constraint_value / weights.sum())
            return {key: float(normalized[i].item()) for i, key in enumerate(self.cost_weight_keys)}


__all__ = ["METRIC_NAMES", "HyperNetworkOptimizer", "metric_vector"]
