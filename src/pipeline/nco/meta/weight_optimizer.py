"""Reward-weight optimisation driven by a recurrent meta-model over the history of weights and metrics.

Adapted from WSmart-Route ``logic/src/pipeline/learning/meta/weight_optimizer.py``. Every feedback appends
``(weights, metrics, reward)`` to a history capped at ``history_length`` and runs one meta step; once the history is
full, :meth:`RewardWeightOptimizer.propose_weights` adds the meta-model's predicted adjustment to the current
weights (clamped to ``[min_weights, max_weights]``).

The meta step's loss is ``0.8 * mean(-rewards) + 0.2 * var(predicted weights)`` over the prepared batch, as
upstream. Note (kept, documented): because the history is capped at ``history_length`` and the sequence length is
``len(history) - 1``, the batch always holds a single sequence, so the variance term is 0 and the reward term does
not depend on the parameters: the meta-model's gradient is zero and it keeps its initial parameters. The proposals
are therefore the initial meta-model's adjustments.

Differences from upstream:

* ``feedback`` accepts the metrics as a mapping: the per-weight metrics are read by weight name and the reward is
  appended (``[metrics[name] for name in weight_names] + [reward]``), which matches the input size the meta-model
  is built for (``2 * num_weights + 1``). A sequence is used as is and must hold ``num_weights + 1`` values
  (upstream's meta-RL module passed ``num_weights`` values, which broke the LSTM input size); a wrong size raises
  :class:`~src.exceptions.ConfigurationError`.
* Only the selected optimizer is built (upstream built Adam, AdamW and RMSprop and kept one); an unknown name still
  falls back to Adam. ``model_class`` defaults to :class:`~src.models.nco.weight_adjustment_rnn.WeightAdjustmentRNN`.
* The run-tracker logging is dropped; :meth:`RewardWeightOptimizer.meta_learning_step` returns the loss.

Attributes:
    RewardWeightOptimizer: The RNN strategy (registered as ``"rnn"`` and ``"rwa"``).

Example:
    >>> opt = RewardWeightOptimizer(initial_weights={"collection": 10.0, "cost": 1.0}, history_length=3)
    >>> opt.feedback(1.0, {"collection": 2.0, "cost": 1.5})
    >>> opt.propose_weights()
    {'collection': 10.0, 'cost': 1.0}
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from ....exceptions import ConfigurationError
from ....models.nco.weight_adjustment_rnn import WeightAdjustmentRNN
from .weight_strategy import WeightAdjustmentStrategy

_OPTIMIZERS: dict[str, type[torch.optim.Optimizer]] = {
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "rmsprop": torch.optim.RMSprop,
}


class RewardWeightOptimizer(WeightAdjustmentStrategy):
    """Meta-learner of the reward weights (RNN over the history).

    Attributes:
        device: Device of the meta-model.
        weight_names: Weight names (order of the vectors).
        num_weights: Number of weights.
        history_length: History cap and the length required before proposals change the weights.
        meta_batch_size: Maximum sequences per meta step.
        current_weights: Current weights ``[num_weights]``.
        min_weights, max_weights: Clamp bounds.
        num_perf_metrics: Metric entries per step (``num_weights + 1``).
        meta_model: The meta-model.
        optimizer: Its optimizer.
        weight_history, performance_history, reward_history: The history.
        meta_step: Meta steps taken.
    """

    def __init__(
        self,
        initial_weights: dict[str, float],
        model_class: type[nn.Module] = WeightAdjustmentRNN,
        history_length: int = 10,
        hidden_size: int = 64,
        lr: float = 0.001,
        device: str | torch.device = "cpu",
        meta_batch_size: int = 8,
        min_weights: list[float] | None = None,
        max_weights: list[float] | None = None,
        meta_optimizer: str = "adam",
        **kwargs: Any,
    ) -> None:
        """Build the meta-model and its optimizer.

        Args:
            initial_weights: Initial weights.
            model_class: Meta-model class (``input_size``, ``hidden_size``, ``output_size``; returns
                ``(adjustments, hidden)``).
            history_length: History cap.
            hidden_size: Meta-model hidden size.
            lr: Meta learning rate.
            device: Device.
            meta_batch_size: Maximum sequences per meta step.
            min_weights: Lower bounds (default 0).
            max_weights: Upper bounds (default +inf).
            meta_optimizer: ``"adam"``, ``"adamw"`` or ``"rmsprop"``.
            kwargs: Ignored (shared strategy arguments).
        """
        self.device = torch.device(device)
        self.weight_names = list(initial_weights.keys())
        self.num_weights = len(self.weight_names)
        self.history_length = history_length
        self.meta_batch_size = meta_batch_size
        self.current_weights = torch.tensor(list(initial_weights.values()), dtype=torch.float32, device=self.device)
        self.min_weights = torch.tensor(
            min_weights if min_weights else [0.0] * self.num_weights, dtype=torch.float32, device=self.device
        )
        self.max_weights = torch.tensor(
            max_weights if max_weights else [float("inf")] * self.num_weights, dtype=torch.float32, device=self.device
        )
        self.num_perf_metrics = self.num_weights + 1
        input_size = self.num_weights + self.num_perf_metrics
        self.meta_model = model_class(input_size=input_size, hidden_size=hidden_size, output_size=self.num_weights).to(
            self.device
        )
        optimizer_cls = _OPTIMIZERS.get(meta_optimizer.lower(), torch.optim.Adam)
        self.optimizer = optimizer_cls([{"params": self.meta_model.parameters(), "lr": lr}])
        self.weight_history: list[torch.Tensor] = []
        self.performance_history: list[torch.Tensor] = []
        self.reward_history: list[float] = []
        self.meta_step = 0

    def propose_weights(self, context: dict[str, Any] | None = None) -> dict[str, float]:
        """Apply the meta-model's adjustment once the history is full.

        Args:
            context: Unused.

        Returns:
            The current weights.
        """
        self.update_weights_internal()
        return self.get_current_weights()

    def feedback(self, reward: float, metrics: Any, time_index: int | None = None, step: int | None = None) -> None:
        """Record the outcome and run a meta step.

        Args:
            reward: Observed reward.
            metrics: Mapping (per-weight metrics by name) or sequence of ``num_weights + 1`` values.
            time_index: Unused.
            step: Unused.
        """
        self.update_histories(self._metric_vector(metrics, reward), reward)
        self.meta_learning_step()

    def _metric_vector(self, metrics: Any, reward: float) -> torch.Tensor:
        """Performance vector ``[num_weights + 1]`` of a feedback.

        Args:
            metrics: Mapping or sequence.
            reward: Observed reward.

        Returns:
            Float tensor.

        Raises:
            ConfigurationError: When the vector has the wrong size.
        """
        if isinstance(metrics, Mapping):
            values = [float(metrics.get(name, 0.0)) for name in self.weight_names] + [float(reward)]
            vector = torch.tensor(values, dtype=torch.float32)
        else:
            vector = torch.as_tensor(
                metrics if not isinstance(metrics, Sequence) else list(metrics), dtype=torch.float32
            ).reshape(-1)
        if vector.numel() != self.num_perf_metrics:
            raise ConfigurationError(
                f"RewardWeightOptimizer expects {self.num_perf_metrics} metrics (one per weight + the reward), "
                f"got {vector.numel()}"
            )
        return vector

    def update_histories(self, performance_metrics: Any, reward: float) -> None:
        """Append to the history (capped at :attr:`history_length`).

        Args:
            performance_metrics: Performance vector.
            reward: Observed reward.
        """
        self.weight_history.append(self.current_weights.clone().detach().cpu())
        self.performance_history.append(torch.as_tensor(performance_metrics, dtype=torch.float32).cpu())
        self.reward_history.append(reward)
        if len(self.weight_history) > self.history_length:
            self.weight_history.pop(0)
            self.performance_history.pop(0)
            self.reward_history.pop(0)

    def _step_features(self, index: int) -> torch.Tensor:
        """``[weights, metrics]`` of history entry ``index``.

        Args:
            index: History index.

        Returns:
            Feature vector.
        """
        perf = self.performance_history[index]
        if perf.dim() > 1:
            perf = perf.view(-1)
        return torch.cat([self.weight_history[index], perf])

    def prepare_meta_learning_batch(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Sequences of ``seq_len = min(history_length, len - 1)`` steps and the reward that followed each.

        Returns:
            ``(features [S, seq_len, F], targets [S])`` or ``(None, None)`` with fewer than 2 entries.
        """
        if len(self.weight_history) < 2:
            return None, None
        seq_len = min(self.history_length, len(self.weight_history) - 1)
        features: list[torch.Tensor] = []
        targets: list[float] = []
        for start_idx in range(len(self.weight_history) - seq_len):
            features.append(torch.stack([self._step_features(i) for i in range(start_idx, start_idx + seq_len)]))
            targets.append(self.reward_history[start_idx + seq_len])
            if len(features) >= self.meta_batch_size:
                break
        if not features:
            return None, None
        return torch.stack(features).to(self.device), torch.tensor(targets, dtype=torch.float32, device=self.device)

    def meta_learning_step(self) -> float | None:
        """One meta-model update (see the module docstring for the loss).

        Returns:
            The loss, or None when there is no batch yet.
        """
        features, targets = self.prepare_meta_learning_batch()
        if features is None or targets is None:
            return None
        self.meta_model.train()
        self.optimizer.zero_grad()
        weight_adjustments, _ = self.meta_model(features)
        pred_weights = features[:, -1, : self.num_weights] + weight_adjustments
        pred_weights = torch.clamp(pred_weights, self.min_weights, self.max_weights)
        weights_variance = torch.var(pred_weights, dim=0, unbiased=False).sum()
        reward_pred = -targets
        alpha = 0.8
        loss = alpha * reward_pred.mean() + (1 - alpha) * weights_variance
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.meta_model.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.meta_step += 1
        return float(loss.item())

    def recommend_weights(self) -> torch.Tensor:
        """Current weights plus the meta-model's adjustment of the last ``history_length`` steps.

        Returns:
            Weights ``[num_weights]`` (the current ones while the history is not full).
        """
        if len(self.weight_history) < self.history_length:
            return self.current_weights
        self.meta_model.eval()
        with torch.no_grad():
            features = torch.stack([self._step_features(i) for i in range(-self.history_length, 0)])
            weight_adjustments, _ = self.meta_model(features.unsqueeze(0).to(self.device))
            new_weights = self.current_weights + weight_adjustments.squeeze(0)
            return torch.clamp(new_weights, self.min_weights, self.max_weights)

    def update_weights_internal(self, force_update: bool = False) -> bool:
        """Replace the current weights with :meth:`recommend_weights` once the history is full.

        Args:
            force_update: Update even with a short history.

        Returns:
            Whether the weights were updated.
        """
        if len(self.weight_history) < self.history_length and not force_update:
            return False
        self.current_weights = self.recommend_weights()
        return True

    def get_current_weights(self) -> dict[str, float]:
        """Current weights by name.

        Returns:
            Weight name -> value.
        """
        return {name: float(self.current_weights[i].item()) for i, name in enumerate(self.weight_names)}


__all__ = ["RewardWeightOptimizer"]
