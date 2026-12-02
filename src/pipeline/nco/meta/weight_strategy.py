"""Interface of the reward-weight adjustment strategies.

Adapted from WSmart-Route ``logic/src/pipeline/learning/meta/weight_strategy.py``. Vocabulary change: the ``day``
argument of :meth:`WeightAdjustmentStrategy.feedback` is ``time_index``.

Attributes:
    WeightAdjustmentStrategy: ``propose_weights`` / ``feedback`` / ``get_current_weights``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class WeightAdjustmentStrategy(ABC):
    """A strategy that proposes the weights of a composite reward and learns from the outcome."""

    @abstractmethod
    def propose_weights(self, context: dict[str, Any] | None = None) -> dict[str, float]:
        """Weights for the next step or period.

        Args:
            context: Optional context (strategy-specific).

        Returns:
            Weight name -> value.
        """

    @abstractmethod
    def feedback(self, reward: float, metrics: Any, time_index: int | None = None, step: int | None = None) -> None:
        """Learn from the outcome of the last proposal.

        Args:
            reward: Observed reward (higher is better).
            metrics: Observed metrics (a mapping, or a sequence for the RNN optimizer).
            time_index: Current time index (period, day, ...).
            step: Current step.
        """

    @abstractmethod
    def get_current_weights(self) -> dict[str, float]:
        """The weights currently held.

        Returns:
            Weight name -> value.
        """


__all__ = ["WeightAdjustmentStrategy"]
