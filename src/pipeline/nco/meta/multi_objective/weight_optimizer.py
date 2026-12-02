"""Pareto-based multi-objective reward-weight optimiser.

Adapted from WSmart-Route ``logic/src/pipeline/learning/meta/multi_objective/weight_optimizer.py``. Each feedback
computes two objectives from the metrics and offers ``(weights, objectives, reward)`` to a :class:`ParetoFront`;
each proposal multiplies every weight by ``1 + (u - 0.5) * adaptation_rate`` with probability
``exploration_factor``.

Differences from upstream:

* Objectives (formulas unchanged, names generic): ``efficiency = collected / length`` (upstream
  ``waste_collected / tour_length``; aliases ``collection`` / ``cost`` are read as upstream did) and
  ``violation_rate = violations / num_nodes`` (upstream ``num_overflows / total_bins``, alias ``overflows`` dropped).
* ``weight_names`` defaults to the keys of ``initial_weights`` (upstream ``["collection", "cost"]``, which raised
  ``KeyError`` for other weights); ``objective_names`` defaults to ``["efficiency", "violation_rate"]``.
* Randomness comes from a seeded :func:`numpy.random.default_rng` (upstream: the global NumPy RNG).

Attributes:
    MORLWeightOptimizer: The strategy (registered as ``"morl"``).

Example:
    >>> opt = MORLWeightOptimizer({"collection": 10.0, "cost": 1.0}, seed=0)
    >>> opt.feedback(1.0, {"collected": 4.0, "length": 2.0, "violations": 0.0, "num_nodes": 10})
    >>> len(opt.pareto_front.solutions)
    1
"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Mapping
from typing import Any

import numpy as np

from ..weight_strategy import WeightAdjustmentStrategy
from .pareto_front import ParetoFront
from .pareto_solution import ParetoSolution


def calculate_objectives(metrics: Mapping[str, Any]) -> dict[str, float]:
    """``efficiency`` and ``violation_rate`` of a metrics mapping.

    Args:
        metrics: ``collected`` (or ``collection``), ``length`` (or ``cost``), ``violations``, ``num_nodes``.

    Returns:
        The two objectives (0 when a denominator is 0).
    """
    den1 = float(metrics.get("length", metrics.get("cost", 1)))
    efficiency = float(metrics.get("collected", metrics.get("collection", 0))) / den1 if den1 != 0 else 0.0
    den2 = float(metrics.get("num_nodes", 1))
    violation_rate = float(metrics.get("violations", 0)) / den2 if den2 != 0 else 0.0
    return {"efficiency": efficiency, "violation_rate": violation_rate}


class MORLWeightOptimizer(WeightAdjustmentStrategy):
    """Multi-objective weight optimiser with a Pareto front.

    Attributes:
        weight_names: Weights perturbed by the exploration.
        objective_names: Objective names (informational).
        current_weights: Current weights.
        history_window: Size of :attr:`performance_history`.
        performance_history: Recent objectives.
        exploration_factor: Perturbation probability.
        adaptation_rate: Perturbation amplitude.
        pareto_front: The front.
        rng: NumPy RNG.
    """

    def __init__(
        self,
        initial_weights: dict[str, float],
        weight_names: list[str] | None = None,
        objective_names: list[str] | None = None,
        history_window: int = 20,
        exploration_factor: float = 0.2,
        adaptation_rate: float = 0.1,
        seed: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the optimiser.

        Args:
            initial_weights: Initial weights.
            weight_names: Weights to perturb (default: all of ``initial_weights``).
            objective_names: Objective names.
            history_window: Size of the objective history.
            exploration_factor: Perturbation probability.
            adaptation_rate: Perturbation amplitude.
            seed: Seed of the RNG.
            kwargs: Ignored (shared strategy arguments).
        """
        self.weight_names = list(weight_names) if weight_names is not None else list(initial_weights.keys())
        self.objective_names = objective_names if objective_names is not None else ["efficiency", "violation_rate"]
        self.current_weights = copy.deepcopy(dict(initial_weights))
        self.history_window = history_window
        self.performance_history: deque[dict[str, float]] = deque(maxlen=history_window)
        self.exploration_factor = exploration_factor
        self.adaptation_rate = adaptation_rate
        self.pareto_front = ParetoFront()
        self.rng = np.random.default_rng(seed)

    def propose_weights(self, context: dict[str, Any] | None = None) -> dict[str, float]:
        """Randomly perturb the weights with probability :attr:`exploration_factor`.

        Args:
            context: Unused.

        Returns:
            The current weights.
        """
        if self.rng.random() < self.exploration_factor:
            for name in self.weight_names:
                self.current_weights[name] *= 1 + (self.rng.random() - 0.5) * self.adaptation_rate
        return self.current_weights

    def feedback(self, reward: float, metrics: Any, time_index: int | None = None, step: int | None = None) -> None:
        """Record the objectives and offer the current weights to the front.

        Args:
            reward: Observed reward.
            metrics: Metrics mapping (see :func:`calculate_objectives`).
            time_index: Unused.
            step: Unused.
        """
        objectives = calculate_objectives(metrics)
        self.performance_history.append(objectives)
        self.pareto_front.add_solution(ParetoSolution(self.current_weights, objectives, reward))

    def update_performance_history(self, metrics: Any, reward: float) -> None:
        """Compatibility alias of :meth:`feedback` (upstream argument order: metrics first).

        Args:
            metrics: Metrics mapping.
            reward: Observed reward.
        """
        self.feedback(reward, metrics)

    def update_weights(
        self,
        metrics: Mapping[str, Any] | None = None,
        reward: float | None = None,
        time_index: int | None = None,
        step: int | None = None,
    ) -> dict[str, float]:
        """Feedback (when both ``metrics`` and ``reward`` are given), then a proposal.

        Args:
            metrics: Metrics mapping.
            reward: Observed reward.
            time_index: Current time index.
            step: Current step.

        Returns:
            The proposed weights.
        """
        if reward is not None and metrics is not None:
            self.feedback(reward, metrics, time_index, step)
        return self.propose_weights()

    def get_current_weights(self) -> dict[str, float]:
        """Current weights.

        Returns:
            Weight name -> value.
        """
        return self.current_weights


__all__ = ["MORLWeightOptimizer", "calculate_objectives"]
