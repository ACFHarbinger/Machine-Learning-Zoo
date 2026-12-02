"""A point of the Pareto front: weights, objective values and reward.

Adapted from WSmart-Route ``logic/src/pipeline/learning/meta/multi_objective/pareto_solution.py``. Vocabulary
change of the two objectives (dominance rule unchanged): ``waste_efficiency`` (maximised) is ``efficiency`` and
``overflow_rate`` (minimised) is ``violation_rate``. A missing ``efficiency`` counts as 0 and a missing
``violation_rate`` as 1, as upstream.

Attributes:
    ParetoSolution: Weights, objectives, reward and an optional model id.

Example:
    >>> a = ParetoSolution({"w": 1.0}, {"efficiency": 2.0, "violation_rate": 0.1}, reward=1.0)
    >>> b = ParetoSolution({"w": 2.0}, {"efficiency": 1.0, "violation_rate": 0.2}, reward=0.5)
    >>> a.dominates(b)
    True
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any


class ParetoSolution:
    """A candidate solution of the multi-objective weight search.

    Attributes:
        weights: Weight configuration (deep copy).
        objectives: Objective values (deep copy).
        reward: Total reward.
        model_id: Optional identifier.
    """

    def __init__(
        self, weights: Mapping[str, float], objectives: Mapping[str, float], reward: float, model_id: Any = None
    ) -> None:
        """Store the solution.

        Args:
            weights: Weight configuration.
            objectives: Objective values.
            reward: Total reward.
            model_id: Optional identifier.
        """
        self.weights = copy.deepcopy(dict(weights))
        self.objectives = copy.deepcopy(dict(objectives))
        self.reward = reward
        self.model_id = model_id

    def dominates(self, other: ParetoSolution) -> bool:
        """At least as efficient and at most as many violations, and strictly better in one.

        Args:
            other: Another solution.

        Returns:
            Whether this solution dominates ``other``.
        """
        eff, other_eff = self.objectives.get("efficiency", 0), other.objectives.get("efficiency", 0)
        rate, other_rate = self.objectives.get("violation_rate", 1), other.objectives.get("violation_rate", 1)
        return eff >= other_eff and rate <= other_rate and (eff > other_eff or rate < other_rate)


__all__ = ["ParetoSolution"]
