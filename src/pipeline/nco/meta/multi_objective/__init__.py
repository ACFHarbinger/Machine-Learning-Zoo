"""Multi-objective reward-weight optimisation (Pareto front).

Adapted from WSmart-Route ``logic/src/pipeline/learning/meta/multi_objective``.

Attributes:
    MORLWeightOptimizer: Pareto-based weight optimiser.
    ParetoFront, ParetoSolution: The front and its points.
    calculate_objectives: ``efficiency`` / ``violation_rate`` of a metrics mapping.
"""

from __future__ import annotations

from .pareto_front import ParetoFront
from .pareto_solution import ParetoSolution
from .weight_optimizer import MORLWeightOptimizer, calculate_objectives

__all__ = ["MORLWeightOptimizer", "ParetoFront", "ParetoSolution", "calculate_objectives"]
