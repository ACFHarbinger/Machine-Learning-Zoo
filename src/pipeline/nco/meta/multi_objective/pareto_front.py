"""Bounded set of non-dominated solutions.

Adapted from WSmart-Route ``logic/src/pipeline/learning/meta/multi_objective/pareto_front.py`` (unchanged).

Attributes:
    ParetoFront: Non-dominated set with FIFO pruning beyond ``max_size``.

Example:
    >>> front = ParetoFront(max_size=10)
    >>> front.add_solution(ParetoSolution({}, {"efficiency": 1.0, "violation_rate": 0.0}, 1.0))
    True
"""

from __future__ import annotations

from .pareto_solution import ParetoSolution


class ParetoFront:
    """Non-dominated solutions.

    Attributes:
        solutions: The front.
        max_size: Maximum size (the oldest solution is dropped beyond it).
    """

    def __init__(self, max_size: int = 50) -> None:
        """Build an empty front.

        Args:
            max_size: Maximum size.
        """
        self.solutions: list[ParetoSolution] = []
        self.max_size = max_size

    def add_solution(self, solution: ParetoSolution) -> bool:
        """Add ``solution`` unless an existing one dominates it; drop the ones it dominates.

        Args:
            solution: Candidate.

        Returns:
            Whether it was added.
        """
        for existing in self.solutions:
            if existing.dominates(solution):
                return False
        self.solutions = [s for s in self.solutions if not solution.dominates(s)]
        self.solutions.append(solution)
        if len(self.solutions) > self.max_size:
            self.solutions.pop(0)
        return True


__all__ = ["ParetoFront"]
