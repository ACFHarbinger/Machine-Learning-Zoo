"""Neural construction followed by heuristic refinement.

Adapted from WSmart-Route ``logic/src/models/core/hybrid_attention_model/hybrid_neural_heuristic_policy.py``: a
constructive neural policy builds a solution, then a heuristic solver refines it starting from the neural actions
(``heuristic_policy(td, env, initial_solution=actions, ...)``); the heuristic's output is returned.

Upstream's refiners were vectorised ALNS and HGS solvers, which are not ported. :class:`LocalSearchRefiner` is a
small refiner with the same call signature built on the ported 2-opt / relocate / swap operators (TSP). Any object
with that signature can be used instead.

Attributes:
    LocalSearchRefiner: Refine TSP solutions with local-search operators.
    NeuralHeuristicHybrid: The hybrid policy, registered as ``"nco_neural_heuristic_hybrid"``.

Example:
    >>> hybrid = NeuralHeuristicHybrid(neural_policy, LocalSearchRefiner())
    >>> out = hybrid(env.reset(instances), env, strategy="greedy")
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ....exceptions import ConfigurationError
from ...registry import register_model
from ..common.autoregressive import ConstructivePolicy
from .hybrid_two_step_policy import Operator, actions_to_tours
from .operators import DEFAULT_OPERATORS


class LocalSearchRefiner(nn.Module):
    """Applies local-search operators in turn to the closed tours of an initial TSP solution.

    Attributes:
        operators: Operators applied in order, ``rounds`` times.
        rounds: Passes over the operators.
        max_iterations: ``max_iterations`` of each operator call.
        generator: Generator of the sampled operators.
    """

    def __init__(
        self,
        operators: Sequence[Operator] | None = None,
        rounds: int = 1,
        max_iterations: int = 50,
        seed: int = 0,
    ) -> None:
        """Build the refiner.

        Args:
            operators: Operators (default: 2-opt, relocate, swap).
            rounds: Passes over the operators.
            max_iterations: Iterations per operator call.
            seed: Seed of the sampled operators.
        """
        super().__init__()
        self.operators = list(operators) if operators is not None else list(DEFAULT_OPERATORS)
        self.rounds = rounds
        self.max_iterations = max_iterations
        self.generator = torch.Generator().manual_seed(seed)

    def forward(
        self, td: TensorDictBase, env: Any, initial_solution: torch.Tensor, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        """Refine ``initial_solution``.

        Args:
            td: Reset state ``[B]``.
            env: Routing environment.
            initial_solution: Actions ``[B, L]`` visiting every customer once.
            kwargs: Unused.

        Returns:
            ``reward`` ``[B]`` and ``actions`` ``[B, N + 1]`` (closed tour without the leading depot).
        """
        locs = cast(torch.Tensor, td["locs"])
        dist = torch.cdist(locs, locs)
        tours = actions_to_tours(initial_solution, locs.size(1))
        for _ in range(self.rounds):
            for operator_fn in self.operators:
                tours = operator_fn(tours, dist, max_iterations=self.max_iterations, generator=self.generator)
        actions = tours[:, 1:]
        return {"reward": cast(torch.Tensor, env.evaluate(td, actions)["reward"]), "actions": actions}


@register_model("nco_neural_heuristic_hybrid")
class NeuralHeuristicHybrid(ConstructivePolicy):
    """Neural construction, then heuristic refinement of the constructed solution.

    Attributes:
        neural_policy: Constructive policy of stage 1.
        heuristic_policy: Refiner of stage 2.
    """

    def __init__(self, neural_policy: nn.Module, heuristic_policy: nn.Module, **kwargs: Any) -> None:
        """Build the hybrid.

        Args:
            neural_policy: Constructive policy.
            heuristic_policy: Refiner ``(td, env, initial_solution=..., **kwargs) -> dict``.
            kwargs: Passed to :class:`ConstructivePolicy` (``seed``, ...).
        """
        super().__init__(env_name=getattr(neural_policy, "env_name", None), **kwargs)
        self.neural_policy = neural_policy
        self.heuristic_policy = heuristic_policy

    def forward(
        self,
        td: TensorDictBase,
        env: Any = None,
        strategy: str = "greedy",
        num_starts: int = 1,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Construct then refine.

        Args:
            td: Reset state ``[B]``.
            env: Environment.
            strategy: Construction strategy.
            num_starts: Unused (as upstream).
            kwargs: Passed to both stages.

        Returns:
            The refiner's output.

        Raises:
            ConfigurationError: Without an environment.
        """
        if env is None:
            raise ConfigurationError("NeuralHeuristicHybrid.forward needs an environment")
        neural_out = self.neural_policy(td, env, strategy=strategy, **kwargs)
        return cast(dict[str, Any], self.heuristic_policy(td, env, initial_solution=neural_out["actions"], **kwargs))


__all__ = ["LocalSearchRefiner", "NeuralHeuristicHybrid"]
