"""Asymmetric Travelling Salesman Problem (ATSP): environment, generator and static evaluator.

Adapted from WSmart-Route ``logic/src/envs/atsp.py``. An instance is a random asymmetric distance matrix
``cost_matrix`` ``[B, N, N]`` with a zero diagonal; with ``tmat_class=True`` (default) the triangle inequality is
enforced by shortest-path relaxation (the "TMAT" class of the MatNet paper, "Matrix Encoding Networks for Neural
Combinatorial Optimization", 2021, arXiv:2106.11113). There is no depot and no coordinates: node 0 is the fixed
start of the tour (it is marked visited at reset), the actions visit the other ``N - 1`` nodes, and the reward
closes the tour back to node 0.

State keys after ``reset``: ``cost_matrix`` ``[B, N, N]``, ``current_node`` ``[B, 1]``, ``first_node`` ``[B]``,
``visited`` ``[B, N]``, ``tour`` ``[B, t]``, ``tour_length`` ``[B]`` (no closing leg), ``action_mask``
``[B, N]`` (True = feasible: the unvisited nodes), ``i``, ``done``.

Differences from upstream (interface level):

* ``current_node`` is ``[B, 1]`` like the other routing envs (upstream ``[B]``).
* ``done`` is absorbing (see :mod:`src.envs.routing.base`): once every node is visited the mask allows only node
  0, and that padding move is a no-op (no distance, the current node is kept), so padded action sequences keep
  the reward of the tour.
* :meth:`ATSP.evaluate_tour` measures the tour the environment builds, ``0 -> pi_1 -> ... -> pi_L -> 0``
  (:func:`~src.envs.routing.problem.closed_tour_length`, so trailing ``0`` padding is free). Upstream closed the
  cycle ``pi_L -> pi_1`` over the actions only, which skips node 0 and disagrees with the environment reward.
* The node count of a reset state is ``cost_matrix.size(-1)``; the multistart helpers start from the ``N - 1``
  nodes other than node 0.

Attributes:
    ATSPGenerator: Random asymmetric distance matrices.
    ATSPEnv: ATSP environment (reward = -closed tour length).
    ATSP: Static evaluator.
    ATSP_SPEC: Problem specification registered in :data:`~src.envs.routing.spec.PROBLEMS`.

Example:
    >>> env = ATSPEnv(num_loc=6, seed=0)
    >>> td = env.reset(batch_size=[4])
    >>> td["cost_matrix"].shape, td["action_mask"].shape
    (torch.Size([4, 6, 6]), torch.Size([4, 6]))
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase

from ...exceptions import ConfigurationError
from .base import RoutingEnvBase, as_batch_nodes
from .generators import Generator
from .problem import BaseProblem, closed_tour_length
from .registry import register_routing_env, register_routing_generator
from .spec import PROBLEMS, ProblemSpec


@register_routing_generator("atsp")
class ATSPGenerator(Generator):
    """Random asymmetric distance matrices ``[*B, num_loc, num_loc]`` with a zero diagonal.

    Attributes:
        min_dist: Lower bound of the drawn distances.
        max_dist: Upper bound of the drawn distances.
        tmat_class: Enforce the triangle inequality by relaxation through every intermediate node.
    """

    def __init__(
        self,
        num_loc: int = 10,
        min_dist: float = 0.0,
        max_dist: float = 1.0,
        tmat_class: bool = True,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the generator.

        Args:
            num_loc: Number of nodes (node 0 included; ATSP has no separate depot).
            min_dist: Lower bound of the distances.
            max_dist: Upper bound of the distances.
            tmat_class: Enforce the triangle inequality (default True, as upstream).
            device: Device of the generated tensors.
            kwargs: Forwarded to :class:`~src.envs.routing.generators.Generator` (``seed``, ``generator``, ...).

        Raises:
            ConfigurationError: If ``num_loc < 2``.
        """
        if num_loc < 2:
            raise ConfigurationError(f"ATSP needs at least 2 nodes, got num_loc={num_loc}")
        super().__init__(num_loc=num_loc, device=device, **kwargs)
        self.min_dist = min_dist
        self.max_dist = max_dist
        self.tmat_class = tmat_class
        self._record_init(min_dist=min_dist, max_dist=max_dist, tmat_class=tmat_class)

    def _generate(self, batch_size: tuple[int, ...]) -> TensorDict:
        """Draw distance matrices.

        Args:
            batch_size: Batch shape.

        Returns:
            TensorDict with ``cost_matrix`` ``[*B, num_loc, num_loc]``.
        """
        dms = (
            torch.rand(*batch_size, self.num_loc, self.num_loc, device=self.device, generator=self.generator)
            * (self.max_dist - self.min_dist)
            + self.min_dist
        )
        idx = torch.arange(self.num_loc, device=self.device)
        dms[..., idx, idx] = 0.0
        if self.tmat_class:
            for i in range(self.num_loc):
                dms = torch.minimum(dms, dms[..., :, [i]] + dms[..., [i], :])
        return TensorDict({"cost_matrix": dms}, batch_size=list(batch_size), device=self.device)


class ATSP(BaseProblem):
    """Static evaluation of ATSP tours."""

    NAME = "atsp"

    @staticmethod
    def evaluate_tour(
        dataset: Mapping[str, Any],
        pi: torch.Tensor,
        dist_matrix: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Length of the directed tour ``0 -> pi -> 0``.

        Args:
            dataset: Instance or reset state with ``cost_matrix``.
            pi: Actions ``[B, L]`` (node 0 is the implicit start; trailing ``0`` padding is free).
            dist_matrix: Optional matrix used instead of ``dataset["cost_matrix"]``.
            kwargs: Unused.

        Returns:
            ``cost`` (= length), ``reward`` (= -length), ``length``, ``valid`` (all True; the environment's
            :meth:`~src.envs.routing.base.RoutingEnvBase.check_solution` checks feasibility) and ``total``.

        Raises:
            ConfigurationError: Without a distance matrix.
        """
        cost_matrix = dist_matrix if dist_matrix is not None else dataset.get("cost_matrix", None)
        if cost_matrix is None:
            raise ConfigurationError("ATSP evaluation requires 'cost_matrix'")
        cost_matrix = cast(torch.Tensor, cost_matrix)
        if pi.dim() == 1:
            pi = pi.unsqueeze(0).expand(cost_matrix.size(0), -1)
        cost = closed_tour_length(cost_matrix, pi.long())
        return {
            "cost": cost,
            "reward": -cost,
            "length": cost,
            "valid": torch.ones_like(cost, dtype=torch.bool),
            "total": cost,
        }


@register_routing_env("atsp")
class ATSPEnv(RoutingEnvBase):
    """ATSP environment: visit every node once from node 0; reward = -(tour length + closing leg).

    Attributes:
        name: ``"atsp"``.
        node_dim: 0 (no node coordinates).
        problem: :class:`ATSP`.
    """

    name: str = "atsp"
    node_dim: int = 0
    problem = ATSP

    def __init__(
        self,
        generator: ATSPGenerator | None = None,
        generator_params: dict[str, Any] | None = None,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the environment.

        Args:
            generator: Instance generator (built from ``generator_params`` / ``kwargs`` when None).
            generator_params: Generator parameters (``num_loc``, ``seed``, ``tmat_class``, ...).
            device: Device of the episode tensors.
            kwargs: Generator parameters when ``generator_params`` is None.
        """
        generator_params = generator_params or kwargs
        if generator is None:
            generator = ATSPGenerator(**generator_params, device=device)
        super().__init__(generator=generator, generator_params=generator_params, device=device)

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _num_nodes(td: TensorDictBase) -> int:
        """Node count of an instance or state.

        Args:
            td: Instance or state.

        Returns:
            ``N``.
        """
        return int(cast(torch.Tensor, td["cost_matrix"]).size(-1))

    def get_num_starts(self, td: TensorDictBase) -> int:
        """Number of distinct first moves (every node but the fixed start node 0).

        Args:
            td: Reset state.

        Returns:
            ``N - 1``.
        """
        return self._num_nodes(td) - 1

    def max_num_steps(self, td: TensorDictBase) -> int:
        """Step guard of the decoding loops.

        Args:
            td: Reset state.

        Returns:
            ``N + 1`` (``N - 1`` moves plus slack).
        """
        return self._num_nodes(td) + 1

    # ------------------------------------------------------------------ dynamics

    def _reset_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Start every tour at node 0.

        Args:
            tensordict: Instance (or an initial state, returned unchanged).

        Returns:
            The initial state.
        """
        if "visited" in tensordict:
            return tensordict
        device = tensordict.device
        bs = tensordict.batch_size
        n = self._num_nodes(tensordict)
        tensordict["current_node"] = torch.zeros(*bs, 1, dtype=torch.long, device=device)
        tensordict["first_node"] = torch.zeros(*bs, dtype=torch.long, device=device)
        visited = torch.zeros(*bs, n, dtype=torch.bool, device=device)
        visited[..., 0] = True
        tensordict["visited"] = visited
        tensordict["tour"] = torch.zeros(*bs, 0, dtype=torch.long, device=device)
        tensordict["tour_length"] = torch.zeros(*bs, dtype=torch.float32, device=device)
        return tensordict

    def _step_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Move to ``action`` along the directed edge ``current -> action``.

        A move made after every node is visited (the absorbing depot padding) adds no distance and keeps the
        current node.

        Args:
            tensordict: State copy with ``action``.

        Returns:
            The updated state.
        """
        action = as_batch_nodes(cast(torch.Tensor, tensordict["action"]))
        current = as_batch_nodes(cast(torch.Tensor, tensordict["current_node"]))
        visited = cast(torch.Tensor, tensordict["visited"])
        finished = visited.all(dim=-1)
        cost_matrix = cast(torch.Tensor, tensordict["cost_matrix"])
        rows = torch.arange(cost_matrix.size(0), device=cost_matrix.device)
        distance = cost_matrix[rows, current, action] * (~finished).to(cost_matrix.dtype)
        new_current = torch.where(finished, current, action)
        tensordict["tour_length"] = cast(torch.Tensor, tensordict["tour_length"]) + distance
        tensordict["visited"] = visited.scatter(1, action.unsqueeze(-1), True)
        tensordict["current_node"] = new_current.unsqueeze(-1)
        tensordict["tour"] = torch.cat([cast(torch.Tensor, tensordict["tour"]), action.unsqueeze(-1)], dim=-1)
        return tensordict

    def _check_done(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Done once every node is visited.

        Args:
            tensordict: Next state.

        Returns:
            Bool tensor ``[B]``.
        """
        return cast(torch.Tensor, tensordict["visited"]).all(dim=-1)

    def _get_action_mask(self, tensordict: TensorDictBase) -> torch.Tensor:
        """The unvisited nodes (node 0 is visited from the start).

        Args:
            tensordict: State.

        Returns:
            Bool mask ``[B, N]`` (True = feasible).
        """
        return ~cast(torch.Tensor, tensordict["visited"])

    def _get_reward(self, tensordict: TensorDictBase, actions: torch.Tensor | None = None) -> torch.Tensor:
        """Negative tour length including the closing edge ``current -> first_node``.

        Args:
            tensordict: State.
            actions: Unused.

        Returns:
            Reward ``[B]``.
        """
        cost_matrix = cast(torch.Tensor, tensordict["cost_matrix"])
        rows = torch.arange(cost_matrix.size(0), device=cost_matrix.device)
        current = as_batch_nodes(cast(torch.Tensor, tensordict["current_node"]))
        first = as_batch_nodes(cast(torch.Tensor, tensordict["first_node"]))
        closing = cost_matrix[rows, current, first]
        return -(cast(torch.Tensor, tensordict["tour_length"]) + closing)


def _atsp_objective(distance: Any, **kwargs: Any) -> float:
    """ATSP objective (negative distance).

    Args:
        distance: Tour length.
        kwargs: Unused.

    Returns:
        ``-distance``.
    """
    return -float(distance)


ATSP_SPEC = PROBLEMS.register(
    ProblemSpec(
        name="atsp",
        objective=_atsp_objective,
        metrics=("cost", "reward", "length"),
        env_target=f"{__name__}:ATSPEnv",
        expand_pool=False,
    )
)

__all__ = ["ATSP", "ATSP_SPEC", "ATSPEnv", "ATSPGenerator"]
