"""Travelling Salesman Problem (TSP): environment, generator and static evaluator.

Adapted from WSmart-Route ``logic/src/envs/tsp.py``. The tour starts and ends at the depot (node 0), which
the environment prepends to the customer locations. Like upstream, the depot may be revisited mid-tour (the mask
only forbids staying at the depot while customers remain); with Euclidean distances such detours never shorten a
tour.

Instance keys: ``locs`` ``[B, N, 2]``, ``depot`` ``[B, 2]``. See :mod:`src.envs.routing.routing` for the state.

Attributes:
    TSPGenerator: Customer locations plus a depot.
    TSPEnv: TSP environment (reward = -tour length).
    TSP: Static evaluator.
    TSP_SPEC: Problem specification registered in :data:`~src.envs.routing.spec.PROBLEMS`.

Example:
    >>> env = TSPEnv(num_loc=8, seed=0)
    >>> td = env.reset(batch_size=[4])
    >>> td["locs"].shape
    torch.Size([4, 9, 2])
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from .generators import RoutingGenerator
from .problem import BaseProblem, full_locs
from .registry import register_routing_env, register_routing_generator
from .routing import RoutingEnv
from .spec import PROBLEMS, ProblemSpec


@register_routing_generator("tsp")
class TSPGenerator(RoutingGenerator):
    """Generator of TSP instances: customer locations and a depot."""


class TSP(BaseProblem):
    """Static evaluation of TSP tours."""

    NAME = "tsp"

    @staticmethod
    def evaluate_tour(
        dataset: Mapping[str, Any],
        pi: torch.Tensor,
        dist_matrix: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Closed tour length of ``pi``.

        Args:
            dataset: Instance or reset state.
            pi: Tours ``[B, L]`` over node indices (depot 0).
            dist_matrix: Optional distance matrix ``[N, N]`` or ``[B, N, N]``.
            kwargs: Unused.

        Returns:
            ``cost`` (= length), ``reward`` (= -length), ``length``, ``valid``, ``total`` tensors ``[B]``.
        """
        if pi.size(-1) <= 1:
            z = torch.zeros(pi.size(0), device=pi.device)
            return {"cost": z, "reward": z, "length": z, "valid": torch.ones_like(z, dtype=torch.bool), "total": z}
        if dist_matrix is not None:
            length = TSP._cost_from_matrix(pi, dist_matrix)
        elif "cost_matrix" in dataset:
            length = TSP._cost_from_matrix(pi, dataset["cost_matrix"])
        else:
            length = TSP._cost_from_locs(pi, full_locs(dataset))
        return {
            "cost": length,
            "reward": -length,
            "length": length,
            "valid": torch.ones_like(length, dtype=torch.bool),
            "total": length,
        }

    @staticmethod
    def _cost_from_locs(pi: torch.Tensor, locs: torch.Tensor) -> torch.Tensor:
        """Closed-loop Euclidean length.

        Args:
            pi: Tours ``[B, L]``.
            locs: Coordinates ``[B, N, 2]``.

        Returns:
            Lengths ``[B]``.
        """
        visited = locs.gather(1, pi.unsqueeze(-1).expand(*pi.shape, locs.shape[-1]))
        closed = torch.cat([visited, visited[:, :1]], dim=1)
        return (closed[:, 1:] - closed[:, :-1]).norm(dim=-1).sum(dim=-1)

    @staticmethod
    def _cost_from_matrix(pi: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
        """Closed-loop length from a distance matrix.

        Args:
            pi: Tours ``[B, L]``.
            mat: Distance matrix ``[N, N]`` or ``[B, N, N]``.

        Returns:
            Lengths ``[B]``.
        """
        bsz, n = pi.shape
        if mat.dim() == 2:
            mat = mat.unsqueeze(0).expand(bsz, -1, -1)
        pi_closed = torch.cat([pi, pi[:, :1]], dim=1)
        batch_idx = torch.arange(bsz, device=pi.device).unsqueeze(1).expand(bsz, n)
        return mat[batch_idx, pi_closed[:, :-1], pi_closed[:, 1:]].sum(dim=-1)


@register_routing_env("tsp")
class TSPEnv(RoutingEnv):
    """TSP environment on the routing base (reward = -tour length)."""

    name: str = "tsp"
    node_dim: int = 2
    require_all_customers: bool = True
    problem = TSP

    def __init__(
        self,
        generator: TSPGenerator | None = None,
        generator_params: dict[str, Any] | None = None,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the TSP environment.

        Args:
            generator: Instance generator (built from ``generator_params`` / ``kwargs`` when None).
            generator_params: Generator parameters (``num_loc``, ``seed``, ...).
            device: Device of the episode tensors.
            kwargs: Generator parameters when ``generator_params`` is None.
        """
        generator_params = generator_params or kwargs
        if generator is None:
            generator = TSPGenerator(**generator_params, device=device)
        super().__init__(
            generator=generator,
            generator_params=generator_params,
            resources=(),
            revenue=0.0,
            cost_weight=1.0,
            device=device,
            **kwargs,
        )


def _tsp_objective(distance: Any, **kwargs: Any) -> float:
    """TSP objective (negative distance).

    Args:
        distance: Tour length.
        kwargs: Unused.

    Returns:
        ``-distance``.
    """
    return -float(distance)


TSP_SPEC = PROBLEMS.register(
    ProblemSpec(
        name="tsp",
        objective=_tsp_objective,
        metrics=("cost", "reward", "length"),
        env_target=f"{__name__}:TSPEnv",
        expand_pool=False,
    )
)

__all__ = ["TSP", "TSP_SPEC", "TSPEnv", "TSPGenerator"]
