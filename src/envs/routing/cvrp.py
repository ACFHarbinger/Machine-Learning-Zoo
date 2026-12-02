"""Capacitated Vehicle Routing Problem (CVRP): environment, generator and static evaluator.

Adapted from WSmart-Route ``logic/src/envs/cvrp.py``. The vehicle serves every customer from the depot and
returns to refill whenever its load would be exceeded; the objective is the total distance.

Instance keys: ``locs`` ``[B, N, 2]``, ``depot`` ``[B, 2]``, ``demand`` ``[B, N]`` (integer demand divided by
the raw ``capacity`` table value), ``vehicle_capacity`` ``[B]`` (normalised, 1.0) and ``capacity`` ``[B]`` (same
as ``vehicle_capacity``). After reset, ``demand`` is ``[B, N+1]`` (depot 0) and :class:`LoadResource` adds
``remaining_capacity`` / ``used_capacity`` ``[B]``.

Difference from upstream: the demands are drawn from the generator's private ``torch.Generator`` (upstream drew
them from the global torch RNG), so ``seed=`` makes whole instances reproducible.

Attributes:
    CAPACITIES: Raw vehicle capacity per problem size (the usual CVRP benchmark table).
    CVRPGenerator: Instance generator.
    CVRPEnv: CVRP environment (reward = -total distance).
    CVRP: Static evaluator.
    evaluate_cvrp_tour: Vectorised tour evaluation with a per-trip capacity check.
    CVRP_SPEC: Problem specification.

Example:
    >>> env = CVRPEnv(num_loc=10, seed=0)
    >>> td = env.reset(batch_size=[2])
    >>> td["demand"].shape, td["remaining_capacity"].shape
    (torch.Size([2, 11]), torch.Size([2]))
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import torch
from tensordict import TensorDict

from .generators import RoutingGenerator
from .objectives import distance_objective
from .problem import BaseProblem, calc_cumulative_trip_load, closed_tour_length
from .registry import register_routing_env, register_routing_generator
from .resources import LoadResource
from .routing import RoutingEnv
from .spec import PROBLEMS, ProblemSpec

CAPACITIES: dict[int, float] = {
    10: 20.0,
    15: 25.0,
    20: 30.0,
    30: 33.0,
    40: 37.0,
    50: 40.0,
    60: 43.0,
    75: 45.0,
    100: 50.0,
    125: 55.0,
    150: 60.0,
    200: 70.0,
    500: 100.0,
    1000: 150.0,
}


@register_routing_generator("cvrp")
class CVRPGenerator(RoutingGenerator):
    """Generator of CVRP instances.

    Attributes:
        min_demand: Minimum integer demand (before normalisation).
        max_demand: Maximum integer demand (before normalisation).
        vehicle_capacity: Normalised vehicle capacity.
        capacity: Raw capacity used for normalisation.
    """

    def __init__(
        self,
        num_loc: int = 50,
        min_loc: float = 0.0,
        max_loc: float = 1.0,
        loc_distribution: str | Callable[..., torch.Tensor] = "uniform",
        min_demand: int = 1,
        max_demand: int = 9,
        vehicle_capacity: float = 1.0,
        capacity: float | None = None,
        depot_type: str = "random",
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the CVRP generator.

        Args:
            num_loc: Number of customers.
            min_loc: Lower coordinate bound.
            max_loc: Upper coordinate bound.
            loc_distribution: Location distribution.
            min_demand: Minimum integer demand.
            max_demand: Maximum integer demand.
            vehicle_capacity: Normalised vehicle capacity.
            capacity: Raw capacity for normalisation (default: :data:`CAPACITIES` entry, else 50).
            depot_type: Depot placement.
            device: Device of the generated tensors.
            kwargs: Forwarded to :class:`RoutingGenerator` (``seed`` ...).
        """
        super().__init__(
            num_loc=num_loc,
            min_loc=min_loc,
            max_loc=max_loc,
            loc_distribution=loc_distribution,
            depot_type=depot_type,
            device=device,
            **kwargs,
        )
        self.min_demand = min_demand
        self.max_demand = max_demand
        self.vehicle_capacity = vehicle_capacity
        self.capacity = capacity if capacity is not None else CAPACITIES.get(num_loc, 50.0)
        self._record_init(
            min_demand=min_demand, max_demand=max_demand, vehicle_capacity=vehicle_capacity, capacity=capacity
        )

    def _generate(self, batch_size: tuple[int, ...]) -> TensorDict:
        """Draw a batch of CVRP instances.

        Args:
            batch_size: Batch shape.

        Returns:
            TensorDict with ``locs``, ``depot``, ``demand``, ``vehicle_capacity`` and ``capacity``.
        """
        td = super()._generate(batch_size)
        bs = tuple(td.batch_size)
        draws = torch.randint(
            self.min_demand,
            self.max_demand + 1,
            size=(*bs, self.num_loc),
            device=self.device,
            generator=self.generator,
        )
        td["demand"] = draws.float() / self.capacity
        td["vehicle_capacity"] = torch.full(bs, self.vehicle_capacity, device=self.device, dtype=torch.float32)
        td["capacity"] = td["vehicle_capacity"].clone()
        return td


def evaluate_cvrp_tour(
    dataset: Mapping[str, Any],
    pi: torch.Tensor,
    dist_matrix: torch.Tensor | None = None,
    capacity: float | None = None,
    **kwargs: Any,
) -> dict[str, torch.Tensor]:
    """Vectorised evaluation of CVRP tours.

    Args:
        dataset: Instance (customer-only ``locs``) or reset state (``locs`` with depot).
        pi: Tours ``[B, L]`` (depot 0 separates trips).
        dist_matrix: Optional distance matrix.
        capacity: Optional vehicle capacity overriding the dataset value.
        kwargs: Unused.

    Returns:
        ``cost``, ``reward``, ``length``, ``demand`` (total served), ``overflows`` (worst trip excess),
        ``valid`` (no trip exceeds the capacity) and ``total`` tensors ``[B]``.
    """
    if pi.dim() == 1:
        pi = pi.unsqueeze(0)
    bs, seq_len = pi.shape
    device = pi.device
    if seq_len == 0:
        z = torch.zeros(bs, device=device)
        return {
            "cost": z,
            "reward": z,
            "length": z,
            "demand": z,
            "overflows": z,
            "valid": torch.ones(bs, dtype=torch.bool, device=device),
            "total": z,
        }

    locs = dataset["locs"] if "locs" in dataset else dataset.get("loc")
    depot = dataset.get("depot")
    full: torch.Tensor | None = None
    if locs is not None:
        if locs.dim() == 2:
            locs = locs.unsqueeze(0).expand(bs, -1, -1)
        demand_like = cast(torch.Tensor, dataset.get("demand", locs))
        if depot is not None and (
            locs.size(1) == demand_like.size(-1)
            and "visited" not in dataset
            and not torch.allclose(locs[:, 0, :], depot if depot.dim() == 2 else depot.unsqueeze(0), atol=1e-4)
        ):
            depot_2d = depot.unsqueeze(1) if depot.dim() == 2 else depot.unsqueeze(0).unsqueeze(1)
            if depot_2d.size(0) != bs:
                depot_2d = depot_2d.expand(bs, -1, -1)
            full = torch.cat([depot_2d, locs], dim=1)
        else:
            full = locs

    dm_input = dist_matrix if dist_matrix is not None else dataset.get("dist_matrix", dataset.get("dm"))
    if isinstance(dm_input, torch.Tensor):
        length = closed_tour_length(dm_input, pi)
    elif full is not None:
        coords = full.gather(1, pi.unsqueeze(-1).expand(*pi.shape, full.size(-1)))
        depot_coord = full[:, 0:1, :]
        length = (
            (coords[:, 1:] - coords[:, :-1]).norm(p=2, dim=-1).sum(dim=1)
            + (coords[:, 0:1] - depot_coord).norm(p=2, dim=-1).squeeze(1)
            + (coords[:, -1:] - depot_coord).norm(p=2, dim=-1).squeeze(1)
        )
    else:
        length = torch.zeros(bs, device=device)

    raw_demand = dataset.get("demand")
    overflows = torch.zeros(bs, device=device)
    if raw_demand is not None:
        if raw_demand.dim() == 1:
            raw_demand = raw_demand.unsqueeze(0).expand(bs, -1)
        if full is not None:
            num_nodes = full.size(1)
        elif isinstance(dm_input, torch.Tensor):
            num_nodes = dm_input.size(-1)
        else:
            num_nodes = raw_demand.size(1)
        if raw_demand.size(1) == num_nodes - 1:
            full_demand = torch.cat([torch.zeros(bs, 1, device=device), raw_demand], dim=-1)
        else:
            full_demand = raw_demand
        d_seq = full_demand.gather(1, pi)
        total_demand = d_seq.sum(dim=-1)

        cap_val = capacity if capacity is not None else dataset.get("vehicle_capacity", dataset.get("capacity", 1.0))
        cap_t = torch.as_tensor(cap_val, dtype=torch.float32, device=device).reshape(-1)
        if cap_t.size(0) != bs:
            cap_t = cap_t.expand(bs)
        trip_loads = calc_cumulative_trip_load(d_seq, pi)
        overflows = (trip_loads.max(dim=-1).values - cap_t).clamp(min=0.0)
    else:
        total_demand = torch.zeros(bs, device=device)

    return {
        "cost": length,
        "reward": cast(torch.Tensor, distance_objective(length)),
        "length": length,
        "demand": total_demand,
        "overflows": overflows,
        "valid": overflows <= 1e-5,
        "total": length,
    }


class CVRP(BaseProblem):
    """Static evaluation of CVRP tours."""

    NAME: str = "cvrp"

    @staticmethod
    def evaluate_tour(
        dataset: Mapping[str, Any],
        pi: torch.Tensor,
        dist_matrix: torch.Tensor | None = None,
        capacity: float | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Evaluate CVRP tours (see :func:`evaluate_cvrp_tour`).

        Args:
            dataset: Instance or reset state.
            pi: Tours ``[B, L]``.
            dist_matrix: Optional distance matrix.
            capacity: Optional capacity override.
            kwargs: Unused.

        Returns:
            Evaluation tensors ``[B]``.
        """
        return evaluate_cvrp_tour(dataset, pi, dist_matrix=dist_matrix, capacity=capacity, **kwargs)


@register_routing_env("cvrp")
class CVRPEnv(RoutingEnv):
    """CVRP environment on the routing base (reward = -total distance)."""

    name: str = "cvrp"
    node_dim: int = 2
    require_all_customers: bool = True
    problem = CVRP

    def __init__(
        self,
        generator: CVRPGenerator | None = None,
        generator_params: dict[str, Any] | None = None,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the CVRP environment.

        Args:
            generator: Instance generator (built from ``generator_params`` / ``kwargs`` when None).
            generator_params: Generator parameters.
            device: Device of the episode tensors.
            kwargs: Generator parameters when ``generator_params`` is None.
        """
        generator_params = generator_params or kwargs
        if generator is None:
            generator = CVRPGenerator(**generator_params, device=device)
        super().__init__(
            generator=generator,
            generator_params=generator_params,
            resources=(LoadResource(limit_key="vehicle_capacity", demand_key="demand"),),
            revenue=0.0,
            cost_weight=1.0,
            device=device,
            **kwargs,
        )

    def _check_solution(self, td: Any, actions: torch.Tensor) -> torch.Tensor:
        """Elementary tours whose trips respect the vehicle capacity.

        Args:
            td: Reset initial state.
            actions: Tours ``[B, L]``.

        Returns:
            Bool tensor ``[B]``.
        """
        return super()._check_solution(td, actions) & CVRP.evaluate_tour(td, actions)["valid"]


CVRP_SPEC = PROBLEMS.register(
    ProblemSpec(
        name="cvrp",
        objective=distance_objective,
        metrics=("cost", "reward", "length", "demand", "overflows"),
        env_target=f"{__name__}:CVRPEnv",
        expand_pool=False,
    )
)

__all__ = ["CAPACITIES", "CVRP", "CVRP_SPEC", "CVRPEnv", "CVRPGenerator", "evaluate_cvrp_tour"]
