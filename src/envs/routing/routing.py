"""Shared environment of the routing problems: elementary routes from a depot under resource constraints.

Adapted from WSmart-Route ``logic/src/envs/base/routing.py``. The upstream class also served waste-collection
variants (road distance-matrix files, mandatory bins, multi-day demand); those branches are domain-specific and
not ported. Vocabulary changes: the per-node quantity is ``demand`` (upstream ``waste``) and the collected total
is ``collected`` (upstream ``collected_waste``).

State keys after ``reset`` (``B`` = batch, ``N`` = customers, node 0 = depot):

========================  ==================  ==========================================================
key                       shape / dtype       meaning
========================  ==================  ==========================================================
``locs``                  ``[B, N+1, 2]``     coordinates, depot first
``depot``                 ``[B, 2]``          depot coordinates
``demand`` (if present)   ``[B, N+1]``        per-node quantity, depot 0
``current_node``          ``[B, 1]`` long     node the vehicle is at
``prev_node``             ``[B]`` long        node before the last move
``visited``               ``[B, N+1]`` bool   customers served (depot index set at reset)
``tour``                  ``[B, t]`` long     actions taken so far
``tour_length``           ``[B]``             distance travelled so far (no closing leg)
``step_distance``         ``[B]``             length of the last move
``collected``             ``[B]``             demand collected so far
``finished``              ``[B]`` bool        explicit-stop flag
``action_mask``           ``[B, N+1]`` bool   True = feasible
``i``                     ``[B]`` long        step counter
``done``                  ``[B, 1]`` bool     episode finished (absorbing)
========================  ==================  ==========================================================

Attributes:
    RoutingEnv: Shared routing environment.

Example:
    >>> class MyEnv(RoutingEnv):
    ...     name = "my_problem"
    ...     require_all_customers = True
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch
from tensordict import TensorDictBase

from .base import RoutingEnvBase, as_batch_nodes
from .generators import Generator, RoutingGenerator
from .objectives import distance_objective, profit_objective
from .resources import Resource


class RoutingEnv(RoutingEnvBase):
    """Base environment of the routing problems: elementary routes under resource constraints.

    Attributes:
        name: Environment name.
        node_dim: Raw node feature dimension.
        explicit_stop: If True, choosing the depot while at the depot finishes the route.
        require_all_customers: If True, the episode requires visiting every customer (TSP, CVRP).
        resources: Resource constraints applied to the mask and updated on every step.
        revenue: Reward per collected unit (profit objective).
        cost_weight: Cost per distance unit (profit objective).
    """

    name: str = "routing"
    node_dim: int = 3
    explicit_stop: bool = False
    require_all_customers: bool = False

    def __init__(
        self,
        generator: Generator | None = None,
        generator_params: dict[str, Any] | None = None,
        resources: Sequence[Resource] = (),
        revenue: float = 1.0,
        cost_weight: float = 1.0,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the routing environment.

        Args:
            generator: Instance generator; built from ``generator_params`` (or ``kwargs``) when None.
            generator_params: Generator parameters.
            resources: Resource constraints.
            revenue: Reward per collected unit.
            cost_weight: Cost per distance unit.
            device: Device of the episode tensors.
            kwargs: Generator parameters when ``generator_params`` is None (``num_loc``, ``seed``, ...).
        """
        generator_params = generator_params or kwargs
        if generator is None:
            generator = RoutingGenerator(**generator_params, device=device)
        super().__init__(generator=generator, generator_params=generator_params, device=device, **kwargs)
        self.resources: tuple[Resource, ...] = tuple(resources)
        self.revenue = revenue
        self.cost_weight = cost_weight

    # ------------------------------------------------------------------ reset

    def _needs_depot_prepend(self, tensordict: TensorDictBase) -> bool:
        """Whether ``locs`` holds customers only and the depot must be prepended.

        Args:
            tensordict: Instance.

        Returns:
            True when the depot is not ``locs[:, 0]``.
        """
        if "depot" not in tensordict:
            return False
        locs = cast(torch.Tensor, tensordict["locs"])
        gen_n = getattr(self.generator, "num_loc", None)
        if gen_n is not None and locs.shape[-2] == gen_n + 1:
            return False
        if gen_n is not None and locs.shape[-2] == gen_n:
            return True
        return not torch.allclose(locs[..., 0, :], cast(torch.Tensor, tensordict["depot"]), atol=1e-4)

    def _reset_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Prepend the depot, initialise the tracking fields and the resources.

        Args:
            tensordict: Instance (or an initial state, returned unchanged).

        Returns:
            The initial state.
        """
        if "visited" in tensordict:
            return tensordict

        device = tensordict.device
        bs = tensordict.batch_size
        locs = cast(torch.Tensor, tensordict["locs"])
        demand = cast(torch.Tensor | None, tensordict.get("demand", None))

        if self._needs_depot_prepend(tensordict):
            locs = torch.cat([cast(torch.Tensor, tensordict["depot"]).unsqueeze(1), locs], dim=1)
            tensordict["locs"] = locs
        if demand is not None and demand.shape[-1] == locs.shape[-2] - 1:
            tensordict["demand"] = torch.cat([torch.zeros(*bs, 1, device=device), demand], dim=1)

        num_nodes = locs.shape[-2]
        tensordict["current_node"] = torch.zeros(*bs, 1, dtype=torch.long, device=device)
        tensordict["prev_node"] = torch.zeros(*bs, dtype=torch.long, device=device)
        visited = torch.zeros(*bs, num_nodes, dtype=torch.bool, device=device)
        visited[..., 0] = True
        tensordict["visited"] = visited
        tensordict["tour"] = torch.zeros(*bs, 0, dtype=torch.long, device=device)
        tensordict["tour_length"] = torch.zeros(*bs, dtype=torch.float32, device=device)
        tensordict["step_distance"] = torch.zeros(*bs, dtype=torch.float32, device=device)
        tensordict["collected"] = torch.zeros(*bs, dtype=torch.float32, device=device)
        tensordict["finished"] = torch.zeros(*bs, dtype=torch.bool, device=device)

        for res in self.resources:
            res.reset(tensordict)
        return tensordict

    # ------------------------------------------------------------------ step

    def _step_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Forward-only routing step: distance, visited flags, tour, collected demand and resources.

        Args:
            tensordict: State copy with ``action``.

        Returns:
            The updated state.
        """
        action = as_batch_nodes(cast(torch.Tensor, tensordict["action"]))
        current = as_batch_nodes(cast(torch.Tensor, tensordict.get("current_node", torch.zeros_like(action))))
        is_depot = action == 0
        was_at_depot = current == 0

        finished = cast(torch.Tensor, tensordict.get("finished", torch.zeros_like(is_depot, dtype=torch.bool)))
        if self.explicit_stop:
            finished = finished | (is_depot & was_at_depot)

        locs = cast(torch.Tensor, tensordict["locs"])
        dm = cast(torch.Tensor | None, tensordict.get("dm", None))
        if dm is not None:
            distance = dm[torch.arange(locs.size(0), device=locs.device), current, action]
        else:
            current_loc = locs.gather(1, current[:, None, None].expand(-1, -1, 2)).squeeze(1)
            next_loc = locs.gather(1, action[:, None, None].expand(-1, -1, 2)).squeeze(1)
            distance = torch.norm(next_loc - current_loc, dim=-1)

        tensordict["step_distance"] = distance
        tensordict["prev_node"] = current.clone()
        tensordict["tour_length"] = cast(torch.Tensor, tensordict["tour_length"]) + distance
        tensordict["visited"] = cast(torch.Tensor, tensordict["visited"]).scatter(1, action.unsqueeze(-1), True)
        tensordict["current_node"] = action.unsqueeze(-1)
        tensordict["tour"] = torch.cat([cast(torch.Tensor, tensordict["tour"]), action.unsqueeze(-1)], dim=-1)
        tensordict["finished"] = finished

        demand = cast(torch.Tensor | None, tensordict.get("demand", None))
        if demand is not None:
            demand_at_node = demand.gather(1, action.unsqueeze(-1)).squeeze(-1) if demand.dim() > 1 else demand
            tensordict["collected"] = cast(torch.Tensor, tensordict["collected"]) + demand_at_node * (~is_depot).float()

        for res in self.resources:
            res.step(tensordict, action, is_depot)
        return tensordict

    # ------------------------------------------------------------------ mask / done / reward

    def _get_action_mask(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Unvisited customers within the resource limits; the depot rule depends on the problem.

        Args:
            tensordict: State.

        Returns:
            Bool mask ``[B, N+1]`` (True = feasible).
        """
        mask = ~cast(torch.Tensor, tensordict["visited"]).clone()
        for res in self.resources:
            mask = mask & ~res.exceeds_limit(tensordict)

        if self.require_all_customers:
            # Depot is valid unless already at the depot with feasible customers left.
            at_depot = cast(torch.Tensor, tensordict["current_node"]).reshape(-1) == 0
            has_valid_cust = mask[:, 1:].any(dim=-1)
            mask[:, 0] = ~(at_depot & has_valid_cust)
        else:
            # Profitable routing: returning to the depot is always valid.
            mask[:, 0] = True

        finished = cast(torch.Tensor | None, tensordict.get("finished", None))
        if self.explicit_stop and finished is not None:
            mask[finished, 1:] = False
            mask[finished, 0] = True
        return mask

    def _check_done(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Episode termination.

        Args:
            tensordict: Next state.

        Returns:
            Bool tensor ``[B]``.
        """
        current = cast(torch.Tensor, tensordict["current_node"]).reshape(-1)
        step = cast(torch.Tensor, tensordict["i"]).reshape(-1)
        if self.require_all_customers:
            all_cust_done = cast(torch.Tensor, tensordict["visited"])[..., 1:].all(dim=-1)
            return all_cust_done & (current == 0) & (step > 0)
        if self.explicit_stop:
            mask = cast(torch.Tensor | None, tensordict.get("action_mask", None))
            if mask is None:
                mask = self._get_action_mask(tensordict)
            exhausted = (current == 0) & (step > 0) & ~mask[:, 1:].any(dim=1)
            return cast(torch.Tensor, tensordict["finished"]) | exhausted
        return (current == 0) & (step > 0)

    def _return_distance(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Distance from the current node back to the depot.

        Args:
            tensordict: State.

        Returns:
            Distance ``[B]``.
        """
        current = cast(torch.Tensor, tensordict["current_node"]).reshape(-1)
        locs = cast(torch.Tensor, tensordict["locs"])
        dm = cast(torch.Tensor | None, tensordict.get("dm", None))
        if dm is not None:
            return dm[torch.arange(locs.size(0), device=locs.device), current, 0]
        current_loc = locs.gather(1, current[:, None, None].expand(-1, -1, 2)).squeeze(1)
        return torch.norm(locs[:, 0, :] - current_loc, dim=-1)

    def _get_reward(self, tensordict: TensorDictBase, actions: torch.Tensor | None = None) -> torch.Tensor:
        """Reward with the closing return-to-depot leg.

        Cost problems (``require_all_customers``) return ``-total_distance``; the others return
        ``collected * revenue - total_distance * cost_weight``.

        Args:
            tensordict: State.
            actions: Unused.

        Returns:
            Reward ``[B]``.
        """
        cost = cast(torch.Tensor, tensordict["tour_length"])
        current = cast(torch.Tensor, tensordict["current_node"]).reshape(-1)
        not_at_depot = (current != 0).float()
        total_cost = cost + self._return_distance(tensordict) * not_at_depot
        if self.require_all_customers:
            return cast(torch.Tensor, distance_objective(total_cost))
        collected = cast(torch.Tensor, tensordict.get("collected", torch.zeros_like(total_cost)))
        return cast(torch.Tensor, profit_objective(collected, total_cost, revenue=self.revenue, cost=self.cost_weight))


__all__ = ["RoutingEnv"]
