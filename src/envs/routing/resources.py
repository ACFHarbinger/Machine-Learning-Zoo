"""Declarative resource constraints of the routing environments.

Adapted from WSmart-Route ``logic/src/envs/base/resources.py``. A resource tracks one budget along a route
(vehicle load) and masks the nodes that would exceed it. Only the batched TensorDict path is ported; the
upstream NumPy dict-state path served a classical simulator that is not part of the zoo.

Attributes:
    Resource: Abstract resource constraint.
    LoadResource: Vehicle capacity, refilled at every depot visit.

Example:
    >>> env = CVRPEnv(num_loc=10)  # uses LoadResource(limit_key="vehicle_capacity", demand_key="demand")
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import cast

import torch
from tensordict import TensorDictBase


class Resource(ABC):
    """Declarative resource constraint of a routing environment.

    Attributes:
        name: Resource identifier.
        reset_at_depot: Whether a depot visit restores the resource.
    """

    name: str = "resource"
    reset_at_depot: bool = True

    @abstractmethod
    def reset(self, state: TensorDictBase) -> TensorDictBase:
        """Initialise the resource fields of a freshly reset state.

        Args:
            state: Episode state.

        Returns:
            The same state with the resource fields set.
        """

    @abstractmethod
    def step(self, state: TensorDictBase, action: torch.Tensor, is_depot: torch.Tensor) -> TensorDictBase:
        """Update the resource after a move.

        Args:
            state: Episode state after the move.
            action: Visited node ``[B]``.
            is_depot: Whether the move went to the depot ``[B]``.

        Returns:
            The same state with the resource fields updated.
        """

    @abstractmethod
    def exceeds_limit(self, state: TensorDictBase) -> torch.Tensor:
        """Nodes whose selection would exceed the resource.

        Args:
            state: Episode state.

        Returns:
            Bool tensor ``[B, N]``, True where selecting the node violates the constraint.
        """


class LoadResource(Resource):
    """Vehicle capacity: remaining and used load per trip, refilled at each depot visit.

    Fields written to the state: ``capacity`` ``[B]``, ``remaining_capacity`` ``[B]``, ``used_capacity`` ``[B]``.

    Attributes:
        limit_key: State key of the vehicle capacity.
        demand_key: State key of the per-node demand ``[B, N]`` (depot demand 0).
    """

    name: str = "load"
    reset_at_depot: bool = True

    def __init__(self, limit_key: str = "capacity", demand_key: str = "demand") -> None:
        """Initialise the load resource.

        Args:
            limit_key: State key of the vehicle capacity.
            demand_key: State key of the node demands.
        """
        self.limit_key = limit_key
        self.demand_key = demand_key

    def reset(self, state: TensorDictBase) -> TensorDictBase:
        """Set a full vehicle at the start of the episode.

        Args:
            state: Episode state.

        Returns:
            The state with ``capacity``, ``remaining_capacity`` and ``used_capacity``.
        """
        bs = state.batch_size[0] if len(state.batch_size) > 0 else 1
        cap = state.get(self.limit_key, state.get("capacity", state.get("vehicle_capacity", None)))
        if cap is None:
            cap = torch.ones(bs, device=state.device)
        cap_t = torch.as_tensor(cap, dtype=torch.float32, device=state.device).reshape(-1)
        if cap_t.size(0) != bs:
            cap_t = cap_t.expand(bs)
        state["capacity"] = cap_t
        state["remaining_capacity"] = cap_t.clone()
        state["used_capacity"] = torch.zeros(bs, dtype=torch.float32, device=state.device)
        return state

    def _demand(self, state: TensorDictBase) -> torch.Tensor | None:
        """Return the demand tensor of the state, if any.

        Args:
            state: Episode state.

        Returns:
            Demand ``[B, N]`` or None.
        """
        return cast(torch.Tensor | None, state.get(self.demand_key, state.get("demand", None)))

    def step(self, state: TensorDictBase, action: torch.Tensor, is_depot: torch.Tensor) -> TensorDictBase:
        """Consume the demand of the visited node, refill at the depot.

        Args:
            state: Episode state after the move.
            action: Visited node ``[B]``.
            is_depot: Whether the move went to the depot ``[B]``.

        Returns:
            The state with updated load fields.
        """
        demand = self._demand(state)
        remaining = cast(torch.Tensor, state["remaining_capacity"])
        capacity = cast(torch.Tensor, state["capacity"])
        if demand is not None:
            if demand.dim() > 1:
                idx = action.unsqueeze(-1) if action.dim() == 1 else action
                demand_at_node = demand.gather(1, idx).squeeze(-1)
            else:
                demand_at_node = demand
        else:
            demand_at_node = torch.zeros_like(remaining)

        at_depot = is_depot.reshape(-1)
        new_remaining = (remaining - demand_at_node).clamp(min=0.0)
        state["remaining_capacity"] = torch.where(at_depot, capacity, new_remaining)
        new_used = cast(torch.Tensor, state["used_capacity"]) + demand_at_node
        state["used_capacity"] = torch.where(at_depot, torch.zeros_like(new_used), new_used)
        return state

    def exceeds_limit(self, state: TensorDictBase) -> torch.Tensor:
        """Mask the nodes whose demand exceeds the remaining load.

        Args:
            state: Episode state.

        Returns:
            Bool tensor ``[B, N]`` (``[B, 1]`` of False when the state has no demand).
        """
        demand = self._demand(state)
        if demand is None:
            return torch.zeros(state.batch_size[0], 1, dtype=torch.bool, device=state.device)
        remaining = cast(torch.Tensor, state["remaining_capacity"])
        rem_2d = remaining.unsqueeze(-1) if remaining.dim() == 1 else remaining
        return demand > rem_2d + 1e-5


__all__ = ["LoadResource", "Resource"]
