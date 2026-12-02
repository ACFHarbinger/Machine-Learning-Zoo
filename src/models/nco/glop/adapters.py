"""GLOP subproblem adapters: split partition solutions into routes, solve each route locally, write them back.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/tsp_adapter.py``, ``vrp_adapter.py`` and
``glop_factory.py`` (the ``SubproblemMapping`` dataclass and the ``SubproblemAdapter`` base are the foundation's
:mod:`src.models.nco.subnets.modules.adapter_base`).

Repairs (upstream could not produce a valid solution; each change is the smallest one that makes the documented
behaviour work):

* **Route labels.** Upstream grouped the partition *action sequence* by ``unique()`` values, as if it held one
  route label per node, so every node became its own subproblem. Here each customer's label is the index of the
  depot-delimited segment (route) it belongs to, derived from the depot separators of the sequence; the
  subproblem of a route is its customers, as the upstream docstrings describe ("group nodes by route
  assignment").
* **Write-back.** Upstream wrote every subproblem tour from position 0 of the row, so later routes overwrote
  earlier ones (and the VRP adapter wrote the local depot as well). Here a route's solved order is written back
  into the positions that route occupied, so depot separators, route sizes and loads are unchanged and the
  result stays feasible for the environment.
* **Rows.** Upstream looped over ``B`` instance rows while holding ``B * n_samples`` partition rows. The adapters
  here take the partition rows with matching (batchified) instances, one subproblem list per row.
* The ``ptp`` registry entry (waste collection) is not ported; unknown environments still fall back to
  :class:`TSPAdapter`, as upstream.

Attributes:
    route_segments: Depot-delimited segments of one action row.
    TSPAdapter: Route customers only (no depot); routes with fewer than 2 customers are kept as they are.
    VRPAdapter: Depot + route customers; the solved tour is rotated to start at the depot, which is dropped.
    ADAPTER_REGISTRY: Environment name -> adapter class.
    get_adapter: Adapter class of an environment.

Example:
    >>> adapter = VRPAdapter(td_rows, partition_actions)
    >>> for mapping in adapter.get_batched_subprobs():
    ...     adapter.update_actions(mapping, solver(mapping.subprob_coordinates))
    >>> final_actions = adapter.get_actions()
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from tensordict import TensorDictBase

from ....exceptions import EnvironmentError as DecodeError
from ..subnets.modules.adapter_base import SubproblemAdapter, SubproblemMapping


def route_segments(row: torch.Tensor) -> list[tuple[int, int]]:
    """Maximal runs of customers (non-zero actions) in one action row.

    Args:
        row: Actions ``[L]`` (0 = depot).

    Returns:
        ``[(start, end), ...]`` half-open position ranges, in order.
    """
    values = row.tolist()
    segments: list[tuple[int, int]] = []
    start: int | None = None
    for pos, node in enumerate(values):
        if node != 0 and start is None:
            start = pos
        elif node == 0 and start is not None:
            segments.append((start, pos))
            start = None
    if start is not None:
        segments.append((start, len(values)))
    return segments


class _RouteAdapter(SubproblemAdapter):
    """Shared route extraction of the GLOP adapters.

    Attributes:
        positions: Positions in its row of every subproblem, keyed by ``id(mapping)``.
    """

    include_depot: bool = False
    min_size: int = 1

    def __init__(
        self, td: TensorDictBase, partition_actions: torch.Tensor, subprob_batch_size: int = 2000, **kwargs: Any
    ) -> None:
        """Extract the route subproblems.

        Args:
            td: Instances, one row per partition row (``locs`` ``[R, N, 2]``, depot at 0).
            partition_actions: Partition actions ``[R, L]``.
            subprob_batch_size: Subproblems per yielded batch.
            kwargs: Ignored.

        Raises:
            DecodeError: If the rows of ``td`` and ``partition_actions`` differ.
        """
        super().__init__(td, partition_actions, subprob_batch_size)
        if self.batch_size != partition_actions.size(0):
            raise DecodeError(
                f"{type(self).__name__}: {self.batch_size} instance rows for {partition_actions.size(0)} partition "
                "rows; batchify the instances to the partition rows first"
            )
        self.final_actions = partition_actions.clone()
        self._subproblems: list[SubproblemMapping] = []
        self.positions: dict[int, torch.Tensor] = {}
        self._extract_subproblems()

    def _extract_subproblems(self) -> None:
        """One subproblem per route of every row."""
        for row_idx in range(self.batch_size):
            coords = self.coordinates[row_idx]
            row = self.partition_actions[row_idx]
            for route_idx, (start, end) in enumerate(route_segments(row)):
                nodes = row[start:end].long()
                if nodes.numel() < self.min_size:
                    continue
                sub_coords = torch.cat([coords[0:1], coords[nodes]], dim=0) if self.include_depot else coords[nodes]
                mapping = SubproblemMapping(
                    batch_idx=row_idx,
                    sample_idx=0,
                    subprob_coordinates=sub_coords,
                    original_indices=nodes,
                    route_idx=route_idx,
                )
                self._subproblems.append(mapping)
                self.positions[id(mapping)] = torch.arange(start, end, device=row.device)

    def get_batched_subprobs(self) -> Iterator[SubproblemMapping]:
        """Yield the subproblems (in chunks of :attr:`subprob_batch_size`, one at a time, as upstream).

        Yields:
            Mappings.
        """
        for chunk_start in range(0, len(self._subproblems), max(1, self.subprob_batch_size)):
            yield from self._subproblems[chunk_start : chunk_start + max(1, self.subprob_batch_size)]

    def _route_positions(self, mapping: SubproblemMapping) -> torch.Tensor:
        """Positions of a subproblem's route in its row.

        Args:
            mapping: Subproblem.

        Returns:
            Positions ``[n]``.

        Raises:
            DecodeError: For a mapping this adapter did not create.
        """
        positions = self.positions.get(id(mapping))
        if positions is None:
            raise DecodeError("unknown subproblem mapping")
        return positions

    def _write(self, mapping: SubproblemMapping, local_order: torch.Tensor) -> None:
        """Write the route customers in ``local_order`` (indices into ``original_indices``).

        Args:
            mapping: Subproblem.
            local_order: Permutation of ``range(len(original_indices))``.

        Raises:
            DecodeError: If ``local_order`` is not a permutation of the route.
        """
        n = mapping.original_indices.numel()
        order = local_order.long().to(mapping.original_indices.device)
        if order.numel() != n or not torch.equal(order.sort().values, torch.arange(n, device=order.device)):
            raise DecodeError(f"subproblem solution {local_order.tolist()} is not a permutation of {n} customers")
        self.final_actions[mapping.batch_idx, self._route_positions(mapping)] = mapping.original_indices[order].to(
            self.final_actions.dtype
        )


class TSPAdapter(_RouteAdapter):
    """Route customers as standalone TSP subproblems (no depot); single-customer routes are left unchanged."""

    subproblem_env_name: str = "tsp"
    include_depot = False
    min_size = 2

    def update_actions(self, mapping: SubproblemMapping, subprob_actions: torch.Tensor) -> None:
        """Write a solved route back in place.

        Args:
            mapping: Subproblem.
            subprob_actions: Visiting order of the local nodes ``[n]``.
        """
        self._write(mapping, subprob_actions)


class VRPAdapter(_RouteAdapter):
    """Depot + route customers as subproblems; the solved tour is rotated to start at the depot (local 0).

    Attributes:
        capacity: Vehicle capacity of the subproblems (kept from upstream; route loads are unchanged anyway).
    """

    subproblem_env_name: str = "cvrp"
    include_depot = True
    min_size = 1

    def __init__(
        self,
        td: TensorDictBase,
        partition_actions: torch.Tensor,
        subprob_batch_size: int = 2000,
        capacity: float | None = None,
        **kwargs: Any,
    ) -> None:
        """Extract the route subproblems.

        Args:
            td: Instances, one row per partition row.
            partition_actions: Partition actions ``[R, L]``.
            subprob_batch_size: Subproblems per yielded batch.
            capacity: Capacity override (default ``td["vehicle_capacity"]``, else 1).
            kwargs: Ignored.
        """
        super().__init__(td, partition_actions, subprob_batch_size)
        cap = td.get("vehicle_capacity", None)
        self.capacity = capacity if capacity is not None else (float(cap.reshape(-1)[0]) if cap is not None else 1.0)

    def update_actions(self, mapping: SubproblemMapping, subprob_actions: torch.Tensor) -> None:
        """Write a solved route back in place.

        Args:
            mapping: Subproblem.
            subprob_actions: Tour over the local nodes ``[n + 1]`` (0 = depot).
        """
        tour = subprob_actions.long()
        zero = (tour == 0).nonzero()
        if zero.numel() == 0:
            raise DecodeError("VRP subproblem tour does not visit the depot (local node 0)")
        tour = torch.roll(tour, -int(zero[0, 0]))
        self._write(mapping, tour[1:] - 1)


ADAPTER_REGISTRY: dict[str, type[SubproblemAdapter]] = {"tsp": TSPAdapter, "cvrp": VRPAdapter}


def get_adapter(env_name: str) -> type[SubproblemAdapter]:
    """Adapter class of an environment (TSP for unknown names, as upstream).

    Args:
        env_name: Environment name.

    Returns:
        Adapter class.
    """
    return ADAPTER_REGISTRY.get(env_name, TSPAdapter)


__all__ = ["ADAPTER_REGISTRY", "TSPAdapter", "VRPAdapter", "get_adapter", "route_segments"]
