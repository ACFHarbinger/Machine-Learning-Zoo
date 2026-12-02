"""Static tour evaluation shared by the routing problems.

Adapted from WSmart-Route ``logic/src/envs/base/problem.py`` (``BaseProblem``) and the generic helpers of
``logic/src/envs/core/ptp.py`` (``closed_tour_length``, ``calc_cumulative_trip_load``). A problem class
evaluates a finished action sequence ``pi`` ``[B, L]`` against an instance, either the raw generator output
(customer-only ``locs``) or a reset environment state (``locs`` with the depot at index 0).

Attributes:
    BaseProblem: Static tour validation, tour length and default evaluation.
    closed_tour_length: Tour length from a distance matrix, closed at the depot.
    calc_cumulative_trip_load: Per-trip cumulative load along a tour.
    tours_are_elementary: Per-row "no customer visited twice" check.

Example:
    >>> pi = torch.tensor([[1, 2, 0, 3]])
    >>> tours_are_elementary(pi)
    tensor([True])
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from ...exceptions import EnvironmentError as RoutingEnvError


def closed_tour_length(dm: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
    """Sum the directed legs of ``pi``, closing it once at the depot (node 0).

    Args:
        dm: Distance matrix ``[N, N]`` or ``[B, N, N]`` with the depot at 0.
        pi: Node sequences ``[B, L]``.

    Returns:
        Tour lengths ``[B]``.
    """
    if dm.dim() == 2:
        dm = dm.unsqueeze(0).expand(pi.shape[0], -1, -1)
    if pi.shape[1] == 0:
        return dm.new_zeros(pi.shape[0])
    batch = torch.arange(pi.shape[0], device=pi.device)
    return dm[batch[:, None], pi[:, :-1], pi[:, 1:]].sum(dim=-1) + dm[batch, 0, pi[:, 0]] + dm[batch, pi[:, -1], 0]


def calc_cumulative_trip_load(demand_seq: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
    """Cumulative load at each step of its trip; the load resets whenever ``pi`` visits the depot.

    Args:
        demand_seq: Demand collected at each tour step ``[B, L]``.
        pi: Node sequence ``[B, L]``.

    Returns:
        Cumulative trip load ``[B, L]``.
    """
    cumsum = demand_seq.cumsum(dim=-1)
    reset_mask = pi == 0
    base = torch.zeros_like(cumsum)
    base[reset_mask] = cumsum[reset_mask]
    base = base.cummax(dim=-1).values
    return cumsum - base


def tours_are_elementary(pi: torch.Tensor) -> torch.Tensor:
    """Return, per row, whether no customer appears twice (the depot 0 may repeat).

    Args:
        pi: Node sequences ``[B, L]``.

    Returns:
        Bool tensor ``[B]``.
    """
    if pi.size(-1) <= 1:
        return torch.ones(pi.size(0), dtype=torch.bool, device=pi.device)
    sorted_pi = pi.sort(dim=1).values
    return ((sorted_pi[:, 1:] == 0) | (sorted_pi[:, 1:] > sorted_pi[:, :-1])).all(dim=1)


def _has_depot_in_locs(dataset: Mapping[str, Any], loc_val: torch.Tensor) -> bool:
    """Decide whether ``locs`` already holds the depot at index 0.

    Structural keys (``visited`` of a reset state, ``num_loc``) take precedence over coordinate equality.

    Args:
        dataset: Instance or state mapping.
        loc_val: Location tensor ``[B, n, 2]``.

    Returns:
        True when the depot is ``locs[:, 0]``.
    """
    if "visited" in dataset:
        return loc_val.size(1) == dataset["visited"].size(-1)
    if "num_loc" in dataset:
        return loc_val.size(1) == int(dataset["num_loc"]) + 1
    demand = dataset.get("demand", None)
    return bool(
        ("depot" in dataset and loc_val.size(1) > 1 and torch.allclose(loc_val[:, 0, :], dataset["depot"], atol=1e-4))
        or (demand is not None and loc_val.size(1) == 1 + demand.size(-1))
    )


def full_locs(dataset: Mapping[str, Any]) -> torch.Tensor:
    """Locations with the depot at index 0 ``[B, N+1, 2]`` for a raw instance or a reset state.

    Args:
        dataset: Instance (``locs`` customer-only + ``depot``) or reset state (``locs`` with depot).

    Returns:
        Locations including the depot.
    """
    loc_val = dataset["locs"] if "locs" in dataset else dataset["loc"]
    if _has_depot_in_locs(dataset, loc_val):
        return loc_val
    return torch.cat((dataset["depot"][:, None, :], loc_val), 1)


def pad_with_depot(values: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Prepend a zero depot column to customer-only node values.

    Args:
        values: Node values ``[B, N]`` or ``[B, N+1]``.
        num_nodes: Total node count including the depot.

    Returns:
        Values ``[B, num_nodes]`` with the depot at index 0.
    """
    if values.size(-1) == num_nodes - 1:
        return torch.cat([torch.zeros_like(values[..., :1]), values], dim=-1)
    return values


class BaseProblem:
    """Static evaluation of routing tours.

    Attributes:
        NAME: Problem name.
    """

    NAME: str = "base"

    @staticmethod
    def validate_tours(pi: torch.Tensor) -> bool:
        """Check that no customer appears twice in any tour.

        Args:
            pi: Tours ``[B, L]``.

        Returns:
            True when every tour is elementary.

        Raises:
            RoutingEnvError: If a duplicate customer is found.
        """
        if not bool(tours_are_elementary(pi).all()):
            raise RoutingEnvError("Tour validation failed: duplicates detected (excluding depot).")
        return True

    @staticmethod
    def get_tour_length(
        dataset: Mapping[str, Any],
        pi: torch.Tensor,
        dist_matrix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Length of each tour, closed at the depot at both ends.

        Args:
            dataset: Instance or reset state (``locs`` and ``depot``).
            pi: Tours ``[B, L]`` (node indices with the depot at 0).
            dist_matrix: Optional distance matrix ``[N, N]`` or ``[B, N, N]``.

        Returns:
            Tour lengths ``[B]``.
        """
        if pi.size(-1) == 0:
            return torch.zeros(pi.size(0), device=pi.device)
        if dist_matrix is not None:
            return closed_tour_length(dist_matrix, pi)
        locs = full_locs(dataset)
        d = locs.gather(1, pi.unsqueeze(-1).expand(*pi.size(), locs.size(-1)))
        depot = locs[:, 0, :]
        return (
            (d[:, 1:] - d[:, :-1]).norm(p=2, dim=-1).sum(1)
            + (d[:, 0] - depot).norm(p=2, dim=-1)
            + (d[:, -1] - depot).norm(p=2, dim=-1)
        )

    @staticmethod
    def evaluate_tour(
        dataset: Mapping[str, Any],
        pi: torch.Tensor,
        dist_matrix: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Default evaluation: cost is the closed tour length.

        Args:
            dataset: Instance or reset state.
            pi: Tours ``[B, L]``.
            dist_matrix: Optional distance matrix.
            kwargs: Unused.

        Returns:
            ``cost``, ``reward`` (= -cost), ``length``, ``valid`` and ``total`` tensors ``[B]``.
        """
        length = BaseProblem.get_tour_length(dataset, pi, dist_matrix)
        return {
            "cost": length,
            "reward": -length,
            "length": length,
            "valid": tours_are_elementary(pi),
            "total": length,
        }


__all__ = [
    "BaseProblem",
    "calc_cumulative_trip_load",
    "closed_tour_length",
    "full_locs",
    "pad_with_depot",
    "tours_are_elementary",
]
