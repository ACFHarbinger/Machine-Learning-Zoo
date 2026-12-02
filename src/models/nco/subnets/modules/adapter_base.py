"""Base class of the subproblem adapters (split a solution into subproblems, solve, write back).

Adapted from WSmart-Route ``logic/src/models/subnets/modules/adapter_base.py`` and ``subproblem_mapping.py``.
Concrete adapters (e.g. for partition-then-route models) are model-specific and live with their models.

Attributes:
    SubproblemMapping: Where a subproblem came from.
    SubproblemAdapter: Abstract adapter.

Example:
    >>> class RouteAdapter(SubproblemAdapter):
    ...     def get_batched_subprobs(self): ...
    ...     def update_actions(self, mapping, subprob_actions): ...
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast

import torch
from tensordict import TensorDictBase


@dataclass
class SubproblemMapping:
    """Origin of a subproblem.

    Attributes:
        batch_idx: Instance index.
        sample_idx: Sample (partition) index.
        subprob_coordinates: Coordinates of the subproblem ``[n, 2]``.
        original_indices: Node ids of the subproblem in the original instance ``[n]``.
        route_idx: Route index within the partition.
    """

    batch_idx: int
    sample_idx: int
    subprob_coordinates: torch.Tensor
    original_indices: torch.Tensor
    route_idx: int


class SubproblemAdapter(ABC):
    """Turns partition actions into subproblems and collects their solutions.

    Attributes:
        subproblem_env_name: Environment that solves the subproblems.
        td: Instances.
        partition_actions: Partition (first-stage) actions.
        subprob_batch_size: Subproblems per batch.
        coordinates: ``td["locs"]`` (or ``td["locations"]``).
        batch_size: Number of instances.
        final_actions: Output actions (same shape as ``partition_actions``).
    """

    subproblem_env_name: str = "tsp"

    def __init__(self, td: TensorDictBase, partition_actions: torch.Tensor, subprob_batch_size: int = 2000) -> None:
        """Initialise the adapter.

        Args:
            td: Instances.
            partition_actions: Partition actions.
            subprob_batch_size: Subproblems per batch.
        """
        self.td = td
        self.partition_actions = partition_actions
        self.subprob_batch_size = subprob_batch_size
        self.coordinates = cast(torch.Tensor, td.get("locs", td.get("locations", None)))
        self.batch_size = self.coordinates.size(0)
        self.final_actions = torch.zeros_like(partition_actions)

    @abstractmethod
    def get_batched_subprobs(self) -> Iterator[SubproblemMapping]:
        """Yield the subproblems.

        Returns:
            Iterator of mappings.
        """

    @abstractmethod
    def update_actions(self, mapping: SubproblemMapping, subprob_actions: torch.Tensor) -> None:
        """Write a subproblem solution back into :attr:`final_actions`.

        Args:
            mapping: The subproblem.
            subprob_actions: Its solution.
        """

    def get_actions(self) -> torch.Tensor:
        """The assembled actions.

        Returns:
            :attr:`final_actions`.
        """
        return self.final_actions


__all__ = ["SubproblemAdapter", "SubproblemMapping"]
