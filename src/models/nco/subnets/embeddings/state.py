"""State embeddings: current node embedding plus a projection of scalar state features.

:class:`EnvState` is adapted from WSmart-Route ``logic/src/models/subnets/embeddings/state/env.py``; the
per-problem classes are adapted from ``state/ptp.py`` (``PTPState``, which used the remaining length or
capacity) with each problem's own state feature.

Attributes:
    EnvState: ``h_current + Linear(state)`` (``h_current`` alone without state features).
    TSPState, CVRPState, OPState, PCTSPState: Registered per-problem classes.

Example:
    >>> ctx = get_state_embedding("op", embed_dim=128)(node_embeddings, td)  # [B, 128]
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from .context import remaining_capacity, remaining_length, remaining_prize
from .registry import STATE_EMBEDDING_REGISTRY, register_embedding


class EnvState(nn.Module):
    """Current node embedding plus projected state features.

    Attributes:
        embed_dim: Embedding dimension.
        project_context: ``Linear(step_context_dim -> embed_dim)`` or None.
    """

    project_context: nn.Linear | None

    def __init__(self, embed_dim: int, step_context_dim: int = 0, node_dim: int = 0) -> None:
        """Build the projection.

        Args:
            embed_dim: Embedding dimension.
            step_context_dim: State feature count (0: no projection).
            node_dim: Unused.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.project_context = nn.Linear(step_context_dim, embed_dim) if step_context_dim > 0 else None

    def forward(self, embeddings: torch.Tensor, td: Any) -> torch.Tensor:
        """State embedding.

        Args:
            embeddings: Node embeddings ``[B, N, E]``.
            td: Current state.

        Returns:
            ``[B, E]``.
        """
        current = self._cur_node_embedding(embeddings, td)
        state = self._state_embedding(embeddings, td)
        if self.project_context is not None:
            return current + self.project_context(state)
        return current + state

    def _cur_node_embedding(self, embeddings: torch.Tensor, td: Any) -> torch.Tensor:
        """Embedding of the current node.

        Args:
            embeddings: ``[B, N, E]``.
            td: State.

        Returns:
            ``[B, E]``.
        """
        cur_node = cast(torch.Tensor, td["current_node"])
        if cur_node.dim() == 1:
            cur_node = cur_node[:, None]
        return torch.gather(embeddings, 1, cur_node.expand(-1, embeddings.size(-1))[:, None, :]).squeeze(1)

    def _state_embedding(self, embeddings: torch.Tensor, td: Any) -> torch.Tensor:
        """State features (zeros by default).

        Args:
            embeddings: Node embeddings.
            td: State.

        Returns:
            ``[B, E]`` zeros, or ``[B, step_context_dim]`` in subclasses.
        """
        return torch.zeros(embeddings.size(0), self.embed_dim, device=embeddings.device)


@register_embedding(STATE_EMBEDDING_REGISTRY, "tsp")
class TSPState(EnvState):
    """TSP: current node embedding only."""

    def __init__(self, embed_dim: int, **kwargs: Any) -> None:
        """Initialise.

        Args:
            embed_dim: Embedding dimension.
            kwargs: Ignored.
        """
        super().__init__(embed_dim, step_context_dim=0)


class _ScalarState(EnvState):
    """One scalar state feature."""

    def __init__(self, embed_dim: int, **kwargs: Any) -> None:
        """Initialise.

        Args:
            embed_dim: Embedding dimension.
            kwargs: Ignored.
        """
        super().__init__(embed_dim, step_context_dim=1)

    def _feature(self, td: TensorDictBase) -> torch.Tensor:
        """The feature ``[B, 1]``.

        Args:
            td: State.

        Returns:
            ``[B, 1]``.
        """
        raise NotImplementedError

    def _state_embedding(self, embeddings: torch.Tensor, td: Any) -> torch.Tensor:
        """The scalar feature.

        Args:
            embeddings: Node embeddings.
            td: State.

        Returns:
            ``[B, 1]``.
        """
        return self._feature(td).to(embeddings.dtype)


@register_embedding(STATE_EMBEDDING_REGISTRY, "cvrp")
class CVRPState(_ScalarState):
    """CVRP: remaining capacity."""

    def _feature(self, td: TensorDictBase) -> torch.Tensor:
        """Remaining capacity.

        Args:
            td: State.

        Returns:
            ``[B, 1]``.
        """
        return remaining_capacity(td)


@register_embedding(STATE_EMBEDDING_REGISTRY, "op", "op_required")
class OPState(_ScalarState):
    """OP: remaining length budget."""

    def _feature(self, td: TensorDictBase) -> torch.Tensor:
        """Remaining length budget.

        Args:
            td: State.

        Returns:
            ``[B, 1]``.
        """
        return remaining_length(td)


@register_embedding(STATE_EMBEDDING_REGISTRY, "pctsp")
class PCTSPState(_ScalarState):
    """PCTSP: prize still required."""

    def _feature(self, td: TensorDictBase) -> torch.Tensor:
        """Prize still required.

        Args:
            td: State.

        Returns:
            ``[B, 1]``.
        """
        return remaining_prize(td)


__all__ = ["CVRPState", "EnvState", "OPState", "PCTSPState", "TSPState"]
