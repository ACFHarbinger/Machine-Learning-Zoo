"""Context embedders: initial node embeddings plus the per-step decoder context.

:class:`ContextEmbedder` and :class:`GenericContextEmbedder` are adapted from WSmart-Route
``logic/src/models/subnets/embeddings/context/base.py`` and ``generic.py``. :class:`RoutingContextEmbedder` is
adapted from ``context/ptp.py`` (``PTPContextEmbedder``): the step context concatenates the current node's
embedding with scalar state features and projects back to ``embed_dim``; the per-problem classes choose those
features (upstream used waste-collection statistics):

* TSP: none (the current node embedding is the context).
* CVRP: remaining vehicle capacity.
* OP: remaining length budget ``max_length - tour_length``.
* PCTSP: prize still required ``max(prize_required - cur_total_prize, 0)``.

Attributes:
    ContextEmbedder: Abstract base.
    GenericContextEmbedder: Coordinates-only init, current-node context.
    RoutingContextEmbedder: Problem init embedding plus state-feature context.
    TSPContextEmbedder, CVRPContextEmbedder, OPContextEmbedder, PCTSPContextEmbedder: Registered classes.

Example:
    >>> ctx = get_context_embedding("cvrp", embed_dim=128)
    >>> nodes = ctx(td)                 # [B, N + 1, 128]
    >>> step = ctx(nodes, state=td)     # [B, 1, 128]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from .init import CVRPInitEmbedding, OPInitEmbedding, PCTSPInitEmbedding, RoutingInitEmbedding, TSPInitEmbedding
from .registry import CONTEXT_EMBEDDING_REGISTRY, register_embedding

NODE_DIM = 3


def gather_current_node(embeddings: torch.Tensor, state: Any, embed_dim: int) -> torch.Tensor:
    """Embedding of the current node of each row, expanding ``embeddings`` for multistart rows.

    Args:
        embeddings: ``[B, N, E]`` (or ``[1, N, E]``, or ``[B / S, N, E]``).
        state: State with ``current_node`` ``[B]`` / ``[B, 1]``.
        embed_dim: ``E``.

    Returns:
        ``[B, 1, E]``.
    """
    current = state.get_current_node() if hasattr(state, "get_current_node") else state.get("current_node")
    current = cast(torch.Tensor, current)
    if current.dim() > 1:
        current = current.squeeze(-1)
    batch_size = current.size(0)
    if embeddings.size(0) != batch_size:
        if embeddings.size(0) == 1:
            embeddings = embeddings.expand(batch_size, -1, -1)
        elif batch_size % embeddings.size(0) == 0:
            embeddings = embeddings.repeat_interleave(batch_size // embeddings.size(0), dim=0)
        else:
            embeddings = embeddings.expand(batch_size, -1, -1)
    index = current.view(batch_size, 1, 1).expand(batch_size, 1, embed_dim)
    return embeddings.gather(1, index)


class ContextEmbedder(nn.Module, ABC):
    """``forward(nodes)`` gives the initial node embeddings, ``forward(embeddings, state)`` the step context.

    Attributes:
        embed_dim: Embedding dimension.
        node_dim: Input node feature dimension.
        temporal_horizon: Extra temporal features per node (0 for the problems here).
        init_embed: Initial projection.
    """

    def __init__(self, embed_dim: int, node_dim: int, temporal_horizon: int = 0) -> None:
        """Initialise.

        Args:
            embed_dim: Embedding dimension.
            node_dim: Node feature dimension.
            temporal_horizon: Temporal features per node.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.node_dim = node_dim
        self.temporal_horizon = temporal_horizon
        self.init_embed: nn.Module | None = None

    @abstractmethod
    def init_node_embeddings(self, nodes: Any) -> torch.Tensor:
        """Initial node embeddings.

        Args:
            nodes: Instance or state.

        Returns:
            ``[B, N + 1, E]``.
        """

    @property
    @abstractmethod
    def step_context_dim(self) -> int:
        """Dimension of the concatenated step context before projection.

        Returns:
            The dimension.
        """

    def forward(self, nodes_or_embeddings: Any, state: Any = None) -> torch.Tensor:
        """Initial embeddings (``state`` None) or step context.

        Args:
            nodes_or_embeddings: Instance/state, or node embeddings ``[B, N, E]``.
            state: Current state for the step context.

        Returns:
            ``[B, N + 1, E]`` or ``[B, 1, E]``.
        """
        if state is None:
            return self.init_node_embeddings(nodes_or_embeddings)
        return self._step_context(nodes_or_embeddings, state)

    def _step_context(self, embeddings: torch.Tensor, state: Any) -> torch.Tensor:
        """Current node embedding.

        Args:
            embeddings: Node embeddings.
            state: Current state.

        Returns:
            ``[B, 1, E]``.
        """
        return gather_current_node(embeddings, state, self.embed_dim)


class GenericContextEmbedder(ContextEmbedder):
    """Coordinates-only init (depot embedded separately) and current-node context.

    Attributes:
        init_embed: Customer projection.
        init_embed_depot: Depot projection.
        project_step_context: Identity.
    """

    def __init__(self, embed_dim: int, node_dim: int = 2, temporal_horizon: int = 0) -> None:
        """Build the projections.

        Args:
            embed_dim: Embedding dimension.
            node_dim: Customer feature dimension (coordinates).
            temporal_horizon: Unused.
        """
        super().__init__(embed_dim, node_dim, temporal_horizon)
        self.init_embed = nn.Linear(node_dim, embed_dim)
        self.init_embed_depot = nn.Linear(2, embed_dim)
        self.project_step_context = (
            nn.Identity() if self.step_context_dim == embed_dim else nn.Linear(self.step_context_dim, embed_dim)
        )

    def init_node_embeddings(self, nodes: Any) -> torch.Tensor:
        """Depot embedding followed by the customer embeddings of ``nodes["locs"]`` (customers only).

        Args:
            nodes: Raw instance (``locs`` without the depot).

        Returns:
            ``[B, N + 1, E]``.
        """
        assert self.init_embed is not None
        locs = nodes["locs"] if "locs" in nodes else nodes["loc"]
        return torch.cat((self.init_embed_depot(nodes["depot"])[:, None, :], self.init_embed(locs)), 1)

    def _step_context(self, embeddings: torch.Tensor, state: Any) -> torch.Tensor:
        """Projected current node embedding.

        Args:
            embeddings: Node embeddings.
            state: Current state.

        Returns:
            ``[B, 1, E]``.
        """
        return self.project_step_context(gather_current_node(embeddings, state, self.embed_dim))

    @property
    def step_context_dim(self) -> int:
        """``embed_dim``.

        Returns:
            The dimension.
        """
        return self.embed_dim


class RoutingContextEmbedder(ContextEmbedder):
    """Problem init embedding; step context ``Linear([h_current, *state_features])``.

    Attributes:
        init_embedding_cls: Init embedding class of the problem.
        num_state_features: Number of scalar state features.
        init_embed: Init embedding.
        project_step_context: Projection (identity without state features).
    """

    init_embedding_cls: ClassVar[type[RoutingInitEmbedding]] = RoutingInitEmbedding
    num_state_features: ClassVar[int] = 0

    def __init__(self, embed_dim: int = 128, node_dim: int | None = None, temporal_horizon: int = 0) -> None:
        """Build the embedder.

        Args:
            embed_dim: Embedding dimension.
            node_dim: Ignored (given by the init embedding).
            temporal_horizon: Unused.
        """
        init_embed = self.init_embedding_cls(embed_dim=embed_dim)
        super().__init__(embed_dim, init_embed.node_dim, temporal_horizon)
        self.init_embed = init_embed
        self.project_step_context: nn.Module = (
            nn.Identity() if self.num_state_features == 0 else nn.Linear(self.step_context_dim, embed_dim)
        )

    def init_node_embeddings(self, nodes: Any) -> torch.Tensor:
        """Problem init embedding.

        Args:
            nodes: Instance or reset state.

        Returns:
            ``[B, N + 1, E]``.
        """
        assert self.init_embed is not None
        return self.init_embed(nodes)

    def state_features(self, td: TensorDictBase) -> torch.Tensor:
        """Scalar state features.

        Args:
            td: Current state ``[B]``.

        Returns:
            ``[B, num_state_features]``.
        """
        return torch.zeros(td.batch_size[0], 0, device=td.device)

    def _step_context(self, embeddings: torch.Tensor, state: Any) -> torch.Tensor:
        """Current node embedding with the state features.

        Args:
            embeddings: Node embeddings.
            state: Current state.

        Returns:
            ``[B, 1, E]``.
        """
        current = gather_current_node(embeddings, state, self.embed_dim)
        if self.num_state_features == 0:
            return self.project_step_context(current)
        feats = self.state_features(state).to(current.dtype).unsqueeze(1)
        return self.project_step_context(torch.cat([current, feats], dim=-1))

    @property
    def step_context_dim(self) -> int:
        """``embed_dim + num_state_features``.

        Returns:
            The dimension.
        """
        return self.embed_dim + self.num_state_features


def _column(td: TensorDictBase, key: str) -> torch.Tensor:
    """``td[key]`` as ``[B]`` float.

    Args:
        td: State.
        key: Key.

    Returns:
        ``[B]``.
    """
    return cast(torch.Tensor, td[key]).reshape(td.batch_size[0], -1)[:, 0].float()


def remaining_capacity(td: TensorDictBase) -> torch.Tensor:
    """CVRP remaining capacity ``[B, 1]``.

    Args:
        td: State.

    Returns:
        ``[B, 1]``.
    """
    if "remaining_capacity" in td:
        return _column(td, "remaining_capacity").unsqueeze(-1)
    return (_column(td, "vehicle_capacity") - _column(td, "used_capacity")).unsqueeze(-1)


def remaining_length(td: TensorDictBase) -> torch.Tensor:
    """OP remaining length budget ``[B, 1]``.

    Args:
        td: State.

    Returns:
        ``[B, 1]``.
    """
    return (_column(td, "max_length") - _column(td, "tour_length")).unsqueeze(-1)


def remaining_prize(td: TensorDictBase) -> torch.Tensor:
    """PCTSP prize still required ``[B, 1]``.

    Args:
        td: State.

    Returns:
        ``[B, 1]``.
    """
    return (_column(td, "prize_required") - _column(td, "cur_total_prize")).clamp(min=0).unsqueeze(-1)


@register_embedding(CONTEXT_EMBEDDING_REGISTRY, "tsp")
class TSPContextEmbedder(RoutingContextEmbedder):
    """TSP: current node embedding."""

    init_embedding_cls = TSPInitEmbedding
    num_state_features = 0


@register_embedding(CONTEXT_EMBEDDING_REGISTRY, "cvrp")
class CVRPContextEmbedder(RoutingContextEmbedder):
    """CVRP: current node embedding and remaining capacity."""

    init_embedding_cls = CVRPInitEmbedding
    num_state_features = 1

    def state_features(self, td: TensorDictBase) -> torch.Tensor:
        """Remaining capacity.

        Args:
            td: State.

        Returns:
            ``[B, 1]``.
        """
        return remaining_capacity(td)


@register_embedding(CONTEXT_EMBEDDING_REGISTRY, "op", "op_required")
class OPContextEmbedder(RoutingContextEmbedder):
    """OP: current node embedding and remaining length budget."""

    init_embedding_cls = OPInitEmbedding
    num_state_features = 1

    def state_features(self, td: TensorDictBase) -> torch.Tensor:
        """Remaining length budget.

        Args:
            td: State.

        Returns:
            ``[B, 1]``.
        """
        return remaining_length(td)


@register_embedding(CONTEXT_EMBEDDING_REGISTRY, "pctsp")
class PCTSPContextEmbedder(RoutingContextEmbedder):
    """PCTSP: current node embedding and prize still required."""

    init_embedding_cls = PCTSPInitEmbedding
    num_state_features = 1

    def state_features(self, td: TensorDictBase) -> torch.Tensor:
        """Prize still required.

        Args:
            td: State.

        Returns:
            ``[B, 1]``.
        """
        return remaining_prize(td)


__all__ = [
    "NODE_DIM",
    "CVRPContextEmbedder",
    "ContextEmbedder",
    "GenericContextEmbedder",
    "OPContextEmbedder",
    "PCTSPContextEmbedder",
    "RoutingContextEmbedder",
    "TSPContextEmbedder",
    "gather_current_node",
    "remaining_capacity",
    "remaining_length",
    "remaining_prize",
]
