"""Edge embeddings: graphs built from the node coordinates, returned as a plain-torch :class:`GraphBatch`.

Adapted from WSmart-Route ``logic/src/models/subnets/embeddings/edges/base.py``, ``tsp.py`` and ``none.py``;
upstream returned graph-library batches, here the same disjoint union is a
:class:`~src.models.nco.subnets.modules.graph_ops.GraphBatch` (``x`` ``[B*N, E]``, ``edge_index`` ``[2, E_tot]``
offset per graph, ``edge_attr`` ``[E_tot, E]``, ``batch`` ``[B*N]``).

Attributes:
    EdgeEmbedding: k-nearest-neighbour (or complete) graph with embedded distances.
    TSPEdgeEmbedding: The same, registered for every routing problem here.
    NoEdgeEmbedding: Complete graph with zero edge features.

Example:
    >>> graph = get_edge_embedding("tsp", embed_dim=64)(td, init_embeddings)
    >>> graph.x.shape, graph.edge_attr.shape
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from torch import nn

from .....exceptions import ConfigurationError
from ..modules.graph_ops import GraphBatch, get_distance_matrix, get_full_graph_edge_index, sparsify_graph
from .registry import EDGE_EMBEDDING_REGISTRY, register_embedding


class EdgeEmbedding(nn.Module):
    """Distance graph with ``edge_embed(distance)`` edge features.

    Attributes:
        node_dim: Raw edge feature dimension (1: the distance).
        sparsify: Keep the ``k`` nearest neighbours of each node (the node itself included, as upstream).
        edge_embed: ``Linear(1 -> embed_dim)``.
    """

    node_dim: int = 1

    def __init__(
        self,
        embed_dim: int,
        linear_bias: bool = True,
        sparsify: bool = True,
        k_sparse: int | Callable[[int], int] | None = None,
    ) -> None:
        """Build the embedding.

        Args:
            embed_dim: Edge embedding dimension.
            linear_bias: Bias of the edge projection.
            sparsify: k-NN graph instead of the complete graph.
            k_sparse: Neighbours, or a function of the node count (default ``max(n // 5, 10)``).

        Raises:
            ConfigurationError: For an invalid ``k_sparse``.
        """
        super().__init__()
        self._get_k_sparse: Callable[[int], int]
        if k_sparse is None:
            self._get_k_sparse = lambda n: max(n // 5, 10)
        elif isinstance(k_sparse, int):
            value = k_sparse
            self._get_k_sparse = lambda n: value
        elif callable(k_sparse):
            self._get_k_sparse = k_sparse
        else:
            raise ConfigurationError("k_sparse must be an int or a callable")
        self.sparsify = sparsify
        self.edge_embed = nn.Linear(self.node_dim, embed_dim, linear_bias)

    def forward(self, td: Any, init_embeddings: torch.Tensor) -> GraphBatch:
        """Build the graph batch.

        Args:
            td: State with ``locs`` ``[B, N, 2]``.
            init_embeddings: Node embeddings ``[B, N, E]``.

        Returns:
            The graph batch.
        """
        return self._cost_matrix_to_graph(get_distance_matrix(cast(torch.Tensor, td["locs"])), init_embeddings)

    def _cost_matrix_to_graph(self, batch_cost_matrix: torch.Tensor, init_embeddings: torch.Tensor) -> GraphBatch:
        """Graphs from cost matrices.

        Args:
            batch_cost_matrix: ``[B, N, N]``.
            init_embeddings: ``[B, N, E]``.

        Returns:
            The graph batch with embedded edge features.
        """
        k_sparse = self._get_k_sparse(batch_cost_matrix.shape[-1])
        edge_indices: list[torch.Tensor] = []
        edge_attrs: list[torch.Tensor] = []
        for cost_matrix in batch_cost_matrix:
            if self.sparsify:
                edge_index, edge_attr = sparsify_graph(cost_matrix, k_sparse, self_loop=False)
            else:
                edge_index = get_full_graph_edge_index(cost_matrix.shape[0], self_loop=False).to(cost_matrix.device)
                edge_attr = cost_matrix[edge_index[0], edge_index[1]].unsqueeze(-1)
            edge_indices.append(edge_index)
            edge_attrs.append(edge_attr)
        graph = GraphBatch.from_graphs(list(init_embeddings.unbind(0)), edge_indices, edge_attrs)
        graph.edge_attr = self.edge_embed(graph.edge_attr)
        return graph


@register_embedding(EDGE_EMBEDDING_REGISTRY, "tsp", "cvrp", "op", "pctsp", "op_required")
class TSPEdgeEmbedding(EdgeEmbedding):
    """Distance-graph edge embedding (used for every Euclidean routing problem)."""

    node_dim: int = 1


@register_embedding(EDGE_EMBEDDING_REGISTRY, "none")
class NoEdgeEmbedding(nn.Module):
    """Complete graph with zero edge features.

    Attributes:
        embed_dim: Edge feature dimension.
        self_loop: Include self loops.
    """

    def __init__(self, embed_dim: int, self_loop: bool = False, **kwargs: Any) -> None:
        """Initialise.

        Args:
            embed_dim: Edge feature dimension.
            self_loop: Include self loops.
            kwargs: Ignored.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.self_loop = self_loop

    def forward(self, td: Any, init_embeddings: torch.Tensor) -> GraphBatch:
        """Build the graph batch.

        Args:
            td: Unused.
            init_embeddings: ``[B, N, E]``.

        Returns:
            The graph batch.
        """
        n, device = init_embeddings.shape[1], init_embeddings.device
        edge_index = get_full_graph_edge_index(n, self_loop=self.self_loop).to(device)
        m = edge_index.shape[1]
        xs = list(init_embeddings.unbind(0))
        return GraphBatch.from_graphs(
            xs, [edge_index] * len(xs), [torch.zeros(m, self.embed_dim, device=device) for _ in xs]
        )


__all__ = ["EdgeEmbedding", "NoEdgeEmbedding", "TSPEdgeEmbedding"]
