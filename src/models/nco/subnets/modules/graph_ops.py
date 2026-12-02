"""Plain-torch graph helpers (dense distance matrices, k-NN sparsification, scatter reductions, batched graphs).

Adapted from WSmart-Route ``logic/src/utils/actions/graph.py`` and ``logic/src/utils/actions/distance.py``;
:class:`GraphBatch` and the scatter helpers replace the graph-library containers and scatter used upstream.

Attributes:
    get_distance_matrix: Pairwise Euclidean distances ``[B, N, N]``.
    sparsify_graph: k-nearest-neighbour edges of one cost matrix.
    get_full_graph_edge_index: Edges of a complete graph.
    scatter_reduce_rows: Reduce ``[E, ...]`` rows into ``[N, ...]`` by an index (sum, mean, min, max).
    GraphBatch: Disjoint union of a batch of graphs (flat node and edge tensors).

Example:
    >>> edge_index, edge_attr = sparsify_graph(get_distance_matrix(locs)[0], k_sparse=5)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from .....exceptions import ConfigurationError


def get_distance_matrix(locs: torch.Tensor) -> torch.Tensor:
    """Pairwise Euclidean distances.

    Args:
        locs: Coordinates ``[B, N, 2]``.

    Returns:
        ``[B, N, N]``.
    """
    return (locs.unsqueeze(2) - locs.unsqueeze(1)).norm(p=2, dim=-1)


def sparsify_graph(cost_matrix: torch.Tensor, k_sparse: int, self_loop: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """k-nearest-neighbour edges (source ``i`` -> its ``k`` cheapest targets) of one ``[N, N]`` cost matrix.

    As upstream, the zero diagonal makes every node its own nearest neighbour; ``self_loop=True`` adds an
    *extra* zero-cost loop per node.

    Args:
        cost_matrix: ``[N, N]``.
        k_sparse: Neighbours per node (capped at ``N - 1``).
        self_loop: Append one self loop per node.

    Returns:
        ``(edge_index [2, E], edge_attr [E, 1])``.
    """
    n = cost_matrix.size(0)
    k = min(k_sparse, n - 1)
    topk_vals, topk_ind = torch.topk(cost_matrix * -1.0, k=k, dim=1, largest=True)
    src = torch.arange(n, device=cost_matrix.device).unsqueeze(1).expand(n, k).flatten()
    edge_index = torch.stack([src, topk_ind.flatten()], dim=0)
    edge_attr = (topk_vals.flatten() * -1.0).unsqueeze(1)
    if self_loop:
        loop = torch.arange(n, device=cost_matrix.device)
        edge_index = torch.cat([edge_index, torch.stack([loop, loop], dim=0)], dim=1)
        edge_attr = torch.cat([edge_attr, torch.zeros(n, 1, device=cost_matrix.device)], dim=0)
    return edge_index, edge_attr


@lru_cache(maxsize=16)
def _cached_full_graph_edge_index(num_node: int, self_loop: bool) -> torch.Tensor:
    """Complete-graph edges on CPU (cached).

    Args:
        num_node: Number of nodes.
        self_loop: Include self loops.

    Returns:
        ``[2, E]``.
    """
    adj = torch.ones(num_node, num_node)
    if not self_loop:
        adj.fill_diagonal_(0)
    return adj.nonzero().t()


def get_full_graph_edge_index(num_node: int, self_loop: bool = False) -> torch.Tensor:
    """Complete-graph edges (row-major order), on CPU.

    Args:
        num_node: Number of nodes.
        self_loop: Include self loops.

    Returns:
        ``[2, E]``.
    """
    return _cached_full_graph_edge_index(num_node, self_loop).clone()


def scatter_reduce_rows(src: torch.Tensor, index: torch.Tensor, dim_size: int, reduce: str = "sum") -> torch.Tensor:
    """Reduce the rows of ``src`` that share an ``index`` (rows without any entry stay 0).

    Args:
        src: ``[E, ...]``.
        index: Long ``[E]`` with values in ``[0, dim_size)``.
        dim_size: Number of output rows.
        reduce: ``"sum"`` / ``"add"``, ``"mean"``, ``"min"`` or ``"max"``.

    Returns:
        ``[dim_size, ...]``.

    Raises:
        ConfigurationError: For an unknown reduction.
    """
    out = src.new_zeros((dim_size, *src.shape[1:]))
    idx = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
    if reduce in ("sum", "add"):
        return out.scatter_add(0, idx, src)
    if reduce == "mean":
        total = out.scatter_add(0, idx, src)
        count = torch.zeros(dim_size, device=src.device, dtype=src.dtype).scatter_add(
            0, index, torch.ones_like(index, dtype=src.dtype)
        )
        return total / count.clamp(min=1).view(-1, *([1] * (src.dim() - 1)))
    if reduce in ("min", "max"):
        return out.scatter_reduce(0, idx, src, reduce="amin" if reduce == "min" else "amax", include_self=False)
    raise ConfigurationError(f"Unknown scatter reduction: {reduce}")


@dataclass
class GraphBatch:
    """A batch of graphs as one disjoint graph.

    Attributes:
        x: Node features ``[B * N, F]``.
        edge_index: Edges ``[2, E_total]`` with node ids offset by ``b * N``.
        edge_attr: Edge features ``[E_total, F_e]``.
        batch: Graph id of every node ``[B * N]``.
        num_graphs: ``B``.
    """

    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    batch: torch.Tensor
    num_graphs: int

    @classmethod
    def from_graphs(
        cls, xs: list[torch.Tensor], edge_indices: list[torch.Tensor], edge_attrs: list[torch.Tensor]
    ) -> GraphBatch:
        """Concatenate graphs, offsetting the node ids.

        Args:
            xs: Node features per graph ``[N_b, F]``.
            edge_indices: ``[2, E_b]`` per graph.
            edge_attrs: ``[E_b, F_e]`` per graph.

        Returns:
            The batch.
        """
        offsets: list[int] = []
        total = 0
        for x in xs:
            offsets.append(total)
            total += x.size(0)
        edge_index = torch.cat([ei + off for ei, off in zip(edge_indices, offsets, strict=True)], dim=1)
        batch = torch.cat(
            [torch.full((x.size(0),), b, dtype=torch.long, device=x.device) for b, x in enumerate(xs)]
        )
        return cls(torch.cat(xs, 0), edge_index, torch.cat(edge_attrs, 0), batch, len(xs))


__all__ = [
    "GraphBatch",
    "get_distance_matrix",
    "get_full_graph_edge_index",
    "scatter_reduce_rows",
    "sparsify_graph",
]
