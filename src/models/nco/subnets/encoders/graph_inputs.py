"""Graph inputs of the graph encoders, built from node coordinates (plain torch).

Adapted from WSmart-Route ``logic/src/utils/graph/generation.py`` (``get_adj_knn``) and
``logic/src/utils/graph/conversion.py`` (``adj_to_idx``, ``idx_to_adj``), batched in torch. Upstream built the
graph once per dataset in numpy; here it is built per batch from ``td["locs"]``.

Convention used by every graph encoder of this package: an adjacency is a **bool tensor, True for an edge**
``i -> j`` stored at ``adj[..., i, j]``. Encoders whose layers take a "blocked" mask (attention, gated graph
convolution) invert it internally (see each encoder's docstring).

Attributes:
    knn_adjacency: k-nearest-neighbour adjacency over the customers, the depot connected to every node.
    full_adjacency: Complete graph without self loops.
    adjacency_to_edge_index: Dense adjacency -> sparse edge list ``[B, 2, E]``.
    edge_index_to_adjacency: Sparse edge list -> dense adjacency.

Example:
    >>> locs = torch.rand(4, 11, 2)  # depot + 10 customers
    >>> adj = knn_adjacency(locs, k_neighbors=3)
    >>> adj.shape, adj.dtype
    (torch.Size([4, 11, 11]), torch.bool)
"""

from __future__ import annotations

import torch

from .....exceptions import ConfigurationError
from ..modules.graph_ops import get_distance_matrix


def full_adjacency(batch_size: int, num_nodes: int, device: torch.device | None = None) -> torch.Tensor:
    """Complete directed graph without self loops.

    Args:
        batch_size: Batch size.
        num_nodes: Nodes per graph.
        device: Device.

    Returns:
        ``[B, N, N]`` bool, True off the diagonal.
    """
    eye = torch.eye(num_nodes, dtype=torch.bool, device=device)
    return (~eye).unsqueeze(0).expand(batch_size, -1, -1).clone()


def knn_adjacency(locs: torch.Tensor, k_neighbors: float | None = None, add_depot: bool = True) -> torch.Tensor:
    """k-nearest-neighbour adjacency, as upstream ``get_adj_knn(dist[1:, 1:], k, add_depot, negative=False)``.

    The neighbours are chosen among the customers (nodes ``1..N-1`` when ``add_depot``); each customer is
    connected to its ``k`` nearest other customers (row = source). The depot (node 0) is connected to and from
    every node. There are no self loops. A float ``k_neighbors`` is a fraction of the customer count;
    ``None``, ``-1`` or ``k >= customers - 1`` gives the complete graph.

    Args:
        locs: Coordinates ``[B, N, 2]`` (depot first when ``add_depot``).
        k_neighbors: Neighbours per customer (int), a fraction of the customers (float), or None.
        add_depot: Node 0 is a depot connected to every node.

    Returns:
        ``[B, N, N]`` bool adjacency (True = edge).
    """
    batch_size, num_nodes, _ = locs.shape
    customers = locs[:, 1:] if add_depot else locs
    size = customers.size(1)
    k = int(size * k_neighbors) if isinstance(k_neighbors, float) else k_neighbors
    if k is None or k == -1 or k >= size - 1:
        return full_adjacency(batch_size, num_nodes, device=locs.device)
    # The k + 1 closest include the node itself (distance 0); the diagonal is removed below, as upstream.
    nearest = get_distance_matrix(customers).topk(k + 1, dim=-1, largest=False).indices
    inner = torch.zeros(batch_size, size, size, dtype=torch.bool, device=locs.device)
    inner.scatter_(2, nearest, True)
    if add_depot:
        adj = torch.ones(batch_size, num_nodes, num_nodes, dtype=torch.bool, device=locs.device)
        adj[:, 1:, 1:] = inner
    else:
        adj = inner
    eye = torch.eye(num_nodes, dtype=torch.bool, device=locs.device)
    return adj & ~eye


def adjacency_to_edge_index(adj: torch.Tensor) -> torch.Tensor:
    """Dense adjacency to a batched edge list (upstream ``adj_to_idx(..., negative=False)`` per instance).

    Args:
        adj: ``[B, N, N]`` (nonzero = edge). Every instance must have the same number of edges.

    Returns:
        ``[B, 2, E]`` long, edges in row-major order.

    Raises:
        ConfigurationError: When the instances have different edge counts.
    """
    adj = adj.bool()
    counts = adj.flatten(1).sum(dim=1)
    if bool((counts != counts[0]).any()):
        raise ConfigurationError("adjacency_to_edge_index needs the same number of edges in every instance")
    _, src, dst = adj.nonzero(as_tuple=True)
    return torch.stack([src, dst], dim=0).view(2, adj.size(0), -1).transpose(0, 1).contiguous()


def edge_index_to_adjacency(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Batched edge list to a dense adjacency; out-of-range indices are ignored (as upstream).

    Args:
        edge_index: ``[B, 2, E]``.
        num_nodes: Nodes per graph.

    Returns:
        ``[B, N, N]`` bool adjacency (True = edge).
    """
    batch_size = edge_index.size(0)
    idx = edge_index.long()
    src, dst = idx[:, 0], idx[:, 1]
    valid = (src >= 0) & (dst >= 0) & (src < num_nodes) & (dst < num_nodes)
    batch_idx = torch.arange(batch_size, device=edge_index.device).unsqueeze(1).expand_as(src)
    adj = torch.zeros(batch_size, num_nodes, num_nodes, dtype=torch.bool, device=edge_index.device)
    adj[batch_idx[valid], src[valid], dst[valid]] = True
    return adj


def shared_adjacency(adj: torch.Tensor, owner: str) -> torch.Tensor:
    """Reduce a batch of identical adjacencies to ``[1, N, N]`` (needed by ``max`` graph convolution).

    Args:
        adj: ``[N, N]`` or ``[B, N, N]``.
        owner: Name used in the error message.

    Returns:
        ``[1, N, N]``.

    Raises:
        ConfigurationError: When the instances have different adjacencies.
    """
    if adj.dim() == 2:
        return adj.unsqueeze(0)
    if adj.size(0) > 1 and not bool((adj == adj[:1]).all()):
        raise ConfigurationError(
            f"{owner}: aggregation 'max' needs one adjacency shared by the batch; use 'sum' or 'mean' for "
            "per-instance graphs (e.g. k-nearest-neighbour adjacencies)"
        )
    return adj[:1]


__all__ = [
    "adjacency_to_edge_index",
    "edge_index_to_adjacency",
    "full_adjacency",
    "knn_adjacency",
    "shared_adjacency",
]
