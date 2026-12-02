"""Sparse k-nearest-neighbour graph, anisotropic GNN layers and the edge heatmap head of NAR-GNN (plain torch).

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/nargnn/`` (``edge_embedding.py``, ``gnn_layer.py``,
``gnn_encoder.py``, ``edge_heatmap_generator.py``). Changes (interface level):

* No torch_geometric. A batch of graphs is a :class:`~src.models.nco.subnets.modules.graph_ops.GraphBatch` (one
  disjoint graph, node ids offset by ``b * N``); the k-NN edges are built for the whole batch at once instead of a
  Python loop over instances and nodes. The edge set is the same: the ``k`` nearest other nodes of every node.
* ``k`` is capped at ``N - 1`` (upstream's ``topk(k + 1)`` fails on graphs with fewer than ``k + 1`` nodes).
* PyG ``BatchNorm`` is :class:`torch.nn.BatchNorm1d` over the node rows (and over the edge rows), which is what
  the PyG module computes; ``torch_scatter.scatter_mean`` is
  :func:`~src.models.nco.subnets.modules.graph_ops.scatter_reduce_rows` with ``reduce="mean"``.
* The heatmap is filled with one indexed write instead of a loop over the graphs.

Attributes:
    SimplifiedEdgeEmbedding: k-NN graph of the instance with linearly embedded distances.
    GNNLayer: Edge-gated anisotropic message passing with residual updates of nodes and edges.
    SimplifiedGNNEncoder: Stack of :class:`GNNLayer`.
    EdgeHeatmapGenerator: Edge MLP -> sigmoid -> dense log-heatmap ``[B, N, N]``.

Example:
    >>> emb = SimplifiedEdgeEmbedding(embed_dim=16, k_sparse=5)
    >>> graph = emb(td, node_embed)  # node_embed [B, N, 16]
    >>> graph.x, graph.edge_attr = SimplifiedGNNEncoder(2, 16)(graph.x, graph.edge_index, graph.edge_attr)
    >>> heatmap = EdgeHeatmapGenerator(16, 3)(graph)  # [B, N, N] log-probabilities
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ....exceptions import ConfigurationError
from ..subnets.modules.graph_ops import GraphBatch, scatter_reduce_rows


def _activation(act_fn: str | Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
    """Resolve an activation by its ``torch.nn.functional`` name.

    Args:
        act_fn: Function name (e.g. ``"silu"``) or callable.

    Returns:
        The activation function.

    Raises:
        ConfigurationError: For an unknown name.
    """
    if callable(act_fn):
        return act_fn
    fn = getattr(nn.functional, act_fn, None)
    if fn is None:
        raise ConfigurationError(f"Unknown activation {act_fn!r} (expected a torch.nn.functional name)")
    return cast(Callable[[torch.Tensor], torch.Tensor], fn)


class SimplifiedEdgeEmbedding(nn.Module):
    """k-NN graph of the instance; edge features are the embedded Euclidean distances.

    Attributes:
        k_sparse: Fixed neighbour count (None: ``max(N // 5, 10)``, as upstream).
        edge_embed: ``Linear(1, embed_dim)`` applied to the distances.
    """

    def __init__(self, embed_dim: int, k_sparse: int | None = None, linear_bias: bool = True) -> None:
        """Initialise the edge embedding.

        Args:
            embed_dim: Edge embedding size.
            k_sparse: Neighbours per node (None: ``max(N // 5, 10)``).
            linear_bias: Bias of the distance projection.

        Raises:
            ConfigurationError: If ``k_sparse`` is neither an int nor None.
        """
        super().__init__()
        if k_sparse is not None and (not isinstance(k_sparse, int) or isinstance(k_sparse, bool)):
            raise ConfigurationError("k_sparse must be an int or None")
        self.k_sparse = k_sparse
        self.edge_embed = nn.Linear(1, embed_dim, bias=linear_bias)

    def get_k_sparse(self, num_nodes: int) -> int:
        """Neighbours per node for a graph of ``num_nodes`` nodes (capped at ``num_nodes - 1``).

        Args:
            num_nodes: Nodes per graph.

        Returns:
            ``k``.
        """
        k = max(num_nodes // 5, 10) if self.k_sparse is None else self.k_sparse
        return max(1, min(k, num_nodes - 1))

    def forward(self, td: TensorDictBase, init_embeddings: torch.Tensor) -> GraphBatch:
        """Build the batched k-NN graph.

        Args:
            td: State with ``locs`` ``[B, N, 2]``.
            init_embeddings: Node embeddings ``[B, N, E]``.

        Returns:
            Graph batch with ``x [B*N, E]``, ``edge_index [2, B*N*k]`` (source -> neighbour) and embedded
            ``edge_attr [B*N*k, E]``.
        """
        locs = cast(torch.Tensor, td["locs"])
        batch_size, num_nodes, _ = locs.shape
        dist = torch.cdist(locs, locs, p=2)
        k = self.get_k_sparse(num_nodes)
        # The k nearest *other* nodes: the self distance is excluded from the ranking.
        eye = torch.eye(num_nodes, dtype=torch.bool, device=locs.device)
        ranked = dist.masked_fill(eye, float("inf"))
        _, nbr = torch.topk(ranked, k, dim=-1, largest=False)  # [B, N, k]
        edge_dist = dist.gather(2, nbr)  # [B, N, k]
        offsets = (torch.arange(batch_size, device=locs.device) * num_nodes).view(batch_size, 1, 1)
        src = torch.arange(num_nodes, device=locs.device).view(1, num_nodes, 1).expand(batch_size, num_nodes, k)
        edge_index = torch.stack([(src + offsets).reshape(-1), (nbr + offsets).reshape(-1)], dim=0)
        edge_attr = self.edge_embed(edge_dist.reshape(-1, 1).to(init_embeddings.dtype))
        batch = torch.arange(batch_size, device=locs.device).repeat_interleave(num_nodes)
        return GraphBatch(
            x=init_embeddings.reshape(batch_size * num_nodes, -1),
            edge_index=edge_index,
            edge_attr=edge_attr,
            batch=batch,
            num_graphs=batch_size,
        )


class GNNLayer(nn.Module):
    """Anisotropic graph convolution: messages are gated by the sigmoid of the edge features.

    ``x' = x + act(BN(W1 x + mean_j sigmoid(e_ij) * W2 x_j))`` and
    ``e'_ij = e_ij + act(BN(We e_ij + W3 x_i + W4 x_j))``.

    Attributes:
        embed_dim: Node and edge size.
        act_fn: Activation.
        v_lin1, v_lin2, v_lin3, v_lin4: Node projections.
        v_bn: Node batch norm.
        e_lin: Edge projection.
        e_bn: Edge batch norm.
        agg_fn: Aggregation (only ``"mean"``).
    """

    def __init__(self, embed_dim: int, act_fn: str = "silu", agg_fn: str = "mean") -> None:
        """Initialise the layer.

        Args:
            embed_dim: Node and edge size.
            act_fn: ``torch.nn.functional`` activation name.
            agg_fn: Aggregation; only ``"mean"`` is implemented (as upstream).

        Raises:
            ConfigurationError: For an unsupported aggregation.
        """
        super().__init__()
        if agg_fn != "mean":
            raise ConfigurationError(f"Aggregation {agg_fn!r} not implemented (only 'mean')")
        self.embed_dim = embed_dim
        self.act_fn = _activation(act_fn)
        self.v_lin1 = nn.Linear(embed_dim, embed_dim)
        self.v_lin2 = nn.Linear(embed_dim, embed_dim)
        self.v_lin3 = nn.Linear(embed_dim, embed_dim)
        self.v_lin4 = nn.Linear(embed_dim, embed_dim)
        self.v_bn = nn.BatchNorm1d(embed_dim)
        self.e_lin = nn.Linear(embed_dim, embed_dim)
        self.e_bn = nn.BatchNorm1d(embed_dim)
        self.agg_fn = agg_fn

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One message-passing round.

        Args:
            x: Node features ``[V, E]``.
            edge_index: ``[2, M]`` (source, target).
            edge_attr: Edge features ``[M, E]``.

        Returns:
            Updated ``(x, edge_attr)``.
        """
        x0, w0 = x, edge_attr
        x1 = self.v_lin1(x0)
        x2 = self.v_lin2(x0)
        x3 = self.v_lin3(x0)
        x4 = self.v_lin4(x0)
        edge_weighted = torch.sigmoid(w0) * x2[edge_index[1]]
        aggregated = scatter_reduce_rows(edge_weighted, edge_index[0], dim_size=x0.size(0), reduce="mean")
        x = x0 + self.act_fn(self.v_bn(x1 + aggregated))
        w1 = self.e_lin(w0)
        w = w0 + self.act_fn(self.e_bn(w1 + x3[edge_index[0]] + x4[edge_index[1]]))
        return x, w


class SimplifiedGNNEncoder(nn.Module):
    """Activation of the inputs followed by ``num_layers`` :class:`GNNLayer`.

    Attributes:
        act_fn: Input activation.
        layers: The layers.
    """

    def __init__(self, num_layers: int, embed_dim: int, act_fn: str = "silu", agg_fn: str = "mean") -> None:
        """Initialise the stack.

        Args:
            num_layers: Number of layers.
            embed_dim: Node and edge size.
            act_fn: Activation name.
            agg_fn: Aggregation name.
        """
        super().__init__()
        self.act_fn = _activation(act_fn)
        self.layers = nn.ModuleList([GNNLayer(embed_dim, act_fn, agg_fn) for _ in range(num_layers)])

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the stack.

        Args:
            x: Node features ``[V, E]``.
            edge_index: ``[2, M]``.
            edge_attr: Edge features ``[M, E]``.

        Returns:
            Final ``(x, edge_attr)``.
        """
        x = self.act_fn(x)
        edge_attr = self.act_fn(edge_attr)
        for layer in self.layers:
            x, edge_attr = layer(x, edge_index, edge_attr)
        return x, edge_attr


class EdgeHeatmapGenerator(nn.Module):
    """Edge MLP whose sigmoid outputs fill a dense heatmap; returns its log (with a small floor).

    Attributes:
        linears: Hidden layers (``num_layers - 1``).
        output: Projection to one score per edge.
        act: Activation.
        undirected_graph: Kept for parity with upstream (unused there as well).
    """

    def __init__(
        self,
        embed_dim: int,
        num_layers: int,
        act_fn: str | Callable[[torch.Tensor], torch.Tensor] = "silu",
        linear_bias: bool = True,
        undirected_graph: bool = True,
    ) -> None:
        """Initialise the head.

        Args:
            embed_dim: Edge feature size.
            num_layers: Total linear layers (hidden + output).
            act_fn: Activation name or callable.
            linear_bias: Bias of the linear layers.
            undirected_graph: Unused flag kept from upstream.
        """
        super().__init__()
        self.linears = nn.ModuleList([nn.Linear(embed_dim, embed_dim, bias=linear_bias) for _ in range(num_layers - 1)])
        self.output = nn.Linear(embed_dim, 1, bias=linear_bias)
        self.act = _activation(act_fn)
        self.undirected_graph = undirected_graph

    def forward(self, graph: GraphBatch) -> torch.Tensor:
        """Score the edges and scatter them into ``[B, N, N]``.

        Args:
            graph: Graph batch (``edge_attr`` is replaced by the sigmoid scores, as upstream).

        Returns:
            Log-heatmap ``[B, N, N]``; edges outside the k-NN graph get ``log(small)``.
        """
        edge_attr = graph.edge_attr
        for layer in self.linears:
            edge_attr = self.act(layer(edge_attr))
        graph.edge_attr = torch.sigmoid(self.output(edge_attr))
        return self._make_heatmap_logits(graph)

    @staticmethod
    def _make_heatmap_logits(graph: GraphBatch) -> torch.Tensor:
        """Dense log-heatmap from the per-edge scores.

        Args:
            graph: Graph batch with scores ``edge_attr [M, 1]``.

        Returns:
            ``log(heatmap + small)`` ``[B, N, N]``.

        Raises:
            ConfigurationError: For an unsupported dtype.
        """
        batch_size = graph.num_graphs
        num_nodes = graph.x.size(0) // batch_size
        scores = graph.edge_attr.reshape(-1)
        if scores.dtype in (torch.float32, torch.float64, torch.bfloat16):
            small_value = 1e-12
        elif scores.dtype == torch.float16:
            small_value = 3e-8
        else:
            raise ConfigurationError(f"Unsupported dtype: {scores.dtype}")
        src, dst = graph.edge_index[0], graph.edge_index[1]
        b = src // num_nodes
        heatmap = scores.new_zeros(batch_size, num_nodes, num_nodes)
        heatmap = heatmap.index_put((b, src % num_nodes, dst % num_nodes), scores)
        return torch.log(heatmap + small_value)


__all__ = ["EdgeHeatmapGenerator", "GNNLayer", "SimplifiedEdgeEmbedding", "SimplifiedGNNEncoder"]
