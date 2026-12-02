"""Graph convolution encoder: stacked gated graph convolutions with edge features.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/gcn/encoder.py``; the residual gated graph
convolution of "An Efficient Graph Convolutional Network Technique for the Travelling Salesman Problem"
(2019, arXiv:1906.01227) and "Benchmarking Graph Neural Networks" (2020, arXiv:2003.00982).

Differences from upstream (interface only):

* ``edges`` is an adjacency with **True/1 for an edge** in both of its forms (dense ``[B, N, N]`` or a sparse
  edge list ``[B, 2, E]``). Upstream used the dense input directly as the "masked edge" tensor of the gated
  convolution (1 = absent edge, the negative adjacency of upstream ``get_adj_knn(negative=True)``), while a sparse
  edge list was scattered to 1 = listed edge and then used the same way, so the listed edges were the ones masked.
  The port converts both forms to the adjacency and masks its complement, which is the dense upstream behaviour
  for a negative adjacency. The initial edge embedding indexes the same ``{0, 1}`` "absent edge" value as upstream.
* The sparse-to-dense conversion is vectorised (upstream looped over the batch).
* An edge list is recognised by its integer dtype as well as its ``[B, 2, E]`` shape (upstream used the shape
  alone); bool and float tensors are always dense adjacencies, so a two-node bool adjacency is not misread.

Attributes:
    GraphConvolutionEncoder: ``x [B, N, H]``, ``edges`` -> node features ``[B, N, H]``.

Example:
    >>> enc = GraphConvolutionEncoder(n_layers=2, feed_forward_hidden=32)
    >>> adj = torch.ones(2, 6, 6, dtype=torch.bool)
    >>> enc(torch.randn(2, 6, 32), adj).shape
    torch.Size([2, 6, 32])
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ...modules import GatedGraphConvolution, NormalizationConfig
from ..graph_inputs import edge_index_to_adjacency


class GraphConvolutionEncoder(nn.Module):
    """Encoder of stacked :class:`~src.models.nco.subnets.modules.GatedGraphConvolution` layers.

    The width is ``feed_forward_hidden``: the input node features must already have that size.

    Attributes:
        norm_config: Normalization configuration.
        n_layers: Number of layers.
        hidden_dim: Node and edge feature width.
        embed_dim: Same as ``hidden_dim`` (the encoder width).
        agg: Neighbour aggregation.
        gated: Gated updates.
        init_embed_edges: Embedding of the ``{0: edge, 1: absent}`` edge values.
        layers: The layers.
    """

    def __init__(
        self,
        n_layers: int,
        feed_forward_hidden: int,
        agg: str = "sum",
        norm: str = "layer",
        learn_affine: bool = True,
        track_norm: bool = False,
        gated: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Build the encoder.

        Args:
            n_layers: Number of graph convolution layers.
            feed_forward_hidden: Node and edge feature width.
            agg: ``"sum"``, ``"mean"`` or ``"max"``.
            norm: Normalization name.
            learn_affine: Affine normalization.
            track_norm: Track running statistics (kept in :attr:`norm_config`; the layers do not track them).
            gated: Gated updates (must be True).
            args: Ignored.
            kwargs: Ignored.
        """
        super().__init__()
        self.norm_config = NormalizationConfig(norm_type=norm, learn_affine=learn_affine, track_stats=track_norm)
        self.n_layers = n_layers
        self.hidden_dim = feed_forward_hidden
        self.embed_dim = feed_forward_hidden
        self.agg = agg
        self.gated = gated
        self.init_embed_edges = nn.Embedding(2, feed_forward_hidden)
        self.layers = nn.ModuleList(
            [
                GatedGraphConvolution(
                    hidden_dim=feed_forward_hidden, aggregation=agg, norm=norm, learn_affine=learn_affine, gated=gated
                )
                for _ in range(n_layers)
            ]
        )

    def forward(self, x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        """Encode.

        Args:
            x: Node features ``[B, N, H]``.
            edges: Adjacency, True/1 = edge: dense ``[B, N, N]`` (bool, float or integer) or a sparse integer edge
                list ``[B, 2, E]``. An integer ``[B, 2, E]`` tensor is read as an edge list unless it is ``[B, N, N]``
                with ``N != 2``; pass a bool adjacency for a dense two-node graph.

        Returns:
            ``[B, N, H]``.
        """
        num_nodes = x.size(1)
        integer = not edges.dtype.is_floating_point and edges.dtype is not torch.bool
        dense_shape = edges.shape[1:] == (num_nodes, num_nodes)
        if integer and edges.dim() == 3 and edges.size(1) == 2 and not (dense_shape and num_nodes != 2):
            adj = edge_index_to_adjacency(edges, num_nodes)
        else:
            adj = edges.bool()
        absent = ~adj
        edge_embed = self.init_embed_edges(absent.long())
        for layer in self.layers:
            x, edge_embed = layer(x, edge_embed, absent)
        return x


__all__ = ["GraphConvolutionEncoder"]
