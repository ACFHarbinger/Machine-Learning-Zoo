"""Message-passing layer and encoder with edge updates, plain torch.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/mpnn_layer.py`` and ``mpnn_encoder.py``; the
graph-library message passing is replaced by an index scatter at the target node (``edge_index[1]``).

Inputs are flat (disjoint-union) graphs, as produced by
:class:`~src.models.nco.subnets.modules.graph_ops.GraphBatch`: ``x`` ``[N_total, F]``, ``edge_index``
``[2, E]``, ``edge_attr`` ``[E, F_e]``.

Attributes:
    MessagePassingLayer: Edge update then node update.
    MPNNEncoder: Input projections plus residual message-passing layers.

Example:
    >>> enc = MPNNEncoder(num_layers=2, node_dim=2, edge_dim=1, hidden_dim=32)
    >>> x, e = enc(torch.randn(10, 2), edge_index, torch.rand(edge_index.size(1), 1))
"""

from __future__ import annotations

import torch
from torch import nn

from .graph_ops import scatter_reduce_rows
from .normalization import Normalization


class MessagePassingLayer(nn.Module):
    """``e' = f_e([x_src, x_dst, e])``, ``x' = f_x([x, agg_{edges into node}(e')])``.

    Attributes:
        aggr: ``"add"``, ``"sum"``, ``"mean"``, ``"min"`` or ``"max"``.
        edge_model: Edge MLP (linear, norm, ReLU, linear, norm).
        node_model: Node MLP (linear, norm, ReLU, linear, norm).
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 64,
        aggr: str = "add",
        norm: str = "batch",
        bias: bool = True,
    ) -> None:
        """Build the layer.

        Args:
            node_dim: Node feature dimension.
            edge_dim: Edge feature dimension.
            hidden_dim: MLP hidden dimension.
            aggr: Aggregation.
            norm: Normalization name.
            bias: Bias in the linear maps.
        """
        super().__init__()
        self.aggr = aggr
        self.edge_model = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim, hidden_dim, bias=bias),
            Normalization(hidden_dim, norm),
            nn.ReLU(),
            nn.Linear(hidden_dim, edge_dim, bias=bias),
            Normalization(edge_dim, norm),
        )
        self.node_model = nn.Sequential(
            nn.Linear(node_dim + edge_dim, hidden_dim, bias=bias),
            Normalization(hidden_dim, norm),
            nn.ReLU(),
            nn.Linear(hidden_dim, node_dim, bias=bias),
            Normalization(node_dim, norm),
        )

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update edges, then nodes.

        Args:
            x: ``[N, node_dim]``.
            edge_index: ``[2, E]`` (source, target).
            edge_attr: ``[E, edge_dim]``.

        Returns:
            ``(x' [N, node_dim], e' [E, edge_dim])``.
        """
        row, col = edge_index[0], edge_index[1]
        edge_attr_updated = self.edge_model(torch.cat([x[row], x[col], edge_attr], dim=-1))
        aggregated = scatter_reduce_rows(edge_attr_updated, col, x.size(0), self.aggr)
        return self.node_model(torch.cat([x, aggregated], dim=-1)), edge_attr_updated


class MPNNEncoder(nn.Module):
    """Residual stack of :class:`MessagePassingLayer`.

    Attributes:
        input_proj: Node projection to ``hidden_dim`` (identity when equal).
        edge_proj: Edge projection to ``hidden_dim`` (identity when equal).
        layers: Message-passing layers.
    """

    def __init__(
        self,
        num_layers: int,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 64,
        aggr: str = "add",
        norm: str = "batch",
    ) -> None:
        """Build the encoder.

        Args:
            num_layers: Number of layers.
            node_dim: Input node dimension.
            edge_dim: Input edge dimension.
            hidden_dim: Hidden dimension.
            aggr: Aggregation.
            norm: Normalization name.
        """
        super().__init__()
        self.input_proj: nn.Module = nn.Linear(node_dim, hidden_dim) if node_dim != hidden_dim else nn.Identity()
        self.edge_proj: nn.Module = nn.Linear(edge_dim, hidden_dim) if edge_dim != hidden_dim else nn.Identity()
        self.layers = nn.ModuleList(
            [
                MessagePassingLayer(hidden_dim, hidden_dim, hidden_dim=hidden_dim, aggr=aggr, norm=norm)
                for _ in range(num_layers)
            ]
        )

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode.

        Args:
            x: ``[N, node_dim]``.
            edge_index: ``[2, E]``.
            edge_attr: ``[E, edge_dim]``.

        Returns:
            ``(x [N, hidden_dim], edge_attr [E, hidden_dim])``.
        """
        x = self.input_proj(x)
        edge_attr = self.edge_proj(edge_attr)
        for layer in self.layers:
            x_new, edge_new = layer(x, edge_index, edge_attr)
            x = x + x_new
            edge_attr = edge_attr + edge_new
        return x, edge_attr


__all__ = ["MPNNEncoder", "MessagePassingLayer"]
