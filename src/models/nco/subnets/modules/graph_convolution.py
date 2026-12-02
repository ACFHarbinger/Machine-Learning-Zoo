"""Dense graph convolution layer.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/graph_convolution.py``; the ``"max"`` aggregation
uses ``torch.Tensor.scatter_reduce`` instead of a graph-library scatter.

Attributes:
    GraphConvolution: ``h' = A (h W) + b`` with sum, mean or max aggregation over neighbours.

Example:
    >>> gcn = GraphConvolution(16, 32, aggregation="mean")
    >>> gcn(torch.randn(2, 5, 16), torch.ones(5, 5)).shape
    torch.Size([2, 5, 32])
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .....exceptions import ConfigurationError
from .graph_ops import scatter_reduce_rows

AGGREGATIONS = ("sum", "mean", "max")


class GraphConvolution(nn.Module):
    """Graph convolution over a dense adjacency.

    The adjacency ``mask`` holds **1/True for an edge** ``i -> j`` stored at ``mask[i, j]``; node ``i``
    aggregates the transformed features of the nodes ``j`` it is connected to (``sum``/``mean``: ``A @ hW``).
    For ``max`` the adjacency must be shared by the batch (``[N, N]`` or ``[1, N, N]``) and node ``j``
    receives the maximum over its in-neighbours ``i`` (as upstream); nodes without neighbours get 0.

    Attributes:
        in_channels: Input dimension.
        out_channels: Output dimension.
        aggregation: ``"sum"``, ``"mean"`` or ``"max"``.
        linear: Feature transform (no bias).
        bias: Output bias.
    """

    def __init__(self, in_channels: int, out_channels: int, aggregation: str = "sum", bias: bool = True) -> None:
        """Build the layer.

        Args:
            in_channels: Input dimension.
            out_channels: Output dimension.
            aggregation: ``"sum"``, ``"mean"`` or ``"max"``.
            bias: Learn an output bias.

        Raises:
            ConfigurationError: For an unknown aggregation.
        """
        super().__init__()
        if aggregation not in AGGREGATIONS:
            raise ConfigurationError(f"Unknown aggregation {aggregation}; use one of {AGGREGATIONS}")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.aggregation = aggregation
        self.linear = nn.Linear(in_channels, out_channels, bias=False)
        self.bias: nn.Parameter | None
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)
        self.init_parameters()

    def init_parameters(self) -> None:
        """Uniform ``+-1/sqrt(fan)`` initialisation."""
        for param in self.parameters():
            if param.dim() > 0:
                stdv = 1.0 / math.sqrt(param.size(-1))
                param.data.uniform_(-stdv, stdv)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Aggregate neighbour features.

        Args:
            h: Node features ``[B, N, in_channels]``.
            mask: Adjacency ``[N, N]`` or ``[B, N, N]`` (``[1, N, N]`` for ``max``).

        Returns:
            ``[B, N, out_channels]``.
        """
        batch_size, num_nodes = h.size(0), h.size(1)
        support = self.linear(h)
        if self.aggregation == "max":
            source_idx, target_idx = mask.reshape(num_nodes, num_nodes).nonzero(as_tuple=True)
            num_edges = source_idx.size(0)
            batch_id = torch.arange(batch_size, device=h.device).repeat_interleave(num_edges)
            messages = support[batch_id, source_idx.repeat(batch_size)]
            targets = batch_id * num_nodes + target_idx.repeat(batch_size)
            flat = scatter_reduce_rows(messages, targets, batch_size * num_nodes, reduce="max")
            out = flat.view(batch_size, num_nodes, self.out_channels)
        elif self.aggregation == "mean":
            if mask.dim() == 3:
                degrees = mask.sum(dim=-1, keepdim=True).clamp(min=1)
                if degrees.size(0) == 1:
                    degrees = degrees.expand(batch_size, -1, -1)
            else:
                degrees = mask.sum(dim=-1).view(1, num_nodes, 1).expand(batch_size, -1, -1).clamp(min=1)
            adj = mask.unsqueeze(0) if mask.dim() == 2 else mask
            out = torch.bmm(adj.expand(batch_size, -1, -1).to(support.dtype), support) / degrees.to(support.dtype)
        else:
            adj = mask.unsqueeze(0) if mask.dim() == 2 else mask
            out = torch.bmm(adj.expand(batch_size, -1, -1).to(support.dtype), support)
        if self.bias is not None:
            out = out + self.bias
        return out


__all__ = ["AGGREGATIONS", "GraphConvolution"]
