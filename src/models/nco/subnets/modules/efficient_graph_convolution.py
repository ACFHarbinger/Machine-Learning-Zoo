"""Efficient graph convolution (basis-weighted multi-aggregator message passing), plain torch.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/efficient_graph_convolution.py``, which follows
"Do We Need Anisotropic Graph Neural Networks?" (2021, arXiv:2104.01481). The graph-library message passing
and sparse paths are replaced by index scatters over an ``edge_index`` shared by the batch. Fix: upstream's
final ``view`` mixed the node and batch dimensions for batches larger than one; aggregation here is computed
per batch element as ``[B, N, A, F]``.

Attributes:
    EGC_AGGREGATORS: Supported aggregators.
    gcn_norm: Symmetric degree normalisation with optional self loops.
    EfficientGraphConvolution: The layer.

Example:
    >>> egc = EfficientGraphConvolution(16, 32, aggrs=("symnorm", "max"), n_heads=4, num_bases=2)
    >>> egc(torch.randn(2, 5, 16), get_full_graph_edge_index(5)).shape
    torch.Size([2, 5, 32])
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import nn

from .....exceptions import ConfigurationError
from .graph_ops import scatter_reduce_rows

EGC_AGGREGATORS = ("sum", "mean", "symnorm", "min", "max", "var", "std")


def add_remaining_self_loops(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Drop existing self loops and append one loop per node (unit-weight graphs only).

    Args:
        edge_index: ``[2, E]``.
        num_nodes: Number of nodes.

    Returns:
        ``[2, E']`` with exactly one self loop per node, loops last.
    """
    keep = edge_index[0] != edge_index[1]
    loop = torch.arange(num_nodes, device=edge_index.device)
    return torch.cat([edge_index[:, keep], torch.stack([loop, loop], dim=0)], dim=1)


def gcn_norm(
    edge_index: torch.Tensor, num_nodes: int, add_self_loops: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric normalisation ``deg^-1/2[src] * deg^-1/2[dst]`` with degrees counted at the target.

    Args:
        edge_index: ``[2, E]`` (source, target).
        num_nodes: Number of nodes.
        add_self_loops: Add remaining self loops first.

    Returns:
        ``(edge_index, edge_weight [E])``.
    """
    if add_self_loops:
        edge_index = add_remaining_self_loops(edge_index, num_nodes)
    row, col = edge_index[0], edge_index[1]
    weight = torch.ones(edge_index.size(1), device=edge_index.device)
    deg = torch.zeros(num_nodes, device=edge_index.device).scatter_add(0, col, weight)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt = deg_inv_sqrt.masked_fill(torch.isinf(deg_inv_sqrt), 0.0)
    return edge_index, deg_inv_sqrt[row] * weight * deg_inv_sqrt[col]


class EfficientGraphConvolution(nn.Module):
    """Efficient graph convolution over ``x`` ``[B, N, F_in]`` with a shared ``edge_index`` ``[2, E]``.

    Each node mixes ``num_bases`` basis transforms of its neighbours' features, aggregated by every
    aggregator, with per-node per-head weights.

    Attributes:
        in_channels: Input dimension.
        out_channels: Output dimension (divisible by ``n_heads``).
        n_heads: Heads.
        num_bases: Basis transforms.
        aggregators: Aggregator names.
        cached: Cache the normalised edges of the first call.
        add_self_loops: Add remaining self loops.
        sigmoid: Squash the combination weights.
        bases_weight: ``[F_in, (F_out / heads) * bases]``.
        comb_weight: Linear map to ``heads * bases * len(aggregators)`` weights.
        bias: Output bias.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        aggrs: Iterable[str] = ("symnorm",),
        n_heads: int = 8,
        num_bases: int = 4,
        cached: bool = False,
        add_self_loops: bool = True,
        bias: bool = True,
        sigmoid: bool = False,
    ) -> None:
        """Build the layer.

        Args:
            in_channels: Input dimension.
            out_channels: Output dimension.
            aggrs: Aggregators among :data:`EGC_AGGREGATORS`.
            n_heads: Heads.
            num_bases: Basis transforms.
            cached: Cache the normalised edges.
            add_self_loops: Add remaining self loops.
            bias: Learn an output bias.
            sigmoid: Sigmoid on the combination weights.

        Raises:
            ConfigurationError: If ``out_channels % n_heads != 0`` or for an unknown aggregator.
        """
        super().__init__()
        if out_channels % n_heads != 0:
            raise ConfigurationError("out_channels must be divisible by the number of heads")
        for aggr in aggrs:
            if aggr not in EGC_AGGREGATORS:
                raise ConfigurationError(f"Unsupported aggregator: {aggr}")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.num_bases = num_bases
        self.cached = cached
        self.add_self_loops = add_self_loops
        self.aggregators = tuple(aggrs)
        self.sigmoid = sigmoid
        self.bases_weight = nn.Parameter(torch.empty(in_channels, out_channels // n_heads * num_bases))
        self.comb_weight = nn.Linear(in_channels, n_heads * num_bases * len(self.aggregators))
        self.bias: nn.Parameter | None
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)
        self._cached_edges: tuple[torch.Tensor, torch.Tensor | None] | None = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Fan-average uniform bases, default linear init, zero bias; clears the cache."""
        bound = math.sqrt(6.0 / (self.bases_weight.size(-2) + self.bases_weight.size(-1)))
        with torch.no_grad():
            self.bases_weight.uniform_(-bound, bound)
            if self.bias is not None:
                self.bias.zero_()
        self.comb_weight.reset_parameters()
        self._cached_edges = None

    def _norm_and_cache(self, edge_index: torch.Tensor, num_nodes: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Normalised (and self-looped) edges, cached when :attr:`cached`.

        Args:
            edge_index: ``[2, E]``.
            num_nodes: Number of nodes.

        Returns:
            ``(edge_index, symnorm_weight or None)``.
        """
        if self._cached_edges is not None:
            return self._cached_edges
        weight: torch.Tensor | None = None
        if "symnorm" in self.aggregators:
            edge_index, weight = gcn_norm(edge_index, num_nodes, self.add_self_loops)
        elif self.add_self_loops:
            edge_index = add_remaining_self_loops(edge_index, num_nodes)
        if self.cached:
            self._cached_edges = (edge_index, weight)
        return edge_index, weight

    def _aggregate(
        self, messages: torch.Tensor, index: torch.Tensor, num_nodes: int, aggregator: str, weight: torch.Tensor | None
    ) -> torch.Tensor:
        """One aggregator over edge messages.

        Args:
            messages: ``[E, B, F]``.
            index: Target node of each edge ``[E]``.
            num_nodes: Number of nodes.
            aggregator: Aggregator name.
            weight: Symmetric weights ``[E]`` (``symnorm``).

        Returns:
            ``[N, B, F]``.
        """
        if aggregator == "sum":
            return scatter_reduce_rows(messages, index, num_nodes, "sum")
        if aggregator == "symnorm":
            assert weight is not None
            return scatter_reduce_rows(messages * weight.view(-1, 1, 1), index, num_nodes, "sum")
        if aggregator in ("mean", "min", "max"):
            return scatter_reduce_rows(messages, index, num_nodes, aggregator)
        mean = scatter_reduce_rows(messages, index, num_nodes, "mean")
        mean_squares = scatter_reduce_rows(messages * messages, index, num_nodes, "mean")
        out = mean_squares - mean * mean
        if aggregator == "std":
            out = torch.sqrt(torch.relu(out) + 1e-05)
        return out

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Convolve.

        Args:
            x: Node features ``[B, N, F_in]``.
            edge_index: Shared edges ``[2, E]`` (row 0 source, row 1 target).

        Returns:
            ``[B, N, F_out]``.
        """
        batch_size, num_nodes = x.size(0), x.size(1)
        edge_index = edge_index.to(x.device)
        edge_index, weight = self._norm_and_cache(edge_index, num_nodes)
        bases = torch.matmul(x, self.bases_weight)
        weightings = self.comb_weight(x)
        if self.sigmoid:
            weightings = torch.sigmoid(weightings)
        messages = bases[:, edge_index[0]].permute(1, 0, 2)
        aggregated = torch.stack(
            [self._aggregate(messages, edge_index[1], num_nodes, a, weight) for a in self.aggregators], dim=2
        )
        aggregated = aggregated.permute(1, 0, 2, 3).reshape(
            batch_size, num_nodes, len(self.aggregators) * self.num_bases, self.out_channels // self.n_heads
        )
        weightings = weightings.view(batch_size, num_nodes, self.n_heads, self.num_bases * len(self.aggregators))
        out = torch.matmul(weightings, aggregated).reshape(batch_size, num_nodes, self.out_channels)
        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self) -> str:
        """Short description.

        Returns:
            ``in, out, aggregators``.
        """
        return f"{self.in_channels}, {self.out_channels}, {self.aggregators}"


__all__ = ["EGC_AGGREGATORS", "EfficientGraphConvolution", "add_remaining_self_loops", "gcn_norm"]
