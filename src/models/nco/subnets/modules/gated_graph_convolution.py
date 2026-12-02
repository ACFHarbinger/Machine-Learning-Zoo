"""Gated graph convolution with edge features (residual gated graph network layer).

Adapted from WSmart-Route ``logic/src/models/subnets/modules/gated_graph_convolution.py``; the layer follows
"Benchmarking Graph Neural Networks" (2020, arXiv:2003.00982). Two upstream defects are fixed: the
normalization layers received ``learn_affine`` positionally as their epsilon (eps = 1.0), and the ``"mean"``
aggregation subtracted a boolean mask from 1.

Attributes:
    GatedGraphConvolution: Updates node features ``h`` ``[B, N, H]`` and edge features ``e`` ``[B, N, N, H]``.

Example:
    >>> layer = GatedGraphConvolution(32)
    >>> h, e = layer(torch.randn(2, 5, 32), torch.randn(2, 5, 5, 32), torch.zeros(2, 5, 5, dtype=torch.bool))
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .activation import ActivationFunction
from .normalization import Normalization


class GatedGraphConvolution(nn.Module):
    """Gated graph convolution.

    ``e' = A h_j + B h_i + C e_ij``, ``gate = sigmoid(e')``, ``h' = U h_i + agg_j(gate_ij * V h_j)``, then
    normalization and activation of both ``h'`` and ``e'``. ``mask`` is **True for a masked (absent) edge**.

    Attributes:
        hidden_dim: Feature dimension.
        aggregation: ``"sum"``, ``"mean"`` or ``"max"``.
        U, V, A, B, C: Linear maps.
        norm_h, norm_e: Node and edge normalization.
        activation: Activation.
    """

    def __init__(
        self,
        hidden_dim: int,
        aggregation: str = "sum",
        norm: str = "batch",
        activation: str = "relu",
        learn_affine: bool = True,
        gated: bool = True,
        bias: bool = True,
    ) -> None:
        """Build the layer.

        Args:
            hidden_dim: Feature dimension.
            aggregation: ``"sum"``, ``"mean"`` or ``"max"``.
            norm: Normalization name.
            activation: Activation name.
            learn_affine: Affine normalization.
            gated: Must be True (the gate is the layer).
            bias: Bias in the linear maps.
        """
        super().__init__()
        assert gated, "GatedGraphConvolution requires gated=True."
        self.hidden_dim = hidden_dim
        self.aggregation = aggregation
        self.norm = norm
        self.learn_affine = learn_affine
        self.gated = gated
        self.U = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.V = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.A = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.B = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.C = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.norm_h = Normalization(hidden_dim, self.norm, learn_affine=learn_affine)
        self.norm_e = Normalization(hidden_dim, self.norm, learn_affine=learn_affine)
        self.activation = ActivationFunction(activation)

    def reset_parameters(self) -> None:
        """Uniform ``+-1/sqrt(fan)`` initialisation."""
        for param in self.parameters():
            if param.dim() > 0:
                stdv = 1.0 / math.sqrt(param.size(-1))
                param.data.uniform_(-stdv, stdv)

    def forward(self, h: torch.Tensor, e: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Update node and edge features.

        Args:
            h: ``[B, N, H]``.
            e: ``[B, N, N, H]``.
            mask: ``[B, N, N]`` (True = masked edge).

        Returns:
            ``(h' [B, N, H], e' [B, N, N, H])``.
        """
        num_nodes = h.size(1)
        Uh = self.U(h)
        Vh = self.V(h).unsqueeze(1).expand(-1, num_nodes, -1, -1)
        e = self.A(h).unsqueeze(1) + self.B(h).unsqueeze(2) + self.C(e)
        gates = torch.sigmoid(e)
        h = self.norm_h(Uh + self.aggregate(Vh, mask, gates))
        batch_size, nodes_v, _, hidden_dim = e.shape
        e = self.norm_e(e.reshape(batch_size, -1, hidden_dim)).view(batch_size, nodes_v, nodes_v, hidden_dim)
        return self.activation(h), self.activation(e)

    def aggregate(self, Vh: torch.Tensor, mask: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        """Gated neighbour aggregation over dim 2.

        Args:
            Vh: ``[B, N, N, H]``.
            mask: ``[B, N, N]`` (True = masked edge).
            gates: ``[B, N, N, H]``.

        Returns:
            ``[B, N, H]``.
        """
        Vh = (gates * Vh).masked_fill(mask.bool().unsqueeze(-1), 0.0)
        if self.aggregation == "mean":
            return Vh.sum(dim=2) / (~mask.bool()).sum(dim=2).clamp(min=1).unsqueeze(-1).type_as(Vh)
        if self.aggregation == "max":
            return Vh.max(dim=2)[0]
        return Vh.sum(dim=2)


__all__ = ["GatedGraphConvolution"]
