"""Graph convolution layer of the TGC encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/tgc/conv_layer.py``.

Attributes:
    GraphConvolutionLayer: ``norm(h + FFConv(h, adj))``.

Example:
    >>> layer = GraphConvolutionLayer(16, 32, "mean", "layer", 1e-5, True, False, 0.1, 1.0, 1, "gelu",
    ...                               1.0, 6.0, 6.0, 3, [0.125, 1 / 3])
    >>> layer(torch.randn(2, 5, 16), torch.ones(2, 5, 5)).shape
    torch.Size([2, 5, 16])
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from ...modules import Normalization, SkipConnection
from .conv_sublayer import FFConvSubLayer


class GraphConvolutionLayer(nn.Module):
    """Residual graph convolution sublayer followed by a norm.

    Attributes:
        ff_conv: Residual graph convolution sublayer.
        norm: Norm.
    """

    def __init__(
        self,
        embed_dim: int,
        feed_forward_hidden: int,
        agg: str,
        normalization: str,
        epsilon_alpha: float,
        learn_affine: bool,
        track_stats: bool,
        mbeta: float,
        lr_k: float,
        n_groups: int,
        activation: str,
        af_param: float,
        threshold: float,
        replacement_value: float,
        n_params: int,
        uniform_range: Sequence[float],
    ) -> None:
        """Build the layer.

        Args:
            embed_dim: Model dimension.
            feed_forward_hidden: Width of the convolution sublayer.
            agg: Graph convolution aggregation.
            normalization: Normalization name.
            epsilon_alpha: Normalization epsilon.
            learn_affine: Affine normalization.
            track_stats: Track running statistics.
            mbeta: Normalization momentum.
            lr_k: Local response normalization ``k``.
            n_groups: Group normalization groups.
            activation: Activation name.
            af_param: Activation parameter.
            threshold: Activation clipping threshold.
            replacement_value: Activation clipping value.
            n_params: Activation parameter count.
            uniform_range: Activation ``[lower, upper]`` bounds.
        """
        super().__init__()
        self.ff_conv = SkipConnection(
            FFConvSubLayer(
                embed_dim,
                feed_forward_hidden,
                agg,
                activation,
                af_param,
                threshold,
                replacement_value,
                n_params,
                uniform_range,
            )
        )
        self.norm = Normalization(
            embed_dim, normalization, epsilon_alpha, learn_affine, track_stats, mbeta, n_groups, lr_k
        )

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply the layer.

        Args:
            h: ``[B, N, E]``.
            mask: Adjacency ``[B, N, N]`` or ``[N, N]`` (True/1 = edge).

        Returns:
            ``[B, N, E]``.
        """
        return self.norm(self.ff_conv(h, mask=mask))


__all__ = ["GraphConvolutionLayer"]
