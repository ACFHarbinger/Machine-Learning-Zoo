"""Feed-forward graph convolution sublayer (graph convolution -> activation -> linear).

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/gac/ff_conv_sublayer.py``. Upstream's TGC encoder
has an identical copy (``encoders/tgc/conv_sublayer.py``); both use this class.

Attributes:
    FFConvSubLayer: ``FF(act(GraphConvolution(h, adj)))``.

Example:
    >>> layer = FFConvSubLayer(16, 32, "mean", "gelu", 1.0, 6.0, 6.0, 3, [0.125, 1 / 3])
    >>> layer(torch.randn(2, 5, 16), torch.ones(2, 5, 5)).shape
    torch.Size([2, 5, 16])
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from ...modules import ActivationFunction, FeedForward, GraphConvolution


class FFConvSubLayer(nn.Module):
    """Graph convolution, activation, linear projection back to ``embed_dim``.

    Attributes:
        conv: Graph convolution ``embed_dim -> feed_forward_hidden`` (adjacency True/1 = edge).
        af: Activation.
        ff: Linear ``feed_forward_hidden -> embed_dim``.
    """

    def __init__(
        self,
        embed_dim: int,
        feed_forward_hidden: int,
        agg: str,
        activation: str,
        af_param: float,
        threshold: float,
        replacement_value: float,
        n_params: int,
        dist_range: Sequence[float],
        bias: bool = True,
    ) -> None:
        """Build the sublayer.

        Args:
            embed_dim: Input and output width.
            feed_forward_hidden: Width after the convolution.
            agg: ``"sum"``, ``"mean"`` or ``"max"``.
            activation: Activation name.
            af_param: Activation parameter.
            threshold: Activation clipping threshold.
            replacement_value: Activation clipping value.
            n_params: Activation parameter count.
            dist_range: Activation ``[lower, upper]`` bounds.
            bias: Bias in the convolution and the projection.
        """
        super().__init__()
        self.conv = GraphConvolution(embed_dim, feed_forward_hidden, aggregation=agg, bias=bias)
        self.af = ActivationFunction(
            activation, af_param, threshold, replacement_value, n_params, (dist_range[0], dist_range[1])
        )
        self.ff = FeedForward(feed_forward_hidden, embed_dim, bias=bias)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply the sublayer.

        Args:
            h: ``[B, N, embed_dim]``.
            mask: Adjacency ``[B, N, N]`` or ``[N, N]`` (True/1 = edge).

        Returns:
            ``[B, N, embed_dim]``.
        """
        return self.ff(self.af(self.conv(h, mask)))


__all__ = ["FFConvSubLayer"]
