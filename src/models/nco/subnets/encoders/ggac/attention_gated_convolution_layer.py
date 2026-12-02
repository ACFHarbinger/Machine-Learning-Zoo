"""Attention + gated graph convolution + feed-forward layer of the GGAC encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/ggac/attention_gated_convolution_layer.py``.

Attributes:
    AttentionGatedConvolutionLayer: MHA (global context), gated GCN (local structure and edge updates), FF.

Example:
    >>> layer = AttentionGatedConvolutionLayer(2, 16, 32, "layer", 1e-5, True, False, 0.1, 1.0, 1, "gelu",
    ...                                        1.0, 6.0, 6.0, 3, [0.125, 1 / 3])
    >>> mask = torch.zeros(2, 5, 5, dtype=torch.bool)
    >>> h, e = layer(torch.randn(2, 5, 16), torch.randn(2, 5, 5, 16), mask)
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from ...modules import (
    ActivationFunction,
    FeedForward,
    GatedGraphConvolution,
    MultiHeadAttention,
    Normalization,
    SkipConnection,
)


class AttentionGatedConvolutionLayer(nn.Module):
    """``norm1(h + MHA(h))``, ``norm2(h + GGC(h, e))`` (edges residual too), ``norm3(h + FF(h))``.

    Attributes:
        att: Residual multi-head self-attention.
        norm1: Norm after attention.
        gated_gcn: Gated graph convolution.
        norm2: Norm after the convolution.
        ff: Residual feed-forward sublayer.
        norm3: Norm after the feed-forward sublayer.
    """

    def __init__(
        self,
        n_heads: int,
        embed_dim: int,
        feed_forward_hidden: int,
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
        gated: bool = True,
        agg: str = "sum",
        bias: bool = True,
    ) -> None:
        """Build the layer.

        Args:
            n_heads: Attention heads.
            embed_dim: Model dimension.
            feed_forward_hidden: Feed-forward hidden dimension (0: a single linear map).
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
            gated: Gated convolution (must be True).
            agg: Gated convolution aggregation.
            bias: Bias in the linear maps.
        """
        super().__init__()
        self.att = SkipConnection(MultiHeadAttention(n_heads, input_dim=embed_dim, embed_dim=embed_dim))
        self.norm1 = Normalization(
            embed_dim, normalization, epsilon_alpha, learn_affine, track_stats, mbeta, n_groups, lr_k
        )
        self.gated_gcn = GatedGraphConvolution(
            hidden_dim=embed_dim,
            aggregation=agg,
            norm=normalization,
            activation=activation,
            learn_affine=learn_affine,
            gated=gated,
            bias=bias,
        )
        self.norm2 = Normalization(
            embed_dim, normalization, epsilon_alpha, learn_affine, track_stats, mbeta, n_groups, lr_k
        )
        if feed_forward_hidden > 0:
            ff: nn.Module = nn.Sequential(
                FeedForward(embed_dim, feed_forward_hidden, bias=bias),
                ActivationFunction(
                    activation,
                    af_param,
                    threshold,
                    replacement_value,
                    n_params,
                    (uniform_range[0], uniform_range[1]),
                ),
                FeedForward(feed_forward_hidden, embed_dim, bias=bias),
            )
        else:
            ff = FeedForward(embed_dim, embed_dim)
        self.ff = SkipConnection(ff)
        self.norm3 = Normalization(
            embed_dim, normalization, epsilon_alpha, learn_affine, track_stats, mbeta, n_groups, lr_k
        )

    def forward(
        self, h: torch.Tensor, e: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the layer.

        Args:
            h: Node features ``[B, N, E]``.
            e: Edge features ``[B, N, N, E]``.
            mask: ``[B, N, N]``, True = masked (absent) edge; used by the attention and the convolution.

        Returns:
            ``(h [B, N, E], e [B, N, N, E])``.
        """
        h = self.norm1(self.att(h, mask=mask))
        if mask is None:
            mask = torch.zeros(h.size(0), h.size(1), h.size(1), dtype=torch.bool, device=h.device)
        h_gcn, e_gcn = self.gated_gcn(h, e, mask)
        h = self.norm2(h + h_gcn)
        e = e + e_gcn
        h = self.norm3(self.ff(h))
        return h, e


__all__ = ["AttentionGatedConvolutionLayer"]
