"""Attention + graph convolution layer of the graph attention convolution (GAC) encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/gac/attention_convolution_layer.py``.

Attributes:
    AttentionConvolutionLayer: ``norm2(h + FFConv(norm1(h + MHA(h)), adj))``.

Example:
    >>> layer = AttentionConvolutionLayer(2, 16, 32, "sum", "layer", 1e-5, True, False, 0.1, 1.0, 1, "gelu",
    ...                                   1.0, 6.0, 6.0, 3, [0.125, 1 / 3])
    >>> layer(torch.randn(2, 5, 16), edges=torch.ones(2, 5, 5)).shape
    torch.Size([2, 5, 16])
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from ......exceptions import ConfigurationError
from ...modules import MultiHeadAttention, Normalization, SkipConnection
from .ff_conv_sublayer import FFConvSubLayer


class AttentionConvolutionLayer(nn.Module):
    """Self-attention sublayer, then a graph convolution sublayer, each residual and normalized.

    Attributes:
        att: Residual multi-head self-attention.
        norm1: Norm after attention.
        ff_conv: Residual graph convolution sublayer.
        norm2: Norm after the convolution.
    """

    def __init__(
        self,
        n_heads: int,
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
            n_heads: Attention heads.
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
        self.att = SkipConnection(MultiHeadAttention(n_heads, input_dim=embed_dim, embed_dim=embed_dim))
        self.norm1 = Normalization(
            embed_dim, normalization, epsilon_alpha, learn_affine, track_stats, mbeta, n_groups, lr_k
        )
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
        self.norm2 = Normalization(
            embed_dim, normalization, epsilon_alpha, learn_affine, track_stats, mbeta, n_groups, lr_k
        )

    def forward(
        self, h: torch.Tensor, edges: torch.Tensor | None = None, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Apply the layer.

        Args:
            h: ``[B, N, E]``.
            edges: Adjacency of the convolution (True/1 = edge).
            mask: Attention mask (True = blocked). Without ``edges`` it is also the convolution's adjacency, as
                upstream.

        Returns:
            ``[B, N, E]``.

        Raises:
            ConfigurationError: Without ``edges`` and ``mask`` (the convolution needs an adjacency).
        """
        h = self.att(h, mask=mask)
        h = self.norm1(h)
        adj = edges if edges is not None else mask
        if adj is None:
            raise ConfigurationError("AttentionConvolutionLayer needs edges (an adjacency) for its graph convolution")
        h = self.ff_conv(h, mask=adj)
        return self.norm2(h)


__all__ = ["AttentionConvolutionLayer"]
