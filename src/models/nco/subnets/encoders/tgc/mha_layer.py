"""Attention layer of the transformer graph convolution (TGC) encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/tgc/mha_layer.py``.

Attributes:
    TGCMultiHeadAttentionLayer: ``norm2(h + FF(norm1(h + MHA(h, mask))))``.

Example:
    >>> layer = TGCMultiHeadAttentionLayer(2, 16, 32, "layer", 1e-5, True, False, 0.1, 1.0, 1, "gelu",
    ...                                    1.0, 6.0, 6.0, 3, [0.125, 1 / 3])
    >>> layer(torch.randn(2, 5, 16)).shape
    torch.Size([2, 5, 16])
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from ...modules import MultiHeadAttention, Normalization, SkipConnection
from .ff_sublayer import TGCFeedForwardSubLayer


class TGCMultiHeadAttentionLayer(nn.Module):
    """Residual attention and feed-forward sublayers, each followed by a norm.

    Attributes:
        att: Residual multi-head self-attention.
        norm1: Norm after attention.
        ff: Residual feed-forward sublayer.
        norm2: Norm after the feed-forward sublayer.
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
    ) -> None:
        """Build the layer.

        Args:
            n_heads: Attention heads.
            embed_dim: Model dimension.
            feed_forward_hidden: Feed-forward hidden dimension.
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
        self.ff = SkipConnection(
            TGCFeedForwardSubLayer(
                embed_dim,
                feed_forward_hidden,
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

    def forward(self, h: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply the layer.

        Args:
            h: ``[B, N, E]``.
            mask: Attention mask ``[B, N, N]`` (True = blocked).

        Returns:
            ``[B, N, E]``.
        """
        h = self.norm1(self.att(h, mask=mask))
        return self.norm2(self.ff(h))


__all__ = ["TGCMultiHeadAttentionLayer"]
