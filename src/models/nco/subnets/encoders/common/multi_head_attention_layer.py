"""Transformer encoder layer: attention and feed-forward sublayers, each with a connection and a norm.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/common/multi_head_attention_layer.py``.

Attributes:
    MultiHeadAttentionLayerBase: ``norm1(conn(MHA)) -> norm2(conn(FF))``.

Example:
    >>> layer = MultiHeadAttentionLayerBase(n_heads=8, embed_dim=128, feed_forward_hidden=512)
    >>> layer(torch.randn(2, 10, 128)).shape
    torch.Size([2, 10, 128])
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ...modules import (
    ActivationConfig,
    MultiHeadAttention,
    Normalization,
    NormalizationConfig,
    get_connection_module,
)
from .feed_forward_sublayer import EncoderFeedForwardSubLayer


class MultiHeadAttentionLayerBase(nn.Module):
    """Transformer encoder layer (post-norm).

    With a hyper connection the hidden state is ``[B, N, E, n]`` and the norms act on ``E``.

    Attributes:
        att: Connection-wrapped self-attention.
        norm1: Norm after attention.
        ff: Connection-wrapped feed-forward sublayer.
        norm2: Norm after the feed-forward sublayer.
    """

    def __init__(
        self,
        n_heads: int,
        embed_dim: int,
        feed_forward_hidden: int,
        norm_config: NormalizationConfig | None = None,
        activation_config: ActivationConfig | None = None,
        connection_type: str = "skip",
        expansion_rate: int = 4,
        **kwargs: Any,
    ) -> None:
        """Build the layer.

        Args:
            n_heads: Attention heads.
            embed_dim: Model dimension.
            feed_forward_hidden: Feed-forward hidden dimension.
            norm_config: Normalization (default batch norm).
            activation_config: Activation of the feed-forward sublayer.
            connection_type: ``"skip"``, ``"static_hyper"`` or ``"dynamic_hyper"``.
            expansion_rate: Hyper-connection streams.
            kwargs: Ignored.
        """
        super().__init__()
        self.norm_config = norm_config if norm_config is not None else NormalizationConfig()
        self.activation_config = activation_config if activation_config is not None else ActivationConfig()
        self.att = get_connection_module(
            MultiHeadAttention(n_heads=n_heads, input_dim=embed_dim, embed_dim=embed_dim),
            embed_dim,
            connection_type=connection_type,
            expansion_rate=expansion_rate,
        )
        self.norm1 = Normalization(embed_dim, norm_config=self.norm_config)
        self.ff = self._create_feed_forward(
            embed_dim, feed_forward_hidden, self.activation_config, connection_type, expansion_rate
        )
        self.norm2 = Normalization(embed_dim, norm_config=self.norm_config)

    def _create_feed_forward(
        self,
        embed_dim: int,
        feed_forward_hidden: int,
        activation_config: ActivationConfig,
        connection_type: str,
        expansion_rate: int,
    ) -> nn.Module:
        """Connection-wrapped feed-forward sublayer (override to change the sublayer).

        Args:
            embed_dim: Model dimension.
            feed_forward_hidden: Hidden dimension.
            activation_config: Activation.
            connection_type: Connection type.
            expansion_rate: Hyper-connection streams.

        Returns:
            The sublayer.
        """
        return get_connection_module(
            EncoderFeedForwardSubLayer(embed_dim, feed_forward_hidden, activation_config=activation_config),
            embed_dim,
            connection_type=connection_type,
            expansion_rate=expansion_rate,
        )

    def forward(self, h: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply the layer.

        Args:
            h: ``[B, N, E]`` (or ``[B, N, E, n]`` with hyper connections).
            mask: Attention mask (True = blocked).

        Returns:
            Same shape as ``h``.
        """
        h = self.att(h, mask=mask)
        h = self._apply_norm(h, self.norm1)
        h = self.ff(h)
        return self._apply_norm(h, self.norm2)

    @staticmethod
    def _apply_norm(h: torch.Tensor, norm_layer: nn.Module) -> torch.Tensor:
        """Normalize the feature dimension (moving it last for 4-D hyper states).

        Args:
            h: Hidden state.
            norm_layer: Norm.

        Returns:
            Normalized state.
        """
        if h.dim() == 4:
            return norm_layer(h.permute(0, 1, 3, 2).contiguous()).permute(0, 1, 3, 2)
        return norm_layer(h)


__all__ = ["MultiHeadAttentionLayerBase"]
