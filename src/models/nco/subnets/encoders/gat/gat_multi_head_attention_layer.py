"""Multi-head attention layer of the graph attention encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/gat/gat_multi_head_attention_layer.py``.

Difference from upstream: ``forward`` accepts (and ignores) ``edges=``. Upstream's encoder base passes
``edges=`` to every layer when edges are given, which the upstream layer did not accept (``TypeError``); the graph
attention encoder attends over the complete graph, so the edges carry no information for it.

Attributes:
    GATMultiHeadAttentionLayer: ``norm1(conn(MHA)) -> norm2(conn(FF))``.

Example:
    >>> layer = GATMultiHeadAttentionLayer(n_heads=8, embed_dim=128, feed_forward_hidden=512)
    >>> layer(torch.randn(2, 10, 128)).shape
    torch.Size([2, 10, 128])
"""

from __future__ import annotations

from typing import Any

import torch

from ...modules import ActivationConfig, NormalizationConfig
from ..common import MultiHeadAttentionLayerBase


class GATMultiHeadAttentionLayer(MultiHeadAttentionLayerBase):
    """Single layer of the graph attention encoder (the shared transformer encoder layer)."""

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
        super().__init__(
            n_heads=n_heads,
            embed_dim=embed_dim,
            feed_forward_hidden=feed_forward_hidden,
            norm_config=norm_config,
            activation_config=activation_config,
            connection_type=connection_type,
            expansion_rate=expansion_rate,
            **kwargs,
        )

    def forward(
        self, h: torch.Tensor, mask: torch.Tensor | None = None, edges: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Apply the layer.

        Args:
            h: ``[B, N, E]`` (or ``[B, N, E, n]`` with hyper connections).
            mask: Attention mask (True = blocked).
            edges: Ignored (complete-graph attention).

        Returns:
            Same shape as ``h``.
        """
        return super().forward(h, mask=mask)


__all__ = ["GATMultiHeadAttentionLayer"]
