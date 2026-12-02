"""Graph attention encoder: a stack of transformer encoder layers over the complete graph.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/gat/encoder.py``; the encoder of
"Attention, Learn to Solve Routing Problems!" (2019, arXiv:1803.08475).

Attributes:
    GraphAttentionEncoder: Stack of :class:`GATMultiHeadAttentionLayer` with skip or hyper connections.

Example:
    >>> enc = GraphAttentionEncoder(n_heads=8, embed_dim=128, n_layers=3)
    >>> enc(torch.randn(2, 10, 128)).shape
    torch.Size([2, 10, 128])
"""

from __future__ import annotations

from typing import Any

from torch import nn

from ...modules import ActivationConfig, NormalizationConfig
from ..common import TransformerEncoderBase
from .gat_multi_head_attention_layer import GATMultiHeadAttentionLayer


class GraphAttentionEncoder(TransformerEncoderBase):
    """Graph attention encoder.

    ``forward(x, edges=None, mask=None)``: ``x`` ``[B, N, E]``; ``mask`` is an attention mask (True = blocked);
    ``edges`` are ignored by the layers.

    Attributes:
        n_sublayers: Unused (API compatibility).
        agg: Unused (API compatibility).
    """

    def __init__(
        self,
        n_heads: int,
        embed_dim: int,
        n_layers: int,
        n_sublayers: int | None = None,
        feed_forward_hidden: int = 512,
        norm_config: NormalizationConfig | None = None,
        normalization: str | None = None,
        activation_config: ActivationConfig | None = None,
        dropout_rate: float = 0.1,
        agg: Any = None,
        connection_type: str = "skip",
        expansion_rate: int = 4,
        **kwargs: Any,
    ) -> None:
        """Build the encoder.

        Args:
            n_heads: Attention heads.
            embed_dim: Model dimension.
            n_layers: Number of layers.
            n_sublayers: Unused.
            feed_forward_hidden: Feed-forward hidden dimension.
            norm_config: Normalization configuration.
            normalization: Normalization name, used when ``norm_config`` is None.
            activation_config: Activation configuration.
            dropout_rate: Output dropout.
            agg: Unused.
            connection_type: ``"skip"``, ``"static_hyper"`` or ``"dynamic_hyper"``.
            expansion_rate: Hyper-connection streams.
            kwargs: Stored by the base class.
        """
        if norm_config is None and normalization is not None:
            norm_config = NormalizationConfig(norm_type=normalization)
        super().__init__(
            n_heads=n_heads,
            embed_dim=embed_dim,
            n_layers=n_layers,
            feed_forward_hidden=feed_forward_hidden,
            norm_config=norm_config,
            activation_config=activation_config,
            dropout_rate=dropout_rate,
            connection_type=connection_type,
            expansion_rate=expansion_rate,
            **kwargs,
        )
        self.n_sublayers = n_sublayers
        self.agg = agg

    def _create_layer(self, layer_idx: int) -> nn.Module:
        """Build one attention layer.

        Args:
            layer_idx: Layer index.

        Returns:
            The layer.
        """
        return GATMultiHeadAttentionLayer(
            n_heads=self.n_heads,
            embed_dim=self.embed_dim,
            feed_forward_hidden=self.feed_forward_hidden,
            norm_config=self.norm_config,
            activation_config=self.activation_config,
            connection_type=self.conn_type,
            expansion_rate=self.expansion_rate,
        )


__all__ = ["GraphAttentionEncoder"]
