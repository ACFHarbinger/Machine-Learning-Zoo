"""Base class of the transformer encoders.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/common/encoder_base.py``, plus
:class:`MultiHeadAttentionEncoder`, the plain stack of :class:`MultiHeadAttentionLayerBase` used as the default
critic backbone (upstream used the attention model's graph attention encoder, which is model-specific).

Attributes:
    TransformerEncoderBase: Layer stack with hyper-connection stream handling and output dropout.
    MultiHeadAttentionEncoder: Concrete stack of attention layers.

Example:
    >>> enc = MultiHeadAttentionEncoder(n_heads=8, embed_dim=128, n_layers=3)
    >>> enc(torch.randn(2, 10, 128)).shape
    torch.Size([2, 10, 128])
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import nn

from ......exceptions import ConfigurationError
from ...modules import ActivationConfig, NormalizationConfig
from .multi_head_attention_layer import MultiHeadAttentionLayerBase


class TransformerEncoderBase(nn.Module, ABC):
    """Stack of encoder layers.

    With a hyper connection (``"static_hyper"`` / ``"dynamic_hyper"``) the input is expanded to
    ``expansion_rate`` streams before the layers and averaged after them.

    Attributes:
        n_heads: Attention heads.
        embed_dim: Model dimension.
        n_layers: Number of layers.
        feed_forward_hidden: Feed-forward hidden dimension.
        dropout_rate: Output dropout.
        conn_type: Connection type.
        expansion_rate: Hyper-connection streams.
        norm_config: Normalization configuration.
        activation_config: Activation configuration.
        layers: The layers.
        dropout: Output dropout module.
    """

    def __init__(
        self,
        n_heads: int,
        embed_dim: int,
        n_layers: int,
        feed_forward_hidden: int = 512,
        norm_config: NormalizationConfig | None = None,
        activation_config: ActivationConfig | None = None,
        dropout_rate: float = 0.1,
        connection_type: str = "skip",
        expansion_rate: int = 4,
        **kwargs: Any,
    ) -> None:
        """Build the stack.

        Args:
            n_heads: Attention heads.
            embed_dim: Model dimension (divisible by ``n_heads``).
            n_layers: Number of layers.
            feed_forward_hidden: Feed-forward hidden dimension.
            norm_config: Normalization.
            activation_config: Activation.
            dropout_rate: Output dropout.
            connection_type: Connection type.
            expansion_rate: Hyper-connection streams.
            kwargs: Stored in :attr:`kwargs` for subclasses.

        Raises:
            ConfigurationError: If ``embed_dim`` is not divisible by ``n_heads``.
        """
        super().__init__()
        self.n_heads = n_heads
        self.embed_dim = embed_dim
        self.n_layers = n_layers
        self.feed_forward_hidden = feed_forward_hidden
        self.dropout_rate = dropout_rate
        self.conn_type = connection_type
        self.expansion_rate = expansion_rate
        self.kwargs = kwargs
        self.norm_config = norm_config if norm_config is not None else NormalizationConfig()
        self.activation_config = activation_config if activation_config is not None else ActivationConfig()
        if n_heads > 0 and embed_dim % n_heads != 0:
            raise ConfigurationError(f"embed_dim ({embed_dim}) must be divisible by n_heads ({n_heads})")
        self.layers = nn.ModuleList([self._create_layer(idx) for idx in range(n_layers)])
        self.dropout = nn.Dropout(dropout_rate)

    @abstractmethod
    def _create_layer(self, layer_idx: int) -> nn.Module:
        """Build layer ``layer_idx``.

        Args:
            layer_idx: Layer index.

        Returns:
            The layer.
        """

    def forward(
        self, x: torch.Tensor, edges: torch.Tensor | None = None, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encode.

        Args:
            x: ``[B, N, E]``.
            edges: Optional edge input passed to every layer as ``edges=``.
            mask: Optional attention mask passed as ``mask=`` (when ``edges`` is None).

        Returns:
            ``[B, N, E]``.
        """
        hyper = "hyper" in self.conn_type
        curr = x.unsqueeze(-1).repeat(1, 1, 1, self.expansion_rate) if hyper else x
        for layer in self.layers:
            if edges is not None:
                curr = layer(curr, edges=edges)
            elif mask is not None:
                curr = layer(curr, mask=mask)
            else:
                curr = layer(curr)
        if hyper:
            curr = curr.mean(dim=-1)
        return self.dropout(curr)


class MultiHeadAttentionEncoder(TransformerEncoderBase):
    """Stack of :class:`MultiHeadAttentionLayerBase` (``edges`` are not used)."""

    def _create_layer(self, layer_idx: int) -> nn.Module:
        """Build an attention layer.

        Args:
            layer_idx: Layer index.

        Returns:
            The layer.
        """
        return MultiHeadAttentionLayerBase(
            self.n_heads,
            self.embed_dim,
            self.feed_forward_hidden,
            norm_config=self.norm_config,
            activation_config=self.activation_config,
            connection_type=self.conn_type,
            expansion_rate=self.expansion_rate,
        )

    def forward(
        self, x: torch.Tensor, edges: torch.Tensor | None = None, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encode (``edges`` ignored).

        Args:
            x: ``[B, N, E]``.
            edges: Ignored.
            mask: Attention mask (True = blocked).

        Returns:
            ``[B, N, E]``.
        """
        return super().forward(x, None, mask)


__all__ = ["MultiHeadAttentionEncoder", "TransformerEncoderBase"]
