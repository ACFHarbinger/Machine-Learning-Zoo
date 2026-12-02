"""Component factory of the graph attention encoder (the attention model's encoder).

Adapted from WSmart-Route ``logic/src/models/subnets/factories/attention.py``. The encoder keywords pass through
:func:`~src.models.nco.subnets.factories.base.build_component` (see its module for the differences from upstream).

Attributes:
    AttentionComponentFactory: Builds :class:`GraphAttentionEncoder`; decoders by name.

Example:
    >>> encoder = AttentionComponentFactory().create_encoder(n_heads=2, embed_dim=16, n_layers=1)
"""

from __future__ import annotations

from typing import Any

from torch import nn

from ..encoders.gat import GraphAttentionEncoder
from .base import NeuralComponentFactory, build_component


class AttentionComponentFactory(NeuralComponentFactory):
    """Factory of the graph attention encoder (the attention model's encoder)."""

    def create_encoder(self, **kwargs: Any) -> nn.Module:
        """Create the encoder.

        Args:
            kwargs: Configuration passed to :class:`GraphAttentionEncoder`.

        Returns:
            The encoder.
        """
        return build_component(GraphAttentionEncoder, kwargs)

    def create_decoder(self, decoder_type: str = "attention", **kwargs: Any) -> nn.Module:
        """Create a decoder by name.

        Args:
            decoder_type: Decoder name (default ``"attention"``).
            kwargs: Decoder configuration.

        Returns:
            The decoder.
        """
        return super().create_decoder(decoder_type, **kwargs)


__all__ = ["AttentionComponentFactory"]
