"""Component factory of the graph attention convolution encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/factories/gac.py``. The encoder keywords pass through
:func:`~src.models.nco.subnets.factories.base.build_component` (see its module for the differences from upstream).

Attributes:
    GACComponentFactory: Builds :class:`GraphAttConvEncoder`; decoders by name.

Example:
    >>> encoder = GACComponentFactory().create_encoder(n_heads=2, embed_dim=16, n_layers=1)
"""

from __future__ import annotations

from typing import Any

from torch import nn

from ..encoders.gac import GraphAttConvEncoder
from .base import NeuralComponentFactory, build_component


class GACComponentFactory(NeuralComponentFactory):
    """Factory of the graph attention convolution encoder."""

    def create_encoder(self, **kwargs: Any) -> nn.Module:
        """Create the encoder.

        Args:
            kwargs: Configuration passed to :class:`GraphAttConvEncoder`.

        Returns:
            The encoder.
        """
        return build_component(GraphAttConvEncoder, kwargs)

    def create_decoder(self, decoder_type: str = "attention", **kwargs: Any) -> nn.Module:
        """Create a decoder by name.

        Args:
            decoder_type: Decoder name (default ``"attention"``).
            kwargs: Decoder configuration.

        Returns:
            The decoder.
        """
        return super().create_decoder(decoder_type, **kwargs)


__all__ = ["GACComponentFactory"]
