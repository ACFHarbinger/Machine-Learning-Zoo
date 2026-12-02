"""Component factory of the MLP encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/factories/mlp.py``. The encoder keywords pass through
:func:`~src.models.nco.subnets.factories.base.build_component` (see its module for the differences from upstream).

Attributes:
    MLPComponentFactory: Builds :class:`MLPEncoder`; decoders by name.

Example:
    >>> encoder = MLPComponentFactory().create_encoder(n_layers=1, feed_forward_hidden=16)
"""

from __future__ import annotations

from typing import Any

from torch import nn

from ..encoders.mlp import MLPEncoder
from .base import NeuralComponentFactory, build_component


class MLPComponentFactory(NeuralComponentFactory):
    """Factory of the MLP encoder."""

    def create_encoder(self, **kwargs: Any) -> nn.Module:
        """Create the encoder.

        Args:
            kwargs: Configuration passed to :class:`MLPEncoder`.

        Returns:
            The encoder.
        """
        return build_component(MLPEncoder, kwargs)

    def create_decoder(self, decoder_type: str = "attention", **kwargs: Any) -> nn.Module:
        """Create a decoder by name.

        Args:
            decoder_type: Decoder name (default ``"attention"``).
            kwargs: Decoder configuration.

        Returns:
            The decoder.
        """
        return super().create_decoder(decoder_type, **kwargs)


__all__ = ["MLPComponentFactory"]
