"""Component factory of the non-autoregressive (heatmap) models: DeepACO, GFACS, NAR-GNN.

Adapted from WSmart-Route ``logic/src/models/subnets/factories/nar.py``. The NAR-GNN encoder belongs to its model
package and is imported by name on first use (:data:`NAR_ENCODER_TARGET`); a missing package raises
:class:`~src.exceptions.ConfigurationError`.

Attributes:
    NAR_ENCODER_TARGET: ``"module:attr"`` of the NAR-GNN encoder.
    NARComponentFactory: Builds the NAR-GNN encoder; decoders by name (default ``"aco"``).

Example:
    >>> encoder = NARComponentFactory().create_encoder(embed_dim=64)
"""

from __future__ import annotations

from typing import Any

from torch import nn

from .base import NCO_PACKAGE, NeuralComponentFactory, build_component, import_target

NAR_ENCODER_TARGET = f"{NCO_PACKAGE}.nargnn:NARGNNEncoder"


class NARComponentFactory(NeuralComponentFactory):
    """Factory of the non-autoregressive models.

    Attributes:
        encoder_target: ``"module:attr"`` of the encoder class.
    """

    def __init__(self, encoder_target: str = NAR_ENCODER_TARGET) -> None:
        """Store the encoder target.

        Args:
            encoder_target: ``"module:attr"`` of the encoder class.
        """
        self.encoder_target = encoder_target

    def create_encoder(self, **kwargs: Any) -> nn.Module:
        """Create the NAR-GNN encoder.

        Args:
            kwargs: Encoder configuration.

        Returns:
            The encoder.
        """
        return build_component(import_target(self.encoder_target, what="NAR-GNN encoder"), kwargs)

    def create_decoder(self, decoder_type: str = "aco", **kwargs: Any) -> nn.Module:
        """Create a decoder by name.

        Args:
            decoder_type: Decoder name (default ``"aco"``).
            kwargs: Decoder configuration.

        Returns:
            The decoder.
        """
        return super().create_decoder(decoder_type, **kwargs)


__all__ = ["NAR_ENCODER_TARGET", "NARComponentFactory"]
