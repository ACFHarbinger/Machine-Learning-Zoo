"""Component factory of the multi-decoder attention model (MDAM) encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/factories/mdam.py``. The encoder belongs to the MDAM model
package and is imported by name on first use (:data:`MDAM_ENCODER_TARGET`); a missing package raises
:class:`~src.exceptions.ConfigurationError`.

Attributes:
    MDAM_ENCODER_TARGET: ``"module:attr"`` of the MDAM encoder.
    MDAMComponentFactory: Builds the MDAM encoder; decoders by name (default ``"mdam"``).

Example:
    >>> encoder = MDAMComponentFactory().create_encoder(embed_dim=128)
"""

from __future__ import annotations

from typing import Any

from torch import nn

from .base import NCO_PACKAGE, NeuralComponentFactory, build_component, import_target

MDAM_ENCODER_TARGET = f"{NCO_PACKAGE}.mdam:MDAMGraphAttentionEncoder"


class MDAMComponentFactory(NeuralComponentFactory):
    """Factory of the MDAM models.

    Attributes:
        encoder_target: ``"module:attr"`` of the encoder class.
    """

    def __init__(self, encoder_target: str = MDAM_ENCODER_TARGET) -> None:
        """Store the encoder target.

        Args:
            encoder_target: ``"module:attr"`` of the encoder class.
        """
        self.encoder_target = encoder_target

    def create_encoder(self, **kwargs: Any) -> nn.Module:
        """Create the MDAM encoder.

        Args:
            kwargs: Encoder configuration.

        Returns:
            The encoder.
        """
        return build_component(import_target(self.encoder_target, what="MDAM encoder"), kwargs)

    def create_decoder(self, decoder_type: str = "mdam", **kwargs: Any) -> nn.Module:
        """Create a decoder by name.

        Args:
            decoder_type: Decoder name (default ``"mdam"``).
            kwargs: Decoder configuration.

        Returns:
            The decoder.
        """
        return super().create_decoder(decoder_type, **kwargs)


__all__ = ["MDAM_ENCODER_TARGET", "MDAMComponentFactory"]
