"""Component factory of the mixture-of-experts graph attention encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/factories/moe.py``. The encoder belongs to the MoE unit
(``subnets/encoders/moe``) and is imported by name on first use (:data:`MOE_ENCODER_TARGET`); a missing package raises
:class:`~src.exceptions.ConfigurationError`.

Attributes:
    MOE_ENCODER_TARGET: ``"module:attr"`` of the MoE encoder.
    MoEComponentFactory: Injects the expert settings into the encoder keywords.

Example:
    >>> factory = MoEComponentFactory(num_experts=8, k=2)
    >>> encoder = factory.create_encoder(n_heads=8, embed_dim=128, n_layers=3)
"""

from __future__ import annotations

from typing import Any

from torch import nn

from .base import NCO_PACKAGE, NeuralComponentFactory, build_component, import_target

MOE_ENCODER_TARGET = f"{NCO_PACKAGE}.subnets.encoders.moe:MoEGraphAttentionEncoder"


class MoEComponentFactory(NeuralComponentFactory):
    """Factory of the mixture-of-experts models.

    Attributes:
        num_experts: Experts in the mixture.
        k: Experts selected per token.
        noisy_gating: Noisy top-k gating.
        encoder_target: ``"module:attr"`` of the encoder class.
    """

    def __init__(
        self, num_experts: int = 4, k: int = 2, noisy_gating: bool = True, encoder_target: str = MOE_ENCODER_TARGET
    ) -> None:
        """Store the expert settings.

        Args:
            num_experts: Experts in the mixture.
            k: Experts selected per token.
            noisy_gating: Noisy top-k gating.
            encoder_target: ``"module:attr"`` of the encoder class.
        """
        self.num_experts = num_experts
        self.k = k
        self.noisy_gating = noisy_gating
        self.encoder_target = encoder_target

    def create_encoder(self, **kwargs: Any) -> nn.Module:
        """Create the MoE encoder (the expert settings override ``kwargs``).

        Args:
            kwargs: Encoder configuration.

        Returns:
            The encoder.
        """
        kwargs["num_experts"] = self.num_experts
        kwargs["k"] = self.k
        kwargs["noisy_gating"] = self.noisy_gating
        return build_component(import_target(self.encoder_target, what="MoE encoder"), kwargs)


__all__ = ["MOE_ENCODER_TARGET", "MoEComponentFactory"]
