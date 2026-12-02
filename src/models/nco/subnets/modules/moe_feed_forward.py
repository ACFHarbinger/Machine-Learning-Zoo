"""Mixture-of-experts feed-forward sublayer.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/moe_feed_forward.py``: the position-wise feed-forward
sublayer of a transformer layer, replaced by a :class:`~src.models.nco.subnets.modules.moe_layer.MoE` whose experts
are full ``Linear -> activation -> Linear`` blocks.

Attributes:
    MoEFeedForward: Feed-forward sublayer with sparse expert routing.

Example:
    >>> ffn = MoEFeedForward(16, 32, "relu", None, 0.0, 0.0, 0, None)
    >>> ffn(torch.randn(2, 10, 16)).shape
    torch.Size([2, 10, 16])
"""

from __future__ import annotations

import torch
from torch import nn

from .activation import ActivationFunction
from .feed_forward import FeedForward
from .moe_layer import MoE


class MoEFeedForward(nn.Module):
    """Feed-forward sublayer whose ``num_experts`` experts are each a full FFN; ``k`` are used per node.

    Attributes:
        moe: The mixture-of-experts layer.
    """

    def __init__(
        self,
        embed_dim: int,
        feed_forward_hidden: int,
        activation: str,
        af_param: float | None,
        threshold: float | None,
        replacement_value: float | None,
        n_params: int | None,
        dist_range: tuple[float, float] | None,
        bias: bool = True,
        num_experts: int = 4,
        k: int = 2,
        noisy_gating: bool = True,
    ) -> None:
        """Build the sublayer.

        Args:
            embed_dim: Input and output dimension.
            feed_forward_hidden: Hidden width of each expert.
            activation: Activation name.
            af_param: Activation parameter.
            threshold: Activation clipping threshold.
            replacement_value: Activation clipping replacement value.
            n_params: Activation parameter count (PReLU).
            dist_range: Activation bounds (RReLU, Hardtanh).
            bias: Bias in the linear maps.
            num_experts: Number of experts.
            k: Experts per node.
            noisy_gating: Noisy gating in training.
        """
        super().__init__()
        experts = nn.ModuleList(
            [
                nn.Sequential(
                    FeedForward(embed_dim, feed_forward_hidden, bias=bias),
                    ActivationFunction(activation, af_param, threshold, replacement_value, n_params, dist_range),
                    FeedForward(feed_forward_hidden, embed_dim, bias=bias),
                )
                for _ in range(num_experts)
            ]
        )
        self.moe = MoE(
            input_size=embed_dim,
            output_size=embed_dim,
            experts=experts,
            num_experts=num_experts,
            k=k,
            noisy_gating=noisy_gating,
        )

    def forward(self, h: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply the experts.

        Args:
            h: ``[B, N, embed_dim]``.
            mask: Unused.

        Returns:
            ``[B, N, embed_dim]``.
        """
        return self.moe(h)


__all__ = ["MoEFeedForward"]
