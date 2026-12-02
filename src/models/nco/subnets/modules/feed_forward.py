"""Single linear layer with uniform initialisation.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/feed_forward.py``.

Attributes:
    FeedForward: ``nn.Linear`` with ``+-1/sqrt(fan)`` uniform initialisation and a ``(input, mask)`` signature.

Example:
    >>> FeedForward(128, 512)(torch.randn(2, 10, 128)).shape
    torch.Size([2, 10, 512])
"""

from __future__ import annotations

import math

import torch
from torch import nn


class FeedForward(nn.Module):
    """Linear layer.

    Attributes:
        input_dim: Input dimension.
        output_dim: Output dimension.
        linear: The linear map.
    """

    def __init__(self, input_dim: int, output_dim: int, bias: bool = True) -> None:
        """Build the layer.

        Args:
            input_dim: Input dimension.
            output_dim: Output dimension.
            bias: Learn a bias.
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.linear = nn.Linear(input_dim, output_dim, bias=bias)
        self.init_parameters()

    def init_parameters(self) -> None:
        """Uniform ``+-1/sqrt(fan)`` initialisation."""
        for param in self.parameters():
            if param.dim() > 0:
                stdv = 1.0 / math.sqrt(param.size(-1))
                param.data.uniform_(-stdv, stdv)

    def forward(self, input: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply the linear map.

        Args:
            input: ``[..., input_dim]``.
            mask: Unused.

        Returns:
            ``[..., output_dim]``.
        """
        return self.linear(input)


__all__ = ["FeedForward"]
