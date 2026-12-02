"""Base class of the non-autoregressive (heatmap) encoders.

Adapted from WSmart-Route ``logic/src/models/common/non_autoregressive/encoder.py``.

Attributes:
    NonAutoregressiveEncoder: Predicts a heatmap for an instance in one forward pass.

Example:
    >>> class DistanceHeatmap(NonAutoregressiveEncoder):
    ...     def forward(self, td, **kwargs):
    ...         return -torch.cdist(td["locs"], td["locs"])  # [B, N, N]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from tensordict import TensorDictBase
from torch import nn


class NonAutoregressiveEncoder(nn.Module, ABC):
    """Base class of the heatmap encoders.

    Attributes:
        embed_dim: Latent dimension.
    """

    def __init__(self, embed_dim: int = 128, **kwargs: Any) -> None:
        """Initialise the encoder.

        Args:
            embed_dim: Latent dimension.
            kwargs: Ignored.
        """
        super().__init__()
        self.embed_dim = embed_dim

    @abstractmethod
    def forward(self, td: TensorDictBase, **kwargs: Any) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Heatmap logits of the instance.

        Args:
            td: Reset state ``[B]``.
            kwargs: Encoder options.

        Returns:
            Heatmap ``[B, N, N]`` (edge models) or ``[B, N]`` (node models), or a tuple whose first element is
            the heatmap.
        """


__all__ = ["NonAutoregressiveEncoder"]
