"""Base class of the improvement encoders (instance + current solution).

Adapted from WSmart-Route ``logic/src/models/common/improvement/encoder.py``.

Attributes:
    ImprovementEncoder: Embeds the search state of an improvement policy.

Example:
    >>> class TourEncoder(ImprovementEncoder):
    ...     def forward(self, td, **kwargs):
    ...         return self.project(td["locs"])  # [B, N, embed_dim]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from tensordict import TensorDictBase
from torch import nn


class ImprovementEncoder(nn.Module, ABC):
    """Base class of the improvement encoders.

    Attributes:
        embed_dim: Embedding dimension.
    """

    def __init__(self, embed_dim: int = 128, **kwargs: Any) -> None:
        """Initialise the encoder.

        Args:
            embed_dim: Embedding dimension.
            kwargs: Ignored.
        """
        super().__init__()
        self.embed_dim = embed_dim

    @abstractmethod
    def forward(self, td: TensorDictBase, **kwargs: Any) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Embed the instance and its current solution (``td["solution"]``).

        Args:
            td: Improvement state ``[B]``.
            kwargs: Encoder options.

        Returns:
            Embeddings, a tensor or a tuple of tensors.
        """


__all__ = ["ImprovementEncoder"]
