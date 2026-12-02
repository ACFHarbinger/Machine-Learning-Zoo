"""Base class of the autoregressive encoders.

Adapted from WSmart-Route ``logic/src/models/common/autoregressive/encoder.py``.

Attributes:
    AutoregressiveEncoder: Maps a problem instance to embeddings once per forward pass.

Example:
    >>> class MyEncoder(AutoregressiveEncoder):
    ...     def forward(self, td, **kwargs):
    ...         return self.project(td["locs"])  # [B, N, embed_dim]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from tensordict import TensorDictBase
from torch import nn


class AutoregressiveEncoder(nn.Module, ABC):
    """Base class of the autoregressive encoders.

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
        """Embed the instance.

        Args:
            td: Reset state ``[B]``.
            kwargs: Encoder options.

        Returns:
            Embeddings (typically node embeddings ``[B, N, embed_dim]``) or a tuple of tensors.
        """


__all__ = ["AutoregressiveEncoder"]
