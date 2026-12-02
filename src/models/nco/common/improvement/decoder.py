"""Base class of the improvement decoders (move selection).

Adapted from WSmart-Route ``logic/src/models/common/improvement/decoder.py``.

Attributes:
    ImprovementDecoder: Chooses the next refinement move (swap, re-insertion, k-opt, ...).

Example:
    >>> class SwapDecoder(ImprovementDecoder):
    ...     def forward(self, td, embeddings, env, strategy="greedy", **kwargs):
    ...         return log_p, move  # [B], [B, ...]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from tensordict import TensorDictBase
from torch import nn


class ImprovementDecoder(nn.Module, ABC):
    """Base class of the improvement decoders.

    Attributes:
        embed_dim: Embedding dimension.
    """

    def __init__(self, embed_dim: int = 128, **kwargs: Any) -> None:
        """Initialise the decoder.

        Args:
            embed_dim: Embedding dimension.
            kwargs: Ignored.
        """
        super().__init__()
        self.embed_dim = embed_dim

    @property
    def device(self) -> torch.device:
        """Device of the parameters (CPU for a parameter-free decoder).

        Returns:
            The device.
        """
        param = next(self.parameters(), None)
        return param.device if param is not None else torch.device("cpu")

    @abstractmethod
    def forward(
        self, td: TensorDictBase, embeddings: torch.Tensor | tuple[torch.Tensor, ...], env: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Choose the next move.

        Args:
            td: Improvement state ``[B]``.
            embeddings: Encoder output.
            env: Improvement environment.
            kwargs: Decoding options (``strategy``, ...).

        Returns:
            ``(log_p [B], move [B, ...])``.
        """


__all__ = ["ImprovementDecoder"]
