"""Positional embeddings of solution sequences (used by improvement models).

Adapted from WSmart-Route ``logic/src/models/subnets/embeddings/positional``.

Attributes:
    AbsolutePositionalEmbedding: Sinusoidal absolute positions.
    CyclicPositionalEmbedding: Learned projection of ``(cos, sin)(2 pi position)``, mean-centred per sequence.
    pos_init_embedding: Build by name (``"APE"`` / ``"CPE"``).

Example:
    >>> AbsolutePositionalEmbedding(64)(torch.zeros(2, 10, 64)).shape
    torch.Size([2, 10, 64])
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from .....exceptions import ConfigurationError
from .registry import POSITIONAL_EMBEDDING_REGISTRY, register_embedding


@register_embedding(POSITIONAL_EMBEDDING_REGISTRY, "ape")
class AbsolutePositionalEmbedding(nn.Module):
    """Sinusoidal absolute positional embedding.

    Attributes:
        embed_dim: Embedding dimension (even).
        pe: Table ``[1, max_len, embed_dim]``.
    """

    pe: torch.Tensor

    def __init__(self, embed_dim: int, max_len: int = 5000) -> None:
        """Build the table.

        Args:
            embed_dim: Embedding dimension.
            max_len: Longest sequence.
        """
        super().__init__()
        self.embed_dim = embed_dim
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the positions.

        Args:
            x: ``[B, L, E]``.

        Returns:
            ``[B, L, E]``.
        """
        return x + self.pe[:, : x.size(1)]


@register_embedding(POSITIONAL_EMBEDDING_REGISTRY, "cpe")
class CyclicPositionalEmbedding(nn.Module):
    """Cyclic positional embedding.

    Attributes:
        embed_dim: Embedding dimension.
        mean_pooling: Subtract the per-sequence mean.
        linear: ``Linear(2 -> embed_dim)``.
    """

    def __init__(self, embed_dim: int, mean_pooling: bool = True) -> None:
        """Build the projection.

        Args:
            embed_dim: Embedding dimension.
            mean_pooling: Mean-centre per sequence.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.mean_pooling = mean_pooling
        self.linear = nn.Linear(2, embed_dim)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Add the cyclic positions.

        Args:
            x: ``[B, L, E]``.
            positions: Fractional positions ``[B, L]`` (e.g. ``rank / L``).

        Returns:
            ``[B, L, E]``.
        """
        angles = 2 * math.pi * positions
        pe = self.linear(torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1))
        if self.mean_pooling:
            pe = pe - pe.mean(dim=1, keepdim=True)
        return x + pe


def pos_init_embedding(pos_name: str, embed_dim: int, **kwargs: Any) -> nn.Module:
    """Build a positional embedding by name.

    Args:
        pos_name: ``"APE"`` or ``"CPE"`` (case-insensitive).
        embed_dim: Embedding dimension.
        kwargs: Constructor arguments.

    Returns:
        The module.

    Raises:
        ConfigurationError: For an unknown name.
    """
    key = pos_name.lower()
    if key not in POSITIONAL_EMBEDDING_REGISTRY:
        raise ConfigurationError(f"Unknown positional embedding type: {pos_name}")
    return POSITIONAL_EMBEDDING_REGISTRY[key](embed_dim, **kwargs)


__all__ = ["AbsolutePositionalEmbedding", "CyclicPositionalEmbedding", "pos_init_embedding"]
