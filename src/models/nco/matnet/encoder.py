"""MatNet encoder: matrix-statistics init embedding and a stack of mixed-score attention layers.

Adapted from WSmart-Route ``logic/src/models/subnets/embeddings/matnet.py`` (``MatNetInitEmbedding``),
``logic/src/models/subnets/encoders/matnet/matnet_encoder_layer.py`` (``MatNetEncoderLayer``) and
``encoders/matnet/encoder.py`` (``MatNetEncoder``). Paper: "Matrix Encoding Networks for Neural Combinatorial
Optimization" (2021, arXiv:2106.11113).

Interface change: upstream's policy held the init embedding and called ``encoder(row, col, matrix)``; here
:class:`MatNetEncoder` is an :class:`~src.models.nco.common.autoregressive.encoder.AutoregressiveEncoder` that
reads the matrix from the state (``cost_matrix``, or ``dist``), embeds its row and column statistics and runs the
layers, returning ``(row_embeddings, col_embeddings)``. The init embedding follows upstream (a linear map of the
mean and minimum of each row / column) rather than the paper's one-hot column initialisation.

Attributes:
    MatNetInitEmbedding: Row / column statistics projection.
    MatNetEncoderLayer: Mixed-score attention + feed-forward, each with a residual and a norm.
    MatNetEncoder: Init embedding + layers.
    get_matrix: Read the cost matrix of a state.

Example:
    >>> enc = MatNetEncoder(num_layers=2, embed_dim=32, n_heads=4)
    >>> rows, cols = enc(env.reset(instances))
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ....exceptions import ConfigurationError
from ..common.autoregressive.encoder import AutoregressiveEncoder
from ..subnets.modules import Normalization
from .attention import MixedScoreMHA


def get_matrix(td: TensorDictBase) -> torch.Tensor:
    """The cost matrix of a state (``dist`` or ``cost_matrix``, as upstream).

    Args:
        td: Instance or state.

    Returns:
        ``[B, R, C]``.

    Raises:
        ConfigurationError: Without a matrix.
    """
    matrix = td.get("dist", None)
    if matrix is None:
        matrix = td.get("cost_matrix", None)
    if matrix is None:
        raise ConfigurationError("MatNet requires a cost matrix in 'dist' or 'cost_matrix'")
    matrix = cast(torch.Tensor, matrix)
    return matrix.unsqueeze(0) if matrix.dim() == 2 else matrix


class MatNetInitEmbedding(nn.Module):
    """Row and column embeddings from the mean and minimum of each row / column.

    Attributes:
        row_stats_proj: ``Linear(2 -> E)`` for rows.
        col_stats_proj: ``Linear(2 -> E)`` for columns.
    """

    def __init__(self, embed_dim: int, normalization: str = "instance") -> None:
        """Build the projections.

        Args:
            embed_dim: Embedding dimension.
            normalization: Unused (kept from the upstream signature).
        """
        super().__init__()
        self.row_stats_proj = nn.Linear(2, embed_dim)
        self.col_stats_proj = nn.Linear(2, embed_dim)

    def forward(self, matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed the statistics.

        Args:
            matrix: ``[B, R, C]``.

        Returns:
            ``(rows [B, R, E], columns [B, C, E])``.
        """
        row_stats = torch.cat([matrix.mean(dim=2, keepdim=True), matrix.min(dim=2, keepdim=True).values], dim=2)
        col_mean = matrix.mean(dim=1, keepdim=True).transpose(1, 2)
        col_min = matrix.min(dim=1, keepdim=True).values.transpose(1, 2)
        col_stats = torch.cat([col_mean, col_min], dim=2)
        return self.row_stats_proj(row_stats), self.col_stats_proj(col_stats)


class MatNetEncoderLayer(nn.Module):
    """``norm1(MHA + residual) -> norm2(FF + residual)`` for rows and columns separately.

    Attributes:
        mha: Mixed-score attention.
        row_norm1, col_norm1, row_norm2, col_norm2: Norms.
        row_ff, col_ff: Feed-forward sublayers (Linear, ReLU, Linear).
    """

    def __init__(
        self, embed_dim: int, n_heads: int, feed_forward_hidden: int = 512, normalization: str = "instance"
    ) -> None:
        """Build the layer.

        Args:
            embed_dim: Embedding dimension.
            n_heads: Attention heads.
            feed_forward_hidden: Feed-forward hidden dimension.
            normalization: ``"instance"``, ``"batch"`` or ``"layer"``.
        """
        super().__init__()
        self.mha = MixedScoreMHA(n_heads, embed_dim)
        self.row_norm1 = Normalization(embed_dim, normalization)
        self.col_norm1 = Normalization(embed_dim, normalization)
        self.row_ff = nn.Sequential(
            nn.Linear(embed_dim, feed_forward_hidden), nn.ReLU(), nn.Linear(feed_forward_hidden, embed_dim)
        )
        self.col_ff = nn.Sequential(
            nn.Linear(embed_dim, feed_forward_hidden), nn.ReLU(), nn.Linear(feed_forward_hidden, embed_dim)
        )
        self.row_norm2 = Normalization(embed_dim, normalization)
        self.col_norm2 = Normalization(embed_dim, normalization)

    def forward(
        self,
        row_emb: torch.Tensor,
        col_emb: torch.Tensor,
        matrix: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the layer.

        Args:
            row_emb: ``[B, R, E]``.
            col_emb: ``[B, C, E]``.
            matrix: ``[B, R, C]``.
            mask: Optional blocked entries (True = blocked).

        Returns:
            Updated ``(rows, columns)``.
        """
        row_out, col_out = self.mha(row_emb, col_emb, matrix, mask)
        row_emb = self.row_norm1(row_out + row_emb)
        col_emb = self.col_norm1(col_out + col_emb)
        row_emb = self.row_norm2(self.row_ff(row_emb) + row_emb)
        col_emb = self.col_norm2(self.col_ff(col_emb) + col_emb)
        return row_emb, col_emb


class MatNetEncoder(AutoregressiveEncoder):
    """Init embedding plus ``num_layers`` :class:`MatNetEncoderLayer`.

    Attributes:
        init_embedding: :class:`MatNetInitEmbedding`.
        layers: The layers.
    """

    def __init__(
        self,
        num_layers: int = 5,
        embed_dim: int = 256,
        n_heads: int = 8,
        feed_forward_hidden: int = 512,
        normalization: str = "instance",
    ) -> None:
        """Build the encoder (defaults of upstream ``MatNet``).

        Args:
            num_layers: Encoder layers.
            embed_dim: Embedding dimension (divisible by ``n_heads``).
            n_heads: Attention heads.
            feed_forward_hidden: Feed-forward hidden dimension.
            normalization: Norm type.

        Raises:
            ConfigurationError: If ``embed_dim`` is not divisible by ``n_heads``.
        """
        super().__init__(embed_dim=embed_dim)
        if embed_dim % n_heads != 0:
            raise ConfigurationError(f"embed_dim ({embed_dim}) must be divisible by n_heads ({n_heads})")
        self.init_embedding = MatNetInitEmbedding(embed_dim, normalization)
        self.layers = nn.ModuleList(
            [MatNetEncoderLayer(embed_dim, n_heads, feed_forward_hidden, normalization) for _ in range(num_layers)]
        )

    def forward(self, td: TensorDictBase, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the cost matrix of ``td``.

        Args:
            td: Reset state ``[B]`` with ``cost_matrix`` (or ``dist``).
            kwargs: ``mask`` (optional blocked matrix entries, True = blocked).

        Returns:
            ``(row_embeddings [B, R, E], col_embeddings [B, C, E])``.
        """
        matrix = get_matrix(td)
        mask = kwargs.get("mask")
        row_emb, col_emb = self.init_embedding(matrix)
        for layer in self.layers:
            row_emb, col_emb = layer(row_emb, col_emb, matrix, mask)
        return row_emb, col_emb


__all__ = ["MatNetEncoder", "MatNetEncoderLayer", "MatNetInitEmbedding", "get_matrix"]
