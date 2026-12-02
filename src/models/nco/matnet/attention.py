"""Mixed-score multi-head attention of MatNet: rows attend to columns and columns to rows.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/matnet_attention.py``. Paper: "Matrix Encoding
Networks for Neural Combinatorial Optimization" (2021, arXiv:2106.11113).

The score of row ``i`` and column ``j`` mixes three terms, as upstream: ``q_row(i) . k_col(j)``,
``q_col(j) . k_row(i)`` and the matrix entry ``D[i, j]`` scaled by a learnable per-head weight. A row-wise
softmax updates the rows from the column values, a column-wise softmax updates the columns from the row values.
(The paper mixes the dot-product score and ``D[i, j]`` with a small MLP; upstream uses this linear per-head
weight, kept here.)

Attributes:
    MixedScoreMHA: The attention layer.

Example:
    >>> mha = MixedScoreMHA(n_heads=8, embed_dim=128)
    >>> rows, cols = mha(torch.randn(2, 5, 128), torch.randn(2, 5, 128), torch.rand(2, 5, 5))
"""

from __future__ import annotations

import math

import torch
from torch import nn


class MixedScoreMHA(nn.Module):
    """Mixed-score multi-head attention between row and column embeddings.

    Attributes:
        n_heads: Attention heads.
        embed_dim: Embedding dimension.
        key_dim: Per-head key dimension.
        norm_factor: ``1 / sqrt(key_dim)``.
        W_query_row, W_key_row, W_val_row: Row projections.
        W_query_col, W_key_col, W_val_col: Column projections.
        W_mat: Per-head weight of the matrix entries ``[n_heads, 1, 1]``.
        W_out_row, W_out_col: Output projections.
    """

    def __init__(self, n_heads: int, embed_dim: int, key_dim: int | None = None) -> None:
        """Build the projections.

        Args:
            n_heads: Attention heads.
            embed_dim: Embedding dimension of rows and columns.
            key_dim: Per-head key dimension (default ``embed_dim // n_heads``).
        """
        super().__init__()
        if key_dim is None:
            key_dim = embed_dim // n_heads
        self.n_heads = n_heads
        self.embed_dim = embed_dim
        self.key_dim = key_dim
        self.norm_factor = 1 / math.sqrt(key_dim)
        self.W_query_row = nn.Linear(embed_dim, n_heads * key_dim, bias=False)
        self.W_key_row = nn.Linear(embed_dim, n_heads * key_dim, bias=False)
        self.W_val_row = nn.Linear(embed_dim, n_heads * key_dim, bias=False)
        self.W_query_col = nn.Linear(embed_dim, n_heads * key_dim, bias=False)
        self.W_key_col = nn.Linear(embed_dim, n_heads * key_dim, bias=False)
        self.W_val_col = nn.Linear(embed_dim, n_heads * key_dim, bias=False)
        self.W_mat = nn.Parameter(torch.empty(n_heads, 1, 1))
        self.W_out_row = nn.Linear(n_heads * key_dim, embed_dim, bias=False)
        self.W_out_col = nn.Linear(n_heads * key_dim, embed_dim, bias=False)
        self.init_parameters()

    def init_parameters(self) -> None:
        """Xavier-uniform initialisation of the matrix weight (the linear layers keep the torch default)."""
        nn.init.xavier_uniform_(self.W_mat)

    def _project(self, linear: nn.Linear, emb: torch.Tensor) -> torch.Tensor:
        """Project and split into heads.

        Args:
            linear: Projection.
            emb: ``[B, n, E]``.

        Returns:
            ``[B, H, n, key_dim]``.
        """
        out = linear(emb)
        return out.view(emb.size(0), -1, self.n_heads, self.key_dim).transpose(1, 2)

    def _merge(self, linear: nn.Linear, heads: torch.Tensor) -> torch.Tensor:
        """Concatenate the heads and project.

        Args:
            linear: Output projection.
            heads: ``[B, H, n, key_dim]``.

        Returns:
            ``[B, n, E]``.
        """
        out = heads.transpose(1, 2).reshape(heads.size(0), -1, self.n_heads * self.key_dim)
        return linear(out)

    def forward(
        self,
        row_emb: torch.Tensor,
        col_emb: torch.Tensor,
        matrix: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update rows and columns.

        Args:
            row_emb: Row embeddings ``[B, R, E]``.
            col_emb: Column embeddings ``[B, C, E]``.
            matrix: Matrix ``[B, R, C]``.
            mask: Optional blocked entries ``[B, R, C]`` or ``[B, H, R, C]`` (True = blocked).

        Returns:
            Updated ``(rows [B, R, E], columns [B, C, E])``.
        """
        row_q = self._project(self.W_query_row, row_emb)
        row_k = self._project(self.W_key_row, row_emb)
        row_v = self._project(self.W_val_row, row_emb)
        col_q = self._project(self.W_query_col, col_emb)
        col_k = self._project(self.W_key_col, col_emb)
        col_v = self._project(self.W_val_col, col_emb)

        score_rc = torch.matmul(row_q, col_k.transpose(-2, -1))
        score_cr = torch.matmul(col_q, row_k.transpose(-2, -1)).transpose(-2, -1)
        score_mat = matrix.unsqueeze(1) * self.W_mat
        compatibility = self.norm_factor * (score_rc + score_cr + score_mat)
        if mask is not None:
            blocked = mask.unsqueeze(1) if mask.dim() == 3 else mask
            compatibility = compatibility.masked_fill(blocked, -1e9)

        attn_row = torch.softmax(compatibility, dim=-1)
        attn_col = torch.softmax(compatibility, dim=-2)
        row_heads = torch.matmul(attn_row, col_v)
        col_heads = torch.matmul(attn_col.transpose(-2, -1), row_v)
        return self._merge(self.W_out_row, row_heads), self._merge(self.W_out_col, col_heads)


__all__ = ["MixedScoreMHA"]
