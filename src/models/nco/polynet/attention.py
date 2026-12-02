"""PolyNet pointer attention: a glimpse conditioned on a per-solution binary strategy vector.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/polynet_attention.py`` (``PolyNetAttention``).
Paper: "PolyNet: Learning Diverse Solution Strategies for Neural Combinatorial Optimization" (2024,
arXiv:2402.14048).

The ``K`` strategies are the first ``K`` binary vectors of ``ceil(log2 K)`` bits. The multi-head glimpse of the
query is projected, concatenated with the strategy vector of its solution, passed through a two-layer ReLU MLP and
added back (residual); the logits are the scaled dot products of that glimpse with the logit keys.

Difference from upstream (interface level): :meth:`PolyNetAttention.forward` takes an optional
``strategy_index`` ``[rows]`` with each row's solution index; solution ``s`` uses vector ``s mod K``. Without it the
upstream rule applies (solution ``s`` is position ``s`` of the query's second dimension), which, for the
``[rows, 1, E]`` queries of a step decoder, gives every row vector 0.

Attributes:
    PolyNetAttention: The attention.

Example:
    >>> attn = PolyNetAttention(k=4, embed_dim=32, num_heads=4)
    >>> logits = attn(q, k, v, lk.unsqueeze(-2), mask, strategy_index=torch.arange(rows) % 4)
"""

from __future__ import annotations

import itertools
import math

import torch
import torch.nn.functional as F
from torch import nn

from ....exceptions import ConfigurationError, TrainingError


class PolyNetAttention(nn.Module):
    """K-strategy pointer attention.

    Attributes:
        k: Number of strategies.
        embed_dim: Embedding dimension.
        num_heads: Heads.
        mask_inner: Mask infeasible nodes in the inner attention.
        check_nan: Raise when the logits contain NaN.
        binary_vector_dim: Bits per strategy vector.
        binary_vectors: ``[K, bits]`` buffer.
        project_out: Glimpse projection.
        poly_layer_1, poly_layer_2: Strategy-conditioning MLP.
    """

    binary_vectors: torch.Tensor

    def __init__(
        self,
        k: int,
        embed_dim: int,
        poly_layer_dim: int = 256,
        num_heads: int = 8,
        mask_inner: bool = True,
        out_bias: bool = False,
        check_nan: bool = True,
    ) -> None:
        """Build the layers.

        Args:
            k: Number of strategies.
            embed_dim: Embedding dimension (divisible by ``num_heads``).
            poly_layer_dim: Hidden width of the conditioning MLP.
            num_heads: Heads.
            mask_inner: Mask infeasible nodes in the inner attention.
            out_bias: Bias of the glimpse projection.
            check_nan: Raise on NaN logits.

        Raises:
            ConfigurationError: If ``k < 1`` or ``embed_dim`` is not divisible by ``num_heads``.
        """
        super().__init__()
        if k < 1:
            raise ConfigurationError(f"PolyNet needs k >= 1 strategies, got {k}")
        if embed_dim % num_heads != 0:
            raise ConfigurationError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.k = k
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mask_inner = mask_inner
        self.check_nan = check_nan
        self.binary_vector_dim = max(1, math.ceil(math.log2(k)))
        all_binary = list(itertools.product([0, 1], repeat=self.binary_vector_dim))
        self.register_buffer("binary_vectors", torch.tensor(all_binary[:k], dtype=torch.float32))
        self.project_out = nn.Linear(embed_dim, embed_dim, bias=out_bias)
        self.poly_layer_1 = nn.Linear(embed_dim + self.binary_vector_dim, poly_layer_dim)
        self.poly_layer_2 = nn.Linear(poly_layer_dim, embed_dim)

    def strategy_vectors(self, strategy_index: torch.Tensor) -> torch.Tensor:
        """Binary vectors of the given solution indices.

        Args:
            strategy_index: Solution indices ``[...]``.

        Returns:
            ``[..., bits]`` (index ``s`` uses vector ``s mod K``).
        """
        return self.binary_vectors[strategy_index.long() % self.k]

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        logit_key: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        strategy_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Strategy-conditioned logits.

        Args:
            query: ``[B, T, E]``.
            key: ``[B, N, E]``.
            value: ``[B, N, E]``.
            logit_key: ``[B, N, 1, E]`` (or ``[B, N, E]``).
            attn_mask: Feasible nodes ``[B, N]`` or ``[B, T, N]`` (True = feasible).
            strategy_index: Solution index of each row ``[B]`` (see the module docstring).

        Returns:
            Logits ``[B, N]`` when ``T == 1``, else ``[B, T, N]``.

        Raises:
            TrainingError: If ``check_nan`` and the logits contain NaN.
        """
        glimpse = self.project_out(self._inner_mha(query, key, value, attn_mask))
        batch, steps = glimpse.shape[0], glimpse.shape[1]
        if strategy_index is not None:
            z = self.strategy_vectors(strategy_index.to(glimpse.device)).view(batch, 1, -1).expand(batch, steps, -1)
        else:
            z = self.strategy_vectors(torch.arange(steps, device=glimpse.device))[None].expand(batch, steps, -1)
        poly_out = self.poly_layer_2(F.relu(self.poly_layer_1(torch.cat([glimpse, z.to(glimpse.dtype)], dim=-1))))
        glimpse = glimpse + poly_out
        keys = logit_key.squeeze(-2) if logit_key.dim() == 4 else logit_key
        logits = torch.bmm(glimpse, keys.transpose(-2, -1)).squeeze(-2) / math.sqrt(glimpse.size(-1))
        if self.check_nan and bool(torch.isnan(logits).any()):
            raise TrainingError("PolyNet logits contain NaNs")
        return logits

    def _make_heads(self, v: torch.Tensor) -> torch.Tensor:
        """``[B, n, E] -> [B, H, n, E / H]``.

        Args:
            v: Input.

        Returns:
            Head-split tensor.
        """
        return v.view(v.size(0), v.size(1), self.num_heads, self.embed_dim // self.num_heads).transpose(1, 2)

    def _inner_mha(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attn_mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Multi-head attention of the queries over the nodes.

        Args:
            query: ``[B, T, E]``.
            key: ``[B, N, E]``.
            value: ``[B, N, E]``.
            attn_mask: Feasible nodes (True = feasible) or None.

        Returns:
            ``[B, T, E]``.
        """
        q, k, v = self._make_heads(query), self._make_heads(key), self._make_heads(value)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        if self.mask_inner and attn_mask is not None:
            m = attn_mask.bool()
            m = m[:, None, None, :] if m.dim() == 2 else m.unsqueeze(1) if m.dim() == 3 else m
            scores = scores.masked_fill(~m, float("-inf"))
        heads = torch.matmul(F.softmax(scores, dim=-1), v)
        return heads.transpose(1, 2).contiguous().view(heads.size(0), heads.size(2), -1)


__all__ = ["PolyNetAttention"]
