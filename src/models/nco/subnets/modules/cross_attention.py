"""Multi-head cross-attention (queries attend over a separate key/value set).

Adapted from WSmart-Route ``logic/src/models/subnets/modules/cross_attention.py``.

Mask convention: **True = blocked** (as in the attention modules). A ``[B, G]`` mask blocks keys for every
query; a ``[B, Q, G]`` mask blocks per query.

Attributes:
    MultiHeadCrossAttention: Cross-attention with a fused key/value projection.

Example:
    >>> attn = MultiHeadCrossAttention(embed_dim=64, n_heads=4)
    >>> attn(torch.randn(2, 1, 64), torch.randn(2, 10, 64)).shape
    torch.Size([2, 1, 64])
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from .....exceptions import ConfigurationError


class MultiHeadCrossAttention(nn.Module):
    """Multi-head cross-attention.

    Attributes:
        embed_dim: Model dimension.
        n_heads: Number of heads.
        head_dim: Dimension per head.
        store_attn_weights: Keep the last attention weights in :attr:`last_attn` (forces the explicit path).
        attention_dropout: Dropout on the attention weights in training.
        last_attn: ``(weights, mask)`` of the last explicit-path call (CPU copies).
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        bias: bool = False,
        attention_dropout: float = 0.0,
        store_attn_weights: bool = False,
        sdpa_fn: Callable[..., torch.Tensor] | None = None,
    ) -> None:
        """Build the layer.

        Args:
            embed_dim: Model dimension.
            n_heads: Number of heads (must divide ``embed_dim``).
            bias: Bias in the projections.
            attention_dropout: Attention dropout.
            store_attn_weights: Store the attention weights.
            sdpa_fn: Scaled dot-product attention function (default ``F.scaled_dot_product_attention``).

        Raises:
            ConfigurationError: If ``n_heads`` does not divide ``embed_dim``.
        """
        super().__init__()
        if embed_dim % n_heads != 0:
            raise ConfigurationError("embed_dim must be divisible by n_heads")
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.store_attn_weights = store_attn_weights
        self.attention_dropout = attention_dropout
        self.head_dim = embed_dim // n_heads
        self.Wq = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.Wkv = nn.Linear(embed_dim, 2 * embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.sdpa_fn = sdpa_fn if sdpa_fn is not None else F.scaled_dot_product_attention
        self.last_attn: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None)

    def forward(self, q_input: torch.Tensor, kv_input: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Attend from ``q_input`` over ``kv_input``.

        Args:
            q_input: Queries ``[B, Q, E]``.
            kv_input: Keys/values ``[B, G, E]``.
            mask: ``[B, G]`` or ``[B, Q, G]`` (True = blocked).

        Returns:
            ``[B, Q, E]``.
        """
        batch_size, n_query, graph_size = q_input.size(0), q_input.size(1), kv_input.size(1)
        q = self.Wq(q_input).view(batch_size, n_query, self.n_heads, self.head_dim).transpose(1, 2)
        k_full, v_full = self.Wkv(kv_input).chunk(2, dim=-1)
        k = k_full.view(batch_size, graph_size, self.n_heads, self.head_dim).transpose(1, 2)
        v = v_full.view(batch_size, graph_size, self.n_heads, self.head_dim).transpose(1, 2)
        input_mask = None
        if mask is not None:
            if mask.dim() == 2:
                input_mask = mask.view(batch_size, 1, 1, graph_size)
            elif mask.dim() == 3:
                input_mask = mask.unsqueeze(1)
            else:
                input_mask = mask
        if self.store_attn_weights:
            return self._manual_attention(q, k, v, input_mask)
        sdpa_mask = ~input_mask if input_mask is not None else None
        out = self.sdpa_fn(q, k, v, attn_mask=sdpa_mask, dropout_p=self.attention_dropout if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(batch_size, n_query, self.embed_dim)
        return self.out_proj(out)

    def _manual_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Explicit attention that records the weights.

        Args:
            q: ``[B, H, Q, d]``.
            k: ``[B, H, G, d]``.
            v: ``[B, H, G, d]``.
            mask: Broadcastable to ``[B, H, Q, G]`` (True = blocked).

        Returns:
            ``[B, Q, E]``.
        """
        q = q * (1.0 / math.sqrt(self.head_dim))
        attn_logits = torch.matmul(q, k.transpose(-2, -1))
        if mask is not None:
            attn_logits = attn_logits.masked_fill(mask, float("-inf"))
        attn_weights = torch.softmax(attn_logits, dim=-1)
        self.last_attn = (attn_weights.detach().cpu(), mask.detach().cpu() if mask is not None else None)
        if self.attention_dropout > 0.0 and self.training:
            attn_weights = F.dropout(attn_weights, p=self.attention_dropout)
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(q.size(0), q.size(2), self.embed_dim)
        return self.out_proj(out)


__all__ = ["MultiHeadCrossAttention"]
