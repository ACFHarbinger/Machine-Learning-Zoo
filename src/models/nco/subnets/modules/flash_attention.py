"""Multi-head attention on :func:`torch.nn.functional.scaled_dot_product_attention` (SDPA).

Adapted from WSmart-Route ``logic/src/models/subnets/modules/flash_attention.py``. SDPA dispatches to the fused
(flash / memory-efficient) kernels where the hardware supports them and to the math kernel on CPU. A manual path
computes and stores the attention weights for inspection.

Difference from upstream: an ``embed_dim`` not divisible by ``n_heads`` raises
:class:`~src.exceptions.ConfigurationError` instead of an ``AssertionError``.

Attributes:
    MultiHeadFlashAttention: Multi-head attention (mask True = blocked).

Example:
    >>> mha = MultiHeadFlashAttention(n_heads=8, input_dim=128, embed_dim=128)
    >>> mha(torch.randn(1, 10, 128)).shape
    torch.Size([1, 10, 128])
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

from .....exceptions import ConfigurationError


class MultiHeadFlashAttention(nn.Module):
    """Multi-head attention using SDPA, with a manual path that stores the attention weights.

    Attributes:
        n_heads: Attention heads.
        input_dim: Input feature dimension.
        embed_dim: Output dimension.
        head_dim: Per-head dimension.
        store_attn_weights: Use the manual path and keep the weights in :attr:`last_attn`.
        attention_dropout: Dropout on the attention weights (training only).
        W_query, W_key, W_val, W_out: Projections.
        last_attn: ``(weights, mask)`` of the last manual-path call.
        sdpa_fn: Attention kernel (default SDPA).
    """

    last_attn: tuple[torch.Tensor | None, torch.Tensor | None]

    def __init__(
        self,
        n_heads: int,
        input_dim: int,
        embed_dim: int,
        val_dim: int | None = None,
        key_dim: int | None = None,
        bias: bool = True,
        attention_dropout: float = 0.0,
        store_attn_weights: bool = False,
        sdpa_fn: Callable[..., torch.Tensor] | None = None,
    ) -> None:
        """Build the module.

        Args:
            n_heads: Attention heads.
            input_dim: Input feature dimension.
            embed_dim: Output dimension (divisible by ``n_heads``).
            val_dim: Unused (API compatibility with the classic attention module).
            key_dim: Unused (API compatibility with the classic attention module).
            bias: Bias in the projections.
            attention_dropout: Dropout on the attention weights.
            store_attn_weights: Use the manual path and store the weights.
            sdpa_fn: Replacement for :func:`torch.nn.functional.scaled_dot_product_attention`.

        Raises:
            ConfigurationError: If ``embed_dim`` is not divisible by ``n_heads``.
        """
        super().__init__()
        if embed_dim % n_heads != 0:
            raise ConfigurationError(f"embed_dim ({embed_dim}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // n_heads
        self.store_attn_weights = store_attn_weights
        self.attention_dropout = attention_dropout
        self.W_query = nn.Linear(input_dim, embed_dim, bias=bias)
        self.W_key = nn.Linear(input_dim, embed_dim, bias=bias)
        self.W_val = nn.Linear(input_dim, embed_dim, bias=bias)
        self.W_out = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.init_parameters()
        self.last_attn = (None, None)
        self.sdpa_fn = sdpa_fn if sdpa_fn is not None else scaled_dot_product_attention

    def init_parameters(self) -> None:
        """Xavier-uniform initialisation of the projection matrices."""
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(self, q: torch.Tensor, h: torch.Tensor | None = None, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Attend.

        Args:
            q: Queries ``[B, Q, input_dim]``.
            h: Keys/values ``[B, G, input_dim]`` (default ``q``: self-attention).
            mask: Bool mask, **True = blocked**: ``[B, G]``, ``[B, Q, G]`` or ``[B, heads, Q, G]``.

        Returns:
            ``[B, Q, embed_dim]``.
        """
        if h is None:
            h = q
        batch_size, n_query, graph_size = q.size(0), q.size(1), h.size(1)
        Q = self.W_query(q).view(batch_size, n_query, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.W_key(h).view(batch_size, graph_size, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.W_val(h).view(batch_size, graph_size, self.n_heads, self.head_dim).transpose(1, 2)
        input_mask: torch.Tensor | None = None
        if mask is not None:
            if mask.dim() == 2:
                input_mask = mask.view(batch_size, 1, 1, graph_size)
            elif mask.dim() == 3:
                input_mask = mask.unsqueeze(1)
            else:
                input_mask = mask
            input_mask = input_mask.bool()
        if self.store_attn_weights or self.sdpa_fn is None:
            return self._manual_attention(Q, K, V, input_mask)
        out = self.sdpa_fn(
            Q,
            K,
            V,
            attn_mask=~input_mask if input_mask is not None else None,
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(batch_size, n_query, self.embed_dim)
        return self.W_out(out)

    def _manual_attention(
        self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Explicit softmax attention that stores the weights.

        Args:
            Q: ``[B, heads, Q, head_dim]``.
            K: ``[B, heads, G, head_dim]``.
            V: ``[B, heads, G, head_dim]``.
            mask: Broadcastable to ``[B, heads, Q, G]`` (True = blocked).

        Returns:
            ``[B, Q, embed_dim]``.
        """
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)
        self.last_attn = (attn_weights.detach(), mask.detach() if mask is not None else None)
        if self.attention_dropout > 0.0 and self.training:
            attn_weights = torch.nn.functional.dropout(attn_weights, p=self.attention_dropout)
        out = torch.matmul(attn_weights, V)
        out = out.transpose(1, 2).contiguous().view(Q.size(0), Q.size(2), self.embed_dim)
        return self.W_out(out)


__all__ = ["MultiHeadFlashAttention"]
