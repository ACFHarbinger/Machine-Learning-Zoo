"""Attention blocks of MDAM: the encoder's last attention layer and the decoder paths' logit computation.

Adapted from WSmart-Route ``logic/src/models/subnets/modules/mdam_attention.py`` (``MultiHeadAttentionMDAM``) and
``logic/src/models/subnets/decoders/mdam/attention.py`` (``compute_mdam_logits``). Paper: "Multi-Decoder
Attention Model with Embedding Glimpse for Solving Vehicle Routing Problems" (AAAI 2021, arXiv:2012.10638).

Attributes:
    MultiHeadAttentionMDAM: Multi-head attention that can also return its attention weights and values (used
        by the encoder's embedding glimpse).
    compute_mdam_logits: Glimpse attention, output projection and clipped, masked log-probabilities.

Example:
    >>> mha = MultiHeadAttentionMDAM(embed_dim=128, n_heads=8, last_one=True)
    >>> out, attn, values = mha(torch.randn(2, 10, 128))
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class MultiHeadAttentionMDAM(nn.Module):
    """Multi-head self-attention with full-width per-head values (``val_dim = embed_dim``).

    Attributes:
        embed_dim: Embedding dimension.
        n_heads: Heads.
        val_dim: Per-head value dimension (``embed_dim``).
        norm_factor: ``1 / sqrt(embed_dim)``.
        W_query, W_key, W_val, W_out: Per-head weights ``[H, E, E]``.
        last_one: Return ``(out, attn, V)`` instead of ``out``.
    """

    def __init__(self, embed_dim: int, n_heads: int, last_one: bool = False) -> None:
        """Build the weights.

        Args:
            embed_dim: Embedding dimension.
            n_heads: Heads.
            last_one: Return the attention weights and values too.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.val_dim = embed_dim
        self.norm_factor = 1 / math.sqrt(embed_dim)
        self.W_query = nn.Parameter(torch.empty(n_heads, embed_dim, embed_dim))
        self.W_key = nn.Parameter(torch.empty(n_heads, embed_dim, embed_dim))
        self.W_val = nn.Parameter(torch.empty(n_heads, embed_dim, embed_dim))
        self.W_out = nn.Parameter(torch.empty(n_heads, embed_dim, embed_dim))
        self._init_parameters()
        self.last_one = last_one

    def _init_parameters(self) -> None:
        """Uniform ``+-1/sqrt(fan)`` initialisation."""
        for param in self.parameters():
            if param.dim() > 0:
                stdv = 1.0 / math.sqrt(param.size(-1))
                param.data.uniform_(-stdv, stdv)

    def forward(
        self, q: torch.Tensor, h: torch.Tensor | None = None, mask: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Attend from ``q`` over ``h``.

        Args:
            q: Queries ``[B, n_query, E]``.
            h: Keys/values ``[B, N, E]`` (default ``q``: self-attention).
            mask: Blocked pairs ``[B, n_query, N]`` (True = blocked).

        Returns:
            ``out [B, n_query, E]``, or with ``last_one`` ``(out, attn [H, B, n_query, N], V [H, B, N, E])``.
        """
        if h is None:
            h = q
        batch_size, graph_size, input_dim = h.size()
        n_query = q.size(1)
        hflat = h.contiguous().view(-1, input_dim)
        qflat = q.contiguous().view(-1, input_dim)
        shp = (self.n_heads, batch_size, graph_size, -1)
        shp_q = (self.n_heads, batch_size, n_query, -1)
        query = torch.matmul(qflat, self.W_query).view(shp_q)
        key = torch.matmul(hflat, self.W_key).view(shp)
        value = torch.matmul(hflat, self.W_val).view(shp)
        compatibility = self.norm_factor * torch.matmul(query, key.transpose(2, 3))
        if mask is not None:
            blocked = mask.view(1, batch_size, n_query, graph_size).expand_as(compatibility)
            compatibility = compatibility.masked_fill(blocked, float("-inf"))
        attn = F.softmax(compatibility, dim=-1)
        if mask is not None:
            attn = attn.masked_fill(blocked, 0.0)
        heads = torch.matmul(attn, value)
        out = torch.mm(
            heads.permute(1, 2, 0, 3).contiguous().view(-1, self.n_heads * self.val_dim),
            self.W_out.view(-1, self.embed_dim),
        ).view(batch_size, n_query, self.embed_dim)
        if self.last_one:
            return out, attn, value
        return out


def compute_mdam_logits(
    query: torch.Tensor,
    glimpse_key: torch.Tensor,
    glimpse_val: torch.Tensor,
    logit_key: torch.Tensor,
    mask: torch.Tensor | None,
    num_heads: int,
    project_out: nn.Module,
    tanh_clipping: float,
    mask_inner: bool,
    mask_logits: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-probabilities of the next node for one decoder path.

    Args:
        query: Step query ``[B, T, E]``.
        glimpse_key: ``[H, B, T, N, E / H]``.
        glimpse_val: ``[H, B, T, N, E / H]``.
        logit_key: ``[B, T, N, E]``.
        mask: Feasible nodes ``[B, N]`` (True = feasible) or None.
        num_heads: Heads.
        project_out: Output projection of the glimpse.
        tanh_clipping: ``C * tanh(logits)`` when positive.
        mask_inner: Mask the glimpse attention.
        mask_logits: Mask the logits.

    Returns:
        ``(log_probs [B, T, N], glimpse [B, T, E])``.
    """
    batch_size, num_steps, embed_dim = query.size()
    key_size = embed_dim // num_heads
    glimpse_q = query.view(batch_size, num_steps, num_heads, 1, key_size).permute(2, 0, 1, 3, 4)
    compatibility = torch.matmul(glimpse_q, glimpse_key.transpose(-2, -1)) / math.sqrt(key_size)
    if mask_inner and mask is not None:
        blocked = (~mask)[None, :, None, None, :].expand_as(compatibility)
        compatibility = compatibility.masked_fill(blocked, -math.inf)
    heads = torch.matmul(F.softmax(compatibility, dim=-1), glimpse_val)
    glimpse = project_out(heads.permute(1, 2, 3, 0, 4).contiguous().view(-1, num_steps, 1, num_heads * key_size))
    logits = torch.matmul(glimpse, logit_key.transpose(-2, -1)).squeeze(-2) / math.sqrt(glimpse.size(-1))
    if tanh_clipping > 0:
        logits = torch.tanh(logits) * tanh_clipping
    if mask_logits and mask is not None:
        logits = logits.masked_fill(~mask[:, None, :], -math.inf)
    return F.log_softmax(logits, dim=-1), glimpse.squeeze(-2)


__all__ = ["MultiHeadAttentionMDAM", "compute_mdam_logits"]
