"""MatNet step decoder: glimpse attention from the current row embedding over the row embeddings.

Adapted from WSmart-Route ``logic/src/models/subnets/decoders/matnet/decoder.py`` (``MatNetDecoder``) and the
glimpse decoder it extends (``logic/src/models/subnets/decoders/glimpse/decoder_logits.py`` and
``glimpse/attention.py``: ``one_to_many_logits``, ``make_heads``).

Per step, as upstream: the query is ``project_step_context(row_embedding[current_node])`` (ATSP has no context
embedding, so the glimpse decoder's fallback context applies); keys, values and logit keys are one joint
projection of the row embeddings; per head, the query attends over the feasible nodes (glimpse), the glimpse is
compared with the logit keys, the heads are averaged, and the result is tanh-clipped and masked.

Differences from upstream (interface level):

* The decoding loop lives in :class:`~src.models.nco.common.autoregressive.policy.AutoregressivePolicy`; this
  decoder only implements ``pre_decoder_hook`` (precompute the keys) and ``forward`` (one step's logits).
* Upstream also projected the mean column embedding (``project_col_context``) into the cache's
  ``graph_context``, but its logit computation never read that field, so the projection had no effect and
  received no gradient. The port leaves the unused projection out; the column embeddings reach the decoder
  through the encoder's mixed-score attention, as in upstream's effective computation.

Attributes:
    make_heads: ``[B, N, E] -> [B, H, N, E / H]``.
    one_to_many_logits: Glimpse attention logits.
    MatNetDecoder: The step decoder.

Example:
    >>> dec = MatNetDecoder(embed_dim=32, n_heads=4)
    >>> state, env, cache = dec.pre_decoder_hook(state, env, (rows, cols), num_starts=1)
    >>> logits, mask = dec(state, cache)
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ..common.autoregressive.decoder import AutoregressiveDecoder
from ..common.decoding import repeat_hidden
from ..subnets.decoders.common import AttentionDecoderCache
from ..subnets.embeddings.context import gather_current_node


def make_heads(v: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Split the last dimension into heads.

    Args:
        v: ``[B, N, E]``.
        n_heads: Heads.

    Returns:
        ``[B, H, N, E / H]``.
    """
    batch_size, graph_size, embed_dim = v.size()
    return v.view(batch_size, graph_size, n_heads, embed_dim // n_heads).transpose(1, 2)


def one_to_many_logits(
    query: torch.Tensor,
    glimpse_key: torch.Tensor,
    glimpse_val: torch.Tensor,
    logit_key: torch.Tensor,
    mask: torch.Tensor | None,
    n_heads: int,
    mask_val: float = -math.inf,
    tanh_clipping: float = 10.0,
    mask_inner: bool = True,
) -> torch.Tensor:
    """Glimpse attention logits of each query over the nodes.

    Args:
        query: ``[B, T, E]``.
        glimpse_key: ``[B, H, N, E / H]``.
        glimpse_val: ``[B, H, N, E / H]``.
        logit_key: ``[B, H, N, E / H]``.
        mask: Blocked nodes ``[B, T, N]`` (True = blocked) or None.
        n_heads: Heads.
        mask_val: Value of the blocked logits.
        tanh_clipping: ``C * tanh(logits)`` when positive.
        mask_inner: Also mask the glimpse attention.

    Returns:
        Logits ``[B, T, N]``.
    """
    batch_size, num_steps, embed_dim = query.size()
    key_size = embed_dim // n_heads
    q_heads = query.view(batch_size, num_steps, n_heads, key_size).transpose(1, 2)
    attn_scores = torch.matmul(q_heads, glimpse_key.transpose(-2, -1)) / math.sqrt(key_size)
    if mask is not None and mask_inner:
        attn_scores = attn_scores.masked_fill(mask.unsqueeze(1), mask_val)
    glimpse = torch.matmul(torch.softmax(attn_scores, dim=-1), glimpse_val)
    glimpse = glimpse.transpose(1, 2).contiguous().view(batch_size, num_steps, embed_dim)
    q_final = glimpse.view(batch_size, num_steps, n_heads, key_size).transpose(1, 2)
    logits = (torch.matmul(q_final, logit_key.transpose(-2, -1)) / math.sqrt(key_size)).mean(dim=1)
    if tanh_clipping > 0:
        logits = torch.tanh(logits) * tanh_clipping
    if mask is not None:
        logits = logits.masked_fill(mask, mask_val)
    return logits


class MatNetDecoder(AutoregressiveDecoder):
    """Glimpse step decoder over MatNet row embeddings.

    Attributes:
        n_heads: Attention heads.
        tanh_clipping: Logit clipping.
        mask_inner: Mask the glimpse attention.
        project_node_embeddings: ``Linear(E -> 3E)`` (glimpse key, glimpse value, logit key).
        project_step_context: ``Linear(E -> E)`` of the current node's row embedding.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        n_heads: int = 8,
        tanh_clipping: float = 10.0,
        mask_inner: bool = True,
        **kwargs: Any,
    ) -> None:
        """Build the decoder.

        Args:
            embed_dim: Embedding dimension.
            n_heads: Attention heads.
            tanh_clipping: Logit clipping (0 disables).
            mask_inner: Mask the glimpse attention.
            kwargs: Ignored (upstream ``hidden_dim``, ``problem``, ...).
        """
        super().__init__(embed_dim=embed_dim)
        self.n_heads = n_heads
        self.tanh_clipping = tanh_clipping
        self.mask_inner = mask_inner
        self.project_node_embeddings = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.project_step_context = nn.Linear(embed_dim, embed_dim, bias=False)

    def pre_decoder_hook(
        self, td: TensorDictBase, env: Any, hidden: Any, num_starts: int = 1
    ) -> tuple[TensorDictBase, Any, AttentionDecoderCache]:
        """Project the row embeddings once.

        Args:
            td: State ``[B * S]``.
            env: Environment.
            hidden: ``(row_embeddings [B, N, E], col_embeddings [B, N, E])``.
            num_starts: Starts per instance.

        Returns:
            ``(td, env, cache)`` with the cache repeated to ``B * S`` rows.
        """
        row_emb = cast(torch.Tensor, hidden[0] if isinstance(hidden, tuple) else hidden)
        glimpse_key, glimpse_val, logit_key = self.project_node_embeddings(row_emb).chunk(3, dim=-1)
        cache = AttentionDecoderCache(
            node_embeddings=row_emb,
            glimpse_key=make_heads(glimpse_key, self.n_heads),
            glimpse_val=make_heads(glimpse_val, self.n_heads),
            logit_key=make_heads(logit_key, self.n_heads),
        )
        return td, env, repeat_hidden(cache, num_starts)

    def forward(
        self, td: TensorDictBase, cache: AttentionDecoderCache, num_starts: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits of the next node.

        Args:
            td: State ``[B * S]``.
            cache: Output of :meth:`pre_decoder_hook`.
            num_starts: Starts per instance.

        Returns:
            ``(logits [B * S, N], mask [B * S, N])`` with mask True = feasible.
        """
        feasible = cast(torch.Tensor, td["action_mask"]).bool()
        current = gather_current_node(cache.node_embeddings, td, self.embed_dim)
        query = self.project_step_context(current)
        assert cache.glimpse_key is not None and cache.glimpse_val is not None and cache.logit_key is not None
        logits = one_to_many_logits(
            query,
            cache.glimpse_key,
            cache.glimpse_val,
            cache.logit_key,
            (~feasible).unsqueeze(1),
            self.n_heads,
            tanh_clipping=self.tanh_clipping,
            mask_inner=self.mask_inner,
        ).squeeze(1)
        return logits, feasible


__all__ = ["MatNetDecoder", "make_heads", "one_to_many_logits"]
