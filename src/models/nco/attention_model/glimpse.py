"""Glimpse decoder of the Attention Model: one multi-head glimpse over the nodes, then a pointer over them.

Adapted from WSmart-Route ``logic/src/models/subnets/decoders/glimpse`` (``attention.py``, ``decoder.py``,
``decoder_logits.py``; the decoding loop of ``decoder_inner.py`` is superseded by the shared loop of
:class:`~src.models.nco.common.autoregressive.policy.AutoregressivePolicy`). The architecture follows
"Attention, Learn to Solve Routing Problems!" (2019, arXiv:1803.08475) with upstream's simplifications kept: the
query is the problem's step context (no added graph embedding), the glimpse is not re-projected, and the pointer
logits are the mean over the heads of the glimpse-key compatibilities, clipped with ``C * tanh``.

Differences from upstream (interface level): the step is the
:class:`~src.models.nco.common.autoregressive.decoder.AutoregressiveDecoder` hooks (keys/values projected once in
:meth:`GlimpseDecoder.pre_decoder_hook`, then expanded for multistart decoding), the visited/infeasible mask is
``~td["action_mask"]`` (upstream's state wrapper produced the same mask), and the returned mask uses
True = feasible.

Step context: upstream used a registered context embedder only for its waste-collection problems; for every other
problem it fell back to the current-node embedding followed by a learned ``Linear(E -> E, bias=False)`` query. The
port keeps that fallback for problems whose zoo context has no state feature (tsp, pdp: the context is the bare
current-node embedding, so the learned query projection is added) and, for cvrp, op, pctsp and spctsp, uses the
zoo's context embedders, which append the remaining capacity, remaining length budget or prize still required and
project with their own learned linear map (a deviation from upstream's current-node-only fallback).

Attributes:
    one_to_many_logits: Glimpse attention and pointer logits of one query per row.
    make_heads: ``[B, N, E] -> [B, H, N, E / H]``.
    GlimpseDecoder: The step decoder.

Example:
    >>> decoder = GlimpseDecoder("tsp", embed_dim=128, n_heads=8)
    >>> td, env, cache = decoder.pre_decoder_hook(td, env, node_embeddings)
    >>> logits, mask = decoder(td, cache)
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ....exceptions import ConfigurationError
from ..common.autoregressive import AutoregressiveDecoder
from ..common.decoding import repeat_hidden
from ..subnets.decoders.common import AttentionDecoderCache
from ..subnets.embeddings import CONTEXT_EMBEDDING_REGISTRY, get_context_embedding
from ..subnets.embeddings.context import gather_current_node


def one_to_many_logits(
    query: torch.Tensor,
    glimpse_key: torch.Tensor,
    glimpse_val: torch.Tensor,
    logit_key: torch.Tensor,
    mask: torch.Tensor | None,
    n_heads: int,
    graph_mask: torch.Tensor | None = None,
    dist_bias: torch.Tensor | None = None,
    mask_val: float = -math.inf,
    tanh_clipping: float = 10.0,
    mask_inner: bool = True,
) -> torch.Tensor:
    """Pointer logits of a query against every node, after one multi-head glimpse.

    Args:
        query: ``[B, T, E]``.
        glimpse_key: ``[B, H, N, E / H]``.
        glimpse_val: ``[B, H, N, E / H]``.
        logit_key: ``[B, H, N, E / H]``.
        mask: Blocked nodes ``[B, T, N]`` (True = blocked) or None.
        n_heads: Number of heads ``H``.
        graph_mask: Optional extra blocked nodes ``[B, N]``.
        dist_bias: Optional additive logit bias ``[B, T, N]``.
        mask_val: Value of blocked logits.
        tanh_clipping: ``C`` of ``C * tanh(logits)`` (0 disables).
        mask_inner: Mask the blocked nodes inside the glimpse attention too.

    Returns:
        Logits ``[B, T, N]``.
    """
    batch_size, num_steps, embed_dim = query.size()
    key_size = embed_dim // n_heads
    q_heads = query.view(batch_size, num_steps, n_heads, key_size).transpose(1, 2)  # [B, H, T, K]
    attn_scores = torch.matmul(q_heads, glimpse_key.transpose(-2, -1)) / math.sqrt(key_size)  # [B, H, T, N]
    if mask is not None and mask_inner:
        attn_scores = attn_scores.masked_fill(mask.unsqueeze(1), mask_val)
    if graph_mask is not None:
        attn_scores = attn_scores.masked_fill(graph_mask.unsqueeze(1).unsqueeze(2), mask_val)
    attn_probs = torch.softmax(attn_scores, dim=-1)
    glimpse = torch.matmul(attn_probs, glimpse_val)  # [B, H, T, K]
    glimpse_combined = glimpse.transpose(1, 2).contiguous().view(batch_size, num_steps, embed_dim)
    q_final = glimpse_combined.view(batch_size, num_steps, n_heads, key_size).transpose(1, 2)
    logits = torch.matmul(q_final, logit_key.transpose(-2, -1)) / math.sqrt(key_size)  # [B, H, T, N]
    logits = logits.mean(dim=1)
    if dist_bias is not None:
        logits = logits + dist_bias
    if tanh_clipping > 0:
        logits = torch.tanh(logits) * tanh_clipping
    if mask is not None:
        logits = logits.masked_fill(mask, mask_val)
    return logits


def make_heads(v: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Split the feature dimension into heads.

    Args:
        v: ``[B, N, E]``.
        n_heads: Number of heads.

    Returns:
        ``[B, H, N, E / H]``.
    """
    batch_size, graph_size, embed_dim = v.size()
    return v.view(batch_size, graph_size, n_heads, embed_dim // n_heads).transpose(1, 2)


class GlimpseDecoder(AutoregressiveDecoder):
    """Attention-Model step decoder (multi-head glimpse plus a mean-over-heads pointer).

    Attributes:
        env_name: Problem name (selects the step-context embedding).
        n_heads: Attention heads.
        tanh_clipping: Logit clipping constant.
        mask_inner: Mask infeasible nodes inside the glimpse.
        mask_logits: Kept from upstream (the logits of infeasible nodes are always masked).
        project_node_embeddings: ``Linear(E -> 3E)`` giving glimpse keys, glimpse values and logit keys.
        context_embedding: Problem step context ``(embeddings, td) -> [B, 1, E]`` (None: current node).
        project_step_context: Identity with a context embedding, else ``Linear(E -> E)``.
        step_context_dim: Dimension of the step context.
    """

    def __init__(
        self,
        env_name: str,
        embed_dim: int = 128,
        n_heads: int = 8,
        tanh_clipping: float = 10.0,
        mask_inner: bool = True,
        mask_logits: bool = True,
        **kwargs: Any,
    ) -> None:
        """Build the decoder.

        Args:
            env_name: Problem name.
            embed_dim: Embedding dimension (divisible by ``n_heads``).
            n_heads: Attention heads.
            tanh_clipping: Logit clipping constant (upstream default 10).
            mask_inner: Mask infeasible nodes in the glimpse attention.
            mask_logits: Kept for upstream parity (infeasible logits are always masked).
            kwargs: Ignored.

        Raises:
            ConfigurationError: If ``embed_dim`` is not divisible by ``n_heads``.
        """
        super().__init__(embed_dim=embed_dim)
        if embed_dim % n_heads != 0:
            raise ConfigurationError(f"embed_dim ({embed_dim}) must be divisible by n_heads ({n_heads})")
        self.env_name = env_name
        self.n_heads = n_heads
        self.tanh_clipping = tanh_clipping
        self.mask_inner = mask_inner
        self.mask_logits = mask_logits
        self.project_node_embeddings = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        if env_name.lower() in CONTEXT_EMBEDDING_REGISTRY:
            self.context_embedding: nn.Module | None = get_context_embedding(env_name, embed_dim)
            self.step_context_dim = int(getattr(self.context_embedding, "step_context_dim", embed_dim))
            if isinstance(getattr(self.context_embedding, "project_step_context", None), nn.Identity):
                # A context without state features is the bare current-node embedding: learn the query as
                # upstream's fallback does.
                self.project_step_context: nn.Module = nn.Linear(embed_dim, embed_dim, bias=False)
            else:
                self.project_step_context = nn.Identity()
        else:
            self.context_embedding = None
            self.project_step_context = nn.Linear(embed_dim, embed_dim, bias=False)
            self.step_context_dim = embed_dim

    def precompute(self, embeddings: torch.Tensor) -> AttentionDecoderCache:
        """Project the node embeddings into glimpse keys/values and logit keys.

        Args:
            embeddings: Node embeddings ``[B, N, E]``.

        Returns:
            The decoding cache.
        """
        glimpse_key, glimpse_val, logit_key = self.project_node_embeddings(embeddings).chunk(3, dim=-1)
        return AttentionDecoderCache(
            node_embeddings=embeddings,
            graph_context=None,
            glimpse_key=make_heads(glimpse_key, self.n_heads),
            glimpse_val=make_heads(glimpse_val, self.n_heads),
            logit_key=make_heads(logit_key, self.n_heads),
        )

    def pre_decoder_hook(
        self, td: TensorDictBase, env: Any, hidden: Any, num_starts: int = 1
    ) -> tuple[TensorDictBase, Any, AttentionDecoderCache]:
        """Project once for the ``B`` instances, then repeat for the starts.

        Args:
            td: Reset state ``[B * num_starts]``.
            env: Environment.
            hidden: Node embeddings ``[B, N, E]``.
            num_starts: Starts per instance.

        Returns:
            ``(td, env, cache)``.
        """
        return td, env, repeat_hidden(self.precompute(cast(torch.Tensor, hidden)), num_starts)

    def step_context(self, embeddings: torch.Tensor, td: TensorDictBase) -> torch.Tensor:
        """Projected step context (query) ``[B, 1, E]``.

        Args:
            embeddings: Node embeddings ``[B, N, E]``.
            td: Current state.

        Returns:
            Query ``[B, 1, E]``.
        """
        if self.context_embedding is not None:
            context = self.context_embedding(embeddings, td)
        else:
            context = gather_current_node(embeddings, td, self.embed_dim)
        query = self.project_step_context(context)
        return query if query.dim() == 3 else query.unsqueeze(1)

    def forward(
        self, td: TensorDictBase, cache: AttentionDecoderCache, num_starts: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits of the next node.

        Args:
            td: Current state ``[B']``.
            cache: Output of :meth:`pre_decoder_hook`.
            num_starts: Unused.

        Returns:
            ``(logits [B', N], mask [B', N])`` (mask True = feasible).
        """
        feasible = cast(torch.Tensor, td["action_mask"]).bool()
        query = self.step_context(cache.node_embeddings, td)
        logits = one_to_many_logits(
            query,
            cast(torch.Tensor, cache.glimpse_key),
            cast(torch.Tensor, cache.glimpse_val),
            cast(torch.Tensor, cache.logit_key),
            (~feasible).unsqueeze(1),
            self.n_heads,
            tanh_clipping=self.tanh_clipping,
            mask_inner=self.mask_inner,
        ).squeeze(1)
        return logits, feasible


__all__ = ["GlimpseDecoder", "make_heads", "one_to_many_logits"]
