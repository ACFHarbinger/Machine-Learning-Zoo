"""PolyNet step decoder: attention-model pointer with a strategy-conditioned glimpse.

Adapted from WSmart-Route ``logic/src/models/subnets/decoders/polynet/decoder.py`` (``PolyNetDecoder``). Paper:
"PolyNet: Learning Diverse Solution Strategies for Neural Combinatorial Optimization" (2024, arXiv:2402.14048).

Per step, as upstream: the query is ``project_fixed_context(mean node embedding) + context(h, state)``; keys,
values and logit keys are a joint projection of the node embeddings plus the dynamic (visited-flag) updates; the
logits come from :class:`~src.models.nco.polynet.attention.PolyNetAttention`, conditioned on the strategy vector
of the row's solution.

Differences from upstream (interface level):

* The decoding loop is the shared one of :class:`~src.models.nco.common.autoregressive.policy.AutoregressivePolicy`.
  The state has ``B * S`` rows (row ``b * S + s`` is solution ``s`` of instance ``b``); ``S`` is recovered from
  the row counts and solution ``s`` uses strategy vector ``s mod K``. Upstream's step decoder passed queries of
  shape ``[rows, 1, E]`` to the attention, which then gave every row strategy vector 0, and it did not expand the
  batch for ``num_starts``.
* The graph context ``[B, E]`` gets a step axis before it is added to the step context ``[B, 1, E]``; upstream
  added them directly, which broadcasts to ``[B, B, E]``.
* The logits are tanh-clipped with ``tanh_clipping`` (10, the value upstream's policy stored but never applied),
  inside the decoder so sampled, greedy, forced and teacher-forced log-probabilities use the same distribution.
* The problem must have a registered context embedder (upstream's fallback ``nn.Linear`` could not be called
  with a state); the init-embedding part of that embedder is dropped because only its step context is used.

Attributes:
    PolyNetDecoderCache: Fixed projections plus the strategy index of every row.
    PolyNetDecoder: The step decoder.

Example:
    >>> dec = PolyNetDecoder(k=4, embed_dim=32, num_heads=4, env_name="tsp")
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ..common.autoregressive.decoder import AutoregressiveDecoder
from ..subnets.decoders.multi_solution import solutions_per_instance
from ..subnets.embeddings import get_context_embedding, get_dynamic_embedding
from .attention import PolyNetAttention


@dataclass
class PolyNetDecoderCache:
    """Per-row decoding cache.

    Attributes:
        node_embeddings: ``[rows, N, E]``.
        graph_context: ``[rows, E]``.
        glimpse_key, glimpse_val, logit_key: ``[rows, N, E]``.
        strategy_index: Solution index of every row ``[rows]``.
    """

    node_embeddings: torch.Tensor
    graph_context: torch.Tensor
    glimpse_key: torch.Tensor
    glimpse_val: torch.Tensor
    logit_key: torch.Tensor
    strategy_index: torch.Tensor


class PolyNetDecoder(AutoregressiveDecoder):
    """Strategy-conditioned attention decoder.

    Attributes:
        k: Number of strategies.
        num_heads: Heads.
        env_name: Problem name.
        use_graph_context: Add the projected mean node embedding to the query.
        tanh_clipping: Logit clipping.
        context_embedding: Problem context embedder (step context).
        dynamic_embedding: Visited-flag key/value updates.
        pointer: :class:`PolyNetAttention`.
        project_node_embeddings: ``Linear(E -> 3E)``.
        project_fixed_context: ``Linear(E -> E)``.
    """

    def __init__(
        self,
        k: int,
        embed_dim: int = 128,
        poly_layer_dim: int = 256,
        num_heads: int = 8,
        env_name: str = "tsp",
        mask_inner: bool = True,
        out_bias: bool = False,
        linear_bias: bool = False,
        use_graph_context: bool = True,
        check_nan: bool = True,
        tanh_clipping: float = 10.0,
        **kwargs: Any,
    ) -> None:
        """Build the decoder (upstream defaults).

        Args:
            k: Number of strategies.
            embed_dim: Embedding dimension.
            poly_layer_dim: Hidden width of the strategy MLP.
            num_heads: Heads.
            env_name: Problem name (selects the context embedder).
            mask_inner: Mask the inner attention.
            out_bias: Bias of the glimpse projection.
            linear_bias: Bias of the key and graph-context projections.
            use_graph_context: Add the graph context to the query.
            check_nan: Raise on NaN logits.
            tanh_clipping: Logit clipping (0 disables).
            kwargs: Ignored (upstream ``encoder_type``).
        """
        super().__init__(embed_dim=embed_dim)
        self.k = k
        self.num_heads = num_heads
        self.env_name = env_name
        self.use_graph_context = use_graph_context
        self.tanh_clipping = tanh_clipping
        context = get_context_embedding(env_name, embed_dim=embed_dim)
        if getattr(context, "init_embed", None) is not None:
            context.init_embed = None  # only the step context is used; the encoder owns the init embedding
        self.context_embedding = context
        self.dynamic_embedding = get_dynamic_embedding("dynamic", embed_dim=embed_dim)
        self.pointer = PolyNetAttention(
            k=k,
            embed_dim=embed_dim,
            poly_layer_dim=poly_layer_dim,
            num_heads=num_heads,
            mask_inner=mask_inner,
            out_bias=out_bias,
            check_nan=check_nan,
        )
        self.project_node_embeddings = nn.Linear(embed_dim, 3 * embed_dim, bias=linear_bias)
        self.project_fixed_context = nn.Linear(embed_dim, embed_dim, bias=linear_bias)

    def pre_decoder_hook(
        self, td: TensorDictBase, env: Any, hidden: Any, num_starts: int = 1
    ) -> tuple[TensorDictBase, Any, PolyNetDecoderCache]:
        """Project the node embeddings once and expand them to every row.

        Args:
            td: State ``[B * S]``.
            env: Environment.
            hidden: Node embeddings ``[B, N, E]``.
            num_starts: Starts per instance (``S`` is recovered from the row counts either way).

        Returns:
            ``(td, env, cache)``.
        """
        embeddings = cast(torch.Tensor, hidden)
        solutions = solutions_per_instance(td.batch_size[0], embeddings.size(0))
        glimpse_key, glimpse_val, logit_key = self.project_node_embeddings(embeddings).chunk(3, dim=-1)
        if self.use_graph_context:
            graph_context = self.project_fixed_context(embeddings.mean(dim=1))
        else:
            graph_context = embeddings.new_zeros(embeddings.size(0), self.embed_dim)

        def expand(x: torch.Tensor) -> torch.Tensor:
            return x.repeat_interleave(solutions, dim=0) if solutions > 1 else x

        rows = td.batch_size[0]
        cache = PolyNetDecoderCache(
            node_embeddings=expand(embeddings),
            graph_context=expand(graph_context),
            glimpse_key=expand(glimpse_key),
            glimpse_val=expand(glimpse_val),
            logit_key=expand(logit_key),
            strategy_index=torch.arange(rows, device=embeddings.device) % solutions,
        )
        return td, env, cache

    def forward(
        self, td: TensorDictBase, cache: PolyNetDecoderCache, num_starts: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits of the next node.

        Args:
            td: State ``[B * S]``.
            cache: Output of :meth:`pre_decoder_hook`.
            num_starts: Unused.

        Returns:
            ``(logits [B * S, N], mask [B * S, N])`` with mask True = feasible.
        """
        step_context = self.context_embedding(cache.node_embeddings, td)
        if step_context.dim() == 2:
            step_context = step_context.unsqueeze(1)
        query = cache.graph_context.unsqueeze(1) + step_context
        key_dyn, val_dyn, logit_dyn = self.dynamic_embedding(td)
        mask = cast(torch.Tensor, td["action_mask"]).bool()
        logits = self.pointer(
            query=query,
            key=cache.glimpse_key + key_dyn,
            value=cache.glimpse_val + val_dyn,
            logit_key=(cache.logit_key + logit_dyn).unsqueeze(-2),
            attn_mask=mask,
            strategy_index=cache.strategy_index,
        )
        if logits.dim() == 3:
            logits = logits.squeeze(1)
        if self.tanh_clipping > 0:
            logits = torch.tanh(logits) * self.tanh_clipping
        return logits, mask


__all__ = ["PolyNetDecoder", "PolyNetDecoderCache"]
