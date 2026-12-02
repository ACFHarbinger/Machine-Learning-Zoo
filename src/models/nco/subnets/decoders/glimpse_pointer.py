"""Attention-model step decoder: multi-head glimpse, then a mean-over-heads pointer with tanh clipping.

Adapted from WSmart-Route ``logic/src/models/subnets/decoders/glimpse`` (``attention.py``, ``decoder.py``,
``decoder_logits.py``) as used by ``AttentionModelPolicy`` ("Attention, Learn to Solve Routing Problems!", 2019,
arXiv:1803.08475). Upstream's simplifications of the paper are kept:

* precompute (once per instance): ``glimpse_key, glimpse_val, logit_key = Linear(E, 3E)(node_embeddings)``, each
  split into ``H`` heads of size ``d = E / H``;
* per step: ``query = project_step_context(context_embedding(node_embeddings, state))``; a multi-head glimpse of the
  query over the glimpse keys (infeasible nodes masked when ``mask_inner``); the glimpse is **not** re-projected;
* logits: per head ``glimpse_h . logit_key_h / sqrt(d)``, **averaged over the heads**, then ``C * tanh(.)``.

Step context (same rule as upstream): upstream's context-embedding registry only held its waste-collection problems,
so for routing problems it used the current-node embedding followed by a learned ``Linear(E, E, bias=False)``. Here,
when the zoo context of the problem has no state features (tsp: the bare current-node embedding) that learned query
projection is added; for cvrp, op and pctsp the zoo context appends the remaining capacity / length budget / prize
still required and projects with its own linear map, so the query projection is the identity (an interface-level
deviation: upstream's fallback ignored those state features).

With ``moe_kwargs`` the glimpse is a
:class:`~src.models.nco.subnets.modules.pointer_attn_moe.PointerAttnMoE` (the decoder MoE of MVMoE,
arXiv:2405.01029): its own attention module, an MoE projection of the glimpse and single-head logits scaled by
``1/sqrt(E)``, as in upstream's module; the same tanh clipping is applied. It lives in the shared
``subnets/decoders`` so the MoE and the temporal attention models use one decoder.

Mask convention: the decoder returns ``td["action_mask"]`` (True = feasible); the glimpse attention inverts it.

Attributes:
    GlimpsePointerDecoder: The step decoder.

Example:
    >>> dec = GlimpsePointerDecoder("tsp", embed_dim=16, n_heads=2)
    >>> td, env, cache = dec.pre_decoder_hook(td, env, node_embeddings)
    >>> logits, mask = dec(td, cache)
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from .....exceptions import ConfigurationError
from ...common.autoregressive.decoder import AutoregressiveDecoder
from ...common.decoding import repeat_hidden
from ..embeddings import get_context_embedding
from ..modules.pointer_attn_moe import PointerAttnMoE
from .common import AttentionDecoderCache

MOE_DECODER_KEYS = ("num_experts", "k", "noisy_gating")


class GlimpsePointerDecoder(AutoregressiveDecoder):
    """Glimpse + pointer decoder of the attention model, optionally with the MVMoE decoder MoE.

    Attributes:
        env_name: Problem name (selects the context embedding).
        n_heads: Glimpse heads.
        tanh_clipping: Logit clipping (0 disables).
        mask_inner: Mask infeasible nodes in the glimpse attention.
        context_embedding: Step context ``(node_embeddings, state) -> [B, 1, E]``.
        project_node_embeddings: ``E -> 3E`` keys/values/logit keys.
        project_step_context: ``Linear(E, E)`` when the context has no state features, else identity.
        pointer_moe: MoE pointer (MoE decoder), else None.
    """

    def __init__(
        self,
        env_name: str,
        embed_dim: int = 128,
        n_heads: int = 8,
        tanh_clipping: float = 10.0,
        mask_inner: bool = True,
        moe_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the decoder.

        Args:
            env_name: Problem name.
            embed_dim: Model dimension.
            n_heads: Glimpse heads.
            tanh_clipping: Logit clipping.
            mask_inner: Mask infeasible nodes in the glimpse.
            moe_kwargs: Decoder MoE options (``num_experts``, ``k``, ``noisy_gating``; other keys such as upstream's
                ``light_version`` are ignored). None: the standard decoder.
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
        self.context_embedding = get_context_embedding(env_name, embed_dim)
        self.project_node_embeddings = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        if isinstance(getattr(self.context_embedding, "project_step_context", None), nn.Identity):
            # Bare current-node context: learn the query as upstream's fallback does.
            self.project_step_context: nn.Module = nn.Linear(embed_dim, embed_dim, bias=False)
        else:
            self.project_step_context = nn.Identity()
        self.pointer_moe: PointerAttnMoE | None = None
        if moe_kwargs is not None:
            options = {key: moe_kwargs[key] for key in MOE_DECODER_KEYS if key in moe_kwargs}
            self.pointer_moe = PointerAttnMoE(embed_dim, n_heads, mask_inner=mask_inner, **options)

    def pre_decoder_hook(
        self, td: TensorDictBase, env: Any, hidden: Any, num_starts: int = 1
    ) -> tuple[TensorDictBase, Any, AttentionDecoderCache]:
        """Project the node embeddings once, then expand for multistart.

        Args:
            td: Reset state ``[B * num_starts]``.
            env: Environment.
            hidden: Node embeddings ``[B, N, E]``.
            num_starts: Starts per instance.

        Returns:
            ``(td, env, cache)``.
        """
        node_embeddings = cast(torch.Tensor, hidden)
        glimpse_key, glimpse_val, logit_key = self.project_node_embeddings(node_embeddings).chunk(3, dim=-1)
        cache = AttentionDecoderCache(
            node_embeddings=node_embeddings, glimpse_key=glimpse_key, glimpse_val=glimpse_val, logit_key=logit_key
        )
        return td, env, repeat_hidden(cache, num_starts)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, N, E] -> [B, H, N, E / H]``.

        Args:
            x: ``[B, N, E]``.

        Returns:
            ``[B, H, N, E / H]``.
        """
        batch, num_nodes, embed_dim = x.shape
        return x.view(batch, num_nodes, self.n_heads, embed_dim // self.n_heads).transpose(1, 2)

    def _pointer_logits(
        self, query: torch.Tensor, cache: AttentionDecoderCache, feasible: torch.Tensor
    ) -> torch.Tensor:
        """Glimpse, then the mean over the heads of the pointer compatibilities (upstream ``one_to_many_logits``).

        Args:
            query: ``[B, 1, E]``.
            cache: Decoder cache.
            feasible: ``[B, N]`` (True = feasible).

        Returns:
            Unclipped logits ``[B, 1, N]``.
        """
        head_dim = self.embed_dim // self.n_heads
        q = self._heads(query)  # [B, H, 1, d]
        k = self._heads(cast(torch.Tensor, cache.glimpse_key))  # [B, H, N, d]
        v = self._heads(cast(torch.Tensor, cache.glimpse_val))
        logit_k = self._heads(cast(torch.Tensor, cache.logit_key))
        compat = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)  # [B, H, 1, N]
        if self.mask_inner:
            compat = compat.masked_fill(~feasible[:, None, None, :], float("-inf"))
        glimpse = torch.matmul(torch.softmax(compat, dim=-1), v)  # [B, H, 1, d]
        logits = torch.matmul(glimpse, logit_k.transpose(-2, -1)) / math.sqrt(head_dim)  # [B, H, 1, N]
        return logits.mean(dim=1)

    def forward(
        self, td: TensorDictBase, cache: AttentionDecoderCache, num_starts: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits of the next node.

        Args:
            td: Current state ``[B * S]``.
            cache: Output of :meth:`pre_decoder_hook`.
            num_starts: Starts per instance.

        Returns:
            ``(logits [B*S, N], mask [B*S, N])`` (mask True = feasible).
        """
        feasible = cast(torch.Tensor, td["action_mask"]).bool()
        query = self.project_step_context(self.context_embedding(cache.node_embeddings, td))  # [B, 1, E]
        logit_key = cast(torch.Tensor, cache.logit_key)
        if self.pointer_moe is not None:
            logits = self.pointer_moe(query, cache.node_embeddings, cache.node_embeddings, logit_key, feasible)
        else:
            logits = self._pointer_logits(query, cache, feasible)
        logits = logits.squeeze(1)
        if self.tanh_clipping > 0:
            logits = self.tanh_clipping * torch.tanh(logits)
        return logits, feasible


__all__ = ["GlimpsePointerDecoder"]
