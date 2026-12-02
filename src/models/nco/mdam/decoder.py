"""MDAM multi-path step decoder: ``P`` decoder paths with their own parameters share one encoder.

Adapted from WSmart-Route ``logic/src/models/subnets/decoders/mdam/decoder.py`` (``MDAMDecoder``) and
``decoders/mdam/path.py`` (``MDAMPath``). Paper: "Multi-Decoder Attention Model with Embedding Glimpse for Solving
Vehicle Routing Problems" (AAAI 2021, arXiv:2012.10638).

Each path has its own context embedding and projections. At every step a path forms the query
``project_fixed_context(mean node embedding) + context(h, state)``, adds the shared dynamic (visited-flag) updates
to its keys and values, and returns clipped, masked log-probabilities (:func:`compute_mdam_logits`). Every
``eg_step_gap`` steps the node embeddings are recomputed with the encoder's embedding glimpse
(:meth:`MDAMGraphAttentionEncoder.change`) over the nodes still feasible in that row. The decoder also computes
the diversity term: the mean pairwise KL divergence between the paths' first-step distributions.

Differences from upstream (interface level):

* All paths are decoded together by the shared loop of
  :class:`~src.models.nco.common.autoregressive.policy.AutoregressivePolicy`: the state has ``B * P`` rows and row
  ``b * P + p`` is path ``p`` of instance ``b`` (see :mod:`src.models.nco.subnets.decoders.multi_solution`).
  Upstream decoded the paths one after another with its own loop.
* The dynamic key/value updates (``[B, N, E]``) are split into heads before being added to the head-shaped
  glimpse keys and values. Upstream added them unsplit, which only broadcasts when the updates are scalars.
* Unused upstream parameters are left out: ``MDAMDecoder.W_placeholder`` and ``MDAMPath.project_step_context``
  were never read, and the init-embedding module inside each path's context embedder is dropped because only its
  step-context part is used.
* The KL term is exposed through :meth:`MDAMDecoder.pop_kl_divergence` (the policy returns it as
  ``kl_divergence``).

Attributes:
    MDAMDecoderCache: Per-path caches plus the embedding-glimpse inputs.
    MDAMPath: One decoder path.
    MDAMDecoder: All paths.

Example:
    >>> dec = MDAMDecoder(env_name="tsp", embed_dim=32, num_heads=4, num_paths=3)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ....exceptions import ConfigurationError
from ..common.autoregressive.decoder import AutoregressiveDecoder
from ..subnets.decoders.common import AttentionDecoderCache
from ..subnets.decoders.multi_solution import solutions_per_instance
from ..subnets.embeddings import get_context_embedding, get_dynamic_embedding
from .attention import compute_mdam_logits


@dataclass
class MDAMDecoderCache:
    """Decoding cache of the MDAM paths.

    Attributes:
        paths: One :class:`AttentionDecoderCache` per path, each over the ``B`` instances.
        attn: Last encoder layer's attention weights ``[H, B, N, N]``.
        values: Its values ``[H, B, N, E]``.
        h_old: Its input ``[B, N, E]``.
        num_paths: ``P``.
        change: The encoder's embedding-glimpse function (None disables re-encoding).
    """

    paths: list[AttentionDecoderCache]
    attn: torch.Tensor
    values: torch.Tensor
    h_old: torch.Tensor
    num_paths: int
    change: Any = field(default=None)


class MDAMPath(nn.Module):
    """One decoder path.

    Attributes:
        embed_dim: Embedding dimension.
        num_heads: Heads.
        tanh_clipping: Logit clipping.
        mask_inner: Mask the glimpse attention.
        mask_logits: Mask the logits.
        context_embedding: Problem context embedder (step context only).
        project_node_embeddings: ``Linear(E -> 3E)`` (glimpse key, glimpse value, logit key).
        project_fixed_context: ``Linear(E -> E)`` of the mean node embedding.
        project_out: ``Linear(E -> E)`` of the glimpse.
    """

    def __init__(
        self,
        embed_dim: int,
        env_name: str,
        num_heads: int,
        tanh_clipping: float = 10.0,
        mask_inner: bool = True,
        mask_logits: bool = True,
    ) -> None:
        """Build the path.

        Args:
            embed_dim: Embedding dimension.
            env_name: Problem name (selects the registered context embedder).
            num_heads: Heads.
            tanh_clipping: Logit clipping (0 disables).
            mask_inner: Mask the glimpse attention.
            mask_logits: Mask the logits.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.tanh_clipping = tanh_clipping
        self.mask_inner = mask_inner
        self.mask_logits = mask_logits
        context = get_context_embedding(env_name, embed_dim=embed_dim)
        if getattr(context, "init_embed", None) is not None:
            context.init_embed = None  # only the step context is used; the encoder owns the init embedding
        self.context_embedding = context
        self.project_node_embeddings = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.project_fixed_context = nn.Linear(embed_dim, embed_dim, bias=False)
        self.project_out = nn.Linear(embed_dim, embed_dim, bias=False)

    def _make_heads(self, v: torch.Tensor) -> torch.Tensor:
        """``[B, 1, N, E] -> [H, B, 1, N, E / H]``.

        Args:
            v: ``[B, 1, N, E]``.

        Returns:
            Head-split tensor.
        """
        batch_size, steps, graph_size, _ = v.size()
        return v.view(batch_size, steps, graph_size, self.num_heads, -1).permute(3, 0, 1, 2, 4)

    def precompute(self, h_embed: torch.Tensor) -> AttentionDecoderCache:
        """Project the node embeddings once.

        Args:
            h_embed: ``[B, N, E]``.

        Returns:
            Cache with ``graph_context [B, 1, E]``, head-split glimpse keys/values and logit keys ``[B, 1, N, E]``.
        """
        fixed_context = self.project_fixed_context(h_embed.mean(dim=1))[:, None, :]
        glimpse_key, glimpse_val, logit_key = self.project_node_embeddings(h_embed[:, None, :, :]).chunk(3, dim=-1)
        return AttentionDecoderCache(
            node_embeddings=h_embed,
            graph_context=fixed_context,
            glimpse_key=self._make_heads(glimpse_key),
            glimpse_val=self._make_heads(glimpse_val),
            logit_key=logit_key.contiguous(),
        )

    def get_logprobs(
        self,
        fixed: AttentionDecoderCache,
        td: TensorDictBase,
        dynamic_embed: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Log-probabilities of the next node.

        Args:
            fixed: Output of :meth:`precompute` for the same rows as ``td``.
            td: State ``[B]``.
            dynamic_embed: Dynamic updates ``(glimpse_key, glimpse_val, logit_key)``, ``[B, N, E]`` each or
                scalars.

        Returns:
            ``[B, 1, N]``.
        """
        step_context = self.context_embedding(fixed.node_embeddings, td)
        if step_context.dim() == 2:
            step_context = step_context.unsqueeze(1)
        query = fixed.graph_context + step_context if fixed.graph_context is not None else step_context
        key_dyn, val_dyn, logit_dyn = dynamic_embed
        if key_dyn.dim() == 3:
            key_dyn = self._make_heads(key_dyn.unsqueeze(1))
            val_dyn = self._make_heads(val_dyn.unsqueeze(1))
            logit_dyn = logit_dyn.unsqueeze(1)
        assert fixed.glimpse_key is not None and fixed.glimpse_val is not None and fixed.logit_key is not None
        log_p, _ = compute_mdam_logits(
            query=query,
            glimpse_key=fixed.glimpse_key + key_dyn,
            glimpse_val=fixed.glimpse_val + val_dyn,
            logit_key=fixed.logit_key + logit_dyn,
            mask=cast(torch.Tensor, td["action_mask"]).bool(),
            num_heads=self.num_heads,
            project_out=self.project_out,
            tanh_clipping=self.tanh_clipping,
            mask_inner=self.mask_inner,
            mask_logits=self.mask_logits,
        )
        return log_p


class MDAMDecoder(AutoregressiveDecoder):
    """``num_paths`` decoder paths sharing a dynamic embedding.

    Attributes:
        num_heads: Heads.
        num_paths: Paths ``P``.
        env_name: Problem name.
        eg_step_gap: Embedding-glimpse period in steps.
        tanh_clipping: Logit clipping.
        dynamic_embedding: Visited-flag key/value updates (shared by the paths).
        paths: The paths.
    """

    paths: nn.ModuleList

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 8,
        num_paths: int = 5,
        env_name: str = "tsp",
        mask_inner: bool = True,
        mask_logits: bool = True,
        eg_step_gap: int = 200,
        tanh_clipping: float = 10.0,
        **kwargs: Any,
    ) -> None:
        """Build the paths (upstream defaults).

        Args:
            embed_dim: Embedding dimension.
            num_heads: Heads.
            num_paths: Decoder paths.
            env_name: Problem name.
            mask_inner: Mask the glimpse attention.
            mask_logits: Mask the logits.
            eg_step_gap: Re-encode with the embedding glimpse every ``eg_step_gap`` steps (from step 2 on).
            tanh_clipping: Logit clipping.
            kwargs: Ignored (upstream ``train_strategy`` / ``val_strategy`` / ``test_strategy``).

        Raises:
            ConfigurationError: If ``num_paths < 1`` or ``eg_step_gap < 1``.
        """
        super().__init__(embed_dim=embed_dim)
        if num_paths < 1 or eg_step_gap < 1:
            raise ConfigurationError(f"num_paths and eg_step_gap must be >= 1, got {num_paths}, {eg_step_gap}")
        self.num_heads = num_heads
        self.num_paths = num_paths
        self.env_name = env_name
        self.eg_step_gap = eg_step_gap
        self.tanh_clipping = tanh_clipping
        self.dynamic_embedding = get_dynamic_embedding("dynamic", embed_dim=embed_dim)
        self.paths = nn.ModuleList(
            [MDAMPath(embed_dim, env_name, num_heads, tanh_clipping, mask_inner, mask_logits) for _ in range(num_paths)]
        )
        self._kl_divergence: torch.Tensor | None = None

    def path(self, index: int) -> MDAMPath:
        """Path ``index``.

        Args:
            index: Path index.

        Returns:
            The path.
        """
        return cast(MDAMPath, self.paths[index])

    def pop_kl_divergence(self) -> torch.Tensor | None:
        """The KL term of the last :meth:`pre_decoder_hook` (cleared after reading).

        Returns:
            Scalar tensor or None.
        """
        kl, self._kl_divergence = self._kl_divergence, None
        return kl

    def initial_kl_divergence(self, td: TensorDictBase, h: torch.Tensor) -> torch.Tensor:
        """Mean pairwise ``KL(p_i || p_j)`` of the paths' first-step distributions.

        Args:
            td: Initial state ``[B]``.
            h: Node embeddings ``[B, N, E]``.

        Returns:
            Scalar (0 with one path).
        """
        if self.num_paths <= 1:
            return torch.zeros((), device=h.device)
        dynamic = self.dynamic_embedding(td)
        outputs = [
            torch.clamp(self.path(p).get_logprobs(self.path(p).precompute(h), td, dynamic), min=-1e9)[:, 0, :]
            for p in range(self.num_paths)
        ]
        kls = [
            torch.sum(torch.exp(outputs[i]) * (outputs[i] - outputs[j]), dim=-1)
            for i in range(self.num_paths)
            for j in range(self.num_paths)
            if i != j
        ]
        return torch.stack(kls, dim=0).mean()

    def pre_decoder_hook(
        self, td: TensorDictBase, env: Any, hidden: Any, num_starts: int = 1
    ) -> tuple[TensorDictBase, Any, MDAMDecoderCache]:
        """Precompute every path and the KL term.

        Args:
            td: State ``[B * P]`` (row ``b * P + p`` is path ``p`` of instance ``b``).
            env: Environment.
            hidden: Encoder output ``(h, graph_embed, attn, V, h_old)`` for the ``B`` instances, optionally
                followed by the encoder's ``change`` function.
            num_starts: Must be 1 (the paths replace multistart).

        Returns:
            ``(td, env, cache)``.

        Raises:
            ConfigurationError: If the rows are not ``B * num_paths`` or ``num_starts > 1``.
        """
        h, _, attn, values, h_old = hidden[:5]
        change = hidden[5] if len(hidden) > 5 else None
        if num_starts > 1:
            raise ConfigurationError("MDAM decodes its paths instead of forced multistart rows")
        if solutions_per_instance(td.batch_size[0], h.size(0)) != self.num_paths:
            raise ConfigurationError(f"MDAM expects {self.num_paths} rows per instance, got {td.batch_size[0]}")
        first_rows = torch.arange(0, td.batch_size[0], self.num_paths, device=td.device)
        self._kl_divergence = self.initial_kl_divergence(cast(TensorDictBase, td[first_rows]), h)
        cache = MDAMDecoderCache(
            paths=[self.path(p).precompute(h) for p in range(self.num_paths)],
            attn=attn,
            values=values,
            h_old=h_old,
            num_paths=self.num_paths,
            change=change,
        )
        return td, env, cache

    def forward(
        self, td: TensorDictBase, cache: MDAMDecoderCache, num_starts: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Log-probabilities of every path's next node.

        Args:
            td: State ``[B * P]``.
            cache: Output of :meth:`pre_decoder_hook`.
            num_starts: Unused.

        Returns:
            ``(log_probs [B * P, N], mask [B * P, N])`` with mask True = feasible.
        """
        rows = td.batch_size[0]
        step = int(cast(torch.Tensor, td["i"]).reshape(-1)[0])
        reencode = cache.change is not None and step > 1 and step % self.eg_step_gap == 0
        dynamic = self.dynamic_embedding(td)
        per_path: list[torch.Tensor] = []
        for p in range(self.num_paths):
            index = torch.arange(p, rows, self.num_paths, device=td.device)
            path_td = cast(TensorDictBase, td[index])
            if reencode:
                h, _ = cache.change(cache.attn, cache.values, cache.h_old, cast(torch.Tensor, path_td["action_mask"]))
                cache.paths[p] = self.path(p).precompute(h)
            path_dynamic = tuple(d[index] if d.dim() > 0 else d for d in dynamic)
            log_p = self.path(p).get_logprobs(
                cache.paths[p], path_td, cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor], path_dynamic)
            )
            per_path.append(log_p[:, 0, :])
        # per_path[p][b] belongs to row b * P + p
        out = torch.stack(per_path, dim=1).reshape(rows, -1)
        return out, cast(torch.Tensor, td["action_mask"]).bool()


__all__ = ["MDAMDecoder", "MDAMDecoderCache", "MDAMPath"]
