"""Pointer Network decoder: an LSTM cell, glimpses and an additive pointer attention over the encoder outputs.

Adapted from WSmart-Route ``logic/src/models/subnets/decoders/ptr`` (``decoder.py``, ``pointer_attention.py``) and the
decoder state of ``logic/src/models/core/pointer_network/model.py`` (learned first input ``decoder_in_0``, LSTM
started from the encoder's final state). Model from "Pointer Networks" (2015, arXiv:1506.03134) with the glimpse and
``C * tanh`` logit clipping of "Neural Combinatorial Optimization with Reinforcement Learning" (2016,
arXiv:1611.09940).

Differences from upstream (interface level): upstream's decoder ran its own loop over a fixed number of steps and
masked only the nodes it had already chosen; here one call of :meth:`PointerNetworkDecoder.forward` is one step of
the shared loop of :class:`~src.models.nco.common.autoregressive.policy.AutoregressivePolicy`, the blocked nodes are
``~td["action_mask"]`` (so the environment's constraints apply), and the recurrent state ``(h, c)`` is carried in the
decoding cache (a dict, re-indexed by beam search). The input of a step is the embedding of the node chosen at the
previous step (``td["current_node"]``), or ``decoder_in_0`` at the first step, as upstream.

Multistart (new: upstream had no forced-start path): the shared loop still calls the decoder at step 0, so the LSTM
reads ``decoder_in_0`` and the log-probability of the forced start node under those logits enters the likelihood
(``decoder_in_0`` keeps receiving gradient). The sampled choice is replaced by the start node, whose embedding is then
the LSTM input of step 1.

Attributes:
    PointerAttention: Additive attention ``v^T tanh(W_q q + W_r r)``.
    PointerNetworkDecoder: The step decoder.

Example:
    >>> dec = PointerNetworkDecoder(embed_dim=128, hidden_dim=512)
    >>> td, env, cache = dec.pre_decoder_hook(td, env, encoder_output)
    >>> logits, mask = dec(td, cache)
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ..common.autoregressive import AutoregressiveDecoder
from ..common.decoding import repeat_hidden


class PointerAttention(nn.Module):
    """Additive attention of a query against a reference sequence.

    Attributes:
        use_tanh: Return ``C * tanh(u)`` instead of ``u``.
        project_query: ``Linear(dim -> dim)``.
        project_ref: ``Conv1d(dim, dim, 1)`` over the reference sequence.
        C: Clipping constant.
        v: Attention vector ``[dim]``.
    """

    def __init__(self, dim: int, use_tanh: bool = False, C: float = 10.0) -> None:
        """Build the attention.

        Args:
            dim: Query and reference dimension.
            use_tanh: Clip the logits with ``C * tanh``.
            C: Clipping constant.
        """
        super().__init__()
        self.use_tanh = use_tanh
        self.project_query = nn.Linear(dim, dim)
        self.project_ref = nn.Conv1d(dim, dim, 1, 1)
        self.C = C
        bound = 1.0 / math.sqrt(dim)
        self.v = nn.Parameter(torch.empty(dim).uniform_(-bound, bound))

    def forward(self, query: torch.Tensor, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Attention logits.

        Args:
            query: ``[B, dim]``.
            ref: ``[B, N, dim]`` (batch-first; upstream took ``[N, B, dim]``).

        Returns:
            Projected references ``[B, dim, N]`` and logits ``[B, N]``.
        """
        e = self.project_ref(ref.transpose(1, 2))  # [B, dim, N]
        q = self.project_query(query).unsqueeze(2)  # [B, dim, 1]
        u = torch.einsum("d,bdn->bn", self.v, torch.tanh(q + e))
        logits = self.C * torch.tanh(u) if self.use_tanh else u
        return e, logits


class PointerNetworkDecoder(AutoregressiveDecoder):
    """LSTM-cell pointer decoder with glimpses.

    Attributes:
        hidden_dim: LSTM hidden dimension.
        n_glimpses: Glimpses per step.
        mask_glimpses: Mask blocked nodes in the glimpses.
        mask_logits: Mask blocked nodes in the pointer logits.
        use_tanh: Clip the pointer logits.
        tanh_exploration: Clipping constant.
        decoder_in_0: Learned first decoder input ``[embed_dim]``.
        lstm: ``LSTMCell(embed_dim -> hidden_dim)``.
        pointer: Pointer attention (clipped).
        glimpse: Glimpse attention.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        hidden_dim: int = 512,
        tanh_clipping: float = 10.0,
        n_glimpses: int = 1,
        mask_inner: bool = True,
        mask_logits: bool = True,
        **kwargs: Any,
    ) -> None:
        """Build the decoder.

        Args:
            embed_dim: Node embedding dimension (LSTM input).
            hidden_dim: LSTM hidden dimension.
            tanh_clipping: Pointer clipping constant (0 disables, as upstream's ``use_tanh = C > 0``).
            n_glimpses: Glimpses per step (upstream 1).
            mask_inner: Mask blocked nodes in the glimpses.
            mask_logits: Mask blocked nodes in the pointer logits.
            kwargs: Ignored.
        """
        super().__init__(embed_dim=embed_dim)
        self.hidden_dim = hidden_dim
        self.n_glimpses = n_glimpses
        self.mask_glimpses = mask_inner
        self.mask_logits = mask_logits
        self.use_tanh = tanh_clipping > 0
        self.tanh_exploration = tanh_clipping
        std = 1.0 / math.sqrt(embed_dim)
        self.decoder_in_0 = nn.Parameter(torch.empty(embed_dim).uniform_(-std, std))
        self.lstm = nn.LSTMCell(embed_dim, hidden_dim)
        self.pointer = PointerAttention(hidden_dim, use_tanh=self.use_tanh, C=tanh_clipping)
        self.glimpse = PointerAttention(hidden_dim, use_tanh=False)

    def pre_decoder_hook(
        self, td: TensorDictBase, env: Any, hidden: Any, num_starts: int = 1
    ) -> tuple[TensorDictBase, Any, dict[str, torch.Tensor]]:
        """Build the decoding cache from the encoder output.

        Args:
            td: Reset state ``[B * num_starts]``.
            env: Environment.
            hidden: ``(embedded, enc_h, h_T, c_T)`` for the ``B`` instances.
            num_starts: Starts per instance.

        Returns:
            ``(td, env, cache)`` with cache keys ``embedded``, ``context``, ``h``, ``c`` (``[B * num_starts, ...]``).
        """
        embedded, enc_h, h_t, c_t = cast(tuple[torch.Tensor, ...], hidden)
        cache = {"embedded": embedded, "context": enc_h, "h": h_t, "c": c_t}
        return td, env, cast(dict[str, torch.Tensor], repeat_hidden(cache, num_starts))

    def calc_logits(
        self, x: torch.Tensor, h_in: tuple[torch.Tensor, torch.Tensor], blocked: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """One LSTM step, the glimpses and the pointer logits.

        Args:
            x: Decoder input ``[B, embed_dim]``.
            h_in: LSTM state ``(h, c)``.
            blocked: Blocked nodes ``[B, N]`` (True = blocked).
            context: Encoder outputs ``[B, N, hidden_dim]``.

        Returns:
            Logits ``[B, N]`` and the new LSTM state.
        """
        hy, cy = self.lstm(x, h_in)
        g_l = hy
        for _ in range(self.n_glimpses):
            ref, logits = self.glimpse(g_l, context)
            if self.mask_glimpses:
                logits = logits.masked_fill(blocked, float("-inf"))
            g_l = torch.bmm(ref, torch.softmax(logits, dim=1).unsqueeze(2)).squeeze(2)
        _, logits = self.pointer(g_l, context)
        if self.mask_logits:
            logits = logits.masked_fill(blocked, float("-inf"))
        return logits, (hy, cy)

    def forward(
        self, td: TensorDictBase, cache: dict[str, torch.Tensor], num_starts: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits of the next node; advances the LSTM state stored in ``cache``.

        Args:
            td: Current state ``[B']``.
            cache: Decoding cache (updated in place: ``h``, ``c``).
            num_starts: Unused.

        Returns:
            ``(logits [B', N], mask [B', N])`` (mask True = feasible).
        """
        feasible = cast(torch.Tensor, td["action_mask"]).bool()
        embedded = cache["embedded"]
        current = cast(torch.Tensor, td["current_node"]).reshape(-1)
        previous = embedded.gather(1, current.view(-1, 1, 1).expand(-1, 1, embedded.size(-1))).squeeze(1)
        first = (cast(torch.Tensor, td["i"]).reshape(-1) == 0).unsqueeze(-1)
        x = torch.where(first, self.decoder_in_0.unsqueeze(0).expand_as(previous), previous)
        logits, (h, c) = self.calc_logits(x, (cache["h"], cache["c"]), ~feasible, cache["context"])
        cache["h"], cache["c"] = h, c
        return logits, feasible


__all__ = ["PointerAttention", "PointerNetworkDecoder"]
