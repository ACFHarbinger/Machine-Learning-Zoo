"""PolyNet policy: an attention-model encoder and a decoder conditioned on ``K`` binary strategy vectors.

Adapted from WSmart-Route ``logic/src/models/core/polynet/policy.py`` (``PolyNetPolicy``) and ``model.py``
(``PolyNet``). Paper: "PolyNet: Learning Diverse Solution Strategies for Neural Combinatorial Optimization"
(2024, arXiv:2402.14048).

Supported environments: the problems with registered init and context embeddings (``tsp``, ``cvrp``, ``op``,
``pctsp``).

Decoding (``num_starts = S``):

* ``strategy="greedy"`` / ``"sampling"`` with ``S > 1``: ``S`` solutions per instance without forced first moves,
  solution ``s`` conditioned on strategy vector ``s mod K`` (rows ``B * S``, row ``b * S + s``). The encoder runs
  once per instance. This is how PolyNet trains (``S = K``, sampling) and infers (``S`` solutions, best kept).
* ``"multistart_greedy"`` / ``"multistart_sampling"``: the foundation's POMO multistart (each start forced to a
  different first node), start ``s`` also conditioned on vector ``s mod K``.
* ``S = 1``: one solution with strategy vector 0.
* Beam search is not part of PolyNet and raises :class:`~src.exceptions.ConfigurationError`.

Differences from upstream (interface level): upstream's ``forward`` took a ``phase`` and picked
``{phase}_strategy``; here ``strategy`` is explicit (``phase`` is accepted and used only when ``strategy`` is None).
Upstream's decoder ignored ``num_starts``, so it decoded a single solution per instance; see
:mod:`src.models.nco.polynet.decoder` for the decoder-level changes. The encoder (upstream
``GraphAttentionEncoder``) is the foundation's equivalent
:class:`~src.models.nco.subnets.encoders.common.MultiHeadAttentionEncoder`.

Attributes:
    PolyNetEncoder: Init embedding plus attention encoder.
    PolyNetPolicy: The policy (registered as ``"nco_polynet"``).

Example:
    >>> policy = PolyNetPolicy(k=8, env_name="tsp", embed_dim=64, num_encoder_layers=2)
    >>> out = policy(env.reset(instances), env, strategy="sampling", num_starts=8)   # rows B * 8
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ....exceptions import ConfigurationError
from ...registry import register_model
from ..common.autoregressive.encoder import AutoregressiveEncoder
from ..common.autoregressive.policy import AutoregressivePolicy
from ..subnets.decoders.multi_solution import MultiSolutionPolicyMixin
from ..subnets.embeddings import get_init_embedding
from ..subnets.encoders.common import MultiHeadAttentionEncoder
from ..subnets.modules import NormalizationConfig
from .decoder import PolyNetDecoder


class PolyNetEncoder(AutoregressiveEncoder):
    """Problem init embedding followed by a graph encoder.

    Attributes:
        init_embedding: ``td -> [B, N, E]``.
        encoder: ``[B, N, E] -> [B, N, E]``.
    """

    def __init__(self, init_embedding: nn.Module, encoder: nn.Module, embed_dim: int) -> None:
        """Wrap the modules.

        Args:
            init_embedding: Problem init embedding.
            encoder: Graph encoder on the embeddings.
            embed_dim: Embedding dimension.
        """
        super().__init__(embed_dim=embed_dim)
        self.init_embedding = init_embedding
        self.encoder = encoder

    def forward(self, td: TensorDictBase, **kwargs: Any) -> torch.Tensor:
        """Encode.

        Args:
            td: Reset state ``[B]``.
            kwargs: Ignored.

        Returns:
            Node embeddings ``[B, N, E]``.
        """
        return cast(torch.Tensor, self.encoder(self.init_embedding(td)))


@register_model("nco_polynet")
class PolyNetPolicy(MultiSolutionPolicyMixin, AutoregressivePolicy):
    """Strategy-conditioned attention policy.

    Attributes:
        k: Number of strategies.
        temperature: Default sampling temperature (passed to the decoding strategy).
        tanh_clipping: Logit clipping of the decoder.
        train_strategy, val_strategy, test_strategy: Strategies per ``phase``.
    """

    decoder: PolyNetDecoder

    def __init__(
        self,
        k: int = 128,
        encoder: nn.Module | None = None,
        embed_dim: int = 128,
        num_encoder_layers: int = 6,
        num_heads: int = 8,
        normalization: str = "instance",
        feedforward_hidden: int = 512,
        env_name: str = "tsp",
        temperature: float = 1.0,
        tanh_clipping: float = 10.0,
        mask_logits: bool = True,
        train_strategy: str = "sampling",
        val_strategy: str = "sampling",
        test_strategy: str = "sampling",
        dropout_rate: float = 0.1,
        seed: int = 42,
        device: str | torch.device = "cpu",
        **decoder_kwargs: Any,
    ) -> None:
        """Build the policy (upstream defaults; upstream's default problem was waste collection).

        Args:
            k: Number of strategies.
            encoder: Optional graph encoder on the init embeddings (``[B, N, E] -> [B, N, E]``).
            embed_dim: Embedding dimension.
            num_encoder_layers: Encoder layers.
            num_heads: Attention heads.
            normalization: Encoder norm type.
            feedforward_hidden: Encoder feed-forward hidden dimension.
            env_name: Problem name.
            temperature: Default sampling temperature.
            tanh_clipping: Logit clipping (0 disables).
            mask_logits: Mask infeasible logits (kept for the upstream signature; the shared loop always masks).
            train_strategy: Strategy of ``phase="train"``.
            val_strategy: Strategy of ``phase="val"``.
            test_strategy: Strategy of ``phase="test"``.
            dropout_rate: Encoder output dropout (upstream graph attention encoder default 0.1).
            seed: Seed of the sampling generator.
            device: Device of the sampling generator.
            decoder_kwargs: :class:`PolyNetDecoder` options (``poly_layer_dim``, ``use_graph_context``, ...).
        """
        if encoder is None:
            encoder = MultiHeadAttentionEncoder(
                n_heads=num_heads,
                embed_dim=embed_dim,
                n_layers=num_encoder_layers,
                feed_forward_hidden=feedforward_hidden,
                norm_config=NormalizationConfig(norm_type=normalization),
                dropout_rate=dropout_rate,
            )
        decoder_kwargs.pop("encoder_type", None)
        decoder = PolyNetDecoder(
            k=k,
            embed_dim=embed_dim,
            num_heads=num_heads,
            env_name=env_name,
            tanh_clipping=tanh_clipping,
            **decoder_kwargs,
        )
        super().__init__(
            encoder=PolyNetEncoder(get_init_embedding(env_name, embed_dim), encoder, embed_dim),
            decoder=decoder,
            env_name=env_name,
            embed_dim=embed_dim,
            seed=seed,
            device=device,
        )
        self.k = k
        self.temperature = temperature
        self.tanh_clipping = tanh_clipping
        self.mask_logits = mask_logits
        self.train_strategy = train_strategy
        self.val_strategy = val_strategy
        self.test_strategy = test_strategy

    def forward(
        self,
        td: TensorDictBase,
        env: Any = None,
        strategy: str | None = None,
        num_starts: int = 1,
        select_best: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Decode ``num_starts`` strategy-conditioned solutions per instance.

        Args:
            td: Reset state ``[B]``.
            env: Environment.
            strategy: ``"greedy"``, ``"sampling"``, ``"multistart_greedy"`` or ``"multistart_sampling"`` (None: the
                strategy of ``phase``).
            num_starts: Solutions per instance.
            select_best: Keep the best solution of each instance.
            kwargs: :meth:`AutoregressivePolicy.forward` options; ``phase`` (``"train"`` / ``"val"`` / ``"test"``)
                and ``return_actions`` are accepted for the upstream signature.

        Returns:
            Policy output with ``B * num_starts`` rows (``B`` with ``select_best``).

        Raises:
            ConfigurationError: For beam search.
        """
        phase = kwargs.pop("phase", "train")
        kwargs.pop("return_actions", None)
        if strategy is None:
            strategy = cast(str, getattr(self, f"{phase}_strategy"))
        if strategy == "beam_search":
            raise ConfigurationError("PolyNet decodes strategy-conditioned solutions; beam search is not supported")
        kwargs.setdefault("temperature", self.temperature)
        if strategy.startswith("multistart") or num_starts <= 1:
            return AutoregressivePolicy.forward(
                self, td, env, strategy=strategy, num_starts=num_starts, select_best=select_best, **kwargs
            )
        return self.decode_solutions(td, env, strategy, num_starts, select_best=select_best, **kwargs)


__all__ = ["PolyNetEncoder", "PolyNetPolicy"]
