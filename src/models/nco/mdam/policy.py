"""MDAM policy: one attention encoder, ``num_paths`` decoder paths, one solution per path.

Adapted from WSmart-Route ``logic/src/models/core/mdam/policy.py`` (``MDAMPolicy``). Paper: "Multi-Decoder
Attention Model with Embedding Glimpse for Solving Vehicle Routing Problems" (AAAI 2021, arXiv:2012.10638).

Supported environments: the problems with registered init and context embeddings (``tsp``, ``cvrp``, ``op``,
``pctsp``).

Output (see :mod:`~src.models.nco.common.policy_contract`): ``num_starts`` selects the shape.

* ``num_starts=num_paths``: every path's solution, rows ``B * P`` (row ``b * P + p`` is path ``p`` of instance
  ``b``). Training uses this (:class:`~src.pipeline.nco.mdam.MDAM`).
* ``num_starts=1`` (default): the best path of each instance, rows ``B``. This is MDAM inference, and it is what
  the rollout baseline and ``evaluate_policy(strategy="greedy")`` get, i.e. upstream's patched
  ``mdam_rollout`` (maximum reward over the paths).

The output also holds ``kl_divergence`` (scalar), the mean pairwise KL divergence between the paths' first-step
distributions, which the MDAM loss rewards.

Differences from upstream (interface level): upstream's ``forward`` returned ``reward`` / ``log_likelihood`` as
``[B, P]`` and only path 0's actions; here every path's actions are returned in the contract's row layout.
``strategy`` may be ``"greedy"`` or ``"sampling"`` (or another single-start strategy); multistart and beam search
are not part of MDAM and raise :class:`~src.exceptions.ConfigurationError`.

Attributes:
    MDAMPolicy: The policy (registered as ``"nco_mdam"``).

Example:
    >>> policy = MDAMPolicy(env_name="tsp", embed_dim=64, num_paths=3)
    >>> out = policy(env.reset(instances), env, strategy="sampling", num_starts=3)   # rows B * 3
"""

from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDictBase

from ....exceptions import ConfigurationError
from ...registry import register_model
from ..common.autoregressive.policy import AutoregressivePolicy
from ..subnets.decoders.multi_solution import MultiSolutionPolicyMixin
from ..subnets.embeddings import get_init_embedding
from .decoder import MDAMDecoder
from .encoder import MDAMGraphAttentionEncoder


@register_model("nco_mdam")
class MDAMPolicy(MultiSolutionPolicyMixin, AutoregressivePolicy):
    """Multi-decoder attention model.

    Attributes:
        encoder: :class:`MDAMGraphAttentionEncoder` (holds the problem init embedding).
        decoder: :class:`MDAMDecoder`.
        num_paths: Decoder paths ``P``.
        train_strategy, val_strategy, test_strategy: Default strategies per phase (upstream attributes).
    """

    encoder: MDAMGraphAttentionEncoder
    decoder: MDAMDecoder

    def __init__(
        self,
        encoder: MDAMGraphAttentionEncoder | None = None,
        decoder: MDAMDecoder | None = None,
        embed_dim: int = 128,
        env_name: str = "tsp",
        num_encoder_layers: int = 3,
        num_heads: int = 8,
        num_paths: int = 5,
        normalization: str = "batch",
        feed_forward_hidden: int = 512,
        train_strategy: str = "sampling",
        val_strategy: str = "greedy",
        test_strategy: str = "greedy",
        seed: int = 42,
        device: str | torch.device = "cpu",
        **decoder_kwargs: Any,
    ) -> None:
        """Build the policy (upstream defaults; upstream's default problem was waste collection).

        Args:
            encoder: Optional encoder (default: MDAM graph attention encoder with ``env_name``'s init embedding).
            decoder: Optional decoder.
            embed_dim: Embedding dimension.
            env_name: Problem name.
            num_encoder_layers: Encoder layers.
            num_heads: Attention heads.
            num_paths: Decoder paths.
            normalization: Encoder norm type.
            feed_forward_hidden: Encoder feed-forward hidden dimension.
            train_strategy: Training strategy.
            val_strategy: Validation strategy.
            test_strategy: Test strategy.
            seed: Seed of the sampling generator.
            device: Device of the sampling generator.
            decoder_kwargs: :class:`MDAMDecoder` options (``eg_step_gap``, ``tanh_clipping``, ``mask_inner``,
                ``mask_logits``).
        """
        if encoder is None:
            encoder = MDAMGraphAttentionEncoder(
                num_heads=num_heads,
                embed_dim=embed_dim,
                num_layers=num_encoder_layers,
                normalization=normalization,
                feed_forward_hidden=feed_forward_hidden,
                init_embedding=get_init_embedding(env_name, embed_dim),
            )
        if decoder is None:
            decoder = MDAMDecoder(
                env_name=env_name, embed_dim=embed_dim, num_heads=num_heads, num_paths=num_paths, **decoder_kwargs
            )
        super().__init__(
            encoder=encoder, decoder=decoder, env_name=env_name, embed_dim=embed_dim, seed=seed, device=device
        )
        self.num_paths = decoder.num_paths
        self.train_strategy = train_strategy
        self.val_strategy = val_strategy
        self.test_strategy = test_strategy

    def encode(self, td: TensorDictBase, **kwargs: Any) -> Any:
        """Encoder output plus the encoder's embedding-glimpse function for the decoder.

        Args:
            td: State (expanded rows are de-duplicated by the mixin).
            kwargs: Encoder options.

        Returns:
            ``(h, graph_embed, attn, V, h_old, change)``.
        """
        out = super().encode(td, **kwargs)
        return (*out, self.encoder.change)

    def forward(
        self,
        td: TensorDictBase,
        env: Any = None,
        strategy: str = "sampling",
        num_starts: int = 1,
        select_best: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Decode every path.

        Args:
            td: Reset state ``[B]``.
            env: Environment.
            strategy: Single-start strategy (``"greedy"``, ``"sampling"``, ...).
            num_starts: ``1`` (best path per instance) or ``num_paths`` (every path).
            select_best: Keep the best path of each instance even when ``num_starts == num_paths``.
            kwargs: :meth:`AutoregressivePolicy.forward` options (``actions`` ``[B * P, L]`` with
                ``num_starts=num_paths``, ``max_steps``, ``return_td``, strategy arguments). ``phase`` is accepted
                and ignored (upstream signature).

        Returns:
            Policy output (``reward``, ``log_likelihood``, ``entropy``, ``actions``, ``td``) with ``B * P`` or
            ``B`` rows, plus ``kl_divergence``.

        Raises:
            ConfigurationError: For multistart / beam search, an unsupported ``num_starts``, or teacher actions
                with ``num_starts=1``.
        """
        kwargs.pop("phase", None)
        if strategy.startswith("multistart") or strategy == "beam_search":
            raise ConfigurationError(f"MDAM decodes one solution per path; strategy {strategy!r} is not supported")
        if num_starts not in (1, self.num_paths):
            raise ConfigurationError(f"MDAM num_starts must be 1 or num_paths={self.num_paths}, got {num_starts}")
        if kwargs.get("actions") is not None and num_starts != self.num_paths:
            raise ConfigurationError("teacher-forced MDAM actions need num_starts=num_paths (rows B * P)")
        out = self.decode_solutions(
            td, env, strategy, self.num_paths, select_best=select_best or num_starts == 1, **kwargs
        )
        kl = self.decoder.pop_kl_divergence()
        out["kl_divergence"] = kl if kl is not None else torch.zeros((), device=td.device)
        return out


__all__ = ["MDAMPolicy"]
