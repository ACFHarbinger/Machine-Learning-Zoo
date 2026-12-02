"""Pointer Network policy: LSTM encoder plus LSTM-cell pointer decoder on the shared decoding loop.

Adapted from WSmart-Route ``logic/src/models/core/pointer_network`` (``policy.py``, ``model.py``). Model from "Pointer
Networks" (2015, arXiv:1506.03134), trained with REINFORCE as in "Neural Combinatorial Optimization with
Reinforcement Learning" (2016, arXiv:1611.09940).

The network sees only the node coordinates (``input_dim = 2``, as upstream), so it is a TSP model; on other routing
problems it still produces feasible solutions (the environment's mask is applied) but cannot see their features.

Differences from upstream (interface level): upstream's ``PointerNetworkPolicy`` decoded a full permutation of
``locs`` without stepping the environment and scored it with ``env.get_reward`` on the reset state; here decoding
runs through the environment (greedy, sampling, multistart, teacher forcing and beam search of
:class:`~src.models.nco.common.autoregressive.policy.AutoregressivePolicy`), so the reward is the environment's and
the log-likelihood sums only the steps taken before the episode ends. The legacy standalone ``PointerNetwork``
(``problem.evaluate_tour``-based forward) is folded into the encoder / decoder modules.

Attributes:
    PointerNetworkPolicy: The policy (registered as ``"nco_pointer_network"``).

Example:
    >>> policy = PointerNetworkPolicy("tsp", embed_dim=128, hidden_dim=128)
    >>> out = policy(env.reset(instances), env, strategy="greedy")
"""

from __future__ import annotations

from typing import Any

import torch

from ...registry import register_model
from ..common.autoregressive import AutoregressivePolicy
from .decoder import PointerNetworkDecoder
from .encoder import PointerNetworkEncoder


@register_model("nco_pointer_network")
class PointerNetworkPolicy(AutoregressivePolicy):
    """Pointer Network policy.

    Attributes:
        encoder: :class:`~src.models.nco.pointer_network.encoder.PointerNetworkEncoder`.
        decoder: :class:`~src.models.nco.pointer_network.decoder.PointerNetworkDecoder`.
        hidden_dim: LSTM hidden dimension.
    """

    encoder: PointerNetworkEncoder
    decoder: PointerNetworkDecoder

    def __init__(
        self,
        env_name: str = "tsp",
        embed_dim: int = 128,
        hidden_dim: int = 512,
        tanh_clipping: float = 10.0,
        mask_inner: bool = True,
        mask_logits: bool = True,
        n_glimpses: int = 1,
        seed: int = 42,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Build the policy.

        Args:
            env_name: Problem name (the network uses coordinates only).
            embed_dim: Node embedding dimension.
            hidden_dim: LSTM hidden dimension.
            tanh_clipping: Pointer logit clipping (upstream default 10).
            mask_inner: Mask blocked nodes in the glimpses.
            mask_logits: Mask blocked nodes in the pointer logits.
            n_glimpses: Glimpses per step.
            seed: Seed of the sampling generator.
            device: Device of the sampling generator.
            kwargs: Ignored.
        """
        encoder = PointerNetworkEncoder(embed_dim=embed_dim, hidden_dim=hidden_dim)
        decoder = PointerNetworkDecoder(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            tanh_clipping=tanh_clipping,
            n_glimpses=n_glimpses,
            mask_inner=mask_inner,
            mask_logits=mask_logits,
        )
        super().__init__(
            encoder=encoder, decoder=decoder, env_name=env_name, embed_dim=embed_dim, seed=seed, device=device
        )
        self.hidden_dim = hidden_dim


__all__ = ["PointerNetworkPolicy"]
