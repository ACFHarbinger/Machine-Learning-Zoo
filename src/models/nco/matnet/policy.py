"""MatNet policy: mixed-score matrix encoder plus a glimpse step decoder, for matrix-input problems (ATSP).

Adapted from WSmart-Route ``logic/src/models/core/matnet/policy.py`` (``MatNetPolicy``) and ``model.py``
(``MatNet``). Paper: "Matrix Encoding Networks for Neural Combinatorial Optimization" (2021, arXiv:2106.11113).

Supported environments: the ones whose state carries a cost matrix (``cost_matrix`` or ``dist``); in this zoo,
``atsp`` (:mod:`src.envs.routing.atsp`).

Training: upstream's ``MatNet`` wrapper is REINFORCE with an exponential, batch-mean or no baseline. Use the
foundation's :class:`~src.pipeline.nco.reinforce.REINFORCE` (``baseline="exponential"`` / ``"mean"`` /
``"none"``), or, as the paper trains it, the POMO shared baseline (``baseline="pomo"``), which decodes one
sampled tour per first move (``N - 1`` on ATSP) and uses their mean as the baseline.

Differences from upstream (interface level): the decoding loop, decoding strategies (greedy, sampling,
multistart, beam search, teacher forcing) and the reward come from
:class:`~src.models.nco.common.autoregressive.policy.AutoregressivePolicy`; upstream's ``forward`` returned only
``log_p`` and ``actions`` and its decoder needed a legacy ``problem.make_state``.

Attributes:
    MatNetPolicy: The policy (registered as ``"nco_matnet"``).

Example:
    >>> env = get_env("atsp", num_loc=10, seed=0)
    >>> policy = MatNetPolicy(embed_dim=64, hidden_dim=128, num_layers=2, n_heads=4)
    >>> out = policy(env.reset(env.generator(batch_size=[4])), env, strategy="greedy")
"""

from __future__ import annotations

from typing import Any

import torch

from ...registry import register_model
from ..common.autoregressive.policy import AutoregressivePolicy
from .decoder import MatNetDecoder
from .encoder import MatNetEncoder


@register_model("nco_matnet")
class MatNetPolicy(AutoregressivePolicy):
    """MatNet autoregressive policy.

    Attributes:
        encoder: :class:`~src.models.nco.matnet.encoder.MatNetEncoder` (``td -> (rows, cols)``).
        decoder: :class:`~src.models.nco.matnet.decoder.MatNetDecoder`.
        hidden_dim: Feed-forward hidden dimension of the encoder.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 5,
        n_heads: int = 8,
        tanh_clipping: float = 10.0,
        normalization: str = "instance",
        mask_inner: bool = True,
        env_name: str = "atsp",
        seed: int = 42,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Build the policy (defaults of upstream ``MatNet``).

        Args:
            embed_dim: Embedding dimension.
            hidden_dim: Encoder feed-forward hidden dimension.
            num_layers: Encoder layers.
            n_heads: Attention heads.
            tanh_clipping: Logit clipping of the decoder (0 disables).
            normalization: Encoder norm type (``"instance"``, ``"batch"``, ``"layer"``).
            mask_inner: Mask infeasible nodes in the decoder's glimpse attention.
            env_name: Environment name (any env with a ``cost_matrix``; default ``"atsp"``).
            seed: Seed of the sampling generator.
            device: Device of the sampling generator.
            kwargs: Ignored (upstream ``problem`` and other unused options).
        """
        encoder = MatNetEncoder(
            num_layers=num_layers,
            embed_dim=embed_dim,
            n_heads=n_heads,
            feed_forward_hidden=hidden_dim,
            normalization=normalization,
        )
        decoder = MatNetDecoder(
            embed_dim=embed_dim, n_heads=n_heads, tanh_clipping=tanh_clipping, mask_inner=mask_inner
        )
        super().__init__(
            encoder=encoder, decoder=decoder, env_name=env_name, embed_dim=embed_dim, seed=seed, device=device
        )
        self.hidden_dim = hidden_dim


__all__ = ["MatNetPolicy"]
