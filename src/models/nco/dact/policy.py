"""DACT policy: dual-aspect collaborative transformer improving a TSP tour with 2-opt moves.

Adapted from WSmart-Route ``logic/src/models/core/dact/policy.py``. Paper: "Learning to Iteratively Solve Routing
Problems with Dual-Aspect Collaborative Transformer" (2021, arXiv:2110.02544).

Each step encodes the instance and the current tour (:class:`DACTEncoder`), picks a node pair
(:class:`DACTDecoder`) and lets the environment (``tsp_kopt``) apply the 2-opt move. Changes from upstream: the
loop is :class:`~src.models.nco.improvement_moves.MoveImprovementPolicy` (adds move replay and the ``solution``
output); an environment is required.

Attributes:
    DACTPolicy: The policy (registered as ``"nco_dact"``).

Example:
    >>> policy = DACTPolicy(embed_dim=64, num_layers=2, num_heads=4)
    >>> out = policy(env.reset(instances), env, strategy="sampling", max_steps=10)
"""

from __future__ import annotations

from typing import Any

from ...registry import register_model
from ..improvement_moves import MoveImprovementPolicy
from .decoder import DACTDecoder
from .encoder import DACTEncoder


@register_model("nco_dact")
class DACTPolicy(MoveImprovementPolicy):
    """DACT improvement policy (encoder + pair decoder, moves applied by the environment)."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 8,
        env_name: str = "tsp_kopt",
        **kwargs: Any,
    ) -> None:
        """Build the policy.

        Args:
            embed_dim: Embedding dimension.
            num_layers: Encoder layers.
            num_heads: Attention heads of the encoder and compatibility heads of the decoder.
            env_name: Environment name.
            kwargs: Passed to the encoder, the decoder (``tanh_clipping``, ``seed``) and the policy base
                (``seed``).
        """
        encoder = DACTEncoder(embed_dim, num_layers, num_heads, **kwargs)
        decoder = DACTDecoder(embed_dim, num_heads, **kwargs)
        super().__init__(encoder=encoder, decoder=decoder, env_name=env_name, embed_dim=embed_dim, **kwargs)


__all__ = ["DACTPolicy"]
