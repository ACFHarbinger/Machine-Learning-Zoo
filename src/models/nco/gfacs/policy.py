"""GFACS policy: DeepACO with a learnable log-partition ``logZ`` for GFlowNet trajectory-balance training.

From "Ant Colony Sampling with GFlowNets for Combinatorial Optimization" (2024, arXiv:2403.07041). Adapted from
WSmart-Route ``logic/src/models/core/gfacs/policy.py``. Changes (interface level):

* ``return_all`` defaults to False so that a plain call follows the zoo policy contract (best ant, ``[B]``
  rows, usable by :func:`~src.pipeline.nco.evaluate_policy`); upstream defaulted it to True. The GFACS training
  algorithm (:class:`src.pipeline.nco.gfacs.GFACS`) always asks for every ant.
* TSP only, as :class:`~src.models.nco.deepaco.DeepACOPolicy`.

Attributes:
    GFACSPolicy: Registered as ``"nco_gfacs"``.

Example:
    >>> policy = GFACSPolicy(embed_dim=16, num_encoder_layers=1, num_heads=2, n_ants=4)
    >>> out = policy(env.reset(instances), env, return_all=True)
    >>> out["log_likelihood"].shape, out["logZ"].shape  # [B, n_ants], []
"""

from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDictBase
from torch import nn

from ...registry import register_model
from ..common.non_autoregressive import NonAutoregressiveEncoder
from ..deepaco.decoder import ACODecoder
from ..deepaco.policy import DeepACOPolicy
from .encoder import GFACSEncoder


@register_model("nco_gfacs")
class GFACSPolicy(DeepACOPolicy):
    """DeepACO policy plus the scalar log-partition parameter.

    Attributes:
        logZ: Learnable ``log Z`` (initialised to 0).
    """

    def __init__(
        self,
        encoder: NonAutoregressiveEncoder | None = None,
        decoder: ACODecoder | None = None,
        embed_dim: int = 128,
        num_encoder_layers: int = 3,
        num_heads: int = 8,
        n_ants: int = 20,
        n_iterations: int = 1,
        alpha: float = 1.0,
        beta: float = 2.0,
        rho: float = 0.1,
        use_local_search: bool = True,
        env_name: str | None = "tsp",
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Initialise the policy (upstream defaults).

        Args:
            encoder: Custom heatmap encoder (default :class:`GFACSEncoder`).
            decoder: Custom ant decoder.
            embed_dim: Embedding size.
            num_encoder_layers: Encoder layers.
            num_heads: Attention heads.
            n_ants: Ants per instance.
            n_iterations: ACO iterations.
            alpha: Pheromone exponent.
            beta: Heuristic exponent.
            rho: Evaporation rate.
            use_local_search: Apply 2-opt.
            env_name: Environment name (``"tsp"``).
            seed: Seed of the ant generator.
            kwargs: Encoder options.
        """
        if encoder is None:
            encoder = GFACSEncoder(embed_dim=embed_dim, num_layers=num_encoder_layers, num_heads=num_heads, **kwargs)
        super().__init__(
            encoder=encoder,
            decoder=decoder,
            embed_dim=embed_dim,
            num_encoder_layers=num_encoder_layers,
            num_heads=num_heads,
            n_ants=n_ants,
            n_iterations=n_iterations,
            alpha=alpha,
            beta=beta,
            rho=rho,
            use_local_search=use_local_search,
            env_name=env_name,
            seed=seed,
            **kwargs,
        )
        self.logZ = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        td: TensorDictBase,
        env: Any = None,
        num_starts: int = 1,
        strategy: str | None = None,
        return_all: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run the ants and attach ``logZ``.

        Args:
            td: Reset state ``[B]``.
            env: Environment.
            num_starts: Unused.
            strategy: Ignored.
            return_all: Return every ant (``[B, n_ants, ...]``).
            kwargs: Ignored contract options.

        Returns:
            The DeepACO output plus ``logZ`` (and ``ls_logZ`` with local-search outputs).
        """
        out = super().forward(td, env, num_starts=num_starts, strategy=strategy, return_all=return_all, **kwargs)
        out["logZ"] = self.logZ
        if "ls_actions" in out:
            out["ls_logZ"] = self.logZ
        return out


__all__ = ["GFACSPolicy"]
