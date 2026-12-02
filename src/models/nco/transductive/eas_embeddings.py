"""EAS variant that adapts only the initial node embeddings.

Adapted from WSmart-Route ``logic/src/models/common/transductive/eas_embeddings.py`` (the "EAS-Emb" variant of
"Efficient Active Search for Combinatorial Optimization Problems", 2022, arXiv:2106.05126).

Attributes:
    EASEmb: EAS over the parameters named ``*init_embedding*`` (registered as ``"nco_eas_emb"``).

Example:
    >>> out = EASEmb(policy, n_search_steps=30)(env.reset(instances), env)
"""

from __future__ import annotations

from typing import Any

from torch import nn

from ...registry import register_model
from .eas import EAS


@register_model("nco_eas_emb")
class EASEmb(EAS):
    """EAS restricted to the parameters whose names contain ``"init_embedding"``."""

    def __init__(
        self,
        model: nn.Module,
        optimizer_kwargs: dict[str, Any] | None = None,
        n_search_steps: int = 20,
        **kwargs: Any,
    ) -> None:
        """Wrap a policy.

        Args:
            model: The pre-trained policy to adapt.
            optimizer_kwargs: Adam arguments (default ``{"lr": 1e-4}``).
            n_search_steps: Test-time optimisation steps.
            kwargs: Extra keyword arguments forwarded to the policy.
        """
        super().__init__(
            model=model,
            optimizer_kwargs=optimizer_kwargs,
            n_search_steps=n_search_steps,
            search_param_names=["init_embedding"],
            **kwargs,
        )


__all__ = ["EASEmb"]
