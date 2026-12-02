"""Efficient Active Search (EAS): test-time fine-tuning of a selected subset of the policy parameters.

Adapted from WSmart-Route ``logic/src/models/common/transductive/eas.py``. Method: "Efficient Active Search for
Combinatorial Optimization Problems" (2022, arXiv:2106.05126). As upstream, the subset is chosen by parameter
name: every parameter whose name contains one of ``search_param_names`` is optimised, and the search falls back
to every parameter when no name matches.

Attributes:
    EAS: Name-selected transductive search (registered as ``"nco_eas"``).

Example:
    >>> search = EAS(policy, search_param_names=["init_embedding"])
    >>> out = search(env.reset(instances), env)
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from torch import nn

from ...registry import register_model
from .base import TransductiveModel

logger = logging.getLogger(__name__)


@register_model("nco_eas")
class EAS(TransductiveModel):
    """Efficient Active Search over the parameters whose names match ``search_param_names``.

    Attributes:
        search_param_names: Substrings selecting the optimised parameters.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer_kwargs: dict[str, Any] | None = None,
        n_search_steps: int = 20,
        search_param_names: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Wrap a policy.

        Args:
            model: The pre-trained policy to adapt.
            optimizer_kwargs: Adam arguments (default ``{"lr": 1e-4}``).
            n_search_steps: Test-time optimisation steps.
            search_param_names: Parameter-name substrings to optimise (default ``["init_embedding",
                "init_proj"]``).
            kwargs: Extra keyword arguments forwarded to the policy.
        """
        super().__init__(model=model, optimizer_kwargs=optimizer_kwargs, n_search_steps=n_search_steps, **kwargs)
        self.search_param_names = search_param_names or ["init_embedding", "init_proj"]

    def _get_search_params(self) -> Iterable[nn.Parameter]:
        """Parameters whose names contain one of :attr:`search_param_names` (all parameters when none match).

        Returns:
            Parameters.
        """
        params = [
            param
            for name, param in self.model.named_parameters()
            if any(p_name in name for p_name in self.search_param_names)
        ]
        if not params:
            logger.warning(
                "EAS: no parameter name contains any of %s; optimising every parameter", self.search_param_names
            )
            return self.model.parameters()
        return params


__all__ = ["EAS"]
