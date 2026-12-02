"""EAS variant that adapts selected layers.

Adapted from WSmart-Route ``logic/src/models/common/transductive/eas_layers.py`` (layer-targeted variant of
"Efficient Active Search for Combinatorial Optimization Problems", 2022, arXiv:2106.05126). As upstream, the
targeted layers are the parameters whose names contain ``"init_proj"`` or ``"layers.2"`` (the third encoder layer);
for a policy without such parameters the search falls back to every parameter (see :class:`EAS`). The match is
a plain substring test, as upstream, so ``"layers.2"`` also selects any other parameter path containing it (with
the shared feed-forward block of :mod:`src.models.nco.subnets`, the ``sub_layers.2`` output projection of every
encoder layer); pass explicit ``search_param_names`` to :class:`EAS` for a narrower selection.

Attributes:
    EASLay: EAS over ``*init_proj*`` and ``*layers.2*`` (registered as ``"nco_eas_lay"``).

Example:
    >>> out = EASLay(policy, n_search_steps=25)(env.reset(instances), env)
"""

from __future__ import annotations

from typing import Any

from torch import nn

from ...registry import register_model
from .eas import EAS

#: Parameter-name substrings of the layer-targeted variant (upstream values).
EAS_LAYER_PARAM_NAMES = ["init_proj", "layers.2"]


@register_model("nco_eas_lay")
class EASLay(EAS):
    """EAS restricted to the parameters named ``*init_proj*`` or ``*layers.2*``."""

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
            search_param_names=list(EAS_LAYER_PARAM_NAMES),
            **kwargs,
        )


__all__ = ["EAS_LAYER_PARAM_NAMES", "EASLay"]
