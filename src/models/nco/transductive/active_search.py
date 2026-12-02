"""Active Search: test-time fine-tuning of every policy parameter.

Adapted from WSmart-Route ``logic/src/models/common/transductive/active_search.py``. Method: "Neural
Combinatorial Optimization with Reinforcement Learning" (2016, arXiv:1611.09940), section on Active Search.

Attributes:
    ActiveSearch: Transductive search over all parameters (registered as ``"nco_active_search"``).

Example:
    >>> search = ActiveSearch(policy, n_search_steps=50)
    >>> out = search(env.reset(instances), env)
"""

from __future__ import annotations

from collections.abc import Iterable

from torch import nn

from ...registry import register_model
from .base import TransductiveModel


@register_model("nco_active_search")
class ActiveSearch(TransductiveModel):
    """Active Search: optimises every parameter of the wrapped policy on the instances being solved."""

    def _get_search_params(self) -> Iterable[nn.Parameter]:
        """All parameters of the policy.

        Returns:
            Parameters.
        """
        return self.model.parameters()


__all__ = ["ActiveSearch"]
