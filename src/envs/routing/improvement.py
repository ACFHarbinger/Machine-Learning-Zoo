"""Base environment of the improvement (local-search) methods.

Adapted from WSmart-Route ``logic/src/envs/base/improvement.py``. An improvement environment starts from an
initial solution, stored under ``solution`` at reset, and the policy edits it step by step.

Attributes:
    ImprovementEnvBase: Abstract improvement environment.

Example:
    >>> class TwoOptEnv(ImprovementEnvBase):
    ...     def _get_initial_solution(self, td): ...
"""

from __future__ import annotations

from abc import abstractmethod
from typing import cast

import torch
from tensordict import TensorDict, TensorDictBase

from .base import RoutingEnvBase


class ImprovementEnvBase(RoutingEnvBase):
    """Base environment of the improvement methods.

    Subclasses implement :meth:`_get_initial_solution` plus the transition, reward and mask hooks of
    :class:`~src.envs.routing.base.RoutingEnvBase`.
    """

    name: str = "improvement_base"

    @abstractmethod
    def _get_initial_solution(self, td: TensorDict) -> torch.Tensor:
        """Initial solution of each instance.

        Args:
            td: Instance.

        Returns:
            Solution tensor (layout defined by the subclass, e.g. a tour ``[B, L]``).
        """

    def _reset_instance(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Store the initial solution under ``solution``.

        Args:
            tensordict: Instance.

        Returns:
            The state with ``solution``.
        """
        tensordict["solution"] = self._get_initial_solution(cast(TensorDict, tensordict))
        return tensordict


__all__ = ["ImprovementEnvBase"]
