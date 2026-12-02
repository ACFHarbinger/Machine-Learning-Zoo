"""Orienteering problem with required nodes: the worker environment of the hierarchical manager.

Adapted from the ``mandatory`` branch of WSmart-Route ``logic/src/envs/base/routing.py`` (``_get_action_mask``),
which the shared :class:`~src.envs.routing.routing.RoutingEnv` port left out. Vocabulary change: upstream
``mandatory`` is ``required`` here.

The env is :class:`~src.envs.routing.op.OPEnv` (same instance and state keys, same reward, same embeddings: an
``"op"`` policy runs on it unchanged) plus an optional bool key ``required`` (``[B, N+1]`` with the depot column,
or ``[B, N]`` customers only). While a required customer is still feasible (unvisited and reachable within the
length budget), the depot is masked, so the route must serve it before it returns. A required customer that is
out of reach is not enforced (upstream rule: ``pending = required & mask``). Without ``required`` the env is
exactly OP.

``required`` is usually written by a manager after ``reset``; call ``env.reset(state)`` again (resetting an
initial state keeps its keys and recomputes ``action_mask``) so the first step already honours it.

Attributes:
    RequiredOPEnv: OP environment honouring a ``required`` node mask (registered as ``"op_required"``).
    required_node_mask: Normalise a ``required`` mask to ``[B, N+1]`` with the depot column False.

Example:
    >>> env = RequiredOPEnv(num_loc=10, max_length=4.0, seed=0)
    >>> state = env.reset(batch_size=[2])
    >>> state["required"] = torch.zeros(2, 11, dtype=torch.bool)
    >>> state["required"][:, 3] = True
    >>> state = env.reset(state)
    >>> bool(state["action_mask"][:, 0].any())
    False
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase

from .op import OPEnv, OPGenerator
from .registry import register_routing_env, register_routing_generator


def required_node_mask(required: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Normalise a ``required`` mask to ``[B, num_nodes]`` bool with the depot column False.

    Args:
        required: ``[B, num_nodes]`` (depot included) or ``[B, num_nodes - 1]`` (customers only).
        num_nodes: Number of nodes including the depot.

    Returns:
        Bool mask ``[B, num_nodes]``.
    """
    required = required.bool()
    if required.size(-1) == num_nodes - 1:
        required = torch.cat([torch.zeros_like(required[..., :1]), required], dim=-1)
    required = required.clone()
    required[..., 0] = False
    return required


@register_routing_generator("op_required")
class RequiredOPGenerator(OPGenerator):
    """OP instance generator (``required`` is set by the caller, not generated)."""


@register_routing_env("op_required")
class RequiredOPEnv(OPEnv):
    """OP environment whose depot is blocked while a feasible ``required`` customer is unvisited.

    Attributes:
        name: ``"op_required"``.
    """

    name: str = "op_required"

    def _get_action_mask(self, tensordict: TensorDictBase) -> torch.Tensor:
        """OP mask; the depot is masked while a required customer is still feasible.

        Args:
            tensordict: State.

        Returns:
            Bool mask ``[B, N+1]`` (True = feasible).
        """
        mask = super()._get_action_mask(tensordict)
        required = cast(torch.Tensor | None, tensordict.get("required", None))
        if required is None:
            return mask
        pending = required_node_mask(required, mask.size(-1)) & mask
        mask[:, 0] = ~pending[:, 1:].any(dim=1)
        return mask

    def _check_solution(self, td: Any, actions: torch.Tensor) -> torch.Tensor:
        """OP checks, plus: no required customer that is still reachable from the depot was left out.

        This end-of-tour check is weaker than the mask (reachable after the closed tour, not from the customer where
        the route turned back). The mid-route rule is enforced by :meth:`check_solution`, whose replay rejects every
        action the mask did not allow, including a depot return while a reachable required customer was pending.

        Args:
            td: Reset initial state.
            actions: Tours ``[B, L]``.

        Returns:
            Bool tensor ``[B]``.
        """
        valid = super()._check_solution(td, actions)
        required = cast(torch.Tensor | None, td.get("required", None))
        if required is None:
            return valid
        final, _ = self.replay_actions(td, actions)
        reachable = OPEnv._get_action_mask(self, final)
        missed = required_node_mask(required, reachable.size(-1)) & reachable
        return valid & ~missed[:, 1:].any(dim=1)


__all__ = ["RequiredOPEnv", "RequiredOPGenerator", "required_node_mask"]
