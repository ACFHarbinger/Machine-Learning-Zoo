"""Helpers for driving the routing environments without a learned policy.

Attributes:
    random_feasible_rollout: Roll out uniformly random feasible actions until every instance is done.
    rollout_actions: Roll out the actions chosen by a callable until every instance is done.

Example:
    >>> env = get_env("cvrp", num_loc=6, seed=0)
    >>> td = env.reset(batch_size=[3])
    >>> final, actions = random_feasible_rollout(env, td, generator=torch.Generator().manual_seed(0))
    >>> bool(env.check_solution(td, actions).all())
    True
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase

from ...exceptions import EnvironmentError as RoutingEnvError


def rollout_actions(
    env: Any,
    td: TensorDictBase,
    select: Callable[[TensorDict], torch.Tensor],
    max_steps: int | None = None,
) -> tuple[TensorDict, torch.Tensor]:
    """Roll out ``select(state) -> action [B]`` from the initial state until every instance is done.

    Args:
        env: Routing environment.
        td: Instance or initial state ``[B]``.
        select: Action selector receiving the current state.
        max_steps: Step guard (default ``env.max_num_steps``).

    Returns:
        The final state and the actions ``[B, L]``.

    Raises:
        RoutingEnvError: If the episode does not finish within ``max_steps``.
    """
    state = cast(TensorDict, env.reset(td))
    limit = max_steps if max_steps is not None else env.max_num_steps(state)
    actions: list[torch.Tensor] = []
    for _ in range(limit):
        if bool(cast(torch.Tensor, state["done"]).all()):
            break
        action = select(state)
        state["action"] = action
        actions.append(action)
        state = cast(TensorDict, env.step(state)["next"])
    if not bool(cast(torch.Tensor, state["done"]).all()):
        raise RoutingEnvError(f"Rollout of {env.name} did not finish within {limit} steps")
    stacked = torch.stack(actions, dim=1) if actions else torch.zeros(state.batch_size[0], 0, dtype=torch.long)
    return state, stacked


def random_feasible_rollout(
    env: Any,
    td: TensorDictBase,
    generator: torch.Generator | None = None,
    max_steps: int | None = None,
) -> tuple[TensorDict, torch.Tensor]:
    """Roll out uniformly random feasible actions.

    Args:
        env: Routing environment.
        td: Instance or initial state ``[B]``.
        generator: Torch generator of the action draws (seed it for reproducible rollouts).
        max_steps: Step guard (default ``env.max_num_steps``).

    Returns:
        The final state and the actions ``[B, L]``.
    """

    def _select(state: TensorDict) -> torch.Tensor:
        mask = cast(torch.Tensor, state["action_mask"]).float()
        return torch.multinomial(mask, 1, generator=generator).squeeze(-1)

    return rollout_actions(env, td, _select, max_steps=max_steps)


__all__ = ["random_feasible_rollout", "rollout_actions"]
