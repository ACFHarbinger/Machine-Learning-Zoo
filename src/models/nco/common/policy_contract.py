"""Forward contract of the NCO policies.

Adapted from WSmart-Route ``logic/src/models/common/policy_contract.py``.

A policy is called as ``policy(td, env, strategy=..., actions=None, num_starts=1)`` where ``td`` is the state
returned by ``env.reset(instance)``; it must not rely on mutating ``td`` in place. It returns a ``dict``:

* ``reward`` ``[B]``: reward of the decoded (or given) actions, higher is better.
* ``actions`` ``[B, L]`` long: visited nodes (depot 0), padded with 0 once an instance is done.
* ``log_likelihood`` ``[B]``: summed log-probability of ``actions``; carries the gradient in training and
  under teacher forcing.
* ``entropy`` ``[B]`` (optional): summed decoding entropy.
* ``td`` (optional): final environment state.

``B`` is the number of rows the policy decoded: ``batch * num_starts`` for multistart decoding unless
``select_best`` reduced it back to ``batch``.

Attributes:
    STRATEGIES: Decoding strategies every constructive policy accepts.
    check_policy_output: Validate an output against the contract.

Example:
    >>> out = policy(env.reset(td), env, strategy="sampling")
    >>> check_policy_output(out, batch_size=td.batch_size[0])
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from ....exceptions import ConfigurationError

STRATEGIES = ("greedy", "sampling")


def check_policy_output(out: Mapping[str, Any], batch_size: int, needs_log_likelihood: bool = True) -> None:
    """Raise when ``out`` breaks the contract.

    Args:
        out: Policy output.
        batch_size: Number of decoded rows.
        needs_log_likelihood: Whether ``log_likelihood`` is required.

    Raises:
        ConfigurationError: On a missing key or a wrong shape or dtype.
    """
    required = ["reward", "actions"] + (["log_likelihood"] if needs_log_likelihood else [])
    missing = [k for k in required if k not in out]
    if missing:
        raise ConfigurationError(f"policy output lacks {missing}")
    actions = out["actions"]
    if actions.dim() != 2 or actions.size(0) != batch_size or actions.dtype != torch.long:
        raise ConfigurationError(
            f"actions must be long [batch={batch_size}, steps], got {actions.dtype} {tuple(actions.shape)}"
        )
    for key in ("reward", "log_likelihood", "entropy"):
        if key in out and tuple(out[key].shape) != (batch_size,):
            raise ConfigurationError(f"{key} must be [batch={batch_size}], got {tuple(out[key].shape)}")


__all__ = ["STRATEGIES", "check_policy_output"]
