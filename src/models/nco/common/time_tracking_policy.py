"""Wrapper that measures the inference time of a policy.

Adapted from WSmart-Route ``logic/src/models/common/time_tracking_policy.py``.

Attributes:
    TimeTrackingPolicy: Adds ``inference_time`` (seconds, float32 scalar tensor) to the policy output.

Example:
    >>> timed = TimeTrackingPolicy(policy)
    >>> out = timed(env.reset(td), env, strategy="greedy")
    >>> float(out["inference_time"])
"""

from __future__ import annotations

import time
from typing import Any

import torch
from tensordict import TensorDictBase
from torch import nn


class TimeTrackingPolicy(nn.Module):
    """Times the wrapped policy (synchronising CUDA around the call when the state lives on a GPU).

    Attributes:
        policy: Wrapped policy; unknown attributes are forwarded to it.
    """

    def __init__(self, policy: nn.Module) -> None:
        """Wrap a policy.

        Args:
            policy: Policy to time.
        """
        super().__init__()
        self.policy = policy

    def forward(self, td: TensorDictBase, env: Any = None, **kwargs: Any) -> dict[str, Any]:
        """Run the policy and record the elapsed wall time.

        Args:
            td: Reset state.
            env: Environment.
            kwargs: Policy options.

        Returns:
            The policy output plus ``inference_time``.
        """
        on_cuda = td.device is not None and td.device.type == "cuda"
        if on_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = self.policy(td, env, **kwargs)
        if on_cuda:
            torch.cuda.synchronize()
        duration = time.perf_counter() - start
        device = out["reward"].device if "reward" in out else td.device
        out["inference_time"] = torch.tensor(duration, dtype=torch.float32, device=device)
        return out

    def __getattr__(self, name: str) -> Any:
        """Forward unknown attributes to the wrapped policy.

        Args:
            name: Attribute name.

        Returns:
            The attribute of the wrapper or of the policy.
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.policy, name)


__all__ = ["TimeTrackingPolicy"]
