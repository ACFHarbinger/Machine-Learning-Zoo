"""DACT model wrapper: the policy plus upstream's batch-mean REINFORCE loss.

Adapted from WSmart-Route ``logic/src/models/core/dact/model.py``. The wrapper runs the policy and, in training,
adds ``loss = -mean((R - mean(R)) * log p)``. The registered trainers of :mod:`src.pipeline.nco` (``reinforce``,
``ppo``) take the policy directly; this wrapper keeps upstream's standalone entry point.

Attributes:
    DACT: Wrapper with ``forward``, ``calculate_loss`` and ``shared_step``.

Example:
    >>> model = DACT(env, policy_kwargs={"embed_dim": 64})
    >>> out = model.shared_step(env.generator(batch_size=[8]), 0, phase="train")
    >>> out["loss"].backward()
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase
from torch import nn

from .policy import DACTPolicy


class DACT(nn.Module):
    """DACT improvement model.

    Attributes:
        env: Improvement environment.
        baseline: Baseline name (kept for reference; the loss uses the batch mean, as upstream).
        policy: The DACT policy.
    """

    def __init__(
        self,
        env: Any,
        policy: DACTPolicy | None = None,
        policy_kwargs: dict[str, Any] | None = None,
        baseline: str = "rollout",
        **kwargs: Any,
    ) -> None:
        """Build the model.

        Args:
            env: Improvement environment.
            policy: Policy (built from ``policy_kwargs`` when None).
            policy_kwargs: Policy arguments.
            baseline: Baseline name (informational).
            kwargs: Ignored.
        """
        super().__init__()
        self.env = env
        self.baseline = baseline
        self.policy = policy if policy is not None else DACTPolicy(env_name=env.name, **(policy_kwargs or {}))

    def forward(self, td: TensorDictBase, env: Any = None, phase: str = "test", **kwargs: Any) -> dict[str, Any]:
        """Run the improvement steps.

        Args:
            td: Instances or reset state.
            env: Environment override.
            phase: Phase.
            kwargs: Policy options.

        Returns:
            Policy output.
        """
        return self.policy(td, env if env is not None else self.env, phase=phase, **kwargs)

    def calculate_loss(
        self,
        td: TensorDictBase,
        batch: TensorDictBase,
        policy_out: dict[str, Any],
        reward: torch.Tensor | None = None,
        log_likelihood: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Batch-mean-baseline REINFORCE loss.

        Args:
            td: Initial state.
            batch: Data batch.
            policy_out: Policy output.
            reward: Reward override.
            log_likelihood: Log-likelihood override.

        Returns:
            ``policy_out`` with ``loss``.
        """
        reward_val = reward if reward is not None else policy_out["reward"]
        log_p = log_likelihood if log_likelihood is not None else policy_out["log_likelihood"]
        advantage = reward_val - reward_val.mean()
        policy_out["loss"] = -(advantage.detach() * log_p).mean()
        return policy_out

    def shared_step(self, batch: TensorDictBase, batch_idx: int, phase: str) -> dict[str, Any]:
        """Reset, run the policy with its default (greedy) strategy, as upstream, and (in training) add the loss.

        Args:
            batch: Instances.
            batch_idx: Batch index.
            phase: ``"train"``, ``"val"`` or ``"test"``.

        Returns:
            Policy output (with ``loss`` in training).
        """
        td = cast(TensorDict, self.env.reset(batch))
        out = self.policy(td, self.env, phase=phase)
        if phase == "train":
            out = self.calculate_loss(td, batch, out)
        return out


__all__ = ["DACT"]
