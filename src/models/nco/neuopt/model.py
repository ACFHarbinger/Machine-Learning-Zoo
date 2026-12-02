"""NeuOpt model wrapper (policy plus a default environment).

Adapted from WSmart-Route ``logic/src/models/core/neuopt/model.py``.

Attributes:
    NeuOpt: Wrapper forwarding to :class:`NeuOptPolicy`.
"""

from __future__ import annotations

from typing import Any

from torch import nn

from .policy import NeuOptPolicy


class NeuOpt(nn.Module):
    """NeuOpt model wrapper.

    Attributes:
        policy: The NeuOpt policy.
        env: Default environment.
    """

    def __init__(
        self,
        env: Any = None,
        policy: NeuOptPolicy | None = None,
        embed_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 3,
        **policy_kwargs: Any,
    ) -> None:
        """Build the wrapper.

        Args:
            env: Default environment.
            policy: Policy (built from the other arguments when None).
            embed_dim: Embedding dimension.
            num_heads: Encoder attention heads.
            num_layers: Encoder layers.
            policy_kwargs: Further policy arguments.
        """
        super().__init__()
        self.policy = (
            policy
            if policy is not None
            else NeuOptPolicy(embed_dim=embed_dim, num_heads=num_heads, num_layers=num_layers, **policy_kwargs)
        )
        self.env = env

    def forward(self, td: Any, env: Any = None, strategy: str = "greedy", **kwargs: Any) -> dict[str, Any]:
        """Run the policy.

        Args:
            td: Instances or reset state.
            env: Environment override.
            strategy: ``"greedy"`` or ``"sampling"``.
            kwargs: Policy options.

        Returns:
            Policy output.
        """
        return self.policy(td, env if env is not None else self.env, strategy=strategy, **kwargs)


__all__ = ["NeuOpt"]
