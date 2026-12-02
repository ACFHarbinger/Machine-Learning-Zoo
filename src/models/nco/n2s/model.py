"""N2S model wrapper (policy plus a default environment).

Adapted from WSmart-Route ``logic/src/models/core/n2s/model.py``.

Attributes:
    N2S: Wrapper forwarding to :class:`N2SPolicy`.
"""

from __future__ import annotations

from typing import Any

from torch import nn

from .policy import N2SPolicy


class N2S(nn.Module):
    """N2S model wrapper.

    Attributes:
        policy: The N2S policy.
        env: Default environment.
    """

    def __init__(
        self,
        env: Any = None,
        policy: N2SPolicy | None = None,
        embed_dim: int = 128,
        num_heads: int = 8,
        k_neighbors: int = 20,
        **policy_kwargs: Any,
    ) -> None:
        """Build the wrapper.

        Args:
            env: Default environment.
            policy: Policy (built from the other arguments when None).
            embed_dim: Embedding dimension.
            num_heads: Encoder attention heads.
            k_neighbors: Encoder neighbours.
            policy_kwargs: Further policy arguments.
        """
        super().__init__()
        self.policy = (
            policy
            if policy is not None
            else N2SPolicy(embed_dim=embed_dim, num_heads=num_heads, k_neighbors=k_neighbors, **policy_kwargs)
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


__all__ = ["N2S"]
