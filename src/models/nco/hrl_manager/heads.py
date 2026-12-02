"""Decision heads of the hierarchical manager: dispatch gate, per-node required flag, state value.

Adapted from WSmart-Route ``logic/src/models/meta/hrl_manager/{gate_head,mandatory_head,critic_head}.py``
(unchanged ``Linear -> ReLU -> Linear`` MLPs). Vocabulary change: upstream ``PackingHead`` (module
``mandatory_head``) is :class:`RequiredHead`; its classes are ``[optional, required]``.

Attributes:
    GateHead: ``[B, D] -> [B, 2]`` logits of ``[skip, dispatch]``.
    RequiredHead: ``[B, N, D] -> [B, N, 2]`` logits of ``[optional, required]`` per node.
    CriticHead: ``[B, D] -> [B, 1]`` state value.
"""

from __future__ import annotations

import torch
from torch import nn


class _TwoLayerHead(nn.Module):
    """``Linear -> ReLU -> Linear`` head.

    Attributes:
        net: The MLP.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        """Build the MLP.

        Args:
            input_dim: Input features.
            hidden_dim: Hidden width.
            output_dim: Output features.
        """
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the MLP.

        Args:
            x: ``[..., input_dim]``.

        Returns:
            ``[..., output_dim]``.
        """
        return self.net(x)


class GateHead(_TwoLayerHead):
    """Dispatch gate: logits of ``[skip, dispatch]`` from the pooled state ``[B, D]``."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        """Build the head.

        Args:
            input_dim: Pooled state size.
            hidden_dim: Hidden width.
        """
        super().__init__(input_dim, hidden_dim, 2)


class RequiredHead(_TwoLayerHead):
    """Per-node logits of ``[optional, required]`` from node embeddings ``[B, N, D]``."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        """Build the head.

        Args:
            input_dim: Node embedding size (spatial + temporal).
            hidden_dim: Hidden width.
        """
        super().__init__(input_dim, hidden_dim, 2)


class CriticHead(_TwoLayerHead):
    """State value ``[B, 1]`` from the pooled state ``[B, D]``."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        """Build the head.

        Args:
            input_dim: Pooled state size.
            hidden_dim: Hidden width.
        """
        super().__init__(input_dim, hidden_dim, 1)


__all__ = ["CriticHead", "GateHead", "RequiredHead"]
