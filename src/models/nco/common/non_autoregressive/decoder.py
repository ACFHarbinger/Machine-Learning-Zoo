"""Base class of the non-autoregressive decoders (solution construction from a heatmap).

Adapted from WSmart-Route ``logic/src/models/common/non_autoregressive/decoder.py``.

Attributes:
    NonAutoregressiveDecoder: Step logits from a heatmap, or a full construction (e.g. ant colony search).

Example:
    >>> class HeatmapStep(NonAutoregressiveDecoder):
    ...     def forward(self, td, heatmap, env, **kwargs):
    ...         rows = torch.arange(td.batch_size[0])
    ...         return heatmap[rows, td["current_node"].squeeze(-1)], td["action_mask"]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from tensordict import TensorDictBase
from torch import nn


class NonAutoregressiveDecoder(nn.Module, ABC):
    """Base class of the heatmap decoders."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialise the decoder.

        Args:
            kwargs: Ignored.
        """
        super().__init__()

    @abstractmethod
    def forward(
        self, td: TensorDictBase, heatmap: torch.Tensor, env: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits and feasible mask of the current construction step.

        Args:
            td: Current state ``[B]``.
            heatmap: Heatmap ``[B, N, N]`` or ``[B, N]``.
            env: Environment.
            kwargs: Extra options.

        Returns:
            ``(logits [B, N], mask [B, N])``, mask True = feasible.
        """

    def construct(self, td: TensorDictBase, heatmap: torch.Tensor, env: Any, **kwargs: Any) -> dict[str, Any]:
        """Full construction from the heatmap (override for search-based decoders).

        Args:
            td: Reset state.
            heatmap: Heatmap.
            env: Environment.
            kwargs: Extra options.

        Returns:
            Construction results (``actions``, ``log_likelihood``, ``reward``); empty by default.
        """
        return {}


__all__ = ["NonAutoregressiveDecoder"]
