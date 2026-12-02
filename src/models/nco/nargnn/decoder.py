"""Simple non-autoregressive decoder: the heatmap row of the current node is the step logits.

Adapted from WSmart-Route ``logic/src/models/subnets/decoders/nar/decoder.py``. Change: the mask is the zoo
environment's ``action_mask`` (True = feasible) instead of ``td["mask"]``.

Attributes:
    SimpleNARDecoder: Heatmap-driven step decoder.

Example:
    >>> logits, mask = SimpleNARDecoder()(state, heatmap, env)
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase

from ..common.non_autoregressive import NonAutoregressiveDecoder


class SimpleNARDecoder(NonAutoregressiveDecoder):
    """Edge heatmaps ``[B, N, N]`` give the row of the current node; node heatmaps ``[B, N]`` are used as is."""

    def forward(
        self, td: TensorDictBase, heatmap: torch.Tensor, env: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Step logits and feasible mask.

        Args:
            td: Current state ``[B]``.
            heatmap: ``[B, N, N]`` or ``[B, N]``.
            env: Environment (unused).
            kwargs: Ignored.

        Returns:
            ``(logits [B, N], action_mask [B, N])``.
        """
        current = td.get("current_node", None)
        if current is None:
            current = torch.zeros(td.batch_size[0], dtype=torch.long, device=heatmap.device)
        current = cast(torch.Tensor, current).reshape(-1)
        if heatmap.dim() == 3:
            logits = heatmap.gather(1, current.view(-1, 1, 1).expand(-1, 1, heatmap.size(-1))).squeeze(1)
        else:
            logits = heatmap
        return logits, cast(torch.Tensor, td["action_mask"])


__all__ = ["SimpleNARDecoder"]
