"""Base class of the autoregressive (step) decoders.

Adapted from WSmart-Route ``logic/src/models/common/autoregressive/decoder.py``. Upstream's abstract decoder
ran the whole decoding loop itself while the concrete attention decoders exposed ``_precompute`` and a per-step
``_get_log_p`` to the model's own loop. Here the loop lives once in
:class:`~src.models.nco.common.autoregressive.policy.AutoregressivePolicy` and a decoder implements two hooks:

* :meth:`AutoregressiveDecoder.pre_decoder_hook` ``(td, env, hidden, num_starts) -> (td, env, cache)``: runs
  once after encoding; precomputes whatever stays fixed during decoding (e.g. attention keys) and expands it
  for multistart decoding (``td`` is already ``[B * num_starts]``, ``hidden`` is still ``[B, ...]``).
* :meth:`AutoregressiveDecoder.forward` ``(td, cache, num_starts) -> (logits [B*S, N], mask [B*S, N])``: one
  step. **The returned mask uses True = feasible** (the env convention); decoders built on attention modules
  that take True = blocked must invert it internally.

Attributes:
    AutoregressiveDecoder: Step decoder base class.

Example:
    >>> class PointerDecoder(AutoregressiveDecoder):
    ...     def forward(self, td, cache, num_starts=1):
    ...         query = cache[torch.arange(td.batch_size[0]), td["current_node"].squeeze(-1)]
    ...         logits = (cache @ query.unsqueeze(-1)).squeeze(-1)
    ...         return logits, td["action_mask"]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from tensordict import TensorDictBase
from torch import nn

from ..decoding import repeat_hidden


class AutoregressiveDecoder(nn.Module, ABC):
    """Base class of the step decoders.

    Attributes:
        embed_dim: Embedding dimension.
    """

    def __init__(self, embed_dim: int = 128, **kwargs: Any) -> None:
        """Initialise the decoder.

        Args:
            embed_dim: Embedding dimension.
            kwargs: Ignored.
        """
        super().__init__()
        self.embed_dim = embed_dim

    def pre_decoder_hook(
        self, td: TensorDictBase, env: Any, hidden: Any, num_starts: int = 1
    ) -> tuple[TensorDictBase, Any, Any]:
        """Prepare the decoding cache (default: the encoder output repeated for multistart).

        Args:
            td: Reset state, already expanded to ``[B * num_starts]``.
            env: Environment.
            hidden: Encoder output for the ``B`` instances.
            num_starts: Starts per instance.

        Returns:
            ``(td, env, cache)``.
        """
        return td, env, repeat_hidden(hidden, num_starts)

    @abstractmethod
    def forward(self, td: TensorDictBase, cache: Any, num_starts: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits of the next action.

        Args:
            td: Current state ``[B * S]``.
            cache: Output of :meth:`pre_decoder_hook`.
            num_starts: Starts per instance.

        Returns:
            ``(logits [B*S, N], mask [B*S, N])`` with mask True = feasible.
        """


__all__ = ["AutoregressiveDecoder"]
