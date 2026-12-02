"""Base class of the constructive policies (solutions built one node at a time).

Adapted from WSmart-Route ``logic/src/models/common/autoregressive/constructive.py``.

Attributes:
    ConstructivePolicy: Encoder + decoder container with a seeded generator and action selection.

Example:
    >>> class MyPolicy(ConstructivePolicy):
    ...     def forward(self, td, env=None, strategy="sampling", num_starts=1, **kwargs): ...
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any

import torch
from tensordict import TensorDictBase
from torch import nn

from ..decoding import get_decoding_strategy


class ConstructivePolicy(nn.Module, ABC):
    """Base class of the constructive policies.

    Attributes:
        encoder: Problem encoder.
        decoder: Step decoder.
        env_name: Environment name.
        embed_dim: Embedding dimension.
        seed: Seed of :attr:`generator` and :attr:`rng`.
        generator: Seeded torch generator used for sampling.
        rng: Seeded Python generator.
    """

    def __init__(
        self,
        encoder: nn.Module | None = None,
        decoder: nn.Module | None = None,
        env_name: str | None = None,
        embed_dim: int = 128,
        seed: int = 42,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the policy.

        Args:
            encoder: Problem encoder.
            decoder: Step decoder.
            env_name: Environment name.
            embed_dim: Embedding dimension.
            seed: Seed of the sampling generator.
            device: Device of the sampling generator.
            kwargs: Ignored.
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.env_name = env_name
        self.embed_dim = embed_dim
        self.seed = seed
        self.generator = torch.Generator(device=torch.device(device)).manual_seed(seed)
        self.rng = random.Random(seed) if seed is not None else random.Random()

    def manual_seed(self, seed: int) -> None:
        """Re-seed :attr:`generator` and :attr:`rng`.

        Args:
            seed: New seed.
        """
        self.seed = seed
        self.generator = torch.Generator(device=self.generator.device).manual_seed(seed)
        self.rng = random.Random(seed)

    def __getstate__(self) -> dict[str, Any]:
        """Picklable state (the torch generator is stored as its state tensor).

        Returns:
            The state.
        """
        state = self.__dict__.copy()
        state["generator_state"] = self.generator.get_state()
        state["generator_device"] = str(self.generator.device)
        del state["generator"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickled state.

        Args:
            state: State from :meth:`__getstate__`.
        """
        gen_state = state.pop("generator_state")
        gen_device = state.pop("generator_device")
        self.__dict__.update(state)
        self.generator = torch.Generator(device=gen_device)
        self.generator.set_state(gen_state)

    @abstractmethod
    def forward(
        self,
        td: TensorDictBase,
        env: Any = None,
        strategy: str = "sampling",
        num_starts: int = 1,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Encode and decode a batch (see :mod:`~src.models.nco.common.policy_contract`).

        Args:
            td: Reset state.
            env: Environment.
            strategy: Decoding strategy name.
            num_starts: Starts per instance.
            kwargs: Extra decoding options.

        Returns:
            Policy output.
        """

    def _select_action(
        self, logits: torch.Tensor, mask: torch.Tensor, strategy: str = "sampling", **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select one action per row with a freshly built strategy (prefer building it once per forward).

        Args:
            logits: Logits ``[B, N]``.
            mask: Feasible actions ``[B, N]`` (True = feasible).
            strategy: Strategy name.
            kwargs: Strategy arguments.

        Returns:
            ``(action, log_prob, entropy)``.
        """
        kwargs.setdefault("generator", self.generator)
        return get_decoding_strategy(strategy, **kwargs).step(logits, mask)


__all__ = ["ConstructivePolicy"]
