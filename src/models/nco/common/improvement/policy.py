"""Base class of the improvement policies (iterative refinement of an existing solution).

Adapted from WSmart-Route ``logic/src/models/common/improvement/policy.py``. Change: the environment is
required (upstream fell back to a default refinement env by name); see
:class:`~src.envs.routing.improvement.ImprovementEnvBase`.

Attributes:
    ImprovementPolicy: Encoder + move decoder applied for ``max_steps`` refinement steps.

Example:
    >>> out = policy(instances, improvement_env, strategy="sampling", max_steps=20)
    >>> out["reward"].shape, out["log_likelihood"].shape
"""

from __future__ import annotations

import random
from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase
from torch import nn

from .....exceptions import ConfigurationError
from ..decoding import batchify, unbatchify
from .decoder import ImprovementDecoder
from .encoder import ImprovementEncoder


class ImprovementPolicy(nn.Module):
    """Encoder of (instance, solution) + move decoder.

    Attributes:
        encoder: Search-state encoder.
        decoder: Move decoder.
        env_name: Environment name.
        embed_dim: Embedding dimension.
        seed: Seed of the generators.
        generator: Seeded torch generator.
        rng: Seeded Python generator.
    """

    def __init__(
        self,
        encoder: ImprovementEncoder | None = None,
        decoder: ImprovementDecoder | None = None,
        env_name: str | None = None,
        embed_dim: int = 128,
        seed: int = 42,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the policy.

        Args:
            encoder: Search-state encoder.
            decoder: Move decoder.
            env_name: Environment name.
            embed_dim: Embedding dimension.
            seed: Seed of the generators.
            device: Device of the torch generator.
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

    def forward(
        self,
        td: TensorDictBase,
        env: Any = None,
        strategy: str = "greedy",
        num_starts: int = 1,
        max_steps: int | None = None,
        phase: str = "train",
        return_actions: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Reset the improvement env and apply up to ``max_steps`` moves.

        Args:
            td: Instance (or initial improvement state) ``[B]``.
            env: Improvement environment.
            strategy: Move selection strategy forwarded to the decoder.
            num_starts: Parallel trajectories per instance.
            max_steps: Refinement steps (default ``td["max_steps"]`` or 10).
            phase: ``"train"``, ``"val"`` or ``"test"`` (informational).
            return_actions: Include the applied moves.
            kwargs: Decoder options.

        Returns:
            ``reward`` ``[B]`` (``[B, S]`` for multistart), ``log_likelihood`` (same) and optionally
            ``actions`` (moves stacked on dim 1).

        Raises:
            ConfigurationError: Without an environment, encoder or decoder.
        """
        if env is None:
            raise ConfigurationError("ImprovementPolicy.forward needs an improvement environment")
        if self.encoder is None or self.decoder is None:
            raise ConfigurationError("ImprovementPolicy needs both an encoder and a decoder")
        state = cast(TensorDict, env.reset(td))
        if num_starts > 1:
            state = batchify(state, num_starts)
        if max_steps is None:
            max_steps_td = state.get("max_steps", None)
            max_steps = int(cast(torch.Tensor, max_steps_td).reshape(-1)[0].item()) if max_steps_td is not None else 10
        log_probs: list[torch.Tensor] = []
        moves: list[torch.Tensor] = []
        for _ in range(max_steps):
            embeddings = self.encoder(state)
            log_p, move = self.decoder(state, embeddings, env, strategy=strategy, **kwargs)
            state.set("action", move)
            state = cast(TensorDict, env.step(state)["next"])
            log_probs.append(log_p)
            moves.append(move)
            if bool(cast(torch.Tensor, state["done"]).all()):
                break
        rows = state.batch_size[0]
        out: dict[str, Any] = {
            "reward": env.get_reward(state),
            "log_likelihood": torch.stack(log_probs, dim=1).sum(dim=1) if log_probs else torch.zeros(rows),
        }
        if return_actions and moves:
            out["actions"] = torch.stack(moves, dim=1)
        if num_starts > 1:
            out["reward"] = unbatchify(out["reward"], num_starts)
            out["log_likelihood"] = unbatchify(out["log_likelihood"], num_starts)
            if "actions" in out:
                out["actions"] = unbatchify(out["actions"], num_starts)
        return out


__all__ = ["ImprovementPolicy"]
