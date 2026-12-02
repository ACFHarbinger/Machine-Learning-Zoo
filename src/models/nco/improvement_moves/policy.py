"""Shared refinement loop of the k-opt improvement models (DACT, N2S, NeuOpt), with move replay.

Adapted from the ``forward`` of WSmart-Route ``logic/src/models/common/improvement/policy.py`` and of the N2S /
NeuOpt policies (``logic/src/models/core/{n2s,neuopt}/policy.py``), which repeat the same loop with a different
move executor. The loop is hosted once here; a model overrides the hooks:

* :meth:`MoveImprovementPolicy.prepare_state`: ``env.reset`` plus model-specific setup (N2S request map);
* :meth:`MoveImprovementPolicy.init_search`: per-trajectory search memory (N2S removal history);
* :meth:`MoveImprovementPolicy.decoder_kwargs`: extra decoder arguments for a step;
* :meth:`MoveImprovementPolicy.apply_move`: execute a move (default: ``env.step``, i.e. the env's 2-opt);
* :meth:`MoveImprovementPolicy.update_search`: update the search memory after a move.

Additions to upstream (interface level):

* ``actions=[B', T, k]`` replays given moves: each decoder scores the supplied move instead of choosing one, so
  ``log_likelihood`` is the log-probability of those moves under the current parameters. PPO re-evaluates its
  rollouts this way. Upstream accepted ``actions`` in ``**kwargs`` and ignored it (it decoded new moves).
* The output also carries the final tours under ``solution``.
* :meth:`MoveImprovementPolicy.manual_seed` re-seeds the decoder's sampling generator.

Attributes:
    MoveImprovementPolicy: Improvement policy with a move-replay path.

Example:
    >>> out = policy(td, env, strategy="sampling", max_steps=5)
    >>> again = policy(td, env, actions=out["actions"])   # same moves, same log-likelihood
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase

from ....exceptions import ConfigurationError
from ..common.decoding import batchify, unbatchify
from ..common.improvement import ImprovementPolicy


class MoveImprovementPolicy(ImprovementPolicy):
    """Improvement policy whose ``forward`` can replay given moves (see the module docstring)."""

    def manual_seed(self, seed: int) -> None:
        """Re-seed the decoder's sampling generator and the policy's own generators.

        Args:
            seed: Seed.
        """
        self.generator.manual_seed(seed)
        self.rng.seed(seed)
        decoder_gen = getattr(self.decoder, "generator", None)
        if isinstance(decoder_gen, torch.Generator):
            decoder_gen.manual_seed(seed)

    # ------------------------------------------------------------------ hooks

    def prepare_state(self, td: TensorDictBase, env: Any, **kwargs: Any) -> TensorDict:
        """Initial improvement state (default ``env.reset(td)``).

        Args:
            td: Instance or reset state.
            env: Improvement environment.
            kwargs: Forward options.

        Returns:
            The initial state.
        """
        return cast(TensorDict, env.reset(td))

    def init_search(self, state: TensorDict, **kwargs: Any) -> dict[str, Any]:
        """Search memory of the trajectories (default: none).

        Args:
            state: Initial state ``[B']``.
            kwargs: Forward options.

        Returns:
            Memory dict.
        """
        return {}

    def decoder_kwargs(self, memory: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Extra decoder arguments of one step.

        Args:
            memory: Search memory.
            kwargs: Forward options.

        Returns:
            Keyword arguments (default: the forward options).
        """
        return dict(kwargs)

    def apply_move(self, state: TensorDict, move: torch.Tensor, env: Any, memory: dict[str, Any]) -> TensorDict:
        """Execute a move (default: the environment's own transition).

        Args:
            state: Current state.
            move: Move ``[B', k]``.
            env: Improvement environment.
            memory: Search memory.

        Returns:
            The next state.
        """
        state = state.copy()
        state.set("action", move)
        return cast(TensorDict, env.step(state)["next"])

    def update_search(self, memory: dict[str, Any], move: torch.Tensor) -> None:
        """Update the search memory after a move (default: nothing).

        Args:
            memory: Search memory (updated in place).
            move: Applied move.
        """

    # ------------------------------------------------------------------ loop

    def forward(
        self,
        td: TensorDictBase,
        env: Any = None,
        strategy: str = "greedy",
        num_starts: int = 1,
        max_steps: int | None = None,
        phase: str = "train",
        return_actions: bool = True,
        actions: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Apply up to ``max_steps`` refinement moves (or replay the given ``actions``).

        Args:
            td: Instance or reset state ``[B]`` (not modified).
            env: Improvement environment.
            strategy: ``"greedy"`` (argmax) or anything else (sampling), as upstream.
            num_starts: Parallel trajectories per instance.
            max_steps: Refinement steps (default ``td["max_steps"]`` or 10); ignored with ``actions``.
            phase: ``"train"``, ``"val"`` or ``"test"`` (informational).
            return_actions: Include the applied moves.
            actions: Moves to replay ``[B * num_starts, T, k]`` (``T`` steps) or, with ``num_starts > 1``, the
                multistart output layout ``[B, num_starts, T, k]``.
            kwargs: Decoder options.

        Returns:
            ``reward`` and ``log_likelihood`` ``[B]`` (``[B, S]`` for multistart), ``solution`` ``[B, N+1]``
            (``[B, S, N+1]``) and, with ``return_actions``, ``actions`` ``[B, T, k]`` (``[B, S, T, k]``).

        Raises:
            ConfigurationError: Without an environment, encoder or decoder, or with replay moves of the wrong
                batch size.
        """
        if env is None:
            raise ConfigurationError(f"{type(self).__name__}.forward needs an improvement environment")
        if self.encoder is None or self.decoder is None:
            raise ConfigurationError(f"{type(self).__name__} needs both an encoder and a decoder")
        state = self.prepare_state(td, env, **kwargs)
        if num_starts > 1:
            state = cast(TensorDict, batchify(state, num_starts))
        rows = state.batch_size[0]
        if actions is not None:
            if num_starts > 1 and actions.dim() == 4:
                # the multistart output layout [B, S, T, k]: undo unbatchify (row b * S + s)
                actions = actions.reshape(-1, *actions.shape[2:])
            if actions.size(0) != rows:
                raise ConfigurationError(f"replay moves have {actions.size(0)} rows, expected {rows}")
            actions = actions.long()
            max_steps = int(actions.size(1))
        elif max_steps is None:
            max_steps = env.max_num_steps(state) if hasattr(env, "max_num_steps") else 10
        memory = self.init_search(state, **kwargs)
        log_probs: list[torch.Tensor] = []
        moves: list[torch.Tensor] = []
        for step in range(int(cast(int, max_steps))):
            embeddings = self.encoder(state)
            given = actions[:, step] if actions is not None else None
            log_p, move = self.decoder(
                state, embeddings, env, strategy=strategy, move=given, **self.decoder_kwargs(memory, **kwargs)
            )
            state = self.apply_move(state, move, env, memory)
            self.update_search(memory, move)
            log_probs.append(log_p)
            moves.append(move)
            if actions is None and bool(cast(torch.Tensor, state["done"]).all()):
                break
        out: dict[str, Any] = {
            "reward": env.get_reward(state),
            "log_likelihood": (
                torch.stack(log_probs, dim=1).sum(dim=1) if log_probs else torch.zeros(rows, device=state.device)
            ),
            "solution": state["solution"],
        }
        out.update(self.extra_outputs(state))
        if return_actions and moves:
            out["actions"] = torch.stack(moves, dim=1)
        if num_starts > 1:
            for key in list(out):
                if isinstance(out[key], torch.Tensor) and out[key].size(0) == rows:
                    out[key] = unbatchify(out[key], num_starts)
        return out

    def extra_outputs(self, state: TensorDict) -> dict[str, Any]:
        """Model-specific outputs taken from the final state (default: none).

        Args:
            state: Final state.

        Returns:
            Extra output entries.
        """
        return {}


__all__ = ["MoveImprovementPolicy"]
