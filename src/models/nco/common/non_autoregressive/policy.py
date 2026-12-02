"""Base class of the non-autoregressive policies: one heatmap prediction, then construction.

Adapted from WSmart-Route ``logic/src/models/common/non_autoregressive/policy.py``. Changes (interface level):
``common_decoding`` works on a copy of ``td`` (``env.step`` returns the next state instead of updating in place),
stops with :class:`~src.exceptions.EnvironmentError` past ``env.max_num_steps``, passes the policy's seeded
generator to sampling strategies, and stores the episode reward in ``td["reward"]`` before the best-of-starts
selection.

Attributes:
    NonAutoregressivePolicy: Heatmap encoder + heatmap decoder.

Example:
    >>> policy = MyHeatmapPolicy(encoder=MyHeatmapEncoder(), decoder=MyHeatmapStep())
    >>> log_probs, actions, td_final, env = policy.common_decoding("greedy", env.reset(td), env, heatmap)
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase
from torch import nn

from .....exceptions import ConfigurationError
from .....exceptions import EnvironmentError as DecodeError
from ..decoding import batchify, get_decoding_strategy
from .decoder import NonAutoregressiveDecoder
from .encoder import NonAutoregressiveEncoder


class NonAutoregressivePolicy(nn.Module):
    """Heatmap encoder + decoder.

    Subclasses usually override :meth:`forward` to call :meth:`common_decoding` and assemble the policy
    output; the default :meth:`forward` delegates to ``decoder(td, heatmap, env, strategy=..., num_starts=...)``
    (a decoder that returns the full output dict) as upstream did.

    Attributes:
        encoder: Heatmap encoder.
        decoder: Heatmap decoder.
        env_name: Environment name.
        embed_dim: Latent dimension.
        generator: Seeded torch generator for sampling strategies.
    """

    def __init__(
        self,
        encoder: NonAutoregressiveEncoder | None = None,
        decoder: NonAutoregressiveDecoder | None = None,
        env_name: str | None = None,
        embed_dim: int = 128,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Initialise the policy.

        Args:
            encoder: Heatmap encoder.
            decoder: Heatmap decoder.
            env_name: Environment name.
            embed_dim: Latent dimension.
            seed: Seed of the sampling generator (an addition to upstream).
            kwargs: Ignored.
        """
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.env_name = env_name
        self.embed_dim = embed_dim
        self.generator = torch.Generator().manual_seed(seed)
        self._strategy: str | None = None

    def forward(
        self,
        td: TensorDictBase,
        env: Any = None,
        strategy: str = "sampling",
        num_starts: int = 1,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Predict the heatmap, then let the decoder construct the solution.

        Args:
            td: Reset state ``[B]``.
            env: Environment.
            strategy: Decoding strategy name.
            num_starts: Starts per instance.
            kwargs: Encoder and decoder options.

        Returns:
            The decoder output plus ``heatmap``.
        """
        encoder_out = self.encoder(td, **kwargs) if self.encoder is not None else None
        heatmap = encoder_out[0] if isinstance(encoder_out, tuple) else encoder_out
        out: dict[str, Any]
        if self.decoder is not None and heatmap is not None:
            out = self.decoder(td, heatmap, env, strategy=strategy, num_starts=num_starts, **kwargs)
        else:
            out = {}
        out["heatmap"] = heatmap
        return out

    def set_strategy(self, strategy: str, **kwargs: Any) -> None:
        """Remember a decoding strategy and its options (stored as ``_<name>`` attributes).

        Args:
            strategy: Strategy name.
            kwargs: Strategy options.
        """
        self._strategy = strategy
        for key, value in kwargs.items():
            setattr(self, f"_{key}", value)

    def common_decoding(
        self,
        strategy: str,
        td: TensorDictBase,
        env: Any,
        heatmap: torch.Tensor,
        actions: torch.Tensor | None = None,
        max_steps: int | None = None,
        **decoding_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, TensorDict, Any]:
        """Step-by-step construction driven by the heatmap.

        Args:
            strategy: Strategy name (``"evaluate"`` is forced when ``actions`` are given).
            td: Reset state ``[B]`` (not modified).
            env: Environment.
            heatmap: Heatmap ``[B, ...]``.
            actions: Actions ``[B, L]`` to score.
            max_steps: Step guard (default ``env.max_num_steps``).
            decoding_kwargs: Strategy options (``multistart``, ``num_starts``, ``select_best``, ...).

        Returns:
            ``(log_probs [B', L], actions [B', L], td, env)`` with ``B' = B * num_starts`` (``B`` with
            ``select_best``); ``td["reward"]`` ``[B']`` holds the episode reward.

        Raises:
            ConfigurationError: Without a decoder.
            DecodeError: If construction does not finish within ``max_steps``.
        """
        if self.decoder is None:
            raise ConfigurationError("common_decoding requires a decoder")
        if actions is not None:
            strategy = "evaluate"
            decoding_kwargs["actions"] = actions
        decoding_kwargs.setdefault("generator", self.generator)
        strategy_obj = get_decoding_strategy(strategy, **decoding_kwargs)
        state, env, num_starts_hook = strategy_obj.pre_decoder_hook(cast(TensorDict, td.copy()), env)
        num_starts = int(decoding_kwargs.get("num_starts", decoding_kwargs.get("num_samples", num_starts_hook)) or 1)
        if num_starts > 1:
            if state.size(0) != heatmap.size(0) * num_starts and state.size(0) == heatmap.size(0):
                state = batchify(state, num_starts)
            if heatmap.size(0) != state.size(0):
                heatmap = batchify(heatmap, num_starts)

        limit = max_steps if max_steps is not None else int(env.max_num_steps(state))
        actions_list: list[torch.Tensor] = []
        log_probs_list: list[torch.Tensor] = []
        while not bool(cast(torch.Tensor, state["done"]).all()):
            if len(actions_list) >= limit:
                raise DecodeError(f"construction did not finish within {limit} steps")
            logits, mask = self.decoder(state, heatmap, env)
            mask = mask.bool() & cast(torch.Tensor, state["action_mask"])
            action, log_prob, _ = strategy_obj.step(logits, mask, state)
            actions_list.append(action)
            log_probs_list.append(log_prob)
            state.set("action", action)
            state = cast(TensorDict, env.step(state)["next"])

        rows = state.batch_size[0]
        actions_result = (
            torch.stack(actions_list, dim=1) if actions_list else torch.zeros(rows, 0, dtype=torch.long)
        )
        log_probs = torch.stack(log_probs_list, dim=1) if log_probs_list else torch.zeros(rows, 0)
        state.set("reward", env.get_reward(state, actions_result))
        log_probs, actions_result, out_td, env = strategy_obj.post_decoder_hook(state, env, log_probs, actions_result)
        return log_probs, actions_result, cast(TensorDict, out_td), env


__all__ = ["NonAutoregressivePolicy"]
