"""Autoregressive policy: encoder + step decoder + the generic decoding loop.

Adapted from WSmart-Route ``logic/src/models/common/autoregressive/policy.py`` and the decoding loop of
``logic/src/models/core/attention_model/policy.py`` (multistart expansion, forced start nodes, teacher forcing,
entropy of the active rows). Upstream ran that loop inside each model; here it is hosted once so a model only
supplies an encoder and an :class:`~src.models.nco.common.autoregressive.decoder.AutoregressiveDecoder`.

Changes from upstream (interface level): the decoding strategy object is built once per forward pass, the loop
stops with :class:`~src.exceptions.EnvironmentError` if the environment does not finish within
``env.max_num_steps``, the decoder mask is intersected with ``td["action_mask"]``, ``select_best`` keeps the
best start of every instance, and beam search runs on TensorDict states (:meth:`AutoregressivePolicy.beam_search`)
instead of the legacy beam state objects.

Attributes:
    forced_action_log_prob: Log-probability of a given action under masked logits.
    AutoregressivePolicy: Generic autoregressive policy.

Example:
    >>> policy = AutoregressivePolicy(encoder=MyEncoder(), decoder=MyDecoder(), env_name="tsp")
    >>> out = policy(env.reset(instances), env, strategy="greedy")
    >>> out["actions"].shape, out["reward"].shape
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase

from .....exceptions import ConfigurationError
from .....exceptions import EnvironmentError as DecodeError
from ..decoding import BeamSearch, backtrack, batchify, get_decoding_strategy, index_hidden
from .constructive import ConstructivePolicy
from .decoder import AutoregressiveDecoder
from .encoder import AutoregressiveEncoder


def forced_action_log_prob(logits: torch.Tensor, valid_mask: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """Log-probability of ``action`` under the masked softmax of ``logits``.

    Args:
        logits: Logits ``[B, N]``.
        valid_mask: Feasible actions ``[B, N]`` (True = feasible).
        action: Actions ``[B]``.

    Returns:
        Log-probabilities ``[B]``.
    """
    masked_logits = logits.masked_fill(~valid_mask, float("-inf"))
    if logits.dtype in (torch.float16, torch.bfloat16):
        return torch.log_softmax(masked_logits.float(), dim=-1).gather(1, action.unsqueeze(-1)).squeeze(-1)
    probs = torch.softmax(masked_logits, dim=-1)
    return torch.log(probs.gather(1, action.unsqueeze(-1)) + 1e-10).squeeze(-1)


class AutoregressivePolicy(ConstructivePolicy):
    """Encoder + step decoder with greedy, sampling, multistart, teacher-forced and beam-search decoding.

    Attributes:
        encoder: Instance encoder (``encoder(td) -> hidden``).
        decoder: Step decoder.
    """

    encoder: AutoregressiveEncoder | None
    decoder: AutoregressiveDecoder | None

    def __init__(
        self,
        encoder: AutoregressiveEncoder | None = None,
        decoder: AutoregressiveDecoder | None = None,
        env_name: str | None = None,
        embed_dim: int = 128,
        seed: int = 42,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the policy.

        Args:
            encoder: Instance encoder.
            decoder: Step decoder.
            env_name: Environment name.
            embed_dim: Embedding dimension.
            seed: Seed of the sampling generator.
            device: Device of the sampling generator.
            kwargs: Ignored.
        """
        super().__init__(
            encoder=encoder, decoder=decoder, env_name=env_name, embed_dim=embed_dim, seed=seed, device=device
        )

    def encode(self, td: TensorDictBase, **kwargs: Any) -> Any:
        """Run the encoder (override to add init embeddings, edges, ...).

        Args:
            td: Reset state ``[B]``.
            kwargs: Encoder options.

        Returns:
            Encoder output.

        Raises:
            ConfigurationError: Without an encoder.
        """
        if self.encoder is None:
            raise ConfigurationError(f"{type(self).__name__} has no encoder")
        return self.encoder(td, **kwargs)

    def _decoder(self) -> AutoregressiveDecoder:
        """The decoder, checked.

        Returns:
            The decoder.

        Raises:
            ConfigurationError: Without a decoder.
        """
        if self.decoder is None:
            raise ConfigurationError(f"{type(self).__name__} has no decoder")
        return self.decoder

    def _step_logits(self, td: TensorDictBase, cache: Any, num_starts: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Decoder logits and the feasible mask (decoder mask AND env mask).

        Args:
            td: Current state.
            cache: Decoding cache.
            num_starts: Starts per instance.

        Returns:
            ``(logits [B, N], mask [B, N])``.
        """
        logits, mask = self._decoder()(td, cache, num_starts)
        if logits.dim() == 3:
            logits = logits.squeeze(1)
        if mask.dim() == 3:
            mask = mask.squeeze(1)
        return logits, mask.bool() & cast(torch.Tensor, td["action_mask"])

    def forward(
        self,
        td: TensorDictBase,
        env: Any = None,
        strategy: str = "sampling",
        num_starts: int = 1,
        actions: torch.Tensor | None = None,
        start_nodes: torch.Tensor | None = None,
        select_best: bool = False,
        max_steps: int | None = None,
        return_td: bool = True,
        **decode_kwargs: Any,
    ) -> dict[str, Any]:
        """Encode then decode until every instance is done.

        Args:
            td: Reset state ``[B]`` (not modified).
            env: Routing environment.
            strategy: ``"greedy"``, ``"sampling"``, ``"multistart_greedy"``, ``"multistart_sampling"``,
                ``"beam_search"`` or any registered strategy.
            num_starts: Starts per instance. ``multistart_*`` strategies default it to ``env.get_num_starts``.
            actions: Teacher-forced actions ``[B * num_starts, L]`` to score instead of decoding.
            start_nodes: Forced first actions ``[B * num_starts]`` (default for multistart:
                ``env.select_start_nodes``).
            select_best: Keep only the best start of each instance (multistart only).
            max_steps: Decoding step guard (default ``env.max_num_steps``).
            return_td: Include the final state under ``"td"``.
            decode_kwargs: Strategy arguments (``temperature``, ``top_k``, ``top_p``, ``tanh_clipping``,
                ``beam_width``, ...).

        Returns:
            ``reward``, ``log_likelihood``, ``entropy`` ``[B']``, ``actions`` ``[B', L]`` and ``td``, where
            ``B' = B * num_starts`` (``B`` with ``select_best``).

        Raises:
            ConfigurationError: Without an environment, or with teacher actions of the wrong batch size.
            DecodeError: If decoding does not finish within ``max_steps``, or if teacher ``actions`` end before every
                episode is done.
        """
        if env is None:
            raise ConfigurationError("AutoregressivePolicy.forward needs an environment")
        if strategy == "beam_search":
            return self.beam_search(td, env, max_steps=max_steps, **decode_kwargs)
        if strategy.startswith("multistart") and num_starts <= 1:
            num_starts = int(env.get_num_starts(td))

        hidden = self.encode(td)
        decode_kwargs.setdefault("generator", self.generator)
        decoding = get_decoding_strategy(
            strategy, multistart=num_starts > 1, num_starts=num_starts, select_best=select_best, **decode_kwargs
        )

        batch = td.batch_size[0]
        if num_starts > 1:
            if start_nodes is None and actions is None:
                start_nodes = env.select_start_nodes(td, num_starts)
            state = cast(TensorDict, batchify(td, num_starts))
        else:
            state = cast(TensorDict, td.copy())
        state, env, cache = self._decoder().pre_decoder_hook(state, env, hidden, num_starts)
        rows = state.batch_size[0]
        if actions is not None and actions.size(0) != rows:
            raise ConfigurationError(f"teacher actions have {actions.size(0)} rows, expected {rows}")

        limit = max_steps if max_steps is not None else int(env.max_num_steps(state))
        log_likelihood = torch.zeros(rows, device=state.device)
        entropy = torch.zeros(rows, device=state.device)
        outputs: list[torch.Tensor] = []
        step = 0
        while not bool(cast(torch.Tensor, state["done"]).all()):
            if actions is not None and step >= actions.size(1):
                raise DecodeError(
                    f"teacher actions ended after {actions.size(1)} steps before every episode was done; "
                    "pad finished tours with the depot (0)"
                )
            if step >= limit:
                raise DecodeError(f"decoding did not finish within {limit} steps")
            logits, mask = self._step_logits(state, cache, num_starts)
            active = ~cast(torch.Tensor, state["done"]).reshape(-1)
            if actions is not None:
                action = actions[:, step].long()
                log_p = forced_action_log_prob(logits, mask, action)
            elif step == 0 and start_nodes is not None:
                action = start_nodes.to(state.device).long()
                log_p = forced_action_log_prob(logits, mask, action)
            else:
                action, log_p, entropy_step = decoding.step(logits, mask, state)
                entropy = entropy + entropy_step * active.float()
            state["action"] = action
            state = cast(TensorDict, env.step(state)["next"])
            log_likelihood = log_likelihood + log_p * active.float()
            outputs.append(action)
            step += 1

        actions_out = (
            torch.stack(outputs, dim=1) if outputs else torch.zeros(rows, 0, dtype=torch.long, device=state.device)
        )
        reward = env.get_reward(state, actions_out)
        if select_best and num_starts > 1:
            best = reward.view(batch, num_starts).argmax(dim=1)
            flat = torch.arange(batch, device=reward.device) * num_starts + best
            reward, log_likelihood, entropy = reward[flat], log_likelihood[flat], entropy[flat]
            actions_out, state = actions_out[flat], cast(TensorDict, state[flat])
        out: dict[str, Any] = {
            "reward": reward,
            "log_likelihood": log_likelihood,
            "actions": actions_out,
            "entropy": entropy,
        }
        if return_td:
            out["td"] = state
        return out

    @torch.no_grad()
    def beam_search(
        self,
        td: TensorDictBase,
        env: Any,
        beam_width: int = 5,
        max_steps: int | None = None,
        **decode_kwargs: Any,
    ) -> dict[str, Any]:
        """Beam search over TensorDict states; returns the best beam of each instance by reward.

        Beam ``w`` of instance ``b`` lives at row ``b * beam_width + w``. Every step, each beam proposes all
        feasible actions scored by the running sum of log-probabilities, the ``beam_width`` best candidates of
        each instance survive, and the parent pointers rebuild the sequences at the end (``backtrack``). A
        finished beam can only take the depot with probability 1, so its score is carried unchanged.

        Args:
            td: Reset state ``[B]``.
            env: Routing environment.
            beam_width: Beams per instance.
            max_steps: Step guard (default ``env.max_num_steps``).
            decode_kwargs: Logit processing options (``temperature``, ``tanh_clipping``, ...).

        Returns:
            ``reward`` ``[B]``, ``log_likelihood`` ``[B]`` (beam score of the returned beam), ``actions``
            ``[B, L]``, ``entropy`` (zeros) ``[B]``, ``beam_actions`` ``[B, W, L]``, ``beam_reward`` ``[B, W]``
            and ``td`` (final states of the returned beams).

        Raises:
            DecodeError: If decoding does not finish within ``max_steps``.
        """
        decode_kwargs.pop("generator", None)
        strategy = BeamSearch(beam_width=beam_width, **decode_kwargs)
        batch, width = td.batch_size[0], beam_width
        hidden = self.encode(td)
        state = cast(TensorDict, batchify(td, width)) if width > 1 else cast(TensorDict, td.copy())
        state, env, cache = self._decoder().pre_decoder_hook(state, env, hidden, width)
        device = state.device
        score = torch.zeros(batch, width, device=device)
        if width > 1:
            score[:, 1:] = -1e9  # copies of beam 0 only fill the beam once real candidates run out
        offsets = (torch.arange(batch, device=device) * width).unsqueeze(-1)
        parents: list[torch.Tensor] = []
        chosen: list[torch.Tensor] = []
        limit = max_steps if max_steps is not None else int(env.max_num_steps(state))
        step = 0
        while not bool(cast(torch.Tensor, state["done"]).all()):
            if step >= limit:
                raise DecodeError(f"beam search did not finish within {limit} steps")
            logits, mask = self._step_logits(state, cache, width)
            log_p = strategy.log_probs(logits, mask)
            num_nodes = log_p.size(-1)
            candidates = (score.reshape(-1, 1) + log_p).view(batch, width * num_nodes)
            score, top_idx = candidates.topk(width, dim=-1)
            parent = torch.div(top_idx, num_nodes, rounding_mode="floor")
            action = top_idx % num_nodes
            flat_parent = (offsets + parent).reshape(-1)
            state = cast(TensorDict, state[flat_parent])
            cache = index_hidden(cache, flat_parent)
            state["action"] = action.reshape(-1)
            state = cast(TensorDict, env.step(state)["next"])
            parents.append(parent)
            chosen.append(action)
            step += 1

        if chosen:
            sequences = backtrack(parents, chosen)
        else:
            sequences = torch.zeros(batch, width, 0, dtype=torch.long, device=device)
        beam_reward = env.get_reward(state, sequences.reshape(batch * width, -1)).view(batch, width)
        best = beam_reward.argmax(dim=-1)
        rows = torch.arange(batch, device=device)
        return {
            "reward": beam_reward[rows, best],
            "log_likelihood": score[rows, best],
            "actions": sequences[rows, best],
            "entropy": torch.zeros(batch, device=device),
            "beam_actions": sequences,
            "beam_reward": beam_reward,
            "td": state[rows * width + best],
        }


__all__ = ["AutoregressivePolicy", "forced_action_log_prob"]
