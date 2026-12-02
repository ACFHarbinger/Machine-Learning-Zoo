"""Decoding strategies and decoding utilities of the constructive NCO policies.

Adapted from WSmart-Route ``logic/src/utils/decoding`` (``base.py``, ``greedy.py``, ``sampling.py``,
``beam_search.py``, ``evaluate.py``, ``factory.py``, ``decoding_utils.py``).

Mask convention: every strategy receives ``mask`` with **True = feasible** (the environment convention).

A strategy turns per-step logits into an action: ``step(logits, mask) -> (action [B], log_prob [B],
entropy [B])``. Strategies are registered by name with :func:`register_decoding_strategy` and built with
:func:`get_decoding_strategy`; ``"multistart_greedy"`` / ``"multistart_sampling"`` are the same classes with
``multistart=True``. Differences from upstream: strategies accept an optional ``generator`` (a seeded
``torch.Generator`` for reproducible sampling) and :class:`BeamSearch` is driven by
:meth:`~src.models.nco.common.autoregressive.policy.AutoregressivePolicy.beam_search` on TensorDict states
instead of the legacy beam state objects.

Attributes:
    DecodingStrategy: Abstract strategy (logit processing, multistart hooks, best-of-starts selection).
    Greedy: Arg-max decoding.
    Sampling: Multinomial sampling.
    BeamSearch: Top-k expansion step used by beam search.
    Evaluate: Scores a given action sequence (teacher forcing).
    DECODING_STRATEGY_REGISTRY: Name -> strategy class.
    register_decoding_strategy: Class decorator.
    get_decoding_strategy: Build a strategy by name.
    top_k_filter, top_p_filter: Logit filters.
    batchify, unbatchify: Multistart expansion helpers (``repeat_interleave`` order).
    repeat_hidden, index_hidden: The same for encoder outputs and decoding caches.
    gather_by_index, get_log_likelihood: Indexing helpers.
    segment_topk_idx, backtrack: Beam-search helpers.
    CachedLookup: Cached indexed access.
    torch_lexsort: Lexicographic sort (primary key last).

Example:
    >>> strategy = get_decoding_strategy("sampling", temperature=0.7)
    >>> action, log_p, entropy = strategy.step(logits, mask)
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, TypeVar, cast

import numpy as np
import torch
import torch.nn.functional as F
from tensordict import TensorDictBase

from ....exceptions import ConfigurationError
from ....exceptions import EnvironmentError as DecodeError

NUMERICAL_EPSILON = 1e-8

TensorOrTD = TypeVar("TensorOrTD", torch.Tensor, TensorDictBase)


# ---------------------------------------------------------------------------- utilities


def torch_lexsort(keys: Sequence[torch.Tensor], dim: int = -1) -> torch.Tensor:
    """Lexicographic sort of 1-D keys, the **last** key being the primary one (``numpy.lexsort`` order).

    Args:
        keys: Sort keys of equal shape.
        dim: Dimension to sort along (only ``-1`` / ``0`` for 1-D keys).

    Returns:
        Long indices sorting the keys.
    """
    if len(keys) == 0:
        raise ConfigurationError("torch_lexsort needs at least one key")
    if keys[0].device.type != "cpu":
        # Accelerator path: chain stable sorts from the least to the most significant key.
        idx = keys[0].argsort(dim=dim, stable=True)
        for k in keys[1:]:
            idx = idx.gather(dim, k.gather(dim, idx).argsort(dim=dim, stable=True))
        return idx
    return torch.from_numpy(np.lexsort([k.cpu().numpy() for k in keys], axis=dim)).to(keys[0].device)


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the top-``k`` logits of each row, set the others to ``-inf``.

    Args:
        logits: Logits ``[B, N]``.
        k: Number of logits to keep (``<= 0`` keeps all).

    Returns:
        Filtered logits.
    """
    if k <= 0:
        return logits
    k = min(k, logits.size(-1))
    values, _ = torch.topk(logits, k, dim=-1)
    min_value = values[:, -1].unsqueeze(-1)
    return logits.masked_fill(logits < min_value, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus filter: keep the smallest set of logits whose cumulative probability reaches ``p``.

    Args:
        logits: Logits ``[B, N]``.
        p: Cumulative probability threshold (``>= 1`` keeps all).

    Returns:
        Filtered logits.
    """
    if p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cumulative_probs > p
    # Shift right to keep the first logit above the threshold.
    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
    sorted_indices_to_remove[:, 0] = False
    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
    return logits.masked_fill(indices_to_remove, float("-inf"))


def batchify(td: TensorOrTD, num_repeats: int) -> TensorOrTD:
    """Repeat each instance ``num_repeats`` times, keeping copies of an instance adjacent.

    Row ``b * num_repeats + s`` is copy ``s`` of instance ``b`` (``repeat_interleave`` order).

    Args:
        td: TensorDict or tensor ``[B, ...]``.
        num_repeats: Copies per instance.

    Returns:
        ``[B * num_repeats, ...]``.
    """
    if num_repeats <= 1:
        return td
    return cast(TensorOrTD, td.repeat_interleave(num_repeats, dim=0))


def unbatchify(td: TensorOrTD, num_repeats: int) -> TensorOrTD:
    """Undo :func:`batchify`.

    Args:
        td: TensorDict or tensor ``[B * num_repeats, ...]``.
        num_repeats: Copies per instance.

    Returns:
        A tensor ``[B, num_repeats, ...]``, or for a TensorDict the first copy of each instance ``[B, ...]``.
    """
    if isinstance(td, torch.Tensor):
        return td.view(-1, num_repeats, *td.shape[1:])
    batch_size = td.batch_size[0] // num_repeats
    indices = torch.arange(0, batch_size * num_repeats, num_repeats, device=td.device)
    return cast(TensorOrTD, td[indices])


def repeat_hidden(hidden: Any, num_repeats: int) -> Any:
    """:func:`batchify` for encoder outputs: tensors, TensorDicts, tuples/lists and dataclasses of tensors.

    Args:
        hidden: Encoder output with the batch on dim 0.
        num_repeats: Copies per instance.

    Returns:
        The same structure with every tensor repeated along dim 0.
    """
    if num_repeats <= 1 or hidden is None:
        return hidden
    if isinstance(hidden, (torch.Tensor, TensorDictBase)):
        return batchify(hidden, num_repeats)
    if isinstance(hidden, tuple):
        return tuple(repeat_hidden(h, num_repeats) for h in hidden)
    if isinstance(hidden, list):
        return [repeat_hidden(h, num_repeats) for h in hidden]
    if isinstance(hidden, dict):
        return {k: repeat_hidden(v, num_repeats) for k, v in hidden.items()}
    if hasattr(hidden, "__dataclass_fields__"):
        values = {name: repeat_hidden(getattr(hidden, name), num_repeats) for name in hidden.__dataclass_fields__}
        return type(hidden)(**values)
    return hidden


def index_hidden(hidden: Any, idx: torch.Tensor) -> Any:
    """Select rows (dim 0) of every tensor of an encoder output or decoding cache.

    Args:
        hidden: Tensor, TensorDict, tuple/list/dict or dataclass of tensors with the batch on dim 0.
        idx: Long row indices.

    Returns:
        The same structure with every tensor indexed by ``idx``.
    """
    if hidden is None:
        return None
    if isinstance(hidden, (torch.Tensor, TensorDictBase)):
        return hidden[idx]
    if isinstance(hidden, tuple):
        return tuple(index_hidden(h, idx) for h in hidden)
    if isinstance(hidden, list):
        return [index_hidden(h, idx) for h in hidden]
    if isinstance(hidden, dict):
        return {k: index_hidden(v, idx) for k, v in hidden.items()}
    if hasattr(hidden, "__dataclass_fields__"):
        values = {name: index_hidden(getattr(hidden, name), idx) for name in hidden.__dataclass_fields__}
        return type(hidden)(**values)
    return hidden


def gather_by_index(src: torch.Tensor, idx: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Gather rows of the last dimension: ``src[b, idx[b, ...], :]``.

    Args:
        src: Source ``[B, N, D]``.
        idx: Indices ``[B, ...]``.
        dim: Dimension to gather along.

    Returns:
        Gathered tensor ``[B, ..., D]``.
    """
    idx = idx.unsqueeze(-1).expand(*idx.shape, src.shape[-1])
    return src.gather(dim, idx)


def get_log_likelihood(
    log_probs: torch.Tensor,
    actions: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    return_sum: bool = True,
) -> torch.Tensor:
    """Log-likelihood of selected actions.

    Args:
        log_probs: Log-probabilities ``[B, L, N]`` / ``[B, N]``, or already selected ``[B, L]`` when
            ``actions`` is None.
        actions: Actions ``[B, L]`` or ``[B]``.
        mask: Optional per-step weights ``[B, L]`` (e.g. active steps).
        return_sum: Sum over steps (``[B]``) or return per step (``[B, L]``).

    Returns:
        Log-likelihood.
    """
    if actions is None:
        log_ll = log_probs
    elif log_probs.dim() == 3:
        log_ll = log_probs.gather(2, actions.unsqueeze(-1)).squeeze(-1)
    else:
        log_ll = log_probs.gather(1, actions.unsqueeze(-1)).squeeze(-1)
    if mask is not None:
        log_ll = log_ll * mask
    if return_sum:
        return log_ll.sum(dim=-1) if log_ll.dim() > 1 else log_ll
    return log_ll


def segment_topk_idx(x: torch.Tensor, k: int, ids: torch.Tensor) -> torch.Tensor:
    """Indices of the top-``k`` elements of each segment of ``x`` (segments given by sorted ``ids``).

    Args:
        x: Values ``[N]``.
        k: Elements to keep per segment.
        ids: Sorted segment ids ``[N]``.

    Returns:
        Indices of the kept elements.
    """
    assert x.dim() == 1
    assert ids.dim() == 1
    splits_ = torch.nonzero(ids[1:] - ids[:-1])
    if len(splits_) == 0:
        _, idx_topk = x.topk(min(k, x.size(0)))
        return idx_topk
    splits = torch.cat((ids.new_tensor([0]), splits_[:, 0] + 1))
    group_offsets = splits.new_zeros((int(splits.max()) + 1,))
    group_offsets[ids[splits]] = splits
    offsets = group_offsets[ids]
    idx_sorted = torch_lexsort((-(x if x.dtype != torch.uint8 else x.int()).detach(), ids))
    return idx_sorted[torch.arange(ids.size(0), device=ids.device) < offsets + k]


def backtrack(parents: list[torch.Tensor], actions: list[torch.Tensor]) -> torch.Tensor:
    """Rebuild beam action sequences from per-step parent pointers.

    Args:
        parents: Per step, the parent beam index of each beam ``[..., W]``.
        actions: Per step, the action of each beam ``[..., W]``.

    Returns:
        Sequences ``[..., W, L]`` aligned with the last step's beams.
    """
    if not parents:
        return torch.empty((0, 0), dtype=torch.long)
    cur_parent = parents[-1]
    reversed_aligned_sequences = [actions[-1]]
    for parent, sequence in reversed(list(zip(parents[:-1], actions[:-1], strict=False))):
        reversed_aligned_sequences.append(sequence.gather(-1, cur_parent))
        cur_parent = parent.gather(-1, cur_parent)
    return torch.stack(list(reversed(reversed_aligned_sequences)), -1)


class CachedLookup:
    """Indexed access that caches the last tensor-indexed view.

    Attributes:
        orig: Named data.
        data: Unnamed data.
        key: Last tensor key.
        current: Last indexed view.
    """

    def __init__(self, data: Any = None, **kwargs: Any) -> None:
        """Initialise the lookup.

        Args:
            data: Unnamed data indexed with tensor keys.
            kwargs: Named data.
        """
        self.orig = kwargs
        self.data = data
        self.key: torch.Tensor | None = None
        self.current: dict[str, Any] | None = None

    def __getitem__(self, key: Any) -> Any:
        """Index the data.

        Args:
            key: Tensor index (cached) or a name.

        Returns:
            The indexed data.

        Raises:
            KeyError: For an unknown name.
        """
        if torch.is_tensor(key):
            if self.key is None or key.shape != self.key.shape or not torch.equal(key, self.key):
                self.key = key
                self.current = {k: v[key] for k, v in self.orig.items()}
                if self.data is not None:
                    self.current["_data"] = self.data[key]
            assert self.current is not None
            if self.data is not None and not self.orig:
                return self.current["_data"]
            return self.current
        if key in self.orig:
            return self.orig[key]
        if self.data is not None:
            return self.data[key]
        raise KeyError(key)


# ---------------------------------------------------------------------------- strategies


class DecodingStrategy(ABC):
    """Abstract decoding strategy.

    Attributes:
        temperature: Softmax temperature.
        top_k: Keep only the top-k logits.
        top_p: Nucleus threshold.
        tanh_clipping: ``C * tanh(logits)`` clipping when > 0 (from "Neural Combinatorial Optimization with
            Reinforcement Learning", 2016, arXiv:1611.09940).
        mask_logits: Set infeasible logits to ``-inf``.
        multistart: Expand every instance ``num_starts`` times.
        num_starts: Starts per instance.
        select_best: Keep only the best start of each instance after decoding.
        generator: Optional torch generator for the random draws.
    """

    def __init__(
        self,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        tanh_clipping: float = 0.0,
        mask_logits: bool = True,
        multistart: bool = False,
        num_starts: int = 1,
        select_best: bool = False,
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialise the strategy.

        Args:
            temperature: Softmax temperature.
            top_k: Top-k filter.
            top_p: Nucleus filter.
            tanh_clipping: Tanh clipping constant (0 disables).
            mask_logits: Mask infeasible actions.
            multistart: Multistart expansion.
            num_starts: Starts per instance.
            select_best: Best-of-starts selection.
            generator: Torch generator for random draws.
            kwargs: Ignored (uniform constructor signature).
        """
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.tanh_clipping = tanh_clipping
        self.mask_logits = mask_logits
        self.multistart = multistart
        self.num_starts = num_starts
        self.select_best = select_best
        self.generator = generator

    @abstractmethod
    def step(
        self, logits: torch.Tensor, mask: torch.Tensor, td: TensorDictBase | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select actions from logits.

        Args:
            logits: Logits ``[B, N]``.
            mask: Feasible actions ``[B, N]`` (True = feasible).
            td: Optional state.

        Returns:
            ``(action, log_prob, entropy)``.
        """

    def pre_decoder_hook(self, td: TensorDictBase, env: Any) -> tuple[TensorDictBase, Any, int]:
        """Expand the batch for multistart decoding.

        Args:
            td: Reset state ``[B]``.
            env: Environment.

        Returns:
            ``(td, env, num_starts)`` with ``td`` of size ``B * num_starts``.
        """
        num_starts = 1
        if self.multistart and self.num_starts > 1:
            td = batchify(td, self.num_starts)
            num_starts = self.num_starts
        return td, env, num_starts

    def post_decoder_hook(
        self, td: TensorDictBase, env: Any, log_likelihood: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, TensorDictBase, Any]:
        """Keep the best start of each instance when ``select_best`` and ``multistart`` are set.

        Args:
            td: Final state ``[B * S]`` (its ``reward`` entry ranks the starts).
            env: Environment.
            log_likelihood: Log-likelihoods ``[B * S, ...]``.
            actions: Actions ``[B * S, L]``.

        Returns:
            ``(log_likelihood, actions, td, env)``.
        """
        if self.select_best and self.multistart:
            log_likelihood, actions, td = self._select_best(td, log_likelihood, actions, self.num_starts)
        return log_likelihood, actions, td, env

    def _select_best(
        self, td: TensorDictBase, log_likelihood: torch.Tensor, actions: torch.Tensor, num_starts: int
    ) -> tuple[torch.Tensor, torch.Tensor, TensorDictBase]:
        """Best start per instance by ``td["reward"]`` (log-likelihood when there is no reward).

        Args:
            td: Final state ``[B * S]``.
            log_likelihood: ``[B * S]`` or ``[B * S, L]``.
            actions: ``[B * S, L]``.
            num_starts: Starts per instance.

        Returns:
            ``(log_likelihood [B, ...], actions [B, L], td [B])``; ``td`` holds the best start's final state
            (upstream returned the first start's state).
        """
        reward = cast(torch.Tensor | None, td.get("reward", None))
        if reward is None:
            reward = log_likelihood if log_likelihood.dim() == 1 else log_likelihood.sum(-1)
        reward = reward.reshape(-1)
        batch_size = reward.shape[0] // num_starts
        best_idx = reward.view(batch_size, num_starts).argmax(dim=1)
        flat_best = torch.arange(batch_size, device=reward.device) * num_starts + best_idx
        return log_likelihood[flat_best], actions[flat_best], td[flat_best]

    def _process_logits(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Tanh clipping, masking, temperature, top-k and top-p, in that order.

        Args:
            logits: Raw logits ``[B, N]``.
            mask: Feasible actions ``[B, N]``.

        Returns:
            Processed logits.
        """
        if self.tanh_clipping > 0:
            logits = self.tanh_clipping * torch.tanh(logits)
        if self.mask_logits:
            logits = logits.masked_fill(~mask, float("-inf"))
        if self.temperature != 1.0:
            logits = logits / self.temperature
        if self.top_k is not None and self.top_k > 0:
            logits = top_k_filter(logits, self.top_k)
        if self.top_p is not None and 0 < self.top_p < 1:
            logits = top_p_filter(logits, self.top_p)
        return logits


DECODING_STRATEGY_REGISTRY: dict[str, tuple[type[DecodingStrategy], dict[str, Any]]] = {}

StrategyT = TypeVar("StrategyT", bound=type[DecodingStrategy])


def register_decoding_strategy(name: str, **defaults: Any) -> Callable[[StrategyT], StrategyT]:
    """Register a strategy class under ``name`` with default constructor arguments.

    Args:
        name: Strategy name (lower case).
        defaults: Constructor defaults bound to this name (e.g. ``multistart=True``).

    Returns:
        Class decorator. Re-registering a name with a different class replaces it and emits a ``RuntimeWarning``.
    """

    def wrapper(cls: StrategyT) -> StrategyT:
        key = name.lower()
        previous = DECODING_STRATEGY_REGISTRY.get(key)
        if previous is not None and previous[0] is not cls:
            warnings.warn(
                f"decoding strategy {key!r} re-registered: {previous[0].__name__} replaced by {cls.__name__}",
                RuntimeWarning,
                stacklevel=2,
            )
        DECODING_STRATEGY_REGISTRY[key] = (cls, dict(defaults))
        return cls

    return wrapper


def get_decoding_strategy(name: str, **kwargs: Any) -> DecodingStrategy:
    """Build the strategy registered as ``name``.

    Args:
        name: ``"greedy"``, ``"sampling"``, ``"beam_search"``, ``"evaluate"``, ``"multistart_greedy"``,
            ``"multistart_sampling"`` or any registered name.
        kwargs: Constructor arguments (override the registered defaults).

    Returns:
        The strategy.

    Raises:
        ConfigurationError: For an unknown name.
    """
    key = name.lower()
    if key not in DECODING_STRATEGY_REGISTRY:
        raise ConfigurationError(
            f"Unknown decoding strategy: {name}. Available: {sorted(DECODING_STRATEGY_REGISTRY.keys())}"
        )
    cls, defaults = DECODING_STRATEGY_REGISTRY[key]
    return cls(**{**defaults, **kwargs})


@register_decoding_strategy("greedy")
@register_decoding_strategy("multistart_greedy", multistart=True)
class Greedy(DecodingStrategy):
    """Greedy decoding: the most probable feasible action."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialise greedy decoding (temperature, top-k and top-p are ignored).

        Args:
            kwargs: Forwarded to :class:`DecodingStrategy`.
        """
        kwargs.pop("temperature", None)
        kwargs.pop("top_k", None)
        kwargs.pop("top_p", None)
        super().__init__(temperature=1.0, top_k=None, top_p=None, **kwargs)

    def step(
        self, logits: torch.Tensor, mask: torch.Tensor, td: TensorDictBase | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Arg-max action.

        Args:
            logits: Logits ``[B, N]``.
            mask: Feasible actions ``[B, N]``.
            td: Unused.

        Returns:
            ``(action, log_prob, zeros)``.
        """
        logits = self._process_logits(logits, mask)
        if logits.dtype in (torch.float16, torch.bfloat16):
            log_probs = F.log_softmax(logits.float(), dim=-1)
            action = log_probs.argmax(dim=-1)
            log_prob = log_probs.gather(1, action.unsqueeze(-1)).squeeze(-1)
            return action, log_prob, torch.zeros_like(log_prob)
        probs = F.softmax(logits, dim=-1)
        action = probs.argmax(dim=-1)
        eps = 1e-4 if probs.dtype == torch.float16 else NUMERICAL_EPSILON
        log_prob = torch.log(probs.gather(1, action.unsqueeze(-1)) + eps).squeeze(-1)
        return action, log_prob, torch.zeros_like(log_prob)


@register_decoding_strategy("sampling")
@register_decoding_strategy("multistart_sampling", multistart=True)
class Sampling(DecodingStrategy):
    """Sampling decoding: draw the action from the (filtered) distribution."""

    def step(
        self, logits: torch.Tensor, mask: torch.Tensor, td: TensorDictBase | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sampled action.

        Args:
            logits: Logits ``[B, N]``.
            mask: Feasible actions ``[B, N]``.
            td: Unused.

        Returns:
            ``(action, log_prob, entropy)``.
        """
        logits = self._process_logits(logits, mask)
        if logits.dtype in (torch.float16, torch.bfloat16):
            log_probs = F.log_softmax(logits.float(), dim=-1)
            probs = log_probs.exp()
            action = torch.multinomial(probs, num_samples=1, generator=self.generator).squeeze(-1)
            log_prob = log_probs.gather(1, action.unsqueeze(-1)).squeeze(-1)
            finite_logs = log_probs.masked_fill(~torch.isfinite(log_probs), 0.0)
            return action, log_prob, -(probs * finite_logs).sum(dim=-1)
        probs = F.softmax(logits, dim=-1)
        if self.mask_logits and mask is not None:
            probs = probs.masked_fill(~mask, 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        action = torch.multinomial(probs, num_samples=1, generator=self.generator).squeeze(-1)
        eps = 1e-4 if probs.dtype == torch.float16 else NUMERICAL_EPSILON
        log_prob = torch.log(probs.gather(1, action.unsqueeze(-1)) + eps).squeeze(-1)
        entropy = -(torch.where(probs > 0, probs * torch.log(probs.clamp(min=eps)), torch.zeros_like(probs))).sum(
            dim=-1
        )
        return action, log_prob, entropy


@register_decoding_strategy("beam_search")
class BeamSearch(DecodingStrategy):
    """Beam-search expansion step: the ``beam_width`` most probable actions of each row.

    Attributes:
        beam_width: Number of beams kept per instance.
    """

    def __init__(self, beam_width: int = 5, **kwargs: Any) -> None:
        """Initialise beam search.

        Args:
            beam_width: Beams per instance.
            kwargs: Forwarded to :class:`DecodingStrategy`.
        """
        super().__init__(**kwargs)
        self.beam_width = beam_width

    def log_probs(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Processed log-probabilities of every action.

        Args:
            logits: Logits ``[B, N]``.
            mask: Feasible actions ``[B, N]``.

        Returns:
            Log-probabilities ``[B, N]`` (``-inf`` where infeasible).
        """
        return F.log_softmax(self._process_logits(logits, mask), dim=-1)

    def step(
        self, logits: torch.Tensor, mask: torch.Tensor, td: TensorDictBase | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Top ``beam_width`` actions of each row.

        Args:
            logits: Logits ``[B, N]``.
            mask: Feasible actions ``[B, N]``.
            td: Unused.

        Returns:
            ``(actions [B, W], log_probs [B, W], zeros [B, W])``.
        """
        top_log_probs, top_actions = torch.topk(self.log_probs(logits, mask), self.beam_width, dim=-1)
        return top_actions, top_log_probs, torch.zeros_like(top_log_probs)


@register_decoding_strategy("evaluate")
class Evaluate(DecodingStrategy):
    """Score a given action sequence (teacher forcing).

    Attributes:
        actions: Actions to score ``[B, L]``.
        step_idx: Current step.
    """

    def __init__(self, actions: torch.Tensor | None = None, **kwargs: Any) -> None:
        """Initialise the evaluation strategy.

        Args:
            actions: Actions to score ``[B, L]``.
            kwargs: Forwarded to :class:`DecodingStrategy`.
        """
        super().__init__(**kwargs)
        self.actions = actions
        self.step_idx = 0

    def step(
        self, logits: torch.Tensor, mask: torch.Tensor, td: TensorDictBase | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Log-probability of the next given action.

        Args:
            logits: Logits ``[B, N]``.
            mask: Feasible actions ``[B, N]``.
            td: Unused.

        Returns:
            ``(action, log_prob, zeros)``.

        Raises:
            ConfigurationError: Without actions.
            DecodeError: When the actions run out before every episode is done.
        """
        if self.actions is None:
            raise ConfigurationError("Actions must be provided for the evaluate strategy")
        if self.step_idx >= self.actions.size(1):
            raise DecodeError(
                f"teacher actions ended after {self.actions.size(1)} steps before every episode was done; "
                "pad finished tours with the depot (0)"
            )
        log_probs = F.log_softmax(self._process_logits(logits, mask), dim=-1)
        action = self.actions[:, self.step_idx]
        log_prob = log_probs.gather(1, action.unsqueeze(-1)).squeeze(-1)
        self.step_idx += 1
        return action, log_prob, torch.zeros_like(log_prob)

    def reset(self) -> None:
        """Restart from the first action."""
        self.step_idx = 0


__all__ = [
    "DECODING_STRATEGY_REGISTRY",
    "BeamSearch",
    "CachedLookup",
    "DecodingStrategy",
    "Evaluate",
    "Greedy",
    "Sampling",
    "backtrack",
    "batchify",
    "gather_by_index",
    "get_decoding_strategy",
    "get_log_likelihood",
    "index_hidden",
    "register_decoding_strategy",
    "repeat_hidden",
    "segment_topk_idx",
    "top_k_filter",
    "top_p_filter",
    "torch_lexsort",
    "unbatchify",
]
