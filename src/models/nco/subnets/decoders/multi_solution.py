"""Several free (not start-forced) solutions per instance from one encoder pass.

:class:`~src.models.nco.common.autoregressive.policy.AutoregressivePolicy` decodes ``num_starts > 1`` solutions
per instance by forcing each one to start at a different node (POMO). Models whose diversity comes from the
decoder itself, such as MDAM (one decoder per path) and PolyNet (one bit-vector per strategy), need ``S`` copies
of each instance decoded *without* forced first moves, and the encoder should still run once per instance.

:class:`MultiSolutionPolicyMixin` provides that: :meth:`MultiSolutionPolicyMixin.decode_solutions` expands the
batch to ``[B * S]`` (row ``b * S + s`` is solution ``s`` of instance ``b``, the ``batchify`` order), encodes only
rows ``b * S`` and runs the shared decoding loop with ``num_starts=1``. The decoder's ``pre_decoder_hook`` then
receives a state of ``B * S`` rows and encoder outputs of ``B`` rows, and recovers ``S`` with
:func:`solutions_per_instance`.

This replaces the upstream per-model decoding loops (WSmart-Route ``logic/src/models/subnets/decoders/mdam`` and
``decoders/polynet``), which ran their own ``while not done`` loops.

Attributes:
    MultiSolutionPolicyMixin: Mixin for :class:`AutoregressivePolicy` subclasses.
    solutions_per_instance: ``S`` from the state and encoder batch sizes.

Example:
    >>> class MyPolicy(MultiSolutionPolicyMixin, AutoregressivePolicy): ...
    >>> out = policy.decode_solutions(td, env, "sampling", num_solutions=8)   # rows B * 8
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDict, TensorDictBase

from .....exceptions import ConfigurationError
from ...common.autoregressive.policy import AutoregressivePolicy
from ...common.decoding import batchify


def solutions_per_instance(rows: int, instances: int) -> int:
    """Number of solutions per instance when ``rows`` decoding rows share ``instances`` encoder rows.

    Args:
        rows: Rows of the decoding state.
        instances: Rows of the encoder output.

    Returns:
        ``rows // instances``.

    Raises:
        ConfigurationError: If ``rows`` is not a multiple of ``instances``.
    """
    if instances <= 0 or rows % instances != 0:
        raise ConfigurationError(f"{rows} decoding rows do not split evenly over {instances} encoded instances")
    return rows // instances


class MultiSolutionPolicyMixin:
    """Decode ``S`` free solutions per instance with a single encoder pass.

    Use as ``class P(MultiSolutionPolicyMixin, AutoregressivePolicy)``.

    Attributes:
        _encode_stride: While decoding several solutions, encode only every ``_encode_stride``-th row.
    """

    _encode_stride: int = 1

    def encode(self, td: TensorDictBase, **kwargs: Any) -> Any:
        """Encode the distinct instances only (every ``_encode_stride``-th row of an expanded batch).

        Args:
            td: State ``[B]`` or ``[B * S]``.
            kwargs: Encoder options.

        Returns:
            Encoder output for ``B`` instances.
        """
        stride = self._encode_stride
        if stride > 1:
            index = torch.arange(0, td.batch_size[0], stride, device=td.device)
            td = cast(TensorDictBase, td[index])
        return cast(Any, super()).encode(td, **kwargs)

    def decode_solutions(
        self,
        td: TensorDictBase,
        env: Any,
        strategy: str,
        num_solutions: int,
        select_best: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Decode ``num_solutions`` free solutions of every instance.

        Args:
            td: Reset state ``[B]`` (not modified).
            env: Environment.
            strategy: ``"greedy"`` or ``"sampling"`` (any non-multistart registered strategy).
            num_solutions: Solutions per instance ``S``.
            select_best: Keep the best solution of each instance (rows ``B``).
            kwargs: :meth:`AutoregressivePolicy.forward` options (``actions`` ``[B * S, L]``, ``max_steps``,
                ``return_td`` and strategy arguments).

        Returns:
            The policy output with ``B * S`` rows (``B`` with ``select_best``).

        Raises:
            ConfigurationError: For a multistart or beam-search strategy.
        """
        if strategy.startswith("multistart") or strategy == "beam_search":
            raise ConfigurationError(f"decode_solutions needs a single-start strategy, got {strategy!r}")
        batch = td.batch_size[0]
        expanded = cast(TensorDict, batchify(td, num_solutions)) if num_solutions > 1 else cast(TensorDict, td)
        previous = self._encode_stride
        self._encode_stride = max(int(num_solutions), 1)
        try:
            out = AutoregressivePolicy.forward(
                cast(AutoregressivePolicy, self), expanded, env, strategy=strategy, num_starts=1, **kwargs
            )
        finally:
            self._encode_stride = previous
        if select_best and num_solutions > 1:
            out = select_best_solution(out, batch, num_solutions)
        return out


def select_best_solution(out: dict[str, Any], batch: int, num_solutions: int) -> dict[str, Any]:
    """Keep the highest-reward solution of each instance.

    Args:
        out: Policy output with ``batch * num_solutions`` rows.
        batch: Number of instances.
        num_solutions: Solutions per instance.

    Returns:
        A new output with ``batch`` rows (row-indexed entries ``reward``, ``log_likelihood``, ``entropy``,
        ``actions`` and ``td`` are reduced; other entries are kept).
    """
    reward = cast(torch.Tensor, out["reward"])
    best = reward.view(batch, num_solutions).argmax(dim=1)
    flat = torch.arange(batch, device=reward.device) * num_solutions + best
    reduced = dict(out)
    for key in ("reward", "log_likelihood", "entropy", "actions", "td"):
        if key in out and out[key] is not None:
            reduced[key] = out[key][flat]
    return reduced


__all__ = ["MultiSolutionPolicyMixin", "select_best_solution", "solutions_per_instance"]
