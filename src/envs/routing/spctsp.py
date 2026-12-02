"""Stochastic Prize-Collecting TSP (SPCTSP): environment and static evaluator.

Adapted from WSmart-Route ``logic/src/envs/spctsp.py``. The instances are PCTSP instances (the PCTSP generator
already draws a ``stochastic_prize`` next to the ``deterministic_prize``); the difference is the prize the route
actually collects: in SPCTSP it is the stochastic one, revealed only when a customer is visited. The policy should
therefore only observe the expected (deterministic) prize, the penalties and the prize collected so far, which is
what the PCTSP embeddings registered for ``"spctsp"`` use.

State keys are those of :mod:`src.envs.routing.pctsp`, with ``real_prize`` built from ``stochastic_prize``.

Attributes:
    SPCTSPGenerator: The PCTSP generator (alias, as upstream).
    SPCTSPEnv: SPCTSP environment.
    SPCTSP: Static evaluator (the PCTSP cost: tour length plus remaining penalty).
    SPCTSP_SPEC: Problem specification.

Example:
    >>> env = SPCTSPEnv(num_loc=10, seed=0)
    >>> td = env.reset(batch_size=[2])
    >>> bool((td["real_prize"][:, 1:] == td["stochastic_prize"]).all())
    True
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from .pctsp import PCTSP, PCTSPEnv, PCTSPGenerator
from .registry import register_routing_env, register_routing_generator
from .spec import PROBLEMS, ProblemSpec

# SPCTSP draws on the PCTSP generator, whose instances carry the stochastic prize.
SPCTSPGenerator = PCTSPGenerator
register_routing_generator("spctsp")(PCTSPGenerator)


class SPCTSP(PCTSP):
    """Static evaluation of SPCTSP tours (identical to PCTSP: length plus the penalties of skipped customers)."""

    NAME = "spctsp"

    @staticmethod
    def evaluate_tour(
        dataset: Mapping[str, Any],
        pi: torch.Tensor,
        dist_matrix: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """PCTSP evaluation of ``pi``.

        Args:
            dataset: Instance or reset state.
            pi: Tours ``[B, L]``.
            dist_matrix: Optional distance matrix.
            kwargs: Forwarded.

        Returns:
            See :meth:`~src.envs.routing.pctsp.PCTSP.evaluate_tour`.
        """
        return PCTSP.evaluate_tour(dataset, pi, dist_matrix=dist_matrix, **kwargs)


@register_routing_env("spctsp")
class SPCTSPEnv(PCTSPEnv):
    """SPCTSP environment: a PCTSP environment that collects the stochastic prize."""

    name: str = "spctsp"
    stochastic: bool = True
    problem = SPCTSP

    def __init__(
        self,
        generator: PCTSPGenerator | None = None,
        generator_params: dict[str, Any] | None = None,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Initialise the SPCTSP environment.

        Args:
            generator: Instance generator (built from ``generator_params`` / ``kwargs`` when None).
            generator_params: Generator parameters (``num_loc``, ``penalty_factor``, ``prize_required``, ``seed``).
            device: Device of the episode tensors.
            kwargs: Generator parameters when ``generator_params`` is None.
        """
        generator_params = generator_params or kwargs
        if generator is None:
            generator = SPCTSPGenerator(**generator_params, device=device)
        super().__init__(generator=generator, generator_params=generator_params, device=device, **kwargs)


def _spctsp_objective(neg_reward: Any, **kwargs: Any) -> float:
    """SPCTSP objective (negative length plus remaining penalty).

    Args:
        neg_reward: Tour length plus remaining penalty.
        kwargs: Unused.

    Returns:
        ``-neg_reward``.
    """
    return -float(neg_reward)


SPCTSP_SPEC = PROBLEMS.register(
    ProblemSpec(
        name="spctsp",
        objective=_spctsp_objective,
        metrics=("cost", "reward", "saved_penalty", "length"),
        env_target=f"{__name__}:SPCTSPEnv",
        expand_pool=True,
    )
)

__all__ = ["SPCTSP", "SPCTSP_SPEC", "SPCTSPEnv", "SPCTSPGenerator"]
