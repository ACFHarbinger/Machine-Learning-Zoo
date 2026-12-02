"""DeepACO policy: a learned edge heatmap guides an ant colony that samples TSP tours.

From "DeepACO: Neural-enhanced Ant Systems for Combinatorial Optimization" (2023, arXiv:2309.14032). Adapted from
WSmart-Route ``logic/src/models/core/deepaco/policy.py`` and ``model.py``. Changes (interface level):

* Only the ``tsp`` environment is supported: the upstream ant construction builds Hamiltonian cycles and ignores
  capacities, prizes and penalties. Other environments raise :class:`~src.exceptions.ConfigurationError`.
* The decoder's generator is seeded with the policy ``seed`` (upstream: a fixed 42), and :meth:`manual_seed`
  re-seeds it.
* ``strategy`` / ``select_best`` are accepted for the zoo policy contract and ignored (ant construction always
  samples, as upstream).

Training: upstream's ``DeepACO`` wrapper is REINFORCE on the best-ant reward and the mean ant log-likelihood
with a batch-mean baseline (its ``"rollout"`` option is ``reward.mean()``) or an EMA (``"exponential"``,
``beta = 0.8``). In the zoo use ``REINFORCE(env, policy, baseline="mean")`` (or ``"exponential"``).

Attributes:
    DeepACOPolicy: Registered as ``"nco_deepaco"``.

Example:
    >>> policy = DeepACOPolicy(env_name="tsp", embed_dim=16, num_encoder_layers=1, num_heads=2, n_ants=8)
    >>> out = policy(env.reset(instances), env)
    >>> out["actions"].shape  # [B, N + 1]: every customer, then the depot
"""

from __future__ import annotations

from typing import Any, cast

from tensordict import TensorDictBase

from ....exceptions import ConfigurationError
from ...registry import register_model
from ..common.non_autoregressive import NonAutoregressiveEncoder, NonAutoregressivePolicy
from .decoder import ACODecoder
from .encoder import DeepACOEncoder

#: Environments whose solutions the ant construction produces.
SUPPORTED_ENVS = ("tsp",)


def check_env_supported(env_name: str | None, model: str = "DeepACO") -> None:
    """Raise unless the environment is supported by the ant construction.

    Args:
        env_name: Environment name (None is accepted: checked at call time).
        model: Model name for the message.

    Raises:
        ConfigurationError: For an unsupported environment.
    """
    if env_name is not None and env_name not in SUPPORTED_ENVS:
        raise ConfigurationError(
            f"{model} supports {SUPPORTED_ENVS} only: its ant construction builds Hamiltonian tours and ignores "
            f"the constraints of {env_name!r}"
        )


@register_model("nco_deepaco")
class DeepACOPolicy(NonAutoregressivePolicy):
    """Heatmap encoder + ant colony decoder."""

    def __init__(
        self,
        encoder: NonAutoregressiveEncoder | None = None,
        decoder: ACODecoder | None = None,
        embed_dim: int = 128,
        num_encoder_layers: int = 3,
        num_heads: int = 8,
        n_ants: int = 20,
        n_iterations: int = 1,
        alpha: float = 1.0,
        beta: float = 2.0,
        rho: float = 0.1,
        use_local_search: bool = True,
        env_name: str | None = "tsp",
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Initialise the policy (upstream defaults).

        Args:
            encoder: Custom heatmap encoder.
            decoder: Custom ant decoder.
            embed_dim: Embedding size.
            num_encoder_layers: Encoder layers.
            num_heads: Attention heads.
            n_ants: Ants per instance.
            n_iterations: ACO iterations.
            alpha: Pheromone exponent.
            beta: Heuristic exponent.
            rho: Evaporation rate.
            use_local_search: Apply 2-opt to the best ant (to every ant with ``return_all``).
            env_name: Environment name (``"tsp"``).
            seed: Seed of the ant generator.
            kwargs: Encoder options (``feedforward_dim``, ``dropout``, ``input_dim``).
        """
        check_env_supported(env_name, type(self).__name__)
        if encoder is None:
            encoder = DeepACOEncoder(embed_dim=embed_dim, num_layers=num_encoder_layers, num_heads=num_heads, **kwargs)
        if decoder is None:
            decoder = ACODecoder(
                n_ants=n_ants,
                n_iterations=n_iterations,
                alpha=alpha,
                beta=beta,
                rho=rho,
                use_local_search=use_local_search,
                seed=seed,
            )
        super().__init__(encoder=encoder, decoder=decoder, env_name=env_name, embed_dim=embed_dim, seed=seed)

    @property
    def aco(self) -> ACODecoder:
        """The ant decoder.

        Returns:
            :attr:`decoder`.
        """
        return cast(ACODecoder, self.decoder)

    def manual_seed(self, seed: int) -> None:
        """Re-seed the ant generator (and the base sampling generator).

        Args:
            seed: Seed.
        """
        self.generator.manual_seed(seed)
        self.aco.manual_seed(seed)

    def forward(
        self,
        td: TensorDictBase,
        env: Any = None,
        num_starts: int = 1,
        strategy: str | None = None,
        return_all: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Predict the heatmap, then run the ants.

        Args:
            td: Reset state ``[B]``.
            env: Environment (only its name is checked).
            num_starts: Unused (upstream signature).
            strategy: Ignored (ants always sample).
            return_all: Return every ant (``[B, n_ants, ...]``; used by GFACS training).
            kwargs: Ignored contract options (``select_best``, ...).

        Returns:
            ``reward``, ``actions``, ``log_likelihood`` (see :meth:`ACODecoder.construct`) and ``heatmap``.
        """
        check_env_supported(getattr(env, "name", None), type(self).__name__)
        encoder = cast(NonAutoregressiveEncoder, self.encoder)
        heatmap = encoder(td)
        if isinstance(heatmap, tuple):
            heatmap = heatmap[0]
        out: dict[str, Any] = dict(self.aco.construct(td, heatmap, env, num_starts=num_starts, return_all=return_all))
        out["heatmap"] = heatmap
        return out


__all__ = ["SUPPORTED_ENVS", "DeepACOPolicy", "check_env_supported"]
