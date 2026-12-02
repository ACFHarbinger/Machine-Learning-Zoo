"""NAR-GNN policy: one edge heatmap from an anisotropic GNN, then step-by-step construction from it.

Adapted from WSmart-Route ``logic/src/models/core/nargnn/policy.py``; the edge-gated anisotropic GNN heatmap
encoder is the one of "DeepACO: Neural-enhanced Ant Systems for Combinatorial Optimization" (2023,
arXiv:2309.14032). Changes (interface level): the construction loop is the foundation's
:meth:`~src.models.nco.common.NonAutoregressivePolicy.common_decoding`; ``strategy`` / ``num_starts`` / ``select_best`` / ``actions`` follow the zoo policy contract.

Training: upstream's ``NARGNN`` wrapper is REINFORCE whose ``"rollout"`` baseline is the batch mean reward and
whose ``"exponential"`` baseline is an EMA with ``beta = 0.8``. In the zoo use
``REINFORCE(env, policy, baseline="mean")`` (or ``"exponential"``); the foundation's ``"rollout"`` is the
greedy-rollout baseline, which upstream's wrapper did not implement.

Attributes:
    NARGNNPolicy: Registered as ``"nco_nargnn"``.

Example:
    >>> policy = NARGNNPolicy(env_name="cvrp", embed_dim=16, num_layers_graph_encoder=2)
    >>> out = policy(env.reset(instances), env, strategy="sampling")
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ....exceptions import ConfigurationError
from ...registry import register_model
from ..common.non_autoregressive import NonAutoregressiveDecoder, NonAutoregressiveEncoder, NonAutoregressivePolicy
from .decoder import SimpleNARDecoder
from .encoder import NARGNNEncoder

#: Problems with an init embedding and a step mask that the heatmap construction can follow.
SUPPORTED_ENVS = ("tsp", "cvrp", "op", "pctsp")


@register_model("nco_nargnn")
class NARGNNPolicy(NonAutoregressivePolicy):
    """Edge heatmap (NAR-GNN encoder) + :class:`SimpleNARDecoder` construction.

    Attributes:
        train_strategy: Strategy used when ``phase="train"`` and no strategy is given.
        val_strategy: Strategy for ``phase="val"``.
        test_strategy: Strategy for ``phase="test"``.
    """

    def __init__(
        self,
        encoder: NonAutoregressiveEncoder | None = None,
        decoder: NonAutoregressiveDecoder | None = None,
        embed_dim: int = 64,
        env_name: str = "tsp",
        init_embedding: nn.Module | None = None,
        edge_embedding: nn.Module | None = None,
        graph_network: nn.Module | None = None,
        heatmap_generator: nn.Module | None = None,
        num_layers_heatmap_generator: int = 5,
        num_layers_graph_encoder: int = 15,
        act_fn: str = "silu",
        agg_fn: str = "mean",
        linear_bias: bool = True,
        k_sparse: int | None = None,
        train_strategy: str = "sampling",
        val_strategy: str = "greedy",
        test_strategy: str = "greedy",
        seed: int = 42,
        **constructive_policy_kw: Any,
    ) -> None:
        """Initialise the policy (upstream defaults).

        Args:
            encoder: Custom heatmap encoder.
            decoder: Custom heatmap decoder.
            embed_dim: Node and edge size.
            env_name: Problem name.
            init_embedding: Custom node embedding.
            edge_embedding: Custom graph builder.
            graph_network: Custom GNN.
            heatmap_generator: Custom edge head.
            num_layers_heatmap_generator: Linear layers of the edge head.
            num_layers_graph_encoder: GNN layers.
            act_fn: Activation name.
            agg_fn: Aggregation name.
            linear_bias: Bias of the edge projections.
            k_sparse: Neighbours per node of the sparse graph (None: ``max(N // 5, 10)``).
            train_strategy: Default training strategy.
            val_strategy: Default validation strategy.
            test_strategy: Default test strategy.
            seed: Seed of the sampling generator.
            constructive_policy_kw: Forwarded to :class:`NonAutoregressivePolicy`.
        """
        if encoder is None:
            encoder = NARGNNEncoder(
                embed_dim=embed_dim,
                env_name=env_name,
                init_embedding=init_embedding,
                edge_embedding=edge_embedding,
                graph_network=graph_network,
                heatmap_generator=heatmap_generator,
                num_layers_heatmap_generator=num_layers_heatmap_generator,
                num_layers_graph_encoder=num_layers_graph_encoder,
                act_fn=act_fn,
                agg_fn=agg_fn,
                linear_bias=linear_bias,
                k_sparse=k_sparse,
            )
        if decoder is None:
            decoder = SimpleNARDecoder()
        super().__init__(
            encoder=encoder,
            decoder=decoder,
            env_name=env_name,
            embed_dim=embed_dim,
            seed=seed,
            **constructive_policy_kw,
        )
        self.train_strategy = train_strategy
        self.val_strategy = val_strategy
        self.test_strategy = test_strategy

    def manual_seed(self, seed: int) -> None:
        """Re-seed the sampling generator.

        Args:
            seed: Seed.
        """
        self.generator.manual_seed(seed)

    def resolve_strategy(self, strategy: str | None, phase: str) -> str:
        """The explicit strategy, else the phase default.

        Args:
            strategy: Explicit strategy or None.
            phase: ``"train"``, ``"val"`` or ``"test"``.

        Returns:
            Strategy name.
        """
        if strategy is not None:
            return strategy
        return cast(str, getattr(self, f"{phase}_strategy", "greedy"))

    def encode(self, td: TensorDictBase) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Heatmap and (optional) node embeddings.

        Args:
            td: Reset state ``[B]``.

        Returns:
            ``(heatmap, node_embed)``.

        Raises:
            ConfigurationError: Without an encoder.
        """
        if self.encoder is None:
            raise ConfigurationError(f"{type(self).__name__} needs an encoder")
        out = self.encoder(td)
        if isinstance(out, tuple):
            return out[0], (out[1] if len(out) > 1 else None)
        return out, None

    def forward(
        self,
        td: TensorDictBase,
        env: Any = None,
        strategy: str | None = None,
        num_starts: int = 1,
        phase: str = "test",
        select_best: bool = False,
        actions: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Predict the heatmap and construct solutions from it.

        Args:
            td: Reset state ``[B]`` (not modified).
            env: Environment (default: ``get_env(env_name)``).
            strategy: Decoding strategy (default: the ``phase`` strategy).
            num_starts: Starts per instance (``multistart_*`` strategies; rows are ``b * S + s``).
            phase: Selects the default strategy.
            select_best: Keep the best start of each instance (multistart only).
            actions: Actions ``[B, L]`` to score (teacher forcing).
            kwargs: Strategy options (``temperature``, ``top_k``, ...).

        Returns:
            ``reward [B']``, ``actions [B', L]``, ``log_likelihood [B']``, ``heatmap [B, N, N]``, ``node_embed``
            and ``td`` (the final state).
        """
        if env is None:
            from ....envs.routing import get_env

            env = get_env(cast(str, self.env_name))
        heatmap, node_embed = self.encode(td)
        strategy = self.resolve_strategy(strategy, phase)
        if strategy.startswith("multistart"):
            kwargs["num_starts"] = int(num_starts) if num_starts > 1 else int(env.get_num_starts(td))
            kwargs["select_best"] = select_best
        elif num_starts > 1:
            kwargs["num_starts"] = int(num_starts)
            kwargs["multistart"] = True
            kwargs["select_best"] = select_best
        log_probs, out_actions, final, _ = self.common_decoding(strategy, td, env, heatmap, actions=actions, **kwargs)
        return {
            "reward": final["reward"],
            "actions": out_actions,
            "log_likelihood": log_probs.sum(dim=1),
            "heatmap": heatmap,
            "node_embed": node_embed,
            "td": final,
        }


__all__ = ["SUPPORTED_ENVS", "NARGNNPolicy"]
