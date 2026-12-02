"""Temporal attention model: an attention-model policy fed with a forecast of every node's next demand.

Adapted from WSmart-Route ``logic/src/models/core/temporal_attention_model/policy.py`` (``TemporalAMPolicy``) and
``model.py`` (the same model on the legacy model class). A recurrent forecaster (GRU or LSTM,
:mod:`~src.models.nco.subnets.other.demand_predictors`) reads each node's demand history, its one-step forecast is
embedded by ``Linear(1, E)`` and fused with the node's init embedding by ``Linear(2E, E) -> activation ->
Linear(E, E)``; the fused embeddings go through the attention encoder and the attention-model decoder
("Attention, Learn to Solve Routing Problems!", 2019, arXiv:1803.08475).

Vocabulary and interface changes:

* Upstream read waste-bin ``fill_history``; the port reads a generic ``demand_history`` key: ``[B, N, H]`` or
  ``[B, N, H, 1]`` where ``N`` is either every node (depot included) or the customers only (a zero depot row is then
  prepended, as the legacy ``model.py`` did). A missing history is treated as zeros (cold start, as upstream) and
  the input state is never modified (upstream wrote the zeros into it).
* The decoding loop is the shared :class:`~src.models.nco.common.autoregressive.policy.AutoregressivePolicy` loop,
  so multistart, teacher forcing and beam search work; upstream's own loop supported none of them.
* Not ported (domain-specific): the legacy model's ``compute_simulator_day`` (one day of the multi-day waste
  simulator). Its rolling-window helper is kept as :func:`update_demand_history`.

Attributes:
    update_demand_history: Roll a history window and append the newest observation.
    TemporalEncoder: Init embedding + demand forecast fusion + attention encoder.
    TemporalAMPolicy: The policy, registered as ``"nco_temporal_am"``.

Example:
    >>> policy = TemporalAMPolicy("cvrp", embed_dim=16, hidden_dim=32, temporal_horizon=5, n_encode_layers=1,
    ...                           n_heads=2)
    >>> instances["demand_history"] = torch.rand(4, 11, 5)
    >>> out = policy(env.reset(instances), env, strategy="greedy")
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ....exceptions import ConfigurationError
from ...registry import register_model
from ..common.autoregressive import AutoregressiveEncoder, AutoregressivePolicy
from ..subnets.decoders.glimpse_pointer import GlimpsePointerDecoder
from ..subnets.embeddings import get_init_embedding
from ..subnets.encoders.common import MultiHeadAttentionEncoder
from ..subnets.modules import ActivationConfig, ActivationFunction, NormalizationConfig
from ..subnets.other import build_demand_predictor

DEMAND_HISTORY_KEY = "demand_history"


def update_demand_history(demand_history: torch.Tensor, new_demand: torch.Tensor) -> torch.Tensor:
    """Drop the oldest step of a ``[B, N, H]`` history window and append ``new_demand`` ``[B, N]``.

    Args:
        demand_history: Current window ``[B, N, H]``.
        new_demand: Newest observations ``[B, N]``.

    Returns:
        The updated window (a new tensor).
    """
    updated = demand_history.clone()
    updated[:, :, :-1] = demand_history[:, :, 1:]
    updated[:, :, -1] = new_demand
    return updated


class TemporalEncoder(AutoregressiveEncoder):
    """Fuses a per-node demand forecast into the init embeddings, then encodes.

    Attributes:
        temporal_horizon: History length ``H``.
        init_embedding: ``td -> [B, N, E]``.
        demand_predictor: Recurrent forecaster ``[rows, H, 1] -> [rows, 1]``.
        temporal_embed: ``Linear(1, E)`` of the forecast.
        combine_embeddings: Fusion MLP.
        layers: Attention encoder stack.
    """

    def __init__(
        self,
        env_name: str,
        embed_dim: int,
        layers: nn.Module,
        temporal_horizon: int = 5,
        predictor_type: str = "gru",
        predictor_hidden_dim: int = 512,
        predictor_layers: int = 2,
        dropout_rate: float = 0.1,
        activation_function: str = "gelu",
    ) -> None:
        """Build the encoder.

        Args:
            env_name: Problem name.
            embed_dim: Model dimension.
            layers: Attention encoder stack ``[B, N, E] -> [B, N, E]``.
            temporal_horizon: History length.
            predictor_type: ``"gru"`` or ``"lstm"``.
            predictor_hidden_dim: Forecaster hidden dimension.
            predictor_layers: Forecaster recurrent layers.
            dropout_rate: Forecaster dropout.
            activation_function: Fusion MLP activation.
        """
        super().__init__(embed_dim=embed_dim)
        self.temporal_horizon = temporal_horizon
        self.init_embedding = get_init_embedding(env_name, embed_dim)
        self.demand_predictor = build_demand_predictor(
            predictor_type,
            input_dim=1,
            hidden_dim=predictor_hidden_dim,
            num_layers=predictor_layers,
            dropout=dropout_rate,
        )
        self.temporal_embed = nn.Linear(1, embed_dim)
        self.combine_embeddings = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            ActivationFunction(activation_function),
            nn.Linear(embed_dim, embed_dim),
        )
        self.layers = layers

    def demand_history(self, td: TensorDictBase, num_nodes: int) -> torch.Tensor:
        """The state's demand history as ``[B, num_nodes, H, 1]`` (zeros when absent).

        Args:
            td: Reset state ``[B]``.
            num_nodes: Nodes including the depot.

        Returns:
            History tensor.
        """
        batch = td.batch_size[0]
        history = cast(torch.Tensor | None, td.get(DEMAND_HISTORY_KEY, None))
        if history is None:
            return torch.zeros(batch, num_nodes, self.temporal_horizon, 1, device=td.device)
        if history.dim() == 3:
            history = history.unsqueeze(-1)
        if history.size(1) == num_nodes - 1:
            history = torch.cat([torch.zeros_like(history[:, :1]), history], dim=1)
        return history.float()

    def predict_demand(self, td: TensorDictBase, num_nodes: int) -> torch.Tensor:
        """One-step demand forecast of every node.

        Args:
            td: Reset state ``[B]``.
            num_nodes: Nodes including the depot.

        Returns:
            ``[B, num_nodes, 1]``.
        """
        history = self.demand_history(td, num_nodes)
        batch, nodes, horizon, _ = history.shape
        predicted = self.demand_predictor(history.reshape(batch * nodes, horizon, 1))
        return cast(torch.Tensor, predicted).view(batch, nodes, 1)

    def forward(self, td: TensorDictBase, **kwargs: Any) -> torch.Tensor:
        """Node embeddings.

        Args:
            td: Reset state ``[B]``.
            kwargs: Unused.

        Returns:
            ``[B, N, E]``.
        """
        init_embeds = cast(torch.Tensor, self.init_embedding(td))
        demand_embeds = self.temporal_embed(self.predict_demand(td, init_embeds.size(1)))
        combined = self.combine_embeddings(torch.cat([init_embeds, demand_embeds], dim=-1))
        return cast(torch.Tensor, self.layers(combined))


@register_model("nco_temporal_am")
class TemporalAMPolicy(AutoregressivePolicy):
    """Attention-model policy with a recurrent per-node demand forecast fused into the node embeddings.

    Supports tsp, cvrp, op and pctsp (any problem with registered init and context embeddings); the history is read
    from ``demand_history`` on the instance.
    """

    def __init__(
        self,
        env_name: str,
        embed_dim: int = 128,
        hidden_dim: int = 512,
        temporal_horizon: int = 5,
        predictor_layers: int = 2,
        predictor_type: str = "gru",
        n_encode_layers: int = 3,
        n_heads: int = 8,
        normalization: str = "batch",
        dropout_rate: float = 0.1,
        activation_function: str | None = None,
        tanh_clipping: float = 10.0,
        mask_inner: bool = True,
        seed: int = 42,
        encoder_layers: nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the policy.

        Args:
            env_name: Problem name.
            embed_dim: Model dimension.
            hidden_dim: Encoder feed-forward width and forecaster hidden dimension (as upstream).
            temporal_horizon: History length.
            predictor_layers: Forecaster recurrent layers.
            predictor_type: ``"gru"`` or ``"lstm"``.
            n_encode_layers: Encoder layers.
            n_heads: Attention heads.
            normalization: Encoder normalization.
            dropout_rate: Encoder output and forecaster dropout.
            activation_function: Encoder activation (default: the attention model's ReLU) and fusion MLP activation
                (default GELU), as upstream.
            tanh_clipping: Decoder logit clipping.
            mask_inner: Mask infeasible nodes in the decoder glimpse.
            seed: Seed of the sampling generator.
            encoder_layers: Encoder stack to use instead of the attention encoder (e.g. an MoE encoder).
            kwargs: Must be empty. Accepted only so that a misspelled config key fails loudly instead of being
                dropped.

        Raises:
            ConfigurationError: On any unexpected keyword argument.
        """
        if kwargs:
            raise ConfigurationError(f"TemporalAMPolicy got unexpected arguments: {sorted(kwargs)}")
        if encoder_layers is None:
            if activation_function is not None:
                act = ActivationConfig(name=activation_function)
            else:
                act = ActivationConfig(name="relu", param=0.0, threshold=0.0, replacement_value=0.0, n_params=1)
            encoder_layers = MultiHeadAttentionEncoder(
                n_heads=n_heads,
                embed_dim=embed_dim,
                n_layers=n_encode_layers,
                feed_forward_hidden=hidden_dim,
                norm_config=NormalizationConfig(norm_type=normalization),
                activation_config=act,
                dropout_rate=dropout_rate,
            )
        encoder = TemporalEncoder(
            env_name,
            embed_dim,
            encoder_layers,
            temporal_horizon=temporal_horizon,
            predictor_type=predictor_type,
            predictor_hidden_dim=hidden_dim,
            predictor_layers=predictor_layers,
            dropout_rate=dropout_rate,
            activation_function=activation_function if activation_function is not None else "gelu",
        )
        super().__init__(
            encoder=encoder,
            decoder=GlimpsePointerDecoder(
                env_name, embed_dim=embed_dim, n_heads=n_heads, tanh_clipping=tanh_clipping, mask_inner=mask_inner
            ),
            env_name=env_name,
            embed_dim=embed_dim,
            seed=seed,
        )
        self.temporal_horizon = temporal_horizon


__all__ = ["DEMAND_HISTORY_KEY", "TemporalAMPolicy", "TemporalEncoder", "update_demand_history"]
