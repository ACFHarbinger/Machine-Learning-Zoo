"""Critic (state-value) network and critic construction from an actor.

Adapted from WSmart-Route ``logic/src/models/common/critic_network/policy.py``. Changes: the default backbone
is :class:`~src.models.nco.subnets.encoders.common.MultiHeadAttentionEncoder` (upstream used the attention
model's graph attention encoder, which belongs to that model), and a backbone that takes the state TensorDict
(an :class:`AutoregressiveEncoder`, :class:`NonAutoregressiveEncoder` or :class:`ImprovementEncoder`, e.g. one
copied from the actor by :func:`create_critic_from_actor`) is called as ``encoder(td)`` instead of
``encoder(init_embeddings, edges)``.

Attributes:
    CriticNetwork: ``V(s)`` ``[B, 1]`` from pooled node embeddings.
    create_critic_from_actor: Critic whose backbone is a deep copy of the actor's encoder.

Example:
    >>> critic = CriticNetwork("cvrp", embed_dim=64, n_layers=2, n_heads=4)
    >>> critic(env.reset(instances)).shape
    torch.Size([B, 1])
"""

from __future__ import annotations

import copy
from typing import Any, cast

import torch
from tensordict import TensorDictBase
from torch import nn

from ....exceptions import ConfigurationError
from ..subnets.embeddings import get_init_embedding
from ..subnets.encoders.common import MultiHeadAttentionEncoder
from ..subnets.modules import NormalizationConfig
from .autoregressive.encoder import AutoregressiveEncoder
from .improvement.encoder import ImprovementEncoder
from .non_autoregressive.encoder import NonAutoregressiveEncoder

TD_ENCODERS = (AutoregressiveEncoder, NonAutoregressiveEncoder, ImprovementEncoder)


class CriticNetwork(nn.Module):
    """Value network: init embedding -> encoder -> pooling -> MLP.

    Attributes:
        aggregation: ``"avg"`` (default), ``"sum"`` or ``"max"`` pooling over nodes.
        encoder_takes_td: Whether the encoder is called on the TensorDict.
        init_embedding: Problem init embedding (None when the encoder takes the TensorDict).
        encoder: Backbone.
        value_head: ``Linear -> ReLU -> Linear(1)``.
    """

    def __init__(
        self,
        env_name: str | None,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        n_layers: int = 3,
        n_heads: int = 8,
        normalization: str = "batch",
        dropout_rate: float = 0.0,
        aggregation: str = "avg",
        encoder: nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the critic.

        Args:
            env_name: Problem name (selects the init embedding).
            embed_dim: Embedding dimension.
            hidden_dim: Feed-forward and value-head hidden dimension.
            n_layers: Encoder layers (default backbone).
            n_heads: Attention heads (default backbone).
            normalization: Normalization name (default backbone).
            dropout_rate: Encoder output dropout (default backbone).
            aggregation: Node pooling.
            encoder: Backbone override.
            kwargs: Extra default-backbone arguments.

        Raises:
            ConfigurationError: Without ``env_name`` for a backbone that needs init embeddings.
        """
        super().__init__()
        self.aggregation = aggregation
        self.encoder_takes_td = isinstance(encoder, TD_ENCODERS)
        self.init_embedding: nn.Module | None = None
        if not self.encoder_takes_td:
            if env_name is None:
                raise ConfigurationError("CriticNetwork needs env_name to build its init embedding")
            self.init_embedding = get_init_embedding(env_name, embed_dim)
        self.encoder: nn.Module = (
            encoder
            if encoder is not None
            else MultiHeadAttentionEncoder(
                n_heads=n_heads,
                embed_dim=embed_dim,
                n_layers=n_layers,
                feed_forward_hidden=hidden_dim,
                norm_config=NormalizationConfig(norm_type=normalization),
                dropout_rate=dropout_rate,
                **kwargs,
            )
        )
        self.value_head = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, td: TensorDictBase) -> torch.Tensor:
        """State value.

        Args:
            td: Reset state (or instance) ``[B]``.

        Returns:
            ``[B, 1]``.
        """
        if self.encoder_takes_td:
            embeddings = self.encoder(td)
        else:
            assert self.init_embedding is not None
            embeddings = self.encoder(self.init_embedding(td), td.get("edges", None))
        if isinstance(embeddings, tuple):
            embeddings = embeddings[0]
        embeddings = cast(torch.Tensor, embeddings)
        if self.aggregation == "sum":
            graph_embed = embeddings.sum(1)
        elif self.aggregation == "max":
            graph_embed = embeddings.max(1)[0]
        else:
            graph_embed = embeddings.mean(1)
        return self.value_head(graph_embed)


def create_critic_from_actor(policy: nn.Module, backbone_name: str = "encoder", **critic_kwargs: Any) -> CriticNetwork:
    """Critic with a deep copy of the actor's backbone.

    Args:
        policy: Actor.
        backbone_name: Attribute holding the backbone.
        critic_kwargs: :class:`CriticNetwork` arguments (``env_name`` / ``embed_dim`` default to the actor's).

    Returns:
        The critic, on the actor's device.

    Raises:
        ConfigurationError: If the actor has no such backbone.
    """
    encoder = getattr(policy, backbone_name, None)
    if encoder is None:
        raise ConfigurationError(f"Critic requires a backbone in the policy network: {backbone_name}")
    env_name = critic_kwargs.pop("env_name", getattr(policy, "env_name", None))
    embed_dim = critic_kwargs.pop("embed_dim", getattr(policy, "embed_dim", 128))
    critic = CriticNetwork(env_name=env_name, embed_dim=embed_dim, encoder=copy.deepcopy(encoder), **critic_kwargs)
    param = next(policy.parameters(), None)
    return critic.to(param.device) if param is not None else critic


__all__ = ["CriticNetwork", "create_critic_from_actor"]
