"""Hierarchical-RL manager: decide whether to dispatch a route and which nodes it must serve.

Adapted from WSmart-Route ``logic/src/models/meta/hrl_manager/model.py`` (``MandatoryManager``). The manager fuses
static node features (coordinates) with a per-node history encoded by :class:`TemporalEncoder`, runs a spatial
attention encoder, and has three heads: a per-node :class:`RequiredHead` (``[optional, required]``), a
:class:`GateHead` (``[skip, dispatch]``) on the pooled state plus global features, and a :class:`CriticHead`. It is
the upper level of a manager-worker hierarchy; :class:`~src.pipeline.nco.meta.hrl.HRLTrainer` trains it with PPO
while a routing policy serves the dispatched instances on :class:`~src.envs.routing.op_required.RequiredOPEnv`.

Differences from upstream (interface and vocabulary only):

* ``MandatoryManager`` / ``mandatory_*`` / ``get_mandatory_mask`` are ``RequiredManager`` / ``required_*`` /
  ``get_required_mask``. ``critical_threshold`` (upstream: bin fill level 0.9) is the generic "a node whose latest
  history value exceeds this must be served" level, used for the fallback supervision target.
* The default spatial encoder is the zoo's :class:`~src.models.nco.subnets.encoders.common.MultiHeadAttentionEncoder`
  (upstream ``GraphAttentionEncoder`` built by ``AttentionComponentFactory``: the same layer stack). The
  ``component_factory`` argument is dropped (the zoo has no component factories); ``spatial_encoder_cls`` covers it.
* ``device`` defaults to ``"cpu"`` (upstream ``"cuda"``).
* :meth:`RequiredManager.select_action` samples with :func:`torch.multinomial` and accepts an optional
  ``generator`` (upstream ``Categorical.sample`` on the global RNG; same distribution). The rollout memory stores
  the rewards as tensors ``[B]`` (upstream annotated them as floats but appended tensors).

Attributes:
    RequiredManager: The manager (registered as ``"nco_hrl_manager"``).

Example:
    >>> manager = RequiredManager(embed_dim=16, lstm_hidden=8, num_layers_gat=1, n_heads=2)
    >>> req, gate, value = manager(torch.rand(2, 6, 2), torch.rand(2, 6, 10), torch.rand(2, 2))
    >>> req.shape, gate.shape, value.shape
    (torch.Size([2, 6, 2]), torch.Size([2, 2]), torch.Size([2, 1]))
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ...registry import register_model
from ..subnets.encoders.common import MultiHeadAttentionEncoder
from ..subnets.modules import ActivationConfig, NormalizationConfig
from .heads import CriticHead, GateHead, RequiredHead
from .temporal_encoder import TemporalEncoder

#: Upstream defaults (``STATIC_DIM``, ``DEFAULT_TEMPORAL_HORIZON``, ``CRITICAL_FILL_THRESHOLD``,
#: ``DEFAULT_EVAL_BATCH_SIZE``).
STATIC_DIM = 2
DEFAULT_HISTORY_LENGTH = 10
DEFAULT_CRITICAL_THRESHOLD = 0.9
DEFAULT_BATCH_SIZE = 1024


@register_model("nco_hrl_manager")
class RequiredManager(nn.Module):
    """Manager of a manager-worker routing hierarchy.

    Attributes:
        device: Device the module was moved to.
        batch_size: Preferred batch size (informational, as upstream).
        embed_dim: Spatial feature size.
        ff_hidden: Feed-forward width of the spatial encoder.
        input_dim_dynamic: History length.
        global_input_dim: Global feature count.
        critical_threshold: Latest-history level above which a node is a required target.
        temporal_encoder: Per-node history encoder.
        feature_embedding: Projection of ``[static, temporal]`` to ``embed_dim``.
        gat_encoder: Spatial encoder.
        required_head, gate_head, critic: The heads.
        states_static, states_dynamic, states_global, actions_required, actions_gate, log_probs_required,
            log_probs_gate, rewards, values, target_required, dones: PPO rollout memory filled by
            :meth:`select_action`.
    """

    def __init__(
        self,
        input_dim_static: int = STATIC_DIM,
        input_dim_dynamic: int = DEFAULT_HISTORY_LENGTH,
        global_input_dim: int = 2,
        critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
        batch_size: int = DEFAULT_BATCH_SIZE,
        hidden_dim: int = 128,
        embed_dim: int | None = None,
        feed_forward_hidden: int | None = None,
        lstm_hidden: int = 64,
        num_layers_gat: int = 3,
        n_heads: int = 8,
        dropout: float = 0.1,
        device: str | torch.device = "cpu",
        shared_encoder: nn.Module | None = None,
        temporal_encoder_cls: type[nn.Module] | None = None,
        temporal_encoder_kwargs: dict[str, Any] | None = None,
        spatial_encoder_cls: type[nn.Module] | None = None,
        spatial_encoder_kwargs: dict[str, Any] | None = None,
        temporal_encoder_type: str = "lstm",
        norm_config: NormalizationConfig | None = None,
        activation_config: ActivationConfig | None = None,
    ) -> None:
        """Build the manager.

        Args:
            input_dim_static: Static node features (coordinates: 2).
            input_dim_dynamic: History length per node.
            global_input_dim: Global features (e.g. mean and max of the node quantity).
            critical_threshold: Fallback-target level of the latest history value.
            batch_size: Preferred batch size.
            hidden_dim: Embedding size when ``embed_dim`` is None.
            embed_dim: Embedding size.
            feed_forward_hidden: Spatial feed-forward width (default ``4 * embed_dim``).
            lstm_hidden: Temporal embedding size.
            num_layers_gat: Spatial encoder layers.
            n_heads: Attention heads.
            dropout: Spatial encoder output dropout.
            device: Device.
            shared_encoder: Spatial encoder to reuse (its ``embed_dim`` / ``feed_forward_hidden`` win).
            temporal_encoder_cls: Custom temporal encoder class (``[B, N, H] -> [B, N, lstm_hidden]``).
            temporal_encoder_kwargs: Its constructor arguments.
            spatial_encoder_cls: Custom spatial encoder class (``[B, N, E] -> [B, N, E]``).
            spatial_encoder_kwargs: Its constructor arguments.
            temporal_encoder_type: ``"lstm"`` or ``"gru"`` for the default temporal encoder.
            norm_config: Normalization of the default spatial encoder.
            activation_config: Activation of the default spatial encoder.
        """
        super().__init__()
        self.device = torch.device(device)
        self.batch_size = batch_size
        norm_config = norm_config or NormalizationConfig()
        activation_config = activation_config or ActivationConfig()

        base_dim = embed_dim or hidden_dim
        self.embed_dim, self.ff_hidden = self._init_shared_encoder_dim(
            shared_encoder, base_dim, feed_forward_hidden or base_dim * 4
        )
        self.input_dim_dynamic = input_dim_dynamic
        self.global_input_dim = global_input_dim
        self.critical_threshold = critical_threshold

        if temporal_encoder_cls is not None:
            self.temporal_encoder: nn.Module = temporal_encoder_cls(**(temporal_encoder_kwargs or {}))
        else:
            self.temporal_encoder = TemporalEncoder(hidden_dim=lstm_hidden, rnn_type=temporal_encoder_type)

        self.feature_embedding = nn.Linear(input_dim_static + lstm_hidden, self.embed_dim)

        if shared_encoder is not None:
            self.gat_encoder: nn.Module = shared_encoder
        elif spatial_encoder_cls is not None:
            self.gat_encoder = spatial_encoder_cls(**(spatial_encoder_kwargs or {}))
        else:
            self.gat_encoder = MultiHeadAttentionEncoder(
                n_heads=n_heads,
                embed_dim=self.embed_dim,
                n_layers=num_layers_gat,
                feed_forward_hidden=self.ff_hidden,
                norm_config=norm_config,
                activation_config=activation_config,
                dropout_rate=dropout,
            )

        self.required_head = RequiredHead(input_dim=self.embed_dim + lstm_hidden, hidden_dim=self.embed_dim)
        self.gate_head = GateHead(input_dim=self.embed_dim + global_input_dim, hidden_dim=self.embed_dim)
        self.critic = CriticHead(input_dim=self.embed_dim + global_input_dim, hidden_dim=self.embed_dim)

        self.to(self.device)
        self.clear_memory()
        self._initialize_head_weights()

    @staticmethod
    def _init_shared_encoder_dim(shared_encoder: nn.Module | None, embed_dim: int, hidden_dim: int) -> tuple[int, int]:
        """Dimensions taken from a shared encoder when one is given.

        Args:
            shared_encoder: Encoder to reuse, or None.
            embed_dim: Fallback embedding size.
            hidden_dim: Fallback feed-forward width.

        Returns:
            ``(embed_dim, feed_forward_hidden)``.
        """
        if shared_encoder is None:
            return embed_dim, hidden_dim
        e_dim = getattr(shared_encoder, "embed_dim", getattr(shared_encoder, "hidden_dim", embed_dim))
        h_dim = getattr(shared_encoder, "feed_forward_hidden", getattr(shared_encoder, "hidden_dim", hidden_dim))
        return int(e_dim), int(h_dim)

    def _initialize_head_weights(self) -> None:
        """Zero the output biases of the gate and required heads (upstream: an unbiased start)."""
        with torch.no_grad():
            gate_out = self.gate_head.net[-1]
            required_out = self.required_head.net[-1]
            assert isinstance(gate_out, nn.Linear) and isinstance(required_out, nn.Linear)
            gate_out.bias.fill_(0)
            required_out.bias.fill_(0)

    def clear_memory(self) -> None:
        """Empty the PPO rollout memory."""
        self.states_static: list[torch.Tensor] = []
        self.states_dynamic: list[torch.Tensor] = []
        self.states_global: list[torch.Tensor] = []
        self.actions_required: list[torch.Tensor] = []
        self.actions_gate: list[torch.Tensor] = []
        self.log_probs_required: list[torch.Tensor] = []
        self.log_probs_gate: list[torch.Tensor] = []
        self.rewards: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []
        self.target_required: list[torch.Tensor] = []
        self.dones: list[bool] = []

    def feature_processing(self, static: torch.Tensor, dynamic: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse the static features with the temporal embeddings.

        Args:
            static: ``[B, N, input_dim_static]``.
            dynamic: ``[B, N, H]``.

        Returns:
            ``(x [B, N, embed_dim], temporal_embed [B, N, lstm_hidden])``.
        """
        temporal_embed = self.temporal_encoder(dynamic)
        x = self.feature_embedding(torch.cat([static, temporal_embed], dim=2))
        return x, temporal_embed

    def forward(
        self, static: torch.Tensor, dynamic: torch.Tensor, global_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score the nodes and the dispatch decision.

        Args:
            static: ``[B, N, input_dim_static]`` (node 0 = depot).
            dynamic: ``[B, N, H]``.
            global_features: ``[B, global_input_dim]``.

        Returns:
            ``(required_logits [B, N, 2], gate_logits [B, 2], value [B, 1])``.
        """
        x, temporal_embed = self.feature_processing(static, dynamic)
        h = self.gat_encoder(x)
        required_logits = self.required_head(torch.cat([h, temporal_embed], dim=-1))
        h_global = torch.mean(h, dim=1) + torch.max(h, dim=1)[0]
        h_combined = torch.cat([h_global, global_features], dim=1)
        return required_logits, self.gate_head(h_combined), self.critic(h_combined)

    def _default_global(self, static: torch.Tensor) -> torch.Tensor:
        """Zero global features (upstream fallback).

        Args:
            static: ``[B, N, ...]``.

        Returns:
            ``[B, global_input_dim]`` zeros.
        """
        return torch.zeros(static.size(0), self.global_input_dim, device=static.device)

    def select_action(
        self,
        static: torch.Tensor,
        dynamic: torch.Tensor,
        global_features: torch.Tensor | None = None,
        deterministic: bool = False,
        threshold: float = 0.5,
        required_threshold: float = 0.5,
        target_required: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Choose the actions; stochastic choices are stored in the PPO memory.

        Args:
            static: ``[B, N, input_dim_static]``.
            dynamic: ``[B, N, H]``.
            global_features: ``[B, global_input_dim]`` (zeros when None).
            deterministic: Threshold the probabilities instead of sampling (nothing is stored).
            threshold: Dispatch-probability cutoff (``< 0``: always dispatch).
            required_threshold: Required-probability cutoff.
            target_required: Supervision target ``[B, N]`` for the auxiliary loss (default: latest history value
                above :attr:`critical_threshold`).
            generator: RNG of the sampling (default: the global torch RNG, as upstream).

        Returns:
            ``(required_action [B, N] long, gate_action [B] long, value [B, 1])``.
        """
        if global_features is None:
            global_features = self._default_global(static)
        required_logits, gate_logits, value = self.forward(static, dynamic, global_features)

        gate_probs = F.softmax(gate_logits, dim=-1)
        gate_dist = torch.distributions.Categorical(gate_probs)
        required_probs = F.softmax(required_logits, dim=-1)
        required_dist = torch.distributions.Categorical(required_probs)

        if deterministic:
            if threshold < 0:
                gate_action = torch.ones_like(gate_probs[:, 1]).long()
            else:
                gate_action = (gate_probs[:, 1] > threshold).long()
            required_action = (required_probs[:, :, 1] > required_threshold).long()
            return required_action, gate_action, value

        gate_action = torch.multinomial(gate_probs, 1, generator=generator).squeeze(-1)
        flat = required_probs.reshape(-1, 2)
        required_action = torch.multinomial(flat, 1, generator=generator).view(required_probs.shape[:-1])

        self.states_static.append(static.detach().cpu())
        self.states_dynamic.append(dynamic.detach().cpu())
        self.states_global.append(global_features.detach().cpu())
        self.actions_gate.append(gate_action.detach().cpu())
        self.actions_required.append(required_action.detach().cpu())
        self.log_probs_gate.append(gate_dist.log_prob(gate_action).detach().cpu())
        self.log_probs_required.append(required_dist.log_prob(required_action).sum(dim=1).detach().cpu())
        self.values.append(value.detach().cpu())
        if target_required is not None:
            self.target_required.append(target_required.detach().float().cpu())
        else:
            self.target_required.append((dynamic[:, :, -1] > self.critical_threshold).float().detach().cpu())
        return required_action, gate_action, value

    def get_required_mask(
        self,
        static: torch.Tensor,
        dynamic: torch.Tensor,
        global_features: torch.Tensor | None = None,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        """Nodes whose required probability exceeds ``threshold`` (the depot never is).

        Args:
            static: ``[B, N, input_dim_static]``.
            dynamic: ``[B, N, H]``.
            global_features: ``[B, global_input_dim]`` (zeros when None).
            threshold: Probability cutoff.

        Returns:
            Bool mask ``[B, N]``.
        """
        if global_features is None:
            global_features = self._default_global(static)
        required_logits, _, _ = self.forward(static, dynamic, global_features)
        required = F.softmax(required_logits, dim=-1)[:, :, 1] > threshold
        required[:, 0] = False
        return required


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CRITICAL_THRESHOLD",
    "DEFAULT_HISTORY_LENGTH",
    "STATIC_DIM",
    "RequiredManager",
]
