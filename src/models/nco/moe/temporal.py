"""Temporal attention model with a mixture-of-experts encoder.

Adapted from WSmart-Route ``logic/src/models/core/moe/moe_temporal_attention_model.py``: the temporal attention
model (demand forecast fused into the node embeddings) whose encoder is the MoE graph attention encoder. Upstream
built it on the legacy model class through an MoE component factory; here it is the
:class:`~src.models.nco.temporal_attention_model.TemporalAMPolicy` with ``encoder_layers`` set to a
:class:`~src.models.nco.subnets.encoders.moe.MoEGraphAttentionEncoder`. Upstream's collapse of 4-D (multi-stream)
encoder outputs is not needed: the shared encoder base already averages hyper-connection streams.

Attributes:
    MoETemporalAMPolicy: The policy, registered as ``"nco_moe_temporal_am"``.

Example:
    >>> policy = MoETemporalAMPolicy("cvrp", embed_dim=16, hidden_dim=32, n_encode_layers=1, n_heads=2)
"""

from __future__ import annotations

from typing import Any, cast

from ...registry import register_model
from ..subnets.encoders.moe import MoEGraphAttentionEncoder
from ..temporal_attention_model import TemporalAMPolicy, TemporalEncoder


@register_model("nco_moe_temporal_am")
class MoETemporalAMPolicy(TemporalAMPolicy):
    """Temporal attention model with MoE feed-forward sublayers in the encoder."""

    def __init__(
        self,
        env_name: str,
        embed_dim: int = 128,
        hidden_dim: int = 512,
        n_encode_layers: int = 2,
        n_heads: int = 8,
        normalization: str = "batch",
        dropout_rate: float = 0.1,
        num_experts: int = 4,
        k: int = 2,
        noisy_gating: bool = True,
        **kwargs: Any,
    ) -> None:
        """Build the policy.

        Args:
            env_name: Problem name.
            embed_dim: Model dimension.
            hidden_dim: Expert width and forecaster hidden dimension.
            n_encode_layers: Encoder layers (upstream default 2).
            n_heads: Attention heads.
            normalization: Encoder normalization.
            dropout_rate: Encoder output and forecaster dropout.
            num_experts: Experts per encoder layer.
            k: Experts per node.
            noisy_gating: Noisy gating in training.
            kwargs: Passed to :class:`TemporalAMPolicy` (``temporal_horizon``, ``predictor_type``, ...).
        """
        layers = MoEGraphAttentionEncoder(
            n_heads=n_heads,
            embed_dim=embed_dim,
            n_layers=n_encode_layers,
            feed_forward_hidden=hidden_dim,
            normalization=normalization,
            dropout_rate=dropout_rate,
            num_experts=num_experts,
            k=k,
            noisy_gating=noisy_gating,
        )
        super().__init__(
            env_name,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            n_encode_layers=n_encode_layers,
            n_heads=n_heads,
            normalization=normalization,
            dropout_rate=dropout_rate,
            encoder_layers=layers,
            **kwargs,
        )

    @property
    def total_experts(self) -> int:
        """Experts per encoder layer.

        Returns:
            ``num_experts``.
        """
        encoder = cast(TemporalEncoder, self.encoder)
        return int(cast(MoEGraphAttentionEncoder, encoder.layers).num_experts)


__all__ = ["MoETemporalAMPolicy"]
