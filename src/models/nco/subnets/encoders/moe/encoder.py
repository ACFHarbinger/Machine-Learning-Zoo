"""Graph attention encoder whose feed-forward sublayers are mixtures of experts.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/moe/encoder.py`` (encoder MoE of "MVMoE: Multi-Task
Vehicle Routing Solver with Mixture-of-Experts", 2024, arXiv:2405.01029).

Attributes:
    MoEGraphAttentionEncoder: Stack of :class:`MoEMultiHeadAttentionLayer`.

Example:
    >>> enc = MoEGraphAttentionEncoder(n_heads=2, embed_dim=16, n_layers=2, feed_forward_hidden=32)
    >>> enc(torch.randn(3, 10, 16)).shape
    torch.Size([3, 10, 16])
"""

from __future__ import annotations

from typing import Any

from torch import nn

from ...modules import ActivationConfig, NormalizationConfig
from ..common import TransformerEncoderBase
from .moe_multi_head_attention_layer import MoEMultiHeadAttentionLayer


class MoEGraphAttentionEncoder(TransformerEncoderBase):
    """Transformer encoder with MoE feed-forward sublayers (``edges`` are not used).

    Attributes:
        num_experts: Number of experts per layer.
        k: Experts per node.
        noisy_gating: Noisy gating in training.
        activation_function: Expert activation name.
        af_param: Activation parameter.
        af_threshold: Activation clipping threshold.
        af_replacement_value: Activation clipping replacement value.
        af_num_params: Activation parameter count.
        af_uniform_range: Activation bounds.
        normalization: Normalization type.
        norm_eps_alpha: Normalization epsilon.
        norm_learn_affine: Learn the normalization affine parameters.
        norm_track_stats: Track running statistics.
        norm_momentum_beta: Running-statistics momentum.
        lrnorm_k: Local response normalization ``k``.
        gnorm_groups: Group normalization groups.
        n_sublayers: Unused (kept for API compatibility, as upstream).
        agg: Unused (kept for API compatibility, as upstream).
    """

    def __init__(
        self,
        n_heads: int,
        embed_dim: int,
        n_layers: int,
        n_sublayers: int | None = None,
        feed_forward_hidden: int = 512,
        normalization: str = "batch",
        norm_eps_alpha: float = 1e-05,
        norm_learn_affine: bool = True,
        norm_track_stats: bool = False,
        norm_momentum_beta: float = 0.1,
        lrnorm_k: float = 1.0,
        gnorm_groups: int = 3,
        activation_function: str = "gelu",
        af_param: float = 1.0,
        af_threshold: float = 6.0,
        af_replacement_value: float = 6.0,
        af_num_params: int = 3,
        af_uniform_range: list[float] | None = None,
        dropout_rate: float = 0.1,
        agg: Any | None = None,
        connection_type: str = "skip",
        expansion_rate: int = 4,
        num_experts: int = 4,
        k: int = 2,
        noisy_gating: bool = True,
        norm_config: NormalizationConfig | None = None,
        activation_config: ActivationConfig | None = None,
        **kwargs: Any,
    ) -> None:
        """Build the encoder.

        Args:
            n_heads: Attention heads.
            embed_dim: Model dimension.
            n_layers: Number of layers.
            n_sublayers: Unused.
            feed_forward_hidden: Hidden width of each expert.
            normalization: ``"batch"``, ``"layer"``, ``"instance"`` or ``"group"``.
            norm_eps_alpha: Normalization epsilon.
            norm_learn_affine: Learn the normalization affine parameters.
            norm_track_stats: Track running statistics.
            norm_momentum_beta: Running-statistics momentum.
            lrnorm_k: Local response normalization ``k``.
            gnorm_groups: Group normalization groups.
            activation_function: Expert activation name.
            af_param: Activation parameter.
            af_threshold: Activation clipping threshold.
            af_replacement_value: Activation clipping replacement value.
            af_num_params: Activation parameter count.
            af_uniform_range: Activation bounds (default ``[0.125, 1/3]``).
            dropout_rate: Output dropout.
            agg: Unused.
            connection_type: ``"skip"``, ``"static_hyper"`` or ``"dynamic_hyper"``.
            expansion_rate: Hyper-connection streams.
            num_experts: Number of experts per layer.
            k: Experts per node.
            noisy_gating: Noisy gating in training.
            norm_config: Normalization configuration of the base class (built from the fields when None).
            activation_config: Activation configuration of the base class (built from the fields when None).
            kwargs: Passed to :class:`TransformerEncoderBase`.
        """
        self.num_experts = num_experts
        self.k = k
        self.noisy_gating = noisy_gating
        self.activation_function = activation_function
        self.af_param = af_param
        self.af_threshold = af_threshold
        self.af_replacement_value = af_replacement_value
        self.af_num_params = af_num_params
        self.af_uniform_range = af_uniform_range if af_uniform_range is not None else [0.125, 1 / 3]
        self.normalization = normalization
        self.norm_eps_alpha = norm_eps_alpha
        self.norm_learn_affine = norm_learn_affine
        self.norm_track_stats = norm_track_stats
        self.norm_momentum_beta = norm_momentum_beta
        self.lrnorm_k = lrnorm_k
        self.gnorm_groups = gnorm_groups
        if norm_config is None:
            norm_config = NormalizationConfig(
                norm_type=normalization,
                epsilon=norm_eps_alpha,
                learn_affine=norm_learn_affine,
                track_stats=norm_track_stats,
                momentum=norm_momentum_beta,
                k_lrnorm=lrnorm_k,
                n_groups=gnorm_groups,
            )
        if activation_config is None:
            activation_config = ActivationConfig(
                name=activation_function,
                param=af_param,
                threshold=af_threshold,
                replacement_value=af_replacement_value,
                n_params=af_num_params,
                range=list(self.af_uniform_range),
            )
        super().__init__(
            n_heads=n_heads,
            embed_dim=embed_dim,
            n_layers=n_layers,
            feed_forward_hidden=feed_forward_hidden,
            norm_config=norm_config,
            activation_config=activation_config,
            dropout_rate=dropout_rate,
            connection_type=connection_type,
            expansion_rate=expansion_rate,
            **kwargs,
        )
        self.n_sublayers = n_sublayers
        self.agg = agg

    def _create_layer(self, layer_idx: int) -> nn.Module:
        """Build an MoE attention layer.

        Args:
            layer_idx: Layer index.

        Returns:
            The layer.
        """
        return MoEMultiHeadAttentionLayer(
            self.n_heads,
            self.embed_dim,
            self.feed_forward_hidden,
            self.normalization,
            self.norm_eps_alpha,
            self.norm_learn_affine,
            self.norm_track_stats,
            self.norm_momentum_beta,
            self.lrnorm_k,
            self.gnorm_groups,
            self.activation_function,
            self.af_param,
            self.af_threshold,
            self.af_replacement_value,
            self.af_num_params,
            self.af_uniform_range,
            connection_type=self.conn_type,
            expansion_rate=self.expansion_rate,
            num_experts=self.num_experts,
            k=self.k,
            noisy_gating=self.noisy_gating,
        )


__all__ = ["MoEGraphAttentionEncoder"]
