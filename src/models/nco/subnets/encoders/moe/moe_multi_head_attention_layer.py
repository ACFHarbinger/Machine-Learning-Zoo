"""Transformer encoder layer whose feed-forward sublayer is a mixture of experts.

Adapted from WSmart-Route ``logic/src/models/subnets/encoders/moe/moe_multi_head_attention_layer.py``.

Attributes:
    MoEMultiHeadAttentionLayer: :class:`MultiHeadAttentionLayerBase` with :class:`MoEFeedForward`.

Example:
    >>> layer = MoEMultiHeadAttentionLayer(2, 16, 32, "batch", 1e-5, True, False, 0.1, 1.0, 1,
    ...                                    "gelu", 1.0, 6.0, 6.0, 3, [0.125, 1 / 3])
    >>> layer(torch.randn(3, 10, 16)).shape
    torch.Size([3, 10, 16])
"""

from __future__ import annotations

from torch import nn

from ...modules import ActivationConfig, NormalizationConfig, get_connection_module
from ...modules.moe_feed_forward import MoEFeedForward
from ..common import MultiHeadAttentionLayerBase


class MoEMultiHeadAttentionLayer(MultiHeadAttentionLayerBase):
    """Attention sublayer + MoE feed-forward sublayer, each with a connection and a norm.

    Attributes:
        num_experts: Number of experts.
        k: Experts per node.
        noisy_gating: Noisy gating in training.
        activation: Activation name of the experts.
        af_param: Activation parameter.
        threshold: Activation clipping threshold.
        replacement_value: Activation clipping replacement value.
        n_params: Activation parameter count.
        uniform_range: Activation bounds.
    """

    def __init__(
        self,
        n_heads: int,
        embed_dim: int,
        feed_forward_hidden: int,
        normalization: str,
        epsilon_alpha: float,
        learn_affine: bool,
        track_stats: bool,
        mbeta: float,
        lr_k: float,
        n_groups: int,
        activation: str,
        af_param: float,
        threshold: float,
        replacement_value: float,
        n_params: int,
        uniform_range: list[float],
        connection_type: str = "skip",
        expansion_rate: int = 4,
        num_experts: int = 4,
        k: int = 2,
        noisy_gating: bool = True,
    ) -> None:
        """Build the layer.

        Args:
            n_heads: Attention heads.
            embed_dim: Model dimension.
            feed_forward_hidden: Hidden width of each expert.
            normalization: Normalization type.
            epsilon_alpha: Normalization epsilon.
            learn_affine: Learn the normalization affine parameters.
            track_stats: Track running statistics.
            mbeta: Running-statistics momentum.
            lr_k: Local response normalization ``k``.
            n_groups: Group normalization groups.
            activation: Activation name.
            af_param: Activation parameter.
            threshold: Activation clipping threshold.
            replacement_value: Activation clipping replacement value.
            n_params: Activation parameter count.
            uniform_range: Activation bounds.
            connection_type: Connection type.
            expansion_rate: Hyper-connection streams.
            num_experts: Number of experts.
            k: Experts per node.
            noisy_gating: Noisy gating in training.
        """
        self.num_experts = num_experts
        self.k = k
        self.noisy_gating = noisy_gating
        self.activation = activation
        self.af_param = af_param
        self.threshold = threshold
        self.replacement_value = replacement_value
        self.n_params = n_params
        self.uniform_range = uniform_range
        norm_config = NormalizationConfig(
            norm_type=normalization,
            epsilon=epsilon_alpha,
            learn_affine=learn_affine,
            track_stats=track_stats,
            momentum=mbeta,
            k_lrnorm=lr_k,
            n_groups=n_groups,
        )
        activation_config = ActivationConfig(
            name=activation,
            param=af_param,
            threshold=threshold,
            replacement_value=replacement_value,
            n_params=n_params,
            range=list(uniform_range),
        )
        super().__init__(
            n_heads=n_heads,
            embed_dim=embed_dim,
            feed_forward_hidden=feed_forward_hidden,
            norm_config=norm_config,
            activation_config=activation_config,
            connection_type=connection_type,
            expansion_rate=expansion_rate,
        )

    def _create_feed_forward(
        self,
        embed_dim: int,
        feed_forward_hidden: int,
        activation_config: ActivationConfig,
        connection_type: str,
        expansion_rate: int,
    ) -> nn.Module:
        """Connection-wrapped :class:`MoEFeedForward`.

        Args:
            embed_dim: Model dimension.
            feed_forward_hidden: Hidden width of each expert.
            activation_config: Unused (the stored activation fields are used, as upstream).
            connection_type: Connection type.
            expansion_rate: Hyper-connection streams.

        Returns:
            The sublayer.
        """
        rng = self.uniform_range
        return get_connection_module(
            MoEFeedForward(
                embed_dim,
                feed_forward_hidden,
                self.activation,
                self.af_param,
                self.threshold,
                self.replacement_value,
                self.n_params,
                (rng[0], rng[1]) if rng else None,
                num_experts=self.num_experts,
                k=self.k,
                noisy_gating=self.noisy_gating,
            ),
            embed_dim,
            connection_type=connection_type,
            expansion_rate=expansion_rate,
        )


__all__ = ["MoEMultiHeadAttentionLayer"]
