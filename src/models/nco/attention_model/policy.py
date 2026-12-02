"""Attention Model policy: graph attention encoder plus glimpse decoder.

Adapted from WSmart-Route ``logic/src/models/core/attention_model/policy.py`` (``AttentionModelPolicy``). Model
from "Attention, Learn to Solve Routing Problems!" (2019, arXiv:1803.08475): the problem's init embedding, a stack
of transformer encoder layers (multi-head attention and feed-forward sublayers with skip connections and batch
normalisation), and the :class:`~src.models.nco.attention_model.glimpse.GlimpseDecoder`.

Upstream's encoder is ``GraphAttentionEncoder`` (``logic/src/models/subnets/encoders/gat``), whose layer is an
unchanged subclass of the shared ``MultiHeadAttentionLayerBase``; the port therefore reuses
:class:`~src.models.nco.subnets.encoders.common.MultiHeadAttentionEncoder` with upstream's defaults (ReLU without
clipping, batch norm, 3 layers, 8 heads, feed-forward hidden 512, output dropout 0.1).

Differences from upstream (interface level): the decoding loop (greedy, sampling, multistart, forced start nodes,
teacher forcing, beam search) is the shared one of :class:`AutoregressivePolicy`; the output keys are the policy
contract's (no ``cost``/``pi``/``log_p`` aliases), and the init embeddings come from
:meth:`AttentionModelPolicy.init_embeddings` instead of a ``return_init_embeds`` flag.

Attributes:
    AttentionModelEncoder: Init embedding plus the attention stack.
    AttentionModelPolicy: The policy (registered as ``"nco_attention_model"``).

Example:
    >>> policy = AttentionModelPolicy("cvrp", embed_dim=128)
    >>> out = policy(env.reset(instances), env, strategy="greedy")
"""

from __future__ import annotations

from typing import Any, cast

import torch
from tensordict import TensorDictBase

from ...registry import register_model
from ..common.autoregressive import AutoregressiveEncoder, AutoregressivePolicy
from ..subnets.embeddings import get_init_embedding
from ..subnets.embeddings import pdp_spctsp as _pdp_spctsp  # noqa: F401  (registers the pdp/spctsp embeddings)
from ..subnets.encoders.common import MultiHeadAttentionEncoder
from ..subnets.modules import ActivationConfig, NormalizationConfig
from .glimpse import GlimpseDecoder


def upstream_activation(name: str = "relu") -> ActivationConfig:
    """Activation configuration of upstream's attention model (no output clipping).

    Args:
        name: Activation name.

    Returns:
        The configuration.
    """
    return ActivationConfig(name=name, param=0.0, threshold=0.0, replacement_value=0.0, n_params=1)


class AttentionModelEncoder(AutoregressiveEncoder):
    """Problem init embedding followed by a stack of transformer encoder layers.

    Attributes:
        init_embedding: ``td -> [B, N + 1, E]``.
        layers: :class:`MultiHeadAttentionEncoder`.
    """

    def __init__(
        self,
        env_name: str,
        embed_dim: int = 128,
        hidden_dim: int = 512,
        n_encode_layers: int = 3,
        n_heads: int = 8,
        normalization: str = "batch",
        activation: str = "relu",
        dropout_rate: float = 0.1,
        connection_type: str = "skip",
        **kwargs: Any,
    ) -> None:
        """Build the encoder.

        Args:
            env_name: Problem name (selects the init embedding).
            embed_dim: Embedding dimension.
            hidden_dim: Feed-forward hidden dimension.
            n_encode_layers: Encoder layers.
            n_heads: Attention heads.
            normalization: Normalization type (``"batch"``, ``"layer"``, ``"instance"``, ...).
            activation: Feed-forward activation.
            dropout_rate: Output dropout of the stack.
            connection_type: ``"skip"`` (upstream default) or a hyper connection.
            kwargs: Ignored.
        """
        super().__init__(embed_dim=embed_dim)
        self.init_embedding = get_init_embedding(env_name, embed_dim)
        self.layers = MultiHeadAttentionEncoder(
            n_heads=n_heads,
            embed_dim=embed_dim,
            n_layers=n_encode_layers,
            feed_forward_hidden=hidden_dim,
            norm_config=NormalizationConfig(norm_type=normalization),
            activation_config=upstream_activation(activation),
            dropout_rate=dropout_rate,
            connection_type=connection_type,
        )

    def forward(self, td: TensorDictBase, **kwargs: Any) -> torch.Tensor:
        """Encode the nodes.

        Args:
            td: Reset state ``[B]``.
            kwargs: Ignored.

        Returns:
            Node embeddings ``[B, N + 1, E]``.
        """
        return cast(torch.Tensor, self.layers(self.init_embedding(td)))


@register_model("nco_attention_model")
class AttentionModelPolicy(AutoregressivePolicy):
    """Attention Model (encoder + glimpse decoder) on the shared autoregressive decoding loop.

    Supports every routing environment with registered init and context embeddings (tsp, cvrp, op, pctsp, pdp,
    spctsp).

    Attributes:
        encoder: :class:`AttentionModelEncoder`.
        decoder: :class:`~src.models.nco.attention_model.glimpse.GlimpseDecoder`.
        hidden_dim: Feed-forward hidden dimension.
        n_heads: Attention heads.
    """

    encoder: AttentionModelEncoder
    decoder: GlimpseDecoder

    def __init__(
        self,
        env_name: str,
        embed_dim: int = 128,
        hidden_dim: int = 512,
        n_encode_layers: int = 3,
        n_heads: int = 8,
        normalization: str = "batch",
        activation: str = "relu",
        dropout_rate: float = 0.1,
        connection_type: str = "skip",
        tanh_clipping: float = 10.0,
        mask_inner: bool = True,
        mask_logits: bool = True,
        seed: int = 42,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> None:
        """Build the policy.

        Args:
            env_name: Problem name.
            embed_dim: Embedding dimension.
            hidden_dim: Feed-forward hidden dimension.
            n_encode_layers: Encoder layers.
            n_heads: Attention heads (encoder and decoder).
            normalization: Encoder normalization.
            activation: Encoder feed-forward activation.
            dropout_rate: Encoder output dropout.
            connection_type: Encoder connection type.
            tanh_clipping: Decoder logit clipping.
            mask_inner: Mask infeasible nodes inside the decoder glimpse.
            mask_logits: Kept for upstream parity.
            seed: Seed of the sampling generator.
            device: Device of the sampling generator.
            kwargs: Ignored.
        """
        encoder = AttentionModelEncoder(
            env_name,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            n_encode_layers=n_encode_layers,
            n_heads=n_heads,
            normalization=normalization,
            activation=activation,
            dropout_rate=dropout_rate,
            connection_type=connection_type,
        )
        decoder = GlimpseDecoder(
            env_name,
            embed_dim=embed_dim,
            n_heads=n_heads,
            tanh_clipping=tanh_clipping,
            mask_inner=mask_inner,
            mask_logits=mask_logits,
        )
        super().__init__(
            encoder=encoder, decoder=decoder, env_name=env_name, embed_dim=embed_dim, seed=seed, device=device
        )
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads

    def init_embeddings(self, td: TensorDictBase) -> torch.Tensor:
        """Initial (pre-encoder) node embeddings.

        Args:
            td: Instance or reset state ``[B]``.

        Returns:
            ``[B, N + 1, E]``.
        """
        return cast(torch.Tensor, self.encoder.init_embedding(td))


__all__ = ["AttentionModelEncoder", "AttentionModelPolicy", "upstream_activation"]
