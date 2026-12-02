"""Mixture-of-experts attention-model policy (MoE encoder, optional MoE decoder).

Adapted from WSmart-Route ``logic/src/models/core/moe/policy.py`` (``MoEPolicy``: the attention-model policy with
its encoder replaced by :class:`~src.models.nco.subnets.encoders.moe.MoEGraphAttentionEncoder`) and
``logic/src/models/core/moe/moe_attention_model.py`` (the same model on the legacy model class; it maps onto this
policy). The policy follows "MVMoE: Multi-Task Vehicle Routing Solver with Mixture-of-Experts" (2024,
arXiv:2405.01029) on top of "Attention, Learn to Solve Routing Problems!" (2019, arXiv:1803.08475).

Interface changes:

* ``moe_kwargs`` (``{"encoder": {...}, "decoder": {...}}``, see :data:`DEFAULT_MOE_KWARGS`) configures both MoEs.
  Upstream's MVMoE trainers passed this dict to the plain attention-model policy, whose encoder and decoder
  swallowed it in ``**kwargs``, so upstream MVMoE trained a model without experts. Here the encoder entry sets the
  encoder MoE (``num_experts``, ``k``, ``noisy_gating``; ``hidden_act`` becomes the expert activation, so
  the MVMoE trainers with :data:`DEFAULT_MOE_KWARGS` build ReLU experts while ``nco_moe`` with ``moe_kwargs=None``
  keeps the MoE encoder's GELU default; upstream never applied ``hidden_act``) and the
  decoder entry turns the glimpse projection into a :class:`~src.models.nco.subnets.modules.pointer_attn_moe.PointerAttnMoE`
  (``light_version`` is not ported: there is no light variant upstream to port).
* Upstream built a full attention-model policy and then replaced its encoder; here the MoE encoder is built
  directly (same resulting model).

Attributes:
    DEFAULT_MOE_KWARGS: Upstream's default MoE configuration (4 experts, top-2, noisy gating).
    MoEAttentionEncoder: Init embedding + MoE graph attention encoder.
    MoEPolicy: The policy, registered as ``"nco_moe"``.

Example:
    >>> policy = MoEPolicy("cvrp", embed_dim=16, hidden_dim=32, n_encode_layers=1, n_heads=2, num_experts=4, k=2)
    >>> out = policy(env.reset(instances), env, strategy="greedy")
"""

from __future__ import annotations

import copy
from typing import Any, cast

import torch
from tensordict import TensorDictBase

from ...registry import register_model
from ..common.autoregressive import AutoregressiveEncoder, AutoregressivePolicy
from ..subnets.decoders.glimpse_pointer import GlimpsePointerDecoder
from ..subnets.embeddings import get_init_embedding
from ..subnets.encoders.moe import MoEGraphAttentionEncoder

DEFAULT_MOE_KWARGS: dict[str, dict[str, Any]] = {
    "encoder": {"hidden_act": "ReLU", "num_experts": 4, "k": 2, "noisy_gating": True},
    "decoder": {"light_version": True, "num_experts": 4, "k": 2, "noisy_gating": True},
}


class MoEAttentionEncoder(AutoregressiveEncoder):
    """Problem init embedding followed by the MoE graph attention encoder.

    Attributes:
        init_embedding: ``td -> [B, N, E]``.
        layers: The MoE encoder stack.
    """

    def __init__(self, env_name: str, embed_dim: int, layers: MoEGraphAttentionEncoder) -> None:
        """Build the encoder.

        Args:
            env_name: Problem name.
            embed_dim: Model dimension.
            layers: Encoder stack.
        """
        super().__init__(embed_dim=embed_dim)
        self.init_embedding = get_init_embedding(env_name, embed_dim)
        self.layers = layers

    def forward(self, td: TensorDictBase, **kwargs: Any) -> torch.Tensor:
        """Node embeddings.

        Args:
            td: Reset state ``[B]``.
            kwargs: Unused.

        Returns:
            ``[B, N, E]``.
        """
        return cast(torch.Tensor, self.layers(self.init_embedding(td)))


def encoder_moe_options(moe_kwargs: dict[str, Any] | None) -> dict[str, Any]:
    """Encoder MoE arguments of a ``moe_kwargs`` dict.

    Args:
        moe_kwargs: ``{"encoder": {...}, "decoder": {...}}`` or None.

    Returns:
        ``num_experts`` / ``k`` / ``noisy_gating`` / ``activation_function`` entries found in the encoder part.
    """
    enc = dict((moe_kwargs or {}).get("encoder") or {})
    options = {key: enc[key] for key in ("num_experts", "k", "noisy_gating") if key in enc}
    if "hidden_act" in enc:
        options["activation_function"] = str(enc["hidden_act"]).lower()
    return options


@register_model("nco_moe")
class MoEPolicy(AutoregressivePolicy):
    """Attention-model policy with mixture-of-experts feed-forward sublayers in the encoder.

    Supports every problem with registered init and context embeddings (tsp, cvrp, op, pctsp).

    Attributes:
        moe_kwargs: The MoE configuration used (None: encoder MoE from the explicit arguments only).
    """

    def __init__(
        self,
        env_name: str,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        n_encode_layers: int = 3,
        n_heads: int = 8,
        normalization: str = "batch",
        num_experts: int = 4,
        k: int = 2,
        noisy_gating: bool = True,
        moe_kwargs: dict[str, Any] | None = None,
        tanh_clipping: float = 10.0,
        mask_inner: bool = True,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Build the policy.

        Args:
            env_name: Problem name.
            embed_dim: Model dimension.
            hidden_dim: Hidden width of each encoder expert.
            n_encode_layers: Encoder layers.
            n_heads: Attention heads.
            normalization: Encoder normalization.
            num_experts: Encoder experts per layer.
            k: Encoder experts per node.
            noisy_gating: Noisy gating in training.
            moe_kwargs: ``{"encoder": {...}, "decoder": {...}}``; its encoder entries override ``num_experts`` /
                ``k`` / ``noisy_gating``, and a ``decoder`` entry enables the decoder MoE.
            tanh_clipping: Decoder logit clipping.
            mask_inner: Mask infeasible nodes in the decoder glimpse.
            seed: Seed of the sampling generator.
            kwargs: Passed to :class:`MoEGraphAttentionEncoder` (``dropout_rate``, ``activation_function``, ...).
        """
        enc_options: dict[str, Any] = {"num_experts": num_experts, "k": k, "noisy_gating": noisy_gating}
        enc_options.update(encoder_moe_options(moe_kwargs))
        enc_options.update(kwargs)
        layers = MoEGraphAttentionEncoder(
            n_heads=n_heads,
            embed_dim=embed_dim,
            feed_forward_hidden=hidden_dim,
            n_layers=n_encode_layers,
            normalization=normalization,
            **enc_options,
        )
        dec_moe = (moe_kwargs or {}).get("decoder")
        super().__init__(
            encoder=MoEAttentionEncoder(env_name, embed_dim, layers),
            decoder=GlimpsePointerDecoder(
                env_name,
                embed_dim=embed_dim,
                n_heads=n_heads,
                tanh_clipping=tanh_clipping,
                mask_inner=mask_inner,
                moe_kwargs=dict(dec_moe) if dec_moe else None,
            ),
            env_name=env_name,
            embed_dim=embed_dim,
            seed=seed,
        )
        self.moe_kwargs = copy.deepcopy(moe_kwargs) if moe_kwargs is not None else None

    @property
    def total_experts(self) -> int:
        """Experts per encoder layer.

        Returns:
            ``num_experts`` of the encoder.
        """
        encoder = cast(MoEAttentionEncoder, self.encoder)
        return int(encoder.layers.num_experts)


__all__ = ["DEFAULT_MOE_KWARGS", "MoEAttentionEncoder", "MoEPolicy", "encoder_moe_options"]
