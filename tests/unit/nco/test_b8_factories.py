"""Tests of the component factories (encoders and decoders by name) and of the SDPA multi-head attention."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.models.nco import load_all
from src.models.nco.common import AutoregressivePolicy
from src.models.nco.subnets.encoders.gac import GraphAttConvEncoder
from src.models.nco.subnets.encoders.gat import GraphAttentionEncoder
from src.models.nco.subnets.encoders.gcn import GraphConvolutionEncoder
from src.models.nco.subnets.encoders.ggac import GatedGraphAttConvEncoder
from src.models.nco.subnets.encoders.mlp import MLPEncoder
from src.models.nco.subnets.encoders.tgc import TransGraphConvEncoder
from src.models.nco.subnets.factories import (
    COMPONENT_FACTORY_REGISTRY,
    DECODER_TARGETS,
    KNOWN_DECODER_TYPES,
    AttentionComponentFactory,
    GraphEncoderAdapter,
    MDAMComponentFactory,
    MoEComponentFactory,
    NARComponentFactory,
    NeuralComponentFactory,
    create_decoder_by_type,
    create_encoder,
    get_component_factory,
    list_component_factories,
    register_component_factory,
    register_decoder_target,
)
from src.models.nco.subnets.modules import ActivationConfig, NormalizationConfig
from src.models.nco.subnets.modules.flash_attention import MultiHeadFlashAttention
from torch import nn

from .tiny_models import TinyPointerDecoder

EMBED_DIM = 16

#: The keyword set upstream's attention model passes to ``component_factory.create_encoder``.
AM_ENCODER_KWARGS: dict[str, Any] = {
    "embed_dim": EMBED_DIM,
    "feed_forward_hidden": EMBED_DIM,
    "n_layers": 2,
    "n_sublayers": 1,
    "norm_config": NormalizationConfig(norm_type="layer"),
    "activation_config": ActivationConfig(name="relu"),
    "dropout_rate": 0.0,
    "aggregation": "sum",
    "hyper_expansion": 4,
    "connection_type": "skip",
    "n_heads": 2,
    "mask_inner": True,
    "mask_graph": False,
    "spatial_bias": False,
    "spatial_bias_scale": 1.0,
}
LOCAL_ENCODERS = {
    "attention": GraphAttentionEncoder,
    "gat": GraphAttentionEncoder,
    "gac": GraphAttConvEncoder,
    "gcn": GraphConvolutionEncoder,
    "ggac": GatedGraphAttConvEncoder,
    "mlp": MLPEncoder,
    "tgc": TransGraphConvEncoder,
}
LAZY_FACTORIES = {"moe": MoEComponentFactory, "mdam": MDAMComponentFactory, "nar": NARComponentFactory}


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread (oversubscription makes them >10x slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class TestRegistry:
    def test_every_factory_is_found_by_name_after_load_all(self) -> None:
        assert load_all() == {}
        assert set(LOCAL_ENCODERS) | set(LAZY_FACTORIES) <= set(list_component_factories())
        for name in list_component_factories():
            factory = get_component_factory(name.upper())
            assert isinstance(factory, NeuralComponentFactory)
        with pytest.raises(ConfigurationError):
            get_component_factory("no_such_encoder")

    @pytest.mark.parametrize("name", list(LOCAL_ENCODERS))
    def test_attention_model_keyword_set_builds_every_local_encoder(self, name: str) -> None:
        encoder = create_encoder(name, **AM_ENCODER_KWARGS)
        assert isinstance(encoder, LOCAL_ENCODERS[name])
        # norm_config was expanded into the encoders' individual arguments (layer norm, not the batch default).
        norms = [m for m in encoder.modules() if isinstance(m, nn.LayerNorm)]
        assert norms, f"{name}: norm_config was not applied"
        assert not any(
            isinstance(m, nn.BatchNorm1d) for m in encoder.modules() if m is not getattr(encoder, "dist_norm", None)
        )

    def test_explicit_arguments_win_over_the_configuration_objects(self) -> None:
        encoder = create_encoder("gac", **{**AM_ENCODER_KWARGS, "normalization": "instance", "activation": "gelu"})
        assert isinstance(encoder, GraphAttConvEncoder)
        assert encoder.norm_config.norm_type == "instance"
        assert encoder.activation_config.name == "gelu"

    def test_factories_build_the_same_encoder_for_the_same_seed(self) -> None:
        states = []
        for _ in range(2):
            torch.manual_seed(4)
            states.append(create_encoder("tgc", **AM_ENCODER_KWARGS).state_dict())
        assert states[0].keys() == states[1].keys()
        assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])

    def test_re_registering_a_name_with_another_class_warns(self) -> None:
        original = COMPONENT_FACTORY_REGISTRY["gat"]
        register_component_factory("gat", original)  # same class: silent
        with pytest.warns(RuntimeWarning):
            register_component_factory("gat", MoEComponentFactory)
        with pytest.warns(RuntimeWarning):
            register_component_factory("gat", original)  # restore
        assert COMPONENT_FACTORY_REGISTRY["gat"] is original


class NumHeadsEncoder(nn.Module):
    """Stand-in for an encoder that names its sizes ``num_heads`` / ``num_layers`` (as the MDAM encoder)."""

    def __init__(self, num_heads: int = 8, embed_dim: int = 128, num_layers: int = 3) -> None:
        super().__init__()
        self.num_heads, self.embed_dim, self.num_layers = num_heads, embed_dim, num_layers


class TestKeywords:
    def test_unknown_keyword_is_an_error_not_dropped(self) -> None:
        with pytest.raises(ConfigurationError, match="n_sublayer"):
            create_encoder("tgc", n_heads=2, embed_dim=EMBED_DIM, n_layers=1, n_sublayer=5, feed_forward_hidden=32)
        # MLP has a **kwargs sink (as upstream): the stray keyword is named in a warning.
        with pytest.warns(UserWarning, match="no_such_option"):
            create_encoder("mlp", **AM_ENCODER_KWARGS, no_such_option=1)

    def test_generic_aggregation_warns_when_it_is_not_forwarded(self) -> None:
        with pytest.warns(UserWarning, match="aggregate="):
            enc = create_encoder("gac", n_heads=2, embed_dim=EMBED_DIM, n_layers=1, aggregation="max")
        assert isinstance(enc, GraphAttConvEncoder) and enc.aggregate == "sum"
        enc = create_encoder("gac", n_heads=2, embed_dim=EMBED_DIM, n_layers=1, aggregation="max", aggregate="max")
        assert isinstance(enc, GraphAttConvEncoder) and enc.aggregate == "max"

    def test_head_and_layer_counts_reach_num_heads_and_num_layers(self) -> None:
        target = f"{NumHeadsEncoder.__module__}:{NumHeadsEncoder.__qualname__}"
        enc = MDAMComponentFactory(encoder_target=target).create_encoder(**AM_ENCODER_KWARGS)
        assert isinstance(enc, NumHeadsEncoder)
        assert (enc.num_heads, enc.num_layers, enc.embed_dim) == (2, 2, EMBED_DIM)


class TestLazyTargets:
    @pytest.mark.parametrize("name", list(LAZY_FACTORIES))
    def test_missing_encoder_package_is_reported(self, name: str) -> None:
        factory = LAZY_FACTORIES[name](encoder_target="src.models.nco.no_such_package:Encoder")
        with pytest.raises(ConfigurationError, match="no_such_package"):
            factory.create_encoder(embed_dim=EMBED_DIM)

    def test_lazy_encoder_is_imported_by_name_with_the_expert_settings(self) -> None:
        target = f"{GraphAttentionEncoder.__module__}:{GraphAttentionEncoder.__qualname__}"
        factory = get_component_factory("moe", num_experts=8, k=3, encoder_target=target)
        with pytest.warns(UserWarning, match="num_experts"):  # GAT takes the expert settings through **kwargs
            encoder = factory.create_encoder(n_heads=2, embed_dim=EMBED_DIM, n_layers=1)
        assert isinstance(encoder, GraphAttentionEncoder)
        assert encoder.kwargs["num_experts"] == 8 and encoder.kwargs["k"] == 3

    def test_decoders_by_name(self) -> None:
        assert {"attention", "pointer", "mdam", "polynet", "aco"} <= set(KNOWN_DECODER_TYPES)
        with pytest.raises(ConfigurationError):
            create_decoder_by_type("no_such_decoder")
        for name in ("deep", "gat", "graph_attention"):  # upstream names with no zoo class yet
            with pytest.raises(ConfigurationError, match="register_decoder_target"):
                create_decoder_by_type(name)
        register_decoder_target("b8_missing", "src.models.nco.no_such_package:Decoder")
        register_decoder_target("b8_tiny_pointer", TinyPointerDecoder)
        try:
            with pytest.raises(ConfigurationError, match="no_such_package"):
                create_decoder_by_type("b8_missing")
            decoder = AttentionComponentFactory().create_decoder(
                "B8_TINY_POINTER", env_name="tsp", embed_dim=EMBED_DIM, n_heads=2, tanh_clipping=10.0
            )
            assert isinstance(decoder, TinyPointerDecoder)
            with pytest.warns(RuntimeWarning):
                register_decoder_target("b8_tiny_pointer", "src.models.nco.no_such_package:Other")
        finally:
            DECODER_TARGETS.pop("b8_missing", None)
            DECODER_TARGETS.pop("b8_tiny_pointer", None)

    def test_factory_encoder_and_registered_decoder_make_a_policy(self) -> None:
        register_decoder_target("b8_tiny_pointer", TinyPointerDecoder)
        try:
            factory = get_component_factory("ggac")
            torch.manual_seed(0)
            encoder = GraphEncoderAdapter(
                "cvrp",
                factory.create_encoder(**AM_ENCODER_KWARGS),
                embed_dim=EMBED_DIM,
                k_neighbors=3,
            )
            decoder = factory.create_decoder("b8_tiny_pointer", env_name="cvrp", embed_dim=EMBED_DIM)
        finally:
            DECODER_TARGETS.pop("b8_tiny_pointer", None)
        assert isinstance(decoder, TinyPointerDecoder)
        policy = AutoregressivePolicy(encoder, decoder, env_name="cvrp", embed_dim=EMBED_DIM, seed=0)
        env = get_env("cvrp", num_loc=8, seed=0)
        td = env.reset(env.generator(batch_size=[4]))
        out = policy(td, env, strategy="greedy")
        assert bool(env.check_solution(td, out["actions"]).all())


class TestFlashAttention:
    @staticmethod
    def _pair(**kwargs: Any) -> tuple[MultiHeadFlashAttention, MultiHeadFlashAttention]:
        torch.manual_seed(0)
        fast = MultiHeadFlashAttention(n_heads=4, input_dim=EMBED_DIM, embed_dim=EMBED_DIM, **kwargs)
        manual = MultiHeadFlashAttention(n_heads=4, input_dim=EMBED_DIM, embed_dim=EMBED_DIM, store_attn_weights=True)
        manual.load_state_dict(fast.state_dict())
        return fast, manual

    def test_sdpa_and_manual_paths_agree(self) -> None:
        fast, manual = self._pair()
        gen = torch.Generator().manual_seed(1)
        q = torch.randn(3, 5, EMBED_DIM, generator=gen)
        h = torch.randn(3, 7, EMBED_DIM, generator=gen)
        mask2 = torch.zeros(3, 7, dtype=torch.bool)
        mask2[:, 4:] = True
        mask3 = torch.rand(3, 5, 7, generator=gen) > 0.6
        mask3[..., 0] = False  # no fully masked row
        for mask in (None, mask2, mask3):
            out_fast = fast(q, h, mask=mask)
            out_manual = manual(q, h, mask=mask)
            assert out_fast.shape == (3, 5, EMBED_DIM)
            assert torch.allclose(out_fast, out_manual, atol=1e-5)
        weights, stored_mask = manual.last_attn
        assert weights is not None and stored_mask is not None
        assert torch.allclose(weights.sum(-1), torch.ones(3, 4, 5))
        assert bool((weights[stored_mask.expand_as(weights)] == 0).all())

    def test_blocked_keys_have_no_influence_and_gradients_flow(self) -> None:
        fast, _ = self._pair()
        gen = torch.Generator().manual_seed(2)
        x = torch.randn(2, 6, EMBED_DIM, generator=gen, requires_grad=True)
        mask = torch.zeros(2, 6, dtype=torch.bool)
        mask[:, -1] = True
        out = fast(x, mask=mask)
        changed = x.detach().clone()
        changed[:, -1] += 5.0
        # Node 5 is a blocked key; its own query row may change, the other rows may not.
        assert torch.allclose(fast(changed, mask=mask)[:, :-1], out[:, :-1], atol=1e-5)
        out.sum().backward()
        assert x.grad is not None and bool(torch.isfinite(x.grad).all())
        assert all(p.grad is not None for p in fast.parameters())

    def test_custom_kernel_and_bad_head_count(self) -> None:
        calls: list[int] = []

        def kernel(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            calls.append(1)
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, **kwargs)

        mha = MultiHeadFlashAttention(n_heads=2, input_dim=8, embed_dim=8, sdpa_fn=kernel)
        assert mha(torch.randn(1, 3, 8)).shape == (1, 3, 8) and calls == [1]
        with pytest.raises(ConfigurationError):
            MultiHeadFlashAttention(n_heads=3, input_dim=8, embed_dim=8)
