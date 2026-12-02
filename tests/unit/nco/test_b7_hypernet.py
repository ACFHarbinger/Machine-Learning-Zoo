"""Tests of the reward-weight hypernetwork (src.models.nco.hypernet) and its strategy (src.pipeline.nco.meta)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.models.nco import load_all as load_all_models
from src.models.nco.hypernet import METRIC_NAMES, HyperNetwork, HyperNetworkOptimizer, metric_vector
from src.models.registry import get_model
from src.pipeline.nco.meta import HyperNetworkStrategy, get_meta_strategy

KEYS = ["collection", "cost", "violations"]


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _fill(opt: HyperNetworkOptimizer, n: int, seed: int = 0) -> None:
    """Add ``n`` buffer entries with random metrics, weights and performances."""
    gen = torch.Generator().manual_seed(seed)
    for t in range(n):
        weights = torch.rand(len(KEYS), generator=gen)
        opt.update_buffer(torch.rand(6, generator=gen), t, weights / weights.sum(), float(torch.rand(1, generator=gen)))


class TestHyperNetwork:
    """The network itself."""

    def test_registry(self) -> None:
        assert not load_all_models()
        assert get_model("nco_hypernetwork") is HyperNetwork

    def test_forward_shapes_positive_and_wraps_the_time_index(self) -> None:
        torch.manual_seed(0)
        net = HyperNetwork(input_dim=6, output_dim=3, period=7)
        metrics = torch.rand(4, 6)
        out = net(metrics, torch.tensor([0, 1, 2, 3]))
        assert out.shape == (4, 3) and bool((out > 0).all()) and torch.isfinite(out).all()
        torch.testing.assert_close(out, net(metrics, torch.tensor([7, 8, 9, 10])))

    def test_layer_norm_uses_the_default_epsilon(self) -> None:
        net = HyperNetwork(input_dim=6, output_dim=2)
        norms = [m for m in net.modules() if isinstance(m, torch.nn.LayerNorm)]
        assert len(norms) == 2 and all(n.eps == pytest.approx(1e-5) and n.elementwise_affine for n in norms)

    def test_gradients_reach_the_time_embedding_and_the_mlp(self) -> None:
        torch.manual_seed(0)
        net = HyperNetwork(input_dim=6, output_dim=3)
        net(torch.rand(4, 6), torch.tensor([3, 4, 5, 6])).sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        assert float(net.time_embedding.weight.grad.abs().sum()) > 0

    def test_seeded_determinism(self) -> None:
        outs = []
        for _ in range(2):
            torch.manual_seed(3)
            outs.append(HyperNetwork(6, 2)(torch.ones(2, 6), torch.tensor([1, 2])))
        torch.testing.assert_close(outs[0], outs[1])


class TestHyperNetworkOptimizer:
    """Buffer, target-mimicking training and normalised weight generation."""

    def test_metric_vector(self) -> None:
        vec = metric_vector({"violations": torch.tensor([1.0, 3.0]), "collected": 6.0, "length": 3.0}, 73, 365)
        assert len(METRIC_NAMES) == 6 and vec.shape == (6,)
        torch.testing.assert_close(vec, torch.tensor([2.0, 2.0, 6.0, 3.0, 0.0, 0.2]), atol=1e-6, rtol=0)

    def test_defaults_until_five_entries_then_normalised_weights(self) -> None:
        opt = HyperNetworkOptimizer(KEYS, constraint_value=2.0, seed=0)
        default = {k: 1.0 for k in KEYS}
        _fill(opt, 4)
        assert opt.get_weights({"collected": 1.0, "length": 1.0}, 3, default) == default
        _fill(opt, 1, seed=1)
        weights = opt.get_weights({"collected": 1.0, "length": 1.0}, 3, default)
        assert list(weights) == KEYS and all(w > 0 for w in weights.values())
        assert sum(weights.values()) == pytest.approx(2.0, rel=1e-5)

    def test_buffer_is_capped_and_tracks_the_best(self) -> None:
        opt = HyperNetworkOptimizer(KEYS, constraint_value=1.0, buffer_size=5, seed=0)
        _fill(opt, 12)
        assert len(opt.buffer) == 5
        assert opt.best_weights is not None and opt.best_performance <= min(e["performance"] for e in opt.buffer)

    def test_training_needs_ten_entries_and_reduces_the_mimicking_loss(self) -> None:
        opt = HyperNetworkOptimizer(KEYS, constraint_value=1.0, lr=1e-2, seed=0)
        _fill(opt, 9)
        assert opt.train(epochs=1) is None
        _fill(opt, 7, seed=1)  # 16 entries: every mini-batch is the whole buffer
        first = opt.train(epochs=1)
        for _ in range(40):
            last = opt.train(epochs=1)
        assert first is not None and last is not None and last < first

    def test_seed_leaves_the_global_rng_untouched(self) -> None:
        torch.manual_seed(123)
        expected = torch.rand(3)
        torch.manual_seed(123)
        HyperNetworkOptimizer(KEYS, constraint_value=1.0, seed=5)
        torch.testing.assert_close(torch.rand(3), expected)

    def test_seeded_training_is_deterministic(self) -> None:
        losses = []
        for _ in range(2):
            opt = HyperNetworkOptimizer(KEYS, constraint_value=1.0, seed=4)
            _fill(opt, 20)
            losses.append([opt.train(epochs=1) for _ in range(3)])
        assert losses[0] == losses[1]


class TestHyperNetworkStrategy:
    """The meta strategy wrapper."""

    def test_registry(self) -> None:
        strategy = get_meta_strategy("hypernet", initial_weights={"collection": 0.5, "cost": 0.5}, seed=0)
        assert isinstance(strategy, HyperNetworkStrategy)

    def test_feedback_loop_trains_and_proposes(self) -> None:
        strategy = HyperNetworkStrategy({"collection": 0.5, "cost": 0.5}, constraint_value=1.0, lr=1e-2, seed=0)
        before = [p.detach().clone() for p in strategy.optimizer.hypernetwork.parameters()]
        for t in range(12):
            metrics = {"collected": 1.0 + t, "length": 2.0, "violations": float(t % 3)}
            strategy.feedback(reward=-float(t % 4), metrics=metrics, time_index=t)
            weights = strategy.propose_weights({"time_index": t})
        assert set(weights) == {"collection", "cost"} and sum(weights.values()) == pytest.approx(1.0, rel=1e-5)
        assert float(strategy.last_costs["collected"]) == pytest.approx(12.0)
        after = list(strategy.optimizer.hypernetwork.parameters())
        assert any(not torch.equal(a, b) for a, b in zip(before, after))
        assert strategy.get_current_weights() == weights

    def test_sequence_metrics_use_the_placeholder_vector(self) -> None:
        strategy = HyperNetworkStrategy({"a": 1.0}, seed=0)
        strategy.feedback(reward=2.0, metrics=[1.0, 2.0])
        torch.testing.assert_close(strategy.optimizer.buffer[0]["metrics"], torch.tensor([2.0, 0, 1, 1, 0, 0]))
        strategy.feedback(reward=2.0, metrics=None)
        assert len(strategy.optimizer.buffer) == 1
