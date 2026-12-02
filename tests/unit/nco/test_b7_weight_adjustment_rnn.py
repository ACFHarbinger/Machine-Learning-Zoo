"""Tests of the weight-adjustment RNN (src.models.nco.weight_adjustment_rnn) and RewardWeightOptimizer."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.exceptions import ConfigurationError
from src.models.nco import load_all as load_all_models
from src.models.nco.weight_adjustment_rnn import WeightAdjustmentRNN
from src.models.registry import get_model
from src.pipeline.nco.meta import RewardWeightOptimizer, get_meta_strategy

WEIGHTS = {"collection": 10.0, "cost": 1.0}


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class TestWeightAdjustmentRNN:
    """The LSTM meta-model."""

    def test_registry(self) -> None:
        assert not load_all_models()
        assert get_model("nco_weight_adjustment_rnn") is WeightAdjustmentRNN

    @pytest.mark.parametrize("num_layers", [1, 2])
    def test_shapes_and_hidden_state(self, num_layers: int) -> None:
        torch.manual_seed(0)
        model = WeightAdjustmentRNN(input_size=5, hidden_size=8, output_size=2, num_layers=num_layers)
        delta, (h, c) = model(torch.rand(3, 4, 5))
        assert delta.shape == (3, 2) and torch.isfinite(delta).all()
        assert h.shape == (num_layers, 3, 8) and c.shape == (num_layers, 3, 8)
        delta2, _ = model(torch.rand(3, 1, 5), (h, c))
        assert delta2.shape == (3, 2)

    def test_init_zero_biases(self) -> None:
        model = WeightAdjustmentRNN(input_size=5, hidden_size=8, output_size=2)
        biases = [p for n, p in model.named_parameters() if "bias" in n]
        assert biases and all(torch.count_nonzero(b) == 0 for b in biases)

    def test_gradients_reach_the_lstm(self) -> None:
        torch.manual_seed(0)
        model = WeightAdjustmentRNN(input_size=5, hidden_size=8, output_size=2)
        delta, _ = model(torch.rand(3, 4, 5))
        delta.pow(2).sum().backward()
        lstm_grads = [p.grad for p in model.lstm.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in lstm_grads)
        assert float(model.lstm.weight_ih_l0.grad.abs().sum()) > 0

    def test_seeded_determinism(self) -> None:
        x = torch.rand(2, 3, 5)
        outs = []
        for _ in range(2):
            torch.manual_seed(7)
            outs.append(WeightAdjustmentRNN(5, 8, 2)(x)[0])
        torch.testing.assert_close(outs[0], outs[1])


class TestRewardWeightOptimizer:
    """The RNN strategy (upstream behaviour, including its zero meta-gradient)."""

    def _opt(self, seed: int = 0, **kwargs: object) -> RewardWeightOptimizer:
        torch.manual_seed(seed)
        return RewardWeightOptimizer(initial_weights=WEIGHTS, history_length=3, hidden_size=8, **kwargs)

    @pytest.mark.parametrize("name", ["rnn", "rwa"])
    def test_registry(self, name: str) -> None:
        assert isinstance(get_meta_strategy(name, initial_weights=WEIGHTS, hidden_size=8), RewardWeightOptimizer)

    def test_input_size_is_weights_plus_metrics_plus_reward(self) -> None:
        opt = self._opt()
        assert opt.meta_model.lstm.input_size == 2 * len(WEIGHTS) + 1

    def test_weights_change_only_once_the_history_is_full(self) -> None:
        opt = self._opt()
        for t in range(2):
            opt.feedback(float(t), {"collection": 1.0 + t, "cost": 2.0})
            assert opt.propose_weights() == pytest.approx(WEIGHTS)
        opt.feedback(2.0, {"collection": 3.0, "cost": 2.0})
        proposed = opt.propose_weights()
        assert set(proposed) == set(WEIGHTS) and proposed != pytest.approx(WEIGHTS)
        assert all(v >= 0 for v in proposed.values())  # clamped at min_weights = 0
        assert len(opt.weight_history) == 3 and opt.meta_step == 2

    def test_max_weights_clamp(self) -> None:
        opt = self._opt(max_weights=[10.0, 1.0])
        for t in range(3):
            opt.feedback(float(t), [1.0, 2.0, float(t)])
        proposed = opt.propose_weights()
        assert proposed["collection"] <= 10.0 and proposed["cost"] <= 1.0

    def test_meta_step_loss_is_finite_and_its_gradient_is_zero(self) -> None:
        # Upstream behaviour, kept and documented: one sequence per batch -> zero variance, reward term constant.
        opt = self._opt()
        before = [p.detach().clone() for p in opt.meta_model.parameters()]
        assert opt.meta_learning_step() is None
        for t in range(4):
            opt.feedback(float(t), {"collection": float(t), "cost": 1.0})
        features, targets = opt.prepare_meta_learning_batch()
        assert features is not None and targets is not None and features.shape[0] == 1
        loss = opt.meta_learning_step()
        assert loss is not None and torch.isfinite(torch.tensor(loss))
        for a, b in zip(before, opt.meta_model.parameters()):
            torch.testing.assert_close(a, b)

    def test_wrong_metric_size(self) -> None:
        with pytest.raises(ConfigurationError):
            self._opt().feedback(1.0, [1.0, 2.0])

    @pytest.mark.parametrize("name", ["adam", "adamw", "rmsprop", "unknown"])
    def test_optimizer_choice(self, name: str) -> None:
        expected = {"adamw": torch.optim.AdamW, "rmsprop": torch.optim.RMSprop}.get(name, torch.optim.Adam)
        assert type(self._opt(meta_optimizer=name).optimizer) is expected

    def test_seeded_determinism(self) -> None:
        runs = []
        for _ in range(2):
            opt = self._opt(seed=2)
            for t in range(5):
                opt.feedback(float(t), {"collection": float(t), "cost": 1.0})
            runs.append(opt.propose_weights())
        assert runs[0] == runs[1]
