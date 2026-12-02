"""Tests for minGRU / minLSTM (arXiv:2410.01201): log-space parallel scan vs sequential loop, registry, toy fit."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from src.exceptions import ConfigurationError
from src.models.recurrent import MinGRU, MinGRULayer, MinLSTM, MinLSTMLayer, MinRNNBlock
from src.models.recurrent.min_rnn import MinGRUConfig, g_activation, log_g, parallel_scan_log
from src.models.registry import get_model

TOL = 1e-5


def _fit_delayed_copy(model: torch.nn.Module, vocab: int, steps: int = 80) -> tuple[float, float]:
    """Train on "predict the previous token"; return (first loss, mean of the last 5 losses)."""
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(steps):
        tok = torch.randint(0, vocab, (32, 12), generator=g)
        out = model(F.one_hot(tok, vocab).float(), return_sequence=True)[:, 1:]
        loss = F.cross_entropy(out.reshape(-1, vocab), tok[:, :-1].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses[0], sum(losses[-5:]) / 5


class TestScan:
    def test_log_scan_matches_loop(self):
        torch.manual_seed(0)
        a = torch.rand(3, 20, 5, dtype=torch.float64) * 0.9 + 0.05
        b = torch.rand(3, 20, 5, dtype=torch.float64) + 0.01
        h0 = torch.rand(3, 5, dtype=torch.float64) + 0.1
        for init in (None, h0):
            h = torch.zeros(3, 5, dtype=torch.float64) if init is None else init
            ref = []
            for t in range(20):
                h = a[:, t] * h + b[:, t]
                ref.append(h)
            log_h0 = None if init is None else init.log()
            out = parallel_scan_log(a.log(), b.log(), log_h0)
            assert torch.allclose(out, torch.stack(ref, 1), atol=TOL)

    def test_g_activation_positive_and_log_consistent(self):
        x = torch.linspace(-30, 30, 201, dtype=torch.float64)
        assert (g_activation(x) > 0).all()
        assert torch.allclose(log_g(x), torch.log(g_activation(x)), atol=1e-12)


class TestMinCells:
    @pytest.mark.parametrize("layer_cls", [MinGRULayer, MinLSTMLayer])
    @pytest.mark.parametrize("expansion", [1.0, 2.0])
    def test_parallel_equals_sequential_float64(self, layer_cls, expansion):
        torch.manual_seed(0)
        layer = layer_cls(6, expansion_factor=expansion).double()
        x = 3 * torch.randn(2, 25, 6, dtype=torch.float64)
        par = layer(x, mode="parallel")
        seq = layer(x, mode="sequential")
        assert torch.allclose(par, seq, atol=TOL)
        state = layer.init_state(2)
        steps = []
        for t in range(25):
            y, state = layer.step(x[:, t], state)
            steps.append(y)
        assert torch.allclose(torch.stack(steps, 1), par, atol=TOL)

    def test_mingru_matches_hand_written_recurrence(self):
        torch.manual_seed(0)
        layer = MinGRULayer(4).double()
        x = torch.randn(1, 6, 4, dtype=torch.float64)
        w_h, w_z = layer.proj.weight.chunk(2, 0)
        b_h, b_z = layer.proj.bias.chunk(2, 0)
        h = torch.zeros(1, 4, dtype=torch.float64)
        for t in range(6):
            z = torch.sigmoid(x[:, t] @ w_z.T + b_z)
            h_tilde = g_activation(x[:, t] @ w_h.T + b_h)
            h = (1 - z) * h + z * h_tilde
        assert torch.allclose(layer.hidden(x)[:, -1], h, atol=TOL)

    def test_minlstm_gates_are_normalised(self):
        # With equal raw forget/input pre-activations f' = i' = 1/2 so h is the running average with g(h~).
        layer = MinLSTMLayer(3).double()
        with torch.no_grad():
            layer.proj.weight.zero_()
            layer.proj.bias.zero_()
            layer.proj.bias[:3] = 1.0  # candidate pre-activation 1 -> g = 1.5
        x = torch.zeros(1, 4, 3, dtype=torch.float64)
        h = layer.hidden(x)[0, :, 0]
        expected = torch.tensor([0.75, 1.125, 1.3125, 1.40625], dtype=torch.float64)
        assert torch.allclose(h, expected, atol=1e-12)

    def test_block_and_bad_cell(self):
        assert MinRNNBlock(8, cell="lstm")(torch.randn(2, 5, 8)).shape == (2, 5, 8)
        with pytest.raises(ConfigurationError):
            MinRNNBlock(8, cell="rnn")


class TestMinModels:
    @pytest.mark.parametrize("cls", [MinGRU, MinLSTM])
    def test_model_parallel_equals_sequential_and_step(self, cls):
        torch.manual_seed(0)
        model = cls(5, 16, 2, 3, expansion_factor=1.5).double().eval()
        x = torch.randn(2, 17, 5, dtype=torch.float64)
        par = model(x, return_sequence=True)
        for layer in model.layers:
            layer.mixer.mode = "sequential"
        assert torch.allclose(model(x, return_sequence=True), par, atol=TOL)
        state = model.init_state(2)
        steps = []
        for t in range(17):
            y, state = model.step(x[:, t], state)
            steps.append(y)
        assert torch.allclose(torch.stack(steps, 1), par, atol=TOL)

    @pytest.mark.parametrize(("name", "cls"), [("mingru", MinGRU), ("minlstm", MinLSTM)])
    def test_registry_and_shapes(self, name, cls):
        assert get_model(name) is cls
        model = get_model(name)(input_dim=4, hidden_dim=8, n_layers=2, output_dim=3)
        x = torch.randn(2, 7, 4)
        assert model(x).shape == (2, 3)
        assert model(x, return_sequence=True).shape == (2, 7, 3)
        assert model(x, return_embedding=True).shape == (2, 8)
        assert cls.from_config(MinGRUConfig(4, 8, 1, 3))(x).shape == (2, 3)

    @pytest.mark.parametrize("cls", [MinGRU, MinLSTM])
    def test_seeded_determinism(self, cls):
        x = torch.randn(2, 6, 4)
        outs = []
        for _ in range(2):
            torch.manual_seed(5)
            outs.append(cls(4, 8, 1, 2)(x))
        assert torch.equal(outs[0], outs[1])

    @pytest.mark.parametrize("cls", [MinGRU, MinLSTM])
    def test_fits_delayed_copy(self, cls):
        torch.manual_seed(0)
        first, last = _fit_delayed_copy(cls(6, 32, 2, 6), vocab=6)
        assert last < first / 5, (first, last)
