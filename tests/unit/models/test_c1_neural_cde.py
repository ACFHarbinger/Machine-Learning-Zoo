"""Tests for the Neural CDE (arXiv:2005.08926): splines, RK4, irregular-time spiral classification, registry."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from src.exceptions import ConfigurationError, DataError
from src.models.recurrent.neural_cde import (
    CDEVectorField,
    HermiteCubicSpline,
    LinearSpline,
    NeuralCDE,
    NeuralCDEConfig,
    RK4Solver,
    make_spline,
)
from src.models.registry import get_model


def _irregular_knots(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    times = torch.sort(torch.rand(3, 9, generator=g, dtype=torch.float64) * 5, dim=1).values
    values = torch.randn(3, 9, 2, generator=g, dtype=torch.float64)
    return times, values


class TestSplines:
    @pytest.mark.parametrize("cls", [LinearSpline, HermiteCubicSpline])
    def test_interpolates_knots_exactly(self, cls):
        times, values = _irregular_knots()
        spline = cls(times, values)
        assert torch.allclose(spline.evaluate(times), values, atol=1e-12)
        for i in range(times.shape[1] - 1):  # each piece also hits its right-hand knot
            assert torch.allclose(spline.evaluate(times[:, i + 1], piece=i), values[:, i + 1], atol=1e-10)

    @pytest.mark.parametrize("kind", ["linear", "hermite"])
    def test_derivative_matches_finite_difference(self, kind):
        times, values = _irregular_knots(1)
        spline = make_spline(kind, times, values)
        t = (times[:, 3] + times[:, 4]) / 2
        eps = 1e-6
        fd = (spline.evaluate(t + eps) - spline.evaluate(t - eps)) / (2 * eps)
        assert torch.allclose(spline.derivative(t), fd, atol=1e-5)

    def test_hermite_is_c1_at_knots(self):
        times, values = _irregular_knots(2)
        spline = HermiteCubicSpline(times, values)
        for i in range(1, times.shape[1] - 1):
            left = spline.derivative(times[:, i], piece=i - 1)
            right = spline.derivative(times[:, i], piece=i)
            assert torch.allclose(left, right, atol=1e-9)

    def test_hermite_reproduces_linear_data(self):
        times = torch.tensor([0.0, 0.3, 1.1, 2.0, 2.2], dtype=torch.float64)
        values = (3 * times - 1).view(1, -1, 1)
        spline = HermiteCubicSpline(times, values)
        t = torch.linspace(0, 2.2, 17, dtype=torch.float64).view(1, -1)
        assert torch.allclose(spline.evaluate(t)[0, :, 0], 3 * t[0] - 1, atol=1e-12)

    def test_bad_knots_raise(self):
        values = torch.randn(1, 3, 2)
        with pytest.raises(DataError):
            LinearSpline(torch.tensor([0.0, 0.0, 1.0]), values)
        with pytest.raises(DataError):
            LinearSpline(torch.tensor([0.0]), values[:, :1])
        with pytest.raises(ConfigurationError):
            make_spline("quintic", torch.arange(3.0), values)


class TestRK4:
    def test_exponential_decay_fourth_order(self):
        # dz/dt = -z: global error of RK4 shrinks ~16x when the step halves.
        func = lambda _t, z: -z
        z0 = torch.ones(1, 1, dtype=torch.float64)
        t0, t1 = torch.zeros(1, dtype=torch.float64), torch.full((1,), 2.0, dtype=torch.float64)
        exact = math.exp(-2.0)
        err = [abs(RK4Solver(n).integrate(func, z0, t0, t1).item() - exact) for n in (4, 8)]
        assert err[0] < 1e-3
        assert 12 < err[0] / err[1] < 20

    def test_per_sample_spans(self):
        func = lambda _t, z: torch.ones_like(z)
        z = RK4Solver(3).integrate(func, torch.zeros(2, 1), torch.tensor([0.0, 1.0]), torch.tensor([2.0, 1.5]))
        assert torch.allclose(z[:, 0], torch.tensor([2.0, 0.5]))

    def test_bad_steps(self):
        with pytest.raises(ConfigurationError):
            RK4Solver(0)


class TestVectorField:
    def test_shape_and_bounded(self):
        f = CDEVectorField(hidden_dim=5, input_channels=3, width=7, n_layers=2)
        out = f(100 * torch.randn(4, 5))
        assert out.shape == (4, 5, 3)
        assert out.abs().max() <= 1.0


def _spirals(n: int, g: torch.Generator, n_grid: int = 100, keep: int = 30) -> tuple[torch.Tensor, ...]:
    """Clockwise (label 0) vs anticlockwise (label 1) 2-D spirals at random times, 70% of points dropped."""
    labels = torch.randint(0, 2, (n,), generator=g)
    t = torch.sort(torch.rand(n, n_grid, generator=g) * 4 * math.pi, dim=1).values
    kept = torch.sort(torch.stack([torch.randperm(n_grid, generator=g)[:keep] for _ in range(n)]), dim=1).values
    t = t.gather(1, kept)
    phase = torch.rand(n, 1, generator=g) * 2 * math.pi
    sign = (2 * labels - 1).unsqueeze(1).float()
    radius = 1.0 - 0.8 * t / (4 * math.pi)
    angle = sign * t + phase
    x = torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], -1)
    x = x + 0.05 * torch.randn(x.shape, generator=g)
    return x, t / (4 * math.pi), labels


class TestNeuralCDE:
    def test_classifies_spiral_direction_from_irregular_samples(self):
        torch.manual_seed(0)
        g = torch.Generator().manual_seed(1)
        x_tr, t_tr, y_tr = _spirals(128, g)
        x_te, t_te, y_te = _spirals(256, g)
        model = NeuralCDE(2, 8, 1, 2, vector_field_width=32)
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        for _ in range(40):
            loss = F.cross_entropy(model(x_tr, times=t_tr), y_tr)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc = (model(x_te, times=t_te).argmax(-1) == y_te).float().mean().item()
        assert acc >= 0.9, acc

    @pytest.mark.parametrize("interp", ["linear", "hermite"])
    def test_registry_and_shapes(self, interp):
        assert get_model("neural_cde") is NeuralCDE
        model = get_model("neural_cde")(input_dim=3, hidden_dim=6, n_layers=2, output_dim=4, interpolation=interp)
        x = torch.randn(2, 7, 3)
        assert model(x).shape == (2, 4)
        assert model(x, return_sequence=True).shape == (2, 7, 4)
        assert model(x, return_embedding=True).shape == (2, 6)
        times = torch.sort(torch.rand(2, 7), dim=1).values
        assert model(x, times=times, return_sequence=True, return_embedding=True).shape == (2, 7, 6)
        cfg = NeuralCDEConfig(3, 6, 1, 4, include_time=False, rk4_steps=2)
        assert NeuralCDE.from_config(cfg)(x).shape == (2, 4)

    def test_initial_state_depends_only_on_first_observation(self):
        torch.manual_seed(0)
        model = NeuralCDE(2, 4, 1, 1)
        x = torch.randn(1, 5, 2)
        x2 = x.clone()
        x2[:, 2:] += 1.0
        z1 = model(x, return_sequence=True, return_embedding=True)
        z2 = model(x2, return_sequence=True, return_embedding=True)
        assert torch.allclose(z1[:, 0], z2[:, 0])
        assert not torch.allclose(z1[:, -1], z2[:, -1])

    def test_seeded_determinism(self):
        x = torch.randn(2, 6, 2)
        outs = []
        for _ in range(2):
            torch.manual_seed(4)
            outs.append(NeuralCDE(2, 4, 1, 2)(x))
        assert torch.equal(outs[0], outs[1])

    def test_fits_regression_toy(self):
        # Predict the signed area swept by a 2-D path (a path-dependent quantity) from 12 irregular samples.
        torch.manual_seed(0)
        g = torch.Generator().manual_seed(0)
        t = torch.sort(torch.rand(64, 12, generator=g), dim=1).values
        x = torch.cumsum(0.3 * torch.randn(64, 12, 2, generator=g), dim=1)
        dx = x[:, 1:] - x[:, :-1]
        target = 0.5 * (x[:, :-1, 0] * dx[:, :, 1] - x[:, :-1, 1] * dx[:, :, 0]).sum(1, keepdim=True)
        model = NeuralCDE(2, 8, 1, 1, vector_field_width=32, interpolation="linear")
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        losses = []
        for _ in range(60):
            loss = F.mse_loss(model(x, times=t), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert sum(losses[-5:]) / 5 < losses[0] / 3, (losses[0], losses[-5:])
