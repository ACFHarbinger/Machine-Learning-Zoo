"""Tests for the Conditional Neural Process, src/models/sets/neural_process.py."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
import torch
from src.models.sets import CNP, gaussian_nll
from src.utils.registry import MODEL_REGISTRY

LENGTHSCALE = 0.4


@pytest.fixture(autouse=True)
def few_threads() -> Iterator[None]:
    """Run on two threads: these tiny models are faster without thread contention on a busy host."""
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def gp_functions(
    batch: int, n: int, rng: np.random.Generator, x: np.ndarray | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample functions from a zero-mean RBF-kernel GP (lengthscale 0.4, variance 1, noise std 0.02).

    Args:
        batch: Number of functions.
        n: Points per function.
        rng: Numpy generator.
        x: Optional fixed inputs ``(batch, n, 1)``; uniform on ``[-2, 2]`` when omitted.

    Returns:
        ``(x, y)`` tensors of shape ``(batch, n, 1)``.
    """
    if x is None:
        x = rng.uniform(-2, 2, size=(batch, n, 1))
    d = x - x.transpose(0, 2, 1)
    k = np.exp(-0.5 * d**2 / LENGTHSCALE**2) + (0.02**2 + 1e-6) * np.eye(n)
    y = np.linalg.cholesky(k) @ rng.standard_normal((batch, n, 1))
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


@pytest.fixture(scope="module")
def trained_cnp() -> CNP:
    """A small CNP trained for 1000 steps on GP functions with 3..19 random context points."""
    torch.manual_seed(0)
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    model = CNP(1, 1, encoder_sizes=(64, 64, 64), decoder_sizes=(64, 64))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(1000):
        x, y = gp_functions(32, 40, rng)
        n_ctx = int(rng.integers(3, 20))
        loss = model.nll(x[:, :n_ctx], y[:, :n_ctx], x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def test_registry_lookup() -> None:
    assert MODEL_REGISTRY.get("cnp") is CNP


def test_shapes_and_std_bound() -> None:
    torch.manual_seed(0)
    model = CNP(2, 3, encoder_sizes=(16, 16), decoder_sizes=(16,))
    mean, std = model(torch.randn(4, 6, 2), torch.randn(4, 6, 3), torch.randn(4, 9, 2))
    assert mean.shape == std.shape == (4, 9, 3)
    assert bool((std >= 0.1).all())


def test_context_permutation_invariance_and_mask() -> None:
    torch.manual_seed(0)
    model = CNP(1, 1, encoder_sizes=(16, 16), decoder_sizes=(16,)).eval()
    xc, yc, xt = torch.randn(2, 7, 1), torch.randn(2, 7, 1), torch.randn(2, 5, 1)
    perm = torch.randperm(7)
    with torch.no_grad():
        m0, s0 = model(xc, yc, xt)
        m1, s1 = model(xc[:, perm], yc[:, perm], xt)
        assert torch.allclose(m0, m1, atol=1e-5) and torch.allclose(s0, s1, atol=1e-5)
        mask = torch.zeros(2, 10, dtype=torch.bool)
        mask[:, :7] = True
        xc_pad = torch.cat([xc, 9.0 * torch.randn(2, 3, 1)], dim=1)
        yc_pad = torch.cat([yc, 9.0 * torch.randn(2, 3, 1)], dim=1)
        m2, s2 = model(xc_pad, yc_pad, xt, mask)
        assert torch.allclose(m0, m2, atol=1e-5) and torch.allclose(s0, s2, atol=1e-5)


def test_seeded_determinism() -> None:
    xc = torch.randn(1, 4, 1, generator=torch.Generator().manual_seed(1))
    torch.manual_seed(11)
    a = CNP(encoder_sizes=(8,), decoder_sizes=(8,))(xc, xc, xc)[0]
    torch.manual_seed(11)
    b = CNP(encoder_sizes=(8,), decoder_sizes=(8,))(xc, xc, xc)[0]
    assert torch.equal(a, b)


def test_beats_prior_on_heldout_target_nll(trained_cnp: CNP) -> None:
    """With 10 context points, held-out target NLL must be at least 0.25 nats below the GP prior N(0, 1)."""
    x, y = gp_functions(256, 40, np.random.default_rng(7))
    with torch.no_grad():
        nll = float(trained_cnp.nll(x[:, :10], y[:, :10], x[:, 10:], y[:, 10:]))
    prior = float(gaussian_nll(y[:, 10:], torch.zeros_like(y[:, 10:]), torch.ones_like(y[:, 10:])))
    assert nll < prior - 0.25


def test_std_smaller_near_context_than_far(trained_cnp: CNP) -> None:
    """Context on [-2, -0.5]: predictive std at the context inputs is below 0.8x the std on [1.5, 2]."""
    x_ctx = np.broadcast_to(np.linspace(-2.0, -0.5, 8).reshape(1, 8, 1), (64, 8, 1)).copy()
    xc, yc = gp_functions(64, 8, np.random.default_rng(5), x=x_ctx)
    far = torch.linspace(1.5, 2.0, 3).view(1, 3, 1).expand(64, -1, -1)
    with torch.no_grad():
        _, std_near = trained_cnp(xc, yc, xc)
        _, std_far = trained_cnp(xc, yc, far)
    assert float(std_near.mean()) < 0.8 * float(std_far.mean())
