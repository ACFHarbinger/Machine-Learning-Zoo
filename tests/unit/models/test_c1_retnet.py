"""Tests for RetNet multi-scale retention (arXiv:2307.08621): three equivalent forms, registry, toy fit."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from src.exceptions import ConfigurationError
from src.models.recurrent import MultiScaleRetention, RetNet, RetNetBlock
from src.models.recurrent.retnet import (
    RetNetConfig,
    retention_chunkwise,
    retention_decays,
    retention_parallel,
    retention_recurrent,
)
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


def _qkv(seed: int = 0, length: int = 11) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(seed)
    q = torch.randn(2, 3, length, 4, dtype=torch.float64)
    k = torch.randn(2, 3, length, 4, dtype=torch.float64)
    v = torch.randn(2, 3, length, 6, dtype=torch.float64)
    return q, k, v, retention_decays(3)


class TestRetentionForms:
    def test_decays_follow_paper(self):
        gamma = retention_decays(4)
        assert torch.allclose(gamma, 1 - 2.0 ** (-5 - torch.arange(4, dtype=torch.float64)))

    def test_parallel_matches_literal_sum(self):
        q, k, v, gamma = _qkv()
        out = retention_parallel(q, k, v, gamma)
        n = 7
        ref = sum(
            gamma[None, :, None] ** (n - m) * (q[:, :, n] * k[:, :, m]).sum(-1, keepdim=True) * v[:, :, m]
            for m in range(n + 1)
        )
        assert torch.allclose(out[:, :, n], ref, atol=1e-10)

    @pytest.mark.parametrize("chunk", [1, 3, 4, 11, 32])
    def test_parallel_recurrent_chunkwise_agree(self, chunk):
        q, k, v, gamma = _qkv(seed=chunk)
        par = retention_parallel(q, k, v, gamma)
        rec, s_rec = retention_recurrent(q, k, v, gamma)
        chk, s_chk = retention_chunkwise(q, k, v, gamma, chunk)
        assert torch.allclose(rec, par, atol=TOL)
        assert torch.allclose(chk, par, atol=TOL)
        assert torch.allclose(s_chk, s_rec, atol=TOL)

    def test_bad_chunk_raises(self):
        q, k, v, gamma = _qkv()
        with pytest.raises(ConfigurationError):
            retention_chunkwise(q, k, v, gamma, 0)


class TestMultiScaleRetention:
    def test_modes_and_step_agree_float64(self):
        torch.manual_seed(0)
        msr = MultiScaleRetention(16, num_heads=4, chunk_size=3).double()
        x = torch.randn(2, 10, 16, dtype=torch.float64)
        par = msr(x, mode="parallel")
        assert torch.allclose(msr(x, mode="recurrent"), par, atol=TOL)
        assert torch.allclose(msr(x, mode="chunkwise"), par, atol=TOL)
        state = msr.init_state(2)
        steps = []
        for t in range(10):
            y, state = msr.step(x[:, t], state)
            steps.append(y)
        assert torch.allclose(torch.stack(steps, 1), par, atol=TOL)

    def test_step_handles_rows_at_different_positions(self):
        # Row 0 streams 3 extra tokens first; afterwards both rows must still match their own parallel outputs.
        torch.manual_seed(0)
        msr = MultiScaleRetention(16, num_heads=4).double()
        x = torch.randn(2, 8, 16, dtype=torch.float64)
        ref0 = msr(x[:1], mode="parallel")[0]
        ref1 = msr(x[1:, :5], mode="parallel")[0]
        s0, p0 = msr.init_state(1)
        for t in range(3):
            _, (s0, p0) = msr.step(x[:1, t], (s0, p0))
        s1, p1 = msr.init_state(1)
        state = (torch.cat([s0, s1]), torch.cat([p0, p1]))
        assert state[1].tolist() == [3, 0]
        outs = []
        for t in range(5):
            x_t = torch.stack([x[0, 3 + t], x[1, t]])
            y, state = msr.step(x_t, state)
            outs.append(y)
        out = torch.stack(outs, 1)
        assert torch.allclose(out[0], ref0[3:], atol=TOL)
        assert torch.allclose(out[1], ref1, atol=TOL)

    def test_rotation_is_relative(self):
        # q_n . k_m after rotation depends only on n - m: shifting the whole sequence leaves scores unchanged.
        torch.manual_seed(0)
        msr = MultiScaleRetention(8, num_heads=2).double()
        x = torch.randn(1, 5, 8, dtype=torch.float64)
        q0, k0, _ = msr._project(x, offset=0)
        q1, k1, _ = msr._project(x, offset=9)
        assert torch.allclose(q0 @ k0.transpose(-1, -2), q1 @ k1.transpose(-1, -2), atol=1e-10)

    def test_invalid_sizes_raise(self):
        with pytest.raises(ConfigurationError):
            MultiScaleRetention(10, num_heads=4)
        with pytest.raises(ConfigurationError):
            MultiScaleRetention(12, num_heads=4)  # odd head dim with rotary

    def test_block_shape(self):
        assert RetNetBlock(16, num_heads=2)(torch.randn(2, 5, 16)).shape == (2, 5, 16)


class TestRetNetModel:
    def test_parallel_recurrent_chunkwise_model_float64(self):
        torch.manual_seed(0)
        model = RetNet(5, 16, 2, 3, num_heads=4, chunk_size=4).double().eval()
        x = torch.randn(2, 13, 5, dtype=torch.float64)
        outs = {}
        for mode in ("parallel", "recurrent", "chunkwise"):
            for layer in model.layers:
                layer.mixer.mode = mode
            outs[mode] = model(x, return_sequence=True)
        state = model.init_state(2)
        steps = []
        for t in range(13):
            y, state = model.step(x[:, t], state)
            steps.append(y)
        outs["step"] = torch.stack(steps, 1)
        for mode, out in outs.items():
            assert torch.allclose(out, outs["parallel"], atol=TOL), mode

    def test_registry_and_shapes(self):
        cls = get_model("retnet")
        assert cls is RetNet
        model = cls(input_dim=4, hidden_dim=8, n_layers=2, output_dim=3, num_heads=2)
        x = torch.randn(2, 7, 4)
        assert model(x).shape == (2, 3)
        assert model(x, return_sequence=True).shape == (2, 7, 3)
        assert model(x, return_embedding=True, return_sequence=True).shape == (2, 7, 8)
        cfg = RetNetConfig(4, 8, 1, 3, num_heads=2, mode="chunkwise", chunk_size=3)
        assert RetNet.from_config(cfg)(x).shape == (2, 3)

    def test_seeded_determinism(self):
        x = torch.randn(2, 6, 4)
        outs = []
        for _ in range(2):
            torch.manual_seed(3)
            outs.append(RetNet(4, 8, 1, 2, num_heads=2)(x))
        assert torch.equal(outs[0], outs[1])

    def test_fits_delayed_copy(self):
        torch.manual_seed(0)
        first, last = _fit_delayed_copy(RetNet(6, 32, 2, 6), vocab=6)
        assert last < first / 5, (first, last)
