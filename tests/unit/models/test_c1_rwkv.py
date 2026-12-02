"""Tests for RWKV-4 (arXiv:2305.13048): WKV forms, parallel vs recurrent model, registry, toy fit."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from src.exceptions import ConfigurationError
from src.models.recurrent import RWKV, RWKVBlock, RWKVChannelMix, RWKVTimeMix
from src.models.recurrent.rwkv import RWKVConfig, wkv_parallel, wkv_scan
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


def _wkv_bruteforce(w: torch.Tensor, u: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Paper Eq. for wkv_t evaluated literally with explicit exponentials (float64, small values)."""
    _, length, _ = k.shape
    outs = []
    for t in range(length):
        num = torch.exp(u + k[:, t]) * v[:, t]
        den = torch.exp(u + k[:, t])
        for i in range(t):
            weight = torch.exp(-(t - 1 - i) * w + k[:, i])
            num = num + weight * v[:, i]
            den = den + weight
        outs.append(num / den)
    return torch.stack(outs, dim=1)


class TestWKV:
    def test_parallel_and_scan_match_literal_formula(self):
        torch.manual_seed(0)
        w = torch.rand(6, dtype=torch.float64) + 0.1
        u = torch.randn(6, dtype=torch.float64)
        k = torch.randn(2, 9, 6, dtype=torch.float64)
        v = torch.randn(2, 9, 6, dtype=torch.float64)
        ref = _wkv_bruteforce(w, u, k, v)
        assert torch.allclose(wkv_parallel(w, u, k, v), ref, atol=TOL)
        assert torch.allclose(wkv_scan(w, u, k, v)[0], ref, atol=TOL)

    def test_scan_is_stable_for_large_keys(self):
        torch.manual_seed(0)
        w = torch.full((4,), 0.5, dtype=torch.float64)
        u = torch.zeros(4, dtype=torch.float64)
        k = 500 * torch.randn(1, 20, 4, dtype=torch.float64)  # exp(k) overflows without the running max
        v = torch.randn(1, 20, 4, dtype=torch.float64)
        out, _ = wkv_scan(w, u, k, v)
        assert torch.isfinite(out).all()
        assert torch.allclose(out, wkv_parallel(w, u, k, v), atol=TOL)

    def test_scan_state_carries_over_chunks(self):
        torch.manual_seed(1)
        w, u = torch.rand(3, dtype=torch.float64), torch.randn(3, dtype=torch.float64)
        k, v = torch.randn(2, 10, 3, dtype=torch.float64), torch.randn(2, 10, 3, dtype=torch.float64)
        full, _ = wkv_scan(w, u, k, v)
        first, state = wkv_scan(w, u, k[:, :4], v[:, :4])
        second, _ = wkv_scan(w, u, k[:, 4:], v[:, 4:], state)
        assert torch.allclose(torch.cat([first, second], 1), full, atol=1e-12)


class TestRWKVBlocks:
    def test_time_mix_parallel_scan_step_agree(self):
        torch.manual_seed(0)
        mix = RWKVTimeMix(8, layer_id=1, n_layers=3).double()
        x = torch.randn(2, 11, 8, dtype=torch.float64)
        par = mix(x, mode="parallel")
        assert torch.allclose(mix(x, mode="scan"), par, atol=TOL)
        state = mix.init_state(2)
        steps = []
        for t in range(11):
            y, state = mix.step(x[:, t], state)
            steps.append(y)
        assert torch.allclose(torch.stack(steps, 1), par, atol=TOL)

    def test_channel_mix_is_causal(self):
        torch.manual_seed(0)
        cm = RWKVChannelMix(8)
        x = torch.randn(1, 6, 8)
        x2 = x.clone()
        x2[:, 4:] += 1.0
        assert torch.allclose(cm(x)[:, :4], cm(x2)[:, :4])
        assert not torch.allclose(cm(x)[:, 4], cm(x2)[:, 4])

    def test_block_shape(self):
        assert RWKVBlock(16, ffn_mult=2)(torch.randn(3, 5, 16)).shape == (3, 5, 16)

    def test_bad_mode_raises(self):
        with pytest.raises(ConfigurationError):
            RWKVTimeMix(8, mode="bogus")


class TestRWKVModel:
    def test_parallel_matches_recurrent_float64(self):
        torch.manual_seed(0)
        model = RWKV(5, 16, 2, 3, mode="parallel").double().eval()
        x = torch.randn(2, 13, 5, dtype=torch.float64)
        par = model(x, return_sequence=True)
        state = model.init_state(2)
        rec = []
        for t in range(13):
            y, state = model.step(x[:, t], state)
            rec.append(y)
        assert torch.allclose(torch.stack(rec, 1), par, atol=TOL)
        for layer in model.layers:
            layer.mixer.mode = "scan"
        assert torch.allclose(model(x, return_sequence=True), par, atol=TOL)

    def test_registry_and_shapes(self):
        cls = get_model("rwkv")
        assert cls is RWKV
        model = cls(input_dim=4, hidden_dim=8, n_layers=2, output_dim=3)
        x = torch.randn(2, 7, 4)
        assert model(x).shape == (2, 3)
        assert model(x, return_sequence=True).shape == (2, 7, 3)
        assert model(x, return_embedding=True).shape == (2, 8)
        assert RWKV.from_config(RWKVConfig(4, 8, 1, 3, output_type="embedding"))(x).shape == (2, 8)

    def test_seeded_determinism(self):
        x = torch.randn(2, 6, 4)
        outs = []
        for _ in range(2):
            torch.manual_seed(7)
            outs.append(RWKV(4, 8, 1, 2)(x))
        assert torch.equal(outs[0], outs[1])

    def test_fits_delayed_copy(self):
        torch.manual_seed(0)
        first, last = _fit_delayed_copy(RWKV(6, 32, 2, 6), vocab=6)
        assert last < first / 5, (first, last)
