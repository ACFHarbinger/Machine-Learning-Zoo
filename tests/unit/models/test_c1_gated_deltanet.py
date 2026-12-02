"""Tests for Gated DeltaNet (arXiv:2412.06464) and the elu+1 linear-attention baseline (arXiv:2006.16236)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from src.exceptions import ConfigurationError
from src.models.recurrent import GatedDeltaNet, GatedDeltaNetBlock, GatedDeltaNetLayer
from src.models.recurrent.gated_deltanet import (
    CausalLinearAttention,
    GatedDeltaNetConfig,
    LinearAttentionBlock,
    causal_linear_attention_cumsum,
    causal_linear_attention_quadratic,
    gated_delta_rule_chunkwise,
    gated_delta_rule_recurrent,
)
from src.models.recurrent.seqmix_common import MixerSequenceModel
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


def _rule_inputs(seed: int = 0, length: int = 13) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(seed)
    q = F.normalize(torch.randn(2, 3, length, 4, dtype=torch.float64), dim=-1)
    k = F.normalize(torch.randn(2, 3, length, 4, dtype=torch.float64), dim=-1)
    v = torch.randn(2, 3, length, 5, dtype=torch.float64)
    log_alpha = -torch.rand(2, 3, length, dtype=torch.float64)
    beta = torch.rand(2, 3, length, dtype=torch.float64)
    return q, k, v, log_alpha, beta


class TestGatedDeltaRule:
    def test_recurrence_matches_explicit_matrix_form(self):
        # Paper orientation: S_t (d_v, d_k) = a_t S_{t-1} (I - b_t k_t k_t^T) + b_t v_t k_t^T, o_t = S_t q_t.
        q, k, v, log_alpha, beta = _rule_inputs()
        out, final = gated_delta_rule_recurrent(q, k, v, log_alpha, beta)
        eye = torch.eye(4, dtype=torch.float64)
        for b in range(2):
            for h in range(3):
                s = torch.zeros(5, 4, dtype=torch.float64)
                for t in range(q.shape[2]):
                    a_t, b_t = log_alpha[b, h, t].exp(), beta[b, h, t]
                    k_t, v_t = k[b, h, t], v[b, h, t]
                    s = a_t * s @ (eye - b_t * torch.outer(k_t, k_t)) + b_t * torch.outer(v_t, k_t)
                    assert torch.allclose(out[b, h, t], s @ q[b, h, t], atol=TOL)
                assert torch.allclose(final[b, h], s.T, atol=TOL)

    def test_alpha_one_beta_one_overwrites_value(self):
        # Pure delta rule with beta = 1 replaces the value bound to a unit key.
        k = torch.zeros(1, 1, 2, 3, dtype=torch.float64)
        k[..., 0] = 1.0
        v = torch.tensor([[[[1.0, 2.0], [5.0, -1.0]]]], dtype=torch.float64)
        zeros = torch.zeros(1, 1, 2, dtype=torch.float64)
        out, _ = gated_delta_rule_recurrent(k, k, v, zeros, torch.ones_like(zeros))
        assert torch.allclose(out[0, 0, 1], v[0, 0, 1])

    @pytest.mark.parametrize("chunk", [1, 4, 5, 16])
    def test_chunkwise_matches_recurrent(self, chunk):
        q, k, v, log_alpha, beta = _rule_inputs(seed=chunk)
        rec, s_rec = gated_delta_rule_recurrent(q, k, v, log_alpha, beta)
        chk, s_chk = gated_delta_rule_chunkwise(q, k, v, log_alpha, beta, chunk)
        assert torch.allclose(chk, rec, atol=TOL)
        assert torch.allclose(s_chk, s_rec, atol=TOL)


class TestLinearAttentionBaseline:
    def test_cumsum_equals_masked_quadratic(self):
        torch.manual_seed(0)
        q, k, v = (torch.randn(2, 3, 9, 4, dtype=torch.float64) for _ in range(3))
        assert torch.allclose(
            causal_linear_attention_cumsum(q, k, v), causal_linear_attention_quadratic(q, k, v), atol=TOL
        )

    @pytest.mark.parametrize("conv", [0, 3])
    def test_layer_forms_and_step_agree(self, conv):
        torch.manual_seed(0)
        layer = CausalLinearAttention(8, num_heads=2, conv_size=conv).double()
        x = torch.randn(2, 7, 8, dtype=torch.float64)
        ref = layer(x, mode="quadratic")
        assert torch.allclose(layer(x, mode="cumsum"), ref, atol=TOL)
        state = layer.init_state(2)
        steps = []
        for t in range(7):
            y, state = layer.step(x[:, t], state)
            steps.append(y)
        assert torch.allclose(torch.stack(steps, 1), ref, atol=TOL)

    def test_is_causal(self):
        torch.manual_seed(0)
        layer = CausalLinearAttention(8, num_heads=2)
        x = torch.randn(1, 6, 8)
        x2 = x.clone()
        x2[:, 3:] += 1.0
        assert torch.allclose(layer(x)[:, :3], layer(x2)[:, :3])


class TestGatedDeltaNetLayer:
    @pytest.mark.parametrize("conv", [0, 4])
    def test_forms_and_step_agree_float64(self, conv):
        torch.manual_seed(0)
        layer = GatedDeltaNetLayer(8, num_heads=2, conv_size=conv, chunk_size=3).double()
        x = torch.randn(2, 10, 8, dtype=torch.float64)
        rec = layer(x, mode="recurrent")
        assert torch.allclose(layer(x, mode="chunkwise"), rec, atol=TOL)
        state = layer.init_state(2)
        steps = []
        for t in range(10):
            y, state = layer.step(x[:, t], state)
            steps.append(y)
        assert torch.allclose(torch.stack(steps, 1), rec, atol=TOL)

    def test_gates_in_range(self):
        layer = GatedDeltaNetLayer(8, num_heads=2)
        log_alpha, beta = layer.gates(torch.randn(3, 5, 8))
        assert (log_alpha <= 0).all() and ((beta > 0) & (beta < 1)).all()

    def test_invalid_sizes_raise(self):
        with pytest.raises(ConfigurationError):
            GatedDeltaNetLayer(10, num_heads=4)


# --- Multi-query associative recall with key overwrites -------------------------------------------------------
# 8 distinct keys, 8 values, 12 (key, value) pairs written as 24 tokens (keys repeat, so later pairs overwrite
# earlier ones), then 8 query keys: total length 32. The target is the most recent value bound to the queried
# key. The delta rule can erase-and-replace a binding; additive linear attention can only accumulate them.
N_KEYS, N_VALS, N_PAIRS, N_QUERIES = 8, 8, 12, 8
VOCAB = N_KEYS + N_VALS
SEQ_LEN = 2 * N_PAIRS + N_QUERIES


def _mqar_batch(n: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    keys = torch.randint(0, N_KEYS, (n, N_PAIRS), generator=g)
    vals = torch.randint(0, N_VALS, (n, N_PAIRS), generator=g)
    q_keys = keys[:, torch.randperm(N_PAIRS, generator=g)[:N_QUERIES]]
    match = keys[:, None, :] == q_keys[:, :, None]  # (n, Q, P)
    last = (match * torch.arange(1, N_PAIRS + 1)).argmax(-1)  # latest write of each queried key
    target = vals.gather(1, last)
    tok = torch.empty(n, SEQ_LEN, dtype=torch.long)
    tok[:, 0 : 2 * N_PAIRS : 2] = keys
    tok[:, 1 : 2 * N_PAIRS : 2] = vals + N_KEYS
    tok[:, 2 * N_PAIRS :] = q_keys
    return F.one_hot(tok, VOCAB).float(), target


def _mqar_accuracy(kind: str, steps: int = 300) -> float:
    torch.manual_seed(0)
    d, heads = 32, 4
    if kind == "deltanet":

        def block(_i: int) -> torch.nn.Module:
            return GatedDeltaNetBlock(d, heads, expand_v=1.0, conv_size=4, ffn_mult=2.0, chunk_size=16)

    else:

        def block(_i: int) -> torch.nn.Module:
            return LinearAttentionBlock(d, heads, conv_size=4, ffn_mult=2.0)

    model = MixerSequenceModel(VOCAB, d, 1, N_VALS, 0.0, "prediction", block, norm="rms")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(123)
    for _ in range(steps):
        x, y = _mqar_batch(32, g)
        logits = model(x, return_sequence=True)[:, 2 * N_PAIRS :]
        loss = F.cross_entropy(logits.reshape(-1, N_VALS), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    x, y = _mqar_batch(512, torch.Generator().manual_seed(999))
    with torch.no_grad():
        pred = model(x, return_sequence=True)[:, 2 * N_PAIRS :].argmax(-1)
    return (pred == y).float().mean().item()


class TestAssociativeRecall:
    def test_deltanet_beats_linear_attention(self):
        # Calibrated (seeds 0-2, 300 steps): DeltaNet 0.94-0.99, linear attention 0.52-0.57; chance is 1/8.
        acc_delta = _mqar_accuracy("deltanet")
        acc_linear = _mqar_accuracy("linear")
        assert acc_delta >= 0.85, acc_delta
        assert acc_delta - acc_linear >= 0.25, (acc_delta, acc_linear)


class TestGatedDeltaNetModel:
    def test_model_modes_and_step_agree_float64(self):
        torch.manual_seed(0)
        model = GatedDeltaNet(5, 16, 2, 3, num_heads=2, chunk_size=4).double().eval()
        x = torch.randn(2, 11, 5, dtype=torch.float64)
        ref = model(x, return_sequence=True)
        for layer in model.layers:
            layer.mixer.mode = "recurrent"
        assert torch.allclose(model(x, return_sequence=True), ref, atol=TOL)
        state = model.init_state(2)
        steps = []
        for t in range(11):
            y, state = model.step(x[:, t], state)
            steps.append(y)
        assert torch.allclose(torch.stack(steps, 1), ref, atol=TOL)

    def test_registry_and_shapes(self):
        assert get_model("gated_deltanet") is GatedDeltaNet
        model = get_model("gated_deltanet")(input_dim=4, hidden_dim=8, n_layers=2, output_dim=3, num_heads=2)
        x = torch.randn(2, 7, 4)
        assert model(x).shape == (2, 3)
        assert model(x, return_sequence=True).shape == (2, 7, 3)
        assert model(x, return_embedding=True).shape == (2, 8)
        cfg = GatedDeltaNetConfig(4, 8, 1, 3, num_heads=2, mode="recurrent")
        assert GatedDeltaNet.from_config(cfg)(x).shape == (2, 3)

    def test_seeded_determinism(self):
        x = torch.randn(2, 6, 4)
        outs = []
        for _ in range(2):
            torch.manual_seed(11)
            outs.append(GatedDeltaNet(4, 8, 1, 2, num_heads=2)(x))
        assert torch.equal(outs[0], outs[1])

    def test_fits_delayed_copy(self):
        torch.manual_seed(0)
        first, last = _fit_delayed_copy(GatedDeltaNet(6, 32, 2, 6), vocab=6)
        assert last < first / 5, (first, last)
