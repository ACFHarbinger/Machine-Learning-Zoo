"""Tests of MatNet (src.models.nco.matnet) on ATSP, trained with the foundation's REINFORCE."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from src.envs.routing import get_env
from src.models.nco import load_all
from src.models.nco.common.policy_contract import check_policy_output
from src.models.nco.matnet import MatNetDecoder, MatNetEncoder, MatNetPolicy, MixedScoreMHA
from src.models.registry import MODEL_REGISTRY
from src.pipeline.nco import REINFORCE

NUM_LOC = 10
BATCH = 4
TINY: dict[str, Any] = {"embed_dim": 16, "hidden_dim": 32, "num_layers": 2, "n_heads": 4}


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run the tiny models on one intra-op thread (oversubscription makes them much slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _policy(seed: int = 0) -> MatNetPolicy:
    torch.manual_seed(seed)
    return MatNetPolicy(seed=seed, **TINY)


def _batch(seed: int = 0) -> tuple[Any, Any]:
    env = get_env("atsp", num_loc=NUM_LOC, seed=seed)
    return env, env.reset(env.generator(batch_size=[BATCH]))


class TestRegistry:
    def test_lookup_after_load_all(self) -> None:
        assert load_all() == {}
        assert MODEL_REGISTRY.get("nco_matnet") is MatNetPolicy


class TestModules:
    def test_mixed_score_attention_shapes_and_matrix_sensitivity(self) -> None:
        torch.manual_seed(0)
        mha = MixedScoreMHA(n_heads=4, embed_dim=16)
        rows, cols, matrix = torch.randn(2, 5, 16), torch.randn(2, 7, 16), torch.rand(2, 5, 7)
        out_rows, out_cols = mha(rows, cols, matrix)
        assert out_rows.shape == (2, 5, 16) and out_cols.shape == (2, 7, 16)
        other_rows, _ = mha(rows, cols, matrix * 3.0)
        assert not torch.allclose(out_rows, other_rows)

    def test_mask_blocks_entries(self) -> None:
        torch.manual_seed(0)
        mha = MixedScoreMHA(n_heads=2, embed_dim=8)
        rows, cols, matrix = torch.randn(1, 3, 8), torch.randn(1, 3, 8), torch.rand(1, 3, 3)
        mask = torch.zeros(1, 3, 3, dtype=torch.bool)
        mask[..., 2] = True
        masked, _ = mha(rows, cols, matrix, mask)
        changed_cols = cols.clone()
        changed_cols[:, 2] += 10.0
        masked_changed, _ = mha(rows, changed_cols, matrix, mask)
        assert torch.allclose(masked, masked_changed, atol=1e-5)  # rows never read the blocked column

    def test_encoder_distinguishes_a_matrix_from_its_transpose(self) -> None:
        _env, td = _batch()
        torch.manual_seed(0)
        enc = MatNetEncoder(num_layers=2, embed_dim=16, n_heads=4, feed_forward_hidden=32)
        rows, cols = enc(td)
        assert rows.shape == (BATCH, NUM_LOC, 16) and cols.shape == (BATCH, NUM_LOC, 16)
        flipped = td.clone()
        flipped["cost_matrix"] = td["cost_matrix"].transpose(-1, -2)
        rows_t, _ = enc(flipped)
        assert not torch.allclose(rows, rows_t)

    def test_decoder_masks_visited_nodes(self) -> None:
        env, td = _batch()
        torch.manual_seed(0)
        enc = MatNetEncoder(num_layers=1, embed_dim=16, n_heads=4, feed_forward_hidden=32)
        dec = MatNetDecoder(embed_dim=16, n_heads=4)
        state, _, cache = dec.pre_decoder_hook(td, env, enc(td), num_starts=1)
        logits, mask = dec(state, cache)
        assert logits.shape == (BATCH, NUM_LOC)
        assert torch.equal(mask, td["action_mask"])
        assert torch.all(torch.isneginf(logits[:, 0]))
        assert torch.all(torch.isfinite(logits[:, 1:])) and float(logits[:, 1:].detach().abs().max()) <= 10.0


@pytest.mark.parametrize("strategy", ["greedy", "sampling", "multistart_greedy", "multistart_sampling"])
def test_forward_contract_and_feasibility(strategy: str) -> None:
    env, td = _batch()
    policy = _policy()
    out = policy(td, env, strategy=strategy)
    rows = BATCH * (NUM_LOC - 1) if strategy.startswith("multistart") else BATCH
    check_policy_output(out, batch_size=rows)
    assert out["actions"].shape == (rows, NUM_LOC - 1)
    assert torch.all(torch.isfinite(out["log_likelihood"])) and torch.all(out["log_likelihood"] <= 0)
    instances = td.repeat_interleave(rows // BATCH, dim=0) if rows > BATCH else td
    assert torch.all(env.check_solution(instances, out["actions"]))
    assert torch.allclose(out["reward"], -env.evaluate(instances, out["actions"])["cost"], atol=1e-5)


def test_beam_search_and_teacher_forcing() -> None:
    env, td = _batch()
    policy = _policy().eval()
    beam = policy(td, env, strategy="beam_search", beam_width=3)
    assert beam["beam_actions"].shape[:2] == (BATCH, 3)
    assert torch.all(env.check_solution(td, beam["actions"]))
    sampled = policy(td, env, strategy="sampling")
    forced = policy(td, env, strategy="greedy", actions=sampled["actions"])
    assert torch.equal(forced["actions"], sampled["actions"])
    assert torch.allclose(forced["log_likelihood"], sampled["log_likelihood"], atol=1e-4)


def test_gradients_reach_the_encoder() -> None:
    env, td = _batch()
    policy = _policy()
    out = policy(td, env, strategy="sampling")
    (-out["log_likelihood"].mean()).backward()
    enc = policy.encoder
    assert isinstance(enc, MatNetEncoder)
    for name, param in [
        ("row stats", enc.init_embedding.row_stats_proj.weight),
        ("col stats", enc.init_embedding.col_stats_proj.weight),
        ("matrix weight", enc.layers[0].mha.W_mat),
    ]:
        assert param.grad is not None and float(param.grad.abs().sum()) > 0, name


def test_seeded_determinism() -> None:
    env, td = _batch()
    a, b = _policy(seed=1), _policy(seed=1)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(pa, pb)
    out_a, out_b = a(td, env, strategy="sampling"), b(td, env, strategy="sampling")
    assert torch.equal(out_a["actions"], out_b["actions"])
    assert torch.allclose(out_a["log_likelihood"], out_b["log_likelihood"])


@pytest.mark.parametrize("baseline", ["pomo", "exponential"])
def test_reinforce_training_steps(baseline: str) -> None:
    env = get_env("atsp", num_loc=NUM_LOC, seed=0)
    policy = _policy()
    algo = REINFORCE(env, policy, baseline=baseline, optimizer_kwargs={"lr": 1e-3}, seed=0)
    before = [p.detach().clone() for p in policy.parameters()]
    for _ in range(3):
        metrics = algo.train_step(env.generator(batch_size=[BATCH]))
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values()), metrics
    assert any(not torch.equal(x, y) for x, y in zip(before, policy.parameters(), strict=True))
    val = algo.validate(env.generator(batch_size=[BATCH]))
    assert bool(val["valid"].all())
