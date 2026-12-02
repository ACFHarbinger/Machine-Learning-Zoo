"""Tests of the Attention Model and Sym-NCO policies (src/models/nco/attention_model)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.envs.routing import RoutingEnvBase, get_env
from src.models.nco import load_all
from src.models.nco.attention_model import AttentionModelPolicy, SymNCOPolicy, one_to_many_logits
from src.models.nco.common import batchify, check_policy_output
from src.models.registry import get_model
from src.pipeline.nco import REINFORCE, get_algorithm
from tensordict import TensorDictBase

NUM_LOC = 10
BATCH = 4
ENVS = ["tsp", "cvrp", "op", "pctsp", "pdp", "spctsp"]
TINY = {"embed_dim": 16, "hidden_dim": 32, "n_encode_layers": 1, "n_heads": 2}


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread (oversubscription makes them slow)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _setup(
    env_name: str, cls: type[AttentionModelPolicy] = AttentionModelPolicy, seed: int = 0
) -> tuple[RoutingEnvBase, AttentionModelPolicy, TensorDictBase]:
    """Seeded env, tiny policy and a batch of instances."""
    torch.manual_seed(seed)
    env = get_env(env_name, num_loc=NUM_LOC, seed=seed)
    policy = cls(env_name, seed=seed, **TINY)
    return env, policy, env.generator(batch_size=[BATCH])


def test_registry_lookup_after_load_all() -> None:
    assert load_all() == {}
    assert get_model("nco_attention_model") is AttentionModelPolicy
    assert get_model("nco_symnco") is SymNCOPolicy


def test_upstream_defaults() -> None:
    policy = AttentionModelPolicy("tsp")
    assert policy.embed_dim == 128 and policy.hidden_dim == 512 and policy.n_heads == 8
    assert len(policy.encoder.layers.layers) == 3
    assert policy.decoder.tanh_clipping == 10.0
    layer = policy.encoder.layers.layers[0]
    assert isinstance(layer.norm1.normalizer, torch.nn.BatchNorm1d)
    assert isinstance(layer.ff.module.sub_layers[1].activation, torch.nn.ReLU)
    assert not layer.ff.module.sub_layers[1].apply_threshold


def test_query_projection_follows_upstream_fallback() -> None:
    # A bare current-node context (tsp, pdp) gets upstream's learned query; state-feature contexts project themselves.
    for name in ("tsp", "pdp"):
        assert isinstance(AttentionModelPolicy(name, **TINY).decoder.project_step_context, torch.nn.Linear)
    for name in ("cvrp", "spctsp"):
        assert isinstance(AttentionModelPolicy(name, **TINY).decoder.project_step_context, torch.nn.Identity)


@pytest.mark.parametrize("env_name", ENVS)
@pytest.mark.parametrize("strategy", ["greedy", "sampling", "multistart_greedy", "beam_search"])
def test_forward_shapes_and_valid_solutions(env_name: str, strategy: str) -> None:
    env, policy, inst = _setup(env_name)
    td = env.reset(inst)
    out = policy(td, env, strategy=strategy)
    rows = BATCH * env.get_num_starts(td) if strategy.startswith("multistart") else BATCH
    check_policy_output(out, batch_size=rows)
    assert out["actions"].dim() == 2 and out["actions"].size(0) == rows
    assert torch.isfinite(out["log_likelihood"]).all()
    assert (out["log_likelihood"] <= 1e-5).all()
    reference = batchify(td, rows // BATCH) if rows > BATCH else td
    assert env.check_solution(reference, out["actions"]).all()


@pytest.mark.parametrize("env_name", ["tsp", "pdp", "spctsp"])
def test_gradients_reach_the_encoder(env_name: str) -> None:
    env, policy, inst = _setup(env_name)
    out = policy(env.reset(inst), env, strategy="sampling")
    out["log_likelihood"].mean().backward()
    for module in (policy.encoder.init_embedding, policy.encoder.layers, policy.decoder.project_node_embeddings):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and any(float(g.abs().sum()) > 0 for g in grads)


def test_teacher_forcing_scores_the_sampled_actions() -> None:
    env, policy, inst = _setup("cvrp")
    policy.eval()
    td = env.reset(inst)
    sampled = policy(td, env, strategy="sampling")
    forced = policy(td, env, actions=sampled["actions"])
    assert torch.allclose(forced["log_likelihood"], sampled["log_likelihood"], atol=1e-4)
    assert torch.equal(forced["actions"], sampled["actions"])


def test_glimpse_logits_mask_blocked_nodes_and_clip() -> None:
    torch.manual_seed(0)
    keys = [torch.randn(2, 2, 5, 4) for _ in range(3)]
    mask = torch.zeros(2, 1, 5, dtype=torch.bool)
    mask[:, :, 1] = True
    logits = one_to_many_logits(torch.randn(2, 1, 8), *keys, mask, n_heads=2, tanh_clipping=3.0)
    assert logits.shape == (2, 1, 5)
    assert torch.isinf(logits[:, :, 1]).all()
    finite = logits[torch.isfinite(logits)]
    assert (finite.abs() <= 3.0).all()


def test_glimpse_logits_average_the_heads_before_clipping() -> None:
    """Hand-computed reference: per-head glimpse, per-head compatibility, mean over heads, then C*tanh."""
    torch.manual_seed(1)
    batch, heads, nodes, key = 2, 4, 5, 3
    query = torch.randn(batch, 1, heads * key) * 3.0
    g_key, g_val, l_key = (torch.randn(batch, heads, nodes, key) * 3.0 for _ in range(3))
    expected_raw = torch.zeros(batch, 1, nodes)
    for h in range(heads):
        q = query[:, :, h * key : (h + 1) * key]  # [B, 1, K]
        attn = torch.softmax(q @ g_key[:, h].transpose(-2, -1) / key**0.5, dim=-1)  # [B, 1, N]
        glimpse = attn @ g_val[:, h]  # [B, 1, K]
        expected_raw += glimpse @ l_key[:, h].transpose(-2, -1) / key**0.5 / heads
    for clip in (0.0, 2.0):
        logits = one_to_many_logits(query, g_key, g_val, l_key, None, n_heads=heads, tanh_clipping=clip)
        expected = torch.tanh(expected_raw) * clip if clip > 0 else expected_raw
        assert torch.allclose(logits, expected, atol=1e-5)
    # The sum over heads would differ by a factor H before the tanh.
    assert not torch.allclose(expected_raw * heads, expected_raw, atol=1e-3)


@pytest.mark.parametrize("env_name", ["tsp", "pdp", "spctsp"])
def test_reinforce_training_steps(env_name: str) -> None:
    env, policy, _ = _setup(env_name)
    algo = REINFORCE(env, policy, baseline="exponential", optimizer_kwargs={"lr": 1e-3}, seed=0)
    before = [p.detach().clone() for p in policy.parameters()]
    for _ in range(3):
        metrics = algo.train_step(env.generator(batch_size=[BATCH]))
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters(), strict=True))


def test_seeded_determinism() -> None:
    results = []
    for _ in range(2):
        env, policy, inst = _setup("cvrp", seed=3)
        td = env.reset(inst)
        out = policy(td, env, strategy="sampling")
        algo = REINFORCE(env, policy, baseline="exponential", optimizer_kwargs={"lr": 1e-3}, seed=0)
        losses = [algo.train_step(env.generator(batch_size=[BATCH]))["loss"] for _ in range(2)]
        results.append((out["actions"], out["log_likelihood"].detach(), losses))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])
    assert results[0][2] == results[1][2]


class TestSymNCOPolicy:
    def test_projection_embeddings(self) -> None:
        env, policy, inst = _setup("tsp", SymNCOPolicy)
        td = env.reset(inst)
        out = policy(td, env, strategy="multistart_sampling", num_starts=3)
        check_policy_output(out, batch_size=BATCH * 3)
        assert out["proj_embeddings"].shape == (BATCH, NUM_LOC + 1, TINY["embed_dim"])
        assert torch.allclose(out["init_embeds"], policy.init_embeddings(td))
        out["proj_embeddings"].sum().backward()
        assert all(p.grad is not None for p in policy.projection_head.parameters())
        assert any(p.grad is not None for p in policy.encoder.init_embedding.parameters())

    def test_without_projection_head(self) -> None:
        env = get_env("tsp", num_loc=NUM_LOC, seed=0)
        policy = SymNCOPolicy("tsp", use_projection_head=False, **TINY)
        out = policy(env.reset(env.generator(batch_size=[BATCH])), env, strategy="greedy")
        assert "proj_embeddings" not in out and not hasattr(policy, "projection_head")

    @pytest.mark.parametrize("env_name", ["tsp", "pdp", "spctsp"])
    def test_symnco_training_steps(self, env_name: str) -> None:
        env, policy, _ = _setup(env_name, SymNCOPolicy)
        algo = get_algorithm("symnco", env=env, policy=policy, num_augment=4, num_starts=3, seed=0)
        for _ in range(2):
            metrics = algo.train_step(env.generator(batch_size=[BATCH]))
            assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
            assert metrics["loss_inv"] != 0.0
