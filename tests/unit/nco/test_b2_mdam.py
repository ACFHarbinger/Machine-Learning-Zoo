"""Tests of MDAM (src.models.nco.mdam) and its training algorithm (src.pipeline.nco.mdam)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.models.nco import load_all
from src.models.nco.common.policy_contract import check_policy_output
from src.models.nco.mdam import MDAMGraphAttentionEncoder, MDAMPolicy, MultiHeadAttentionMDAM
from src.models.registry import MODEL_REGISTRY
from src.pipeline.nco import get_algorithm
from src.pipeline.nco import load_all as load_algorithms
from src.pipeline.nco.mdam import MDAM

NUM_LOC = 10
BATCH = 4
PATHS = 3
ENV_NAMES = ["tsp", "cvrp", "op", "pctsp"]


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run the tiny models on one intra-op thread (oversubscription makes them much slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _policy(env_name: str, seed: int = 0, num_paths: int = PATHS, **kwargs: Any) -> MDAMPolicy:
    torch.manual_seed(seed)
    return MDAMPolicy(
        env_name=env_name,
        embed_dim=16,
        num_heads=4,
        num_paths=num_paths,
        num_encoder_layers=2,
        feed_forward_hidden=32,
        seed=seed,
        **kwargs,
    )


def _batch(env_name: str, seed: int = 0) -> tuple[Any, Any]:
    env = get_env(env_name, num_loc=NUM_LOC, seed=seed)
    return env, env.reset(env.generator(batch_size=[BATCH]))


class TestRegistry:
    def test_lookup_after_load_all(self) -> None:
        assert load_all() == {}
        assert MODEL_REGISTRY.get("nco_mdam") is MDAMPolicy
        assert "mdam" not in load_algorithms()
        env, _ = _batch("tsp")
        algo = get_algorithm("mdam", env=env, policy=_policy("tsp"), baseline="exponential")
        assert isinstance(algo, MDAM)


class TestModules:
    def test_attention_returns_weights_and_values(self) -> None:
        torch.manual_seed(0)
        mha = MultiHeadAttentionMDAM(embed_dim=8, n_heads=2, last_one=True)
        out, attn, values = mha(torch.randn(3, 5, 8))
        assert out.shape == (3, 5, 8) and attn.shape == (2, 3, 5, 5) and values.shape == (2, 3, 5, 8)
        assert torch.allclose(attn.sum(-1), torch.ones(2, 3, 5))

    def test_embedding_glimpse_with_all_nodes_feasible_is_the_encoding(self) -> None:
        _env, td = _batch("tsp")
        enc = _policy("tsp").encoder.eval()
        assert isinstance(enc, MDAMGraphAttentionEncoder)
        h, graph, attn, values, h_old = enc(td)
        h_full, graph_full = enc.change(attn, values, h_old, torch.ones(BATCH, NUM_LOC + 1, dtype=torch.bool))
        assert torch.allclose(h, h_full, atol=1e-5) and torch.allclose(graph, graph_full, atol=1e-5)
        mask = torch.ones(BATCH, NUM_LOC + 1, dtype=torch.bool)
        mask[:, 1:4] = False
        h_part, _ = enc.change(attn, values, h_old, mask)
        assert not torch.allclose(h, h_part)


@pytest.mark.parametrize("env_name", ENV_NAMES)
class TestPolicy:
    def test_every_path_is_a_feasible_solution(self, env_name: str) -> None:
        env, td = _batch(env_name)
        out = _policy(env_name)(td, env, strategy="sampling", num_starts=PATHS)
        check_policy_output(out, batch_size=BATCH * PATHS)
        assert torch.all(torch.isfinite(out["log_likelihood"])) and torch.all(out["log_likelihood"] <= 0)
        assert torch.all(env.check_solution(td.repeat_interleave(PATHS, dim=0), out["actions"]))
        assert out["kl_divergence"].dim() == 0 and float(out["kl_divergence"].detach()) > 0

    def test_default_returns_the_best_path(self, env_name: str) -> None:
        env, td = _batch(env_name)
        policy = _policy(env_name).eval()
        every = policy(td, env, strategy="greedy", num_starts=PATHS)
        best = policy(td, env, strategy="greedy")
        check_policy_output(best, batch_size=BATCH)
        assert torch.allclose(best["reward"], every["reward"].view(BATCH, PATHS).max(dim=1).values)
        assert torch.all(env.check_solution(td, best["actions"]))

    def test_gradients_reach_the_encoder_and_every_path(self, env_name: str) -> None:
        env, td = _batch(env_name)
        policy = _policy(env_name)
        out = policy(td, env, strategy="sampling", num_starts=PATHS)
        (-out["log_likelihood"].mean() - out["kl_divergence"]).backward()
        enc = policy.encoder
        for param in (enc.attention_layer.W_query, next(enc.layers.parameters())):
            assert param.grad is not None and float(param.grad.abs().sum()) > 0
        for p in range(PATHS):
            grad = policy.decoder.path(p).project_node_embeddings.weight.grad
            assert grad is not None and float(grad.abs().sum()) > 0


class TestBehaviour:
    def test_paths_have_distinct_parameters_and_outputs(self) -> None:
        env, td = _batch("tsp")
        policy = _policy("tsp").eval()
        out = policy(td, env, strategy="greedy", num_starts=PATHS)
        actions = out["actions"].view(BATCH, PATHS, -1)
        assert not all(torch.equal(actions[:, 0], actions[:, p]) for p in range(1, PATHS))

    def test_teacher_forcing_reproduces_the_log_likelihood(self) -> None:
        env, td = _batch("cvrp")
        policy = _policy("cvrp").eval()
        sampled = policy(td, env, strategy="sampling", num_starts=PATHS)
        forced = policy(td, env, strategy="greedy", num_starts=PATHS, actions=sampled["actions"])
        assert torch.equal(forced["actions"], sampled["actions"])
        assert torch.allclose(forced["log_likelihood"], sampled["log_likelihood"], atol=1e-4)

    def test_embedding_glimpse_changes_the_distribution(self) -> None:
        env, td = _batch("tsp")
        never = _policy("tsp", eg_step_gap=200).eval()
        often = _policy("tsp", eg_step_gap=2).eval()
        often.load_state_dict(never.state_dict())
        sampled = never(td, env, strategy="sampling", num_starts=PATHS)
        ll_never = never(td, env, strategy="greedy", num_starts=PATHS, actions=sampled["actions"])["log_likelihood"]
        ll_often = often(td, env, strategy="greedy", num_starts=PATHS, actions=sampled["actions"])["log_likelihood"]
        assert not torch.allclose(ll_never, ll_often)

    def test_single_path_has_zero_kl(self) -> None:
        env, td = _batch("tsp")
        out = _policy("tsp", num_paths=1)(td, env, strategy="sampling")
        assert float(out["kl_divergence"].detach()) == 0.0

    def test_encoder_runs_once_per_instance(self) -> None:
        env, td = _batch("tsp")
        policy = _policy("tsp")
        seen: list[int] = []
        handle = policy.encoder.register_forward_pre_hook(lambda _m, args: seen.append(args[0].batch_size[0]))
        policy(td, env, strategy="sampling", num_starts=PATHS)
        handle.remove()
        assert seen == [BATCH]

    @pytest.mark.parametrize(
        ("strategy", "num_starts"), [("multistart_sampling", 1), ("beam_search", 1), ("sampling", 2)]
    )
    def test_unsupported_decoding_raises(self, strategy: str, num_starts: int) -> None:
        env, td = _batch("tsp")
        with pytest.raises(ConfigurationError):
            _policy("tsp")(td, env, strategy=strategy, num_starts=num_starts)

    def test_seeded_determinism(self) -> None:
        env, td = _batch("cvrp")
        a, b = _policy("cvrp", seed=5), _policy("cvrp", seed=5)
        for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
            assert torch.equal(pa, pb)
        out_a = a(td, env, strategy="sampling", num_starts=PATHS)
        out_b = b(td, env, strategy="sampling", num_starts=PATHS)
        assert torch.equal(out_a["actions"], out_b["actions"])
        assert torch.allclose(out_a["log_likelihood"], out_b["log_likelihood"])


class TestTraining:
    @pytest.mark.parametrize("env_name", ["tsp", "cvrp"])
    def test_training_steps_with_the_rollout_baseline(self, env_name: str) -> None:
        env = get_env(env_name, num_loc=NUM_LOC, seed=0)
        policy = _policy(env_name)
        algo = MDAM(env, policy, baseline="rollout", optimizer_kwargs={"lr": 1e-3}, seed=0)
        before = [p.detach().clone() for p in policy.parameters()]
        history = algo.fit(epochs=1, train_size=3 * BATCH, batch_size=BATCH, val_data=env.generator(batch_size=[BATCH]))
        assert len(history) == 1
        assert all(torch.isfinite(torch.tensor(v)) for v in history[0].values()), history
        assert "kl_divergence" in history[0]
        assert any(not torch.equal(x, y) for x, y in zip(before, policy.parameters(), strict=True))

    def test_loss_subtracts_the_weighted_kl(self) -> None:
        env, td = _batch("tsp")
        policy = _policy("tsp")
        algo = MDAM(env, policy, baseline="exponential", kl_weight=0.5)
        out = algo.rollout(td, "train")
        assert out["actions"].size(0) == BATCH * PATHS and out["num_starts"] == PATHS
        loss, metrics = algo.calculate_loss(td, out)
        algo.kl_weight = 0.0
        loss_no_kl, _ = algo.calculate_loss(td, out)
        assert torch.allclose(loss, loss_no_kl - 0.5 * metrics["kl_divergence"], atol=1e-6)

    def test_needs_an_mdam_policy(self) -> None:
        env, _ = _batch("tsp")
        with pytest.raises(ConfigurationError):
            MDAM(env, torch.nn.Linear(2, 2))
