"""Tests of the model-agnostic NCO layer (src.models.nco): policy bases, decoding strategies, building blocks."""

from __future__ import annotations

import itertools
import pickle
from collections.abc import Iterator
from typing import cast

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.exceptions import EnvironmentError as DecodeError
from src.models.nco import load_all, loaded_subpackages
from src.models.nco.common import (
    DECODING_STRATEGY_REGISTRY,
    STRATEGIES,
    CriticNetwork,
    TimeTrackingPolicy,
    batchify,
    check_policy_output,
    create_critic_from_actor,
    get_decoding_strategy,
    register_decoding_strategy,
    unbatchify,
)
from src.models.nco.subnets.embeddings import (
    INIT_EMBEDDING_REGISTRY,
    get_context_embedding,
    get_edge_embedding,
    get_init_embedding,
    get_state_embedding,
)
from src.models.nco.subnets.embeddings.registry import register_embedding
from src.models.nco.subnets.modules import (
    ActivationFunction,
    FeedForward,
    GatedGraphConvolution,
    GraphConvolution,
    MPNNEncoder,
    MultiHeadAttention,
    MultiHeadCrossAttention,
    Normalization,
    get_connection_module,
)
from tensordict import TensorDict

from .tiny_models import EMBED_DIM, tiny_heatmap_policy, tiny_policy

ENV_NAMES = ["tsp", "cvrp", "op", "pctsp", "pdp", "spctsp"]
NUM_LOC = 6
BATCH = 4


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread (oversubscription makes them >10x slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _setup(name: str, seed: int = 0) -> tuple[object, TensorDict]:
    env = get_env(name, num_loc=NUM_LOC, seed=seed)
    td = env.reset(env.generator(batch_size=[BATCH]))
    return env, td


def _instances(td: TensorDict, rows: int) -> TensorDict:
    """Reset states of ``rows`` decoded rows: the instance rows repeated in ``repeat_interleave`` order."""
    return cast(TensorDict, batchify(td, rows // td.batch_size[0]))


class TestPackage:
    def test_load_all_imports_every_subpackage(self) -> None:
        assert load_all() == {}
        assert {"common", "subnets"} <= set(loaded_subpackages())

    def test_embedding_registries_cover_the_four_problems(self) -> None:
        for name in ENV_NAMES:
            _env, td = _setup(name)
            h = get_init_embedding(name, EMBED_DIM)(td)
            assert h.shape == (BATCH, NUM_LOC + 1, EMBED_DIM)
            ctx = get_context_embedding(name, EMBED_DIM)(h, td)
            assert ctx.shape == (BATCH, 1, EMBED_DIM)
            assert torch.isfinite(ctx).all()
            get_state_embedding(name, EMBED_DIM)
            get_edge_embedding(name, EMBED_DIM)
        with pytest.raises(ConfigurationError):
            get_init_embedding("no_such_problem", EMBED_DIM)


class TestBatchify:
    def test_repeat_interleave_layout_round_trips(self) -> None:
        _env, td = _setup("cvrp")
        rep = batchify(td, 3)
        assert rep.batch_size[0] == BATCH * 3
        locs = cast(torch.Tensor, rep["locs"]).view(BATCH, 3, NUM_LOC + 1, 2)
        for s in range(3):
            assert torch.equal(locs[:, s], td["locs"])
        assert torch.equal(unbatchify(rep, 3)["locs"], td["locs"])
        assert torch.equal(unbatchify(torch.arange(6), 3), torch.tensor([[0, 1, 2], [3, 4, 5]]))

    def test_start_nodes_follow_the_same_layout(self) -> None:
        env, td = _setup("tsp")
        starts = env.select_start_nodes(td, NUM_LOC).view(BATCH, NUM_LOC)
        for row in starts:
            assert sorted(row.tolist()) == list(range(1, NUM_LOC + 1))


@pytest.mark.parametrize("name", ENV_NAMES)
class TestAutoregressiveDecoding:
    @pytest.mark.parametrize("strategy", ["greedy", "sampling", "multistart_greedy", "multistart_sampling"])
    def test_strategies_produce_valid_solutions(self, name: str, strategy: str) -> None:
        env, td = _setup(name)
        policy = tiny_policy(name)
        out = policy(td, env, strategy=strategy)
        rows = out["actions"].size(0)
        expected = BATCH * env.get_num_starts(td) if strategy.startswith("multistart") else BATCH
        assert rows == expected
        check_policy_output(out, batch_size=rows)
        assert torch.isfinite(out["log_likelihood"]).all()
        assert torch.isfinite(out["reward"]).all()
        assert bool(env.check_solution(_instances(td, rows), out["actions"]).all())
        final, feasible = env.replay_actions(_instances(td, rows), out["actions"])
        assert bool(feasible.all())
        assert torch.allclose(env.get_reward(final, out["actions"]), out["reward"], atol=1e-5)

    def test_multistart_select_best_keeps_the_best_start(self, name: str) -> None:
        env, td = _setup(name)
        policy = tiny_policy(name)
        full = policy(td, env, strategy="multistart_greedy")
        best = policy(td, env, strategy="multistart_greedy", select_best=True)
        check_policy_output(best, batch_size=BATCH)
        assert torch.allclose(best["reward"], full["reward"].view(BATCH, -1).max(dim=1).values)
        assert bool(env.check_solution(td, best["actions"]).all())

    def test_multistart_forces_distinct_first_nodes(self, name: str) -> None:
        env, td = _setup(name)
        out = tiny_policy(name)(td, env, strategy="multistart_sampling")
        first = out["actions"][:, 0].view(BATCH, -1)
        assert torch.equal(first.reshape(-1), env.select_start_nodes(td, first.size(1)))

    def test_beam_search_returns_valid_best_beam(self, name: str) -> None:
        env, td = _setup(name)
        policy = tiny_policy(name)
        out = policy(td, env, strategy="beam_search", beam_width=3)
        check_policy_output(out, batch_size=BATCH)
        assert out["beam_actions"].shape[:2] == (BATCH, 3)
        beams = out["beam_actions"].reshape(BATCH * 3, -1)
        assert bool(env.check_solution(batchify(td, 3), beams).all())
        assert torch.allclose(out["reward"], out["beam_reward"].max(dim=1).values)
        greedy = policy(td, env, strategy="greedy")
        single = policy(td, env, strategy="beam_search", beam_width=1)
        # A beam of width 1 keeps the most probable action at every step: exactly the greedy decode.
        assert torch.equal(single["actions"], greedy["actions"])
        assert torch.allclose(single["reward"], greedy["reward"])
        assert torch.allclose(single["log_likelihood"], greedy["log_likelihood"], atol=1e-5)

    def test_teacher_forcing_reproduces_the_log_likelihood(self, name: str) -> None:
        env, td = _setup(name)
        policy = tiny_policy(name)
        sampled = policy(td, env, strategy="sampling")
        forced = policy(td, env, actions=sampled["actions"])
        assert torch.equal(forced["actions"], sampled["actions"])
        assert torch.allclose(forced["log_likelihood"], sampled["log_likelihood"], atol=1e-5)
        assert torch.allclose(forced["reward"], sampled["reward"])
        forced["log_likelihood"].sum().backward()
        grads = [p.grad for p in policy.encoder.parameters() if p.grad is not None]
        assert grads and any(bool(g.abs().sum() > 0) for g in grads)

    def test_input_state_is_not_modified(self, name: str) -> None:
        env, td = _setup(name)
        before = td.clone()
        tiny_policy(name)(td, env, strategy="sampling")
        assert (td == before).all()


class TestDeterminismAndContract:
    def test_seeded_sampling_is_reproducible(self) -> None:
        env, td = _setup("cvrp")
        a = tiny_policy("cvrp", seed=3)(td, env, strategy="sampling")
        b = tiny_policy("cvrp", seed=3)(td, env, strategy="sampling")
        assert torch.equal(a["actions"], b["actions"])
        assert torch.equal(a["log_likelihood"], b["log_likelihood"])
        policy = tiny_policy("cvrp", seed=3)
        first = policy(td, env, strategy="sampling")["actions"]
        policy.manual_seed(3)
        assert torch.equal(policy(td, env, strategy="sampling")["actions"], first)

    def test_greedy_ignores_the_generator(self) -> None:
        env, td = _setup("tsp")
        policy = tiny_policy("tsp")
        a = policy(td, env, strategy="greedy")["actions"]
        policy.manual_seed(123)
        assert torch.equal(policy(td, env, strategy="greedy")["actions"], a)

    def test_policy_pickles_with_its_generator_state(self) -> None:
        env, td = _setup("tsp")
        policy = tiny_policy("tsp")
        clone = pickle.loads(pickle.dumps(policy))
        assert torch.equal(
            policy(td, env, strategy="sampling")["actions"], clone(td, env, strategy="sampling")["actions"]
        )

    def test_contract_rejects_bad_outputs(self) -> None:
        assert set(STRATEGIES) == {"greedy", "sampling"}
        good = {
            "reward": torch.zeros(2),
            "actions": torch.zeros(2, 3, dtype=torch.long),
            "log_likelihood": torch.zeros(2),
        }
        check_policy_output(good, batch_size=2)
        with pytest.raises(ConfigurationError):
            check_policy_output({"reward": torch.zeros(2)}, batch_size=2)
        with pytest.raises(ConfigurationError):
            check_policy_output({**good, "actions": torch.zeros(2, 3)}, batch_size=2)
        with pytest.raises(ConfigurationError):
            check_policy_output({**good, "reward": torch.zeros(3)}, batch_size=2)

    def test_policy_requires_an_env(self) -> None:
        _env, td = _setup("tsp")
        with pytest.raises(ConfigurationError):
            tiny_policy("tsp")(td, None)

    def test_teacher_actions_with_wrong_rows_raise(self) -> None:
        env, td = _setup("tsp")
        with pytest.raises(ConfigurationError):
            tiny_policy("tsp")(td, env, actions=torch.zeros(BATCH + 1, 3, dtype=torch.long))

    def test_teacher_actions_that_end_early_raise(self) -> None:
        env, td = _setup("tsp")
        full = tiny_policy("tsp")(td, env, strategy="greedy")["actions"]
        with pytest.raises(DecodeError):
            tiny_policy("tsp")(td, env, actions=full[:, :2])
        with pytest.raises(DecodeError):
            policy = tiny_heatmap_policy("tsp")
            policy.common_decoding("greedy", td, env, policy.encoder(td), actions=full[:, :2])

    def test_duplicate_registration_warns_and_same_class_does_not(self) -> None:
        greedy_entry = DECODING_STRATEGY_REGISTRY["greedy"]
        init_entry = INIT_EMBEDDING_REGISTRY["tsp"]
        try:
            register_decoding_strategy("greedy")(greedy_entry[0])  # same class: silent
            register_embedding(INIT_EMBEDDING_REGISTRY, "tsp")(init_entry)
            with pytest.warns(RuntimeWarning, match="re-registered"):
                register_decoding_strategy("greedy")(type("OtherGreedy", (greedy_entry[0],), {}))
            with pytest.warns(RuntimeWarning, match="re-registered"):
                register_embedding(INIT_EMBEDDING_REGISTRY, "tsp")(type("OtherInit", (init_entry,), {}))
        finally:
            DECODING_STRATEGY_REGISTRY["greedy"] = greedy_entry
            INIT_EMBEDDING_REGISTRY["tsp"] = init_entry

    def test_time_tracking_wrapper(self) -> None:
        env, td = _setup("tsp")
        wrapped = TimeTrackingPolicy(tiny_policy("tsp"))
        out = wrapped(td, env, strategy="greedy")
        check_policy_output(out, batch_size=BATCH)
        assert wrapped.env_name == "tsp"


class TestDecodingStrategies:
    def test_greedy_picks_the_best_feasible_action(self) -> None:
        logits = torch.tensor([[5.0, 1.0, 3.0], [0.0, 2.0, 1.0]])
        mask = torch.tensor([[False, True, True], [True, True, False]])
        action, log_p, _ = get_decoding_strategy("greedy").step(logits, mask)
        assert action.tolist() == [2, 1]
        assert bool((log_p <= 0).all())

    def test_sampling_never_picks_masked_actions(self) -> None:
        gen = torch.Generator().manual_seed(0)
        strategy = get_decoding_strategy("sampling", generator=gen)
        logits = torch.zeros(64, 5)
        mask = torch.zeros(64, 5, dtype=torch.bool)
        mask[:, [1, 3]] = True
        action, _, entropy = strategy.step(logits, mask)
        assert set(action.tolist()) <= {1, 3}
        assert torch.allclose(entropy, torch.full_like(entropy, float(torch.log(torch.tensor(2.0)))), atol=1e-4)

    def test_unknown_strategy_raises(self) -> None:
        with pytest.raises(ConfigurationError):
            get_decoding_strategy("no_such_strategy")


@pytest.mark.parametrize("name", ENV_NAMES)
def test_non_autoregressive_policy_constructs_valid_solutions(name: str) -> None:
    env, td = _setup(name)
    policy = tiny_heatmap_policy(name)
    for strategy in ("greedy", "sampling"):
        out = policy(td, env, strategy=strategy)
        check_policy_output(out, batch_size=BATCH)
        assert bool(env.check_solution(td, out["actions"]).all())
    out = policy(td, env, strategy="greedy", multistart=True, num_starts=3)
    assert out["actions"].size(0) == BATCH * 3
    assert bool(env.check_solution(batchify(td, 3), out["actions"]).all())


class TestCritic:
    def test_critic_network_values(self) -> None:
        _env, td = _setup("cvrp")
        torch.manual_seed(0)
        critic = CriticNetwork("cvrp", embed_dim=EMBED_DIM, hidden_dim=EMBED_DIM, n_layers=1, n_heads=2)
        value = critic(td)
        assert value.shape == (BATCH, 1)
        value.sum().backward()
        assert all(p.grad is not None for p in critic.parameters() if p.requires_grad)

    def test_critic_from_actor_copies_the_encoder(self) -> None:
        _env, td = _setup("tsp")
        policy = tiny_policy("tsp")
        critic = create_critic_from_actor(policy, embed_dim=EMBED_DIM, hidden_dim=EMBED_DIM)
        assert critic(td).shape == (BATCH, 1)
        for p_actor, p_critic in zip(policy.encoder.parameters(), critic.encoder.parameters(), strict=True):
            assert p_actor is not p_critic
            assert torch.equal(p_actor, p_critic)


class TestModules:
    def test_attention_and_feed_forward_shapes(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(2, 5, 8)
        assert MultiHeadAttention(2, 8, embed_dim=8)(x).shape == (2, 5, 8)
        assert MultiHeadCrossAttention(n_heads=2, embed_dim=8)(x[:, :1], x).shape == (2, 1, 8)
        assert FeedForward(8, 8)(x).shape == (2, 5, 8)
        assert Normalization(8, "layer")(x).shape == (2, 5, 8)
        assert ActivationFunction("relu")(x).min() >= 0

    def test_connections(self) -> None:
        torch.manual_seed(0)
        inner = FeedForward(8, 8)
        skip = get_connection_module(inner, embed_dim=8, connection_type="skip")
        x = torch.randn(2, 5, 8)
        assert torch.allclose(skip(x), x + inner(x))

    def test_graph_layers_on_a_dense_graph(self) -> None:
        torch.manual_seed(0)
        b, n, dim = 2, 5, 8
        h = torch.randn(b, n, dim)
        adjacency = torch.ones(n, n)
        assert GraphConvolution(dim, dim)(h, adjacency).shape == (b, n, dim)
        e = torch.randn(b, n, n, dim)
        h1, e1 = GatedGraphConvolution(dim)(h, e, torch.zeros(b, n, n, dtype=torch.bool))
        assert h1.shape == h.shape and e1.shape == e.shape
        x = torch.randn(n, dim)
        edge_index = torch.tensor(list(itertools.permutations(range(n), 2))).t()
        edge_attr = torch.randn(edge_index.size(1), dim)
        h2, e2 = MPNNEncoder(num_layers=2, node_dim=dim, edge_dim=dim, hidden_dim=dim)(x, edge_index, edge_attr)
        assert h2.shape[0] == n and e2.shape[0] == edge_attr.shape[0]
        assert torch.isfinite(h2).all() and torch.isfinite(e2).all()
