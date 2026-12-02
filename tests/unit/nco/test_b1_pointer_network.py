"""Tests of the Pointer Network policy (src/models/nco/pointer_network)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.envs.routing import RoutingEnvBase, get_env
from src.models.nco import load_all
from src.models.nco.common import batchify, check_policy_output
from src.models.nco.pointer_network import PointerAttention, PointerNetworkPolicy
from src.models.registry import get_model
from src.pipeline.nco import REINFORCE
from tensordict import TensorDictBase

NUM_LOC = 10
BATCH = 4
TINY = {"embed_dim": 16, "hidden_dim": 16}


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread (oversubscription makes them slow)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _setup(env_name: str = "tsp", seed: int = 0) -> tuple[RoutingEnvBase, PointerNetworkPolicy, TensorDictBase]:
    """Seeded env, tiny policy and a batch of instances."""
    torch.manual_seed(seed)
    env = get_env(env_name, num_loc=NUM_LOC, seed=seed)
    return env, PointerNetworkPolicy(env_name, seed=seed, **TINY), env.generator(batch_size=[BATCH])


def test_registry_lookup_after_load_all() -> None:
    assert load_all() == {}
    assert get_model("nco_pointer_network") is PointerNetworkPolicy


def test_upstream_defaults() -> None:
    policy = PointerNetworkPolicy("tsp")
    assert policy.encoder.embedding.shape == (2, 128)
    assert policy.encoder.lstm.hidden_size == 512
    assert policy.decoder.lstm.input_size == 128 and policy.decoder.lstm.hidden_size == 512
    assert policy.decoder.n_glimpses == 1 and policy.decoder.use_tanh and policy.decoder.tanh_exploration == 10.0


# The network sees coordinates only (a TSP model); pdp checks that the env mask still yields valid solutions.
@pytest.mark.parametrize("env_name", ["tsp", "pdp"])
@pytest.mark.parametrize("strategy", ["greedy", "sampling", "multistart_sampling", "beam_search"])
def test_forward_shapes_and_valid_solutions(env_name: str, strategy: str) -> None:
    env, policy, inst = _setup(env_name)
    td = env.reset(inst)
    out = policy(td, env, strategy=strategy)
    rows = BATCH * env.get_num_starts(td) if strategy.startswith("multistart") else BATCH
    check_policy_output(out, batch_size=rows)
    assert torch.isfinite(out["log_likelihood"]).all()
    assert (out["log_likelihood"] <= 1e-5).all()
    reference = batchify(td, rows // BATCH) if rows > BATCH else td
    assert env.check_solution(reference, out["actions"]).all()


def test_gradients_reach_the_encoder() -> None:
    env, policy, inst = _setup()
    out = policy(env.reset(inst), env, strategy="sampling")
    out["log_likelihood"].mean().backward()
    assert policy.encoder.embedding.grad is not None and float(policy.encoder.embedding.grad.abs().sum()) > 0
    assert all(p.grad is not None for p in policy.encoder.lstm.parameters())
    assert policy.decoder.decoder_in_0.grad is not None


def test_teacher_forcing_scores_the_sampled_actions() -> None:
    env, policy, inst = _setup()
    td = env.reset(inst)
    sampled = policy(td, env, strategy="sampling")
    forced = policy(td, env, actions=sampled["actions"])
    assert torch.allclose(forced["log_likelihood"], sampled["log_likelihood"], atol=1e-4)


def test_first_step_uses_the_learned_input_then_the_previous_node() -> None:
    env, policy, inst = _setup()
    td = env.reset(inst)
    hidden = policy.encode(td)
    _, _, cache = policy.decoder.pre_decoder_hook(td, env, hidden)
    h0 = cache["h"].clone()
    expected = policy.decoder.lstm(policy.decoder.decoder_in_0.expand(BATCH, -1), (h0, cache["c"]))[0]
    policy.decoder(td, cache)
    assert torch.allclose(cache["h"], expected)


def test_multistart_reads_the_learned_input_and_then_the_start_node() -> None:
    env, policy, inst = _setup()
    td = env.reset(inst)
    starts = env.get_num_starts(td)
    out = policy(td, env, strategy="multistart_sampling")
    first = out["actions"][:, 0]
    assert torch.equal(first, env.select_start_nodes(td, starts).to(first.device))
    # The step-0 logits come from decoder_in_0, and the forced start's log-prob is part of the likelihood.
    out["log_likelihood"].sum().backward()
    grad = policy.decoder.decoder_in_0.grad
    assert grad is not None and grad.abs().sum() > 0
    # Step 1 reads the start node's embedding: replaying step 0 by hand reproduces the LSTM state.
    state = batchify(td, starts)
    hidden = policy.encode(td)
    state, _, cache = policy.decoder.pre_decoder_hook(state, env, hidden, starts)
    policy.decoder(state, cache)
    state["action"] = first
    state = env.step(state)["next"]
    assert torch.equal(state["current_node"].reshape(-1), first)
    h1, c1 = cache["h"].clone(), cache["c"].clone()
    start_emb = cache["embedded"][torch.arange(first.numel()), first]
    expected = policy.decoder.lstm(start_emb, (h1, c1))[0]
    policy.decoder(state, cache)
    assert torch.allclose(cache["h"], expected, atol=1e-6)


def test_pointer_attention_clips_logits() -> None:
    torch.manual_seed(0)
    att = PointerAttention(8, use_tanh=True, C=2.0)
    ref, logits = att(torch.randn(3, 8), torch.randn(3, 5, 8))
    assert ref.shape == (3, 8, 5) and logits.shape == (3, 5)
    assert (logits.abs() <= 2.0).all()


def test_reinforce_training_steps() -> None:
    env, policy, _ = _setup()
    algo = REINFORCE(env, policy, baseline="exponential", optimizer_kwargs={"lr": 1e-3}, seed=0)
    before = [p.detach().clone() for p in policy.parameters()]
    for _ in range(3):
        metrics = algo.train_step(env.generator(batch_size=[BATCH]))
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters(), strict=True))


def test_seeded_determinism() -> None:
    results = []
    for _ in range(2):
        env, policy, inst = _setup(seed=7)
        out = policy(env.reset(inst), env, strategy="sampling")
        algo = REINFORCE(env, policy, baseline="exponential", optimizer_kwargs={"lr": 1e-3}, seed=0)
        losses = [algo.train_step(env.generator(batch_size=[BATCH]))["loss"] for _ in range(2)]
        results.append((out["actions"], out["log_likelihood"].detach(), losses))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])
    assert results[0][2] == results[1][2]
