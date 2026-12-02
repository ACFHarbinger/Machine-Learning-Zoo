"""Tests of PolyNet (src.models.nco.polynet) and its training algorithm (src.pipeline.nco.polynet)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.models.nco import load_all
from src.models.nco.common.policy_contract import check_policy_output
from src.models.nco.polynet import PolyNetAttention, PolyNetPolicy
from src.models.registry import MODEL_REGISTRY
from src.pipeline.nco import get_algorithm
from src.pipeline.nco.polynet import PolyNet

NUM_LOC = 10
BATCH = 4
K = 4
ENV_NAMES = ["tsp", "cvrp", "op", "pctsp"]


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run the tiny models on one intra-op thread (oversubscription makes them much slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _policy(env_name: str, seed: int = 0, k: int = K, **kwargs: Any) -> PolyNetPolicy:
    torch.manual_seed(seed)
    return PolyNetPolicy(
        k=k,
        env_name=env_name,
        embed_dim=16,
        num_heads=4,
        num_encoder_layers=2,
        feedforward_hidden=32,
        poly_layer_dim=16,
        seed=seed,
        **kwargs,
    )


def _batch(env_name: str, seed: int = 0) -> tuple[Any, Any]:
    env = get_env(env_name, num_loc=NUM_LOC, seed=seed)
    return env, env.reset(env.generator(batch_size=[BATCH]))


class TestRegistry:
    def test_lookup_after_load_all(self) -> None:
        assert load_all() == {}
        assert MODEL_REGISTRY.get("nco_polynet") is PolyNetPolicy
        env, _ = _batch("tsp")
        assert isinstance(get_algorithm("polynet", env=env, policy=_policy("tsp")), PolyNet)


class TestAttention:
    @pytest.mark.parametrize(("k", "bits"), [(1, 1), (2, 1), (4, 2), (5, 3), (128, 7)])
    def test_binary_vectors(self, k: int, bits: int) -> None:
        attn = PolyNetAttention(k=k, embed_dim=8, num_heads=2, poly_layer_dim=4)
        assert attn.binary_vectors.shape == (k, bits)
        assert len({tuple(v.tolist()) for v in attn.binary_vectors}) == k
        assert torch.equal(attn.strategy_vectors(torch.tensor([k])), attn.binary_vectors[:1])

    def test_strategy_changes_the_logits_and_mask_hides_nodes(self) -> None:
        torch.manual_seed(0)
        attn = PolyNetAttention(k=4, embed_dim=8, num_heads=2, poly_layer_dim=8)
        q, key, val, lk = torch.randn(1, 1, 8), torch.randn(1, 5, 8), torch.randn(1, 5, 8), torch.randn(1, 5, 1, 8)
        mask = torch.tensor([[True, True, False, True, True]])
        logits = [attn(q, key, val, lk, mask, strategy_index=torch.tensor([s])) for s in range(4)]
        assert logits[0].shape == (1, 5)
        assert not torch.allclose(logits[0], logits[1]) and not torch.allclose(logits[1], logits[3])
        changed = val.clone()
        changed[:, 2] += 100.0
        assert torch.allclose(logits[1], attn(q, key, changed, lk, mask, strategy_index=torch.tensor([1])))

    def test_invalid_configuration(self) -> None:
        with pytest.raises(ConfigurationError):
            PolyNetAttention(k=0, embed_dim=8)
        with pytest.raises(ConfigurationError):
            PolyNetAttention(k=2, embed_dim=10, num_heads=4)


@pytest.mark.parametrize("env_name", ENV_NAMES)
class TestPolicy:
    @pytest.mark.parametrize(
        ("strategy", "num_starts"), [("sampling", K), ("greedy", K), ("multistart_sampling", 3), ("greedy", 1)]
    )
    def test_forward_contract_and_feasibility(self, env_name: str, strategy: str, num_starts: int) -> None:
        env, td = _batch(env_name)
        out = _policy(env_name)(td, env, strategy=strategy, num_starts=num_starts)
        check_policy_output(out, batch_size=BATCH * num_starts)
        assert torch.all(torch.isfinite(out["log_likelihood"])) and torch.all(out["log_likelihood"] <= 0)
        instances = td.repeat_interleave(num_starts, dim=0) if num_starts > 1 else td
        assert torch.all(env.check_solution(instances, out["actions"]))

    def test_gradients_reach_the_encoder_and_the_strategy_layers(self, env_name: str) -> None:
        env, td = _batch(env_name)
        policy = _policy(env_name)
        out = policy(td, env, strategy="sampling", num_starts=K)
        (-out["log_likelihood"].mean()).backward()
        params = {
            "init embedding": next(policy.encoder.init_embedding.parameters()),
            "attention encoder": next(policy.encoder.encoder.parameters()),
            "strategy layer": policy.decoder.pointer.poly_layer_1.weight,
        }
        for name, param in params.items():
            assert param.grad is not None and float(param.grad.abs().sum()) > 0, name


class TestBehaviour:
    def test_rows_are_conditioned_on_their_strategy(self) -> None:
        env, td = _batch("tsp")
        policy = _policy("tsp").eval()
        hidden = policy.encode(td)
        state, _, cache = policy.decoder.pre_decoder_hook(td.repeat_interleave(K, dim=0), env, hidden)
        assert torch.equal(cache.strategy_index, torch.arange(BATCH * K) % K)
        logits, _ = policy.decoder(state, cache)
        per_instance = logits.detach().view(BATCH, K, -1)
        assert not torch.allclose(per_instance[:, 0], per_instance[:, 1])

    def test_free_solutions_are_not_start_forced(self) -> None:
        env, td = _batch("cvrp")
        policy = _policy("cvrp").eval()
        out = policy(td, env, strategy="greedy", num_starts=K)
        forced = env.select_start_nodes(td, K)
        assert not torch.equal(out["actions"][:, 0], forced)

    def test_select_best_and_teacher_forcing(self) -> None:
        env, td = _batch("op")
        policy = _policy("op").eval()
        every = policy(td, env, strategy="sampling", num_starts=K)
        policy.manual_seed(0)
        best = policy(td, env, strategy="sampling", num_starts=K, select_best=True)
        check_policy_output(best, batch_size=BATCH)
        policy.manual_seed(0)
        again = policy(td, env, strategy="sampling", num_starts=K)
        assert torch.allclose(best["reward"], again["reward"].view(BATCH, K).max(dim=1).values)
        forced = policy(td, env, strategy="greedy", num_starts=K, actions=every["actions"])
        assert torch.equal(forced["actions"], every["actions"])
        assert torch.allclose(forced["log_likelihood"], every["log_likelihood"], atol=1e-4)

    def test_encoder_runs_once_per_instance(self) -> None:
        env, td = _batch("tsp")
        policy = _policy("tsp")
        seen: list[int] = []
        handle = policy.encoder.register_forward_pre_hook(lambda _m, args: seen.append(args[0].batch_size[0]))
        policy(td, env, strategy="sampling", num_starts=K)
        handle.remove()
        assert seen == [BATCH]

    def test_phase_selects_the_strategy_and_beam_search_raises(self) -> None:
        env, td = _batch("tsp")
        policy = _policy("tsp", val_strategy="greedy").eval()
        a = policy(td, env, phase="val", num_starts=K)
        b = policy(td, env, phase="val", num_starts=K)
        assert torch.equal(a["actions"], b["actions"])
        with pytest.raises(ConfigurationError):
            policy(td, env, strategy="beam_search")

    def test_seeded_determinism(self) -> None:
        env, td = _batch("cvrp")
        a, b = _policy("cvrp", seed=7), _policy("cvrp", seed=7)
        for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
            assert torch.equal(pa, pb)
        torch.manual_seed(1)  # encoder dropout draws from the global RNG in train mode
        out_a = a(td, env, strategy="sampling", num_starts=K)
        torch.manual_seed(1)
        out_b = b(td, env, strategy="sampling", num_starts=K)
        assert torch.equal(out_a["actions"], out_b["actions"])
        assert torch.allclose(out_a["log_likelihood"], out_b["log_likelihood"])


class TestTraining:
    @pytest.mark.parametrize("env_name", ["tsp", "pctsp"])
    def test_training_steps(self, env_name: str) -> None:
        env = get_env(env_name, num_loc=NUM_LOC, seed=0)
        policy = _policy(env_name)
        algo = PolyNet(env, policy, optimizer_kwargs={"lr": 1e-3}, seed=0)
        before = [p.detach().clone() for p in policy.parameters()]
        torch.manual_seed(0)
        for _ in range(3):
            metrics = algo.train_step(env.generator(batch_size=[BATCH]))
            assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values()), metrics
            assert abs(metrics["advantage"]) < 1e-5  # population-mean baseline
        assert any(not torch.equal(x, y) for x, y in zip(before, policy.parameters(), strict=True))
        val = algo.validate(env.generator(batch_size=[BATCH]))
        assert val["reward"].shape == (BATCH,) and bool(val["valid"].all())

    def test_rollout_shapes(self) -> None:
        env, td = _batch("tsp")
        algo = PolyNet(env, _policy("tsp"), val_num_solutions=2)
        train = algo.rollout(td, "train")
        assert train["actions"].size(0) == BATCH * K and train["num_starts"] == K
        val = algo.rollout(td, "val")
        assert val["actions"].size(0) == BATCH and val["num_starts"] == 1

    def test_needs_several_solutions(self) -> None:
        env, _ = _batch("tsp")
        with pytest.raises(ConfigurationError):
            PolyNet(env, _policy("tsp", k=1))
