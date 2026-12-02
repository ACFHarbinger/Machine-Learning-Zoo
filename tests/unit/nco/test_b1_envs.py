"""Tests of the PDP and SPCTSP environments (src/envs/routing/pdp.py, spctsp.py) and their embeddings."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.envs.routing import get_env, list_envs, load_all, random_feasible_rollout
from src.envs.routing.pdp import PDPEnv, PDPGenerator
from src.envs.routing.spctsp import SPCTSPEnv
from src.envs.routing.spec import PROBLEMS
from src.models.nco.subnets.embeddings import (
    get_context_embedding,
    get_edge_embedding,
    get_init_embedding,
    get_state_embedding,
    pdp_spctsp,  # noqa: F401  (registers the pdp/spctsp embeddings)
)

NUM_LOC = 10
BATCH = 4


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module on one intra-op thread (oversubscription makes tiny tensors slow)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_registered_by_name() -> None:
    load_all()
    assert {"pdp", "spctsp"} <= set(list_envs())
    assert isinstance(get_env("pdp", num_loc=NUM_LOC), PDPEnv)
    assert isinstance(get_env("spctsp", num_loc=NUM_LOC), SPCTSPEnv)
    assert {"pdp", "spctsp"} <= set(PROBLEMS.keys())
    assert PROBLEMS.get("pdp").get_env_class() is PDPEnv


class TestPDP:
    def test_odd_num_loc_is_made_even(self) -> None:
        assert PDPGenerator(num_loc=7).num_loc == 8

    def test_reset_shapes_and_initial_mask(self) -> None:
        env = get_env("pdp", num_loc=NUM_LOC, seed=0)
        td = env.reset(env.generator(batch_size=[BATCH]))
        k = NUM_LOC // 2
        assert td["locs"].shape == (BATCH, NUM_LOC + 1, 2)
        assert td["capacity"].shape == (BATCH,)
        mask = td["action_mask"]
        assert not mask[:, 0].any(), "the depot is never an action"
        assert mask[:, 1 : k + 1].all(), "every pickup is open"
        assert not mask[:, k + 1 :].any(), "deliveries are locked"

    def test_pickup_unlocks_its_delivery(self) -> None:
        env = get_env("pdp", num_loc=NUM_LOC, seed=0)
        td = env.reset(env.generator(batch_size=[1]))
        td["action"] = torch.tensor([2])
        td = env.step(td)["next"]
        k = NUM_LOC // 2
        open_deliveries = td["action_mask"][0, k + 1 :].nonzero().flatten() + k + 1
        assert open_deliveries.tolist() == [2 + k]
        assert not td["action_mask"][0, 2]

    def test_random_rollouts_are_valid_and_reward_is_minus_closed_length(self) -> None:
        env = get_env("pdp", num_loc=NUM_LOC, seed=0)
        inst = env.generator(batch_size=[BATCH])
        final, actions = random_feasible_rollout(env, inst, generator=torch.Generator().manual_seed(0))
        assert bool(final["done"].all())
        assert env.check_solution(inst, actions).all()
        reward = env.get_reward(final, actions)
        evaluation = env.evaluate(inst, actions)
        assert torch.allclose(reward, -evaluation["cost"], atol=1e-5)
        assert evaluation["valid"].all()

    def test_delivery_before_pickup_is_rejected(self) -> None:
        env = get_env("pdp", num_loc=4, seed=0)
        inst = env.generator(batch_size=[2])
        good = torch.tensor([[1, 2, 3, 4], [2, 4, 1, 3]])
        bad = torch.tensor([[3, 1, 2, 4], [1, 2, 3, 3]])
        assert env.check_solution(inst, good).tolist() == [True, True]
        assert env.check_solution(inst, bad).tolist() == [False, False]


class TestSPCTSP:
    def test_collects_the_stochastic_prize(self) -> None:
        env = get_env("spctsp", num_loc=NUM_LOC, seed=0)
        inst = env.generator(batch_size=[BATCH])
        td = env.reset(inst)
        assert torch.equal(td["real_prize"][:, 1:], inst["stochastic_prize"])
        assert torch.equal(td["expected_prize"], inst["deterministic_prize"])
        deterministic = get_env("pctsp", num_loc=NUM_LOC, seed=0).reset(inst)
        assert torch.equal(deterministic["real_prize"][:, 1:], inst["deterministic_prize"])

    def test_random_rollouts_are_valid(self) -> None:
        env = get_env("spctsp", num_loc=NUM_LOC, seed=0)
        inst = env.generator(batch_size=[BATCH])
        final, actions = random_feasible_rollout(env, inst, generator=torch.Generator().manual_seed(1))
        assert bool(final["done"].all())
        assert env.check_solution(inst, actions).all()
        # The collected (stochastic) prize meets the requirement, or every customer was visited.
        enough = final["cur_total_prize"] >= final["prize_required"] - 1e-6
        assert (enough | final["visited"][:, 1:].all(-1)).all()
        assert env.evaluate(inst, actions)["cost"].shape == (BATCH,)


@pytest.mark.parametrize("name", ["pdp", "spctsp"])
def test_embeddings_are_registered_and_shaped(name: str) -> None:
    env = get_env(name, num_loc=NUM_LOC, seed=0)
    td = env.reset(env.generator(batch_size=[BATCH]))
    nodes = get_init_embedding(name, embed_dim=8)(td)
    assert nodes.shape == (BATCH, NUM_LOC + 1, 8)
    assert get_context_embedding(name, embed_dim=8)(nodes, td).shape == (BATCH, 1, 8)
    assert get_state_embedding(name, embed_dim=8)(nodes, td).shape == (BATCH, 8)
    graph = get_edge_embedding(name, embed_dim=8)(td, nodes)
    assert graph.x.shape[0] == BATCH * (NUM_LOC + 1)


def test_spctsp_embedding_ignores_the_stochastic_prize() -> None:
    env = get_env("spctsp", num_loc=NUM_LOC, seed=0)
    inst = env.generator(batch_size=[BATCH])
    emb = get_init_embedding("spctsp", embed_dim=8)
    before = emb(env.reset(inst))
    inst2 = inst.clone()
    inst2["stochastic_prize"] = torch.zeros_like(inst2["stochastic_prize"])
    after = emb(env.reset(inst2))
    assert torch.equal(before, after)
