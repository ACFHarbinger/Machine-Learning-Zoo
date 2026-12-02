"""Tests of the TSP k-opt improvement environment (src.envs.routing.tsp_kopt)."""

from __future__ import annotations

import pytest
import torch
from src.envs.routing import ROUTING_GENERATOR_REGISTRY, get_env, list_envs, load_all
from src.envs.routing.tsp import TSP
from src.envs.routing.tsp_kopt import TSPkoptEnv, TSPkoptGenerator, tour_is_permutation
from src.exceptions import EnvironmentError as RoutingEnvError
from tensordict import TensorDict

from . import b5_helpers as h

N = h.NUM_LOC + 1


def test_registered_after_load_all() -> None:
    assert "tsp_kopt" in load_all()
    assert "tsp_kopt" in list_envs()
    assert isinstance(get_env("tsp_kopt", num_loc=5), TSPkoptEnv)
    assert ROUTING_GENERATOR_REGISTRY.get("tsp_kopt") is TSPkoptGenerator


def test_reset_keys_shapes_and_random_permutation_tours() -> None:
    env = h.make_env()
    td = h.reset_batch(env)
    assert td["locs"].shape == (h.BATCH, h.NUM_LOC, 2)  # customer-only, as upstream
    assert td["depot"].shape == (h.BATCH, 2)
    assert td["solution"].shape == (h.BATCH, N)
    assert td["action_mask"].shape == (h.BATCH, N) and td["action_mask"].all()
    assert (td["solution"][:, 0] == 0).all()
    assert tour_is_permutation(td["solution"], N).all()
    assert not torch.equal(td["solution"][0], td["solution"][1])
    assert not td["done"].any() and (td["i"] == 0).all()
    assert env.get_num_starts(td) == h.NUM_LOC


def test_initial_tours_are_seeded_and_advance() -> None:
    a, b = h.make_env(seed=1), h.make_env(seed=1)
    first_a, first_b = h.reset_batch(a)["solution"], h.reset_batch(b)["solution"]
    assert torch.equal(first_a, first_b)
    assert not torch.equal(h.reset_batch(a)["solution"], first_a)  # the stream advances
    c = get_env("tsp_kopt", num_loc=h.NUM_LOC, seed=1, solution_seed=7)
    assert not torch.equal(h.reset_batch(c)["solution"], first_a)


def test_reset_keeps_a_given_tour_and_rejects_a_broken_one() -> None:
    env = h.make_env()
    inst = env.generator(batch_size=[2])
    tour = torch.arange(N).flip(0).expand(2, -1).clone()
    inst["solution"] = tour
    assert torch.equal(env.reset(inst)["solution"], tour)
    reset = env.reset(inst)
    assert torch.equal(env.reset(reset)["solution"], tour)  # re-resetting a reset state keeps its tour
    inst["solution"] = torch.zeros(2, N, dtype=torch.long)
    with pytest.raises(RoutingEnvError):
        env.reset(inst)


def test_two_opt_with_node_ids_and_positions() -> None:
    env = h.make_env(num_loc=5)
    inst = env.generator(batch_size=[2])
    inst["solution"] = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 3, 1, 5, 2, 4]])
    td = env.reset(inst)
    td["action"] = torch.tensor([[1, 4], [5, 3]])  # node ids: positions (1, 4) and (3, 1)
    nxt = env.step(td)["next"]
    assert nxt["solution"].tolist() == [[0, 1, 4, 3, 2, 5], [0, 3, 5, 1, 2, 4]]
    assert (nxt["i"] == 1).all()
    torch.testing.assert_close(nxt["reward"].squeeze(-1), env.get_reward(nxt))
    td["action_is_position"] = torch.tensor([True, True])
    td["action"] = torch.tensor([[1, 4], [4, 1]])  # tour positions
    nxt = env.step(td)["next"]
    assert nxt["solution"].tolist() == [[0, 1, 4, 3, 2, 5], [0, 3, 2, 5, 1, 4]]
    assert torch.equal(td["solution"], inst["solution"])  # step does not modify its input


@pytest.mark.parametrize(
    "action",
    [torch.tensor([[1, 2, 3], [1, 2, 3]]), torch.tensor([[1.0, 2.0], [1.0, 2.0]]), torch.tensor([[1, 99], [1, 2]])],
)
def test_malformed_actions_raise(action: torch.Tensor) -> None:
    env = h.make_env(num_loc=5)
    td = env.reset(env.generator(batch_size=[2]))
    td["action"] = action
    with pytest.raises(RoutingEnvError):
        env.step(td)


def test_reward_is_minus_the_closed_tour_length() -> None:
    env = h.make_env()
    td = h.reset_batch(env)
    full = env.full_locs(td)
    expected = TSP.evaluate_tour({"locs": full, "visited": torch.zeros(h.BATCH, N)}, td["solution"])["cost"]
    torch.testing.assert_close(env.get_reward(td), -expected)
    ev = env.evaluate(td, td["solution"])
    torch.testing.assert_close(ev["cost"], expected)
    assert ev["valid"].all()


def test_done_follows_max_steps_and_is_absorbing() -> None:
    env = h.make_env(num_loc=5)
    inst = env.generator(batch_size=[2])
    inst["max_steps"] = torch.full((2,), 2, dtype=torch.long)
    td = env.reset(inst)
    assert env.max_num_steps(td) == 2
    td["action"] = torch.tensor([[1, 3], [2, 4]])
    td = env.step(td)["next"]
    assert not td["done"].any()
    td["action"] = torch.tensor([[1, 3], [2, 4]])
    td = env.step(td)["next"]
    assert td["done"].all()
    nxt = env.commit_solution(td, td["solution"].flip(1).roll(1, 1))
    assert nxt["done"].all() and (nxt["i"] == 3).all()
    assert env.max_num_steps(env.reset(env.generator(batch_size=[1]))) == 10


def test_commit_solution_bookkeeping() -> None:
    env = h.make_env()
    td = h.reset_batch(env)
    new = td["solution"].clone()
    new[:, 1:] = new[:, 1:].flip(1)
    nxt = env.commit_solution(td, new, torch.zeros(h.BATCH, 4, dtype=torch.long))
    assert torch.equal(nxt["solution"], new) and (nxt["i"] == 1).all()
    torch.testing.assert_close(nxt["reward"].squeeze(-1), env.get_reward(nxt))
    assert "action" in nxt and "solution" in td and not torch.equal(td["solution"], new)


def test_check_solution_and_evaluate_on_tours_and_moves() -> None:
    env = h.make_env()
    td = h.reset_batch(env)
    bad = td["solution"].clone()
    bad[0, 2] = bad[0, 1]
    assert env.check_solution(td, bad).tolist() == [False, True, True, True]
    assert not env.check_solution(td, td["solution"][:, :-1]).any()
    moves = torch.tensor([[[1, 5], [2, 7]]] * h.BATCH)
    final, ok = env.replay_actions(td, moves)
    assert ok.all() and (final["i"] == 2).all()
    assert env.check_solution(td, moves).all()
    torch.testing.assert_close(env.evaluate(td, moves)["cost"], -env.get_reward(final))
    assert not env.check_solution(td, torch.full((h.BATCH, 1, 2), 99)).any()


def test_two_opt_of_a_crossing_shortens_the_tour() -> None:
    env = h.make_env(num_loc=3)
    depot = torch.tensor([[0.0, 0.0]])
    locs = torch.tensor([[[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]])  # square corners; tour 0-1-2-3 crosses
    td = env.reset(TensorDict({"locs": locs, "depot": depot, "solution": torch.tensor([[0, 1, 2, 3]])}, [1]))
    td["action"] = torch.tensor([[0, 2]])  # reverse 1..2 -> 0-2-1-3 (the square's perimeter)
    nxt = env.step(td)["next"]
    assert nxt["solution"].tolist() == [[0, 2, 1, 3]]
    assert float(env.get_reward(nxt)) > float(env.get_reward(td))
    torch.testing.assert_close(-env.get_reward(nxt), torch.tensor([4.0]))
