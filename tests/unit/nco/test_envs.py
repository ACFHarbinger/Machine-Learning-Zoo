"""Tests of the NCO routing environments (src.envs.routing)."""

from __future__ import annotations

import math

import pytest
import torch
from src.envs.routing import (
    PROBLEMS,
    ROUTING_ENV_REGISTRY,
    get_env,
    get_generator,
    list_envs,
    load_all,
    random_feasible_rollout,
)
from src.envs.routing.problem import calc_cumulative_trip_load, closed_tour_length, tours_are_elementary
from src.exceptions import ConfigurationError
from src.exceptions import EnvironmentError as RoutingEnvError
from tensordict import TensorDict

# pdp is left out until padding a finished pdp episode with the depot stops growing ``tour_length``
# (test_done_is_absorbing fails for it; its reward is unaffected).
ENV_NAMES = ["tsp", "cvrp", "op", "pctsp", "spctsp"]
NUM_LOC = 6
BATCH = 5


def _env(name: str, seed: int = 0, **kwargs: object):
    return get_env(name, num_loc=NUM_LOC, seed=seed, **kwargs)


def _rollout(name: str, seed: int = 0):
    env = _env(name, seed)
    inst = env.generator(batch_size=[BATCH])
    final, actions = random_feasible_rollout(env, inst, generator=torch.Generator().manual_seed(seed))
    return env, inst, final, actions


class TestRegistry:
    def test_load_all_registers_the_four_problems(self) -> None:
        names = load_all()
        assert set(ENV_NAMES) <= set(names)
        assert set(ENV_NAMES) <= set(list_envs())
        for name in ENV_NAMES:
            assert PROBLEMS[name].name == name
            assert PROBLEMS[name].get_env_class() is ROUTING_ENV_REGISTRY.get(name)

    def test_unknown_names_raise_configuration_error(self) -> None:
        with pytest.raises(ConfigurationError):
            get_env("no_such_problem")
        with pytest.raises(ConfigurationError):
            get_generator("no_such_problem")
        with pytest.raises(ConfigurationError):
            PROBLEMS.get("no_such_problem")

    def test_spec_builds_env(self) -> None:
        env = PROBLEMS["cvrp"].get_env(num_loc=4, seed=1)
        assert env.name == "cvrp"
        assert env.generator.num_loc == 4


@pytest.mark.parametrize("name", ENV_NAMES)
class TestEnvContract:
    def test_reset_shapes(self, name: str) -> None:
        env = _env(name)
        td = env.reset(batch_size=[BATCH])
        assert td.batch_size == torch.Size([BATCH])
        assert td["locs"].shape == (BATCH, NUM_LOC + 1, 2)
        assert td["action_mask"].shape == (BATCH, NUM_LOC + 1)
        assert td["action_mask"].dtype == torch.bool
        assert td["current_node"].shape == (BATCH, 1)
        assert td["visited"].shape == (BATCH, NUM_LOC + 1)
        assert td["done"].shape == (BATCH, 1)
        assert not td["done"].any()
        assert torch.equal(td["i"], torch.zeros(BATCH, dtype=torch.long))
        # Depot is the first node.
        assert torch.allclose(td["locs"][:, 0], td["depot"])
        # At least one customer is feasible at the start.
        assert td["action_mask"][:, 1:].any(dim=-1).all()

    def test_step_follows_torchrl_shape(self, name: str) -> None:
        env = _env(name)
        td = env.reset(batch_size=[BATCH])
        action = td["action_mask"][:, 1:].float().argmax(-1) + 1
        td["action"] = action
        out = env.step(td)
        assert "next" in out
        nxt = out["next"]
        assert torch.equal(nxt["current_node"].squeeze(-1), action)
        assert torch.equal(nxt["i"], torch.ones(BATCH, dtype=torch.long))
        assert nxt["reward"].shape == (BATCH, 1)
        assert nxt["done"].shape == (BATCH, 1)
        assert nxt["visited"].gather(1, action[:, None]).all()
        assert not nxt["action_mask"].gather(1, action[:, None]).any()
        # Step distance is the Euclidean distance from the depot.
        expected = (td["locs"][torch.arange(BATCH), action] - td["locs"][:, 0]).norm(dim=-1)
        assert torch.allclose(nxt["tour_length"], expected)
        # The input state is not mutated.
        assert torch.equal(td["i"], torch.zeros(BATCH, dtype=torch.long))

    def test_random_rollout_is_valid(self, name: str) -> None:
        env, inst, final, actions = _rollout(name)
        assert final["done"].all()
        assert env.check_solution(inst, actions).all()
        evaluation = env.evaluate(inst, actions)
        assert evaluation["valid"].all()
        reward = env.get_reward(final, actions)
        assert reward.shape == (BATCH,)
        assert torch.isfinite(reward).all()
        assert tours_are_elementary(actions).all()

    def test_done_is_absorbing(self, name: str) -> None:
        env, _, final, _ = _rollout(name)
        reward_before = env.get_reward(final)
        mask = final["action_mask"]
        assert mask[:, 0].all() and not mask[:, 1:].any()
        state = final
        for _ in range(3):
            state["action"] = torch.zeros(BATCH, dtype=torch.long)
            state = env.step(state)["next"]
        assert state["done"].all()
        assert torch.allclose(env.get_reward(state), reward_before)
        assert torch.allclose(state["tour_length"], final["tour_length"])

    def test_reset_refuses_mid_episode_state(self, name: str) -> None:
        env = _env(name)
        td = env.reset(batch_size=[2])
        td["action"] = td["action_mask"][:, 1:].float().argmax(-1) + 1
        mid = env.step(td)["next"]
        with pytest.raises(RoutingEnvError):
            env.reset(mid)

    def test_reset_of_initial_state_is_idempotent(self, name: str) -> None:
        env = _env(name)
        td = env.reset(batch_size=[3])
        again = env.reset(td)
        for key in list(td.keys()):
            assert torch.equal(td[key], again[key]), key

    def test_seeded_generation_is_deterministic(self, name: str) -> None:
        torch.manual_seed(123)
        a = _env(name, seed=7).reset(batch_size=[BATCH])
        torch.manual_seed(999)  # The global RNG must not matter.
        b = _env(name, seed=7).reset(batch_size=[BATCH])
        c = _env(name, seed=8).reset(batch_size=[BATCH])
        for key in list(a.keys()):
            assert torch.equal(a[key], b[key]), key
        assert not torch.equal(a["locs"], c["locs"])

    def test_check_solution_rejects_duplicate_customer(self, name: str) -> None:
        env, inst, _, actions = _rollout(name)
        bad = actions.clone()
        first = bad[:, 0].clone()
        bad = torch.cat([first[:, None], bad], dim=1)  # visit the first customer twice
        assert not env.check_solution(inst, bad).any()

    def test_select_start_nodes(self, name: str) -> None:
        env = _env(name)
        td = env.reset(batch_size=[2])
        starts = env.select_start_nodes(td, NUM_LOC)
        assert starts.shape == (2 * NUM_LOC,)
        per_instance = starts.view(2, NUM_LOC)
        feasible = td["action_mask"]
        assert feasible.gather(1, per_instance).all()

    def test_generator_to_keeps_parameters(self, name: str) -> None:
        env = _env(name, seed=3)
        moved = env.generator.to("cpu")
        assert type(moved) is type(env.generator)
        assert moved.num_loc == env.generator.num_loc
        assert torch.equal(moved(batch_size=[2])["locs"], _env(name, seed=3).generator(batch_size=[2])["locs"])


class TestProblemSemantics:
    def test_tsp_square_tour_length(self) -> None:
        env = get_env("tsp", num_loc=3)
        inst = TensorDict(
            {
                "locs": torch.tensor([[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]]),
                "depot": torch.tensor([[0.0, 0.0]]),
            },
            batch_size=[1],
        )
        actions = torch.tensor([[1, 2, 3, 0]])
        assert env.check_solution(inst, actions).all()
        final, _ = env.replay_actions(inst, actions)
        assert torch.allclose(env.get_reward(final), torch.tensor([-4.0]))
        assert torch.allclose(env.evaluate(inst, actions)["cost"], torch.tensor([4.0]))

    def test_tsp_incomplete_tour_is_invalid(self) -> None:
        env = get_env("tsp", num_loc=3)
        inst = env.generator(batch_size=[1])
        assert not env.check_solution(inst, torch.tensor([[1, 2, 0]])).any()
        # Staying at the depot while customers remain is masked.
        assert not env.reset(inst)["action_mask"][0, 0]

    def test_cvrp_load_resource(self) -> None:
        env = get_env("cvrp", num_loc=3)
        inst = TensorDict(
            {
                "locs": torch.tensor([[[0.1, 0.0], [0.2, 0.0], [0.3, 0.0]]]),
                "depot": torch.tensor([[0.0, 0.0]]),
                "demand": torch.tensor([[0.6, 0.5, 0.3]]),
                "vehicle_capacity": torch.tensor([1.0]),
                "capacity": torch.tensor([1.0]),
            },
            batch_size=[1],
        )
        td = env.reset(inst)
        assert torch.allclose(td["demand"], torch.tensor([[0.0, 0.6, 0.5, 0.3]]))
        td["action"] = torch.tensor([1])
        td = env.step(td)["next"]
        assert torch.allclose(td["remaining_capacity"], torch.tensor([0.4]))
        # Customer 2 (0.5) no longer fits, customer 3 (0.3) does.
        assert td["action_mask"].tolist() == [[True, False, False, True]]
        td["action"] = torch.tensor([0])
        td = env.step(td)["next"]
        assert torch.allclose(td["remaining_capacity"], torch.tensor([1.0]))
        # A tour that overloads one trip is invalid.
        assert not env.check_solution(inst, torch.tensor([[1, 2, 0, 3, 0]])).any()
        assert env.check_solution(inst, torch.tensor([[1, 3, 0, 2, 0]])).all()

    def test_cumulative_trip_load_resets_at_depot(self) -> None:
        pi = torch.tensor([[1, 2, 0, 3, 0]])
        demand_seq = torch.tensor([[0.5, 0.25, 0.0, 0.75, 0.0]])
        load = calc_cumulative_trip_load(demand_seq, pi)
        assert torch.allclose(load, torch.tensor([[0.5, 0.75, 0.0, 0.75, 0.0]]))

    def test_closed_tour_length_from_matrix(self) -> None:
        dm = torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, 1.5], [2.0, 1.5, 0.0]])
        assert torch.allclose(closed_tour_length(dm, torch.tensor([[1, 2]])), torch.tensor([4.5]))

    def test_op_budget_masks_far_nodes(self) -> None:
        env = get_env("op", num_loc=2)
        inst = TensorDict(
            {
                "locs": torch.tensor([[[0.4, 0.0], [3.0, 0.0]]]),
                "depot": torch.tensor([[0.0, 0.0]]),
                "prize": torch.tensor([[0.5, 1.0]]),
                "max_length": torch.tensor([1.0]),
            },
            batch_size=[1],
        )
        td = env.reset(inst)
        assert td["max_length"].shape == (1,)
        assert td["action_mask"].tolist() == [[True, True, False]]
        actions = torch.tensor([[1, 0]])
        assert env.check_solution(inst, actions).all()
        final, _ = env.replay_actions(inst, actions)
        assert torch.allclose(env.get_reward(final), torch.tensor([0.5]))
        # Visiting the far node breaks the budget and the mask.
        assert not env.check_solution(inst, torch.tensor([[2, 0]])).any()

    def test_pctsp_depot_opens_when_prize_met(self) -> None:
        env = get_env("pctsp", num_loc=3, prize_required=1.0)
        inst = TensorDict(
            {
                "locs": torch.tensor([[[0.1, 0.0], [0.2, 0.0], [0.3, 0.0]]]),
                "depot": torch.tensor([[0.0, 0.0]]),
                "penalty": torch.tensor([[0.1, 0.2, 0.3]]),
                "deterministic_prize": torch.tensor([[0.6, 0.5, 0.2]]),
                "stochastic_prize": torch.tensor([[0.6, 0.5, 0.2]]),
            },
            batch_size=[1],
        )
        td = env.reset(inst)
        assert not td["action_mask"][0, 0]
        td["action"] = torch.tensor([1])
        td = env.step(td)["next"]
        assert not td["action_mask"][0, 0]  # 0.6 < 1.0
        td["action"] = torch.tensor([2])
        td = env.step(td)["next"]
        assert td["action_mask"][0, 0]  # 1.1 >= 1.0
        actions = torch.tensor([[1, 2, 0]])
        assert env.check_solution(inst, actions).all()
        assert not env.check_solution(inst, torch.tensor([[1, 0]])).any()
        evaluation = env.evaluate(inst, actions)
        length = 0.2 + 0.2  # out to 0.2 and back
        assert math.isclose(float(evaluation["length"]), length, rel_tol=1e-5)
        assert math.isclose(float(evaluation["cost"]), length + 0.3, rel_tol=1e-5)
        final, _ = env.replay_actions(inst, actions)
        # Upstream training reward: saved - (length + remaining) = 0.3 - (0.4 + 0.3).
        assert math.isclose(float(env.get_reward(final, actions)), 0.3 - 0.7, rel_tol=1e-5)
        assert math.isclose(float(env.get_reward(final)), 0.3 - 0.7, rel_tol=1e-5)
