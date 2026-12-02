"""Tests of the ATSP environment (src.envs.routing.atsp)."""

from __future__ import annotations

from typing import cast

import pytest
import torch
from src.envs.routing import get_env, get_generator, list_envs, load_all, random_feasible_rollout
from src.envs.routing.atsp import ATSP, ATSPEnv, ATSPGenerator
from src.envs.routing.spec import PROBLEMS
from src.exceptions import ConfigurationError
from src.exceptions import EnvironmentError as RoutingEnvError
from tensordict import TensorDict

NUM_LOC = 6
BATCH = 5


def _env(seed: int = 0, **kwargs: object) -> ATSPEnv:
    return cast(ATSPEnv, get_env("atsp", num_loc=NUM_LOC, seed=seed, **kwargs))


def _rollout(env: ATSPEnv, inst: TensorDict, seed: int = 0) -> tuple[TensorDict, torch.Tensor]:
    return random_feasible_rollout(env, inst, generator=torch.Generator().manual_seed(seed))


class TestRegistration:
    def test_load_all_registers_atsp(self) -> None:
        assert "atsp" in load_all()
        assert "atsp" in list_envs()
        assert isinstance(get_env("atsp", num_loc=4), ATSPEnv)
        assert isinstance(get_generator("atsp", num_loc=4), ATSPGenerator)
        assert PROBLEMS["atsp"].get_env_class() is ATSPEnv

    def test_too_few_nodes_rejected(self) -> None:
        with pytest.raises(ConfigurationError):
            ATSPGenerator(num_loc=1)


class TestGenerator:
    def test_shape_diagonal_and_asymmetry(self) -> None:
        dm = _env().generator(batch_size=[BATCH])["cost_matrix"]
        assert dm.shape == (BATCH, NUM_LOC, NUM_LOC)
        assert torch.all(dm.diagonal(dim1=-2, dim2=-1) == 0)
        assert not torch.allclose(dm, dm.transpose(-1, -2))
        assert float(dm.min()) >= 0.0 and float(dm.max()) <= 1.0

    def test_triangle_inequality_holds_for_tmat(self) -> None:
        dm = _env().generator(batch_size=[BATCH])["cost_matrix"]
        # d[i, j] <= d[i, k] + d[k, j] for every k
        for k in range(NUM_LOC):
            assert torch.all(dm <= dm[..., :, [k]] + dm[..., [k], :] + 1e-6)

    def test_without_tmat_the_inequality_can_fail(self) -> None:
        dm = _env(tmat_class=False).generator(batch_size=[64])["cost_matrix"]
        violated = any(bool((dm > dm[..., :, [k]] + dm[..., [k], :] + 1e-6).any()) for k in range(NUM_LOC))
        assert violated

    def test_seeded_and_movable(self) -> None:
        a = _env(seed=3).generator(batch_size=[2])["cost_matrix"]
        b = _env(seed=3).generator(batch_size=[2])["cost_matrix"]
        c = _env(seed=4).generator(batch_size=[2])["cost_matrix"]
        assert torch.equal(a, b) and not torch.equal(a, c)
        moved = _env(seed=3).generator.to("cpu")
        assert isinstance(moved, ATSPGenerator) and moved.tmat_class and moved.num_loc == NUM_LOC


class TestDynamics:
    def test_reset_state(self) -> None:
        env = _env()
        td = env.reset(batch_size=[BATCH])
        assert td["current_node"].shape == (BATCH, 1)
        assert torch.all(td["visited"][:, 0]) and not td["visited"][:, 1:].any()
        assert not td["action_mask"][:, 0].any() and td["action_mask"][:, 1:].all()
        assert env.get_num_starts(td) == NUM_LOC - 1
        assert env.max_num_steps(td) == NUM_LOC + 1

    def test_reward_is_the_closed_directed_tour(self) -> None:
        env = _env()
        inst = env.generator(batch_size=[BATCH])
        final, actions = _rollout(env, inst)
        assert actions.shape == (BATCH, NUM_LOC - 1)
        assert torch.all(final["done"])
        dm = inst["cost_matrix"]
        rows = torch.arange(BATCH)
        tour = torch.cat([torch.zeros(BATCH, 1, dtype=torch.long), actions, torch.zeros(BATCH, 1, dtype=torch.long)], 1)
        expected = sum(dm[rows, tour[:, t], tour[:, t + 1]] for t in range(tour.size(1) - 1))
        assert torch.allclose(-env.get_reward(final, actions), expected, atol=1e-6)
        assert torch.allclose(env.evaluate(inst, actions)["cost"], expected, atol=1e-6)

    def test_direction_matters(self) -> None:
        env = _env()
        inst = env.generator(batch_size=[BATCH])
        _, actions = _rollout(env, inst)
        forward = env.evaluate(inst, actions)["cost"]
        backward = env.evaluate(inst, actions.flip(-1))["cost"]
        assert not torch.allclose(forward, backward)

    def test_depot_padding_is_a_no_op(self) -> None:
        env = _env()
        inst = env.generator(batch_size=[BATCH])
        final, actions = _rollout(env, inst)
        padded = torch.cat([actions, torch.zeros(BATCH, 3, dtype=torch.long)], dim=1)
        final_padded, feasible = env.replay_actions(inst, padded)
        assert torch.all(feasible)
        assert torch.allclose(env.get_reward(final_padded, padded), env.get_reward(final, actions))
        assert torch.equal(final_padded["current_node"], final["current_node"])
        assert torch.allclose(env.evaluate(inst, padded)["cost"], env.evaluate(inst, actions)["cost"])

    def test_check_solution(self) -> None:
        env = _env()
        inst = env.generator(batch_size=[BATCH])
        _, actions = _rollout(env, inst)
        assert torch.all(env.check_solution(inst, actions))
        assert not torch.any(env.check_solution(inst, actions[:, :-1]))  # incomplete
        repeated = actions.clone()
        repeated[:, 1] = repeated[:, 0]
        assert not torch.any(env.check_solution(inst, repeated))  # a node twice
        assert not torch.any(env.check_solution(inst, torch.zeros(BATCH, NUM_LOC, dtype=torch.long)))

    def test_select_start_nodes_cover_the_free_nodes(self) -> None:
        env = _env()
        td = env.reset(batch_size=[2])
        starts = env.select_start_nodes(td, NUM_LOC - 1).view(2, NUM_LOC - 1)
        assert torch.equal(starts[0], torch.arange(1, NUM_LOC)) and torch.equal(starts[1], torch.arange(1, NUM_LOC))

    def test_mid_episode_reset_refused(self) -> None:
        env = _env()
        td = env.reset(batch_size=[2])
        td["action"] = torch.tensor([1, 2])
        nxt = env.step(td)["next"]
        with pytest.raises(RoutingEnvError):
            env.reset(nxt)


class TestEvaluator:
    def test_needs_a_matrix(self) -> None:
        with pytest.raises(ConfigurationError):
            ATSP.evaluate_tour({}, torch.zeros(1, 2, dtype=torch.long))

    def test_explicit_matrix(self) -> None:
        dm = torch.tensor([[[0.0, 1.0, 5.0], [5.0, 0.0, 2.0], [3.0, 5.0, 0.0]]])
        out = ATSP.evaluate_tour({}, torch.tensor([[1, 2]]), dist_matrix=dm)
        assert torch.allclose(out["cost"], torch.tensor([6.0]))  # 0->1 (1) + 1->2 (2) + 2->0 (3)
        assert torch.allclose(out["reward"], torch.tensor([-6.0]))
