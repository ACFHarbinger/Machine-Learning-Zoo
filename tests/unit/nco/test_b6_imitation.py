"""Tests of imitation learning, adaptive imitation and the imitation / distillation losses of src.pipeline.nco."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError, TrainingError
from src.pipeline.nco import NCO_ALGORITHM_REGISTRY, evaluate_policy, get_algorithm, load_all
from src.pipeline.nco.adaptive_imitation import AdaptiveImitation
from src.pipeline.nco.imitation import ImitationLearning
from src.pipeline.nco.losses import (
    IMITATION_LOSSES,
    js_divergence_loss,
    kl_divergence_loss,
    nll_loss,
    reverse_kl_divergence_loss,
    weighted_nll_loss,
)
from tensordict import TensorDictBase

from .tiny_models import heuristic_policy, tiny_policy

ENVS = ["tsp", "cvrp", "op", "pctsp"]
NUM_LOC = 8
BATCH = 8


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread (oversubscription makes them much slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def nearest_neighbour_expert(td: TensorDictBase, env: Any) -> dict[str, Any]:
    """Greedy nearest-neighbour heuristic: go to the closest feasible customer; the depot only when none is.

    A plain-loop expert solver independent of the policy classes (the test's "classical" expert).
    """
    state = td
    actions = []
    while not bool(state["done"].all()):
        locs = state["locs"]
        current = state["current_node"].reshape(-1)
        here = locs[torch.arange(locs.size(0)), current].unsqueeze(1)
        mask = state["action_mask"].clone()
        customer_left = mask[:, 1:].any(dim=-1)
        mask[:, 0] &= ~customer_left
        dist = (locs - here).norm(dim=-1).masked_fill(~mask, float("inf"))
        action = dist.argmin(dim=-1)
        state = state.clone()
        state["action"] = action
        state = env.step(state)["next"]
        actions.append(action)
    acts = torch.stack(actions, dim=1)
    return {"actions": acts, "reward": env.get_reward(state, acts)}


def _algo(name: str, env_name: str = "tsp", seed: int = 0, **kwargs: Any) -> Any:
    env = get_env(env_name, num_loc=NUM_LOC, seed=seed)
    kwargs.setdefault("expert_policy", nearest_neighbour_expert)
    kwargs.setdefault("optimizer_kwargs", {"lr": 1e-3})
    return get_algorithm(name, env=env, policy=tiny_policy(env_name, seed=seed), seed=seed, **kwargs)


class TestExpert:
    @pytest.mark.parametrize("env_name", ENVS)
    def test_expert_solutions_are_feasible(self, env_name: str) -> None:
        env = get_env(env_name, num_loc=NUM_LOC, seed=0)
        td = env.reset(env.generator(batch_size=[BATCH]))
        out = nearest_neighbour_expert(td, env)
        assert bool(env.check_solution(td, out["actions"]).all())


class TestLosses:
    def test_nll_and_weighted_nll(self) -> None:
        ll = torch.tensor([-1.0, -3.0])
        assert float(nll_loss(ll)) == pytest.approx(2.0)
        assert float(nll_loss(ll, "sum")) == pytest.approx(4.0)
        torch.testing.assert_close(nll_loss(ll, "none"), torch.tensor([1.0, 3.0]))
        w = torch.tensor([2.0, 0.0])
        assert float(weighted_nll_loss(ll, w)) == pytest.approx(1.0)
        # normalised weights have |mean| 1: [2, 0] / 1
        assert float(weighted_nll_loss(ll, w, normalize_weights=True)) == pytest.approx(1.0)
        assert float(weighted_nll_loss(ll, torch.tensor([4.0, 0.0]), normalize_weights=True)) == pytest.approx(1.0)

    def test_kl_matches_torch_reference(self) -> None:
        torch.manual_seed(0)
        p = torch.randn(5, 4).log_softmax(-1)
        q = torch.randn(5, 4).log_softmax(-1)
        reference = torch.nn.functional.kl_div(p, q, reduction="batchmean", log_target=True)  # KL(q || p)
        torch.testing.assert_close(kl_divergence_loss(p, q, "batchmean"), reference)
        torch.testing.assert_close(reverse_kl_divergence_loss(p, q, "none"), kl_divergence_loss(q, p, "none"))

    def test_js_is_symmetric_bounded_and_zero_on_equal_inputs(self) -> None:
        torch.manual_seed(1)
        p = torch.randn(6, 3).log_softmax(-1)
        q = torch.randn(6, 3).log_softmax(-1)
        js = js_divergence_loss(p, q, "none")
        torch.testing.assert_close(js, js_divergence_loss(q, p, "none"))
        assert bool((js >= 0).all()) and bool((js <= torch.log(torch.tensor(2.0)) + 1e-6).all())
        torch.testing.assert_close(js_divergence_loss(p, p, "none"), torch.zeros(6), atol=1e-6, rtol=0)

    @pytest.mark.parametrize("fn", [nll_loss, kl_divergence_loss, js_divergence_loss])
    def test_invalid_reduction_raises(self, fn: Any) -> None:
        args = (torch.zeros(2, 2),) if fn is nll_loss else (torch.zeros(2, 2), torch.zeros(2, 2))
        with pytest.raises(ConfigurationError):
            fn(*args, reduction="bogus")

    def test_loss_map(self) -> None:
        assert set(IMITATION_LOSSES) == {"nll", "weighted_nll", "kl", "reverse_kl", "js"}


class TestImitationLearning:
    @pytest.mark.parametrize("env_name", ENVS)
    @pytest.mark.parametrize("loss_fn", ["nll", "weighted_nll"])
    def test_three_steps_are_finite_and_update_the_encoder(self, env_name: str, loss_fn: str) -> None:
        algo = _algo("imitation", env_name, loss_fn=loss_fn)
        before = [p.detach().clone() for p in algo.policy.encoder.parameters()]
        for _ in range(3):
            metrics = algo.train_step(algo.env.generator(batch_size=[BATCH]))
            assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values()), metrics
            assert {"loss", "reward", "expert_reward", "log_likelihood"} <= metrics.keys()
        assert any(not torch.equal(a, b) for a, b in zip(before, algo.policy.encoder.parameters(), strict=True))

    def test_loss_is_the_nll_of_the_expert_actions(self) -> None:
        algo = _algo("imitation", "cvrp")
        td = algo.env.reset(algo.env.generator(batch_size=[BATCH]))
        out = algo.rollout(td, "train")
        loss, metrics = algo.calculate_loss(td, out)
        expert = nearest_neighbour_expert(td, algo.env)
        teacher = algo.policy(td, algo.env, actions=expert["actions"])["log_likelihood"]
        torch.testing.assert_close(loss, -teacher.mean())
        assert not out["log_likelihood"].requires_grad  # the policy's own rollout is detached
        assert metrics["expert_reward"] == pytest.approx(float(expert["reward"].mean()))

    def test_distillation_loss_without_expert_log_probs_falls_back_to_nll(self, caplog: Any) -> None:
        algo = _algo("imitation", loss_fn="kl")
        td = algo.env.reset(algo.env.generator(batch_size=[BATCH]))
        with caplog.at_level("WARNING"):
            loss, _ = algo.calculate_loss(td, algo.rollout(td, "train"))
        expert = nearest_neighbour_expert(td, algo.env)
        torch.testing.assert_close(loss, -algo.policy(td, algo.env, actions=expert["actions"])["log_likelihood"].mean())
        assert "falling back to NLL" in caplog.text

    def test_unknown_loss_and_missing_expert(self) -> None:
        with pytest.raises(ConfigurationError):
            _algo("imitation", loss_fn="hinge")
        algo = _algo("imitation", expert_policy=None)
        with pytest.raises(TrainingError):
            algo.train_step(algo.env.generator(batch_size=[BATCH]))

    def test_training_imitates_the_expert(self) -> None:
        """After 60 steps the policy assigns the expert's tours a much higher likelihood and decodes shorter tours."""
        algo = _algo("imitation", "tsp", optimizer_kwargs={"lr": 3e-3})
        env = algo.env
        val = env.generator(batch_size=[64])
        td_val = env.reset(val)
        expert_val = nearest_neighbour_expert(td_val, env)

        def expert_nll() -> float:
            with torch.no_grad():
                algo.policy.eval()
                return float(-algo.policy(td_val, env, actions=expert_val["actions"])["log_likelihood"].mean())

        nll_before = expert_nll()
        cost_before = float(evaluate_policy(algo.policy, env, val)["cost"].mean())
        for _ in range(60):
            algo.train_step(env.generator(batch_size=[32]))
        nll_after = expert_nll()
        cost_after = float(evaluate_policy(algo.policy, env, val)["cost"].mean())
        # probe run: expert NLL 12.8 -> 5.3, greedy tour length 6.4 -> 3.1
        assert nll_after < 0.5 * nll_before
        assert cost_after < 0.75 * cost_before

    def test_seeded_training_is_deterministic(self) -> None:
        runs = []
        for _ in range(2):
            algo = _algo("imitation", "op", seed=3)
            runs.append([algo.train_step(algo.env.generator(batch_size=[BATCH])) for _ in range(2)])
        assert runs[0] == runs[1]


class TestAdaptiveImitation:
    @pytest.mark.parametrize("env_name", ENVS)
    def test_three_steps_are_finite(self, env_name: str) -> None:
        algo = _algo("adaptive_imitation", env_name, baseline="exponential")
        for _ in range(3):
            metrics = algo.train_step(algo.env.generator(batch_size=[BATCH]))
            assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values()), metrics
            assert {"rl_loss", "il_loss", "il_weight", "imitated"} <= metrics.keys()

    def test_loss_is_rl_plus_weighted_imitation(self) -> None:
        algo = _algo("adaptive_imitation", "tsp", baseline="mean", il_weight=0.7)
        td = algo.env.reset(algo.env.generator(batch_size=[BATCH]))
        out = algo.rollout(td, "train")
        loss, metrics = algo.calculate_loss(td, out)
        assert metrics["imitated"] == 1.0  # a random tiny policy is far worse than nearest neighbour
        expert = nearest_neighbour_expert(td, algo.env)
        ll = algo.policy(td, algo.env, actions=expert["actions"])["log_likelihood"]
        il = (-(ll * (expert["reward"] - out["reward"]))).mean()
        torch.testing.assert_close(loss.detach(), (metrics["rl_loss"] + 0.7 * il).detach(), rtol=1e-5, atol=1e-5)

    def test_imitation_skipped_when_the_expert_is_not_better(self) -> None:
        def poor_expert(td: TensorDictBase, env: Any) -> dict[str, Any]:
            out = heuristic_policy(env.name, nearest=False)(td, env, strategy="greedy")
            out["reward"] = torch.full_like(out["reward"], -1e6)
            return out

        algo = _algo("adaptive_imitation", "tsp", baseline="exponential", expert_policy=poor_expert)
        metrics = algo.train_step(algo.env.generator(batch_size=[BATCH]))
        assert metrics["imitated"] == 0.0 and metrics["il_loss"] == 0.0

    def test_schedule_decay_reheat_and_stop(self) -> None:
        algo = _algo("adaptive_imitation", il_weight=1.0, il_decay=0.5, patience=2, threshold=0.05)
        algo.update_schedule(1.0)  # improvement -> decay
        assert algo.current_il_weight == pytest.approx(0.5) and algo.wait == 0
        algo.update_schedule(1.0)  # no improvement (wait 1) -> decay
        assert algo.current_il_weight == pytest.approx(0.25) and algo.wait == 1
        algo.update_schedule(0.5)  # wait 2 == patience -> re-heat
        assert algo.current_il_weight == pytest.approx(1.0) and algo.wait == 0
        algo.update_schedule(None)  # no validation reward: unchanged
        assert algo.current_il_weight == pytest.approx(1.0)
        for value in (2.0, 3.0, 4.0, 5.0, 6.0):
            algo.update_schedule(value)
        assert algo.current_il_weight == pytest.approx(1.0 / 32) and not algo.stop_il
        algo.update_schedule(7.0)  # weight <= threshold -> stop for good
        assert algo.stop_il
        metrics = algo.train_step(algo.env.generator(batch_size=[BATCH]))
        assert metrics["imitated"] == 0.0 and "expert_reward" not in metrics

    def test_fit_drives_the_schedule_and_state_round_trips(self) -> None:
        algo = _algo("adaptive_imitation", "cvrp", baseline="exponential", il_decay=0.5)
        val = algo.env.generator(batch_size=[8])
        algo.fit(epochs=2, train_size=16, batch_size=8, val_data=val)
        assert algo.current_il_weight == pytest.approx(0.25)
        state = algo.state_dict()
        other = _algo("adaptive_imitation", "cvrp", baseline="exponential")
        other.load_state_dict(state)
        assert other.current_il_weight == pytest.approx(0.25) and other.best_reward == algo.best_reward

    def test_upstream_defaults(self) -> None:
        algo = _algo("adaptive_imitation")
        assert (algo.il_weight, algo.il_decay, algo.patience, algo.threshold, algo.epsilon, algo.loss_fn_name) == (
            1.0,
            0.95,
            5,
            0.05,
            1e-5,
            "weighted_nll",
        )


class TestRegistry:
    @pytest.mark.parametrize(
        ("name", "cls"), [("imitation", ImitationLearning), ("adaptive_imitation", AdaptiveImitation)]
    )
    def test_lookup(self, name: str, cls: type) -> None:
        assert load_all() == {}
        assert NCO_ALGORITHM_REGISTRY.get(name) is cls
