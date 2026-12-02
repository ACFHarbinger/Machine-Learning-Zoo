"""Tests of the A2C, GRPO-family (DR-GRPO, GSPO, SAPO) and GDPO trainers of src.pipeline.nco."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError, TrainingError
from src.pipeline.nco import NCO_ALGORITHM_REGISTRY, REINFORCE, get_algorithm, list_algorithms, load_all
from src.pipeline.nco.a2c import A2C
from src.pipeline.nco.clipped_surrogate import ClippedSurrogateTrainer
from src.pipeline.nco.dr_grpo import DRGRPO
from src.pipeline.nco.gdpo import GDPO
from src.pipeline.nco.gspo import GSPO
from src.pipeline.nco.sapo import SAPO

from .tiny_models import EMBED_DIM, tiny_policy

ENVS = ["tsp", "cvrp", "op", "pctsp"]
NUM_LOC = 8
BATCH = 8
CRITIC_KWARGS = {"embed_dim": EMBED_DIM, "hidden_dim": EMBED_DIM, "n_layers": 1, "n_heads": 2}
PPO_KWARGS = {"critic_kwargs": CRITIC_KWARGS, "ppo_epochs": 2, "mini_batch_size": 0.5, "optimizer_kwargs": {"lr": 1e-3}}
ALGORITHMS: dict[str, dict[str, Any]] = {
    "a2c": {"critic_kwargs": CRITIC_KWARGS, "actor_lr": 1e-3},
    "dr_grpo": PPO_KWARGS,
    "gspo": PPO_KWARGS,
    "sapo": PPO_KWARGS,
    "gdpo": {
        "gdpo_objective_keys": ["reward", "tour_length"],
        "gdpo_objective_weights": [1.0, -0.5],
        "optimizer_kwargs": {"lr": 1e-3},
    },
}
CLASSES: dict[str, type] = {"a2c": A2C, "dr_grpo": DRGRPO, "gspo": GSPO, "sapo": SAPO, "gdpo": GDPO}


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread (oversubscription makes them much slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _algo(name: str, env_name: str = "tsp", seed: int = 0, **overrides: Any) -> Any:
    env = get_env(env_name, num_loc=NUM_LOC, seed=seed)
    torch.manual_seed(seed)
    return get_algorithm(
        name, env=env, policy=tiny_policy(env_name, seed=seed), seed=seed, **{**ALGORITHMS[name], **overrides}
    )


def _snapshot(module: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def _changed(before: list[torch.Tensor], params: Any) -> bool:
    return any(not torch.equal(a, b) for a, b in zip(before, params, strict=True))


class TestTrainingSteps:
    """Every trainer runs on every env, with finite metrics, and updates the encoder."""

    @pytest.mark.parametrize("env_name", ENVS)
    @pytest.mark.parametrize("name", list(ALGORITHMS))
    def test_three_steps_are_finite_and_update_the_encoder(self, name: str, env_name: str) -> None:
        algo = _algo(name, env_name)
        encoder_before = _snapshot(algo.policy.encoder)
        for step in range(3):
            metrics = algo.train_step(algo.env.generator(batch_size=[BATCH]))
            assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values()), (step, metrics)
            assert "loss" in metrics and "reward" in metrics
        assert _changed(encoder_before, algo.policy.encoder.parameters())

    @pytest.mark.parametrize("name", list(ALGORITHMS))
    def test_seeded_training_is_deterministic(self, name: str) -> None:
        runs = []
        for _ in range(2):
            algo = _algo(name, "cvrp", seed=4)
            gen = algo.env.generator
            runs.append([algo.train_step(gen(batch_size=[BATCH])) for _ in range(2)])
        assert runs[0] == runs[1]

    @pytest.mark.parametrize("name", list(ALGORITHMS))
    def test_fit_and_validate(self, name: str) -> None:
        algo = _algo(name, "op")
        val = algo.env.generator(batch_size=[8])
        history = algo.fit(epochs=2, train_size=16, batch_size=8, val_data=val)
        assert len(history) == 2 and all("val_reward" in h for h in history)
        res = algo.validate(val)
        assert bool(res["valid"].all())

    @pytest.mark.parametrize("name", list(ALGORITHMS))
    def test_registry_lookup(self, name: str) -> None:
        assert load_all() == {}
        assert name in list_algorithms()
        assert NCO_ALGORITHM_REGISTRY.get(name) is CLASSES[name]
        assert issubclass(CLASSES[name], REINFORCE)


class TestA2C:
    def test_separate_optimizers_cover_actor_and_critic(self) -> None:
        algo = _algo("a2c")
        actor_ids = {id(p) for group in algo.optimizer.param_groups for p in group["params"]}
        critic_ids = {id(p) for group in algo.critic_optimizer.param_groups for p in group["params"]}
        assert actor_ids == {id(p) for p in algo.policy.parameters()}
        assert critic_ids == {id(p) for p in algo.critic.parameters()}
        assert algo.optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
        assert algo.critic_optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)

    def test_default_critic_uses_upstream_sizes(self) -> None:
        env = get_env("tsp", num_loc=NUM_LOC, seed=0)
        algo = A2C(env, tiny_policy("tsp"))
        assert algo.critic.value_head[0].out_features == 256
        assert len(algo.critic.encoder.layers) == 3
        assert algo.entropy_coef == 0.01 and algo.value_loss_coef == 0.5 and algo.normalize_advantage

    def test_critic_learns_the_reward_scale(self) -> None:
        """The critic MSE falls as V(s_0) moves towards the (negative) tour lengths."""
        algo = _algo("a2c", "tsp", critic_lr=1e-2, actor_lr=1e-4)
        gen = algo.env.generator
        losses = [algo.train_step(gen(batch_size=[16]))["critic_loss"] for _ in range(40)]
        assert sum(losses[-5:]) / 5 < 0.5 * sum(losses[:5]) / 5

    def test_zero_critic_lr_freezes_the_critic_only(self) -> None:
        algo = _algo("a2c", critic_lr=0.0)
        critic_before = _snapshot(algo.critic)
        policy_before = _snapshot(algo.policy)
        algo.train_step(algo.env.generator(batch_size=[BATCH]))
        assert not _changed(critic_before, algo.critic.parameters())
        assert _changed(policy_before, algo.policy.parameters())

    def test_advantage_normalisation_matches_upstream_formula(self) -> None:
        algo = _algo("a2c")
        td = algo.env.reset(algo.env.generator(batch_size=[BATCH]))
        reward = torch.linspace(-5.0, -1.0, BATCH)
        log_likelihood = torch.linspace(-3.0, -1.0, BATCH, requires_grad=True)
        out = {"reward": reward, "log_likelihood": log_likelihood, "entropy": torch.ones(BATCH)}
        loss, metrics = algo.calculate_loss(td, out)
        value = algo.critic(td).squeeze(-1).detach()
        adv = reward - value
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        expected = -(adv * log_likelihood).mean() + 0.5 * torch.nn.functional.mse_loss(value, reward) - 0.01
        torch.testing.assert_close(loss.detach(), expected.detach(), rtol=1e-5, atol=1e-5)
        assert metrics["entropy"] == pytest.approx(1.0)

    def test_state_dict_round_trip(self) -> None:
        algo = _algo("a2c")
        algo.train_step(algo.env.generator(batch_size=[BATCH]))
        state = algo.state_dict()
        other = _algo("a2c", seed=1)
        other.load_state_dict(state)
        for a, b in zip(algo.critic.parameters(), other.critic.parameters(), strict=True):
            assert torch.equal(a, b)
        assert other.critic_optimizer.state_dict()["state"].keys() == algo.critic_optimizer.state_dict()["state"].keys()


class TestClippedSurrogate:
    def test_optimizer_steps_per_batch(self) -> None:
        """ppo_epochs x ceil(B / mini_batch) optimizer steps per train_step."""
        algo = _algo("dr_grpo", ppo_epochs=3, mini_batch_size=3)
        calls = 0
        original = algo.optimizer.step

        def step(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        algo.optimizer.step = step
        algo.train_step(algo.env.generator(batch_size=[BATCH]))
        assert calls == 3 * 3  # 8 instances in mini-batches of 3 -> 3 per epoch

    def test_one_optimizer_covers_policy_and_critic(self) -> None:
        algo = _algo("gspo")
        ids = {id(p) for group in algo.optimizer.param_groups for p in group["params"]}
        assert ids == {id(p) for p in algo.policy.parameters()} | {id(p) for p in algo.critic.parameters()}

    def test_ppo_clipped_objective(self) -> None:
        algo = _algo("gspo")
        ratio = torch.tensor([0.5, 1.0, 1.5, 1.5])
        adv = torch.tensor([1.0, 1.0, 1.0, -1.0])
        loss = ClippedSurrogateTrainer.calculate_actor_loss(algo, ratio, adv)
        # min(r A, clip(r) A): 0.5, 1.0, 1.2, -1.5
        assert float(loss) == pytest.approx(-(0.5 + 1.0 + 1.2 - 1.5) / 4)

    def test_calculate_loss_is_not_used(self) -> None:
        algo = _algo("sapo")
        with pytest.raises(TrainingError):
            algo.calculate_loss(None, {})

    @pytest.mark.parametrize("bad", [{"ppo_epochs": 0}, {"mini_batch_size": 0}])
    def test_invalid_configuration(self, bad: dict[str, Any]) -> None:
        with pytest.raises(ConfigurationError):
            _algo("dr_grpo", **bad)

    def test_upstream_defaults(self) -> None:
        env = get_env("tsp", num_loc=NUM_LOC, seed=0)
        algo = DRGRPO(env, tiny_policy("tsp"), critic_kwargs=CRITIC_KWARGS)
        assert (algo.ppo_epochs, algo.eps_clip, algo.value_loss_weight, algo.max_grad_norm, algo.mini_batch_size) == (
            10,
            0.2,
            0.5,
            0.5,
            0.25,
        )
        sapo = SAPO(env, tiny_policy("tsp"), critic_kwargs=CRITIC_KWARGS)
        assert (sapo.tau_pos, sapo.tau_neg) == (0.1, 1.0)
        assert GSPO(env, tiny_policy("tsp"), critic_kwargs=CRITIC_KWARGS).use_sequence_normalization


class TestGRPOVariants:
    def test_dr_grpo_advantage_is_centred_not_scaled(self) -> None:
        algo = _algo("dr_grpo")
        rewards = torch.tensor([1.0, 2.0, 6.0])
        adv = algo.calculate_advantages(rewards, torch.full((3,), 100.0))
        torch.testing.assert_close(adv, torch.tensor([-2.0, -1.0, 3.0]))
        ratio = algo.calculate_ratio(torch.tensor([-1.0]), torch.tensor([-3.0]))
        torch.testing.assert_close(ratio, torch.exp(torch.tensor([2.0])))

    def test_gspo_ratio_is_normalised_by_sequence_length(self) -> None:
        algo = _algo("gspo")
        new, old, lengths = torch.tensor([-2.0, -2.0]), torch.tensor([-6.0, -6.0]), torch.tensor([4.0, 1.0])
        torch.testing.assert_close(algo.calculate_ratio_gspo(new, old, lengths), torch.exp(torch.tensor([1.0, 4.0])))
        algo.use_sequence_normalization = False
        torch.testing.assert_close(algo.calculate_ratio_gspo(new, old, lengths), torch.exp(torch.tensor([4.0, 4.0])))

    def test_gspo_sequence_lengths_count_non_depot_actions(self) -> None:
        algo = _algo("gspo")
        actions = torch.tensor([[3, 1, 0, 2, 0], [0, 0, 0, 0, 0]])
        extras = algo.rollout_extras({"actions": actions, "log_likelihood": torch.zeros(2)})
        torch.testing.assert_close(extras["seq_lengths"], torch.tensor([3.0, 1.0]))
        metrics = algo.train_step(algo.env.generator(batch_size=[BATCH]))
        assert metrics["avg_seq_length"] == pytest.approx(NUM_LOC)  # TSP: every customer once

    def test_sapo_soft_gate(self) -> None:
        algo = _algo("sapo", tau_pos=0.5, tau_neg=2.0)
        ratio = torch.tensor([1.0, 1.3, 0.8])
        adv = torch.tensor([1.0, 2.0, -1.0])
        tau = torch.tensor([0.5, 0.5, 2.0])
        expected = -((4.0 / tau) * torch.sigmoid(tau * (ratio - 1.0)) * adv).mean()
        torch.testing.assert_close(algo.calculate_actor_loss(ratio, adv), expected)
        # at r = 1 the gate's slope is 1, as for the unclipped surrogate
        r = torch.ones(3, requires_grad=True)
        algo.calculate_actor_loss(r, adv).backward()
        torch.testing.assert_close(r.grad, -adv / 3)


class TestGDPO:
    def _out(self, comp_a: torch.Tensor, comp_b: torch.Tensor) -> dict[str, Any]:
        return {
            "reward": comp_a,
            "a": comp_a,
            "b": comp_b,
            "log_likelihood": torch.zeros(comp_a.numel(), requires_grad=True),
        }

    def test_decoupled_normalisation_is_invariant_to_each_objective_scale(self) -> None:
        env = get_env("tsp", num_loc=NUM_LOC, seed=0)
        algo = GDPO(env, tiny_policy("tsp"), gdpo_objective_keys=["a", "b"])
        td = env.reset(env.generator(batch_size=[4]))
        a = torch.tensor([1.0, 2.0, 3.0, 4.0])
        b = torch.tensor([0.0, 1.0, 0.0, 1.0])
        grads = []
        for scale in (1.0, 1000.0):
            out = self._out(a, b * scale)
            loss, metrics = algo.calculate_loss(td, out)
            loss.backward()
            grads.append(out["log_likelihood"].grad.clone())
            assert metrics["b_norm_std"] == pytest.approx(1.0, abs=1e-4)
        torch.testing.assert_close(grads[0], grads[1])

    def test_conditional_gate_zeroes_the_advantage(self) -> None:
        env = get_env("tsp", num_loc=NUM_LOC, seed=0)
        algo = GDPO(
            env, tiny_policy("tsp"), gdpo_objective_keys=["a"], gdpo_conditional_key="ok", gdpo_renormalize=False
        )
        td = env.reset(env.generator(batch_size=[4]))
        out = self._out(torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.zeros(4))
        out["ok"] = torch.tensor([True, True, False, False])
        loss, _ = algo.calculate_loss(td, out)
        loss.backward()
        grad = out["log_likelihood"].grad
        assert torch.equal(grad[2:], torch.zeros(2)) and bool((grad[:2] != 0).all())

    def test_objectives_are_read_from_the_final_state(self) -> None:
        algo = _algo("gdpo")
        metrics = algo.train_step(algo.env.generator(batch_size=[BATCH]))
        # TSP: tour_length (final state) == -reward
        assert metrics["tour_length_raw_mean"] == pytest.approx(-metrics["reward_raw_mean"], rel=1e-5)

    def test_missing_objective_counts_as_zero_with_a_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        algo = _algo("gdpo", gdpo_objective_keys=["reward", "no_such_key"], gdpo_objective_weights=[1.0, 1.0])
        with caplog.at_level("WARNING"):
            metrics = algo.train_step(algo.env.generator(batch_size=[BATCH]))
        assert metrics["no_such_key_raw_mean"] == 0.0
        assert "no_such_key" in caplog.text

    def test_weights_must_match_keys(self) -> None:
        env = get_env("tsp", num_loc=NUM_LOC, seed=0)
        with pytest.raises(ConfigurationError):
            GDPO(env, tiny_policy("tsp"), gdpo_objective_keys=["a", "b"], gdpo_objective_weights=[1.0])
        with pytest.raises(ConfigurationError):
            GDPO(env, tiny_policy("tsp"), gdpo_objective_keys=[])
