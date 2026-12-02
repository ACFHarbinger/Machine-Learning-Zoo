"""Tests of potential-based reward shaping (src.pipeline.nco.pbrs)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch
from src.envs.routing import get_env
from src.pipeline.nco import REINFORCE, pbrs
from src.pipeline.nco.pbrs import (
    PBRSMixin,
    PBRSShaper,
    collected_prize_potential,
    get_potential_fn,
    register_potential,
)
from tensordict import TensorDict

from .tiny_models import tiny_policy

NUM_LOC = 8
BATCH = 8


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread (oversubscription makes them much slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class ShapedREINFORCE(PBRSMixin, REINFORCE):
    """REINFORCE with optional reward shaping."""


def _algo(env_name: str, **kwargs: Any) -> ShapedREINFORCE:
    env = get_env(env_name, num_loc=NUM_LOC, seed=0)
    return ShapedREINFORCE(env, tiny_policy(env_name), baseline="exponential", optimizer_kwargs={"lr": 1e-3}, **kwargs)


class TestPotential:
    @pytest.mark.parametrize("env_name", ["op", "pctsp"])
    def test_zero_at_reset_and_collected_fraction_at_the_end(self, env_name: str) -> None:
        env = get_env(env_name, num_loc=NUM_LOC, seed=0)
        td = env.reset(env.generator(batch_size=[BATCH]))
        torch.testing.assert_close(collected_prize_potential(td), torch.zeros(BATCH))
        out = tiny_policy(env_name)(td, env, strategy="sampling")
        phi = collected_prize_potential(out["td"])
        assert bool(((phi >= 0) & (phi <= 1)).all()) and bool((phi > 0).any())
        if env_name == "op":
            expected = out["td"]["current_total_prize"] / td["prize"].sum(-1)
        else:
            expected = out["td"]["cur_total_prize"] / td["real_prize"].sum(-1)
        torch.testing.assert_close(phi, expected.reshape(-1).clamp(0, 1))

    def test_unregistered_env_gets_the_zero_potential(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("WARNING"):
            fn = get_potential_fn("tsp")
        assert "no potential" in caplog.text
        td = TensorDict({"x": torch.zeros(3, 2)}, batch_size=[3])
        torch.testing.assert_close(fn(td), torch.zeros(3))

    def test_register_custom_potential(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(pbrs, "_POTENTIAL_REGISTRY", dict(pbrs._POTENTIAL_REGISTRY))
        register_potential("unit_test_env", lambda td: td["x"].sum(-1))
        td = TensorDict({"x": torch.ones(2, 3)}, batch_size=[2])
        torch.testing.assert_close(get_potential_fn("unit_test_env")(td), torch.full((2,), 3.0))


class TestShaper:
    def test_formula(self) -> None:
        phis = iter([torch.tensor([0.1, 0.2]), torch.tensor([0.5, 0.4])])
        shaper = PBRSShaper(gamma=0.9, env_name="x", shaping_weight=2.0, potential_fn=lambda td: next(phis))
        td = TensorDict({}, batch_size=[2])
        shaper.record_initial(td)
        shaped, shaping = shaper.apply(torch.tensor([1.0, -1.0]), td)
        expected = 2.0 * (0.9 * torch.tensor([0.5, 0.4]) - torch.tensor([0.1, 0.2]))
        torch.testing.assert_close(shaping, expected)
        torch.testing.assert_close(shaped, torch.tensor([1.0, -1.0]) + expected)

    def test_column_rewards_and_multistart_rows(self) -> None:
        phis = iter([torch.tensor([0.0, 1.0]), torch.tensor([0.5, 0.5, 0.5, 0.5])])
        shaper = PBRSShaper(gamma=1.0, env_name="x", potential_fn=lambda td: next(phis))
        shaper.record_initial(TensorDict({}, batch_size=[2]))
        shaped, shaping = shaper.apply(torch.zeros(4, 1), TensorDict({}, batch_size=[4]))
        # Phi(s_0) of instance b is repeated over its two starts (rows 2b, 2b+1)
        torch.testing.assert_close(shaping, torch.tensor([[0.5], [0.5], [-0.5], [-0.5]]))
        assert shaped.shape == (4, 1)

    def test_apply_before_record_is_a_no_op(self) -> None:
        shaper = PBRSShaper(gamma=1.0, env_name="op")
        reward = torch.tensor([1.0, 2.0])
        shaped, shaping = shaper.apply(reward, TensorDict({}, batch_size=[2]))
        assert torch.equal(shaped, reward) and torch.equal(shaping, torch.zeros(2))
        assert "op" in repr(shaper)


class TestMixin:
    def test_disabled_by_default(self) -> None:
        algo = _algo("op")
        td = algo.env.reset(algo.env.generator(batch_size=[BATCH]))
        out = algo.rollout(td, "train")
        assert "reward_base" not in out

    def test_training_reward_is_shaped_and_metrics_report_the_base_reward(self) -> None:
        algo = _algo("op")
        algo.enable_pbrs(PBRSShaper(gamma=1.0, env_name="op", shaping_weight=0.5))
        td = algo.env.reset(algo.env.generator(batch_size=[BATCH]))
        out = algo.rollout(td, "train")
        phi = collected_prize_potential(out["td"])
        torch.testing.assert_close(out["reward"], out["reward_base"] + 0.5 * phi)
        _, metrics = algo.calculate_loss(td, out)
        assert float(metrics["reward"]) == pytest.approx(float(out["reward_base"].mean()))
        assert float(metrics["reward_shaping"]) == pytest.approx(float(0.5 * phi.mean()))

    def test_validation_is_not_shaped(self) -> None:
        algo = _algo("op")
        algo.enable_pbrs(PBRSShaper(gamma=1.0, env_name="op"))
        td = algo.env.reset(algo.env.generator(batch_size=[BATCH]))
        out = algo.rollout(td, "val")
        assert "reward_base" not in out

    def test_shaped_training_steps_are_finite(self) -> None:
        algo = _algo("pctsp", num_starts=2)
        algo.enable_pbrs(PBRSShaper(gamma=1.0, env_name="pctsp"))
        for _ in range(3):
            metrics = algo.train_step(algo.env.generator(batch_size=[BATCH]))
            assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
            assert metrics["reward_shaping"] > 0
