"""Tests of the MVMoE training wrappers (src.pipeline.nco.mvmoe)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.models.nco.moe import MoEPolicy
from src.models.nco.subnets.modules.moe_layer import MoE
from src.pipeline.nco import get_algorithm, list_algorithms, load_all
from src.pipeline.nco.baselines import POMOBaseline, RolloutBaseline
from src.pipeline.nco.mvmoe import MVMoE_AM, MVMoE_POMO

NUM_LOC = 8
BATCH = 4
OVERFIT_STEPS = 40
POLICY_KWARGS = {"embed_dim": 16, "hidden_dim": 32, "n_encode_layers": 1, "n_heads": 2, "dropout_rate": 0.0}


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run the tiny models on one intra-op thread."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_default_policies_have_encoder_and_decoder_experts() -> None:
    env = get_env("cvrp", num_loc=NUM_LOC, seed=0)
    torch.manual_seed(0)
    pomo = MVMoE_POMO(env, policy_kwargs=POLICY_KWARGS)
    assert isinstance(pomo.policy, MoEPolicy)
    assert isinstance(pomo.baseline, POMOBaseline)
    assert pomo.policy.decoder.pointer_moe is not None  # type: ignore[union-attr]
    encoder_moes = [m for m in pomo.policy.encoder.modules() if isinstance(m, MoE)]  # type: ignore[union-attr]
    assert len(encoder_moes) == 1 and encoder_moes[0].num_experts == 4 and encoder_moes[0].k == 2
    # MVMoE defaults: 6 instance-normalised layers unless overridden
    deep = MVMoE_POMO(env, policy_kwargs={"embed_dim": 16, "hidden_dim": 32, "n_heads": 2})
    assert len(deep.policy.encoder.layers.layers) == 6  # type: ignore[union-attr]
    am = MVMoE_AM(env, policy_kwargs=POLICY_KWARGS)
    assert isinstance(am.baseline, RolloutBaseline)


@pytest.mark.parametrize("env_name", ["tsp", "cvrp"])
@pytest.mark.parametrize("name", ["mvmoe_am", "mvmoe_pomo"])
def test_training_steps_have_finite_loss_and_update_the_policy(name: str, env_name: str) -> None:
    env = get_env(env_name, num_loc=NUM_LOC, seed=0)
    torch.manual_seed(0)
    extra = {"baseline": "exponential"} if name == "mvmoe_am" else {}
    algo = get_algorithm(name, env=env, policy_kwargs=POLICY_KWARGS, optimizer_kwargs={"lr": 1e-3}, seed=0, **extra)
    before = [p.detach().clone() for p in algo.policy.parameters()]
    for _ in range(3):
        metrics = algo.train_step(env.generator(batch_size=[BATCH]))
        assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert any(not torch.equal(b, p) for b, p in zip(before, algo.policy.parameters()))


def test_pomo_uses_one_rollout_per_start_with_zero_mean_advantage() -> None:
    env = get_env("tsp", num_loc=NUM_LOC, seed=0)
    torch.manual_seed(0)
    algo = MVMoE_POMO(env, policy_kwargs=POLICY_KWARGS)
    td = env.reset(env.generator(batch_size=[BATCH]))
    out = algo.rollout(td, "train")
    assert out["num_starts"] == NUM_LOC and out["reward"].shape == (BATCH * NUM_LOC,)
    _, metrics = algo.calculate_loss(td, out)
    assert abs(float(metrics["advantage"])) < 1e-4


def test_rollout_baseline_setup_after_a_train_step() -> None:
    env = get_env("tsp", num_loc=6, seed=0)
    torch.manual_seed(0)
    algo = MVMoE_AM(env, policy_kwargs=POLICY_KWARGS, seed=0)
    algo.train_step(env.generator(batch_size=[BATCH]))
    algo.baseline.setup(algo.policy)  # deep-copies the policy right after a training-mode forward


def test_pomo_rejects_another_baseline() -> None:
    env = get_env("tsp", num_loc=NUM_LOC, seed=0)
    with pytest.raises(ConfigurationError):
        MVMoE_POMO(env, policy_kwargs=POLICY_KWARGS, baseline="rollout")
    assert isinstance(MVMoE_POMO(env, policy_kwargs=POLICY_KWARGS, baseline="pomo").baseline, POMOBaseline)


def test_mvmoe_am_fit_with_rollout_baseline() -> None:
    env = get_env("tsp", num_loc=6, seed=0)
    torch.manual_seed(0)
    algo = MVMoE_AM(env, policy_kwargs=POLICY_KWARGS, seed=0)
    history = algo.fit(epochs=1, train_size=8, batch_size=4)
    assert len(history) == 1


def test_registry_lists_the_algorithms() -> None:
    load_all()
    assert {"mvmoe_am", "mvmoe_pomo"} <= set(list_algorithms())


@pytest.mark.parametrize("name", ["mvmoe_am", "mvmoe_pomo"])
def test_training_on_a_fixed_batch_improves_the_greedy_tour(name: str) -> None:
    """Learning-signal check: a few dozen steps on one fixed batch of tiny TSP shorten the greedy tours.

    Seed 1 gives an untrained policy whose greedy tours are about twice the trained length (mean reward near -8.2
    against about -3.7 after training), so a working gradient shows up as a large, stable gain; a sign error or a
    detached loss would leave the reward near its start.
    """
    env = get_env("tsp", num_loc=NUM_LOC, seed=1)
    torch.manual_seed(1)
    extra = {"baseline": "exponential"} if name == "mvmoe_am" else {}
    algo = get_algorithm(name, env=env, policy_kwargs=POLICY_KWARGS, optimizer_kwargs={"lr": 1e-2}, seed=1, **extra)
    instances = env.generator(batch_size=[16])

    def greedy_reward() -> float:
        algo.policy.eval()
        with torch.no_grad():
            out = algo.policy(env.reset(instances.clone()), env, strategy="greedy")
        algo.policy.train()
        return float(out["reward"].mean())

    before = greedy_reward()
    for _ in range(OVERFIT_STEPS):
        algo.train_step(instances.clone())
    after = greedy_reward()
    assert after > before + 1.0, (before, after)
