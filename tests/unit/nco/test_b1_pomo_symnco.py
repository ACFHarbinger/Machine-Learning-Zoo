"""Tests of the POMO and Sym-NCO training algorithms and the symmetry augmentation (src/pipeline/nco)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.envs.routing import RoutingEnvBase, get_env
from src.exceptions import ConfigurationError
from src.models.nco.attention_model import AttentionModelPolicy, SymNCOPolicy
from src.pipeline.nco import evaluate_policy, get_algorithm, list_algorithms
from src.pipeline.nco.augmentation import StateAugmentation, dihedral_8_transform
from src.pipeline.nco.pomo import POMO
from src.pipeline.nco.symnco import (
    SymNCO,
    invariance_loss,
    problem_symmetricity_loss,
    solution_symmetricity_loss,
)
from tensordict import TensorDictBase

NUM_LOC = 10
BATCH = 4
TINY = {"embed_dim": 16, "hidden_dim": 32, "n_encode_layers": 1, "n_heads": 2}


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread (oversubscription makes them slow)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _policy(
    env_name: str, cls: type[AttentionModelPolicy] = AttentionModelPolicy, seed: int = 0
) -> AttentionModelPolicy:
    """Seeded tiny policy."""
    torch.manual_seed(seed)
    return cls(env_name, seed=seed, **TINY)


def _tour_lengths(env: RoutingEnvBase, td: TensorDictBase, num_rows: int) -> torch.Tensor:
    """Reward of the fixed tour 1..N on every row of a reset state."""
    actions = torch.arange(1, NUM_LOC + 1).repeat(num_rows, 1)
    final, _ = env.replay_actions(td, actions)
    return env.get_reward(final)


def test_algorithms_registered() -> None:
    assert {"pomo", "symnco"} <= set(list_algorithms())


class TestAugmentation:
    def test_dihedral_copies_follow_their_own_instance(self) -> None:
        # Regression: upstream's dihedral augmentation built every copy from the first instances of the batch.
        env = get_env("tsp", num_loc=NUM_LOC, seed=0)
        td = env.reset(env.generator(batch_size=[BATCH]))
        aug = StateAugmentation(num_augment=8, augment_fn="dihedral8")(td)
        assert aug.batch_size == (BATCH * 8,)
        for row in range(BATCH * 8):
            expected = dihedral_8_transform(td["locs"][row // 8], row % 8)
            assert torch.allclose(aug["locs"][row], expected)
        assert torch.equal(aug["locs"][::8], td["locs"])
        assert torch.equal(aug["depot"], aug["locs"][:, 0])
        lengths = _tour_lengths(env, aug, BATCH * 8).view(BATCH, 8)
        assert torch.allclose(lengths, lengths[:, :1].expand_as(lengths), atol=1e-5)

    def test_symmetric_preserves_distances_and_is_seeded(self) -> None:
        env = get_env("cvrp", num_loc=NUM_LOC, seed=0)
        td = env.reset(env.generator(batch_size=[BATCH]))
        first = StateAugmentation(num_augment=5, augment_fn="symmetric", seed=3)(td)
        second = StateAugmentation(num_augment=5, augment_fn="symmetric", seed=3)(td)
        assert torch.equal(first["locs"], second["locs"])
        assert torch.equal(first["locs"][::5], td["locs"])
        assert not torch.allclose(first["locs"][1], td["locs"][0])
        assert torch.allclose(first["depot"], first["locs"][:, 0], atol=1e-6)
        dist = torch.cdist(first["locs"], first["locs"]).view(BATCH, 5, NUM_LOC + 1, NUM_LOC + 1)
        assert torch.allclose(dist, dist[:, :1].expand_as(dist), atol=1e-5)

    def test_rejects_bad_configurations(self) -> None:
        with pytest.raises(ConfigurationError):
            StateAugmentation(num_augment=9, augment_fn="dihedral8")(get_env("tsp", num_loc=4).reset(batch_size=[2]))
        with pytest.raises(ConfigurationError):
            StateAugmentation(augment_fn="unknown")


class TestPOMO:
    @pytest.mark.parametrize("env_name", ["tsp", "cvrp", "pdp", "spctsp"])
    def test_training_steps(self, env_name: str) -> None:
        env = get_env(env_name, num_loc=NUM_LOC, seed=0)
        policy = _policy(env_name)
        algo = get_algorithm("pomo", env=env, policy=policy, optimizer_kwargs={"lr": 1e-3}, seed=0)
        assert isinstance(algo, POMO)
        before = [p.detach().clone() for p in policy.parameters()]
        for _ in range(3):
            metrics = algo.train_step(env.generator(batch_size=[BATCH]))
            assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
            assert metrics["grad_norm"] > 0
        assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters(), strict=True))

    def test_rollout_uses_distinct_starts_and_the_shared_baseline(self) -> None:
        env = get_env("tsp", num_loc=NUM_LOC, seed=0)
        algo = POMO(env, _policy("tsp"), baseline="rollout")
        assert algo.baseline.__class__.__name__ == "NoBaseline"
        td = env.reset(env.generator(batch_size=[BATCH]))
        out = algo.rollout(td, "train")
        assert out["reward_all"].shape == (BATCH, NUM_LOC) and out["num_starts"] == NUM_LOC
        assert out["actions"].size(0) == BATCH
        best = out["reward_all"].max(dim=-1).values
        assert torch.equal(out["reward"], best)
        loss, metrics = algo.calculate_loss(td, out)
        weight = out["reward_all"] - out["reward_all"].mean(-1, keepdim=True)
        assert torch.allclose(loss, -(weight.detach() * out["log_likelihood_all"]).mean())
        assert metrics["baseline"] == pytest.approx(float(out["reward_all"].mean()))
        full = algo.policy(td, env, strategy="multistart_sampling", num_starts=NUM_LOC)
        firsts = full["actions"][:, 0].view(BATCH, NUM_LOC)
        assert all(sorted(row.tolist()) == list(range(1, NUM_LOC + 1)) for row in firsts)

    def test_augmented_inference_is_at_least_as_good_as_multistart(self) -> None:
        env = get_env("tsp", num_loc=NUM_LOC, seed=0)
        algo = POMO(env, _policy("tsp"), num_augment=8)
        data = env.generator(batch_size=[BATCH])
        plain = evaluate_policy(algo.policy, env, data, strategy="multistart_greedy")
        augmented = algo.evaluate_augmented(data)
        assert augmented["valid"].all()
        assert augmented["reward"].shape == (BATCH,)
        assert (augmented["reward"] >= plain["reward"] - 1e-5).all()
        assert torch.allclose(augmented["cost"], -augmented["reward"], atol=1e-5)

    def test_seeded_determinism(self) -> None:
        runs = []
        for _ in range(2):
            env = get_env("cvrp", num_loc=NUM_LOC, seed=2)
            algo = POMO(env, _policy("cvrp", seed=2), optimizer_kwargs={"lr": 1e-3})
            runs.append([algo.train_step(env.generator(batch_size=[BATCH]))["loss"] for _ in range(2)])
        assert runs[0] == runs[1]

    def test_training_improves_the_sampled_tours(self) -> None:
        # The untrained Attention Model's greedy tour is already close to nearest neighbour (the current-node query
        # attends to nearby nodes), so learning shows first in the sampling policy. Probe runs (TSP8, 3 x 256
        # instances, seeds 0-3): sampled cost 5.49/5.59/5.27/5.70 -> 4.60/4.60/4.49/4.70, i.e. 15-18% lower.
        env = get_env("tsp", num_loc=8, seed=0)
        policy = _policy("tsp")
        val = env.generator(batch_size=[64])
        before = evaluate_policy(policy, env, val, strategy="sampling")["mean_cost"]
        algo = POMO(env, policy, optimizer_kwargs={"lr": 3e-3}, seed=0)
        history = algo.fit(epochs=3, train_size=256, batch_size=32)
        after = evaluate_policy(policy, env, val, strategy="sampling")["mean_cost"]
        assert after < 0.9 * before, (before, after)
        assert history[-1]["baseline"] > history[0]["baseline"]


class TestSymNCOLosses:
    def test_symmetricity_losses(self) -> None:
        reward = torch.tensor([[[1.0, 3.0], [1.0, 3.0]]])  # [B=1, A=2, S=2]
        log_likelihood = torch.tensor([[[-1.0, -2.0], [-3.0, -4.0]]])
        assert float(problem_symmetricity_loss(reward, log_likelihood, dim=1)) == 0.0
        ss = solution_symmetricity_loss(reward, log_likelihood, dim=-1)
        assert float(ss) == pytest.approx(-((-1.0 * -1) + (1.0 * -2) + (-1.0 * -3) + (1.0 * -4)) / 4)
        assert float(problem_symmetricity_loss(reward[:, :1], log_likelihood[:, :1], dim=1)) == 0.0

    def test_invariance_loss(self) -> None:
        same = torch.ones(2, 3, 4).repeat_interleave(3, dim=0)  # 2 instances x 3 identical copies
        assert float(invariance_loss(same, 3)) == pytest.approx(-1.0)
        opposite = torch.cat([torch.ones(1, 4), -torch.ones(1, 4)])
        assert float(invariance_loss(opposite, 2)) == pytest.approx(1.0)
        assert float(invariance_loss(torch.randn(3, 4), 1)) == 0.0


class TestSymNCO:
    def test_rollout_shapes(self) -> None:
        env = get_env("tsp", num_loc=NUM_LOC, seed=0)
        algo = SymNCO(env, _policy("tsp", SymNCOPolicy), num_augment=4, num_starts=3)
        td = env.reset(env.generator(batch_size=[BATCH]))
        out = algo.rollout(td, "train")
        assert out["reward_all"].shape == (BATCH, 4, 3)
        assert out["log_likelihood_all"].shape == (BATCH, 4, 3)
        assert out["proj_embeddings"].shape == (BATCH * 4, NUM_LOC + 1, TINY["embed_dim"])
        assert torch.equal(out["reward"], out["reward_all"].reshape(BATCH, -1).max(-1).values)
        loss, metrics = algo.calculate_loss(td, out)
        expected = metrics["loss_ps"] + algo.beta * metrics["loss_ss"] + algo.alpha * metrics["loss_inv"]
        assert float(loss.detach()) == pytest.approx(float(expected), abs=1e-5)

    def test_without_augmentation_only_the_start_loss_remains(self) -> None:
        env = get_env("tsp", num_loc=NUM_LOC, seed=0)
        algo = SymNCO(env, _policy("tsp", SymNCOPolicy), num_augment=1, num_starts=3)
        metrics = algo.train_step(env.generator(batch_size=[BATCH]))
        assert metrics["loss_ps"] == 0.0 and metrics["loss_inv"] == 0.0 and metrics["loss_ss"] != 0.0

    def test_plain_attention_model_has_no_invariance_term(self) -> None:
        env = get_env("tsp", num_loc=NUM_LOC, seed=0)
        algo = SymNCO(env, _policy("tsp"), num_augment=2, num_starts=2)
        assert algo.train_step(env.generator(batch_size=[BATCH]))["loss_inv"] == 0.0

    def test_validate_is_best_of_augmentations_and_starts(self) -> None:
        env = get_env("pdp", num_loc=NUM_LOC, seed=0)
        algo = SymNCO(env, _policy("pdp", SymNCOPolicy), num_augment=8)
        data = env.generator(batch_size=[BATCH])
        res = algo.validate(data)
        assert res["valid"].all() and res["reward"].shape == (BATCH,)
        plain = evaluate_policy(algo.policy, env, data, strategy="multistart_greedy")
        assert (res["reward"] >= plain["reward"] - 1e-5).all()

    def test_seeded_determinism(self) -> None:
        runs = []
        for _ in range(2):
            env = get_env("tsp", num_loc=NUM_LOC, seed=4)
            algo = SymNCO(env, _policy("tsp", SymNCOPolicy, seed=4), num_augment=4, augment_fn="symmetric")
            runs.append([algo.train_step(env.generator(batch_size=[BATCH]))["loss"] for _ in range(2)])
        assert runs[0] == runs[1]
