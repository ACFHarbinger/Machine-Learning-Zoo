"""Tests of the transductive search wrappers (src.models.nco.transductive): Active Search and the EAS variants."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import Any

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import TrainingError
from src.models.nco import load_all
from src.models.nco.common import AutoregressivePolicy
from src.models.nco.subnets.encoders.common import MultiHeadAttentionEncoder
from src.models.nco.transductive import EAS, ActiveSearch, EASEmb, EASLay, TransductiveModel
from src.models.registry import MODEL_REGISTRY

from .tiny_models import EMBED_DIM, TinyEncoder, TinyPointerDecoder, tiny_policy

ENVS = ["tsp", "cvrp", "op", "pctsp"]
NUM_LOC = 10
BATCH = 4
SEARCHES: dict[str, type[TransductiveModel]] = {
    "active_search": ActiveSearch,
    "eas": EAS,
    "eas_emb": EASEmb,
    "eas_lay": EASLay,
}


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread (oversubscription makes them much slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _problem(env_name: str, seed: int = 0) -> tuple[Any, Any]:
    env = get_env(env_name, num_loc=NUM_LOC, seed=seed)
    return env, env.reset(env.generator(batch_size=[BATCH]))


def _three_layer_policy(env_name: str, seed: int = 0) -> AutoregressivePolicy:
    """Tiny policy whose encoder has three attention layers (so ``layers.2`` exists for EASLay)."""
    torch.manual_seed(seed)
    encoder = TinyEncoder(env_name)
    encoder.layers = MultiHeadAttentionEncoder(
        n_heads=2, embed_dim=EMBED_DIM, n_layers=3, feed_forward_hidden=32, dropout_rate=0.0
    )
    return AutoregressivePolicy(
        encoder=encoder, decoder=TinyPointerDecoder(env_name), env_name=env_name, embed_dim=EMBED_DIM, seed=seed
    )


def _state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


class TestSearchOutput:
    """Every search on every env returns feasible best-so-far solutions and restores the weights."""

    @pytest.mark.parametrize("env_name", ENVS)
    @pytest.mark.parametrize("search_name", list(SEARCHES))
    def test_output_is_feasible_and_weights_are_restored(self, env_name: str, search_name: str) -> None:
        env, td = _problem(env_name)
        policy = _three_layer_policy(env_name)
        before = _state(policy)
        search = SEARCHES[search_name](policy, n_search_steps=3, optimizer_kwargs={"lr": 1e-2})
        out = search(td, env)

        assert out["reward"].shape == (BATCH,)
        assert out["actions"].dim() == 2 and out["actions"].size(0) == BATCH
        assert torch.isfinite(out["reward"]).all()
        assert bool(env.check_solution(td, out["actions"]).all())
        final, _ = env.replay_actions(td, out["actions"])
        torch.testing.assert_close(env.get_reward(final, out["actions"]), out["reward"])
        assert len(out["search_history"]) == 3
        assert all(torch.isfinite(torch.tensor(list(h.values()))).all() for h in out["search_history"])
        after = policy.state_dict()
        assert all(torch.equal(before[k], after[k]) for k in before), "weights not restored after the search"

    def test_best_reward_never_decreases_and_dominates_every_sample(self) -> None:
        env, td = _problem("tsp")
        out = ActiveSearch(tiny_policy("tsp"), n_search_steps=6, optimizer_kwargs={"lr": 1e-2})(td, env)
        best = [h["best_reward"] for h in out["search_history"]]
        assert all(b2 >= b1 - 1e-6 for b1, b2 in itertools.pairwise(best))
        assert all(best[-1] >= h["mean_reward"] - 1e-6 for h in out["search_history"])

    def test_weights_are_restored_when_the_search_fails(self) -> None:
        env, td = _problem("tsp")
        policy = tiny_policy("tsp")
        before = _state(policy)

        class Broken(ActiveSearch):
            calls = 0

            def _setup_optimizer(self, params: Any) -> torch.optim.Optimizer:
                optimizer = super()._setup_optimizer(params)
                original_step = optimizer.step

                def step(*args: Any, **kwargs: Any) -> Any:
                    Broken.calls += 1
                    result = original_step(*args, **kwargs)
                    if Broken.calls == 2:
                        raise TrainingError("boom")
                    return result

                optimizer.step = step  # type: ignore[method-assign]
                return optimizer

        with pytest.raises(TrainingError):
            Broken(policy, n_search_steps=4, optimizer_kwargs={"lr": 1e-1})(td, env)
        assert all(torch.equal(before[k], v) for k, v in policy.state_dict().items())

    def test_missing_log_likelihood_raises(self) -> None:
        env, td = _problem("tsp")

        class NoLogP(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(1))

            def forward(self, td: Any, env: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
                return {"reward": torch.zeros(BATCH), "actions": torch.zeros(BATCH, 1, dtype=torch.long)}

        with pytest.raises(TrainingError):
            ActiveSearch(NoLogP(), n_search_steps=1)(td, env)


class TestSearchParameters:
    """Each variant optimises the documented parameter subset, and the updates change what is sampled."""

    def test_active_search_optimises_every_parameter(self) -> None:
        policy = tiny_policy("tsp")
        names = ActiveSearch(policy).search_parameter_names()
        assert names == [n for n, _ in policy.named_parameters()]

    def test_eas_emb_optimises_only_init_embeddings(self) -> None:
        policy = tiny_policy("cvrp")
        names = EASEmb(policy).search_parameter_names()
        assert names and all("init_embedding" in n for n in names)
        assert len(names) < len(list(policy.parameters()))

    def test_eas_lay_targets_the_third_layer(self) -> None:
        policy = _three_layer_policy("tsp")
        names = EASLay(policy).search_parameter_names()
        third = [n for n, _ in policy.named_parameters() if n.startswith("encoder.layers.layers.2.")]
        assert third and set(third) <= set(names)
        assert all("layers.2" in n for n in names)
        assert not any("init_embedding" in n or n.startswith("decoder.") for n in names)

    def test_eas_falls_back_to_every_parameter_when_nothing_matches(self, caplog: pytest.LogCaptureFixture) -> None:
        policy = tiny_policy("tsp")
        with caplog.at_level("WARNING"):
            names = EAS(policy, search_param_names=["no_such_parameter"]).search_parameter_names()
        assert names == [n for n, _ in policy.named_parameters()]
        assert "no parameter name" in caplog.text

    def test_eas_custom_names(self) -> None:
        policy = tiny_policy("tsp")
        names = EAS(policy, search_param_names=["decoder.query"]).search_parameter_names()
        assert names == ["decoder.query.weight", "decoder.query.bias"]

    @pytest.mark.parametrize("search_name", ["active_search", "eas_emb", "eas_lay"])
    def test_updates_change_later_samples(self, search_name: str) -> None:
        """Same seeds, lr 0 vs lr > 0: the first step samples the same solutions, later steps diverge."""
        env, td = _problem("tsp")
        histories = []
        for lr in (0.0, 5e-2):
            policy = _three_layer_policy("tsp", seed=1)
            out = SEARCHES[search_name](policy, n_search_steps=4, optimizer_kwargs={"lr": lr})(td, env)
            histories.append([h["mean_reward"] for h in out["search_history"]])
        frozen, adapted = histories
        assert frozen[0] == pytest.approx(adapted[0])
        assert any(abs(a - b) > 1e-6 for a, b in zip(frozen[1:], adapted[1:], strict=True))

    def test_gradients_reach_the_encoder(self) -> None:
        env, td = _problem("cvrp")
        policy = tiny_policy("cvrp")
        grads: list[bool] = []

        class Probe(ActiveSearch):
            def _setup_optimizer(self, params: Any) -> torch.optim.Optimizer:
                optimizer = super()._setup_optimizer(params)
                original_step = optimizer.step

                def step(*args: Any, **kwargs: Any) -> Any:
                    grads.append(
                        any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.encoder.parameters())
                    )
                    return original_step(*args, **kwargs)

                optimizer.step = step  # type: ignore[method-assign]
                return optimizer

        Probe(policy, n_search_steps=2, optimizer_kwargs={"lr": 1e-3})(td, env)
        assert grads == [True, True]


class TestSearchQualityAndDeterminism:
    def test_active_search_improves_on_the_pretrained_samples(self) -> None:
        """Over 25 steps the sampled tours get shorter than the first samples (fixed seeds, TSP10)."""
        env, td = _problem("tsp", seed=3)
        out = ActiveSearch(tiny_policy("tsp", seed=3), n_search_steps=25, optimizer_kwargs={"lr": 3e-2})(td, env)
        history = out["search_history"]
        first = history[0]["mean_reward"]
        last = sum(h["mean_reward"] for h in history[-5:]) / 5
        assert last > first
        assert history[-1]["best_reward"] > first

    @pytest.mark.parametrize("search_name", list(SEARCHES))
    def test_seeded_search_is_deterministic(self, search_name: str) -> None:
        env, td = _problem("op")
        outs = []
        for _ in range(2):
            policy = _three_layer_policy("op", seed=2)
            outs.append(SEARCHES[search_name](policy, n_search_steps=3, optimizer_kwargs={"lr": 1e-2})(td, env))
        torch.testing.assert_close(outs[0]["reward"], outs[1]["reward"])
        assert torch.equal(outs[0]["actions"], outs[1]["actions"])
        assert outs[0]["search_history"] == outs[1]["search_history"]


class TestRegistry:
    @pytest.mark.parametrize(
        ("name", "cls"),
        [("nco_active_search", ActiveSearch), ("nco_eas", EAS), ("nco_eas_emb", EASEmb), ("nco_eas_lay", EASLay)],
    )
    def test_lookup_by_name_after_load_all(self, name: str, cls: type) -> None:
        assert load_all() == {}
        assert MODEL_REGISTRY.get(name) is cls
