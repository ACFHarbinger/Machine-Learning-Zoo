"""Tests of the hierarchical-RL manager (src.models.nco.hrl_manager), its worker env (op_required) and HRLTrainer."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, cast

import pytest
import torch
from src.envs.routing import get_env, list_envs, load_all, random_feasible_rollout
from src.envs.routing.op_required import RequiredOPEnv, required_node_mask
from src.exceptions import ConfigurationError
from src.models.nco import load_all as load_all_models
from src.models.nco.hrl_manager import RequiredManager, TemporalEncoder
from src.models.registry import get_model
from src.pipeline.nco import get_algorithm, list_algorithms
from src.pipeline.nco.meta import HRLTrainer
from tensordict import TensorDict

from .tiny_models import tiny_policy

NUM_LOC = 10
BATCH = 4


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run this module's tiny models on one intra-op thread (oversubscription makes them much slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _env(seed: int = 0, max_length: float = 4.0) -> RequiredOPEnv:
    """A seeded 10-customer OP env with required nodes (``max_length`` 4 is generous for 10 customers)."""
    return cast(RequiredOPEnv, get_env("op_required", num_loc=NUM_LOC, max_length=max_length, seed=seed))


def _manager(seed: int = 0, **kwargs: Any) -> RequiredManager:
    """A tiny seeded manager (embed 16, 2 heads, 1 attention layer, no dropout)."""
    torch.manual_seed(seed)
    return RequiredManager(embed_dim=16, lstm_hidden=8, num_layers_gat=1, n_heads=2, dropout=0.0, **kwargs)


def _with_required(env: RequiredOPEnv, nodes: list[int]) -> TensorDict:
    """Reset a batch and mark ``nodes`` (customer indices, depot = 0) as required in every row."""
    state = env.reset(batch_size=[BATCH])
    required = torch.zeros(BATCH, NUM_LOC + 1, dtype=torch.bool)
    required[:, nodes] = True
    state["required"] = required
    return env.reset(state)


class TestRequiredOPEnv:
    """The worker env: OP plus the upstream required-node depot rule."""

    def test_registered(self) -> None:
        assert "op_required" in load_all()
        assert "op_required" in list_envs()

    def test_without_required_it_is_op(self) -> None:
        op = get_env("op", num_loc=NUM_LOC, max_length=4.0, seed=3)
        req = get_env("op_required", num_loc=NUM_LOC, max_length=4.0, seed=3)
        inst = op.generator(batch_size=[BATCH])
        torch.testing.assert_close(op.reset(inst)["action_mask"], req.reset(inst)["action_mask"])

    def test_required_blocks_the_depot_until_served(self) -> None:
        env = _env()
        state = _with_required(env, [2, 5])
        assert not bool(state["action_mask"][:, 0].any())
        for node in (2, 5):
            state["action"] = torch.full((BATCH,), node, dtype=torch.long)
            state = env.step(state)["next"]
        assert bool(state["action_mask"][:, 0].all())

    def test_customers_only_mask_is_accepted(self) -> None:
        required = torch.tensor([[True, False, True]])
        assert required_node_mask(required, 4).tolist() == [[False, True, False, True]]

    def test_random_rollouts_serve_the_required_nodes(self) -> None:
        # With an unbounded budget every required node stays reachable, so every route must serve them all.
        env = _env(max_length=100.0)
        state = _with_required(env, [1, 4, 7])
        final, actions = random_feasible_rollout(env, state, generator=torch.Generator().manual_seed(0))
        assert bool(env.check_solution(state, actions).all())
        assert bool(final["visited"][:, [1, 4, 7]].all())

    def test_unreachable_required_nodes_are_not_enforced(self) -> None:
        # With a tight budget a random route may make a required node unreachable; it may then return (upstream
        # rule ``pending = required & mask``) and the solution is still valid.
        env = _env(max_length=1.2)
        state = _with_required(env, [1, 4, 7])
        final, actions = random_feasible_rollout(env, state, generator=torch.Generator().manual_seed(0))
        assert not bool(final["visited"][:, [1, 4, 7]].all())  # some required node was left out ...
        assert bool(env.check_solution(state, actions).all())  # ... legitimately

    def test_check_rejects_a_tour_that_skips_a_reachable_required_node(self) -> None:
        env = _env()
        state = _with_required(env, [3])
        skip = torch.tensor([[1, 0]] * BATCH)
        assert not bool(env.check_solution(state, skip).any())
        serve = torch.tensor([[1, 3, 0]] * BATCH)
        assert bool(env.check_solution(state, serve).all())


class TestManagerModel:
    """Shapes, masks, gradients and determinism of RequiredManager."""

    def _inputs(self, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        static = torch.rand(BATCH, NUM_LOC + 1, 2, generator=gen)
        dynamic = torch.rand(BATCH, NUM_LOC + 1, 10, generator=gen)
        return static, dynamic, torch.rand(BATCH, 2, generator=gen)

    def test_forward_shapes_and_finite_log_probs(self) -> None:
        manager = _manager()
        required_logits, gate_logits, value = manager(*self._inputs())
        assert required_logits.shape == (BATCH, NUM_LOC + 1, 2)
        assert gate_logits.shape == (BATCH, 2)
        assert value.shape == (BATCH, 1)
        assert torch.isfinite(torch.log_softmax(required_logits, -1)).all()
        assert torch.isfinite(torch.log_softmax(gate_logits, -1)).all()

    def test_head_biases_start_at_zero(self) -> None:
        manager = _manager()
        assert torch.count_nonzero(manager.gate_head.net[-1].bias) == 0
        assert torch.count_nonzero(manager.required_head.net[-1].bias) == 0

    def test_select_action_fills_memory_and_respects_shapes(self) -> None:
        manager = _manager()
        required, gate, value = manager.select_action(*self._inputs(), generator=torch.Generator().manual_seed(0))
        assert required.shape == (BATCH, NUM_LOC + 1) and gate.shape == (BATCH,) and value.shape == (BATCH, 1)
        assert set(required.unique().tolist()) <= {0, 1} and set(gate.unique().tolist()) <= {0, 1}
        assert len(manager.log_probs_gate) == 1 and torch.isfinite(manager.log_probs_required[0]).all()
        manager.select_action(*self._inputs(), deterministic=True)
        assert len(manager.actions_gate) == 1  # deterministic decisions are not stored
        manager.clear_memory()
        assert manager.actions_gate == []

    def test_fallback_target_uses_the_critical_threshold(self) -> None:
        manager = _manager(critical_threshold=0.5)
        static, dynamic, glob = self._inputs()
        manager.select_action(static, dynamic, glob, generator=torch.Generator().manual_seed(0))
        torch.testing.assert_close(manager.target_required[0], (dynamic[:, :, -1] > 0.5).float())

    def test_required_mask_never_marks_the_depot(self) -> None:
        mask = _manager().get_required_mask(*self._inputs(), threshold=0.0)
        assert mask.dtype == torch.bool and mask.shape == (BATCH, NUM_LOC + 1)
        assert not bool(mask[:, 0].any()) and bool(mask[:, 1:].all())

    @pytest.mark.parametrize("rnn_type", ["lstm", "gru"])
    def test_gradients_reach_both_encoders(self, rnn_type: str) -> None:
        manager = _manager(temporal_encoder_type=rnn_type)
        required_logits, gate_logits, value = manager(*self._inputs())
        (required_logits.sum() + gate_logits.sum() + value.sum()).backward()
        for module in (manager.temporal_encoder, manager.gat_encoder, manager.feature_embedding):
            grads = [p.grad for p in module.parameters()]
            assert all(g is not None and torch.isfinite(g).all() for g in grads)
            assert any(float(g.abs().sum()) > 0 for g in grads if g is not None)

    def test_unknown_rnn_type(self) -> None:
        with pytest.raises(ConfigurationError):
            TemporalEncoder(hidden_dim=4, rnn_type="transformer")

    def test_seeded_determinism(self) -> None:
        a = _manager(seed=5)(*self._inputs())
        b = _manager(seed=5)(*self._inputs())
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y)


class TestHRLTrainer:
    """PPO training of the manager over a frozen tiny worker on op_required."""

    def _trainer(self, seed: int = 0, **kwargs: Any) -> tuple[HRLTrainer, RequiredOPEnv]:
        env = _env(seed)
        trainer = HRLTrainer(_manager(seed), tiny_policy("op", seed=seed), env, seed=seed, **kwargs)
        return trainer, env

    def test_registry(self) -> None:
        assert {"hrl", "meta_rl"} <= set(list_algorithms())
        env = _env()
        trainer = get_algorithm("hrl", manager=_manager(), worker=tiny_policy("op"), env=env)
        assert isinstance(trainer, HRLTrainer)

    def test_model_registry(self) -> None:
        assert not load_all_models()
        assert get_model("nco_hrl_manager") is RequiredManager

    def test_worker_tours_on_manager_decisions_are_valid(self) -> None:
        trainer, env = self._trainer()
        state = env.reset(env.generator(batch_size=[BATCH]))
        static, dynamic, glob = trainer.manager_inputs(state)
        assert static.shape == (BATCH, NUM_LOC + 1, 2) and dynamic.shape == (BATCH, NUM_LOC + 1, 10)
        assert glob.shape == (BATCH, 2)
        required, _, _ = trainer.manager.select_action(static, dynamic, glob, generator=trainer.generator)
        state["required"] = required.bool()
        state = env.reset(state)
        out = trainer.worker(state, env)
        assert bool(env.check_solution(state, out["actions"]).all())
        assert torch.isfinite(out["log_likelihood"]).all()

    def test_training_steps_are_finite_and_update_the_manager(self) -> None:
        trainer, env = self._trainer()
        before = [p.detach().clone() for p in trainer.manager.parameters()]
        for _ in range(3):
            metrics = trainer.train_step(env.generator(batch_size=[BATCH]))
            assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values()), metrics
            assert 0.0 <= metrics["manager_gate_rate"] <= 1.0
        assert trainer.manager.rewards == []  # memory cleared after each update
        assert any(not torch.equal(a, b) for a, b in zip(before, trainer.manager.parameters()))

    def test_auxiliary_loss(self) -> None:
        trainer, env = self._trainer(lambda_mask_aux=1.0)
        metrics = trainer.train_step(env.generator(batch_size=[BATCH]))
        assert "manager_aux_loss" in metrics and metrics["manager_aux_loss"] > 0

    def test_history_key_is_used_when_present(self) -> None:
        trainer, env = self._trainer()
        state = env.reset(env.generator(batch_size=[BATCH]))
        state["history"] = torch.rand(BATCH, NUM_LOC + 1, 3)
        _, dynamic, _ = trainer.manager_inputs(state)
        assert dynamic.shape == (BATCH, NUM_LOC + 1, 3)

    def test_seeded_determinism(self) -> None:
        runs = []
        for _ in range(2):
            trainer, env = self._trainer(seed=1)
            runs.append([trainer.train_step(env.generator(batch_size=[BATCH])) for _ in range(2)])
        assert runs[0] == runs[1]
