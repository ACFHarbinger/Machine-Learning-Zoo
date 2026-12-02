"""Tests of the demand forecasters and the temporal attention model (src.models.nco.temporal_attention_model)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.models.nco import load_all
from src.models.nco.common import check_policy_output
from src.models.nco.moe import MoETemporalAMPolicy
from src.models.nco.subnets.other import (
    GatedRecurrentUnitDemandPredictor,
    LongShortTermMemoryDemandPredictor,
    build_demand_predictor,
)
from src.models.nco.temporal_attention_model import TemporalAMPolicy, TemporalEncoder, update_demand_history
from src.models.registry import MODEL_REGISTRY
from src.pipeline.nco import REINFORCE

ENV_NAMES = ["tsp", "cvrp", "op", "pctsp"]
NUM_LOC = 10
BATCH = 4
HORIZON = 4


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run the tiny models on one intra-op thread."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tam(env_name: str, seed: int = 0, predictor_type: str = "gru") -> TemporalAMPolicy:
    """Tiny temporal attention model."""
    torch.manual_seed(seed)
    return TemporalAMPolicy(
        env_name,
        embed_dim=16,
        hidden_dim=32,
        temporal_horizon=HORIZON,
        predictor_layers=1,
        predictor_type=predictor_type,
        n_encode_layers=1,
        n_heads=2,
        dropout_rate=0.0,
        seed=seed,
    )


def with_history(env_name: str, seed: int = 0, customers_only: bool = False) -> tuple[object, object]:
    """Env and instances carrying a demand history."""
    env = get_env(env_name, num_loc=NUM_LOC, seed=seed)
    instances = env.generator(batch_size=[BATCH])
    rows = NUM_LOC if customers_only else NUM_LOC + 1
    gen = torch.Generator().manual_seed(seed)
    instances["demand_history"] = torch.rand(BATCH, rows, HORIZON, generator=gen)
    return env, instances


# ---------------------------------------------------------------------------------------------- forecasters


@pytest.mark.parametrize("cls", [GatedRecurrentUnitDemandPredictor, LongShortTermMemoryDemandPredictor])
def test_predictor_shapes_and_bidirectional(cls: type) -> None:
    torch.manual_seed(0)
    assert cls(hidden_dim=8)(torch.rand(6, 5, 1)).shape == (6, 1)
    assert cls(hidden_dim=8, bidirectional=True, num_layers=1, dropout=0.0)(torch.rand(6, 5, 1)).shape == (6, 1)


@pytest.mark.parametrize("predictor_type", ["gru", "lstm"])
def test_predictor_learns_a_simple_series(predictor_type: str) -> None:
    """Next value of ``a, a + d, a + 2d, ...``: a few Adam steps must cut the error substantially."""
    torch.manual_seed(0)
    model = build_demand_predictor(predictor_type, hidden_dim=16, num_layers=1, dropout=0.0)
    gen = torch.Generator().manual_seed(1)
    start, step = torch.rand(64, 1, generator=gen), 0.1 * torch.rand(64, 1, generator=gen)
    series = start + step * torch.arange(5).float()
    x, y = series[:, :4].unsqueeze(-1), series[:, 4:]
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = float(torch.nn.functional.mse_loss(model(x), y).detach())
    for _ in range(150):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
    assert float(loss.detach()) < 0.25 * first


def test_unknown_predictor_type() -> None:
    with pytest.raises(ConfigurationError):
        build_demand_predictor("transformer")


def test_update_demand_history_rolls_the_window() -> None:
    history = torch.arange(12.0).view(1, 3, 4)
    updated = update_demand_history(history, torch.tensor([[100.0, 101.0, 102.0]]))
    assert torch.equal(updated[0, 1], torch.tensor([5.0, 6.0, 7.0, 101.0]))
    assert torch.equal(history[0, 1], torch.tensor([4.0, 5.0, 6.0, 7.0]))


# ---------------------------------------------------------------------------------------------- policy


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_forward_shapes_validity_and_finite_log_probs(env_name: str) -> None:
    env, instances = with_history(env_name)
    policy = tam(env_name)
    for strategy in ("greedy", "sampling"):
        out = policy(env.reset(instances), env, strategy=strategy)  # type: ignore[attr-defined]
        check_policy_output(out, batch_size=BATCH)
        assert torch.isfinite(out["log_likelihood"]).all()
        assert env.check_solution(instances, out["actions"]).all()  # type: ignore[attr-defined]
    multi = policy(env.reset(instances), env, strategy="multistart_sampling")  # type: ignore[attr-defined]
    check_policy_output(multi, batch_size=BATCH * NUM_LOC)


@pytest.mark.parametrize("predictor_type", ["gru", "lstm"])
def test_history_changes_the_embeddings_and_missing_history_is_zeros(predictor_type: str) -> None:
    env, instances = with_history("cvrp")
    policy = tam("cvrp", predictor_type=predictor_type).eval()
    encoder = policy.encoder
    assert isinstance(encoder, TemporalEncoder)
    td = env.reset(instances)  # type: ignore[attr-defined]
    with torch.no_grad():
        with_hist = encoder(td)
        cold = td.clone()
        del cold["demand_history"]
        zeros = td.clone()
        zeros["demand_history"] = torch.zeros_like(td["demand_history"])
        assert not torch.allclose(with_hist, encoder(cold))
        torch.testing.assert_close(encoder(cold), encoder(zeros))
    assert "demand_history" not in cold  # the encoder does not write into its input


def test_customer_only_history_gets_a_zero_depot_row() -> None:
    env, instances = with_history("cvrp", customers_only=True)
    policy = tam("cvrp").eval()
    td = env.reset(instances)  # type: ignore[attr-defined]
    full = td.clone()
    full["demand_history"] = torch.cat([torch.zeros(BATCH, 1, HORIZON), td["demand_history"]], dim=1)
    with torch.no_grad():
        torch.testing.assert_close(policy.encoder(td), policy.encoder(full))  # type: ignore[misc]


def test_gradients_reach_the_forecaster_and_the_encoder() -> None:
    env, instances = with_history("cvrp")
    policy = tam("cvrp")
    out = policy(env.reset(instances), env, strategy="sampling")  # type: ignore[attr-defined]
    out["log_likelihood"].sum().backward()
    encoder = policy.encoder
    assert isinstance(encoder, TemporalEncoder)
    for module in (encoder.demand_predictor, encoder.init_embedding, encoder.layers):
        grads = [p.grad for p in module.parameters() if p.requires_grad]
        assert grads and all(g is not None for g in grads) and any(g.abs().sum() > 0 for g in grads)  # type: ignore[union-attr]


def test_reinforce_training_steps_finite() -> None:
    env, instances = with_history("cvrp")
    policy = tam("cvrp")
    algo = REINFORCE(env, policy, baseline="exponential", optimizer_kwargs={"lr": 1e-3}, seed=0)
    before = [p.detach().clone() for p in policy.parameters()]
    for _ in range(3):
        metrics = algo.train_step(instances)  # type: ignore[arg-type]
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert any(not torch.equal(b, p) for b, p in zip(before, policy.parameters()))


def test_seeded_determinism() -> None:
    env, instances = with_history("op")
    outs = [tam("op", seed=5)(env.reset(instances), env, strategy="sampling") for _ in range(2)]  # type: ignore[attr-defined]
    assert torch.equal(outs[0]["actions"], outs[1]["actions"])
    torch.testing.assert_close(outs[0]["log_likelihood"], outs[1]["log_likelihood"])


def test_registry_lookup_after_load_all() -> None:
    assert "temporal_attention_model" not in load_all()
    assert MODEL_REGISTRY.get("nco_temporal_am") is TemporalAMPolicy


def test_unknown_keyword_arguments_are_rejected() -> None:
    with pytest.raises(ConfigurationError, match="predictor_layer"):
        TemporalAMPolicy("tsp", embed_dim=16, hidden_dim=32, n_heads=2, predictor_layer=1)
    with pytest.raises(ConfigurationError, match="horizon"):
        MoETemporalAMPolicy("tsp", embed_dim=16, hidden_dim=32, n_heads=2, horizon=3)
