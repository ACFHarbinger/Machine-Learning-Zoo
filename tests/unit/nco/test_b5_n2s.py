"""Tests of the N2S improvement policy (src.models.nco.n2s) on the tsp_kopt environment."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.exceptions import ConfigurationError
from src.exceptions import EnvironmentError as RoutingEnvError
from src.models.nco.n2s import N2S, N2SEncoder, N2SPolicy, execute_n2s_request_move, update_n2s_history
from src.models.nco.n2s.partners import resolve_partner_ids

from . import b5_helpers as h

N = h.NUM_LOC + 1
HALF = h.NUM_LOC // 2


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run the tiny models on one intra-op thread."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _precedence_ok(solution: torch.Tensor) -> torch.Tensor:
    """Every canonical pickup u (1..HALF) precedes its delivery u + HALF."""
    pos = torch.empty_like(solution)
    pos.scatter_(1, solution, torch.arange(N).expand_as(solution).clone())
    pickups = torch.arange(1, HALF + 1)
    return (pos[:, pickups] < pos[:, pickups + HALF]).all(dim=1)


@pytest.mark.parametrize("strategy", ["greedy", "sampling"])
def test_forward_shapes_logprobs_and_valid_tours(strategy: str) -> None:
    out = h.check_forward("n2s", strategy)
    assert out["actions"].shape == (h.BATCH, h.STEPS, 4)
    assert out["partner_ids"].shape == (h.BATCH, N)
    assert _precedence_ok(out["solution"]).all()
    # Removed requests are canonical (pickup, delivery) pairs.
    assert torch.equal(out["actions"][..., 1], out["actions"][..., 0] + HALF)


def test_gradients_reach_the_encoder() -> None:
    h.check_gradients("n2s")


def test_replay_reproduces_moves_and_log_likelihood() -> None:
    h.check_replay("n2s")


def test_seeded_determinism() -> None:
    h.check_determinism("n2s")


def test_multistart_shapes() -> None:
    h.check_multistart("n2s")


def test_ppo_training_steps() -> None:
    h.check_ppo_steps("n2s")


def test_registry_lookup_after_load_all() -> None:
    h.check_registry("n2s", "nco_n2s", N2SPolicy)


def test_deepcopy_keeps_sampling_stream() -> None:
    h.check_pickle("n2s")


def test_canonical_partner_map_and_odd_customer_count_is_rejected() -> None:
    env = h.make_env()
    td = h.reset_batch(env)
    p = resolve_partner_ids(td, h.BATCH, N, torch.device("cpu"), {})
    assert p[0, 0] == 0 and p[0, 1] == 1 + HALF and p[0, 1 + HALF] == 1
    odd_env = h.make_env(num_loc=9)
    with pytest.raises(ConfigurationError):
        h.make_policy("n2s")(h.reset_batch(odd_env), odd_env, max_steps=1)


def test_initial_tour_is_canonical_unless_a_feasible_one_is_given() -> None:
    env, policy = h.make_env(), h.make_policy("n2s")
    instances = env.generator(batch_size=[2])
    state = policy.prepare_state(instances, env)
    canonical = torch.tensor([0, *range(1, HALF + 1), *range(HALF + 1, N)])
    assert torch.equal(state["solution"], canonical.expand(2, -1))
    feasible = torch.tensor([0, 1, 6, 2, 7, 3, 8, 4, 9, 5, 10]).expand(2, -1).clone()
    instances["solution"] = feasible
    assert torch.equal(policy.prepare_state(instances, env)["solution"], feasible)
    infeasible = torch.tensor([0, 6, 1, 2, 7, 3, 8, 4, 9, 5, 10]).expand(2, -1).clone()
    instances["solution"] = infeasible
    assert torch.equal(policy.prepare_state(instances, env)["solution"], canonical.expand(2, -1))
    with pytest.raises(RoutingEnvError):
        policy.prepare_state(instances, env, reject_infeasible=True)


def test_request_move_executor() -> None:
    sol = torch.tensor([[0, 1, 2, 6, 7, 3, 8, 4, 9, 5, 10]])
    # Remove request (2, 7), reinsert pickup 2 after node 4 and delivery 7 after node 9.
    new = execute_n2s_request_move(sol, torch.tensor([[2, 7, 4, 9]]))
    assert new.tolist() == [[0, 1, 6, 3, 8, 4, 2, 9, 7, 5, 10]]
    # j == k inserts the pickup right before the delivery.
    same = execute_n2s_request_move(sol, torch.tensor([[2, 7, 0, 0]]))
    assert same.tolist() == [[0, 2, 7, 1, 6, 3, 8, 4, 9, 5, 10]]
    with pytest.raises(RoutingEnvError):
        execute_n2s_request_move(sol, torch.tensor([[2, 7, 9, 4]]))  # pickup anchor after delivery anchor
    with pytest.raises(RoutingEnvError):
        execute_n2s_request_move(sol, torch.tensor([[2, 7, 2, 9]]))  # anchor is a removed node


def test_history_counts_window_and_recency() -> None:
    history = torch.zeros(1, 6, 4)
    queue: list[tuple[torch.Tensor, torch.Tensor]] = []
    for rem, pair in [(1, 4), (2, 5), (1, 4)]:
        update_n2s_history(history, torch.tensor([[rem, pair, 0, 0]]), queue, window_size=2)
    # Window of 2: the first (1, 4) dropped out, the last (1, 4) and (2, 5) remain.
    assert history[0, :, 0].tolist() == [0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    assert history[0, :, 1].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]  # last move
    assert history[0, :, 2].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]  # the one before
    assert history[0, :, 3].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]


def test_encoder_clamps_neighbours_on_small_instances() -> None:
    env = h.make_env()
    td = h.reset_batch(env)
    enc = N2SEncoder(embed_dim=h.EMBED, num_heads=2, k_neighbors=20)  # upstream default, more than 11 nodes
    assert enc(td).shape == (h.BATCH, N, h.EMBED)
    small = N2SEncoder(embed_dim=h.EMBED, num_heads=2, k_neighbors=3)
    mask = small.neighborhood_mask(torch.rand(2, N, 2))
    assert (~mask).sum(-1).eq(4).all()  # itself + 3 neighbours


def test_model_wrapper_forwards_to_the_policy() -> None:
    env = h.make_env()
    torch.manual_seed(0)
    model = N2S(env=env, embed_dim=h.EMBED, num_heads=2, k_neighbors=4)
    out = model(h.reset_batch(env), max_steps=2)
    assert out["actions"].shape == (h.BATCH, 2, 4)
