"""Tests of the NeuOpt improvement policy (src.models.nco.neuopt) on the tsp_kopt environment."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.models.nco.neuopt import NeuOpt, NeuOptDecoder, NeuOptEncoder, NeuOptPolicy, execute_neuopt_basis_sequence

from . import b5_helpers as h


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run the tiny models on one intra-op thread."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("strategy", ["greedy", "sampling"])
def test_forward_shapes_logprobs_and_valid_tours(strategy: str) -> None:
    out = h.check_forward("neuopt", strategy)
    assert out["actions"].shape == (h.BATCH, h.STEPS, 3)


def test_gradients_reach_the_encoder() -> None:
    h.check_gradients("neuopt")


def test_replay_reproduces_moves_and_log_likelihood() -> None:
    h.check_replay("neuopt")


def test_seeded_determinism() -> None:
    h.check_determinism("neuopt")


def test_multistart_shapes() -> None:
    h.check_multistart("neuopt")


def test_ppo_training_steps() -> None:
    h.check_ppo_steps("neuopt")


def test_registry_lookup_after_load_all() -> None:
    h.check_registry("neuopt", "nco_neuopt", NeuOptPolicy)


def test_deepcopy_keeps_sampling_stream() -> None:
    h.check_pickle("neuopt")


@pytest.mark.parametrize("k_basis", [2, 4])
def test_k_basis_sets_the_move_length(k_basis: int) -> None:
    env, policy = h.make_env(), h.make_policy("neuopt")
    td = h.reset_batch(env)
    out = policy(td, env, strategy="sampling", max_steps=3, k_basis=k_basis)
    assert out["actions"].shape == (h.BATCH, 3, k_basis)
    assert env.check_solution(td, out["solution"]).all()


def test_basis_sequence_executor_is_a_2opt_for_one_imove() -> None:
    sol = torch.tensor([[0, 1, 2, 3, 4, 5]])
    # S(1) removes edge 1-2, I(4) adds 1-4 and removes 4-5: the 2-opt that reverses 2..4.
    assert execute_neuopt_basis_sequence(sol, torch.tensor([[1, 4]])).tolist() == [[0, 1, 4, 3, 2, 5]]
    # Choosing succ(x_a) is the closing E-move: the tour is unchanged; padding with x_a is ignored.
    assert execute_neuopt_basis_sequence(sol, torch.tensor([[1, 2, 1]])).tolist() == [[0, 1, 2, 3, 4, 5]]
    out = execute_neuopt_basis_sequence(sol.repeat(3, 1), torch.tensor([[2, 5, 3], [0, 3, 5], [4, 1, 3]]))
    expected = torch.arange(6).expand(3, -1)
    assert torch.equal(out.sort(dim=1).values, expected)  # always a permutation
    assert (out[:, 0] == 0).all()


def test_decoder_closes_after_e_move_and_pads_with_anchor() -> None:
    env = h.make_env()
    td = h.reset_batch(env, batch=2)
    torch.manual_seed(0)
    enc, dec = NeuOptEncoder(h.EMBED, 2, 1), NeuOptDecoder(h.EMBED)
    emb = enc(td)
    anchor = td["solution"][:, 3]
    succ = td["solution"][:, 4]
    move = torch.stack([anchor, succ, anchor, anchor], dim=1)  # S, E, then padding
    log_p, scored = dec(td, emb, env, move=move)
    assert torch.equal(scored, move)
    assert torch.isfinite(log_p).all()
    # The padded steps add nothing: same log-probability as the two-step move.
    log_p2, _ = dec(td, emb, env, move=move[:, :2])
    torch.testing.assert_close(log_p, log_p2)
    # The S-move node keeps rank 0, so it is masked as an I-move target.
    mask = dec.cyclic_rank_mask(td, anchor, 2, h.NUM_LOC + 1)
    assert mask.gather(1, anchor.unsqueeze(-1)).all()
    assert not mask.gather(1, succ.unsqueeze(-1)).any()


def test_model_wrapper_forwards_to_the_policy() -> None:
    env = h.make_env()
    torch.manual_seed(0)
    model = NeuOpt(env=env, embed_dim=h.EMBED, num_heads=2, num_layers=1)
    out = model(h.reset_batch(env), max_steps=2)
    assert out["actions"].shape == (h.BATCH, 2, 2)
