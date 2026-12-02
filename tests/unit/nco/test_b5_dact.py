"""Tests of the DACT improvement policy (src.models.nco.dact) on the tsp_kopt environment."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from src.models.nco.dact import DACT, DACTDecoder, DACTEncoder, DACTPolicy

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
    out = h.check_forward("dact", strategy)
    assert out["actions"].shape == (h.BATCH, h.STEPS, 2)
    assert (out["actions"][..., 0] != out["actions"][..., 1]).all()  # diagonal masked


def test_gradients_reach_the_encoder() -> None:
    h.check_gradients("dact")


def test_replay_reproduces_moves_and_log_likelihood() -> None:
    h.check_replay("dact")


def test_seeded_determinism() -> None:
    h.check_determinism("dact")


def test_multistart_shapes() -> None:
    h.check_multistart("dact")


def test_ppo_training_steps() -> None:
    h.check_ppo_steps("dact")


def test_registry_lookup_after_load_all() -> None:
    h.check_registry("dact", "nco_dact", DACTPolicy)


def test_deepcopy_keeps_sampling_stream() -> None:
    h.check_pickle("dact")


def test_moves_are_the_env_2opt() -> None:
    """Each DACT step is exactly the environment's 2-opt of the chosen node pair."""
    env, policy = h.make_env(), h.make_policy("dact")
    td = h.reset_batch(env)
    out = policy(td, env, strategy="sampling", max_steps=3)
    state, ok = env.replay_actions(td, out["actions"])
    assert ok.all()
    assert torch.equal(state["solution"], out["solution"])


def test_encoder_outputs_two_aspects_and_cpe_depends_on_the_tour() -> None:
    env = h.make_env()
    td = h.reset_batch(env)
    enc = DACTEncoder(embed_dim=h.EMBED, num_layers=2, num_heads=2)
    node_h, pos_g = enc(td)
    assert node_h.shape == pos_g.shape == (h.BATCH, h.NUM_LOC + 1, h.EMBED)
    cpe = enc.cyclic_positions(td["solution"], h.NUM_LOC + 1)
    assert cpe.shape == (h.BATCH, h.NUM_LOC + 1, h.EMBED)
    assert cpe.abs().max() <= 1.0 + 1e-6
    rolled = enc.cyclic_positions(td["solution"].flip(1), h.NUM_LOC + 1)
    assert not torch.allclose(cpe, rolled)


def test_decoder_masks_the_diagonal_and_scores_given_pairs() -> None:
    env = h.make_env()
    td = h.reset_batch(env)
    torch.manual_seed(0)
    enc, dec = DACTEncoder(h.EMBED, 1, 2), DACTDecoder(h.EMBED, 2)
    emb = enc(td)
    logits = dec.pair_logits(emb).view(h.BATCH, h.NUM_LOC + 1, h.NUM_LOC + 1)
    assert torch.isneginf(torch.diagonal(logits, dim1=1, dim2=2)).all()
    move = torch.tensor([[1, 2], [3, 0], [4, 7], [10, 5]])
    log_p, scored = dec(td, emb, env, move=move)
    assert torch.equal(scored, move)
    expected = torch.log_softmax(logits.view(h.BATCH, -1), -1)[torch.arange(h.BATCH), move[:, 0] * 11 + move[:, 1]]
    torch.testing.assert_close(log_p, expected)
    # A single embedding tensor goes through the position adapter.
    log_p_single, _ = dec(td, emb[0], env)
    assert torch.isfinite(log_p_single).all()


def test_model_wrapper_loss_backpropagates() -> None:
    env = h.make_env()
    torch.manual_seed(0)
    model = DACT(env, policy_kwargs={"embed_dim": h.EMBED, "num_layers": 1, "num_heads": 2})
    out = model.shared_step(env.generator(batch_size=[h.BATCH]), 0, phase="train")
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert h.encoder_grad_norm(model.policy) > 0
