"""Tests of the mixture-of-experts layers and the MoE policies (src.models.nco.moe, subnets/modules/moe_*)."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator

import pytest
import torch
from src.envs.routing import get_env
from src.exceptions import ConfigurationError
from src.models.nco import load_all
from src.models.nco.common import check_policy_output
from src.models.nco.common.autoregressive import AutoregressivePolicy
from src.models.nco.moe import DEFAULT_MOE_KWARGS, MoEPolicy, MoETemporalAMPolicy
from src.models.nco.subnets.decoders.glimpse_pointer import GlimpsePointerDecoder
from src.models.nco.subnets.encoders.moe import MoEGraphAttentionEncoder
from src.models.nco.subnets.modules.moe_dispatcher import SparseDispatcher
from src.models.nco.subnets.modules.moe_feed_forward import MoEFeedForward
from src.models.nco.subnets.modules.moe_layer import MoE
from src.models.nco.subnets.modules.pointer_attn_moe import PointerAttnMoE
from src.models.registry import MODEL_REGISTRY
from src.pipeline.nco import REINFORCE

ENV_NAMES = ["tsp", "cvrp", "op", "pctsp"]
NUM_LOC = 10
BATCH = 4
SMALL = {"embed_dim": 16, "hidden_dim": 32, "n_encode_layers": 1, "n_heads": 2}


@pytest.fixture(autouse=True, scope="module")
def _single_torch_thread() -> Iterator[None]:
    """Run the tiny models on one intra-op thread (oversubscription makes them much slower)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def moe_policy(env_name: str, seed: int = 0) -> AutoregressivePolicy:
    """Tiny MoE policy with encoder and decoder experts."""
    torch.manual_seed(seed)
    return MoEPolicy(env_name, moe_kwargs=DEFAULT_MOE_KWARGS, seed=seed, dropout_rate=0.0, **SMALL)


def moe_temporal_policy(env_name: str, seed: int = 0) -> AutoregressivePolicy:
    """Tiny MoE temporal attention model."""
    torch.manual_seed(seed)
    return MoETemporalAMPolicy(env_name, seed=seed, dropout_rate=0.0, temporal_horizon=3, **SMALL)


POLICIES: dict[str, Callable[[str, int], AutoregressivePolicy]] = {
    "moe": moe_policy,
    "moe_temporal": moe_temporal_policy,
}


# ---------------------------------------------------------------------------------------------- layers


def test_dispatcher_combine_equals_dense_gate_weighted_sum() -> None:
    torch.manual_seed(0)
    experts = [torch.nn.Linear(5, 3) for _ in range(4)]
    gates = torch.tensor([[0.7, 0.3, 0.0, 0.0], [0.0, 0.0, 0.4, 0.6], [0.5, 0.0, 0.0, 0.5]])
    x = torch.randn(3, 5)
    dispatcher = SparseDispatcher(4, gates)
    parts = dispatcher.dispatch(x)
    assert [p.size(0) for p in parts] == [2, 1, 1, 2]
    combined = dispatcher.combine([experts[i](parts[i]) for i in range(4)])
    dense = sum(gates[:, i : i + 1] * experts[i](x) for i in range(4))
    torch.testing.assert_close(combined, dense)


def test_moe_gates_are_sparse_top_k_and_normalised() -> None:
    torch.manual_seed(0)
    moe = MoE(input_size=8, output_size=8, num_experts=5, k=2)
    torch.nn.init.normal_(moe.w_gate)
    moe.eval()
    gates, load = moe.noisy_top_k_gating(torch.randn(20, 8), train=False)
    assert ((gates > 0).sum(dim=1) == 2).all()
    torch.testing.assert_close(gates.sum(dim=1), torch.ones(20), atol=1e-5, rtol=0)
    assert int(load.sum()) == 40


def test_moe_shapes_aux_loss_and_gate_gradient() -> None:
    torch.manual_seed(0)
    moe = MoE(input_size=8, output_size=6, num_neurons=[16], num_experts=4, k=2)
    moe.train()
    x = torch.randn(3, 7, 8)
    out = moe(x, loss_coef=1.0)
    assert out.shape == (3, 7, 6)
    assert torch.isfinite(moe.aux_loss) and float(moe.aux_loss.detach()) >= 0.0
    (out.sum() + moe.aux_loss).backward()
    assert moe.w_gate.grad is not None and moe.w_gate.grad.abs().sum() > 0
    assert moe.w_noise.grad is not None and moe.w_noise.grad.abs().sum() > 0


def test_moe_aux_loss_is_detached_without_coefficient() -> None:
    torch.manual_seed(0)
    moe = MoE(input_size=8, output_size=6, num_experts=4, k=2)
    moe.train()
    moe(torch.randn(5, 8))
    assert moe.aux_loss.grad_fn is None
    moe(torch.randn(5, 8), loss_coef=0.5)
    assert moe.aux_loss.grad_fn is not None
    clone = copy.deepcopy(moe)  # a graph-attached aux_loss must not break copying
    assert clone.aux_loss.grad_fn is None
    torch.testing.assert_close(clone.aux_loss, moe.aux_loss.detach())


def test_moe_rejects_k_above_num_experts() -> None:
    with pytest.raises(ConfigurationError):
        MoE(input_size=4, output_size=4, num_experts=2, k=3)


def test_moe_feed_forward_and_pointer_shapes() -> None:
    torch.manual_seed(0)
    ffn = MoEFeedForward(16, 32, "relu", None, None, None, None, None)
    assert ffn(torch.randn(2, 9, 16)).shape == (2, 9, 16)
    ptr = PointerAttnMoE(embed_dim=16, num_heads=2).eval()
    q, nodes = torch.randn(2, 1, 16), torch.randn(2, 9, 16)
    feasible = torch.ones(2, 9, dtype=torch.bool)
    feasible[0, 3:] = False
    logits = ptr(q, nodes, nodes, nodes, feasible)
    assert logits.shape == (2, 1, 9) and torch.isfinite(logits).all()


def test_moe_encoder_layers_hold_experts() -> None:
    torch.manual_seed(0)
    enc = MoEGraphAttentionEncoder(n_heads=2, embed_dim=16, n_layers=2, feed_forward_hidden=32, num_experts=3, k=1)
    assert enc(torch.randn(3, 10, 16)).shape == (3, 10, 16)
    moes = [m for m in enc.modules() if isinstance(m, MoE)]
    assert len(moes) == 2 and all(len(m.experts) == 3 and m.k == 1 for m in moes)


# ---------------------------------------------------------------------------------------------- policies


@pytest.mark.parametrize("kind", sorted(POLICIES))
@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_forward_shapes_validity_and_finite_log_probs(kind: str, env_name: str) -> None:
    env = get_env(env_name, num_loc=NUM_LOC, seed=0)
    instances = env.generator(batch_size=[BATCH])
    policy = POLICIES[kind](env_name, 0)
    for strategy in ("greedy", "sampling"):
        out = policy(env.reset(instances), env, strategy=strategy)
        check_policy_output(out, batch_size=BATCH)
        assert torch.isfinite(out["log_likelihood"]).all() and (out["log_likelihood"] <= 1e-5).all()
        assert env.check_solution(instances, out["actions"]).all()
    multi = policy(env.reset(instances), env, strategy="multistart_greedy")
    check_policy_output(multi, batch_size=BATCH * NUM_LOC)
    assert env.check_solution(instances.repeat_interleave(NUM_LOC, dim=0), multi["actions"]).all()


def test_moe_policy_builds_encoder_and_decoder_experts_from_moe_kwargs() -> None:
    moe_kwargs = {"encoder": {"num_experts": 3, "k": 1, "hidden_act": "ReLU"}, "decoder": {"num_experts": 5, "k": 2}}
    policy = MoEPolicy("cvrp", moe_kwargs=moe_kwargs, **SMALL)
    assert policy.total_experts == 3
    decoder_moe = policy.decoder.pointer_moe  # type: ignore[union-attr]
    assert decoder_moe is not None and decoder_moe.moe_out.num_experts == 5
    plain = MoEPolicy("cvrp", num_experts=4, k=2, **SMALL)
    assert plain.total_experts == 4 and plain.decoder.pointer_moe is None  # type: ignore[union-attr]


@pytest.mark.parametrize("kind", sorted(POLICIES))
def test_gradients_reach_encoder_experts(kind: str) -> None:
    env = get_env("cvrp", num_loc=NUM_LOC, seed=0)
    instances = env.generator(batch_size=[BATCH])
    policy = POLICIES[kind]("cvrp", 0)
    out = policy(env.reset(instances), env, strategy="sampling")
    out["log_likelihood"].sum().backward()
    moes = [m for m in policy.encoder.modules() if isinstance(m, MoE)]  # type: ignore[union-attr]
    assert moes
    expert_grads = [p.grad for m in moes for p in m.experts.parameters() if p.grad is not None]
    assert expert_grads and any(g.abs().sum() > 0 for g in expert_grads)
    init_grads = [p.grad for p in policy.encoder.init_embedding.parameters()]  # type: ignore[union-attr]
    assert all(g is not None for g in init_grads) and any(g.abs().sum() > 0 for g in init_grads)


@pytest.mark.parametrize("kind", sorted(POLICIES))
def test_reinforce_training_steps_finite(kind: str) -> None:
    env = get_env("tsp", num_loc=NUM_LOC, seed=0)
    policy = POLICIES[kind]("tsp", 0)
    before = [p.detach().clone() for p in policy.parameters()]
    algo = REINFORCE(env, policy, baseline="exponential", optimizer_kwargs={"lr": 1e-3}, seed=0)
    for _ in range(3):
        metrics = algo.train_step(env.generator(batch_size=[BATCH]))
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert any(not torch.equal(b, p) for b, p in zip(before, policy.parameters()))


@pytest.mark.parametrize("kind", sorted(POLICIES))
def test_seeded_determinism(kind: str) -> None:
    env = get_env("cvrp", num_loc=NUM_LOC, seed=0)
    instances = env.generator(batch_size=[BATCH])
    outs = []
    for _ in range(2):
        policy = POLICIES[kind]("cvrp", 3)
        torch.manual_seed(11)  # the training-mode gating noise uses the global RNG
        outs.append(policy(env.reset(instances), env, strategy="sampling"))
    assert torch.equal(outs[0]["actions"], outs[1]["actions"])
    torch.testing.assert_close(outs[0]["log_likelihood"], outs[1]["log_likelihood"])


@pytest.mark.parametrize("kind", sorted(POLICIES))
def test_policy_deepcopies_after_training_mode_forward(kind: str) -> None:
    env = get_env("cvrp", num_loc=NUM_LOC, seed=0)
    instances = env.generator(batch_size=[BATCH])
    policy = POLICIES[kind]("cvrp", 0)
    policy.train()
    out = policy(env.reset(instances), env, strategy="sampling")
    clone = copy.deepcopy(policy)  # what RolloutBaseline.setup, EMA copies and snapshots do
    out["log_likelihood"].sum().backward()  # the original graph is still usable
    clone.eval()
    policy.eval()
    a = policy(env.reset(instances), env, strategy="greedy")
    b = clone(env.reset(instances), env, strategy="greedy")
    assert torch.equal(a["actions"], b["actions"])


def _reference_one_to_many_logits(
    query: torch.Tensor,
    glimpse_k: torch.Tensor,
    glimpse_v: torch.Tensor,
    logit_k: torch.Tensor,
    blocked: torch.Tensor,
    n_heads: int,
    tanh_clipping: float,
) -> torch.Tensor:
    """Independent re-statement of upstream's glimpse logits (head-split keys, mean over heads, tanh clip)."""
    batch, steps, embed_dim = query.shape
    d = embed_dim // n_heads

    def heads(x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), x.size(1), n_heads, d).transpose(1, 2)

    scores = torch.matmul(heads(query), heads(glimpse_k).transpose(-2, -1)) / math.sqrt(d)
    scores = scores.masked_fill(blocked.unsqueeze(1).unsqueeze(1), -math.inf)
    glimpse = torch.matmul(torch.softmax(scores, dim=-1), heads(glimpse_v))
    glimpse = glimpse.transpose(1, 2).reshape(batch, steps, embed_dim)
    q_final = glimpse.view(batch, steps, n_heads, d).transpose(1, 2)
    logits = (torch.matmul(q_final, heads(logit_k).transpose(-2, -1)) / math.sqrt(d)).mean(dim=1)
    return (torch.tanh(logits) * tanh_clipping).squeeze(1)


@pytest.mark.parametrize("env_name", ["tsp", "cvrp"])
def test_glimpse_decoder_matches_upstream_head_averaged_logits(env_name: str) -> None:
    torch.manual_seed(0)
    env = get_env(env_name, num_loc=NUM_LOC, seed=0)
    td = env.reset(env.generator(batch_size=[BATCH]))
    td["action_mask"][:, 2] = False  # extra infeasible node so the inner mask matters
    decoder = GlimpsePointerDecoder(env_name, embed_dim=16, n_heads=4)
    node_embeddings = torch.randn(BATCH, NUM_LOC + 1, 16)
    td, env, cache = decoder.pre_decoder_hook(td, env, node_embeddings)
    logits, mask = decoder(td, cache)
    query = decoder.project_step_context(decoder.context_embedding(node_embeddings, td))
    glimpse_k, glimpse_v, logit_k = decoder.project_node_embeddings(node_embeddings).chunk(3, dim=-1)
    expected = _reference_one_to_many_logits(query, glimpse_k, glimpse_v, logit_k, ~mask, 4, decoder.tanh_clipping)
    torch.testing.assert_close(logits[mask], expected[mask])
    # TSP's context is the bare current node, so the learned query projection of upstream's fallback is used;
    # the CVRP context projects its state features itself.
    assert isinstance(decoder.project_step_context, torch.nn.Linear) == (env_name == "tsp")
    assert not hasattr(decoder, "project_out")


def test_glimpse_decoder_rejects_indivisible_heads() -> None:
    with pytest.raises(ConfigurationError):
        GlimpsePointerDecoder("tsp", embed_dim=10, n_heads=4)


def test_registry_lookup_after_load_all() -> None:
    assert not {k: v for k, v in load_all().items() if k in {"moe", "temporal_attention_model"}}
    assert MODEL_REGISTRY.get("nco_moe") is MoEPolicy
    assert MODEL_REGISTRY.get("nco_moe_temporal_am") is MoETemporalAMPolicy
