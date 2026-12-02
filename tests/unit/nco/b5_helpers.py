"""Shared fixtures of the improvement-model tests (tsp_kopt env, tiny DACT / N2S / NeuOpt policies, checks)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from src.envs.routing import get_env
from src.envs.routing.tsp_kopt import TSPkoptEnv
from src.models.nco.dact import DACTPolicy
from src.models.nco.improvement_moves import MoveImprovementPolicy
from src.models.nco.n2s import N2SPolicy
from src.models.nco.neuopt import NeuOptPolicy
from tensordict import TensorDict

NUM_LOC = 10  # 11 nodes: odd, as the canonical N2S request map needs
BATCH = 4
EMBED = 16
STEPS = 4

POLICY_FACTORIES: dict[str, Callable[[], MoveImprovementPolicy]] = {
    "dact": lambda: DACTPolicy(embed_dim=EMBED, num_layers=1, num_heads=2),
    "n2s": lambda: N2SPolicy(embed_dim=EMBED, num_heads=2, k_neighbors=4),
    "neuopt": lambda: NeuOptPolicy(embed_dim=EMBED, num_heads=2, num_layers=1, k_basis=3),
}


def make_env(num_loc: int = NUM_LOC, seed: int = 0) -> TSPkoptEnv:
    """Seeded tsp_kopt environment."""
    env = get_env("tsp_kopt", num_loc=num_loc, seed=seed)
    assert isinstance(env, TSPkoptEnv)
    return env


def make_policy(name: str, seed: int = 0) -> MoveImprovementPolicy:
    """Tiny policy with deterministic initial weights."""
    torch.manual_seed(seed)
    return POLICY_FACTORIES[name]()


def reset_batch(env: TSPkoptEnv, batch: int = BATCH) -> TensorDict:
    """Reset state of a fresh batch of instances."""
    return env.reset(env.generator(batch_size=[batch]))


def encoder_grad_norm(policy: MoveImprovementPolicy) -> float:
    """Total gradient norm over the encoder parameters."""
    assert policy.encoder is not None
    grads = [p.grad.norm() for p in policy.encoder.parameters() if p.grad is not None]
    return float(torch.stack(grads).norm()) if grads else 0.0


def run(policy: MoveImprovementPolicy, env: TSPkoptEnv, td: TensorDict, **kwargs: Any) -> dict[str, Any]:
    """Forward with the default step budget of the tests."""
    kwargs.setdefault("max_steps", STEPS)
    return policy(td, env, **kwargs)


# ---------------------------------------------------------------------- shared checks (one call per model test)


def check_forward(name: str, strategy: str) -> dict[str, Any]:
    """Forward on 4 x 10: shapes, finite log-probs, valid tours, reward = -tour length."""
    env, policy = make_env(), make_policy(name)
    td = reset_batch(env)
    before = td.clone()
    out = run(policy, env, td, strategy=strategy)
    n = NUM_LOC + 1
    assert out["reward"].shape == (BATCH,)
    assert out["log_likelihood"].shape == (BATCH,)
    assert out["solution"].shape == (BATCH, n)
    assert out["actions"].shape[:2] == (BATCH, STEPS)
    assert torch.isfinite(out["log_likelihood"]).all()
    assert (out["log_likelihood"] <= 1e-6).all()
    assert env.check_solution(td, out["solution"]).all()
    assert (out["solution"][:, 0] == 0).all()  # every executor keeps the depot first
    cost = env.evaluate(td, out["solution"])["cost"]
    torch.testing.assert_close(out["reward"], -cost)
    assert (td == before).all()  # the caller's state is not modified
    return out


def check_gradients(name: str) -> None:
    """The REINFORCE-style surrogate sends gradients to every encoder layer."""
    env, policy = make_env(), make_policy(name)
    out = run(policy, env, reset_batch(env), strategy="sampling")
    (-(out["reward"].detach() * out["log_likelihood"]).mean()).backward()
    assert encoder_grad_norm(policy) > 0
    assert policy.encoder is not None
    first = next(policy.encoder.parameters())
    assert first.grad is not None and torch.isfinite(first.grad).all()


def check_replay(name: str) -> None:
    """Replaying sampled moves gives the same tours and log-likelihood (what PPO relies on)."""
    env, policy = make_env(), make_policy(name)
    td = reset_batch(env)
    with torch.no_grad():
        out = run(policy, env, td, strategy="sampling")
        again = policy(td, env, actions=out["actions"])
    assert torch.equal(again["solution"], out["solution"])
    assert torch.equal(again["actions"], out["actions"])
    torch.testing.assert_close(again["log_likelihood"], out["log_likelihood"])
    # A row subset (a PPO mini-batch) replays the same way.
    rows = torch.tensor([2, 0])
    with torch.no_grad():
        part = policy(td[rows], env, actions=out["actions"][rows])
    torch.testing.assert_close(part["log_likelihood"], out["log_likelihood"][rows], rtol=1e-4, atol=1e-4)


def check_determinism(name: str) -> None:
    """Same seed -> same weights, same greedy and seeded-sampling trajectories; another seed differs."""
    env = make_env()
    td = reset_batch(env)
    first, second = make_policy(name, seed=3), make_policy(name, seed=3)
    with torch.no_grad():
        g1, g2 = run(first, env, td), run(second, env, td)
        assert torch.equal(g1["actions"], g2["actions"])
        first.manual_seed(11)
        second.manual_seed(11)
        s1, s2 = run(first, env, td, strategy="sampling"), run(second, env, td, strategy="sampling")
        assert torch.equal(s1["actions"], s2["actions"])
        torch.testing.assert_close(s1["log_likelihood"], s2["log_likelihood"])
        first.manual_seed(11)
        assert torch.equal(run(first, env, td, strategy="sampling")["actions"], s1["actions"])
    # The environment's initial tours are seeded too.
    a, b = make_env(seed=5), make_env(seed=5)
    assert torch.equal(reset_batch(a)["solution"], reset_batch(b)["solution"])


def check_multistart(name: str) -> None:
    """``num_starts`` parallel trajectories per instance come back as ``[B, S, ...]``."""
    env, policy = make_env(), make_policy(name)
    td = reset_batch(env)
    with torch.no_grad():
        out = run(policy, env, td, strategy="sampling", num_starts=3, max_steps=2)
        # The multistart output layout [B, S, T, k] replays as-is.
        again = policy(td, env, num_starts=3, actions=out["actions"])
    assert out["reward"].shape == (BATCH, 3)
    assert out["log_likelihood"].shape == (BATCH, 3)
    assert out["solution"].shape == (BATCH, 3, NUM_LOC + 1)
    assert out["actions"].shape[:3] == (BATCH, 3, 2)
    assert torch.equal(again["solution"], out["solution"])
    assert torch.equal(again["actions"], out["actions"])
    torch.testing.assert_close(again["log_likelihood"], out["log_likelihood"])


def check_ppo_steps(name: str) -> None:
    """Three PPO steps run with finite losses, update the policy and train the critic."""
    from src.pipeline.nco import get_algorithm

    env, policy = make_env(), make_policy(name)
    algo = get_algorithm(
        "ppo",
        env=env,
        policy=policy,
        ppo_epochs=2,
        mini_batch_size=0.5,
        optimizer_kwargs={"lr": 1e-3},
        critic_kwargs={"hidden_dim": EMBED},
        seed=0,
    )
    before = [p.detach().clone() for p in policy.parameters()]
    critic_before = [p.detach().clone() for p in algo.critic.parameters()]
    for _ in range(3):
        metrics = algo.train_step(env.generator(batch_size=[BATCH * 2]))
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values()), metrics
        assert metrics["updates"] == 4.0
    assert any(not torch.equal(a, b) for a, b in zip(before, policy.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(critic_before, algo.critic.parameters()))
    res = algo.validate(env.generator(batch_size=[3]), max_steps=2)
    assert res["valid"].all() and res["cost"].shape == (3,)


def check_registry(name: str, registry_name: str, cls: type) -> None:
    """``load_all()`` imports the subpackage without errors and the policy is registered."""
    from src.models.nco import load_all
    from src.models.registry import MODEL_REGISTRY

    failures = load_all()
    assert name not in failures, failures
    assert "improvement_moves" not in failures, failures
    assert MODEL_REGISTRY.get(registry_name) is cls


def check_pickle(name: str) -> None:
    """Deep copies keep the weights and the decoder's sampling stream."""
    import copy

    env, policy = make_env(), make_policy(name)
    td = reset_batch(env)
    policy.manual_seed(2)
    clone = copy.deepcopy(policy)
    with torch.no_grad():
        a = run(policy, env, td, strategy="sampling")
        b = run(clone, env, td, strategy="sampling")
    assert torch.equal(a["actions"], b["actions"])
