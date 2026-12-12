from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from src.pipeline.core.reinforce.reinforce_baselines import (
    Baseline,
    BaselineDataset,
    CriticBaseline,
    ExponentialBaseline,
    NoBaseline,
    RolloutBaseline,
    WarmupBaseline,
)


class MockBaseline(Baseline):
    def eval(self, td, reward, env=None):  # type: ignore[override]
        return reward.new_full(reward.shape, reward.mean().item())


def test_no_baseline():
    baseline = NoBaseline()
    reward = torch.randn(5)
    v = baseline.eval(None, reward)  # type: ignore[arg-type]
    assert torch.equal(v, torch.zeros_like(reward))


def test_exponential_baseline_init():
    baseline = ExponentialBaseline(beta=0.9)
    assert baseline.beta == 0.9
    assert baseline.v is None


def test_exponential_baseline_eval():
    baseline = ExponentialBaseline(beta=0.8)
    c = torch.tensor([1.0, 2.0, 3.0])  # mean = 2.0

    v = baseline.eval(None, c)  # type: ignore[arg-type]
    assert pytest.approx(v[0].item()) == 2.0
    assert baseline.v is not None
    assert pytest.approx(baseline.v.item()) == 2.0

    c2 = torch.tensor([4.0, 5.0, 6.0])  # mean = 5.0
    # beta * 2.0 + (1-beta) * 5.0 = 0.8 * 2.0 + 0.2 * 5.0 = 2.6
    v2 = baseline.eval(None, c2)  # type: ignore[arg-type]
    assert pytest.approx(v2[0].item()) == 2.6
    assert pytest.approx(baseline.v.item()) == 2.6


def test_exponential_baseline_state_dict():
    baseline = ExponentialBaseline(beta=0.8)
    baseline.v = torch.tensor(1.5)
    assert baseline.running_mean is not None
    assert pytest.approx(baseline.running_mean.item()) == 1.5

    new_baseline = ExponentialBaseline(beta=0.8)
    new_baseline.v = torch.tensor(2.5)
    assert new_baseline.v is not None
    assert pytest.approx(new_baseline.v.item()) == 2.5


def test_critic_baseline():
    critic = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        critic.weight.fill_(1.0)
    baseline = CriticBaseline(critic)

    td = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    reward = torch.tensor([2.5, 3.5])
    v = baseline.eval(td, reward)  # type: ignore[arg-type]
    assert v.shape[0] == 2

    params = baseline.get_learnable_parameters()
    assert params == list(critic.parameters())


def test_warmup_baseline_init():
    inner = MockBaseline()
    baseline = WarmupBaseline(inner, n_epochs=2, warmup_exp_beta=0.8)
    assert baseline.baseline == inner
    assert baseline.alpha == 0.0
    assert isinstance(baseline.warmup_baseline, ExponentialBaseline)
    assert baseline.warmup_epochs == 2


def test_warmup_baseline_flow():
    inner = MockBaseline()
    baseline = WarmupBaseline(inner, n_epochs=10)

    assert baseline.alpha == 0.0

    x = torch.tensor([1.0])
    c = torch.tensor([2.0])

    v = baseline.eval(x, c)  # type: ignore[arg-type]
    assert pytest.approx(v.item()) == 2.0

    baseline.epoch_callback(MagicMock(), 0)
    assert baseline.alpha == 0.1

    baseline.alpha = 1.0
    v_final = baseline.eval(x, c)  # type: ignore[arg-type]
    assert pytest.approx(v_final.item()) == 2.0


def test_baseline_dataset():
    dataset = [10, 20, 30]
    baseline_vals = [1, 2, 3]
    ds = BaselineDataset(dataset, baseline_vals)

    assert len(ds) == 3
    item = ds[1]
    assert item["data"] == 20
    assert item["baseline"] == 2


def test_rollout_baseline_init():
    policy = nn.Linear(4, 1)
    baseline = RolloutBaseline(policy=policy, update_every=2, bl_alpha=0.05)
    assert baseline.baseline_policy is not None
    assert baseline.update_every == 2
    assert baseline.bl_alpha == 0.05


def test_rollout_baseline_epoch_callback():
    policy = nn.Linear(4, 1)
    baseline = RolloutBaseline(policy=policy, update_every=1)
    candidate = nn.Linear(4, 1)
    baseline.epoch_callback(candidate, 0)
    assert baseline.baseline_policy is not None
