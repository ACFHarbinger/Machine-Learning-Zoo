"""Tests for Slot Attention, src/models/sets/slot_attention.py."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pytest
import torch
from sklearn.metrics import adjusted_rand_score
from src.models.sets import SlotAttention, SlotSetAutoEncoder
from src.utils.registry import MODEL_REGISTRY


@pytest.fixture(autouse=True)
def few_threads() -> Iterator[None]:
    """Run on two threads: these tiny models are faster without thread contention on a busy host."""
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def gaussian_blobs(batch: int, per_blob: int, rng: np.random.Generator) -> tuple[torch.Tensor, np.ndarray]:
    """Point sets of three isotropic 2-D blobs (std 0.08) with centres in ``[-1, 1]^2`` at least 0.7 apart.

    Returns:
        ``(points, labels)``: points ``(batch, 3 * per_blob, 2)`` and the shared blob labels.
    """
    centres = rng.uniform(-1, 1, size=(batch, 3, 2))
    for i in range(batch):
        while True:
            dist = np.linalg.norm(centres[i][:, None] - centres[i][None], axis=-1) + 9.0 * np.eye(3)
            if dist.min() > 0.7:
                break
            centres[i] = rng.uniform(-1, 1, size=(3, 2))
    labels = np.repeat(np.arange(3), per_blob)
    points = centres[:, labels] + 0.08 * rng.standard_normal((batch, 3 * per_blob, 2))
    return torch.tensor(points, dtype=torch.float32), labels


def test_registry_lookup() -> None:
    assert MODEL_REGISTRY.get("slot_attention") is SlotAttention
    assert MODEL_REGISTRY.get("slot_set_autoencoder") is SlotSetAutoEncoder


def test_shapes_and_attention_normalisation() -> None:
    torch.manual_seed(0)
    sa = SlotAttention(input_dim=5, num_slots=4, slot_dim=8, mlp_hidden_dim=16)
    slots, attn = sa(torch.randn(3, 10, 5), return_attention=True)
    assert slots.shape == (3, 4, 8)
    assert attn.shape == (3, 10, 4)
    assert torch.allclose(attn.sum(-1), torch.ones(3, 10), atol=1e-5)


def test_equivariant_to_slot_permutation_and_invariant_to_input_permutation() -> None:
    torch.manual_seed(0)
    sa = SlotAttention(input_dim=4, num_slots=5, slot_dim=8, mlp_hidden_dim=16).eval()
    x = torch.randn(2, 12, 4)
    init = sa.sample_slots(2, generator=torch.Generator().manual_seed(3))
    slot_perm = torch.randperm(5)
    in_perm = torch.randperm(12)
    with torch.no_grad():
        base, attn = sa(x, slots_init=init, return_attention=True)
        permuted, attn_p = sa(x, slots_init=init[:, slot_perm], return_attention=True)
        assert torch.allclose(base[:, slot_perm], permuted, atol=1e-5)
        assert torch.allclose(attn[..., slot_perm], attn_p, atol=1e-5)
        assert torch.allclose(base, sa(x[:, in_perm], slots_init=init), atol=1e-5)


def test_padding_under_mask_is_ignored() -> None:
    torch.manual_seed(0)
    sa = SlotAttention(input_dim=3, num_slots=3, slot_dim=8, mlp_hidden_dim=16).eval()
    real = torch.randn(1, 6, 3)
    padded = torch.cat([real, 20.0 * torch.randn(1, 4, 3)], dim=1)
    mask = torch.tensor([[True] * 6 + [False] * 4])
    init = sa.sample_slots(1, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.allclose(sa(real, slots_init=init), sa(padded, mask, slots_init=init), atol=1e-5)
        empty = torch.zeros(1, 10, dtype=torch.bool)
        assert bool(torch.isfinite(sa(padded, empty, slots_init=init)).all())


def test_seeded_determinism() -> None:
    x = torch.randn(2, 6, 2, generator=torch.Generator().manual_seed(1))
    torch.manual_seed(5)
    a = SlotSetAutoEncoder(hidden_dim=8, slot_dim=8)(x)["means"]
    torch.manual_seed(5)
    b = SlotSetAutoEncoder(hidden_dim=8, slot_dim=8)(x)["means"]
    assert torch.equal(a, b)


def test_autoencoder_binds_slots_to_blobs() -> None:
    """Point-set autoencoder on three 2-D blobs: mean per-set ARI of argmax slot attention > 0.8."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = SlotSetAutoEncoder(point_dim=2, num_slots=3, hidden_dim=32, slot_dim=32)
    steps = 800
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * s / steps))
    )
    for _ in range(steps):
        x, _ = gaussian_blobs(32, 20, rng)
        loss = model.loss(x)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    xt, labels = gaussian_blobs(64, 20, np.random.default_rng(123))
    torch.manual_seed(1)
    with torch.no_grad():
        assign = model(xt)["attn"].argmax(-1).numpy()
    ari = float(np.mean([adjusted_rand_score(labels, a) for a in assign]))
    assert ari > 0.8
