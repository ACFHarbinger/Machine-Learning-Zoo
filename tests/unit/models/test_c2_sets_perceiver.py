"""Tests for the Perceiver, src/models/sets/perceiver.py."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
import torch.nn.functional as F
from src.models.sets import Perceiver, fourier_encode
from src.utils.registry import MODEL_REGISTRY

SIGNAL_LEN = 512


@pytest.fixture(autouse=True)
def few_threads() -> Iterator[None]:
    """Run on two threads: these tiny models are faster without thread contention on a busy host."""
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def pulse_signals(batch: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Noisy 1-D signals of length 512 holding one width-16 pulse; the label is the pulse's quarter.

    Returns:
        ``(x, y)`` with shapes ``(batch, 512, 1)`` and ``(batch,)``.
    """
    quarter = SIGNAL_LEN // 4
    y = torch.randint(0, 4, (batch,), generator=gen)
    start = y * quarter + torch.randint(0, quarter - 16, (batch,), generator=gen)
    idx = torch.arange(SIGNAL_LEN)[None]
    pulse = ((idx >= start[:, None]) & (idx < start[:, None] + 16)).float()
    return (pulse + 0.3 * torch.randn(batch, SIGNAL_LEN, generator=gen)).unsqueeze(-1), y


def small_perceiver(**kwargs: object) -> Perceiver:
    """A tiny Perceiver used by the invariance tests."""
    defaults: dict[str, object] = {
        "num_latents": 8,
        "latent_dim": 16,
        "depth": 3,
        "self_per_cross": 1,
        "latent_heads": 2,
        "num_freq_bands": 4,
        "max_freq": 10.0,
    }
    defaults.update(kwargs)
    return Perceiver(3, 2, **defaults)  # type: ignore[arg-type]


def test_registry_lookup() -> None:
    assert MODEL_REGISTRY.get("perceiver") is Perceiver


def test_fourier_features() -> None:
    pos = torch.linspace(-1, 1, 7).view(1, 7, 1)
    feats = fourier_encode(pos, max_freq=10.0, num_bands=4)
    assert feats.shape == (1, 7, 9)
    assert torch.allclose(feats[..., 0], pos[..., 0])
    assert torch.allclose(feats[..., 1:5] ** 2 + feats[..., 5:9] ** 2, torch.ones(1, 7, 4), atol=1e-6)


def test_latent_size_independent_of_input_length() -> None:
    torch.manual_seed(0)
    model = small_perceiver()
    n_params = sum(p.numel() for p in model.parameters())
    for length in (50, 300, 1000):
        z = model(torch.randn(2, length, 3), return_sequence=True)
        assert z.shape == (2, 8, 16)
        assert model(torch.randn(2, length, 3)).shape == (2, 2)
    assert sum(p.numel() for p in model.parameters()) == n_params
    assert model.latents.shape == (8, 16)


def test_weight_sharing_layout() -> None:
    shared = small_perceiver(depth=4)
    unshared = small_perceiver(depth=4, weight_sharing=False)
    assert len(shared.cross_blocks) == 2 and len(shared.latent_blocks) == 1
    assert len(unshared.cross_blocks) == 4 and len(unshared.latent_blocks) == 4


@pytest.mark.parametrize("input_axis", [0, 1])
def test_permutation_invariance(input_axis: int) -> None:
    torch.manual_seed(0)
    model = small_perceiver(input_axis=input_axis).eval()
    x = torch.randn(3, 40, 3)
    pos = torch.rand(3, 40, 1) * 2 - 1
    perm = torch.randperm(40)
    with torch.no_grad():
        assert torch.allclose(model(x, pos=pos), model(x[:, perm], pos=pos[:, perm]), atol=1e-5)


def test_padding_under_mask_is_ignored() -> None:
    torch.manual_seed(0)
    model = small_perceiver().eval()
    x = torch.randn(2, 20, 3)
    pos = torch.rand(2, 20, 1) * 2 - 1
    x_pad = torch.cat([x, 30.0 * torch.randn(2, 9, 3)], dim=1)
    pos_pad = torch.cat([pos, torch.rand(2, 9, 1)], dim=1)
    mask = torch.zeros(2, 29, dtype=torch.bool)
    mask[:, :20] = True
    with torch.no_grad():
        assert torch.allclose(model(x, pos=pos), model(x_pad, mask, pos=pos_pad), atol=1e-5)


def test_padding_under_mask_is_ignored_with_default_positions() -> None:
    """With ``pos`` omitted the grid is built over valid elements, so padding cannot shift it."""
    torch.manual_seed(0)
    model = small_perceiver().eval()
    x = torch.randn(2, 20, 3)
    with torch.no_grad():
        ref = model(x)
        # All-True mask is the same as no mask.
        assert torch.allclose(ref, model(x, torch.ones(2, 20, dtype=torch.bool)), atol=1e-6)
        # Trailing padding.
        x_pad = torch.cat([x, 30.0 * torch.randn(2, 9, 3)], dim=1)
        mask = torch.zeros(2, 29, dtype=torch.bool)
        mask[:, :20] = True
        assert torch.allclose(ref, model(x_pad, mask), atol=1e-5)
        # Interleaved padding (real elements kept in order, different slots per sample).
        x_mix = 30.0 * torch.randn(2, 35, 3)
        mask_mix = torch.zeros(2, 35, dtype=torch.bool)
        for b in range(2):
            slots = torch.randperm(35, generator=torch.Generator().manual_seed(b))[:20].sort().values
            x_mix[b, slots] = x[b]
            mask_mix[b, slots] = True
        assert torch.allclose(ref, model(x_mix, mask_mix), atol=1e-5)


def test_seeded_determinism() -> None:
    x = torch.randn(2, 30, 3, generator=torch.Generator().manual_seed(1))
    torch.manual_seed(3)
    a = small_perceiver().eval()(x)
    torch.manual_seed(3)
    b = small_perceiver().eval()(x)
    assert torch.equal(a, b)


def test_classifies_long_pulse_signals() -> None:
    """4-way pulse-location task on 512-point signals (chance 0.25): held-out accuracy must exceed 0.8."""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    model = Perceiver(
        1, 4, num_latents=16, latent_dim=32, depth=2, self_per_cross=1, latent_heads=2, num_freq_bands=8, max_freq=16.0
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(250):
        x, y = pulse_signals(32, gen)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    xt, yt = pulse_signals(256, torch.Generator().manual_seed(99))
    with torch.no_grad():
        acc = float((model(xt).argmax(-1) == yt).float().mean())
    assert acc > 0.8
