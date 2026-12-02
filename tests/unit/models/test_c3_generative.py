"""Tests for unit c3: Flow Matching, NCSN + annealed Langevin, JEM and VQ-VAE.

Every training test uses fixed seeds, 2-D (or short 1-D signal) toy data and small MLPs, and runs
single-threaded so it stays fast on a loaded CPU.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import pytest
import torch
from src.exceptions import ConfigurationError
from src.models.autoencoders.vqvae import VQVAE, VectorQuantizer, vqvae_loss
from src.models.probabilistic.flow_matching import (
    FlowMatching,
    FlowMatchingConfig,
    flow_matching_loss,
    sample_ode,
)
from src.models.probabilistic.jem import JEM, JEMConfig, ReplayBuffer, jem_loss, sgld_sample
from src.models.probabilistic.score_network import (
    NCSN,
    NCSNConfig,
    annealed_langevin_dynamics,
    dsm_loss,
    geometric_sigmas,
)
from src.models.registry import get_model
from torch import nn
from torch.nn import functional as F


@pytest.fixture(autouse=True)
def _single_thread() -> Iterator[None]:
    """Run each test with one intra-op thread (tiny MLPs are much faster without thread contention)."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


# --------------------------------------------------------------------------- helpers


def eight_gaussians(n: int, gen: torch.Generator) -> torch.Tensor:
    """Eight isotropic Gaussians (std 0.1) on a circle of radius 2."""
    angle = torch.randint(0, 8, (n,), generator=gen).float() * (2.0 * math.pi / 8.0)
    centres = 2.0 * torch.stack([torch.cos(angle), torch.sin(angle)], dim=1)
    return centres + 0.1 * torch.randn(n, 2, generator=gen)


def rbf_mmd2(x: torch.Tensor, y: torch.Tensor, bandwidths: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0)) -> float:
    """Unbiased squared MMD with a sum of RBF kernels."""
    z = torch.cat([x, y])
    d2 = torch.cdist(z, z).pow(2)
    k = sum(torch.exp(-d2 / (2.0 * b * b)) for b in bandwidths)
    n, m = x.shape[0], y.shape[0]
    kxx, kyy, kxy = k[:n, :n], k[n:, n:], k[:n, n:]
    return float(
        (kxx.sum() - kxx.diagonal().sum()) / (n * (n - 1))
        + (kyy.sum() - kyy.diagonal().sum()) / (m * (m - 1))
        - 2.0 * kxy.mean()
    )


def train(model: nn.Module, loss_fn: Callable[[int], torch.Tensor], steps: int, lr: float = 1e-3) -> None:
    """Minimise ``loss_fn(step)`` with Adam over the trainable parameters."""
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    for step in range(steps):
        loss = loss_fn(step)
        opt.zero_grad()
        loss.backward()
        opt.step()


def flat_params(model: nn.Module) -> torch.Tensor:
    """All parameters of ``model`` concatenated into one vector."""
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


# GMM used by the NCSN tests: unequal weights so the sampler must recover them.
GMM_MEANS = torch.tensor([[-3.0, -2.0], [3.0, -2.0], [0.0, 3.0]])
GMM_WEIGHTS = torch.tensor([0.2, 0.3, 0.5])
GMM_STD = 0.3


def gmm_sample(n: int, gen: torch.Generator) -> torch.Tensor:
    """Draw from the three-component test mixture."""
    k = torch.multinomial(GMM_WEIGHTS, n, replacement=True, generator=gen)
    return GMM_MEANS[k] + GMM_STD * torch.randn(n, 2, generator=gen)


def gmm_score(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Analytic score of the mixture convolved with ``N(0, sigma^2 I)``."""
    var = GMM_STD**2 + sigma**2
    logits = torch.log(GMM_WEIGHTS) - (x[:, None] - GMM_MEANS[None]).pow(2).sum(-1) / (2.0 * var)
    resp = torch.softmax(logits, dim=1)
    return (resp[..., None] * (GMM_MEANS[None] - x[:, None])).sum(1) / var


# --------------------------------------------------------------------------- Flow Matching


class TestFlowMatching:
    """Conditional Flow Matching (arXiv:2210.02747)."""

    def test_shapes_registry_and_config(self) -> None:
        model = FlowMatching.from_config(FlowMatchingConfig(data_dim=3, hidden_dim=16, num_layers=2))
        x = torch.randn(5, 3)
        assert model(x, torch.rand(5)).shape == (5, 3)
        assert model(x, torch.tensor(0.5)).shape == (5, 3)
        assert get_model("conditional_flow_matching") is FlowMatching
        import src.models as models_pkg
        from src.models import autoencoders, probabilistic

        assert probabilistic.FlowMatching is FlowMatching and probabilistic.ConditionalFlowMatching is FlowMatching
        assert {"ConditionalFlowMatching", "NCSN", "JEM", "ReplayBuffer"} <= set(probabilistic.__all__)
        assert "FlowMatching" not in probabilistic.__all__  # keeps the top-level star-import free of clashes
        assert {"VQVAE", "VectorQuantizer"} <= set(autoencoders.__all__)
        assert models_pkg.ConditionalFlowMatching is FlowMatching and models_pkg.VQVAE is VQVAE
        with pytest.raises(ConfigurationError):
            FlowMatching(data_dim=2, time_embed_dim=3)
        with pytest.raises(ConfigurationError):
            sample_ode(model, x, method="midpoint")  # type: ignore[arg-type]

    def test_loss_target_is_straight_path_velocity(self) -> None:
        """A velocity field that returns exactly ``x1 - x0`` has zero loss on that pair."""
        x1 = torch.randn(64, 2)
        x0 = torch.randn(64, 2)

        class Oracle(nn.Module):
            def forward(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                # On the straight path, x1 - x0 is recoverable from (xt, t) for this fixed pair.
                return x1 - x0

        assert flow_matching_loss(Oracle(), x1, x0=x0) == pytest.approx(0.0, abs=1e-12)
        # With sigma_min > 0 the target becomes x1 - (1 - sigma_min) x0, so the oracle is no longer exact.
        assert float(flow_matching_loss(Oracle(), x1, x0=x0, sigma_min=0.1)) > 1e-4

    def test_ode_solvers(self) -> None:
        """Euler is exact for constant fields; RK4 is far more accurate than Euler on dx/dt = x."""

        class Const(nn.Module):
            def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                return torch.ones_like(x) * 2.0

        class Linear(nn.Module):
            def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                return x

        x0 = torch.ones(4, 2)
        assert torch.allclose(sample_ode(Const(), x0, num_steps=7), x0 + 2.0)
        euler_err = (sample_ode(Linear(), x0, num_steps=10) - math.e).abs().max()
        rk4_err = (sample_ode(Linear(), x0, num_steps=10, method="rk4") - math.e).abs().max()
        assert rk4_err < 1e-5 < euler_err

    def test_seeded_determinism(self) -> None:
        def run() -> torch.Tensor:
            torch.manual_seed(3)
            gen = torch.Generator().manual_seed(3)
            model = FlowMatching(2, 32, 2)
            train(model, lambda _: model.loss(eight_gaussians(64, gen), generator=gen), steps=20)
            return model.sample(16, num_steps=5, generator=torch.Generator().manual_seed(4))

        assert torch.equal(run(), run())

    def test_learns_eight_gaussians(self) -> None:
        """Samples reach an MMD^2 below 0.05 to held-out data, under a fifth of the N(0, I) prior's."""
        torch.manual_seed(0)
        gen = torch.Generator().manual_seed(0)
        model = FlowMatching(2, 128, 3)
        train(model, lambda _: model.loss(eight_gaussians(256, gen), generator=gen), steps=3000)

        held_out = eight_gaussians(1000, torch.Generator().manual_seed(1))
        prior = torch.randn(1000, 2, generator=torch.Generator().manual_seed(3))
        mmd_prior = rbf_mmd2(prior, held_out)
        mmd_euler = rbf_mmd2(model.sample(1000, 50, "euler", torch.Generator().manual_seed(2)), held_out)
        mmd_rk4 = rbf_mmd2(model.sample(1000, 20, "rk4", torch.Generator().manual_seed(2)), held_out)
        assert mmd_prior > 0.2
        assert mmd_euler < 0.05 and mmd_euler < 0.2 * mmd_prior
        assert mmd_rk4 < 0.05 and mmd_rk4 < 0.2 * mmd_prior


# --------------------------------------------------------------------------- NCSN


class TestNCSN:
    """Noise-conditional score network + annealed Langevin dynamics (arXiv:1907.05600)."""

    def test_shapes_schedule_registry(self) -> None:
        model = NCSN.from_config(NCSNConfig(data_dim=3, hidden_dim=16, num_levels=5))
        sig = model.sigmas
        assert sig.shape == (5,) and torch.all(sig[:-1] > sig[1:])
        assert sig[0].item() == pytest.approx(1.0) and sig[-1].item() == pytest.approx(0.01)
        assert torch.allclose(sig[1:] / sig[:-1], (sig[1] / sig[0]).expand(4))  # geometric
        x = torch.randn(7, 3)
        assert model(x, torch.zeros(7, dtype=torch.long)).shape == (7, 3)
        traj = annealed_langevin_dynamics(model, x, sig, n_steps_each=2, return_trajectory=True)
        assert traj.shape == (5, 7, 3)
        assert get_model("ncsn") is NCSN
        with pytest.raises(ConfigurationError):
            geometric_sigmas(0.1, 1.0, 3)

    def test_dsm_loss_prefers_true_score(self) -> None:
        """The analytic noisy-data score scores a lower DSM loss than a zero or a wrong field."""
        sigmas = geometric_sigmas(3.0, 0.1, 6)
        x = gmm_sample(20000, torch.Generator().manual_seed(0))

        def true_score(xt: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(xt)
            for i in level.unique().tolist():
                mask = level == i
                out[mask] = gmm_score(xt[mask], float(sigmas[i]))
            return out

        def zero(xt: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
            return torch.zeros_like(xt)

        def flipped(xt: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
            return -true_score(xt, level)

        losses = [
            float(dsm_loss(f, x, sigmas, generator=torch.Generator().manual_seed(1)))
            for f in (true_score, zero, flipped)
        ]
        assert losses[0] < losses[1] < losses[2]

    def test_langevin_with_analytic_score_recovers_weights(self) -> None:
        """The sampler alone (exact scores) recovers the mixture weights; checks Algorithm 1."""
        sigmas = geometric_sigmas(3.0, 0.1, 10)

        def score(xt: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
            return gmm_score(xt, float(sigmas[int(level[0])]))

        gen = torch.Generator().manual_seed(0)
        x0 = -6.0 + 12.0 * torch.rand(2000, 2, generator=gen)
        samples = annealed_langevin_dynamics(score, x0, sigmas, n_steps_each=100, step_lr=5e-3, generator=gen)
        frac = torch.bincount(torch.cdist(samples, GMM_MEANS).argmin(1), minlength=3).float() / 2000
        assert torch.allclose(frac, GMM_WEIGHTS, atol=0.05)
        assert torch.cdist(samples, GMM_MEANS).min(1).values.median() < 0.5

    def test_seeded_determinism(self) -> None:
        def run() -> torch.Tensor:
            torch.manual_seed(5)
            gen = torch.Generator().manual_seed(5)
            model = NCSN(2, 32, 2, sigma_begin=3.0, sigma_end=0.1, num_levels=4)
            train(model, lambda _: model.loss(gmm_sample(64, gen), generator=gen), steps=20)
            return model.sample(8, n_steps_each=3, step_lr=1e-3, generator=torch.Generator().manual_seed(6))

        assert torch.equal(run(), run())

    def test_learns_mixture_score_and_weights(self) -> None:
        """Cosine > 0.9 with the analytic score at the smallest sigma; sampled weights within 0.08."""
        torch.manual_seed(0)
        gen = torch.Generator().manual_seed(0)
        model = NCSN(2, 128, 3, sigma_begin=3.0, sigma_end=0.1, num_levels=10)
        train(model, lambda _: model.loss(gmm_sample(512, gen), generator=gen), steps=2500)

        sigma_min = float(model.sigmas[-1])
        eval_gen = torch.Generator().manual_seed(1)
        x = gmm_sample(2000, eval_gen)
        x = x + sigma_min * torch.randn(x.shape, generator=eval_gen)
        with torch.no_grad():
            est = model(x, torch.full((2000,), model.num_levels - 1))
        cos = F.cosine_similarity(est, gmm_score(x, sigma_min), dim=1).mean()
        assert cos > 0.9

        samples = model.sample(
            1500,
            n_steps_each=100,
            step_lr=5e-3,
            init_low=-6.0,
            init_high=6.0,
            generator=torch.Generator().manual_seed(5),
        )
        frac = torch.bincount(torch.cdist(samples, GMM_MEANS).argmin(1), minlength=3).float() / 1500
        assert torch.allclose(frac, GMM_WEIGHTS, atol=0.08), frac
        assert torch.cdist(samples, GMM_MEANS).min(1).values.median() < 0.6


# --------------------------------------------------------------------------- JEM


JEM_MEANS = torch.tensor([[-1.5, 0.0], [1.5, 0.0], [0.0, 2.0]])


def jem_data(n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Three overlapping Gaussian classes in 2-D."""
    y = torch.randint(0, 3, (n,), generator=gen)
    return JEM_MEANS[y] + 0.7 * torch.randn(n, 2, generator=gen), y


class TestJEM:
    """Joint Energy-based Model (arXiv:1912.03263)."""

    def test_energy_and_registry(self) -> None:
        model = JEM.from_config(JEMConfig(input_dim=2, num_classes=3, hidden_dim=16))
        x = torch.randn(9, 2)
        logits = model(x)
        assert logits.shape == (9, 3)
        assert torch.allclose(model.energy(x), -torch.logsumexp(logits, dim=1))
        assert get_model("jem") is JEM
        with pytest.raises(ConfigurationError):
            ReplayBuffer(10, (2,), reinit_freq=1.5)

    def test_replay_buffer_invariants(self) -> None:
        buf = ReplayBuffer(500, (2,), low=-4.0, high=4.0, reinit_freq=0.3, generator=torch.Generator().manual_seed(0))
        assert buf.buffer.shape == (500, 2)
        assert buf.buffer.min() >= -4.0 and buf.buffer.max() <= 4.0
        x, idx, reinit = buf.sample(20000)
        assert x.shape == (20000, 2) and idx.shape == (20000,) and reinit.dtype == torch.bool
        assert abs(reinit.float().mean().item() - 0.3) < 0.02
        assert torch.equal(x[~reinit], buf.buffer[idx[~reinit]])
        assert x[reinit].min() >= -4.0 and x[reinit].max() <= 4.0
        assert not torch.equal(x[reinit], buf.buffer[idx[reinit]])
        new = torch.full((3, 2), 9.0)
        buf.update(torch.tensor([0, 1, 2]), new)
        assert torch.equal(buf.buffer[:3], new)
        assert ReplayBuffer(10, (2,), reinit_freq=0.0).sample(100)[2].sum() == 0

    def test_sgld_leaves_parameters_untouched(self) -> None:
        torch.manual_seed(0)
        model = JEM(2, 3, 16)
        x = sgld_sample(model, torch.rand(32, 2), n_steps=5, step_size=0.5, generator=torch.Generator().manual_seed(0))
        assert x.shape == (32, 2) and not x.requires_grad
        assert all(p.grad is None for p in model.parameters())

    def test_seeded_determinism(self) -> None:
        def run() -> torch.Tensor:
            torch.manual_seed(2)
            gen = torch.Generator().manual_seed(2)
            model = JEM(2, 3, 16)
            buf = ReplayBuffer(64, (2,), -4.0, 4.0, generator=torch.Generator().manual_seed(2))

            def step(_: int) -> torch.Tensor:
                xb, yb = jem_data(32, gen)
                return jem_loss(model, xb, yb, buf, n_steps=3, generator=gen)[0]

            train(model, step, steps=10)
            return flat_params(model)

        assert torch.equal(run(), run())

    def test_classifies_and_generates(self) -> None:
        """Accuracy within 3 points of a plain MLP, SGLD samples match the data energy and region, buffer used."""
        gen = torch.Generator().manual_seed(0)
        x_train, y_train = jem_data(1500, gen)
        x_test, y_test = jem_data(3000, torch.Generator().manual_seed(9))

        torch.manual_seed(0)
        baseline = JEM(2, 3, 64, 2)
        bgen = torch.Generator().manual_seed(1)

        def ce_step(_: int) -> torch.Tensor:
            i = torch.randint(0, 1500, (128,), generator=bgen)
            return F.cross_entropy(baseline(x_train[i]), y_train[i])

        train(baseline, ce_step, steps=600)

        torch.manual_seed(0)
        model = JEM(2, 3, 64, 2)
        buf = ReplayBuffer(2000, (2,), -4.0, 4.0, reinit_freq=0.05, generator=torch.Generator().manual_seed(3))
        initial = buf.buffer.clone()
        jgen = torch.Generator().manual_seed(1)
        parts: dict[str, torch.Tensor] = {}

        def jem_step(_: int) -> torch.Tensor:
            i = torch.randint(0, 1500, (128,), generator=jgen)
            loss, p = jem_loss(
                model, x_train[i], y_train[i], buf, n_steps=20, step_size=1.0, noise_std=0.01, generator=jgen
            )
            parts.update(p)
            return loss

        train(model, jem_step, steps=600)
        assert parts["x_sample"].shape == (128, 2)

        with torch.no_grad():
            acc_base = (baseline(x_test).argmax(1) == y_test).float().mean().item()
            acc_jem = (model(x_test).argmax(1) == y_test).float().mean().item()
        assert acc_base > 0.85
        assert acc_jem > acc_base - 0.03

        uniform = buf.uniform(1000)
        samples = sgld_sample(model, uniform, n_steps=100, step_size=1.0, generator=torch.Generator().manual_seed(4))
        with torch.no_grad():
            e_data = model.energy(x_test).mean().item()
            e_uniform = model.energy(uniform).mean().item()
            e_sgld = model.energy(samples).mean().item()
        assert e_sgld < e_uniform
        # The checks below hold only for a trained EBM. With gen_weight=0 (a plain classifier, same seeds)
        # the energy falls without bound away from the data: E(data) -4.96 > E(uniform) -7.00, the SGLD
        # samples reach E -694.5 at mean norm 261, and the buffer drifts to norm ~820. With JEM's
        # contrastive term: E(data) -0.99 < E(uniform) -0.83, E(sgld) -1.04 at mean norm 1.60.
        assert e_data < e_uniform  # the data region is more probable than uniform noise
        assert abs(e_sgld - e_data) < 0.5  # SGLD samples sit at the data's energy level, not far below it
        assert samples.norm(dim=1).mean() < 3.0  # data mean norm is 1.83; samples stay in the data region
        assert buf.buffer.norm(dim=1).mean() < 3.0  # persistent chains stay bounded too

        changed = (buf.buffer - initial).abs().sum(1) > 0
        assert changed.float().mean() > 0.9  # 600 x 128 draws from 2000 slots touch nearly all of them


# --------------------------------------------------------------------------- VQ-VAE


VQ_K, VQ_LEN = 8, 32


def vq_prototypes() -> torch.Tensor:
    """Eight distinct 1-D sinusoidal prototypes of length 32."""
    t = torch.linspace(0.0, 1.0, VQ_LEN)
    return torch.stack([torch.sin(2 * math.pi * (1 + k % 4) * t + (k // 4) * math.pi / 2) for k in range(VQ_K)])


def vq_data(n: int, gen: torch.Generator) -> torch.Tensor:
    """Noisy draws (noise std 0.05) from the prototypes."""
    k = torch.randint(0, VQ_K, (n,), generator=gen)
    return vq_prototypes()[k] + 0.05 * torch.randn(n, VQ_LEN, generator=gen)


def train_vqvae(use_ema: bool, steps: int = 3000) -> tuple[VQVAE, torch.Tensor]:
    """Train a small VQ-VAE and return it with a held-out batch."""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    model = VQVAE(VQ_LEN, [64], embedding_dim=8, num_embeddings=VQ_K, use_ema=use_ema)
    train(model, lambda _: model.loss(vq_data(128, gen))[0], steps=steps)
    model.eval()
    return model, vq_data(2000, torch.Generator().manual_seed(1))


class TestVQVAE:
    """VQ-VAE (arXiv:1711.00937)."""

    def test_shapes_registry_and_exact_codes(self) -> None:
        torch.manual_seed(0)
        model = VQVAE(VQ_LEN, [32], embedding_dim=4, num_embeddings=6, num_latents=3)
        x = torch.randn(10, VQ_LEN)
        assert model(x).shape == (10, VQ_LEN)
        z_e = model.encode(x)
        vq = model.quantize(z_e)
        assert z_e.shape == vq.quantized.shape == (10, 3, 4) and vq.indices.shape == (10, 3)
        # Forward values are exactly codebook rows and the indices are the nearest codes.
        assert torch.equal(vq.quantized, model.quantizer.codebook[vq.indices])
        brute = (z_e[..., None, :] - model.quantizer.codebook).pow(2).sum(-1).argmin(-1)
        assert torch.equal(vq.indices, brute)
        assert torch.allclose(model.decode_indices(vq.indices), model.decode(vq.quantized))
        assert get_model("vqvae") is VQVAE

    def test_straight_through_gradient(self) -> None:
        """Reconstruction-only loss reaches the encoder; dL/dz_e equals dL/dz_q; codes get no decoder grad."""
        torch.manual_seed(0)
        model = VQVAE(VQ_LEN, [32], embedding_dim=4, num_embeddings=6)
        x = torch.randn(16, VQ_LEN)
        z_e = model.encode(x)
        z_e.retain_grad()
        vq = model.quantize(z_e)
        vq.quantized.retain_grad()
        F.mse_loss(model.decode(vq.quantized), x).backward()
        assert z_e.grad is not None and vq.quantized.grad is not None
        assert torch.equal(z_e.grad, vq.quantized.grad)
        enc_grad = sum(float(p.grad.abs().sum()) for p in model.encoder.parameters() if p.grad is not None)
        assert enc_grad > 0
        assert model.quantizer.embedding.weight.grad is None

        model.zero_grad()
        recon, vq, _ = model.forward_full(x)
        loss, parts = vqvae_loss(recon, x, vq)
        loss.backward()
        assert model.quantizer.embedding.weight.grad is not None  # codebook loss trains the codes
        assert set(parts) >= {"reconstruction_loss", "codebook_loss", "commitment_loss", "perplexity"}

    def test_ema_update_matches_cluster_means(self) -> None:
        """With decay 0 one EMA step sets every used code to the mean of its assigned latents."""
        torch.manual_seed(0)
        vq = VectorQuantizer(5, 3, use_ema=True, decay=0.0, epsilon=1e-8)
        assert not vq.embedding.weight.requires_grad
        latents = torch.randn(200, 3) * 0.05
        indices = vq.nearest(latents)
        out = vq(latents)
        assert torch.equal(out.indices, indices)
        assert float(out.codebook_loss) == 0.0
        for k in indices.unique().tolist():
            assert torch.allclose(vq.codebook[k], latents[indices == k].mean(0), atol=1e-5)

    def test_seeded_determinism(self) -> None:
        a, _ = train_vqvae(use_ema=False, steps=15)
        b, _ = train_vqvae(use_ema=False, steps=15)
        assert torch.equal(flat_params(a), flat_params(b))

    def test_reconstructs_prototypes(self) -> None:
        """MSE < 0.02 (mean predictor ~0.43), perplexity > 1 and at least half the codes used."""
        model, x = train_vqvae(use_ema=False)
        with torch.no_grad():
            recon, vq, _ = model.forward_full(x)
        baseline = F.mse_loss(x.mean(0, keepdim=True).expand_as(x), x).item()
        assert baseline > 0.3
        assert F.mse_loss(recon, x).item() < 0.02
        assert vq.perplexity.item() > 1.0
        assert vq.indices.unique().numel() >= VQ_K // 2

    def test_ema_variant_trains(self) -> None:
        """EMA codebook: MSE under a quarter of the mean predictor's, perplexity > 1, half the codes used."""
        model, x = train_vqvae(use_ema=True)
        with torch.no_grad():
            recon, vq, _ = model.forward_full(x)
        baseline = F.mse_loss(x.mean(0, keepdim=True).expand_as(x), x).item()
        assert F.mse_loss(recon, x).item() < 0.25 * baseline
        assert vq.perplexity.item() > 1.0
        assert vq.indices.unique().numel() >= VQ_K // 2
