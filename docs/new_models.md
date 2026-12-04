# New model families (2026 additions)

This page covers the added model families. Every
model below is registered with `MODEL_REGISTRY` (`src.models.registry.register_model`) under the name in
backticks, so `get_model("<name>", ...)` builds it after `import src.models`. Papers are cited by title, year and
arXiv id or DOI; each module docstring lists the exact equations it follows and any departure from the paper.

Run the tests of this page with:

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m pytest --noconftest -q -p no:cacheprovider \
  tests/unit/models/test_c2_*.py tests/unit/models/test_c3_*.py \
  tests/unit/models/test_statistical.py tests/unit/models/test_unsupervised_extra.py
```

## Set and point-cloud models (`src/models/sets/`)

Padded sets use a boolean mask `(B, N)` with True = real element; padded elements never affect the output.

**Deep Sets (`deep_sets`).** "Deep Sets" (2017, arXiv:1703.06114). The invariant model `rho(sum_i phi(x_i))`,
optionally preceded by permutation-equivariant layers `sigma(x Λ - 1 pool(x) Γ)`.

**Set Transformer (`set_transformer`).** "Set Transformer: A Framework for Attention-based Permutation-Invariant
Neural Networks" (2019, arXiv:1810.00825). MAB, SAB, ISAB (inducing points, O(N m)) and PMA pooling, stacked as an
ISAB/SAB encoder, a PMA decoder and optional SABs on the pooled vectors. Departure: attention reuses
`nn.MultiheadAttention`, which adds its own query in-projection on top of `fc_q(X)` and an output projection; PMA
applies `rFF(Z)` as the paper does (the reference code omits it).

**Perceiver (`perceiver`).** "Perceiver: General Perception with Iterative Attention" (2021, arXiv:2103.03206). A
small learned latent array cross-attends to the inputs (O(M N)) and a latent Transformer, shared across the
`depth` repeats, self-attends within the latents. Inputs carry Fourier position features; with a mask and no
explicit positions, the default position grid is built over each sample's valid elements only.

**Slot Attention (`slot_attention`, `slot_set_autoencoder`).** "Object-Centric Learning with Slot Attention" (2020,
arXiv:2006.15055). Iterative competitive binding of inputs to `K` exchangeable slots (softmax over slots, weighted
mean over inputs, GRU + residual MLP update). `SlotSetAutoEncoder` wraps it for unordered point sets with a
per-slot Gaussian-mixture decoder.

**Conditional Neural Process (`cnp`).** "Conditional Neural Processes" (2018, arXiv:1807.01613). A context encoder,
mean aggregation over the (unpadded) context points and a Gaussian decoder per target with
`sigma = 0.1 + 0.9 softplus(·)`; trained by the Gaussian log-likelihood (`gaussian_nll`) of targets given random
context subsets.

## Generative models (`src/models/probabilistic/`, `src/models/autoencoders/`)

**Flow Matching (`conditional_flow_matching`).** "Flow Matching for Generative Modeling" (2022,
arXiv:2210.02747). A time-conditioned velocity field is regressed, simulation-free, onto the optimal-transport
conditional velocity `x_1 - (1 - sigma_min) x_0`; sampling integrates the ODE from noise to data with Euler or RK4.
Exported from `src.models.probabilistic` as `ConditionalFlowMatching` (an alias of `FlowMatching`), with the loss
and sampler as free functions (`flow_matching_loss`, `sample_ode`).

**NCSN (`ncsn`).** "Generative Modeling by Estimating Gradients of the Data Distribution" (2019,
arXiv:1907.05600). A noise-conditional score network trained with multi-level denoising score matching
(`lambda(sigma) = sigma²`) over a geometric noise sequence, sampled with annealed Langevin dynamics. The module
docstring lists its departures from the paper's architecture.

**VQ-VAE (`vqvae`).** "Neural Discrete Representation Learning" (2017, arXiv:1711.00937). Nearest-codebook
quantisation with the straight-through estimator and the reconstruction + codebook + commitment (`beta = 0.25`)
objective; optionally the EMA codebook update of the paper's appendix (decay 0.99, Laplace-smoothed counts). The EMA
codebook has no dead-code revival and no bias correction, as in the paper. `VQVAE` and `VectorQuantizer` are
exported from `src.models.autoencoders`.

## Statistical models (`src/models/statistical/`)

Imported by `src.models` so the registrations run.

**Gaussian processes (`gp_regressor`, `gp_classifier`).** "Gaussian Processes for Machine Learning" (MIT Press,
2006). Exact regression (Algorithm 2.1) with squared-exponential or Matérn kernels (optional ARD) and
hyperparameters fitted by maximising the log marginal likelihood with L-BFGS; binary classification with the
logistic likelihood and the Laplace approximation (Algorithms 3.1/3.2). The Newton mode search halves its step
after an overshoot so the objective never decreases.

**Conformal prediction (`split_conformal`, `cqr`, `aps_classifier`, `aci_regressor`).** "A Gentle Introduction to
Conformal Prediction and Distribution-Free Uncertainty Quantification" (2021, arXiv:2107.07511): split conformal
regression with absolute residuals, conformalized quantile regression and adaptive prediction sets (randomized or
conservative) for classification, all with marginal coverage `>= 1 - alpha` on exchangeable data.
**Adaptive conformal inference (`aci_regressor`).** `AdaptiveConformalRegressor(model, alpha=0.1, gamma=0.005,
window=None)` fits and calibrates like split conformal. It then runs online: `run_online(x, y)` issues
`f(x_t) ± Q_t(1 - alpha_t)`, reveals `y_t`, and updates `alpha_t`. Long-run miscoverage is within
`(max(alpha, 1 - alpha) + gamma) / (gamma T)` of alpha for any data sequence ("Adaptive Conformal Inference Under
Distribution Shift", 2021, arXiv:2106.00170).

## Unsupervised additions (`src/models/competitive/`, `src/models/helper/`)

These are also wired into `HelperModelFactory` through new `HelperModelType` members.

**Spectral clustering (`spectral_clustering`).** "A Tutorial on Spectral Clustering" (2007, arXiv:0711.0189): the
normalised algorithm with `L_sym` and row normalisation.

**Affinity Propagation (`affinity_propagation`).** "Clustering by Passing Messages Between Data Points" (Science,
2007, DOI 10.1126/science.1136800). Exemplar clustering by responsibility/availability message passing.

**NMF (`nmf`).** "Algorithms for Non-negative Matrix Factorization" (NIPS 13, 2000). Multiplicative updates.

**Isomap and LLE (`isomap`, `lle`).** "A Global Geometric Framework for Nonlinear Dimensionality Reduction" (Science,
2000, DOI 10.1126/science.290.5500.2319) and "Nonlinear Dimensionality Reduction by Locally Linear Embedding"
(Science, 2000, DOI 10.1126/science.290.5500.2323), with landmark-MDS and regularised local-Gram out-of-sample
mappings.

