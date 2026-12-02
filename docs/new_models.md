# New model families (2026 additions)

This page covers the model families added outside the NCO work (that has its own guide, [nco.md](nco.md)). Every
model below is registered with `MODEL_REGISTRY` (`src.models.registry.register_model`) under the name in
backticks, so `get_model("<name>", ...)` builds it after `import src.models`. Papers are cited by title, year and
arXiv id or DOI; each module docstring lists the exact equations it follows and any departure from the paper.

Run the tests of this page with:

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m pytest --noconftest -q -p no:cacheprovider \
  tests/unit/models/test_c1_*.py tests/unit/models/test_c2_*.py tests/unit/models/test_c3_*.py \
  tests/unit/models/test_statistical.py tests/unit/models/test_unsupervised_extra.py tests/unit/models/test_c6_*.py
```

## Subquadratic sequence models (`src/models/recurrent/`)

All four token mixers share `seqmix_common.py` (pre-norm residual blocks with a recurrent `step`, and a
`MixerSequenceModel` that follows the LSTM/GRU contract `forward(x, return_embedding=None,
return_sequence=False)`). They are also reachable from `create_deep_model` through the `DeepModelType` members
`RWKV`, `RetNet`, `GatedDeltaNet`, `minGRU`, `minLSTM` and `NeuralCDE` (config keys `feature_dim`, `hidden_dim`,
`num_layers`, `output_dim`, `dropout`, `output_type`).

**RWKV (`rwkv`).** "RWKV: Reinventing RNNs for the Transformer Era" (2023, arXiv:2305.13048). RWKV-4 time-mix and
channel-mix blocks with token shift, a learned per-channel decay and a current-token bonus. The WKV operator is
evaluated in a numerically stable log-space form three ways (parallel O(L²), the kernel recurrence, and a
single-step form for RNN inference) that agree exactly, so the same weights train in parallel and run as an RNN.

**RetNet (`retnet`).** "Retentive Network: A Successor to Transformer for Large Language Models" (2023,
arXiv:2307.08621). Multi-scale retention with a per-head decay `gamma_h = 1 - 2^(-5-h)`, GroupNorm per head and a
swish gate; values and the gate are twice as wide as queries/keys. Parallel, recurrent and chunkwise forms agree to
floating-point precision, and `step` accepts per-row positions, so batch rows at different offsets stream
correctly.

**Gated DeltaNet (`gated_deltanet`).** "Gated Delta Networks: Improving Mamba2 with Delta Rule" (ICLR 2025,
arXiv:2412.06464). Each head keeps a matrix memory updated by the gated delta rule
`S_t = alpha_t (I - beta_t k_t k_tᵀ) S_{t-1} + beta_t k_t v_tᵀ`, with the Mamba2 decay parameterisation, a short
causal convolution with SiLU, L2-normalised q/k, per-head RMSNorm and a swish output gate. The module also ships a
`CausalLinearAttention` baseline: it is the plain 2020 linear attention and shares the block layout and q/k/v
projections, but not the conv activation, normalisation, decay, gate or value width.

**minGRU and minLSTM (`mingru`, `minlstm`).** "Were RNNs All We Needed?" (2024, arXiv:2410.01201). The gates and
candidate no longer depend on the previous hidden state, so the recurrence is linear in `h` and is trained with the
paper's log-space parallel scan (`parallel_scan_log`); `g(x)` keeps `h` positive so the log-space form applies.

**Neural CDE (`neural_cde`).** "Neural Controlled Differential Equations for Irregular Time Series" (2020,
arXiv:2005.08926). Irregular observations `(t_i, x_i)`, with time appended as a channel, become a continuous control
path; the hidden state follows `dz = f_theta(z) dX` with a tanh-terminated MLP vector field and a linear readout.
Departure: the control path uses a causal Hermite cubic spline (or a linear spline) rather than the paper's natural
cubic spline, so the model can run online.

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

**EGNN (`egnn`).** "E(n) Equivariant Graph Neural Networks" (2021, arXiv:2102.09844). Equivariant graph
convolutional layers (`EGCL`) that update features and coordinates from squared distances only, on a dense
weighted adjacency, with the reference code's options (edge attention, tanh coordinate weights, normalised
differences, mean or sum coordinate aggregation).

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

**JEM (`jem`).** "Your Classifier is Secretly an Energy Based Model and You Should Treat it Like One" (2019,
arXiv:1912.03263). A classifier's logits define `E(x) = -logsumexp_y f(x)[y]`; training adds the
contrastive-divergence `log p(x)` term with persistent SGLD chains from a `ReplayBuffer` (re-initialised from uniform
noise with probability `reinit_freq`). The test checks that it both classifies and models the data density, and
that a plain classifier would fail the density checks.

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

**Relevance Vector Machine (`rvm_regressor`, `rvm_classifier`).** "Sparse Bayesian Learning and the Relevance
Vector Machine" (JMLR 1, 2001, DOI 10.1162/15324430152748236). A kernel basis with an ARD Gaussian prior per
weight; type-II maximum likelihood prunes most basis functions, leaving the relevance vectors. Classification uses
the Laplace approximation. A weight-change stopping rule is added to the reference's alpha-based one.

**State-space models (`kalman_filter`, `particle_filter`).** Kalman filtering ("A New Approach to Linear Filtering
and Prediction Problems", 1960, DOI 10.1115/1.3662552) with the Joseph-form covariance update, the fixed-interval
(RTS) smoother, EM for linear dynamical systems, and a bootstrap (sampling-importance-resampling) particle filter
for nonlinear or non-Gaussian models.

**Hidden Markov Model (`hmm`).** "A Tutorial on Hidden Markov Models and Selected Applications in Speech
Recognition" (Proc. IEEE, 1989, DOI 10.1109/5.18626). Forward evaluation, Viterbi decoding and Baum-Welch
re-estimation (categorical or diagonal-Gaussian emissions), all in log space and batched over variable-length sequences.

**Linear-chain CRF (`linear_chain_crf`, `crf_tagger`).** "An Introduction to Conditional Random Fields" (2010,
arXiv:1011.4088). Emission plus learned transition, start and end scores; exact `log Z` by the forward recursion,
Viterbi decoding and hard transition constraints as `-inf` scores. Note the signature:
`forward(emissions, tags, mask=None, reduction=None)` returns `log p(tags | x)` (it needs the gold tags), and
`decode(emissions, mask)` returns the Viterbi path. `crf_tagger` puts the CRF on top of a sequence backbone.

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

**Fuzzy ART and Fuzzy ARTMAP (`fuzzy_art`, `fuzzy_artmap`).** "Fuzzy ART: Fast stable learning and categorization of
analog patterns by an adaptive resonance system" (Neural Networks, 1991, DOI 10.1016/0893-6080(91)90056-B) and
"Fuzzy ARTMAP" (IEEE TNN, 1992, DOI 10.1109/72.159059). Complement coding, fuzzy-AND choice, the vigilance test and
fast or slow learning; ARTMAP adds the map field and match tracking (the simplified form where ART_b is the class
labels). Higher vigilance gives more, smaller categories.

**Growing Neural Gas (`growing_neural_gas`).** "A Growing Neural Gas Network Learns Topologies" (NIPS 7, 1995).
Incremental vector quantisation that inserts units where the accumulated error is largest and learns the data's
topology through competitive Hebbian edges with ageing.

**Spectral clustering (`spectral_clustering`).** "A Tutorial on Spectral Clustering" (2007, arXiv:0711.0189): the
normalised algorithm with `L_sym` and row normalisation.

**Affinity Propagation (`affinity_propagation`).** "Clustering by Passing Messages Between Data Points" (Science,
2007, DOI 10.1126/science.1136800). Exemplar clustering by responsibility/availability message passing.

**NMF (`nmf`).** "Algorithms for Non-negative Matrix Factorization" (NIPS 13, 2000). Multiplicative updates.

**Isomap and LLE (`isomap`, `lle`).** "A Global Geometric Framework for Nonlinear Dimensionality Reduction" (Science,
2000, DOI 10.1126/science.290.5500.2319) and "Nonlinear Dimensionality Reduction by Locally Linear Embedding"
(Science, 2000, DOI 10.1126/science.290.5500.2323), with landmark-MDS and regularised local-Gram out-of-sample
mappings.

## Unconventional learners (`src/models/unconventional/`, `src/models/general/kan_bspline.py`)

**KAN (`kan_bspline`).** "KAN: Kolmogorov-Arnold Networks" (2024, arXiv:2404.19756). Every edge carries a learnable
`silu` base plus a B-spline (Cox-de Boor) on a uniform grid; nodes only sum. Grid update (refit to observed input
ranges) and grid extension (coarse to fine by least squares) follow the reference. The class is `BSplineKAN` and
the registry name `kan_bspline`.

**ANFIS (`anfis`).** "ANFIS: Adaptive-Network-based Fuzzy Inference System" (1993, DOI 10.1109/21.256541). A
first-order Takagi-Sugeno system with Gaussian or bell memberships over a full rule grid, normalised in log space,
trained by the hybrid rule: least squares for the linear consequents and gradient steps for the premise
parameters. Departure: the premise step uses Adam rather than steepest descent with step-size adaptation.

**CMAC (`cmac`).** "A New Approach to Manipulator Control: The Cerebellar Model Articulation Controller (CMAC)"
(1975, DOI 10.1115/1.3426922). Overlapping offset tilings (optionally hashed into per-tiling tables) with an LMS-trained weight table; local
generalisation with constant-time lookup.

**GMDH (`gmdh`).** "Polynomial Theory of Complex Systems" (1971, DOI 10.1109/TSMC.1971.4308320). Layers of
pairwise quadratic (Ivakhnenko) polynomials fitted by least squares and selected on a held-out split, grown until
the external criterion stops improving.

**Hyperdimensional computing (`hdc_classifier`).** "A Survey on Hyperdimensional Computing aka Vector Symbolic
Architectures, Part I" (2022, arXiv:2111.06077). MAP, BSC and HRR hypervector algebras (bind, bundle, permute) and a
prototype classifier with retraining.

**Symbolic regression (`symbolic_regression`).** Tree-based genetic programming ("Genetic Programming: On the
Programming of Computers by Means of Natural Selection", 1992), with tournament selection, subtree crossover,
subtree and point mutation and protected operators. The test shows that recovery of a target expression depends on
the genetic operators (with all operator probabilities at 0 the run stays at its generation-0 fitness).

**Tsetlin machine (`tsetlin_machine`).** "The Tsetlin Machine - A Game Theoretic Bandit Driven Approach to Optimal
Pattern Recognition with Propositional Logic" (2018, arXiv:1804.01508). A multiclass machine whose Tsetlin automata
include literals in conjunctive clauses of positive and negative polarity, trained by Type I and Type II feedback.
The noisy-XOR test uses 20 clauses (instead of the paper's 10) so it passes on every seed tried.
