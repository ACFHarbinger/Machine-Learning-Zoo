# Changelog

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- NCO foundation: plain-torch routing envs `src/envs/routing` (tsp, cvrp, op, pctsp; auto-discovered), model-agnostic NCO layer `src/models/nco` (policy contract, autoregressive / non-autoregressive / improvement bases, decoding strategies, shared subnets), and RL training `src/pipeline/nco` (REINFORCE with none/exponential/mean/pomo/rollout/critic/shared/warmup baselines, evaluation with problem cost and optimality gap, optional Lightning wrapper). Guide: docs/nco.md.
- NCO: Attention Model, Sym-NCO, Pointer Network, POMO and Sym-NCO training, state augmentation, and the pdp / spctsp environments.
- NCO: MatNet (ATSP), MDAM and PolyNet ported with the ATSP env and the mdam/polynet training algorithms.
- NCO: sparsely-gated MoE building blocks, MoE / temporal attention model / hybrid policies (the hybrid two-stage policy is a reduced port), and the MVMoE_AM / MVMoE_POMO algorithms.
- NCO: DeepACO, GFACS (+ "gfacs" trajectory-balance algorithm), NAR-GNN and GLOP heatmap models ported from WSmart-Route (plain torch, no torch_geometric).
- NCO: improvement models DACT, N2S, NeuOpt (nco_dact / nco_n2s / nco_neuopt), the tsp_kopt improvement env and the PPO trainer (ppo), adapted from WSmart-Route.
- NCO: Active Search / EAS test-time search; A2C, imitation, adaptive imitation, DR-GRPO, GSPO, SAPO, GDPO trainers; imitation losses; potential-based reward shaping (ported from WSmart-Route).
- NCO: meta-learning port: reward-weight hypernetwork (nco_hypernetwork), weight-adjustment RNN (nco_weight_adjustment_rnn), HRL manager (nco_hrl_manager) with the op_required worker env, meta strategies (rnn/rwa, bandit, tdl, hypernet, morl) and the "hrl" / "meta_rl" NCO algorithms.
- NCO: graph encoders GAT/GAC/GCN/GGAC/MLP/TGC, component factories by name with GraphEncoderAdapter, and SDPA MultiHeadFlashAttention (src/models/nco/subnets/{encoders,factories,modules/flash_attention.py}), ported from WSmart-Route.
- Sequence models: RWKV, RetNet, Gated DeltaNet, minGRU, minLSTM and Neural CDE (`src/models/recurrent`), also available through `create_deep_model`.
- Set models: Deep Sets, Set Transformer, Perceiver, Slot Attention, Conditional Neural Process and EGNN (`src/models/sets`).
- Generative models: conditional Flow Matching, NCSN, JEM and VQ-VAE.
- Statistical models (`src/models/statistical`): Gaussian-process regression and classification, Relevance Vector Machines, Kalman filter / RTS smoother / particle filter, HMM, linear-chain CRF, and split / quantile / adaptive-set / adaptive-online conformal prediction.
- Unsupervised: Fuzzy ART, Fuzzy ARTMAP, Growing Neural Gas, spectral clustering, Affinity Propagation, NMF, Isomap and LLE (also in `HelperModelFactory`).
- Unconventional learners: B-spline KAN, ANFIS, CMAC, GMDH, hyperdimensional computing, symbolic regression and the Tsetlin machine. Guide for all the non-NCO additions: docs/new_models.md.
- **Knowledge Distillation**: Support for teacher-student training with KL-Divergence loss in `PiLightningModule`.
- **Experiment Tracking**: Integration with WandB and MLflow for deeper observability in `TrainingOrchestrator`.
- **Performance**: Upgraded core dependencies and resolved compatibility issues between `peft` and `transformers`.
- **Model Hub**: Added storage statistics, model pruning, and detailed metadata (license, author).
- **Fairness Auditing**: Introduced `FairnessAuditor` for measuring demographic parity and disparate impact.
- **Visual Dashboard**: New real-time training monitoring interface at `src/api/dashboard.py`.
- **vLLM Integration**: Added `VLLMEngine` for high-throughput LLM inference and serving.
- **A/B Testing Framework**: Implemented `ABTestingManager` for traffic splitting and sticky sessions.
- **Model Benchmarking**: Introduced `ModelBenchmarker` for standardized latency and throughput evaluation.
- **API Reference**: Comprehensive guide to core modules added in `docs/API_REFERENCE.md`.

### Fixed

- **Continual Learning**: Fixed `NameError` in `ReplayBuffer` (missing `Any` import).
- **Stability**: Refactored token padding logic in `PiLightningModule` for better robustness in mocked environments.

## [v0.1.0] - 2026-02-02

- **Advanced Research**:
  - Implemented `FederatedAggregator` and `FederatedClient` for privacy-preserving training.
  - Implemented `GANGenerator` and `VAEGenerator` for synthetic data augmentation.
  - Added `MultiAgentEnvWrapper` to support multi-agent reinforcement learning.

- **Explainability & Evaluation**:
  - Implemented `ExplainabilityModule` with Integrated Gradients and attention map extraction.
  - Implemented `Evaluator` with task-specific metrics for classification, regression, and generation.
  - Integrated evaluation and explainability hooks into `TrainingOrchestrator`.

- **Production & Deployment**:
  - Implemented production-ready FastAPI inference server with unified `/v1/predict` endpoint.
  - Added Docker containerization with multi-stage builds and Redis integration.
  - Implemented ONNX export utility for time-series models to support edge deployment.

- **Domain Adaptation**:
  - Implemented `MMDLoss` for distribution alignment.
  - Implemented `GradientReversalLayer` and `DomainDiscriminator` for Domain Adversarial Neural Networks (DANN).
  - Integrated domain adaptation losses into `PiLightningModule`.

- **Continual Learning**:
  - Implemented `EWCCallback` for Elastic Weight Consolidation.
  - Implemented `ReplayBuffer` and `ReplayDataset` for experience replay.
  - Integrated continual learning strategies into `TrainingOrchestrator`.
- **Prompt Engineering Toolkit**:
  - Implementation of `PromptTemplate` engine using Jinja2.
  - New `PromptRegistry` and `FewShotRegistry` for persistent storage of templates and examples.
  - Automated `PromptOptimizer` using LLM-in-the-loop refinement.
  - Integrated template rendering and few-shot decoration into `InferenceEngine`.
- **DeepSpeed Integration**:
  - Full support for `DeepSpeedStrategy` in `TrainingOrchestrator`.
  - Automated ZeRO-stage configuration (Stage 1, 2, and 3).
  - Support for CPU offloading of optimizer states and parameters to handle large models.
- **LoRA & QLoRA Support**:
  - Integrated `peft` library for parameter-efficient fine-tuning.
  - Support for 4-bit (QLoRA) training via `bitsandbytes` and `BitsAndBytesConfig`.
  - Automatic adapter management in `ModelHub` (listing and discovery).
  - Adapter-only saving in `TrainingOrchestrator` to optimize storage.
- **Model Hub**:
  - Centralized `ModelHub` for unified model inventory and lifecycle management.
  - New `StorageManager` for disk space monitoring and model size estimation.
  - Consolidated all model configurations into a single source of truth in `hub.py`.
  - Refactored `ModelRegistry` and `InferenceEngine` to delegate downloads and storage tracking to the Hub.
  - Standardized type hints across the entire model management stack for Python 3.9+ compatibility.

- **Distributed Training**:
  - Implementation of `DistributedDataParallel` (DDP) support in `TrainingOrchestrator`.
  - Added rank-aware logging and progress streaming via `ProgressCallback`.
  - Integrated `pytorch-lightning` for scalable training across multiple GPUs.
- **Multi-Modal Pipelines**:
  - Implemented `HuggingFaceVisionBackbone` for vision encoder support.
  - Implemented `MultiModalBackbone` for aligning vision and text hidden states.
  - Enhanced `InferenceEngine` to support multimodal inputs (image + text).
  - Added support for LLaVA-style architectures (CLIP + LLM).
- **Advanced LLM Support**:
  - Implemented `HuggingFaceBackbone` for native Transformers integration.
  - Added support for Llama-3, Llama-3.1, and DeepSeek (R1-Distill) models.
  - Enhanced `InferenceEngine` with `top_p`, `top_k`, and `repetition_penalty` parameters.
  - Implemented 4-bit/8-bit quantization loading via `bitsandbytes`.
- Initial creation of documentation files:
  - CONTRIBUTING.md
  - ARCHITECTURE.md
    ... (rest of the file)

### Changed

- Refactored `ml_sidecar_main.py` entry point (recent optimizations).
- Enhanced test coverage for core components.

### Fixed

- Resolved local model loading issues with `deepseek-r1-32b`.
