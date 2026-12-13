# Changelog

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `docs/GLOSSARY.md` and ARCHITECTURE.md layering / registry / NDJSON / request-flow sections.
- Compatibility shims for renamed packages: `src.env` → `src.envs`, `src.backtesting` → `src.pipeline.backtesting`, `src.infer`, `src.commands`, `src.utils.definitions`, `src.utils.plot_utils`.
- Fast CPU smoke tests for backbones, heads, composed `build_model`, graph layers, xLSTM, TSMamba, and neuro-symbolic models (`tests/unit/models/test_cpu_smoke.py`, `test_graph_layers.py`, `test_factory_smoke.py`).
- Hydra config groups for the 2026 model families under `configs/model/` (`deep_sets`, `set_transformer`, `perceiver`, `conditional_flow_matching`, `ncsn`, `vqvae`, `gp_regressor`).
- `tests/README.md` describing layout, markers, and how to add a test.
- Compatibility shims so `src.pipeline.core.*` and `src.pipeline.hpo.de*` keep resolving after the pipeline/HPO refactor.
- Optional extra `llm` for `llama-cpp-python` (import-guarded GGUF loading).

### Fixed

- `MambaBackbone` now reads `MambaBackboneConfig.d_state` / `d_conv` / `expand` (construction previously raised `AttributeError`).
- `build_model` resolves sibling `*Config` dataclasses from the component module instead of scanning `dir(cls)`.
- `GraphConvolution` broadcasts a 2-D adjacency to the batch; `GatedGraphConvolution` no longer zeros *existing* edges.
- `GatedGraphConvolution` imports `ActivationFunction` / `Normalization` from `src.models.modules`.
- `wandb==0.15` compatibility: pin `sentry-sdk>=1.40,<2` (Hub API).
- Relative imports in moved Lightning / SAC / PPO modules (`....utils`, `....configs`, `....envs`).
- `GraphConvolution` max aggregation no longer uses inplace scatter (breaks backward).
- `EfficientGraphConvolution.aggregate` uses `Optional[int]` so PyG's inspector works on Python 3.11.
- `VotingRegressor` ignores classifier-only `voting=`.
- `FeaturePipeline` fits `VarianceThreshold` on scaled features (same space as `transform`).
- `IsomapAlgorithm` replaces non-finite geodesic distances before the MDS eigen-step.
- `MAMLLightningModule` accepts `inner_lr` / `outer_lr` kwargs as well as a `cfg` dict.
- `DEHB` in `src.pipeline.hpo.dehb` is the wrapper (default `n_workers=1`), not the raw upstream class.
- Set models: Deep Sets, Set Transformer, Perceiver, Slot Attention and Conditional Neural Process (`src/models/sets`).
- Generative models: conditional Flow Matching, NCSN and VQ-VAE.
- Statistical models (`src/models/statistical`): Gaussian-process regression and classification, and conformal prediction.
- Unsupervised: spectral clustering, Affinity Propagation, NMF, Isomap and LLE (also in `HelperModelFactory`).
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
