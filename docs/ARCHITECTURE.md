# Architecture

[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/downloads/)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

Machine Learning Zoo is designed with a modular architecture to facilitate rapid experimentation and deployment of machine learning models. The system is composed of several key layers.

## High-Level Overview

The system operates as a hybrid application with a core Python-based Machine Learning Sidecar that communicates with a wider system (likely Rust/React based on integration patterns) via IPC.

### Core Components

1.  **Inference Engine (`InferenceEngine`)**:
    - The central orchestrator for model operations.
    - Manages requests for text completion and streaming.
    - Routes requests to appropriate providers (Local, API-based).

2.  **Model Registry (`ModelRegistry`)**:
    - Manages the lifecycle of ML models.
    - Handles loading, unloading, and initialization of models on specific devices (CPU/GPU).

3.  **Transport Layer (`NdjsonTransport`)**:
    - Implements an asynchronous NDJSON (Newline Delimited JSON) protocol over Stdin/Stdout.
    - Allows the Python sidecar to function as a subprocess of a main application.

4.  **Device Management (`DeviceManager`)**:
    - Probes and manages hardware resources (CUDA, MPS, CPU).
    - Ensures models are allocated to the optimal available hardware.

## Directory Structure

- `models/`: Contains model definitions (Backbones, Heads).
- `pipeline/`: Data processing pipelines.
- `configs/`: Hydra/OmegaConf configurations.
- `api/`: Interface definitions.
- `ml_sidecar_main.py`: Entry point for the sidecar service.

## Layering

```
utils  ->  models (backbones, heads, registries)
       ->  pipeline (Lightning trainers, HPO, RL, fairness, …)
       ->  inference / api
       ->  ipc sidecar (NDJSON over stdin/stdout)
```

`src/utils` has no dependency on models. Models depend on configs and utils.
Training and inference depend on models. The sidecar and FastAPI layer sit on top
and must not import training loops in the request path.

## Backbone + Head + ComposedModel

A **backbone** maps inputs to a shared feature tensor. A **head** maps those
features to a task (logits, values, actions). `build_model(backbone_name, head_name, …)`
in `src/models/composed.py` looks up both in `BACKBONE_REGISTRY` / `HEAD_REGISTRY`
and wraps them in `ComposedModel`.

This exists so transfer learning is a head swap, and so HPO can search architecture
combinatorially without a class per pair.

## Registries

`@register_backbone("transformer")` / `@register_head("classification")` /
`@register_pipeline("vae")` write into process-global dicts
(`BACKBONE_REGISTRY`, `HEAD_REGISTRY`, `MODEL_REGISTRY`).
Construction should go through `build_model` or `get_model`, not ad-hoc imports,
so a missing decorator fails at lookup instead of at a distant call site.

## Why NDJSON (not gRPC / REST / Unix sockets)

The sidecar is a subprocess of a host binary. NDJSON over stdin/stdout:

- needs no extra port or socket path
- is language-agnostic and easy to debug (`tee` the stream)
- frames naturally (one JSON object per line) without a schema compiler

gRPC would add a stub toolchain and a listener; REST would need a bound port;
a Unix socket still needs a path and lifecycle. NDJSON is enough for
`inference.complete` request/response pairs.

## How a request flows (`inference.complete`)

1. Host writes one JSON line to the sidecar stdin (`NdjsonTransport`).
2. `ml_sidecar_main` dispatches `inference.complete` to the request handler.
3. The handler loads or reuses a `ComposedModel` (or GGUF/HF sidecar model).
4. `src.pipeline.inference.cli` / the inference engine runs `model(x)` under `no_grad`.
5. The result is wrapped as `{"status": "success", "prediction": …}` and printed
   as one JSON line on stdout.

## How training works (`training.start`)

1. A Hydra `TrainConfig` selects algorithm, env, and model groups
   (`src/configs/__init__.py` `register_configs`).
2. `build_model` (or a pipeline module such as `SLLightningModule`) constructs
   the network.
3. A Lightning `Trainer` runs `fit`; callbacks write checkpoints under `output_dir`.
4. Optional W&B / MLflow loggers attach through the orchestrator.

See [`GLOSSARY.md`](GLOSSARY.md) for term definitions.
