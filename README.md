# Machine Learning Zoo

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![Project Status: Alpha](https://img.shields.io/badge/status-alpha_v0.1.0-orange)](docs/CHANGELOG.md)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Checked with mypy](http://www.mypy-lang.org/static/mypy_badge.svg)](http://mypy-lang.org/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

A modular PyTorch library of model families, training pipelines, RL environments, and a serving sidecar. Other projects consume it as a submodule, so the public import surface is kept stable.

## What and why

Machine Learning Zoo (MLZ) is the shared model and training layer for Cross's stack. Compose a **backbone** (feature extractor) with a **head** (task) through registries, train with Lightning pipelines, or run inference through an NDJSON sidecar. The combinatorial Backbone + Head pattern exists so transfer learning and new tasks do not require a new architecture each time.

```
                 ┌──────────── backbones ────────────┐
  data ──► │ transformer │ lstm │ mamba │ conv │ ──► features
                 └───────────────┬───────────────────┘
                                 │
                 ┌───────────────▼──── heads ────────┐
                 │ classif │ regress │ RL │ sequence │ ──► output
                 └───────────────────────────────────┘
                                 │
     stdin NDJSON ──► sidecar IPC ──► InferenceEngine ──► model
```

## Documentation

- [**Contributing**](git/CONTRIBUTING.md): How to contribute code.
- [**Architecture**](docs/ARCHITECTURE.md): System design overview.
- [**Glossary**](docs/GLOSSARY.md): Backbone, Head, sidecar, NDJSON, and related terms.
- [**Agents**](docs/AGENTS.md): Understanding the Agent/Sidecar system.
- [**Development**](docs/DEVELOPMENT.md): Setup and development guide.
- [**Testing**](docs/TESTING.md) / [**tests/README.md**](tests/README.md): How tests are organised.
- [**Roadmap**](moon/ROADMAP.md): Future plans.
- [**Tutorial**](docs/TUTORIAL.md): Build your first model.

## Features

- **Modular Architecture**: Separate backbones, heads, and pipelines for flexible model composition.
- **Multiple Model Types**: Transformers, LSTMs, CNNs, set models, GPs, flow matching, VQ-VAE, and more.
- **Reinforcement Learning**: Single-agent (PPO/SAC) and multi-agent (MAPPO / CTDE) algorithms.
- **Training extras**: Neuro-symbolic constraints, federated averaging, fairness auditing, explainability, domain adaptation (MMD / DANN), and continual learning (EWC / replay).
- **Preset Configurations**: Ready-to-use Hydra groups for common tasks.
- **Extensible**: New components register with the central registry and expose a config dataclass.

## Installation

We recommend using [uv](https://github.com/astral-sh/uv) for fast, reliable package installation.

```bash
git clone https://github.com/ACFHarbinger/Machine-Learning-Zoo.git
cd Machine-Learning-Zoo

uv pip install -e .

# Development extras
uv pip install -e ".[dev,docs]"

# Optional: GGUF / llama.cpp local LLMs
uv pip install -e ".[llm]"

# GPU wheels (if you have CUDA)
uv pip install -e ".[gpu]"
```

See [DEPENDENCIES.md](docs/DEPENDENCIES.md) for a full list of requirements.

## Quick start

```python
import torch
from src.models.composed import build_model

model = build_model(
    backbone_name="transformer",
    head_name="classification",
    backbone_config={"hidden_dim": 32, "num_layers": 1, "num_heads": 4, "ff_dim": 64, "input_dim": 8},
    head_config={"num_classes": 3},
)

x = torch.randn(2, 5, 8)
logits = model(x)
loss = logits.mean()
loss.backward()
print(logits.shape)  # (2, 3)
```

### CLI

```bash
mlzoo --list-presets
mlzoo presets/supervised_classification.yaml
```

## Support

If you encounter issues, please check [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) or open an issue on GitHub.
