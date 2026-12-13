# Glossary

Domain terms used across Machine-Learning-Zoo, with the source module that implements them.

| Term | Meaning | Source |
| :--- | :--- | :--- |
| Backbone | Feature extractor (Transformer, LSTM, Conv, Mamba, …). Swap independently of the task head. | `src/models/backbones/` |
| Head | Task-specific output (classification, regression, sequence, RL policy). | `src/models/heads/` |
| ComposedModel | `backbone + head` wrapper built by `build_model`. | `src/models/composed.py` |
| Sidecar | Python process that loads models and serves the host app over stdin/stdout. | `src/ml_sidecar_main.py` |
| NDJSON | Newline-delimited JSON: one JSON object per line. Used as the sidecar IPC framing. | `src/ipc/ndjson_transport.py` |
| FedAvg | Federated averaging of client weights. | `src/pipeline/federated_learning/engine.py` |
| EWC | Elastic Weight Consolidation for continual learning. | `src/pipeline/continual_learning/engine.py` |
| MAPPO | Multi-agent PPO with a shared critic at train time. | `src/pipeline/reinforcement_learning/core/multi_agent_rl.py` |
| CTDE | Centralized training, decentralized execution (MAPPO). | `src/pipeline/reinforcement_learning/core/multi_agent_rl.py` |
| MMD | Maximum mean discrepancy; aligns source/target feature distributions. | `src/pipeline/domain_adaptation/engine.py` |
| GRL | Gradient reversal layer used by DANN. | `src/pipeline/domain_adaptation/engine.py` |
| DANN | Domain-adversarial neural network (GRL + domain discriminator). | `src/pipeline/domain_adaptation/` |
| MAML | Model-agnostic meta-learning (inner/outer loop). | `src/pipeline/meta/maml.py` |
| GAE | Generalized advantage estimation in on-policy RL. | `src/pipeline/reinforcement_learning/` |
| Integrated Gradients | Attribution method for explainability. | `src/pipeline/explainability/` |
| Demographic Parity | P(Ŷ=1 \| A=a) equal across protected groups. | `src/pipeline/fairness/engine.py` |
| Disparate Impact | Ratio of positive rates across groups. | `src/pipeline/fairness/engine.py` |
| Equalized Odds | Equal TPR/FPR across groups. | `src/pipeline/fairness/engine.py` |
