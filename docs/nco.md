# Neural Combinatorial Optimisation (NCO) — developer guide

This guide covers the routing environments, the NCO models and their reinforcement-learning training. The code
was adapted from WSmart-Route (`logic/src/envs`, `logic/src/models`, `logic/src/pipeline/learning`). It is
plain PyTorch with `tensordict`. torchrl and torch_geometric are **not** used.

Contents: [package map](#package-map) · [environment contract](#environment-contract) ·
[policy contract](#policy-contract) · [building a model](#building-an-autoregressive-model) ·
[training](#training) · [evaluation](#evaluation) · [adding things](#how-to-add-things) ·
[tests](#running-the-tests) · [differences from upstream](#differences-from-upstream) ·
[model sections](#model-sections)

## Package map

```
src/envs/routing/              environments (one module per problem; auto-discovered)
  base.py                      RoutingEnvBase: reset/step/get_reward/action mask/check_solution/evaluate
  routing.py                   RoutingEnv: elementary routes from a depot under resource constraints
  tsp.py cvrp.py op.py pctsp.py problems (env + generator + static evaluator + ProblemSpec)
  generators.py                Generator / RoutingGenerator (seeded private torch.Generator)
  problem.py objectives.py resources.py spec.py utils.py improvement.py registry.py
src/models/nco/                models
  __init__.py                  load_all(): imports every subpackage (pkgutil); add a model = add a directory
  common/                      policy contract, decoding strategies, critic, policy base classes
    autoregressive/            ConstructivePolicy, AutoregressivePolicy, AutoregressiveEncoder/Decoder
    non_autoregressive/        NonAutoregressivePolicy, NonAutoregressiveEncoder/Decoder (heatmaps)
    improvement/               ImprovementPolicy, ImprovementEncoder/Decoder
    decoding.py                Greedy, Sampling, BeamSearch, Evaluate, batchify/unbatchify, registry
    critic_network.py          CriticNetwork, create_critic_from_actor
    policy_contract.py         STRATEGIES, check_policy_output
    time_tracking_policy.py    TimeTrackingPolicy
  subnets/
    modules/                   activation, normalization, feed-forward, attention (zoo MHA + cross),
                               skip / static & dynamic hyper connections, GCN, gated GCN, EGC, MPNN,
                               graph ops, subproblem adapter base
    embeddings/                init / context / state / edge / dynamic / positional embeddings
                               (registries; tsp, cvrp, op, pctsp registered)
    encoders/common/           TransformerEncoderBase, MultiHeadAttentionEncoder, layers
    decoders/common/           AttentionDecoderCache, FeedForwardSubLayer, select_action
  <model>/                     one subpackage per model (added by later work)
src/pipeline/nco/              training
  reinforce.py                 REINFORCE (plain torch), registered as "reinforce"
  baselines.py                 none, exponential, mean, pomo, rollout, critic, shared, warmup
  reward_scaler.py             RewardScaler (Welford / EMA), BatchRewardScaler
  evaluate.py                  evaluate_policy (greedy/sampling/multistart/beam), optimality_gap
  epoch.py                     prepare_epoch, regenerate_dataset, compute_validation_metrics
  data.py                      TensorDictDataset, BaselineDataset, iterate_batches
  optim.py                     build_optimizer, build_lr_scheduler
  lightning_module.py          optional NCOLightningModule wrapper
  registry.py                  NCO_ALGORITHM_REGISTRY / NCO_BASELINE_REGISTRY
tests/unit/nco/                test_envs.py, test_common.py, test_reinforce.py, tiny_models.py (fixtures)
```

## Environment contract

```python
from src.envs.routing import get_env, list_envs, load_all

env = get_env("cvrp", num_loc=20, seed=0)       # generator params go straight to the constructor
inst = env.generator(batch_size=[64])           # TensorDict of instances (customers only + depot)
td = env.reset(inst)                            # or env.reset(batch_size=[64]) to draw from the generator
while not td["done"].all():
    td["action"] = choose(td["action_mask"])    # [B] long
    td = env.step(td)["next"]                   # torchrl call shape; step returns {"...", "next": state}
reward = env.get_reward(td, actions)            # [B], higher is better (reads the FINAL state)
```

- Node 0 is the depot. `locs` is `[B, N+1, 2]` after reset (the depot is prepended). `action_mask` is
  `[B, N+1]` bool, and **True means feasible**.
- Common state keys: `current_node [B,1]`, `prev_node [B]`, `visited [B,N+1]`, `tour [B,t]`, `tour_length [B]`,
  `i [B]`, `done/terminated/truncated [B,1]`. Per problem, after reset:
  - cvrp: `demand [B,N+1]`, `vehicle_capacity`, `used_capacity`, `remaining_capacity [B]`
  - op: `prize [B,N+1]`, `max_length [B]`, `node_budget [B,N+1]`, `current_total_prize [B]`
  - pctsp: `penalty`, `real_prize [B,N+1]`, `expected_prize [B,N]`, `cur_total_prize`, `cur_total_penalty`,
    `prize_required [B]`
- `done` is absorbing. Once an instance is done, its mask allows only the depot, which costs nothing. Decoding
  loops can therefore keep stepping finished rows, and actions are padded with 0.
- `env.reset` returns a new state, and `step` never mutates its input in place. `reset` refuses a mid-episode
  state.
- Helpers:
  - `env.get_num_starts(td)`: the number of customers.
  - `env.select_start_nodes(td, S)`: `[B*S]` in `repeat_interleave` order (row `b*S+s` is start `s` of instance
    `b`).
  - `env.max_num_steps(td)`: a guard for policy loops.
  - `env.replay_actions(td, actions)`: returns `(final_state, feasible [B])`.
  - `env.check_solution(td, actions)`: a `[B]` bool. Every action was feasible when taken, the episode
    finished, and the per-problem checks passed.
  - `env.evaluate(td, actions)`: the problem's `evaluate_tour` outputs (`cost`, `reward`, `length`, ...) plus
    `valid`.
  - `random_feasible_rollout(env, inst, generator=...)`.
- **TSP note (kept from upstream).** TSP runs on the shared routing mask, so the depot (node 0) is the start, and
  it is also allowed mid-tour, except when the vehicle is already at the depot with customers left. By the
  triangle inequality an extra depot visit never shortens a tour, so the optimum is still a plain TSP tour. A
  learned or heuristic policy can still emit such visits.
- **PCTSP note.** The training reward weighs the penalties twice as much as `-cost` does. Use
  `env.evaluate(...)["cost"]` to compare with the literature (see `pctsp.py`).

## Policy contract

`src/models/nco/common/policy_contract.py`:

```python
out = policy(td, env, strategy="sampling", num_starts=1, **options)   # td = env.reset(instances), not mutated
out["reward"]          # [B'] float, higher is better
out["actions"]         # [B', L] long, padded with 0 (depot) after the episode ends
out["log_likelihood"]  # [B'] sum of log-probabilities of `actions`; carries the gradient
out["entropy"]         # [B'] optional
out["td"]              # optional final state
check_policy_output(out, batch_size=B')
```

`B' = B * num_starts` for multistart decoding, with start `s` of instance `b` at row `b*S+s`. With
`select_best=True` it is reduced back to `B`.

`AutoregressivePolicy.forward` options:

- `strategy`: `"greedy"`, `"sampling"`, `"multistart_greedy"`, `"multistart_sampling"` or `"beam_search"`.
  - The `multistart_*` strategies default `num_starts` to `env.get_num_starts(td)` and force the first action to
    `env.select_start_nodes`.
  - `beam_search` takes `beam_width` and also returns `beam_actions [B,W,L]` and `beam_reward [B,W]`.
- `actions=[B', L]`: teacher forcing (scores the given actions). Pad finished tours with the depot (0); actions
  that end before every episode is done raise `DecodeError` (`src.exceptions.EnvironmentError`).
- `start_nodes=[B']`: overrides the forced first actions.
- `select_best`, `max_steps`, `return_td`.
- Strategy options: `temperature`, `top_k`, `top_p`, `tanh_clipping`, and so on.
- Sampling uses the policy's own seeded `torch.Generator` (`policy.manual_seed(s)` re-seeds it). Seeded
  sampling is therefore reproducible and does not touch the global RNG.

Decoding strategies live in `common/decoding.py`. `get_decoding_strategy(name, **kw)` builds one, and
`@register_decoding_strategy("name", **defaults)` registers a new one. A strategy's
`step(logits [B,N], mask [B,N] (True=feasible), td)` returns `(action [B], log_prob [B], entropy [B])`.

### Building an autoregressive model

A model provides an encoder and a step decoder. The decoding loop, multistart, teacher forcing and beam search
are shared.

```python
from src.models.nco.common import AutoregressiveDecoder, AutoregressiveEncoder, AutoregressivePolicy
from src.models.nco.common.decoding import repeat_hidden
from src.models.nco.subnets.embeddings import get_context_embedding, get_init_embedding
from src.models.nco.subnets.encoders.common import MultiHeadAttentionEncoder

class MyEncoder(AutoregressiveEncoder):
    def __init__(self, env_name, embed_dim=128):
        super().__init__(embed_dim=embed_dim)
        self.init_embedding = get_init_embedding(env_name, embed_dim)      # td -> [B, N+1, E]
        self.layers = MultiHeadAttentionEncoder(n_heads=8, embed_dim=embed_dim, n_layers=3)
    def forward(self, td, **kw):
        return self.layers(self.init_embedding(td))                       # anything; becomes `hidden`

class MyDecoder(AutoregressiveDecoder):
    def __init__(self, env_name, embed_dim=128):
        super().__init__(embed_dim=embed_dim)
        self.context = get_context_embedding(env_name, embed_dim)         # (h, td) -> [B, 1, E]
    def pre_decoder_hook(self, td, env, hidden, num_starts=1):
        # runs once; td is already [B*S]; hidden is [B, ...]: precompute keys, then expand them
        return td, env, repeat_hidden(hidden, num_starts)                 # default behaviour
    def forward(self, td, cache, num_starts=1):
        logits = ...                                                      # [B*S, N+1]
        return logits, td["action_mask"]                                  # mask True = feasible

policy = AutoregressivePolicy(MyEncoder("cvrp"), MyDecoder("cvrp"), env_name="cvrp", embed_dim=128, seed=0)
```

Hooks to override on the policy: `encode(td)`, to add edges or extra inputs. The other hooks are fixed.

Rules for decoder masks:

- The policy intersects the decoder's mask with `td["action_mask"]`.
- Attention modules in `subnets/modules` (and the zoo's `MultiHeadAttention`) take masks where **True means
  blocked**. Invert the mask before passing it to them.

Non-autoregressive (heatmap) models:

- Subclass `NonAutoregressiveEncoder` (`td -> heatmap [B,N,N]` or `[B,N]`) and `NonAutoregressiveDecoder`
  (`(td, heatmap, env) -> (logits, mask)`).
- In the policy's `forward`, call `policy.common_decoding(strategy, td, env, heatmap, num_starts=..., multistart=...)`,
  which returns `(log_probs [B',L], actions [B',L], final_td, env)` with `final_td["reward"]`. See
  `tests/unit/nco/tiny_models.py::TinyHeatmapPolicy`.

Improvement models:

- `ImprovementPolicy(encoder, decoder)` runs `env.reset` and then `max_steps` moves of an
  `ImprovementEnvBase` environment (`src/envs/routing/improvement.py`).
- No concrete improvement env exists yet. The model unit that needs one adds it.

Building blocks you should not duplicate: embeddings registries (`get_init_embedding`, `get_context_embedding`,
`get_state_embedding`, `get_edge_embedding`, `get_dynamic_embedding`, `pos_init_embedding`), `CriticNetwork`,
`MultiHeadAttentionEncoder`, `AttentionDecoderCache`, graph layers and `get_connection_module`
(skip / hyper connections).

### Registering a model

A model subpackage registers its policy with the zoo's registry:

```python
from src.models.registry import register_model     # == src.utils.registry.MODEL_REGISTRY.register

@register_model("nco_attention_model")              # name must be unique across the zoo; duplicates OVERWRITE silently
class AttentionModelPolicy(AutoregressivePolicy): ...
```

`src.models.nco.load_all()` imports every subpackage of `src/models/nco` and returns
`{subpackage: error}` for the subpackages that failed with `ImportError`. Guard optional dependencies inside
your subpackage with an actionable message (`raise ImportError("... install with `uv sync --extra <x>`")`).

## Training

```python
from src.pipeline.nco import REINFORCE, get_algorithm

algo = REINFORCE(env, policy, baseline="rollout",          # or get_algorithm("reinforce", env=..., ...)
                 baseline_kwargs={"bl_alpha": 0.05},
                 optimizer="adam", optimizer_kwargs={"lr": 1e-4},
                 lr_scheduler=None, entropy_weight=0.0, max_grad_norm=1.0,
                 normalize_advantage=False, critic_loss_weight=0.5,
                 num_starts=None, advantage_scaler=None, bl_warmup_epochs=0, seed=0)
metrics = algo.train_step(env.generator(batch_size=[64]))   # one optimisation step -> dict of floats
history = algo.fit(epochs=10, train_size=10_000, batch_size=64, val_data=val_instances)
res = algo.validate(val_instances, reference_cost=ref)      # evaluate_policy with greedy decoding
```

- Loss: `-mean((R - b).detach() * log_likelihood) - entropy_weight * mean(entropy) + critic_loss_weight * MSE(b, R)`.
  The critic term appears only for learnable baselines.
- `train_step(batch)`:
  1. Unwrap baseline values if present.
  2. `env.reset`, then `rollout(td, "train")` (sampling, or `multistart_sampling` when `num_starts > 1` or the
     baseline has `requires_multistart`).
  3. `calculate_loss(td, out, env, baseline_val)`, backward, clip, step. Clipping (`clip_gradients`) applies
     `max_grad_norm` to the policy parameters and, separately, to the baseline-only parameters (the critic), so
     the value-loss gradients never shrink the policy step. `grad_norm` is the policy's pre-clip norm.

  The returned metrics are `loss`, `grad_norm`, `policy_loss`, `advantage`, `baseline`, `reward`,
  `log_likelihood`, plus `entropy` and `critic_loss` when present.
- Multistart: rewards and log-likelihoods are reshaped to `[B, S]` before the baseline is evaluated. Instance-level
  baselines (`[B]`) are broadcast over the starts (`align_baseline`).
- `fit` does the following each epoch:
  1. Draws fresh instances.
  2. `prepare_epoch`: the rollout baseline wraps them with frozen greedy rewards.
  3. Runs shuffled mini-batches through `train_step`.
  4. `on_epoch_end`: the baseline callback (rollout promotion t-test, warmup), then the scheduler step.

  `setup_baseline(comparison_size, seed)` creates the rollout baseline's private comparison pool. `fit` calls it.
- Baselines:

| name | value | notes |
| --- | --- | --- |
| `none` | 0 | vanilla REINFORCE |
| `exponential` | EMA of the batch mean (`beta=0.8`) | |
| `mean` | batch mean (per start column for `[B,S]`) | |
| `pomo` | mean over the starts of each instance | `requires_multistart`; POMO shared baseline (arXiv:2010.16011) |
| `rollout` | greedy reward of a frozen policy copy | promotion via a paired t-test (`bl_alpha=0.05`) on a private pool (arXiv:1803.08475) |
| `critic` | `CriticNetwork(env_name, ...)` value | built in `setup(policy)`; trained by the MSE term |
| `shared` | critic with a copy of the actor's encoder | `create_critic_from_actor`; trained by the MSE term |
| `warmup` | blend exponential → target | `bl_warmup_epochs > 0` wraps the chosen baseline |

- To write a new algorithm, subclass `REINFORCE` and override `rollout` / `calculate_loss` (for example POMO with
  augmentation, or PPO). Register it with `@register_nco_algorithm("name")` in a new file under
  `src/pipeline/nco/`. `src.pipeline.nco.load_all()` imports it.
- Lightning (optional):

  ```python
  module = NCOLightningModule(algo, train_size, batch_size)
  pl.Trainer(max_epochs=..., reload_dataloaders_every_n_epochs=1).fit(module)
  ```

  The plain-torch algorithm stays the source of truth. `reload_dataloaders_every_n_epochs=1` is required:
  without it Lightning builds the data loader once, and every epoch reuses the first epoch's instances and
  rollout-baseline values (the module logs a warning).

## Evaluation

```python
from src.pipeline.nco import evaluate_policy
res = evaluate_policy(policy, env, instances, strategy="multistart_greedy",   # greedy | sampling | multistart_* | beam_search
                      num_samples=16, batch_size=256, reference_cost=ref)
res["reward"], res["cost"], res["valid"], res["gap"], res["mean_gap"], res["duration"]
```

- `cost` is the problem cost from `env.evaluate(instances, actions)["cost"]` (lower is better). For TSP, CVRP and
  OP it equals `-reward` (for OP, the negative prize). For PCTSP it is `length + remaining penalty`, which differs
  from `-reward` because the training reward counts penalties twice. Best-of-N selection (`sampling`,
  `multistart_*`) still ranks by the policy reward, as upstream does.
- `gap = (cost - ref) / |ref|`: 0 means the policy matches the reference, and a positive gap means it is worse.
- Every solution is checked with `env.check_solution` unless `check_solutions=False`.

## How to add things

- **An environment.** Add `src/envs/routing/<name>.py` and decorate the env and generator classes with
  `@register_routing_env("<name>")` / `@register_routing_generator("<name>")`. Register a `ProblemSpec` in
  `PROBLEMS`. Usually subclass `RoutingEnv` and set `require_all_customers` / `explicit_stop` / `resources`.
  Implement `_check_solution` for the problem-specific static checks. `load_all()` picks the file up, so no list
  needs editing. Add the problem's init/context/state embeddings to `src/models/nco/subnets/embeddings` with
  `@register_embedding(<REGISTRY>, "<name>")`. Then extend the parametrised tests in `test_envs.py` /
  `test_common.py`.
- **A model.** Add the directory `src/models/nco/<model>/` with an `__init__.py` that imports and registers the
  policy (see [Registering a model](#registering-a-model)). Add tests under `tests/unit/nco/` and a section at the
  end of this file.
- **An algorithm.** Add a module under `src/pipeline/nco/` (see [Training](#training)).
- **A decoding strategy.** `@register_decoding_strategy("name")` on a `DecodingStrategy` subclass. The decoding
  and embedding registries are plain dicts; registering an existing name with a different class replaces it and
  emits a `RuntimeWarning`.
- **A baseline.** `@register_nco_baseline("name")` on a `Baseline` subclass (`eval(td, reward, env)`, plus
  optionally `setup`, `wrap_dataset`, `epoch_callback`, `get_learnable_parameters`, `requires_multistart`).

## Running the tests

The zoo's `tests/conftest.py` is broken on its own, so always pass `--noconftest`. Use one thread per process.
On a loaded machine, thread oversubscription makes the suite more than 4x slower.

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest --noconftest -q -p no:cacheprovider tests/unit/nco
python -m ruff check --line-length 120 src/envs/routing src/models/nco src/pipeline/nco tests/unit/nco
```

`tests/unit/nco/tiny_models.py` provides small fixtures built only from the shared blocks:

- `tiny_policy(env_name)`: attention encoder plus pointer decoder.
- `tiny_heatmap_policy(env_name)`: heatmap encoder plus heatmap decoder.
- `heuristic_policy(env_name, nearest=True)`: nearest or farthest neighbour, with no parameters.

Use them to test a new env, strategy or algorithm without a real model.

## Differences from upstream

These differ at the interface level only. Each module's docstring lists its own changes.

- No torchrl or torch_geometric: environments keep the torchrl call shape, and the graph layers use plain torch.
- The autoregressive decoding loop is hosted once in `AutoregressivePolicy`. Upstream ran it inside each model.
- Beam search runs on TensorDict states.
- The REINFORCE critic is trained. Upstream's `REINFORCE` never optimised the critic baseline's parameters, so a
  critic baseline stayed at its initialisation. Here the critic's parameters are in the optimizer, and the loss
  adds `critic_loss_weight * MSE(value, reward)`, which is the value loss of upstream `core/a2c.py`.
- `CriticBaseline` builds a `CriticNetwork` in `setup(policy)` when none is given. Upstream returned zeros.
- `RewardScaler` is not used by upstream REINFORCE. Here it is an optional `advantage_scaler` (default off).
- Not ported, because they are domain-specific (waste collection, multi-day horizons) or belong to later units:
  - waste-collection fast paths (`prepare_uncached_dataset`), PBRS reward shaping, time-based training, the
    mandatory selector (`_apply_packing`)
  - the Lightning `WSTrainer` and its callbacks
  - flash-attention, MoE, MatNet/MDAM/PolyNet attention, GLOP adapters, and the cmptp/ptp/matnet embeddings
  - `envs/common/metrics.py` (day/sample KPI aggregation of the multi-day waste simulator) and
    `envs/common/expand_pool.py` (optional-visit flag set by the day loop for classical solvers)
  - `envs/common/released_specs.py`: its PTP/CMPTP/CMPTPTC specs are waste-specific, and its torch-free CVRP spec
    is covered by `CVRP_SPEC` in `src/envs/routing/cvrp.py` (the zoo env module is already torch-based, so a
    separate lazy-import spec module adds nothing)
  - `envs/base/batch.py` (`BatchMixin`) and the torchrl spec handling of `envs/base/ops.py` (`_make_spec`, spec
    shape syncing): they only keep torchrl `Composite` specs in step with the batch size. `RoutingEnvBase` is plain
    torch with no specs, so there is nothing to sync; the transition logic of `ops.py` is ported in `base.py`
- Gradient clipping: upstream clips `policy.parameters()` only. The port clips the policy the same way and the
  (now trained) baseline-only parameters as a separate group.
- `evaluate_policy` reports the problem cost from `env.evaluate`, not `-reward` (they differ only for PCTSP).

## Model sections

Model workers: append one section per model below. Cover what it is (paper title, year and arXiv id), its
registry name, its constructor arguments, which envs it supports, and its tests.
