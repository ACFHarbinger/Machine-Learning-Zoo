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
  pdp.py spctsp.py             pickup and delivery; stochastic PCTSP
  atsp.py                      asymmetric TSP on a cost matrix (MatNet)
  tsp_kopt.py                  TSP improvement env (tour `solution`, 2-opt step, commit_solution for model-side executors, with_initial_solutions)
  op_required.py               OP + required-node depot rule (worker env of the HRL manager)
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
                               graph ops, subproblem adapter base, flash_attention (SDPA multi-head attention),
                               moe_dispatcher / moe_layer / moe_feed_forward / pointer_attn_moe (mixture of experts)
    embeddings/                init / context / state / edge / dynamic / positional embeddings
                               (registries; tsp, cvrp, op, pctsp, pdp, spctsp, op_required registered)
    encoders/common/           TransformerEncoderBase, MultiHeadAttentionEncoder, layers
    encoders/moe/              MoEGraphAttentionEncoder
    encoders/{gat,gac,gcn,ggac,mlp,tgc}/  graph encoders (plain torch); encoders/graph_inputs.py  kNN / complete adjacency from locs
    decoders/common/           AttentionDecoderCache, FeedForwardSubLayer, select_action
    decoders/glimpse_pointer.py  GlimpsePointerDecoder (upstream glimpse decoder; MoE pointer option)
    decoders/multi_solution.py   MultiSolutionPolicyMixin: S free solutions per instance with one encoder pass
    factories/                 component factories by name, GraphEncoderAdapter
    other/                     recurrent demand predictors of the temporal attention model
  attention_model/ pointer_network/   Attention Model and Sym-NCO policy, Pointer Network (unit b1)
  matnet/ mdam/ polynet/       MatNet, MDAM, PolyNet (unit b2)
  moe/ temporal_attention_model/ hybrid_attention_model/   MoE policies, temporal AM, hybrids (unit b3)
  nargnn/                      NAR-GNN: plain-torch k-NN edge-gated GNN heatmap + SimpleNARDecoder (nco_nargnn)
  deepaco/                     DeepACO: attention heatmap encoder + ant colony decoder with 2-opt, TSP (nco_deepaco)
  gfacs/                       GFACS: DeepACO + learnable logZ, TSP (nco_gfacs)
  glop/                        GLOP: NAR-GNN partition + per-route local solver, route adapters, TSP/CVRP (nco_glop)
  improvement_moves/           shared refinement loop with move replay (MoveImprovementPolicy), select_index
  dact/ n2s/ neuopt/           improvement models (registered nco_dact, nco_n2s, nco_neuopt)
  transductive/                ActiveSearch, EAS, EASEmb, EASLay (test-time search)
  hypernet/ weight_adjustment_rnn/ hrl_manager/   meta-learning models (unit b7)
src/pipeline/nco/              training
  reinforce.py                 REINFORCE (plain torch), registered as "reinforce"
  baselines.py                 none, exponential, mean, pomo, rollout, critic, shared, warmup
  reward_scaler.py             RewardScaler (Welford / EMA), BatchRewardScaler
  evaluate.py                  evaluate_policy (greedy/sampling/multistart/beam), optimality_gap
  epoch.py                     prepare_epoch, regenerate_dataset, compute_validation_metrics
  data.py                      TensorDictDataset, BaselineDataset, iterate_batches
  optim.py                     build_optimizer, build_lr_scheduler
  lightning_module.py          optional NCOLightningModule wrapper
  augmentation.py              StateAugmentation (symmetric / dihedral8)
  pomo.py symnco.py            POMO and Sym-NCO training ("pomo", "symnco")
  mdam.py polynet.py           MDAM and PolyNet training ("mdam", "polynet")
  mvmoe.py                     MVMoE_AM / MVMoE_POMO ("mvmoe_am", "mvmoe_pomo")
  gfacs.py                     GFACS trajectory-balance training (subclass of REINFORCE), registered as "gfacs"
  ppo.py                       PPO (episode-level, critic, clipped surrogate), registered as "ppo"; evaluate_improvement_policy
  a2c.py adaptive_imitation.py imitation.py   A2C, behaviour cloning, RL + annealed imitation
  clipped_surrogate.py dr_grpo.py gspo.py sapo.py gdpo.py   PPO-style base + GRPO family
  losses/                      nll, weighted_nll, kl, reverse_kl, js (IMITATION_LOSSES)
  pbrs.py                      PBRSShaper, potentials (op, pctsp), PBRSMixin
  meta/                        reward-weight strategies, "meta_rl" and "hrl" trainers (imported by load_all)
  registry.py                  NCO_ALGORITHM_REGISTRY / NCO_BASELINE_REGISTRY
tests/unit/nco/                test_envs.py, test_common.py, test_reinforce.py, tiny_models.py (fixtures),
                               test_b<unit>_*.py per model unit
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
- `tsp_kopt` (`src/envs/routing/tsp_kopt.py`) is the improvement env. Subclass
  `src.models.nco.improvement_moves.MoveImprovementPolicy` (not the bare `ImprovementPolicy`) to get move replay
  (`actions=[B,T,k]`, or `[B,S,T,k]` with `num_starts=S`), the `solution` output and the hooks `prepare_state` /
  `init_search` / `apply_move` / `update_search`.
- `evaluate_policy` assumes constructive action sequences. For improvement policies use
  `src.pipeline.nco.ppo.evaluate_improvement_policy` (or `PPO.validate`).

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

- PPO (`src/pipeline/nco/ppo.py`, `get_algorithm("ppo", env=..., policy=...)`): episode-level as upstream. Each
  step does one sampled rollout, then `ppo_epochs` (10) x shuffled mini-batches (`mini_batch_size` 0.25). Each
  mini-batch re-scores the stored actions (`policy(td, env, actions=...)`) and minimises
  `-mean(min(r A, clip(r, 1±0.2) A)) + 0.5 * MSE(V, R)` with `A = normalise(R - V)`. The critic defaults to
  `create_critic_from_actor(policy, hidden_dim=512)`. One Adam covers policy+critic, with joint clipping at 0.5.
  Use `train_step` / `fit`; `NCOLightningModule` cannot host PPO (`calculate_loss` raises). Validation of
  improvement policies starts from tours drawn from a generator seeded with `solution_seed` (default 0) afresh per
  call, so epochs are comparable.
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
  - waste-collection fast paths (`prepare_uncached_dataset`), time-based training, the mandatory selector
    (`_apply_packing`)
  - the Lightning `WSTrainer` and its callbacks
  - the cmptp/ptp embeddings (waste-specific problems)
  - the deep graph attention decoder (`DeepGATDecoder`) and with it the attention model's `DeepDecoderPolicy`
  - the hybrid two-stage policy's HGS/ALNS/neural-ACO initial solvers and 19 of its 22 operators (see
    [Hybrid attention models](#hybrid-attention-models-srcmodelsncohybrid_attention_model))

  Ported since the foundation: flash attention (`subnets/modules/flash_attention.py`), MoE, the MatNet/MDAM/PolyNet
  attention, the GLOP route adapters (`src/models/nco/glop/adapters.py`) and PBRS reward shaping
  (`src/pipeline/nco/pbrs.py`).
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
- PPO is episode-level (upstream has no n-step PPO). Upstream's improvement policies ignored `actions` and
  resampled during PPO re-evaluation; the ports replay the stored moves exactly, and `tsp_kopt` keeps a given
  `solution` on reset so the replay starts from the same tour.
- `tsp_kopt` training resets draw initial tours from a seeded, advancing private generator (`solution_seed`);
  evaluation (`evaluate_improvement_policy` / `PPO.validate`, argument `solution_seed`, via
  `TSPkoptEnv.with_initial_solutions`) reseeds a fresh generator per call, so validation on fixed data is
  reproducible, as upstream's fixed-seed generator was.
- For N2S the critic sees the env's reset tour, while the policy replaces a precedence-infeasible tour with the
  canonical pickup/delivery tour (same as upstream).

## Model sections

Model workers: append one section per model below. Cover what it is (paper title, year and arXiv id), its
registry name, its constructor arguments, which envs it supports, and its tests.

### Attention Model (`nco_attention_model`)

"Attention, Learn to Solve Routing Problems!" (2019, arXiv:1803.08475). `src/models/nco/attention_model/`.

- **Encoder:** the problem's init embedding, then the shared `MultiHeadAttentionEncoder`.
- **Decoder:** `GlimpseDecoder`. It runs one multi-head glimpse over the feasible nodes, then computes pointer
  logits averaged over the heads and clipped with `10*tanh`.
- **Query:**
  - tsp and pdp: the current-node embedding plus a learned `Linear(E,E,bias=False)`, as in upstream's fallback.
  - cvrp, op, pctsp and spctsp: the zoo context embedders (remaining capacity, remaining length budget, prize still
    required). Upstream used the current-node-only fallback for these, so checkpoints for these envs are not
    comparable with upstream.

`AttentionModelPolicy(env_name, embed_dim=128, hidden_dim=512, n_encode_layers=3, n_heads=8, normalization="batch",
activation="relu", dropout_rate=0.1, connection_type="skip", tanh_clipping=10.0, mask_inner=True, mask_logits=True,
seed=42)`

- Envs: tsp, cvrp, op, pctsp, pdp, spctsp.
- Every AutoregressivePolicy strategy works, including beam search.
- Not yet ported: DeepDecoderPolicy, which waits for the deep graph attention decoder (no unit ports it yet).
- `GlimpseDecoder` has the same math as `subnets/decoders/glimpse_pointer.GlimpsePointerDecoder` (unit b3); the two
  are kept separate for now.

### Sym-NCO policy (`nco_symnco`)

"Sym-NCO: Leveraging Symmetricity for Neural Combinatorial Optimization" (2022, arXiv:2205.13209).

- It is the Attention Model plus a 3-layer MLP projection head on the init embeddings.
- The output adds `init_embeds` and `proj_embeddings`.

### Pointer Network (`nco_pointer_network`)

"Pointer Networks" (2015, arXiv:1506.03134), with the glimpse and clipping of arXiv:1611.09940.

- **Architecture:** an LSTM encoder, and an LSTMCell decoder followed by the glimpse and an additive pointer
  attention.
- The (h, c) state lives in the decoding cache, so beam search re-indexes it.
- It sees coordinates only, so it is a TSP model.
- **Difference from upstream:** decoding steps the env and uses its mask.
- **Multistart (new; upstream had no forced-start path):**
  - Step 0 still runs the decoder on decoder_in_0, and the log-prob of the forced start is counted.
  - Step 1 reads the start node's embedding.

### POMO (`pomo`)

"POMO: Policy Optimization with Multiple Optima for Reinforcement Learning" (2020, arXiv:2010.16011).

`POMO(env, policy, num_augment=8, augment_fn="dihedral8", first_aug_identity=True, num_starts=None, augment_seed=0,
**REINFORCE args)`

- The baseline is forced to "none". Loss: `-mean((R - mean_S R).detach() * log p)`.
- Starts are distinct. On pdp each of the N/2 pickups appears twice.
- Augmentation is used at inference only, through `evaluate_augmented`.

### Sym-NCO training (`symnco`)

`SymNCO(env, policy, alpha=0.2, beta=1.0, **POMO args)`

- Each batch goes through augment, then multistart sampling, giving [B, A, S].
- Loss: `loss_ps + beta*loss_ss + alpha*loss_inv`.
- validate: the best over augmentations x starts, greedy.

### Augmentation (`src/pipeline/nco/augmentation.py`)

`StateAugmentation(num_augment=8, augment_fn="symmetric"|"dihedral8"|callable, first_aug_identity=True,
normalize=False, feats=("locs","depot"), seed=0)`

- Rows are interleaved: row b*A+a is copy a of instance b.
- **Upstream bug fixed:** upstream's dihedral8 mixed instances.
- depot is transformed together with locs.
- normalize applies one min-max scale, from locs, to every key.

### PDP and SPCTSP environments

- **pdp:** customers 1..N/2 are pickups. Delivery i+N/2 opens after pickup i. The depot is never an action.
  Reward = minus the closed tour length.
  - Known gap (found at integration): padding a finished pdp episode with the depot keeps the reward but grows
    `tour_length`, so pdp is not in `test_envs.py`'s `ENV_NAMES` (`test_done_is_absorbing` fails). It is in
    `test_common.py`'s list.
- **spctsp:** PCTSP with stochastic=True. The real prize is revealed on visit.
- **Embeddings:** pdp uses the TSP classes; spctsp uses the PCTSP classes (`subnets/embeddings/pdp_spctsp.py`,
  imported by the embeddings package).

Tests: `tests/unit/nco/test_b1_*.py`.

### MatNet (`nco_matnet`)

"Matrix Encoding Networks for Neural Combinatorial Optimization" (2021, arXiv:2106.11113). `src/models/nco/matnet/`.

**Architecture:** the init embedding projects the mean and minimum of each row and each column of `cost_matrix`. It
is followed by `num_layers` mixed-score attention layers: row→column and column→row dot products plus a per-head
weight times D[i,j], then residual + norm + ReLU feed-forward. The step decoder is a glimpse attention from
`project_step_context(row_emb[current_node])`, with the heads averaged, tanh clipping and masking.

**Constructor:** `MatNetPolicy(embed_dim=256, hidden_dim=512, num_layers=5, n_heads=8, tanh_clipping=10,
normalization="instance", mask_inner=True, env_name="atsp", seed=42)`.

**Envs:** any env with `cost_matrix` (or `dist`); in this zoo, `atsp`. All AutoregressivePolicy strategies work,
including multistart, beam search and teacher forcing.

**Training:** `REINFORCE(env, policy, baseline="pomo")`, as in the paper: N-1 forced first moves on ATSP.
exponential, mean and none also work.

**Differences from upstream:** upstream projected the mean column embedding into a graph_context that its logits
never read; that projection is omitted.

**ATSP env (`atsp`, `src/envs/routing/atsp.py`):**

- `ATSPGenerator(num_loc, min_dist=0, max_dist=1, tmat_class=True, seed)` builds random asymmetric matrices with a
  zero diagonal. With tmat_class=True, the triangle inequality is enforced by relaxation.
- Node 0 is the fixed start (visited at reset). The actions visit the other N-1 nodes, and the reward is
  -(tour + closing edge to 0).
- Padding after the tour is a no-op.
- `ATSP.evaluate_tour` measures 0→pi→0. Upstream rolled pi without node 0, which disagreed with the env reward.
- `get_num_starts` = N-1.
- ATSP has no `locs`, so it is not in the shared parametrised env lists.

Tests: `tests/unit/nco/test_b2_atsp.py`, `test_b2_matnet.py`.

### MDAM (`nco_mdam`, algorithm `mdam`)

"Multi-Decoder Attention Model with Embedding Glimpse for Solving Vehicle Routing Problems" (AAAI 2021,
arXiv:2012.10638). `src/models/nco/mdam/`, `src/pipeline/nco/mdam.py`.

**Architecture:**

- The encoder is attention layers (ReLU FF, skip) followed by an MDAM attention layer that keeps attn and V. Its
  `change(attn, V, h_old, mask)` re-aggregates over the feasible nodes (the embedding glimpse).
- There are P decoder paths, each with its own context embedder and projections, plus a shared visited-flag dynamic
  embedding.
- Every `eg_step_gap` steps (default 200), each row is re-encoded with the embedding glimpse.
- The output has `kl_divergence`: the mean pairwise KL of the paths' first-step distributions.

**Constructor:** `MDAMPolicy(env_name, embed_dim=128, num_encoder_layers=3, num_heads=8, num_paths=5,
normalization="batch", feed_forward_hidden=512, eg_step_gap=200, tanh_clipping=10, seed=42)`.

**Envs:** tsp, cvrp, op, pctsp.

**Decoding:**

- `num_starts=num_paths` returns every path (rows B·P, row b·P+p).
- `num_starts=1` (default) returns the best path per instance, so the rollout baseline and greedy evaluate_policy
  see the maximum over paths (upstream's mdam_rollout).
- Strategies: greedy or sampling. Multistart and beam search raise ConfigurationError.
- Teacher forcing needs `num_starts=num_paths`.

**Training:** `MDAM(env, policy, baseline="rollout", kl_weight=0.01, **REINFORCE kwargs)`. The loss is REINFORCE over
the [B,P] rewards with the instance baseline broadcast, minus kl_weight·KL. The "shared" baseline is untested with
MDAM and probably does not work (its encoder returns a tuple).

**Differences from upstream:**

- Upstream's loss read the KL from the `entropy` key, which was never set, so its bonus was 0.
- The dynamic updates are split into heads before being added; upstream only broadcast when they were scalars.
- The paths decode together in the shared loop.
- The unused W_placeholder and project_step_context are removed.

Tests: `tests/unit/nco/test_b2_mdam.py`.

### PolyNet (`nco_polynet`, algorithm `polynet`)

"PolyNet: Learning Diverse Solution Strategies for Neural Combinatorial Optimization" (2024, arXiv:2402.14048).
`src/models/nco/polynet/`, `src/pipeline/nco/polynet.py`.

**Architecture:**

- Encoder: init embedding plus MultiHeadAttentionEncoder (upstream GraphAttentionEncoder).
- Decoder: query = projected mean embedding + context(h, state); keys are the node projections plus the
  visited-flag updates.
- PolyNetAttention: inner MHA → project_out → concatenate the strategy's binary vector (ceil(log2 K) bits) → 2-layer
  ReLU MLP residual → logits, then tanh-clipped (10).

**Constructor:** `PolyNetPolicy(k=128, env_name, embed_dim=128, num_encoder_layers=6, num_heads=8,
normalization="instance", feedforward_hidden=512, poly_layer_dim=256, temperature=1, tanh_clipping=10,
dropout_rate=0.1, seed=42)`.

**Envs:** tsp, cvrp, op, pctsp.

**Decoding:**

- greedy/sampling with `num_starts=S>1` gives S free (not start-forced) solutions per instance; row b·S+s uses
  vector s mod K, and the encoder runs once per instance.
- `multistart_*` uses the foundation's forced starts, with start s conditioned on vector s mod K.
- `select_best=True` keeps the best solution per instance.
- Beam search raises ConfigurationError.

**Training:** `PolyNet(env, policy, baseline="pomo", k=policy.k, val_num_solutions=k)`. It draws K free samples per
instance, and the population-mean baseline is upstream's loss. `validate` keeps the best of the greedy solution of
each strategy.

**Differences from upstream:**

- Upstream's step decoder gave every row strategy vector 0 and ignored num_starts.
- Upstream added a [B,E] graph context to a [B,1,E] step context, which broadcast to [B,B,E].
- Upstream stored tanh_clipping without applying it.
- num_augment (a repeat with no transform) is not ported.

Tests: `tests/unit/nco/test_b2_polynet.py`.

### Shared helper: multi-solution decoding

`src/models/nco/subnets/decoders/multi_solution.py`: `MultiSolutionPolicyMixin.decode_solutions(td, env, strategy,
num_solutions, select_best=False, **kw)` decodes S free solutions per instance with one encoder pass. Decoders
recover S with `solutions_per_instance(rows, encoded_instances)`. MDAM and PolyNet use it.

### Mixture of experts, MVMoE (`src/models/nco/moe`, `src/pipeline/nco/mvmoe.py`)

- What: a sparsely-gated MoE ("Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer",
  2017, arXiv:1701.06538) inside the attention model ("Attention, Learn to Solve Routing Problems!", 2019,
  arXiv:1803.08475), as in "MVMoE: Multi-Task Vehicle Routing Solver with Mixture-of-Experts" (2024,
  arXiv:2405.01029).
- Building blocks (new files under `subnets/`):
  - `modules/moe_dispatcher.SparseDispatcher`
  - `modules/moe_layer.MoE`: noisy top-k gating. The balancing loss is kept in `aux_loss` (default weight 0; no
    algorithm adds it). It stays attached to the graph only when `loss_coef != 0`, and deepcopy and pickle always
    see it detached.
  - `modules/moe_feed_forward.MoEFeedForward`
  - `modules/pointer_attn_moe.PointerAttnMoE`: mask True = feasible. With `mask_inner=False` no mask is passed to
    the glimpse.
  - `encoders/moe.MoEGraphAttentionEncoder`
  - `decoders/glimpse_pointer.GlimpsePointerDecoder`: upstream's glimpse decoder.
    - Logits: multi-head glimpse, then per-head pointer logits against head-split keys, scaled by 1/sqrt(head_dim)
      and averaged over heads. No output projection. Then 10·tanh.
    - The query is a learned Linear of the context when the context is the bare current node (tsp).
    - `moe_kwargs` switches the glimpse to the MoE pointer.
- Models:
  - `"nco_moe"` = `MoEPolicy(env_name, embed_dim=128, hidden_dim=128, n_encode_layers=3, n_heads=8,
    normalization="batch", num_experts=4, k=2, noisy_gating=True, moe_kwargs=None, tanh_clipping=10.0,
    mask_inner=True, seed=42, **encoder_kwargs)`. `moe_kwargs={"encoder": {...}, "decoder": {...}}` (default
    `DEFAULT_MOE_KWARGS`) also puts experts in the decoder.
  - `"nco_moe_temporal_am"` = `MoETemporalAMPolicy`: the temporal AM with the MoE encoder.
- Algorithms:
  - `"mvmoe_am"` = `MVMoE_AM(env, policy=None, moe_kwargs=None, baseline="rollout", policy_kwargs=None,
    **reinforce_kwargs)`
  - `"mvmoe_pomo"` = `MVMoE_POMO(env, policy=None, moe_kwargs=None, num_starts=None, num_encoder_layers=6,
    normalization="instance", policy_kwargs=None, **reinforce_kwargs)`: REINFORCE with the `pomo` baseline. Any
    other `baseline` raises `ConfigurationError`. The augmentation arguments are stored but unused, as upstream.
- Differences from upstream:
  - Upstream's MVMoE wrappers passed `moe_kwargs` to a policy that ignored them, so they trained without experts.
    Here they build `MoEPolicy`.
  - Because of this, `DEFAULT_MOE_KWARGS["encoder"]["hidden_act"]="ReLU"` now takes effect. MVMoE's experts use
    ReLU, while `nco_moe` with `moe_kwargs=None` keeps the MoE encoder's GELU default.
- Determinism: train-mode gating noise uses the global torch RNG. Seed `torch.manual_seed` as well as
  `policy.manual_seed`.
- Envs: tsp, cvrp, op, pctsp.
- Tests: `tests/unit/nco/test_b3_moe.py`, `tests/unit/nco/test_b3_mvmoe.py` (includes a fixed-batch overfit check).

### Temporal attention model (`src/models/nco/temporal_attention_model`)

- What: the attention model with a recurrent one-step forecast of each node's demand, fused into the init
  embeddings: `Linear(1,E)` on the forecast, then `Linear(2E,E) -> act -> Linear(E,E)` on the concatenation.
- Registry: `"nco_temporal_am"` = `TemporalAMPolicy(env_name, embed_dim=128, hidden_dim=512, temporal_horizon=5,
  predictor_layers=2, predictor_type="gru"|"lstm", n_encode_layers=3, n_heads=8, normalization="batch",
  dropout_rate=0.1, activation_function=None, tanh_clipping=10.0, mask_inner=True, seed=42, encoder_layers=None)`.
  Unknown keyword arguments raise `ConfigurationError`.
- Input: `td["demand_history"]` `[B, N, H]` or `[B, N, H, 1]`, for all nodes or only the customers. Missing history
  means zeros. The input is never modified.
- Forecasters: `subnets/other.GatedRecurrentUnitDemandPredictor` and `LongShortTermMemoryDemandPredictor`
  (upstream's fill predictors, renamed), built with `build_demand_predictor`. `update_demand_history` rolls the
  window.
- Not ported: the waste simulator's `compute_simulator_day`.
- Envs: tsp, cvrp, op, pctsp.
- Tests: `tests/unit/nco/test_b3_temporal_am.py`.

### Hybrid attention models (`src/models/nco/hybrid_attention_model`)

- `"nco_hybrid_two_stage"` = `HybridTwoStagePolicy("tsp", embed_dim=128, hidden_dim=128, n_encode_layers=3,
  n_heads=8, refine_steps=10, seed=42, init_solvers=None, operators=None, operator_iterations=5)`. How it runs:
  - An attention encoder encodes the instance.
  - A router MLP picks an initial solver per instance.
  - For `refine_steps` steps, `ImprovementStepDecoder` picks an operator per instance and applies it.
  - `log_likelihood` sums the sampled operator log-probs.
- **Reduced port, pending acceptance:**
  - Upstream's HGS, ALNS and neural-ACO initial solvers and 19 of its 22 operators are not ported yet (follow-up:
    WSmart-Route `logic/src/policies/vectorized/routing`).
  - With the defaults the router has one output, so stage 1 is not learned (upstream never adds the router's
    log-prob to the likelihood either).
  - TSP only.
  - Extending it: initial solvers are `name -> solver(td, env, dist, generator) -> [B, N+2]`, and
    `constructive_init_solver(policy)` wraps any policy as a solver. Operators are `operator(tours, dist, **opts)`.
- `"nco_neural_heuristic_hybrid"` = `NeuralHeuristicHybrid(neural_policy, heuristic_policy)`. `LocalSearchRefiner`
  is a refiner built on the ported operators.
- Fixed upstream operator bugs: relocate to an earlier position duplicated a node; swap of adjacent nodes used a
  wrong gain.
- Tests: `tests/unit/nco/test_b3_hybrid.py`.

### NAR-GNN (`nco_nargnn`)

- **What it is.** A non-autoregressive edge-heatmap policy. Upstream `core/nargnn`. The anisotropic edge-gated GNN
  encoder is the one of "DeepACO: Neural-enhanced Ant Systems for Combinatorial Optimization" (2023,
  arXiv:2309.14032).
- **How it works.**
  1. `get_init_embedding(env)` embeds the nodes.
  2. A k-NN graph is built (`k_sparse`, default `max(N//5, 10)`, capped at N-1).
  3. `num_layers_graph_encoder` GNN layers run (default 15), using BatchNorm1d and a mean aggregation.
  4. An edge MLP (`num_layers_heatmap_generator`, default 5) produces `log(sigmoid + 1e-12)` as the dense `[B,N,N]`
     heatmap. Edges outside the graph get about -27.6.
  5. `SimpleNARDecoder` reads the current node's row.
- **Arguments.** `NARGNNPolicy(env_name, embed_dim=64, num_layers_graph_encoder=15, num_layers_heatmap_generator=5,
  act_fn="silu", agg_fn="mean", k_sparse=None, train/val/test_strategy, seed)`.
- **Envs.** tsp, cvrp, op, pctsp.
- **Decoding.** Through `common_decoding`: greedy, sampling, multistart_*, select_best, and teacher forcing via
  `actions=`.
- **Training.** `REINFORCE(env, policy, baseline="mean")`. Upstream's "rollout" option was the batch mean.
  `"exponential"` is also available.
- **Note.** The last GNN layer's node update is unused by the heatmap, as upstream, so those parameters get no
  gradient.
- **Also exported.** `NARGNNNodeEncoder` returns the processed node embeddings. `NARComponentFactory` builds the
  `"nar"` and `"aco"` decoders.

### DeepACO (`nco_deepaco`)

- **Paper.** "DeepACO: Neural-enhanced Ant Systems for Combinatorial Optimization" (2023, arXiv:2309.14032).
  Upstream `core/deepaco`.
- **Encoder.** `nn.TransformerEncoderLayer` stack, then the pair MLP `[h_i, h_j]`, then a row `log_softmax`.
- **Ant decoder.** `ACODecoder(n_ants=20, alpha=1, beta=2, use_local_search=True)`.
  - `prob = exp(heatmap)^alpha * (1/d)^beta`.
  - Each ant starts at node 0 and samples the next unvisited node.
  - The best ant is kept. Optional 2-opt runs (node 0 fixed, at most 10 sweeps).
- **Outputs.** `reward` is the best ant's -length. `log_likelihood` is the mean over all ants, as upstream.
  `return_all=True` gives `[B, n_ants]` tensors and `ls_*`.
- **Envs.** TSP only. The ants ignore constraints, so other envs raise ConfigurationError.
- **Action format.** Tours come back as zoo actions `[c1..cN, 0]`.
- **Unused arguments.** `n_iterations` and `rho` are stored but unused, as upstream (no pheromone update).
- **Seeding.** The ant generator is seeded by `seed`, and `manual_seed()` re-seeds it.
- **Strategies.** `strategy` and `select_best` are ignored, because the ants always sample.
- **Training.** `REINFORCE(env, policy, baseline="mean")`, the upstream wrapper's "rollout" (= batch mean).

### GFACS (`nco_gfacs`, algorithm `"gfacs"`)

- **Paper.** "Ant Colony Sampling with GFlowNets for Combinatorial Optimization" (2024, arXiv:2403.07041). Upstream
  `core/gfacs`.
- **Policy.** `GFACSPolicy` is DeepACOPolicy plus a scalar learnable `logZ`. `return_all` defaults to False, so the
  contract output works with `evaluate_policy`.
- **Training.** `GFACS(env, policy, train_with_local_search=True, alpha_min=0.5, alpha_max=1, alpha_flat_epochs=5,
  beta_min=1, beta_max=1, beta_flat_epochs=5, max_epochs=None, **REINFORCE kwargs)`. It is a REINFORCE subclass
  with:
  - a training rollout that requests every ant;
  - a trajectory-balance loss, `mean((log p_F + logZ - log p_B - beta * A_guided)^2)`, plus a local-search term;
  - a guided advantage `(1-alpha) * A + alpha * A_ls`.
- **log p_B.** tsp: `log(1/(2N))`. cvrp: route-count formula. op and pctsp: `log(1/2)`.
- **Schedules.** They read `algo.epoch` and `max_epochs`. `fit()` sets `max_epochs`. Under NCOLightningModule
  `fit()` does not run, so pass `max_epochs=` explicitly or alpha and beta stay at their minimums.
- **Envs.** TSP only.
- `GFACS` and `log_pb_uniform` are also exported from `src.pipeline.nco`.

### GLOP (`nco_glop`)

- **Paper.** "GLOP: Learning Global Partition and Local Construction for Solving Large-scale Routing Problems in
  Real-time" (2023, arXiv:2312.08224). Upstream `core/glop` and the `subnets/modules` adapters.
- **Stage 1: partition.** A NAR-GNN partition policy (GLOPPolicy subclasses NARGNNPolicy) decodes `n_samples`
  solutions per instance (default 10) on the problem's env, using `multistart_sampling` in training and
  `multistart_greedy` otherwise.
- **Stage 2: local construction.** Each depot-delimited route is solved by `subprob_solver`: the greedy nearest
  neighbour, or any callable `coords -> order`. The result is written back in place by `TSPAdapter`/`VRPAdapter`
  (`src/models/nco/glop/adapters.py`).
- **Outputs.** `reward` is the env reward of the final actions, detached. `log_likelihood` is the partition's.
- **Envs.** tsp, cvrp.
- **Arguments.** `GLOPPolicy(env_name="cvrp", n_samples=10, temperature=1.0, embed_dim=64, subprob_solver="greedy",
  subprob_batch_size=2000, **NARGNN options)`.
- **Selection.** `select_best` picks the best sample after local construction. A non-multistart strategy with
  `num_starts=1` decodes one partition per instance.
- **Training.** `REINFORCE(env, policy, baseline="pomo", num_starts=policy.n_samples)` matches upstream's
  per-instance sample-mean baseline.
- **Repairs to upstream, which could not run.**
  - The encoder now defaults to NAR-GNN.
  - Adapters group customers by route instead of treating the action sequence as per-node labels.
  - Routes are written in place instead of from position 0.
  - Rows are kept in `b*S+s` order.

Tests: `tests/unit/nco/test_b4_nargnn.py`, `test_b4_deepaco.py`, `test_b4_gfacs.py`, `test_b4_glop.py`.

### Improvement models: DACT, N2S, NeuOpt (env `tsp_kopt`, trainer `ppo`)

All three refine a complete TSP tour (`td["solution"]`, `[B, N+1]`, depot first) for `max_steps` moves (default
`td["max_steps"]` or 10). They share `src/models/nco/improvement_moves.MoveImprovementPolicy`:

```python
out = policy(env.reset(instances), env, strategy="sampling", max_steps=10, num_starts=1)
out["reward"], out["log_likelihood"], out["solution"], out["actions"]   # actions: [B, T, k] moves ([B, S, T, k] multistart)
again = policy(td, env, actions=out["actions"])                         # replay: same tours, same log-likelihood
policy.manual_seed(0)                                                   # re-seeds the decoder's sampling generator
```

- **DACT**: "Learning to Iteratively Solve Routing Problems with Dual-Aspect Collaborative Transformer" (2021,
  arXiv:2110.02544). Registry name `nco_dact`. Constructor `DACTPolicy(embed_dim=128, num_layers=3, num_heads=8,
  env_name="tsp_kopt", tanh_clipping=6.0, seed=42)`. Dual-aspect encoder (node `h` and cyclic-positional `g`
  streams) and pair decoder. Moves `[B, 2]` are node ids applied by the env's 2-opt. Wrapper `DACT(env)` keeps
  upstream's batch-mean REINFORCE loss.
- **N2S**: "Efficient Neural Neighborhood Search for Pickup and Delivery Problems" (2022, arXiv:2204.11399).
  Registry name `nco_n2s`. Constructor `N2SPolicy(embed_dim=128, num_heads=8, k_neighbors=20, ...)`; the decoder
  has 4 heads by default. It treats the nodes as pickup/delivery requests, from an explicit `partner_ids` or the
  canonical pairing `u <-> u+(n-1)/2`, which needs an even `num_loc`. Moves `[B, 4]` = `[i+, i-, j, k]` (request
  removal plus reinsertion after anchors), with a removal history (`window_size=10`). The output also carries
  `partner_ids`.
- **NeuOpt**: "Learning to Search Feasible and Infeasible Regions of Routing Problems with Flexible Neural k-Opt"
  (2023, arXiv:2310.18264). Registry name `nco_neuopt`. Constructor `NeuOptPolicy(embed_dim=128, num_heads=8,
  num_layers=3, k_basis=2, ...)`. Recurrent dual-stream decoder; moves `[B, K]` are basis-move nodes (S-move,
  I-moves, E-move) executed by `execute_neuopt_basis_sequence`.
- Env `tsp_kopt` (`get_env("tsp_kopt", num_loc=..., seed=..., solution_seed=0)`):
  - Keeps customer-only `locs` plus `depot`.
  - Random seeded initial tour, or a given valid `solution`; `with_initial_solutions(td, generator)` attaches tours
    from a chosen generator (used by evaluation for reproducible start tours).
  - Reward is -closed tour length.
  - `check_solution` / `evaluate` take final tours `[B, N+1]` or 2-opt moves `[B, T, 2]`.
  - `done` is set once `i >= max_steps` when the instance carries `max_steps`.
- Training: `get_algorithm("ppo", env=env, policy=policy, ...)`; evaluation: `PPO.validate(data, max_steps=...)` or
  `evaluate_improvement_policy(..., solution_seed=0)`.
- The learning check covers DACT only; N2S and NeuOpt are tested for running, exact replay and parameter updates.
- Tests: `tests/unit/nco/test_b5_{tsp_kopt,dact,n2s,neuopt,ppo}.py` (helpers in `b5_helpers.py`), including a DACT
  PPO learning check against brute-force 2-opt baselines.

### Test-time search: Active Search and EAS (`src/models/nco/transductive/`)

Active Search ("Neural Combinatorial Optimization with Reinforcement Learning", 2016, arXiv:1611.09940) and
Efficient Active Search ("Efficient Active Search for Combinatorial Optimization Problems", 2022,
arXiv:2106.05126), adapted from WSmart-Route `logic/src/models/common/transductive`. A wrapper fine-tunes a trained
policy on the instances it solves, then restores the weights.

```python
from src.models.nco.transductive import ActiveSearch, EAS, EASEmb, EASLay
out = EASEmb(policy, n_search_steps=20, optimizer_kwargs={"lr": 1e-4})(env.reset(instances), env)
out["reward"], out["actions"], out["search_history"]   # best per instance; per-step mean/best reward and loss
```

- Each step samples one solution per instance and takes an Adam step on `-mean((R - mean(R)) * log p)`. The
  best-so-far solution is kept, padded with the depot. The weights are restored afterwards, also when the search
  fails.
- Registry names and the parameters each one optimises:
  - `nco_active_search`: every parameter (default 10 steps).
  - `nco_eas`: parameters whose name contains one of `search_param_names` (default `init_embedding`, `init_proj`;
    20 steps). If nothing matches, it falls back to every parameter with a warning.
  - `nco_eas_emb`: `init_embedding`.
  - `nco_eas_lay`: `init_proj` and `layers.2`. This is a plain substring match, as upstream, so it also selects each
    layer's `sub_layers.2`.
- Tests: `tests/unit/nco/test_b6_transductive.py`.

### More trainers (`src/pipeline/nco/`)

All are `REINFORCE` subclasses, built with `get_algorithm(name, env=..., policy=..., **kwargs)` and adapted from
WSmart-Route `logic/src/pipeline/learning/core`. The classes are also exported from `src.pipeline.nco`.

| name | what | key arguments (upstream defaults) |
| --- | --- | --- |
| `a2c` | Advantage actor-critic ("Asynchronous Methods for Deep Reinforcement Learning", 2016, arXiv:1602.01783). `loss = -mean(A log p) + 0.5 MSE(V, R) - 0.01 H`, normalised `A = R - V(s_0)`. Separate actor and critic optimizers; no gradient clipping by default, as upstream. | `actor_lr=1e-4`, `critic_lr=1e-3`, `entropy_coef=0.01`, `value_loss_coef=0.5`, `normalize_advantage=True`, `max_grad_norm=0`, `critic` / `critic_kwargs` |
| `dr_grpo` | "Understanding R1-Zero-Like Training: A Critical Perspective" (2025, arXiv:2503.20783). Advantage `R - mean(R)`, unnormalised ratio. | PPO step arguments below |
| `gspo` | "Group Sequence Policy Optimization" (2025, arXiv:2507.18071). Ratio `exp((log p - log p_old) / L)`, with `L` = actions != 0 (on TSP the node-0 visit is not counted, as upstream). | `use_sequence_normalization=True` |
| `sapo` | "Soft Adaptive Policy Optimization" (2025, arXiv:2511.20347). Soft gate `(4/tau) sigmoid(tau (r - 1))`. | `tau_pos=0.1`, `tau_neg=1.0` |
| `gdpo` | Per-objective batch z-scores, optional gate (a wrong-shape gate raises), weighted sum. | `gdpo_objective_keys`, `gdpo_objective_weights`, `gdpo_conditional_key`, `gdpo_renormalize=True` |
| `imitation` | Behaviour cloning of an expert (teacher-forced NLL). | `expert_policy(td, env) -> {"actions", "reward"}`, `loss_fn` in `nll`, `weighted_nll`, `kl`, `reverse_kl`, `js` |
| `adaptive_imitation` | `loss = REINFORCE + w_t * IL`, with an annealed, re-heated `w_t`. | `il_weight=1.0`, `il_decay=0.95`, `patience=5`, `threshold=0.05`, `loss_fn="weighted_nll"` |

- PPO step (`ClippedSurrogateTrainer`, unregistered; the same step as upstream PPO, separate from the registered
  `ppo` of the improvement models):
  1. Sample once per batch.
  2. Run `ppo_epochs=10` passes over shuffled mini-batches (`mini_batch_size=0.25`).
  3. Loss: `actor + 0.5 MSE - entropy_weight H`, with `eps_clip=0.2`.
  4. One Adam optimizer, clipped jointly at `max_grad_norm=0.5`.
- The Lightning wrapper does not support `a2c` or the clipped-surrogate trainers; use `fit`.
- Losses: `src/pipeline/nco/losses` (`IMITATION_LOSSES`). KL, reverse KL and JS are applied to the per-instance
  `[B]` log-likelihood, so they sum over the batch (as upstream).
- Reward shaping (`pbrs.py`, "Policy Invariance Under Reward Transformations", ICML 1999):
  `PBRSShaper(gamma, env_name, shaping_weight)` computes `F = gamma * Phi(s_final) - Phi(s_0)`.
  - Potentials: `op` and `pctsp`.
  - Usage: `class Shaped(PBRSMixin, REINFORCE)`, then `algo.enable_pbrs(shaper)`. Shaping applies in training only,
    and only in trainers whose `train_step` calls `self.rollout` (not the clipped-surrogate trainers).
- Tests: `tests/unit/nco/test_b6_trainers.py`, `test_b6_imitation.py`, `test_b6_pbrs.py`.

### Meta-learning: hypernetwork, weight-adjustment RNN, HRL manager, weight strategies

Adapted from WSmart-Route `logic/src/models/meta` and `logic/src/pipeline/learning/meta`. Upstream cites no paper
for these modules.

**Models (`register_model` names)**

- `nco_hypernetwork`: `HyperNetwork(input_dim, output_dim, period=365, embed_dim=16, hidden_dim=64,
  normalization="layer", activation="relu", learn_affine=True, bias=True)`.
  - Input: metrics `[B, input_dim]` and a time index `[B]` (wrapped modulo `period`).
  - Output: positive weights `[B, output_dim]` (Softplus).
- `HyperNetworkOptimizer(cost_weight_keys, constraint_value, device="cpu", lr=1e-4, buffer_size=100, period=365,
  hidden_dim=64, seed=None)`:
  - Keeps a replay buffer of (metrics, time index, weights, performance). Lower performance is better.
  - `train(epochs)` needs at least 10 entries. It samples mini-batches of at most 16 and minimises the MSE to the
    best entry's weights, weighted by `1 - normalised performance`.
  - `get_weights(costs, time_index, defaults)` normalises to `constraint_value` once the buffer holds at least 5
    entries.
  - The metric vector (`metric_vector`) is `[efficiency, violations, collected, length, lost, progress]`.
- `nco_weight_adjustment_rnn`: `WeightAdjustmentRNN(input_size, hidden_size, output_size, num_layers=1)`.
  - An LSTM over `[weights, metrics]` sequences, followed by a Linear-ReLU-Linear on the last step.
  - Returns `(adjustments [B, output_size], (h, c))`.
- `nco_hrl_manager`: `RequiredManager(input_dim_static=2, input_dim_dynamic=10, global_input_dim=2,
  critical_threshold=0.9, batch_size=1024, hidden_dim=128, embed_dim=None, feed_forward_hidden=None,
  lstm_hidden=64, num_layers_gat=3, n_heads=8, dropout=0.1, device="cpu", shared_encoder=None,
  temporal_encoder_cls=None, spatial_encoder_cls=None, temporal_encoder_type="lstm", norm_config=None,
  activation_config=None)`.
  - `TemporalEncoder` (LSTM or GRU) encodes the per-node history; the result is fused with the coordinates and
    passed through a `MultiHeadAttentionEncoder`.
  - `RequiredHead` outputs `[B, N, 2]` logits for [optional, required].
  - `GateHead` outputs `[B, 2]` logits for [skip, dispatch], from mean+max pooling plus the global features.
  - `CriticHead` outputs `[B, 1]`.
  - `select_action(..., generator=)` samples the actions and stores the PPO memory.
  - `get_required_mask` never marks the depot.

**Env**

`op_required` (`RequiredOPEnv`) is OP plus an optional bool key `required`, shaped `[B, N+1]` or `[B, N]`.

- While a required customer is still feasible, the depot is masked (upstream rule `pending = required & mask`).
- `check_solution` replays the tour through this mask, so it rejects a depot return while a reachable required node
  was pending. `_check_solution` additionally rejects a tour that leaves out a required node still reachable after
  the closed tour.
- Write `required` after `reset`, then call `env.reset(state)` again.
- Without `required` the env is exactly OP. The OP embeddings are also registered as `op_required`.

**Strategies (`get_meta_strategy(name, **kw)`)**

Every strategy has `propose_weights(context)`, `feedback(reward, metrics, time_index, step)` and
`get_current_weights()`.

| name | class | idea |
| --- | --- | --- |
| `rnn`, `rwa` | `RewardWeightOptimizer` | WeightAdjustmentRNN over the last `history_length` (weights, metrics, reward) |
| `bandit` | `WeightContextualBandit` | arms = initial weights + seeded uniform draws from `weight_ranges`; UCB / Thompson / epsilon-greedy per context |
| `tdl` | `CostWeightManager` | tabular TD(0) over discretised weights |
| `hypernet` | `HyperNetworkStrategy` | HyperNetworkOptimizer; performance = -reward |
| `morl` | `MORLWeightOptimizer` | Pareto front over (efficiency max, violation_rate min); random multiplicative exploration; `update_performance_history(metrics, reward)` alias of `feedback` |

**Algorithms (`get_algorithm(name, ...)`)**

- `"hrl"`: `HRLTrainer(manager, worker, env, lr=1e-4, gamma=0.99, clip_eps=0.2, ppo_epochs=4, lambda_mask_aux=0.0,
  entropy_coef=0.1, max_grad_norm=1.0, node_value_key="prize", history_key="history", history_length=10,
  credit_threshold=0.9, credit_bonus=0.5, aux_pos_weight=50.0, seed=0)`. Each `train_step(batch)`:
  1. The manager samples the gate and required actions.
  2. The frozen worker routes the dispatched instances on `op_required`. Skipped instances get reward 0.
  3. `ppo_epochs` clipped-PPO updates run with: the joint log-prob, `0.5 * value MSE`, an entropy bonus, optional
     aux BCE, the per-instance HICRA credit weight, and grad clipping at 1.
  - The fallback history is the node quantity repeated `history_length` times, and the global features are
    `[mean, max]` of it.
  - `credit_threshold` is in the history's units. With OP uniform prizes in [0, 1), about 10 % of customers exceed
    0.9. With CVRP demands (divided by capacity) the credit is constant 1.
- `"meta_rl"`: `MetaRLTrainer(agent, strategy="rnn", meta_lr=1e-3, history_length=10, hidden_size=64,
  initial_weights={"collection": 10, "cost": 1}, weight_attributes={"collection": "revenue", "cost":
  "cost_weight"}, context_fn=None, **strategy_kwargs)`. Each step:
  1. Runs one inner step of `agent`.
  2. Calls `feedback(reward, {collection, cost, collected, length}, time_index=step, step=step)`.
  3. Calls `propose_weights(context_fn(step, metrics))`. The default `default_context` returns
     `{"phase": "train"}`, a context-free bandit.
  4. Writes the weights onto the env attributes that exist.
  - `validate` and `test` delegate to the agent; `test` falls back to `validate`.
  - Of the shipped envs, only the base RoutingEnv profit objective reads `revenue` / `cost_weight`, so on tsp, cvrp,
    op and pctsp the weights do not change the reward.
  - The default `rnn` strategy has a zero meta-gradient (faithful to upstream; pinned by a test).

**Vocabulary (upstream -> here)**

- mandatory -> required (`MandatoryManager` -> `RequiredManager`, `PackingHead` -> `RequiredHead`)
- day / n_days -> time_index / period
- overflows/kg/km/kg_lost -> violations/collected/length/lost
- w_waste/w_overflows -> w_collected/w_violations
- waste_efficiency/overflow_rate -> efficiency/violation_rate
- HRL keys: waste -> node_value_key, waste_history -> history_key

**Differences from upstream**

- HyperNetwork: upstream passed `learn_affine` positionally into `eps_alpha`, so its layer norms ran with eps=1.0.
  The port passes it by keyword (eps 1e-5).
- `metric_vector`: a missing `violations` or `lost` reads as 0, and a missing `collected` or `length` as 1.0.
  Upstream raised KeyError on missing overflows/kg/km.
- RewardWeightOptimizer has a zero meta-gradient: the history is capped, so each meta batch is one sequence. This is
  kept and pinned by a test. A metrics mapping is read as `[metrics[w] for w in weight_names] + [reward]`.
- MetaRL:
  - Upstream called `propose_weights()` with no context, so the bandit never left arm 0. Every proposal now gets
    `context_fn(step, metrics)`.
  - `feedback` now receives `time_index` and `step` (the outer-step count), which becomes HyperNetworkStrategy's
    time index.
  - The strategy receives a mapping, not a list.
  - There is no `agent.last_out`; the trainer records the rollout itself.
- HRL:
  - The worker state is reset again after `required` is written, so the step-0 mask honours it.
  - The worker runs under `no_grad`.
- The Lightning modules became plain-torch trainers, and errors raise ConfigurationError.
- Seeding: MORL uses a seeded numpy Generator; manager sampling takes a generator; HyperNetworkOptimizer seeds in a
  forked RNG.
- Not ported: `hrl_irp.py` and the waste-specific shims.

**Tests**

`tests/unit/nco/test_b7_hrl_manager.py`, `test_b7_hypernet.py`, `test_b7_weight_adjustment_rnn.py`,
`test_b7_meta_strategies.py`. They include a PPO learning-direction test for both signs, a hand-computed PPO
actor/value loss check, bandit arm-spread and best-arm convergence tests with a stub agent whose reward reads the
weight, and an op_required mid-route depot-return rejection test.

### Graph encoders and component factories

Encoders under `src/models/nco/subnets/encoders/`, adapted from WSmart-Route
`logic/src/models/subnets/encoders/{gat,gac,gcn,ggac,mlp,tgc}`, plain torch:

| factory name | class | layers | graph input |
| --- | --- | --- | --- |
| `gat` / `attention` | `GraphAttentionEncoder` | transformer encoder layers over the complete graph ("Attention, Learn to Solve Routing Problems!", 2019, arXiv:1803.08475) | none (`edges` ignored) |
| `gac` | `GraphAttConvEncoder` | complete-graph attention, then a graph convolution sublayer per layer | `encoder(x, edges=adj)` |
| `tgc` | `TransGraphConvEncoder` | `n_layers` attention layers, then `n_sublayers` graph convolution layers (`n_sublayers=None` means none) | `encoder(x, adj)`; attention is masked with `~adj` |
| `ggac` | `GatedGraphAttConvEncoder` | attention + gated graph convolution with edge features initialised from distances + FF ("Benchmarking Graph Neural Networks", 2020, arXiv:2003.00982) | `encoder(x, mask=~adj, dist=D)` |
| `gcn` | `GraphConvolutionEncoder` | stacked residual gated graph convolutions ("An Efficient Graph Convolutional Network Technique for the Travelling Salesman Problem", 2019, arXiv:1906.01227) | `encoder(x, adj)`; `adj` dense `[B,N,N]` or an integer edge list `[B,2,E]` |
| `mlp` | `MLPEncoder` | node-wise residual MLP layers | none |

- **Adjacency convention:** a bool tensor, True = edge `i -> j` at `adj[..., i, j]`. Layers that take a "blocked"
  mask (attention, gated graph convolution) receive `~adj`.
- **GCN edge lists:** an integer `[B, 2, E]` tensor is an edge list; bool and float tensors are always dense. For a
  two-node graph pass a bool adjacency.
- `encoders/graph_inputs.py` (torch port of upstream `get_adj_knn` / `adj_to_idx`):
  - `knn_adjacency(locs, k_neighbors, add_depot=True)`: each customer is linked to its k nearest customers; with
    `add_depot` node 0 is linked to and from every node; there are no self loops. A float k is a fraction of the
    customers; `None` gives the complete graph.
  - `full_adjacency`, `adjacency_to_edge_index`, `edge_index_to_adjacency`.
- **Width:** GCN and MLP take their width from `feed_forward_hidden`, which must equal the init-embedding dimension
  (the adapter raises `ConfigurationError` otherwise).
- **`max` aggregation (GAC/TGC):** the dense `max` convolution needs one adjacency shared by the batch.
  Per-instance graphs raise `ConfigurationError`; use `sum` or `mean` for those.

Factories under `src/models/nco/subnets/factories/` (adapted from upstream `factories/`):

```python
from src.models.nco.subnets.factories import GraphEncoderAdapter, create_encoder, get_component_factory
enc = create_encoder("tgc", n_heads=8, embed_dim=128, n_layers=2, n_sublayers=1)
adapter = GraphEncoderAdapter("cvrp", "ggac", embed_dim=128, k_neighbors=10, n_heads=8, n_layers=3)
policy = AutoregressivePolicy(adapter, my_decoder, env_name="cvrp", embed_dim=128)
```

- **Factory names:** `attention`, `gat`, `gac`, `gcn`, `ggac`, `mlp`, `tgc`, `moe`, `mdam`, `nar`
  (`COMPONENT_FACTORY_REGISTRY`; add more with `register_component_factory`).
- **Lazy factories:** `moe`, `mdam` and `nar` import their encoder by `"module:attr"` on first use:
  `subnets.encoders.moe:MoEGraphAttentionEncoder`, `mdam:MDAMGraphAttentionEncoder`, `nargnn:NARGNNEncoder`. A
  missing package raises `ConfigurationError`; override the target with `encoder_target=`. All three resolve in the
  integrated zoo.
- **Decoders by name:** `create_decoder_by_type(name)` / `factory.create_decoder(name)` resolve `DECODER_TARGETS`
  lazily (`attention`/`glimpse`, `pointer`, `mdam`, `polynet`, `aco`). The upstream names `deep`, `gat` and
  `graph_attention` have no zoo class yet; they raise `ConfigurationError` until a class is registered with
  `register_decoder_target(name, cls_or_target)`.
- **Keyword handling (`build_component`):**
  - `norm_config` / `activation_config` are expanded into the individual arguments of GAC/GGAC/TGC/GCN/MLP.
  - `n_heads` / `n_layers` become `num_heads` / `num_layers` for classes that use those names (MDAM).
  - Only the attention model's generic keywords (`GENERIC_KEYWORDS`) are dropped when a class cannot take them.
  - Any other keyword a class does not name raises `ConfigurationError`, or warns when the class has a `**kwargs`
    sink. So a typo such as `n_sublayer=5` is never silently ignored.
  - The generic `aggregation` is NOT mapped (as upstream). A value that differs from an encoder's `agg` (TGC, GGAC,
    GCN) or `aggregate` (GAC) default warns and names the argument to set.
- **`GraphEncoderAdapter`:** an `AutoregressiveEncoder` that combines:
  - the problem's init embedding;
  - `td["edges"]` if present, otherwise the kNN graph of `td["locs"]`. Node 0 is a depot hub when `add_depot` is
    True; the default None means "when the state has `depot`", which is true for all zoo routing problems, TSP
    included, since TSP prepends a depot;
  - the per-encoder call in the table above.

`modules/flash_attention.py`: `MultiHeadFlashAttention(n_heads, input_dim, embed_dim)` runs on
`torch.nn.functional.scaled_dot_product_attention` (mask True = blocked). Set `store_attn_weights=True` to use a
manual path that also stores the weights.

**Differences from upstream** (details are in each module's docstring):

- GCN: dense and sparse edges both mean "edge present". Upstream used dense input as the masked-edge tensor and
  masked the listed edges of sparse input. An edge list is also recognised by its integer dtype, not by shape alone.
- TGC: the attention layers get `~adj`. Upstream passed the float adjacency as a boolean mask, which fails.
- GAT: layers accept and ignore `edges=`. Upstream raised `TypeError`.
- GGAC and GCN outputs differ numerically from upstream at default settings (up to about 0.02 and 0.16). The cause
  is the foundation `GatedGraphConvolution`, which fixes upstream passing `learn_affine` as the normalization eps
  (upstream effectively ran with eps = 1.0). With the same eps, the outputs match upstream exactly.
- Unknown decoders, unregistered decoder names, missing lazy targets, unknown keywords and wrong head counts raise
  `ConfigurationError`.

Tests: `tests/unit/nco/test_b8_graph_encoders.py` and `tests/unit/nco/test_b8_factories.py`.
