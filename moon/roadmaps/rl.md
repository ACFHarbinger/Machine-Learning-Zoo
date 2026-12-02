# Roadmap — RL Environments & Policies

Gymnasium environments, action policies, and training pipelines. Implementation in
[`src/envs/`](../../src/envs/), [`src/policies/`](../../src/policies/), and
[`src/pipeline/`](../../src/pipeline/).

## §1 — Environments

- [ ] Document the `envs/base.py` + `factory.py` contract; wrappers (`env_wrapper`, `vectorized_env`,
      `multi_agent`) each get a usage docstring.
- [ ] `trading_env.py` config surface documented (observation/action spaces, reward terms).

## §2 — Policies

- [ ] Unify the policy hierarchy (`neural`, `regular`, `threshold`, `black_scholes`) under
      `policies/base.py` + `factory.py`; document when to use each.
- [ ] Analytical baselines (Black-Scholes, threshold) covered by deterministic unit tests.

## §3 — Training pipeline

- [ ] Document `pipeline/base.py`, callbacks, distributed/accelerated training, active/continual
      learning, and backtesting entry points.
- [ ] Reproducibility: seed handling + deterministic-mode toggle documented.

## §4 — Integration

- [ ] Keep the Gymnasium interface stable for the Rust simulation core (nglab consumes it).

## §5 — Neural combinatorial optimisation (`src/envs/routing`, `src/models/nco`, `src/pipeline/nco`)

Landed (see [`docs/nco.md`](../../docs/nco.md) and the CHANGELOG): routing envs (tsp, cvrp, op, pctsp, pdp,
spctsp, atsp, tsp_kopt, op_required), the policy contract and decoding strategies, 25 NCO models and 18 training
algorithms. Open follow-ups:

- [ ] Port the deep graph attention decoder (`DeepGATDecoder`) and the attention model's `DeepDecoderPolicy`;
      register it for the factory names `deep` / `gat` / `graph_attention`.
- [ ] Finish the hybrid two-stage policy: the HGS / ALNS / neural-ACO initial solvers, the remaining 19
      operators and the removed-node buffer (it is a reduced, TSP-only port today).
- [ ] pdp: padding a finished episode with the depot grows `tour_length` (reward unaffected); make it a no-op and
      add pdp to `tests/unit/nco/test_envs.py`.
- [ ] Learning tests for N2S, NeuOpt, MatNet, MDAM and PolyNet (only smoke-tested today); GPU paths untested.
- [ ] Hydra config groups for the NCO envs, models and algorithms.
