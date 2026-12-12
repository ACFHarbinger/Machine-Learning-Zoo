# Tests

Tests live under `tests/` and follow the source layout.

## Layout

| Path | What it covers |
| :--- | :--- |
| `tests/unit/` | Fast, headless unit tests (default CI). |
| `tests/unit/models/` | Architectures, factories, and CPU smoke tests. |
| `tests/gpu/` | CUDA-only tests, auto-skipped when no GPU is present. |
| `tests/integration/` | Multi-component flows. |
| `tests/properties/` | Hypothesis property tests. |
| `tests/fixtures/` | Shared pytest fixtures (loaded via `conftest.py`). |

## Running

```bash
# Full suite (CI equivalent)
uv run pytest

# Fast CPU only
CUDA_VISIBLE_DEVICES= pytest -m "not slow and not gpu"

# One family
pytest tests/unit/models/test_cpu_smoke.py -q
```

Markers: `slow`, `gpu`, `integration` (see `pyproject.toml`). Unmarked tests must stay headless and tiny.

## Writing a test for a new module

1. Mirror the source path (`src/models/foo.py` → `tests/unit/models/test_foo.py`).
2. Use existing fixtures from `tests/fixtures/` instead of loading weights or hitting the network.
3. For a new model, add a CPU smoke test: one forward and one backward pass on a tiny tensor.
4. Register new components through the factory/registry; assert lookup by name.
5. Every bug fix ships a regression test.

See [`docs/TESTING.md`](../docs/TESTING.md) and [`git/CONTRIBUTING.md`](../git/CONTRIBUTING.md).
