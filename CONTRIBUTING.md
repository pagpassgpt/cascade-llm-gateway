# Contributing

## Setup

```bash
python3 -m pip install -e ".[dev]"
```

Redis is optional for day-to-day work. The default local store is in-memory. Redis integration tests run when `redis://localhost:6379/0` is reachable.

## Workflow

1. Create a branch.
2. Keep changes typed and covered.
3. Run the full local gate before opening a pull request:

```bash
make lint
make typecheck
make coverage
```

## Design rules

- Preserve OpenAI-compatible request and error shapes.
- Keep rate-limit and budget mutations atomic.
- Classify upstream errors before deciding to fail over.
- Do not log raw virtual keys.
- Prefer deterministic mock behavior in tests; do not require paid API keys.

## Tests

The suite is intentionally large. Parametrized matrices and Hypothesis properties exist to lock accounting and resilience invariants, not just happy-path HTTP.

```bash
pytest -o addopts= --hypothesis-show-statistics
python scripts/benchmark.py
PYTHONPATH=src python scripts/evaluate_routing.py --prompts 1000 --seed 42
```
