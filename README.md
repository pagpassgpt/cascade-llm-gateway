# Cascade

**The LLM gateway that fails over before your product notices.**

Cascade is a production-oriented, OpenAI-compatible proxy that every model call can go through. It adds the infrastructure AI teams usually have to rebuild: per-team budgets, distributed rate limits, automatic provider failover, circuit breakers, hedged requests, exact and semantic caching, online bandit routing, reversible PII vaulting, shadow traffic, request coalescing, guardrails, and first-class observability.

```mermaid
flowchart LR
    Client["OpenAI SDK / curl"] --> GW["Cascade Gateway"]
    GW --> Auth["Virtual keys"]
    GW --> RL["Redis token bucket<br/>RPM + TPM"]
    GW --> Budgets["Budget reserve / reconcile"]
    GW --> Cache["Exact + semantic cache"]
    GW --> Guard["PII vault + injection guardrails"]
    GW --> Router["Bandit / priority routing + hedging"]
    Router --> CB["Circuit breakers"]
    CB --> P1["OpenAI"]
    CB --> P2["Anthropic"]
    CB --> P3["Gemini"]
    CB --> P4["OpenAI-compat / mock"]
    GW --> Metrics["Prometheus /metrics"]
    GW --> Traces["OpenTelemetry OTLP"]
    Metrics --> Grafana["Grafana dashboards"]
```

## Why this project stands out

Most demo gateways stop at “forward the request.” Cascade implements the control plane that production-oriented AI platforms actually run:

- One OpenAI-compatible surface for chat, streaming SSE, tool calling, embeddings, and models
- Priority, latency-weighted, cost-aware, and online bandit fallback chains with model aliases such as `smart-default` and `bandit-adaptive`
- Semantic vector cache, distributed singleflight coalescing, mid-stream SSE continuation, and shadow-traffic divergence scoring
- Adaptive circuit breakers that distinguish retryable `429`/`5xx`/timeouts from non-retryable client errors
- Speculative hedging when the primary misses its TTFT budget
- Atomic Redis Lua token buckets for RPM and TPM, with an in-memory adapter for local dev and tests
- Pre-flight budget reservation and post-flight reconciliation for streaming and non-streaming calls
- Built-in mock/chaos providers so the whole system runs without paid API keys

## Feature highlights

| Area | What you get |
| --- | --- |
| Proxy | `/v1/chat/completions`, `/v1/embeddings`, `/v1/models`, `/v1/feedback`, `/health`, `/ready`, `/metrics` |
| Providers | OpenAI, Anthropic Messages, Gemini, Groq/vLLM/Ollama-style OpenAI-compat, realistic mock |
| Resilience | Failover chains, circuit breakers, hedging, mid-stream SSE recovery, chaos injection |
| Routing | Priority, latency, cost, and discounted Thompson / UCB1 bandit selection |
| Cache | Team-scoped exact-match cache plus namespaced semantic cache with a slot-invariance guard |
| Tenancy | Teams, hashed virtual keys, model allowlists, RPM/TPM, soft/hard USD budgets |
| Safety | PII redaction or reversible vaulting, injection heuristics, prompt-size limits, max-token caps |
| Evaluation | Shadow targets, sampling, and online divergence scores |
| Observability | OpenTelemetry spans, Prometheus metrics, pre-provisioned Grafana dashboards |
| Control plane | Admin API plus a built-in UI at `/ui` |

## Quickstart (local, no Docker, no API keys)

```bash
python3 -m pip install -e ".[dev]"
make run
```

The gateway listens on `http://127.0.0.1:8080`.

Demo credentials:

- Virtual key: `ck_demo_7f3a9c2e1b8d4f6a`
- Admin token: `cascade-admin-dev-token`

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer ck_demo_7f3a9c2e1b8d4f6a" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "smart-default",
    "messages": [{"role": "user", "content": "Explain fallback routing"}],
    "temperature": 0
  }'
```

OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="ck_demo_7f3a9c2e1b8d4f6a",
)
print(client.chat.completions.create(
    model="smart-default",
    messages=[{"role": "user", "content": "hello from cascade"}],
).choices[0].message.content)
```

Control plane UI: [http://127.0.0.1:8080/ui](http://127.0.0.1:8080/ui)

![Cascade control plane](docs/assets/control-plane.svg)

## Docker Compose

Brings up the gateway, Redis, Prometheus, Grafana, and the OpenTelemetry Collector with zero-config dashboards.

```bash
docker compose up --build
```

| Service | URL |
| --- | --- |
| Gateway | http://localhost:8080 |
| Control plane | http://localhost:8080/ui |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (`admin` / `cascade`) |
| OTLP HTTP | http://localhost:4318 |

## Live chaos failover walkthrough

1. Open `/ui` and click **Send demo completion**. The primary mock provider answers.
2. Inject `503` on `mock-primary`.
3. Send the demo completion again. Cascade fails over to `mock-secondary` and records the hop in `X-Cascade-Provider` and `X-Cascade-Failovers`.
4. Click **Mid-stream recovery drill** to drop the primary after two tokens and watch Cascade continue the same SSE response from the fallback provider.
5. Clear chaos and reset circuits. The control plane also shows bandit arm posteriors, semantic-cache hits, and shadow comparisons.

```bash
curl -X POST http://127.0.0.1:8080/admin/chaos \
  -H "Authorization: Bearer cascade-admin-dev-token" \
  -H "Content-Type: application/json" \
  -d '{"provider":"mock-primary","enabled":true,"force_status":503}'
```

## Configuration

- `config/cascade.yaml` — providers, routes, teams, guardrails, circuit breakers
- `config/pricing.yaml` — versioned USD prices per million tokens
- Environment variables use the `CASCADE_` prefix (`CASCADE_STORE=memory|redis`, `CASCADE_REDIS_URL`, `CASCADE_ADMIN_TOKEN`)

Real providers activate automatically when their API key env vars are set: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`. Without keys, those adapters fall back to the mock provider so demos still work.

## Observability

Prometheus scrapes `/metrics`. Useful series:

- `cascade_request_duration_seconds`, `cascade_ttft_seconds`, `cascade_tpot_seconds`
- `cascade_failovers_total`, `cascade_circuit_state`
- `cascade_rate_limit_rejections_total`, `cascade_budget_rejections_total`
- `cascade_cache_hits_total`, `cascade_cache_savings_usd_total`
- `cascade_semantic_cache_hits_total`, `cascade_semantic_cache_similarity`, `cascade_semantic_cache_guard_rejections_total`
- `cascade_bandit_arm_mean`, `cascade_bandit_arm_quality`, `cascade_bandit_regret`
- `cascade_midstream_recoveries_total`, `cascade_singleflight_coalesced_total`
- `cascade_shadow_similarity`, `cascade_context_compactions_total`
- `cascade_team_spend_usd`, `cascade_team_budget_utilization`

Admin inspection endpoints: `/admin/bandit`, `/admin/semantic`, `/admin/shadow/stats`. Delayed quality labels go to `/v1/feedback`.

Grafana dashboards live in `deploy/grafana/dashboards/`:

1. Gateway Overview
2. Failover and Reliability
3. Team Cost and Token Analytics
4. AI Systems (bandit posteriors, semantic cache, shadow divergence, recoveries)

Set `CASCADE_TRACING_ENABLED=true` and `CASCADE_OTEL_ENDPOINT` to export traces.

## Testing and benchmarks

```bash
make lint
make typecheck
make coverage
make bench
make eval
```

The proxy overhead, failover, cache, and singleflight numbers below are **in-process mock-provider benchmarks**. They measure gateway overhead, not live OpenAI/Anthropic/Gemini latency. The 1,000-prompt routing table is a **calibrated multi-tier simulation**; `--live` replays the same harness against real providers or Ollama when those backends are configured. See [EVALUATION.md](EVALUATION.md).

Measured on this repository’s verification run (Python 3.12, in-memory store, mock providers, ASGI transport):

| Check | Result |
| --- | --- |
| Collected pytest cases | **4,712** |
| Hypothesis examples | **766** (6 properties × 80, 4 AI properties × 60, plus 46 slot-guard examples) |
| Result | **4,712 passed, 0 failed** |
| Coverage | **91.13%** |
| Ruff | clean |
| Mypy | clean (`pip install -e ".[dev]"` environment, 0 errors) |
| Proxy overhead p50 / p95 / p99 | **1.26 ms / 1.61 ms / 2.21 ms** |
| Throughput | **739 RPS** at concurrency 20 |
| Failover recovery p50 / p95 / p99 | **1.52 ms / 1.98 ms / 2.07 ms** |
| Semantic cache hit rate / p50 | **100% / 1.36 ms** |
| Singleflight herd | **23 of 24** callers coalesced in **50 ms** |
| Bandit route p50 / p95 | **1.71 ms / 6.15 ms** over **40** pulls |

The suite includes unit tests, Redis Lua integration tests, provider translation tests, Hypothesis properties, parametrized invariant matrices, chaos/concurrency drills, a reproducible mock-provider benchmark, and the routing evaluation harness.

## Routing evaluation (1,000 prompts, calibrated simulation)

![Routing strategy comparison](docs/assets/routing-evaluation.png)

| Strategy | Accuracy | Total Cost | P95 Latency | Success Rate | Cost Savings vs Frontier |
| --- | ---: | ---: | ---: | ---: | ---: |
| most_capable | 93.3% | $12.0000 | 962.4 ms | 100.0% | 0.0% |
| cheapest | 73.6% | $0.4000 | 219.1 ms | 100.0% | 96.7% |
| random | 83.7% | $4.9121 | 970.1 ms | 100.0% | 59.1% |
| cost_aware | 87.0% | $4.1456 | 979.9 ms | 100.0% | 65.5% |
| thompson_sampling | 80.1% | $2.7664 | 856.1 ms | 100.0% | 76.9% |
| ucb1 | 81.6% | $5.1537 | 905.6 ms | 100.0% | 57.1% |

These figures come from `scripts/evaluate_routing.py` with seed 42 and a mid-run `balanced` tier shock. They are simulator results, not live-provider SLOs.

## Repository layout

```
src/cascade/               gateway, providers, routing, budgets, rate limits
config/                    runtime routes and pricing
deploy/                    Prometheus, Grafana, OTel Collector
docs/assets/               control-plane visual and evaluation charts
tests/                     unit, integration, matrix, property, chaos
scripts/benchmark.py       in-process mock overhead and failover benchmark
scripts/evaluate_routing.py  1,000-prompt routing evaluation, with optional --live
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the request pipeline, invariants, and design trade-offs, [EVALUATION.md](EVALUATION.md) for the routing harness, and [CONTRIBUTING.md](CONTRIBUTING.md) for development workflow.

## License

MIT
