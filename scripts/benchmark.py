#!/usr/bin/env python3
"""Reproducible gateway overhead and failover benchmark against mock providers."""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from typing import Any

from httpx import ASGITransport, AsyncClient

from cascade.app import create_app
from cascade.settings import (
    GatewayFileConfig,
    ProviderConfig,
    RouteConfig,
    RouteTarget,
    Settings,
    TeamSeed,
)
from cascade.store.memory import MemoryStore

DEMO_KEY = "ck_demo_7f3a9c2e1b8d4f6a"


def bench_config() -> GatewayFileConfig:
    return GatewayFileConfig(
        providers=[
            ProviderConfig(name="mock-primary", kind="mock", latency_ms=0, ttft_ms=0, tokens_per_second=50_000),
            ProviderConfig(name="mock-secondary", kind="mock", latency_ms=0, ttft_ms=0, tokens_per_second=50_000),
        ],
        routes=[
            RouteConfig(
                alias="cascade-mock",
                strategy="priority",
                cache_enabled=True,
                semantic_cache_enabled=True,
                targets=[
                    RouteTarget(provider="mock-primary", model="cascade-mock"),
                    RouteTarget(provider="mock-secondary", model="cascade-mock"),
                ],
            ),
            RouteConfig(
                alias="bandit-adaptive",
                strategy="bandit",
                bandit_epsilon=0.0,
                cache_enabled=False,
                targets=[
                    RouteTarget(provider="mock-primary", model="cascade-mock", cost_weight=1.0),
                    RouteTarget(provider="mock-secondary", model="cascade-mock", cost_weight=0.4),
                ],
            ),
        ],
        teams=[
            TeamSeed(
                id="team_demo",
                name="Demo",
                rpm=1_000_000,
                tpm=100_000_000,
                burst_rpm=100_000,
                burst_tpm=10_000_000,
                soft_budget_usd=1_000_000,
                hard_budget_usd=1_000_000,
                demo_key=DEMO_KEY,
            )
        ],
    )


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[index]


async def run_benchmark(requests: int, concurrency: int) -> dict[str, Any]:
    settings = Settings(store="memory", pricing_path="config/pricing.yaml", demo_mode=True)
    app = create_app(settings, store=MemoryStore(), file_config=bench_config())
    latencies: list[float] = []
    errors = 0
    headers = {"Authorization": f"Bearer {DEMO_KEY}"}
    payload = {
        "model": "cascade-mock",
        "messages": [{"role": "user", "content": "benchmark"}],
        "temperature": 0.7,
        "max_tokens": 16,
    }

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://bench", timeout=30.0) as client:
            sem = asyncio.Semaphore(concurrency)

            async def one(i: int) -> None:
                nonlocal errors
                body = dict(payload)
                body["messages"] = [{"role": "user", "content": f"benchmark {i}"}]
                async with sem:
                    started = time.perf_counter()
                    response = await client.post("/v1/chat/completions", headers=headers, json=body)
                    latencies.append((time.perf_counter() - started) * 1000)
                    if response.status_code != 200:
                        errors += 1

            # Warmup
            for i in range(20):
                await one(-i)
            latencies.clear()
            errors = 0
            started = time.perf_counter()
            await asyncio.gather(*[one(i) for i in range(requests)])
            elapsed = time.perf_counter() - started

            # Failover recovery: force primary 503 and measure success latency.
            await client.post(
                "/admin/chaos",
                headers={"Authorization": "Bearer cascade-admin-dev-token"},
                json={"provider": "mock-primary", "enabled": True, "force_status": 503},
            )
            failover_latencies: list[float] = []
            for i in range(40):
                body = {
                    "model": "cascade-mock",
                    "messages": [{"role": "user", "content": f"failover {i}"}],
                    "temperature": 0.7,
                }
                t0 = time.perf_counter()
                response = await client.post("/v1/chat/completions", headers=headers, json=body)
                failover_latencies.append((time.perf_counter() - t0) * 1000)
                if response.status_code != 200 or response.headers.get("X-Cascade-Provider") != "mock-secondary":
                    errors += 1
            await client.delete(
                "/admin/chaos",
                headers={"Authorization": "Bearer cascade-admin-dev-token"},
            )

            # Semantic cache: seed one prompt, then query a near-duplicate.
            seed = {
                "model": "cascade-mock",
                "messages": [{"role": "user", "content": "semantic cache lookup alpha"}],
                "temperature": 0,
            }
            await client.post("/v1/chat/completions", headers=headers, json=seed)
            semantic_latencies: list[float] = []
            semantic_hits = 0
            for _ in range(30):
                near = {
                    "model": "cascade-mock",
                    "messages": [{"role": "user", "content": "semantic cache lookup alpha extra"}],
                    "temperature": 0,
                }
                t0 = time.perf_counter()
                response = await client.post("/v1/chat/completions", headers=headers, json=near)
                semantic_latencies.append((time.perf_counter() - t0) * 1000)
                if response.headers.get("X-Cascade-Provider") == "semantic-cache":
                    semantic_hits += 1
                elif response.status_code != 200:
                    errors += 1

            # Singleflight thundering herd of identical deterministic requests.
            herd_body = {
                "model": "cascade-mock",
                "messages": [{"role": "user", "content": "singleflight herd benchmark"}],
                "temperature": 0,
            }
            t0 = time.perf_counter()
            herd = await asyncio.gather(
                *[client.post("/v1/chat/completions", headers=headers, json=herd_body) for _ in range(24)]
            )
            herd_ms = (time.perf_counter() - t0) * 1000
            coalesced = sum(1 for response in herd if response.headers.get("X-Cascade-Coalesced") == "true")
            if any(response.status_code != 200 for response in herd):
                errors += 1

            # Bandit overhead versus priority routing.
            bandit_latencies: list[float] = []
            for i in range(40):
                body = {
                    "model": "bandit-adaptive",
                    "messages": [{"role": "user", "content": f"bandit bench {i}"}],
                    "temperature": 0.6,
                }
                t0 = time.perf_counter()
                response = await client.post("/v1/chat/completions", headers=headers, json=body)
                bandit_latencies.append((time.perf_counter() - t0) * 1000)
                if response.status_code != 200:
                    errors += 1
            bandit = await client.get(
                "/admin/bandit",
                headers={"Authorization": "Bearer cascade-admin-dev-token"},
            )
            bandit_pulls = int(bandit.json().get("pulls", 0))

    return {
        "requests": requests,
        "concurrency": concurrency,
        "errors": errors,
        "elapsed_s": elapsed,
        "rps": requests / elapsed if elapsed else 0.0,
        "p50_ms": percentile(latencies, 50),
        "p95_ms": percentile(latencies, 95),
        "p99_ms": percentile(latencies, 99),
        "mean_ms": statistics.fmean(latencies) if latencies else 0.0,
        "failover_p50_ms": percentile(failover_latencies, 50),
        "failover_p95_ms": percentile(failover_latencies, 95),
        "failover_p99_ms": percentile(failover_latencies, 99),
        "semantic_hit_rate": semantic_hits / 30,
        "semantic_p50_ms": percentile(semantic_latencies, 50),
        "semantic_p95_ms": percentile(semantic_latencies, 95),
        "singleflight_herd_ms": herd_ms,
        "singleflight_coalesced": coalesced,
        "bandit_p50_ms": percentile(bandit_latencies, 50),
        "bandit_p95_ms": percentile(bandit_latencies, 95),
        "bandit_pulls": bandit_pulls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cascade gateway benchmark")
    parser.add_argument("--requests", type=int, default=400)
    parser.add_argument("--concurrency", type=int, default=20)
    args = parser.parse_args()
    result = asyncio.run(run_benchmark(args.requests, args.concurrency))
    print("Cascade benchmark")
    for key, value in result.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.3f}")
        else:
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
