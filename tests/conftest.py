"""Shared fixtures for Cascade tests."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient

from cascade.app import create_app
from cascade.settings import (
    CircuitBreakerConfig,
    GatewayFileConfig,
    GuardrailConfig,
    ProviderConfig,
    RouteConfig,
    RouteTarget,
    Settings,
    TeamSeed,
)
from cascade.store.memory import MemoryStore

DEMO_KEY = "ck_demo_7f3a9c2e1b8d4f6a"
ADMIN_TOKEN = "cascade-admin-dev-token"
ADMIN_HEADER = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
AUTH_HEADER = {"Authorization": f"Bearer {DEMO_KEY}"}


def fast_config() -> GatewayFileConfig:
    return GatewayFileConfig(
        providers=[
            ProviderConfig(
                name="mock-primary",
                kind="mock",
                latency_ms=0,
                ttft_ms=0,
                tokens_per_second=10_000,
                models=["cascade-mock", "smart-default"],
            ),
            ProviderConfig(
                name="mock-secondary",
                kind="mock",
                latency_ms=0,
                ttft_ms=0,
                tokens_per_second=10_000,
                models=["cascade-mock", "smart-default"],
            ),
            ProviderConfig(
                name="mock-tertiary",
                kind="mock",
                latency_ms=0,
                ttft_ms=0,
                tokens_per_second=10_000,
                models=["cascade-mock", "smart-default"],
            ),
            ProviderConfig(
                name="openai",
                kind="openai",
                base_url="https://api.openai.com/v1",
                api_key_env="OPENAI_API_KEY",
                models=["gpt-4o-mini"],
            ),
            ProviderConfig(
                name="anthropic",
                kind="anthropic",
                base_url="https://api.anthropic.com",
                api_key_env="ANTHROPIC_API_KEY",
                models=["claude-3-5-haiku-latest"],
            ),
            ProviderConfig(
                name="gemini",
                kind="gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta",
                api_key_env="GEMINI_API_KEY",
                models=["gemini-2.0-flash"],
            ),
        ],
        routes=[
            RouteConfig(
                alias="smart-default",
                strategy="priority",
                hedge_enabled=False,
                targets=[
                    RouteTarget(provider="mock-primary", model="cascade-mock"),
                    RouteTarget(provider="mock-secondary", model="cascade-mock"),
                    RouteTarget(provider="mock-tertiary", model="cascade-mock"),
                ],
            ),
            RouteConfig(
                alias="cascade-mock",
                strategy="priority",
                targets=[
                    RouteTarget(provider="mock-primary", model="cascade-mock"),
                    RouteTarget(provider="mock-secondary", model="cascade-mock"),
                ],
            ),
            RouteConfig(
                alias="hedged",
                strategy="priority",
                hedge_enabled=True,
                hedge_ttft_ms=30,
                targets=[
                    RouteTarget(provider="mock-primary", model="cascade-mock"),
                    RouteTarget(provider="mock-secondary", model="cascade-mock"),
                ],
            ),
            RouteConfig(
                alias="fast-cheap",
                strategy="cost",
                targets=[
                    RouteTarget(provider="mock-tertiary", model="cascade-mock", cost_weight=0.2),
                    RouteTarget(provider="mock-primary", model="cascade-mock", cost_weight=1.0),
                ],
            ),
            RouteConfig(
                alias="latency-optimized",
                strategy="latency",
                targets=[
                    RouteTarget(provider="mock-primary", model="cascade-mock"),
                    RouteTarget(provider="mock-secondary", model="cascade-mock"),
                ],
            ),
        ],
        teams=[
            TeamSeed(
                id="team_demo",
                name="Demo Team",
                rpm=10_000,
                tpm=10_000_000,
                burst_rpm=5_000,
                burst_tpm=1_000_000,
                soft_budget_usd=25.0,
                hard_budget_usd=50.0,
                allowed_models=["*"],
                demo_key=DEMO_KEY,
            )
        ],
        guardrails=GuardrailConfig(
            pii_redaction=True,
            max_prompt_chars=50_000,
            max_tokens_cap=2048,
            block_on_pii=False,
        ),
        circuit_breaker=CircuitBreakerConfig(
            failure_threshold=0.5,
            min_requests=3,
            window_seconds=30,
            recovery_timeout_seconds=0.2,
            half_open_max_probes=2,
            half_open_successes=1,
        ),
        cache_ttl_seconds=60,
        request_log_size=100,
    )


@pytest.fixture
def settings() -> Settings:
    return Settings(
        store="memory",
        admin_token=ADMIN_TOKEN,
        config_path="config/cascade.yaml",
        pricing_path="config/pricing.yaml",
        demo_mode=True,
        tracing_enabled=False,
    )


@pytest.fixture
async def app(settings: Settings):
    store = MemoryStore()
    application = create_app(settings, store=store, file_config=fast_config())
    async with application.router.lifespan_context(application):
        yield application


@pytest.fixture
async def client(app) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
