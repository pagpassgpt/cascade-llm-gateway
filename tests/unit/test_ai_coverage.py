"""Branch coverage for AI-native subsystems and admin error paths."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from tests.conftest import AUTH_HEADER, fast_config

from cascade.app import create_app
from cascade.cache.semantic import ProviderEmbeddingEncoder, SemanticCache, cosine_similarity
from cascade.clock import SystemClock
from cascade.controlplane.chaos import ChaosConfig, ChaosController
from cascade.guardrails.vault import PiiVault
from cascade.observability.metrics import Metrics
from cascade.providers.base import ChatResult, EmbedResult
from cascade.providers.registry import ProviderRegistry
from cascade.resilience.circuit_breaker import CircuitRegistry
from cascade.routing.bandit import BanditRouter
from cascade.routing.context import compact_messages, context_limit_for
from cascade.routing.engine import RouteEngine
from cascade.routing.singleflight import DistributedSingleflight, Singleflight
from cascade.settings import (
    CircuitBreakerConfig,
    ProviderConfig,
    RouteConfig,
    RouteTarget,
    SemanticCacheConfig,
    Settings,
)
from cascade.shadow.executor import ShadowExecutor, assistant_text
from cascade.store.memory import MemoryStore
from cascade.streaming.continuation import PrefixFilter, extract_delta_text
from cascade.streaming.rehydrate import StreamRehydrator

ADMIN_PATHS = [
    "/admin/status",
    "/admin/teams",
    "/admin/keys",
    "/admin/routes",
    "/admin/circuits",
    "/admin/chaos",
    "/admin/requests",
    "/admin/pricing",
    "/admin/bandit",
    "/admin/semantic",
    "/admin/shadow/stats",
]


async def test_admin_endpoints_require_token(client) -> None:
    for path in ADMIN_PATHS:
        missing = await client.get(path)
        assert missing.status_code == 401
        bad = await client.get(path, headers={"Authorization": "Bearer nope"})
        assert bad.status_code == 403


def test_vault_multipart_tools_and_empty_paths() -> None:
    vault = PiiVault()
    content, findings = vault.tokenize_content(
        [
            {"type": "text", "text": "mail part@example.com"},
            "also part@example.com",
            {"type": "image_url", "image_url": "x"},
            12,
        ]
    )
    assert findings
    assert isinstance(content, list)
    assert vault.tokenize_content(None) == (None, [])
    assert vault.rehydrate_text("") == ""
    payload = vault.rehydrate_payload(
        {
            "choices": [
                "skip",
                {
                    "message": {
                        "content": "hello <EMAIL_1>",
                        "tool_calls": [
                            "raw",
                            {"function": {"arguments": "to <EMAIL_1>"}},
                        ],
                    }
                },
            ]
        }
    )
    assert payload["choices"][1]["message"]["content"] == "hello part@example.com"
    empty = PiiVault()
    assert empty.rehydrate_payload({"choices": "nope"})["choices"] == "nope"
    assert empty.max_placeholder_len() == 0
    assert vault.max_placeholder_len() > 0


@pytest.mark.asyncio
async def test_semantic_edges_and_provider_encoder() -> None:
    cache = SemanticCache(threshold=0.99, capacity=4, ttl_seconds=1)
    assert not cache.eligible({"messages": []}, stream=False, enabled=True)
    tool_body = {"messages": [{"role": "user", "content": "x"}], "tools": [{}]}
    assert not cache.eligible(tool_body, stream=False, enabled=True)
    assert not cache.eligible({"messages": [{"role": "user", "content": "x"}]}, stream=True, enabled=True)
    body = {"messages": [{"role": "user", "content": "ttl prompt"}]}
    await cache.store(body, {"id": "1"}, team_id="t", model="m", cost_usd=0.1, ttl_seconds=1)
    cache._entries[next(iter(cache._entries))].expires_at = time.time() - 1
    miss = await cache.lookup(body, team_id="t", model="m")
    assert not miss.hit
    cache.clear()
    assert cache.stats()["entries"] == 0
    assert cosine_similarity([], [1.0]) == 0.0
    assert cosine_similarity([1.0], [1.0, 0.0]) == 0.0

    class BadEncoder:
        pass

    bad = SemanticCache(encoder=BadEncoder())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        await bad.embed("x")

    class FakeProvider:
        async def embed(self, body: dict[str, Any], model: str, request_id: str) -> EmbedResult:
            del body, model, request_id
            return EmbedResult(payload={"data": []}, prompt_tokens=1, provider="fake", model="m", latency_ms=1.0)

    encoder = ProviderEmbeddingEncoder(FakeProvider(), "m")
    with pytest.raises(RuntimeError):
        encoder.encode("x")
    vector = await encoder.encode_async("hello")
    assert vector
    cache.encoder = encoder
    assert await cache.embed("hello")


def test_context_helpers_and_hard_cap() -> None:
    class Msg:
        def model_dump(self) -> dict[str, str]:
            return {"role": "user", "content": "from model"}

    compacted, changed = compact_messages([Msg(), "plain", {"role": "user", "content": "z" * 400}], max_tokens=12)
    assert changed
    assert compacted
    assert context_limit_for(None, None) is None
    assert context_limit_for(10, 20) == 10
    short, unchanged = compact_messages([{"role": "user", "content": "hi"}], max_tokens=100)
    assert not unchanged
    assert short[0]["content"] == "hi"


@pytest.mark.asyncio
async def test_singleflight_error_and_distributed_fallback() -> None:
    flight = Singleflight()

    async def boom() -> dict[str, int]:
        raise RuntimeError("leader failed")

    with pytest.raises(RuntimeError):
        await flight.do("err", boom)

    async def ok() -> dict[str, int]:
        return {"ok": 1}

    result, flag = await flight.do(None, ok)
    assert result == {"ok": 1}
    assert flag is False

    store = MemoryStore()
    dist = DistributedSingleflight(store, ttl_seconds=1, poll_seconds=0.001)
    direct, _ = await dist.do(None, ok)
    assert direct == {"ok": 1}
    await store.kv_set("sf:lock:gone", "1", ttl_seconds=5)

    # No result and a foreign lock that we delete to force the waiter fallback.
    async def drop_lock() -> None:
        await asyncio.sleep(0.01)
        await store.kv_delete("sf:lock:gone")

    waiter = asyncio.create_task(dist._distributed("gone", ok))
    await drop_lock()
    assert await waiter == {"ok": 1}


@pytest.mark.asyncio
async def test_shadow_drop_failure_and_shutdown() -> None:
    chaos = ChaosController()
    providers = ProviderRegistry(
        [ProviderConfig(name="mock-primary", kind="mock", latency_ms=0, ttft_ms=0, models=["cascade-mock"])],
        chaos,
    )
    shadow = ShadowExecutor(providers, max_inflight=1, history=1)
    route = RouteConfig(
        alias="shadowed",
        targets=[RouteTarget(provider="mock-primary", model="cascade-mock")],
        shadow_targets=[RouteTarget(provider="missing", model="cascade-mock")],
        shadow_sample_rate=1.0,
    )
    primary = ChatResult(
        payload={"choices": [{"message": {"content": "hello"}}]},
        prompt_tokens=2,
        completion_tokens=2,
        provider="mock-primary",
        model="cascade-mock",
        latency_ms=1.0,
    )
    assert assistant_text({}) == ""
    assert assistant_text({"choices": [{"message": {"content": None}}]}) == ""
    assert shadow.should_sample(route)
    assert shadow.launch(route, {"messages": []}, primary, "req", lambda *_: 0.0)
    assert not shadow.launch(route, {"messages": []}, primary, "req2", lambda *_: 0.0)
    await shadow.drain(0.5)
    assert shadow.stats.failed >= 1
    quiet = RouteConfig(alias="q", targets=[RouteTarget(provider="mock-primary", model="cascade-mock")])
    assert not shadow.launch(quiet, {}, primary, "req3", lambda *_: 0.0)
    await shadow.aclose()
    await providers.aclose()


@pytest.mark.asyncio
async def test_engine_recovery_disabled_and_hedge_fallback() -> None:
    chaos = ChaosController()
    providers = ProviderRegistry(
        [
            ProviderConfig(name="mock-primary", kind="mock", latency_ms=0, ttft_ms=0, tokens_per_second=10000),
            ProviderConfig(name="mock-secondary", kind="mock", latency_ms=0, ttft_ms=0, tokens_per_second=10000),
            ProviderConfig(name="mock-tertiary", kind="mock", latency_ms=0, ttft_ms=0, tokens_per_second=10000),
        ],
        chaos,
    )
    engine = RouteEngine(
        providers,
        CircuitRegistry(CircuitBreakerConfig(min_requests=2), clock=SystemClock()),
        Metrics(),
        bandit=BanditRouter(),
    )
    route = RouteConfig(
        alias="hedged",
        hedge_enabled=True,
        hedge_ttft_ms=5,
        midstream_recovery=False,
        targets=[
            RouteTarget(provider="mock-primary", model="cascade-mock", context_window=40),
            RouteTarget(provider="mock-secondary", model="cascade-mock"),
            RouteTarget(provider="mock-tertiary", model="cascade-mock"),
        ],
    )
    body = {
        "messages": [{"role": "user", "content": "word " * 80}],
        "max_tokens": 8,
    }
    assert engine.would_compress(route, body)
    chaos.set(ChaosConfig(provider="mock-primary", enabled=True, force_status=503))
    chaos.set(ChaosConfig(provider="mock-secondary", enabled=True, force_status=503))
    hedge_body = {"messages": [{"role": "user", "content": "hedge fail"}], "max_tokens": 8}
    outcome = await engine.chat(route, hedge_body, "req")
    assert outcome.winner == "mock-tertiary"

    stream_route = route.model_copy(update={"hedge_enabled": False, "midstream_recovery": False})
    chaos.clear()
    chaos.set(
        ChaosConfig(
            provider="mock-primary",
            enabled=True,
            midstream_drop_rate=1.0,
            drop_after_tokens=1,
        )
    )
    with pytest.raises(Exception):
        async for _event, _meta in engine.stream_chat(
            stream_route,
            {"messages": [{"role": "user", "content": "drop without recovery please"}]},
            "stream",
        ):
            pass
    await providers.aclose()


def test_bandit_and_continuation_edges() -> None:
    router = BanditRouter()
    empty = RouteConfig(alias="e", strategy="bandit", targets=[RouteTarget(provider="a", model="m")])
    assert router.order(empty.model_copy(update={"targets": []})) == []
    router.reset()
    assert router.snapshot().pulls == 0
    assert extract_delta_text(None) == ""
    assert extract_delta_text({"choices": []}) == ""
    assert extract_delta_text({"choices": [{"delta": {"content": 1}}]}) == ""
    filt = PrefixFilter("abc")
    assert filt.feed("abc") == ""
    assert filt.feed("z") == "z"
    vault = PiiVault()
    rehydrator = StreamRehydrator(vault)
    assert rehydrator.feed("plain") == "plain"
    assert rehydrator.flush() == ""
    vault.tokenize_text("edge@example.com")
    held = StreamRehydrator(vault)
    assert held.feed("hello <EMAIL_1> tail") == "hello edge@example.com tail"
    unknown = StreamRehydrator(vault)
    # A long unknown tail is emitted rather than held forever.
    assert unknown.feed("<not-a-placeholder-and-too-long-to-hold") == "<not-a-placeholder-and-too-long-to-hold"


@pytest.mark.asyncio
async def test_provider_embedding_config_boots(settings: Settings) -> None:
    config = fast_config()
    config.semantic_cache = SemanticCacheConfig(embedding_provider="mock-primary", embedding_model="cascade-mock")
    app = create_app(settings, store=MemoryStore(), file_config=config)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/v1/chat/completions",
                headers=AUTH_HEADER,
                json={
                    "model": "cascade-mock",
                    "messages": [{"role": "user", "content": "provider embedding cache seed"}],
                    "temperature": 0,
                },
            )
            assert response.status_code == 200
    missing = fast_config()
    missing.semantic_cache = SemanticCacheConfig(embedding_provider="nope", embedding_model="x")
    app2 = create_app(settings, store=MemoryStore(), file_config=missing)
    async with app2.router.lifespan_context(app2):
        assert app2.state.runtime.semantic.encoder is not None
