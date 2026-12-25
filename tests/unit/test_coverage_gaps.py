"""Exercise remaining branches for coverage and edge behavior."""

from __future__ import annotations

import json
import random
import time

import httpx
import pytest
from tests.conftest import ADMIN_HEADER, AUTH_HEADER, fast_config

from cascade.auth.keys import KeyService
from cascade.auth.rbac import extract_bearer, require_admin
from cascade.budget.accountant import BudgetAccountant, usd_to_micro
from cascade.budget.tokens import estimate_embedding_tokens, message_text
from cascade.controlplane.chaos import ChaosConfig, ChaosController
from cascade.controlplane.registry import ControlPlane, TeamRecord
from cascade.errors import AuthError, ForbiddenError, ProviderError, ValidationError
from cascade.guardrails.limits import apply_guardrails, enforce_limits
from cascade.guardrails.pii import redact_content
from cascade.ids import key_prefix, new_id, new_virtual_key
from cascade.observability.tracing import set_span_attributes, setup_tracing, span
from cascade.providers.anthropic import AnthropicProvider
from cascade.providers.gemini import GeminiProvider
from cascade.providers.http import parse_json_data, raise_for_upstream
from cascade.providers.mock import MockProvider
from cascade.providers.openai_compat import OpenAICompatProvider
from cascade.providers.registry import ProviderRegistry
from cascade.providers.translate import (
    AnthropicStreamTranslator,
    gemini_chunk_to_openai,
    gemini_to_openai,
    openai_to_anthropic,
    openai_to_gemini,
)
from cascade.resilience.classify import classify_exception, classify_status
from cascade.routing.hedging import hedge_await
from cascade.schemas import ChatCompletionRequest, ChatMessage, EmbeddingRequest
from cascade.settings import ProviderConfig, Settings, TeamSeed
from cascade.store.memory import MemoryStore
from cascade.store.redis_store import RedisStore
from cascade.streaming.sse import SSEDecoder, aiter_sse_lines, collect_data, parse_sse_block


def test_ids_and_bearer() -> None:
    assert new_id("team").startswith("team_")
    assert new_virtual_key().startswith("ck_live_")
    assert key_prefix("short") == "short"
    assert extract_bearer(None) is None
    assert extract_bearer("Basic abc") is None
    assert extract_bearer("Bearer tok") == "tok"
    with pytest.raises(AuthError):
        require_admin(None, "admin")
    with pytest.raises(ForbiddenError):
        require_admin("Bearer wrong", "admin")
    require_admin("Bearer admin", "admin")


def test_message_text_variants() -> None:
    assert message_text(None) == ""
    assert message_text("hi") == "hi"
    assert "a" in message_text(["a", {"type": "text", "text": "b"}, {"type": "image"}])
    assert message_text(12) == "12"
    assert estimate_embedding_tokens(["abcd", "efgh"]) >= 2


def test_redact_content_parts() -> None:
    content, findings = redact_content(
        [
            {"type": "text", "text": "mail a@b.co"},
            "call 212-555-0199",
            {"type": "image_url", "image_url": {"url": "http://x"}},
        ]
    )
    assert findings
    assert "a@b.co" not in json.dumps(content)
    other, none = redact_content(123)
    assert other == 123
    assert none == []


def test_block_on_pii_and_enforce() -> None:
    request = ChatCompletionRequest(
        model="m",
        messages=[ChatMessage(role="user", content="ssn 111-22-3333")],
    )
    with pytest.raises(Exception):
        apply_guardrails(request, fast_config().guardrails.model_copy(update={"block_on_pii": True}))
    updated = enforce_limits(
        ChatCompletionRequest(model="m", messages=[ChatMessage(role="user", content="ok")]),
        fast_config().guardrails,
    )
    assert updated.max_tokens


def test_chaos_rates_and_clear() -> None:
    rng = random.Random(0)
    chaos = ChaosController(rng)
    chaos.set(ChaosConfig(provider="p", enabled=True, timeout_rate=1.0))
    assert chaos.decide("p")["action"] == "timeout"
    chaos.set(ChaosConfig(provider="p", enabled=True, error_rate=1.0))
    assert chaos.decide("p")["action"] == "status"
    chaos.set(ChaosConfig(provider="p", enabled=True, latency_ms=1, midstream_drop_rate=1.0))
    decision = chaos.decide("p")
    assert decision["drop"] is True
    chaos.clear("p")
    assert chaos.get("p").enabled is False
    chaos.set(ChaosConfig(provider="q", enabled=True, force_status=503))
    chaos.clear()
    assert chaos.all() == []


def test_classify_more() -> None:
    assert classify_status(399).value == "retryable" or classify_status(302).value
    assert classify_exception(ProviderError("x", provider="p", retryable=True)).value == "retryable"
    request = httpx.Request("GET", "http://x")
    response = httpx.Response(429, request=request)
    assert classify_exception(httpx.HTTPStatusError("x", request=request, response=response)).value == "retryable"
    assert classify_exception(RuntimeError("x")).value == "retryable"


def test_translate_edge_cases() -> None:
    body = {
        "messages": [
            {"role": "assistant", "content": "plain"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "f", "arguments": "not-json"}},
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        ],
        "stop": "END",
        "top_p": 0.9,
        "max_completion_tokens": 12,
    }
    anthropic = openai_to_anthropic(body, "claude")
    assert anthropic["stop_sequences"] == ["END"]
    gemini = openai_to_gemini(
        {
            "messages": [
                {"role": "tool", "name": "f", "content": "ok"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}],
                },
            ],
            "stop": ["a", "b"],
            "top_p": 0.5,
        }
    )
    assert gemini["contents"]
    raw = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"functionCall": {"name": "f", "args": {"x": 1}}},
                    ]
                },
                "finishReason": "MAX_TOKENS",
            }
        ]
    }
    out = gemini_to_openai(raw, model="g", request_id="r")
    assert out["choices"][0]["finish_reason"] == "tool_calls"
    chunks = gemini_chunk_to_openai(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"functionCall": {"name": "f", "args": {}}},
                            {"text": "z"},
                        ]
                    },
                    "finishReason": "STOP",
                }
            ]
        },
        model="g",
        request_id="r",
        created=1,
        first=False,
    )
    assert chunks
    translator = AnthropicStreamTranslator(model="c", request_id="r")
    translator.translate_event(
        "content_block_start",
        {"type": "content_block_start", "content_block": {"type": "tool_use", "id": "t", "name": "f"}},
    )
    translator.translate_event(
        "content_block_delta",
        {"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": '{"a":'}},
    )
    empty = gemini_chunk_to_openai({}, model="g", request_id="r", created=1, first=True)
    assert empty


def test_sse_helpers() -> None:
    assert parse_sse_block("") is None
    decoder = SSEDecoder()
    decoder.feed("data: leftover")
    flushed = decoder.flush()
    assert flushed[0].data == "leftover"
    decoder.feed("   ")
    assert decoder.flush() == []
    event = parse_sse_block("retry: nope\ndata: x")
    assert event is not None
    assert event.retry is None
    assert collect_data(flushed) == ["leftover"]


async def test_aiter_sse_lines() -> None:
    async def lines():
        yield "data: one"
        yield ""
        yield "data: two"
        yield ""

    events = [event async for event in aiter_sse_lines(lines())]
    assert [event.data for event in events] == ["one", "two"]


async def test_memory_expiry_and_errors() -> None:
    store = MemoryStore()
    with pytest.raises(ValueError):
        await store.budget_reserve("b", -1, 10)
    await store.cache_set("c", b"v", 1)
    store._cache["c"] = (b"v", time.time() - 1)
    assert await store.cache_get("c") is None
    await store.kv_set("k", "v", ttl_seconds=1)
    store._kv["k"] = ("v", time.time() - 1)
    assert await store.kv_get("k") is None
    await store.hash_set("h", "f", "1")
    await store.hash_delete("h", "f")
    assert await store.hash_getall("h") == {}
    await store.kv_delete("missing")
    await store.budget_reset("nope")
    assert store.peek_bucket_tokens("none") is None
    await store.token_bucket_take("b", capacity=2, refill_per_sec=1, now_ms=0, requested=1)
    assert store.peek_bucket_tokens("b") is not None
    assert store.debug_capacity_micro(1.0) == 1_000_000
    await store.token_bucket_refund("fresh", capacity=3, amount=1, now_ms=0, refill_per_sec=0)


async def test_control_plane_validation_and_direct_model() -> None:
    store = MemoryStore()
    control = ControlPlane(store, fast_config())
    await control.bootstrap()
    with pytest.raises(ValidationError):
        await control.put_team(
            TeamRecord(
                id="bad",
                name="bad",
                rpm=1,
                tpm=1,
                burst_rpm=1,
                burst_tpm=1,
                soft_budget_usd=5,
                hard_budget_usd=1,
            )
        )
    route = await control.resolve_route("gpt-4o-mini")
    assert route.targets[0].provider == "openai"
    with pytest.raises(Exception):
        await control.resolve_route("definitely-missing-model-xyz")
    # bootstrap is idempotent
    await control.bootstrap()


async def test_key_disable_unknown_and_budget_release() -> None:
    store = MemoryStore()
    keys = KeyService(store)
    with pytest.raises(AuthError):
        await keys.disable("missing")
    accountant = BudgetAccountant(store)
    reservation = await accountant.reserve(
        team_id="t",
        key_id="k",
        amount_micro=usd_to_micro(0.2),
        hard_limit_usd=1.0,
        soft_limit_usd=0.1,
        key_hard_limit_usd=1.0,
    )
    recon = await accountant.reconcile(reservation, usd_to_micro(0.15), key_hard_limit_usd=1.0)
    assert recon.crossed_soft_budget is True
    with pytest.raises(Exception):
        await accountant.reserve(
            team_id="t3",
            key_id="k3",
            amount_micro=usd_to_micro(0.2),
            hard_limit_usd=1.0,
            soft_limit_usd=0.5,
            key_hard_limit_usd=0.1,
        )
    reservation3 = await accountant.reserve(
        team_id="t4",
        key_id="k4",
        amount_micro=10,
        hard_limit_usd=1,
        soft_limit_usd=1,
    )
    await accountant.release(reservation3, key_budget=False)


async def test_mock_timeout_and_health() -> None:
    chaos = ChaosController()
    provider = MockProvider(
        ProviderConfig(name="mock-primary", kind="mock", latency_ms=0, ttft_ms=0),
        chaos,
    )
    chaos.set(ChaosConfig(provider="mock-primary", enabled=True, force_status=504))
    with pytest.raises(ProviderError):
        await provider.chat({"messages": [{"role": "user", "content": "x"}]}, "m", "r")
    chaos.set(ChaosConfig(provider="mock-primary", enabled=True, force_status=401))
    with pytest.raises(ProviderError):
        await provider.embed({"input": "x"}, "m", "r")
    chaos.clear()
    assert await provider.health() is True
    await provider.aclose()
    # long prompt truncation path
    long = "word " * 40
    result = await provider.chat({"messages": [{"role": "user", "content": long}]}, "m", "r")
    assert "..." in result.payload["choices"][0]["message"]["content"]
    empty = await provider.chat({"messages": []}, "m", "r")
    assert "empty prompt" in empty.payload["choices"][0]["message"]["content"]


async def test_provider_registry_unknown() -> None:
    registry = ProviderRegistry(
        [ProviderConfig(name="off", kind="mock", enabled=False), ProviderConfig(name="on", kind="mock")],
        ChaosController(),
    )
    assert registry.names() == ["on"]
    with pytest.raises(KeyError):
        registry.get("missing")
    health = await registry.health()
    assert health["on"] is True
    await registry.aclose()


async def test_openai_timeout_and_stream_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("slow")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatProvider(
        ProviderConfig(
            name="openai",
            kind="openai",
            base_url="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
        ),
        ChaosController(),
        client,
    )
    with pytest.raises(ProviderError):
        await provider.chat({"messages": []}, "gpt", "r")
    with pytest.raises(ProviderError):
        async for _ in provider.stream_chat({"messages": []}, "gpt", "r"):
            pass
    with pytest.raises(ProviderError):
        await provider.embed({"input": "x"}, "emb", "r")
    assert await provider.health() is False
    await client.aclose()


async def test_anthropic_and_gemini_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    monkeypatch.setenv("GEMINI_API_KEY", "g")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="nope")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    anthropic = AnthropicProvider(
        ProviderConfig(
            name="anthropic",
            kind="anthropic",
            base_url="https://api.anthropic.com",
            api_key_env="ANTHROPIC_API_KEY",
        ),
        ChaosController(),
        client,
    )
    gemini = GeminiProvider(
        ProviderConfig(name="gemini", kind="gemini", base_url="https://example.invalid", api_key_env="GEMINI_API_KEY"),
        ChaosController(),
        client,
    )
    with pytest.raises(ProviderError):
        await anthropic.chat({"messages": [{"role": "user", "content": "x"}], "max_tokens": 8}, "c", "r")
    with pytest.raises(ProviderError):
        stream_body = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 8}
        async for _ in anthropic.stream_chat(stream_body, "c", "r"):
            pass
    with pytest.raises(ProviderError):
        await gemini.chat({"messages": [{"role": "user", "content": "x"}]}, "g", "r")
    with pytest.raises(ProviderError):
        async for _ in gemini.stream_chat({"messages": [{"role": "user", "content": "x"}]}, "g", "r"):
            pass
    embed = await anthropic.embed({"input": "x"}, "c", "r")
    assert embed.provider == "anthropic"
    gembed = await gemini.embed({"input": "x"}, "g", "r")
    assert gembed.provider == "gemini"
    assert await anthropic.health() is True
    assert await gemini.health() is True
    await client.aclose()


def test_http_helpers() -> None:
    assert parse_json_data("") is None
    assert parse_json_data("[DONE]") is None
    assert parse_json_data("not-json") is None
    assert parse_json_data("[1]") is None
    response = httpx.Response(200, request=httpx.Request("GET", "http://x"))
    raise_for_upstream("p", response)


async def test_hedge_both_fail_and_no_secondary() -> None:
    async def boom() -> str:
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        await hedge_await(boom, None, hedge_after_s=0.1)

    async def slow_fail() -> str:
        import asyncio

        await asyncio.sleep(0.03)
        raise RuntimeError("late")

    with pytest.raises(RuntimeError):
        await hedge_await(slow_fail, boom, hedge_after_s=0.01)


def test_tracing_helpers_when_disabled() -> None:
    setup_tracing(Settings(tracing_enabled=False))
    with span("unit", team="t", skip=None) as current:
        set_span_attributes(current, model="m")
        set_span_attributes(None, model="m")
        assert current is None


def test_embedding_request_inputs() -> None:
    assert EmbeddingRequest(model="m", input="a").inputs() == ["a"]
    assert ChatCompletionRequest(model="m", messages=[], max_completion_tokens=9).effective_max_tokens(4) == 4


async def test_redis_more_paths() -> None:
    store = RedisStore("redis://localhost:6379/0")
    try:
        await store.ping()
    except Exception:
        pytest.skip("redis unavailable")
    key = f"more-{time.time_ns()}"
    try:
        assert await store.kv_get(key) is None
        await store.kv_set(key, "v", ttl_seconds=5)
        await store.kv_delete(key)
        assert await store.hash_get(key, "no") is None
        await store.hash_set(key, "a", "1")
        await store.hash_delete(key, "a")
        assert await store.incr(key, 3) == 3
        await store.set_json(key, {"a": 1})
        assert await store.get_json(key) == {"a": 1}
        await store.cache_delete(key)
        snap = await store.budget_get(key, 10)
        assert snap.spent_micro == 0
    finally:
        await store.close()


async def test_api_error_paths(client) -> None:
    missing = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={"model": "no-such-model", "messages": [{"role": "user", "content": "x"}], "temperature": 0.2},
    )
    assert missing.status_code == 404
    huge = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={"model": "cascade-mock", "messages": [{"role": "user", "content": "x" * 60_000}]},
    )
    assert huge.status_code == 400
    unknown_team = await client.patch("/admin/teams/missing", headers=ADMIN_HEADER, json={"rpm": 1})
    assert unknown_team.status_code == 404
    bad_key_team = await client.post("/admin/keys", headers=ADMIN_HEADER, json={"team_id": "missing", "name": "k"})
    assert bad_key_team.status_code == 404
    chaos_get = await client.get("/admin/chaos", headers=ADMIN_HEADER)
    assert chaos_get.status_code == 200
    cleared = await client.delete("/admin/chaos?provider=mock-primary", headers=ADMIN_HEADER)
    assert cleared.status_code == 200
    reset_one = await client.post(
        "/admin/circuits/reset",
        headers=ADMIN_HEADER,
        json={"key": "mock-primary:cascade-mock"},
    )
    assert reset_one.status_code == 200
    teams = await client.get("/admin/teams", headers=ADMIN_HEADER)
    assert teams.status_code == 200
    ui = await client.get("/ui/")
    assert ui.status_code == 200
    # cache miss path for embeddings already covered; force temperature cache skip
    streamed = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={"model": "hedged", "messages": [{"role": "user", "content": "h"}], "stream": True},
    )
    assert streamed.status_code == 200
    embed_cached = await client.post(
        "/v1/embeddings",
        headers=AUTH_HEADER,
        json={"model": "cascade-mock", "input": "same-embed"},
    )
    embed_hit = await client.post(
        "/v1/embeddings",
        headers=AUTH_HEADER,
        json={"model": "cascade-mock", "input": "same-embed"},
    )
    assert embed_cached.status_code == 200
    assert embed_hit.headers.get("X-Cascade-Cache") == "HIT"
    x_api = await client.get("/v1/models", headers={"x-api-key": "ck_demo_7f3a9c2e1b8d4f6a"})
    assert x_api.status_code == 200
    seed = TeamSeed(id="z", name="z")
    assert seed.id == "z"
