"""Regression tests for audit findings: tenancy, refill, coalescing, streams, compaction."""

from __future__ import annotations

import asyncio
import itertools
import json
import random

import pytest
from httpx import ASGITransport, AsyncClient
from tests.conftest import fast_config

from cascade.app import create_app
from cascade.budget.tokens import estimate_prompt_tokens
from cascade.guardrails.pii import PiiFinding
from cascade.guardrails.vault import PiiVault
from cascade.routing.bandit import BanditRouter
from cascade.routing.context import compact_messages
from cascade.routing.singleflight import DistributedSingleflight
from cascade.settings import BanditConfig, GuardrailConfig, RouteConfig, RouteTarget, Settings, TeamSeed
from cascade.store.memory import MemoryStore
from cascade.streaming.continuation import PrefixFilter
from cascade.streaming.rehydrate import StreamRehydrator
from cascade.streaming.sse import iter_sse_events


async def test_memory_refund_preserves_idle_refill() -> None:
    store = MemoryStore()
    await store.token_bucket_take("rpm", capacity=10, refill_per_sec=1.0, now_ms=0, requested=10)
    remaining = await store.token_bucket_refund("rpm", capacity=10, amount=0, now_ms=5_000, refill_per_sec=1.0)
    assert remaining == pytest.approx(5.0)
    taken = await store.token_bucket_take("rpm", capacity=10, refill_per_sec=1.0, now_ms=5_000, requested=1)
    assert taken.allowed
    assert taken.remaining == pytest.approx(4.0)


async def test_exact_cache_is_isolated_by_team() -> None:
    cfg = fast_config()
    cfg.teams = [
        TeamSeed(
            id="team_a",
            name="A",
            demo_key="ck_team_a_key_aaaaaaaa",
            allowed_models=["*"],
            hard_budget_usd=50,
            soft_budget_usd=25,
        ),
        TeamSeed(
            id="team_b",
            name="B",
            demo_key="ck_team_b_key_bbbbbbbb",
            allowed_models=["*"],
            hard_budget_usd=50,
            soft_budget_usd=25,
        ),
    ]
    app = create_app(
        Settings(store="memory", demo_mode=True, pricing_path="config/pricing.yaml", tracing_enabled=False),
        store=MemoryStore(),
        file_config=cfg,
    )
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            payload = {
                "model": "cascade-mock",
                "messages": [{"role": "user", "content": "shared prompt"}],
                "temperature": 0,
            }
            first = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer ck_team_a_key_aaaaaaaa"},
                json=payload,
            )
            second = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer ck_team_b_key_bbbbbbbb"},
                json=payload,
            )
            replay = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer ck_team_a_key_aaaaaaaa"},
                json=payload,
            )
    assert first.status_code == 200
    assert first.headers["X-Cascade-Cache"] == "MISS"
    assert second.status_code == 200
    assert second.headers["X-Cascade-Cache"] == "MISS"
    assert second.headers["X-Cascade-Team"] == "team_b"
    assert replay.headers["X-Cascade-Cache"] == "HIT"


async def test_distributed_singleflight_rereads_result_after_lock_release() -> None:
    class DelayedResultStore(MemoryStore):
        async def kv_get(self, key: str) -> str | None:
            value = await super().kv_get(key)
            if key.startswith("sf:res:") and value is None:
                await asyncio.sleep(0.02)
            return value

    store = DelayedResultStore()
    calls = {"n": 0}

    async def factory() -> dict[str, int]:
        calls["n"] += 1
        await asyncio.sleep(0.01)
        return {"n": calls["n"]}

    left = DistributedSingleflight(store, ttl_seconds=2, poll_seconds=0.001)
    right = DistributedSingleflight(store, ttl_seconds=2, poll_seconds=0.001)
    first, second = await asyncio.gather(left.do("k", factory), right.do("k", factory))
    assert calls["n"] == 1
    assert first[0] == second[0] == {"n": 1}


def test_compaction_hard_cap_keeps_system_and_latest_user() -> None:
    messages = [
        {"role": "system", "content": "You are a helpful assistant with a long system prompt " + ("S" * 400)},
        {"role": "user", "content": "first " + ("U" * 400)},
        {"role": "assistant", "content": "reply " + ("A" * 400)},
        {"role": "user", "content": "latest question " + ("L" * 400)},
    ]
    compacted, changed = compact_messages(messages, max_tokens=8)
    assert changed
    assert compacted[0]["role"] == "system"
    assert compacted[-1]["role"] == "user"
    assert compacted[0]["content"]
    assert compacted[-1]["content"]
    for left, right in itertools.pairwise(compacted):
        if left["role"] != "system":
            assert left["role"] != right["role"]


def test_compaction_repairs_consecutive_user_turns() -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "one " + ("detail " * 80)},
        {"role": "user", "content": "two " + ("detail " * 80)},
        {"role": "assistant", "content": "reply " + ("more " * 80)},
        {"role": "user", "content": "final"},
    ]
    compacted, changed = compact_messages(messages, max_tokens=40, keep_recent=4)
    assert changed
    roles = [message["role"] for message in compacted]
    assert roles[0] == "system"
    assert roles[-1] == "user"
    for left, right in itertools.pairwise(roles):
        if left != "system":
            assert left != right
    assert estimate_prompt_tokens(compacted) <= 40
    assert compacted[-1]["content"] == "final"


def test_rehydrator_holds_partial_placeholder_at_end_of_stream() -> None:
    vault = PiiVault()
    vault.placeholder_for(PiiFinding("email", "a@b.com", 0, 7))
    rehydrator = StreamRehydrator(vault)
    emitted = rehydrator.feed("Hello <EM") + rehydrator.feed("AIL_1") + rehydrator.feed("> world <EMAIL_")
    assert emitted == "Hello a@b.com world "
    assert rehydrator.flush() == "<EMAIL_"


def test_prefix_filter_flush_emits_divergent_tail() -> None:
    filt = PrefixFilter("Cascade mock")
    assert filt.feed("Cascade ") == ""
    assert filt.flush() == ""
    fresh = PrefixFilter("Cascade mock")
    assert fresh.feed("brand") == "brand"
    held = PrefixFilter("abc")
    held.seen = "ab"
    held.done = False
    assert held.flush() == ""


def test_bandit_reconverges_after_latency_shift() -> None:
    router = BanditRouter(
        BanditConfig(epsilon=0.0, explore_unseen=False, algorithm="ucb1", decay=0.9),
        rng=random.Random(3),
    )
    route = RouteConfig(
        alias="bandit-adaptive",
        strategy="bandit",
        bandit_epsilon=0.0,
        targets=[
            RouteTarget(provider="alpha", model="m", cost_weight=1.0),
            RouteTarget(provider="beta", model="m", cost_weight=1.0),
        ],
    )
    alpha, beta = route.targets
    for _ in range(20):
        router.observe(alpha, success=True, latency_ms=20)
        router.observe(beta, success=True, latency_ms=400)
    assert router.order(route)[0].provider == "alpha"
    for _ in range(30):
        router.observe(alpha, success=True, latency_ms=900)
        router.observe(beta, success=True, latency_ms=15)
    wins = sum(1 for _ in range(20) if router.order(route)[0].provider == "beta")
    assert wins >= 16


async def test_vault_state_does_not_leak_across_requests() -> None:
    cfg = fast_config()
    cfg.guardrails = GuardrailConfig(pii_redaction=True, pii_mode="vault")
    app = create_app(
        Settings(store="memory", demo_mode=True, pricing_path="config/pricing.yaml", tracing_enabled=False),
        store=MemoryStore(),
        file_config=cfg,
    )
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            first = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer ck_demo_7f3a9c2e1b8d4f6a"},
                json={
                    "model": "cascade-mock",
                    "messages": [{"role": "user", "content": "mail alice@example.com"}],
                    "temperature": 0,
                },
            )
            second = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer ck_demo_7f3a9c2e1b8d4f6a"},
                json={
                    "model": "cascade-mock",
                    "messages": [{"role": "user", "content": "mail bob@example.com"}],
                    "temperature": 0,
                },
            )
    assert first.status_code == 200
    assert second.status_code == 200
    first_text = first.json()["choices"][0]["message"]["content"]
    second_text = second.json()["choices"][0]["message"]["content"]
    assert "alice@example.com" in first_text
    assert "bob@example.com" not in first_text
    assert "bob@example.com" in second_text
    assert "alice@example.com" not in second_text


async def test_stream_passes_tool_calls_and_done() -> None:
    app = create_app(
        Settings(store="memory", demo_mode=True, pricing_path="config/pricing.yaml", tracing_enabled=False),
        store=MemoryStore(),
        file_config=fast_config(),
    )
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer ck_demo_7f3a9c2e1b8d4f6a"},
                json={
                    "model": "cascade-mock",
                    "stream": True,
                    "messages": [{"role": "user", "content": "please use the tool"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {"name": "lookup", "parameters": {"type": "object"}},
                        }
                    ],
                    "tool_choice": "auto",
                },
            )
    assert response.status_code == 200
    assert "data: [DONE]" in response.text
    arguments = ""
    saw_tool = False
    for event in iter_sse_events(response.text):
        if event.is_done or not event.data:
            continue
        payload = json.loads(event.data)
        delta = (payload.get("choices") or [{}])[0].get("delta") or {}
        for call in delta.get("tool_calls") or []:
            saw_tool = True
            arguments += str((call.get("function") or {}).get("arguments") or "")
    assert saw_tool
    assert "please use the tool" in arguments


async def test_vault_tokenizes_tool_call_arguments_and_rehydrates_stream() -> None:
    cfg = fast_config()
    cfg.guardrails = GuardrailConfig(pii_redaction=True, pii_mode="vault")
    app = create_app(
        Settings(store="memory", demo_mode=True, pricing_path="config/pricing.yaml", tracing_enabled=False),
        store=MemoryStore(),
        file_config=cfg,
    )
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            history = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer ck_demo_7f3a9c2e1b8d4f6a"},
                json={
                    "model": "cascade-mock",
                    "messages": [
                        {"role": "user", "content": "lookup"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup",
                                        "arguments": '{"email":"hidden@example.com"}',
                                    },
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                        {"role": "user", "content": "thanks"},
                    ],
                    "temperature": 0.4,
                },
            )
            stream = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer ck_demo_7f3a9c2e1b8d4f6a"},
                json={
                    "model": "cascade-mock",
                    "stream": True,
                    "messages": [{"role": "user", "content": "please use the tool for hidden@example.com"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {"name": "lookup", "parameters": {"type": "object"}},
                        }
                    ],
                },
            )
    assert history.status_code == 200
    assert stream.status_code == 200
    assert "hidden@example.com" in stream.text
    assert "<EMAIL_1>" not in stream.text
    assert "data: [DONE]" in stream.text


async def test_admin_rejects_missing_and_wrong_tokens(client) -> None:
    missing = await client.get("/admin/status")
    wrong = await client.get("/admin/status", headers={"Authorization": "Bearer nope"})
    assert missing.status_code in {401, 403}
    assert wrong.status_code in {401, 403}
