"""Clock, hashing, settings, metrics, tracing, and hedging unit tests."""

from __future__ import annotations

import asyncio

import pytest

from cascade.clock import FrozenClock, SystemClock
from cascade.hashing import constant_time_equals, hash_api_key
from cascade.observability.metrics import Metrics
from cascade.observability.tracing import setup_tracing, span
from cascade.routing.hedging import hedge_await
from cascade.settings import Settings, default_file_config, load_yaml
from cascade.store.memory import MemoryStore


def test_clocks() -> None:
    frozen = FrozenClock(start=100.0)
    frozen.advance(2.5)
    assert frozen.time() == pytest.approx(102.5)
    assert frozen.time_ms() == 102500
    frozen.set(200.0)
    assert frozen.time() == 200.0
    with pytest.raises(ValueError):
        frozen.advance(-1)
    system = SystemClock()
    assert system.time() > 0
    assert system.monotonic() >= 0


def test_hashing() -> None:
    digest = hash_api_key("secret")
    assert digest == hash_api_key("secret")
    assert constant_time_equals("abc", "abc")
    assert not constant_time_equals("abc", "abd")


def test_settings_and_yaml() -> None:
    settings = Settings()
    assert settings.port == 8080
    config = default_file_config()
    assert config.routes
    loaded = settings.load_file_config()
    assert loaded.providers
    assert load_yaml("config/pricing.yaml")["version"]
    assert load_yaml("missing.yaml") == {}


def test_metrics_render() -> None:
    metrics = Metrics()
    metrics.requests.labels("r", "m", "t", "200", "false").inc()
    payload, content_type = metrics.render()
    assert b"cascade_requests_total" in payload
    assert "text/plain" in content_type


def test_tracing_noop() -> None:
    setup_tracing(Settings(tracing_enabled=False))
    with span("test", team="t") as current:
        assert current is None


async def test_hedge_primary_wins() -> None:
    async def primary() -> str:
        await asyncio.sleep(0.001)
        return "p"

    async def secondary() -> str:
        await asyncio.sleep(0.05)
        return "s"

    result, winner, hedged = await hedge_await(primary, secondary, hedge_after_s=0.2)
    assert result == "p"
    assert winner == "primary"
    assert hedged is False


async def test_hedge_secondary_on_primary_failure() -> None:
    async def primary() -> str:
        raise RuntimeError("down")

    async def secondary() -> str:
        return "s"

    result, winner, hedged = await hedge_await(primary, secondary, hedge_after_s=0.2)
    assert result == "s"
    assert winner == "secondary"
    assert hedged is False


async def test_hedge_races_slow_primary() -> None:
    async def primary() -> str:
        await asyncio.sleep(0.08)
        return "p"

    async def secondary() -> str:
        await asyncio.sleep(0.01)
        return "s"

    result, winner, hedged = await hedge_await(primary, secondary, hedge_after_s=0.02)
    assert result in {"p", "s"}
    assert hedged is True
    assert winner in {"primary", "secondary"}


async def test_memory_store_expiry_and_lists() -> None:
    store = MemoryStore()
    await store.kv_set("a", "1", ttl_seconds=1)
    assert await store.kv_get("a") == "1"
    await store.list_push("l", "x", 2)
    await store.list_push("l", "y", 2)
    await store.list_push("l", "z", 2)
    assert await store.list_range("l") == ["z", "y"]
    await store.set_json("j", {"ok": True})
    assert await store.get_json("j") == {"ok": True}
    assert await store.incr("c") == 1
    await store.cache_set("k", b"v", 10)
    assert await store.cache_get("k") == b"v"
    await store.cache_delete("k")
    assert await store.cache_get("k") is None
    await store.close()
    assert await store.ping()
