"""Redis Lua script integration tests."""

from __future__ import annotations

import asyncio
import uuid

import pytest

from cascade.store.redis_store import RedisStore

pytestmark = pytest.mark.redis


async def _store() -> RedisStore:
    store = RedisStore("redis://localhost:6379/0")
    try:
        await store.ping()
    except Exception as exc:
        pytest.skip(f"redis unavailable: {exc}")
    return store


async def test_redis_token_bucket_and_refund() -> None:
    store = await _store()
    key = f"test-{uuid.uuid4().hex}"
    try:
        first = await store.token_bucket_take(key, capacity=3, refill_per_sec=0.0, now_ms=1_000, requested=1)
        assert first.allowed
        second = await store.token_bucket_take(key, capacity=3, refill_per_sec=0.0, now_ms=1_000, requested=1)
        third = await store.token_bucket_take(key, capacity=3, refill_per_sec=0.0, now_ms=1_000, requested=1)
        fourth = await store.token_bucket_take(key, capacity=3, refill_per_sec=0.0, now_ms=1_000, requested=1)
        assert second.allowed and third.allowed
        assert not fourth.allowed
        remaining = await store.token_bucket_refund(key, capacity=3, amount=1, now_ms=1_000, refill_per_sec=0.0)
        assert remaining == pytest.approx(1.0)
    finally:
        await store.close()


async def test_redis_budget_atomicity() -> None:
    store = await _store()
    key = f"budget-{uuid.uuid4().hex}"
    try:

        async def reserve() -> bool:
            result = await store.budget_reserve(key, 400_000, 1_000_000)
            return result.allowed

        outcomes = await asyncio.gather(*[reserve() for _ in range(10)])
        assert sum(1 for item in outcomes if item) == 2
        snap = await store.budget_get(key, 1_000_000)
        assert snap.reserved_micro == 800_000
        recon = await store.budget_reconcile(key, 400_000, 100_000)
        assert recon.spent_micro == 100_000
        assert recon.reserved_micro == 400_000
    finally:
        await store.budget_reset(key)
        await store.close()


async def test_redis_refund_applies_pending_refill() -> None:
    store = await _store()
    key = f"refund-{uuid.uuid4().hex}"
    try:
        drained = await store.token_bucket_take(key, capacity=10, refill_per_sec=1.0, now_ms=0, requested=10)
        assert drained.allowed
        remaining = await store.token_bucket_refund(key, capacity=10, amount=0, now_ms=5_000, refill_per_sec=1.0)
        assert remaining == pytest.approx(5.0)
        taken = await store.token_bucket_take(key, capacity=10, refill_per_sec=1.0, now_ms=5_000, requested=1)
        assert taken.allowed
        assert taken.remaining == pytest.approx(4.0)
    finally:
        await store.close()


async def test_redis_kv_setnx_and_distributed_singleflight() -> None:
    from cascade.routing.singleflight import DistributedSingleflight

    store = await _store()
    key = f"nx-{uuid.uuid4().hex}"
    try:
        assert await store.kv_setnx(key, "1", 5) is True
        assert await store.kv_setnx(key, "1", 5) is False
        left = DistributedSingleflight(store, ttl_seconds=5, poll_seconds=0.001)
        right = DistributedSingleflight(store, ttl_seconds=5, poll_seconds=0.001)
        calls = 0
        gate = asyncio.Event()

        async def factory() -> dict[str, int]:
            nonlocal calls
            calls += 1
            await gate.wait()
            return {"calls": calls}

        task_a = asyncio.create_task(left.do(f"sf-{key}", factory))
        await asyncio.sleep(0.02)
        task_b = asyncio.create_task(right.do(f"sf-{key}", factory))
        await asyncio.sleep(0.02)
        gate.set()
        result_a, _ = await task_a
        result_b, coalesced_b = await task_b
        assert calls == 1
        assert result_a == result_b == {"calls": 1}
        assert coalesced_b is True
    finally:
        await store.kv_delete(key)
        await store.close()


async def test_redis_cache_and_kv() -> None:
    store = await _store()
    key = f"kv-{uuid.uuid4().hex}"
    try:
        await store.cache_set(key, b"hello", 30)
        assert await store.cache_get(key) == b"hello"
        await store.kv_set(key, "v")
        assert await store.kv_get(key) == "v"
        await store.hash_set(key, "a", "1")
        assert await store.hash_get(key, "a") == "1"
        await store.list_push(key, "x", 2)
        await store.list_push(key, "y", 2)
        await store.list_push(key, "z", 2)
        values = await store.list_range(key)
        assert values[0] == "z"
        assert len(values) == 2
    finally:
        await store.cache_delete(key)
        await store.close()
