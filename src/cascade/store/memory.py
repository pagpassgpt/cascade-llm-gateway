"""In-memory store with the same atomic semantics as the Redis Lua scripts."""

from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict, deque
from typing import Any

from cascade.ratelimit.bucket import BucketResult, BucketState, refund_tokens, take_tokens, to_micro
from cascade.store.base import BudgetReserveResult, BudgetSnapshot


class MemoryStore:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._buckets: dict[str, BucketState] = {}
        self._budgets: dict[str, dict[str, int]] = {}
        self._kv: dict[str, tuple[str, float | None]] = {}
        self._hashes: dict[str, dict[str, str]] = defaultdict(dict)
        self._lists: dict[str, deque[str]] = defaultdict(deque)
        self._cache: dict[str, tuple[bytes, float]] = {}
        self._counters: dict[str, int] = defaultdict(int)

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        return None

    def _expired(self, expires_at: float | None) -> bool:
        return expires_at is not None and expires_at <= time.time()

    async def token_bucket_take(
        self,
        key: str,
        *,
        capacity: float,
        refill_per_sec: float,
        now_ms: int,
        requested: float,
        ttl_ms: int = 120_000,
    ) -> BucketResult:
        del ttl_ms
        async with self._lock:
            result = take_tokens(
                self._buckets.get(key),
                capacity=capacity,
                refill_per_sec=refill_per_sec,
                now_ms=now_ms,
                requested=requested,
            )
            self._buckets[key] = result.state
            return result

    async def token_bucket_refund(
        self,
        key: str,
        *,
        capacity: float,
        amount: float,
        now_ms: int,
        refill_per_sec: float,
        ttl_ms: int = 120_000,
    ) -> float:
        del ttl_ms
        async with self._lock:
            state = refund_tokens(
                self._buckets.get(key),
                capacity=capacity,
                refill_per_sec=refill_per_sec,
                now_ms=now_ms,
                amount=amount,
            )
            self._buckets[key] = state
            return state.tokens_micro / 1_000_000

    def _budget(self, key: str, hard_limit_micro: int = 0) -> dict[str, int]:
        current = self._budgets.get(key)
        if current is None:
            current = {"spent": 0, "reserved": 0, "limit": hard_limit_micro}
            self._budgets[key] = current
        elif hard_limit_micro:
            current["limit"] = hard_limit_micro
        return current

    async def budget_reserve(self, key: str, amount_micro: int, hard_limit_micro: int) -> BudgetReserveResult:
        if amount_micro < 0:
            raise ValueError("amount_micro must be >= 0")
        async with self._lock:
            budget = self._budget(key, hard_limit_micro)
            spent = budget["spent"]
            reserved = budget["reserved"]
            if spent + reserved + amount_micro > hard_limit_micro:
                snap = BudgetSnapshot(spent, reserved, hard_limit_micro)
                return BudgetReserveResult(False, snap)
            budget["reserved"] = reserved + amount_micro
            budget["limit"] = hard_limit_micro
            snap = BudgetSnapshot(spent, budget["reserved"], hard_limit_micro)
            return BudgetReserveResult(True, snap)

    async def budget_reconcile(self, key: str, reserved_micro: int, actual_micro: int) -> BudgetSnapshot:
        async with self._lock:
            budget = self._budget(key)
            reserved = max(0, budget["reserved"] - reserved_micro)
            spent = max(0, budget["spent"] + actual_micro)
            budget["reserved"] = reserved
            budget["spent"] = spent
            return BudgetSnapshot(spent, reserved, budget.get("limit", 0))

    async def budget_get(self, key: str, hard_limit_micro: int = 0) -> BudgetSnapshot:
        async with self._lock:
            budget = self._budget(key, hard_limit_micro)
            limit = hard_limit_micro or budget.get("limit", 0)
            return BudgetSnapshot(budget["spent"], budget["reserved"], limit)

    async def budget_reset(self, key: str) -> None:
        async with self._lock:
            self._budgets.pop(key, None)

    def _purge_cache(self, now: float) -> None:
        expired = [key for key, (_value, expires_at) in self._cache.items() if expires_at <= now]
        for key in expired:
            self._cache.pop(key, None)

    async def cache_get(self, key: str) -> bytes | None:
        async with self._lock:
            now = time.time()
            self._purge_cache(now)
            item = self._cache.get(key)
            if item is None:
                return None
            value, expires_at = item
            if expires_at <= now:
                self._cache.pop(key, None)
                return None
            return value

    async def cache_set(self, key: str, value: bytes, ttl_seconds: int) -> None:
        async with self._lock:
            now = time.time()
            self._purge_cache(now)
            self._cache[key] = (value, now + max(1, ttl_seconds))

    async def cache_delete(self, key: str) -> None:
        async with self._lock:
            self._cache.pop(key, None)

    async def kv_get(self, key: str) -> str | None:
        async with self._lock:
            item = self._kv.get(key)
            if item is None:
                return None
            value, expires_at = item
            if self._expired(expires_at):
                self._kv.pop(key, None)
                return None
            return value

    async def kv_set(self, key: str, value: str, ttl_seconds: int | None = None) -> None:
        async with self._lock:
            expires = None if ttl_seconds is None else time.time() + ttl_seconds
            self._kv[key] = (value, expires)

    async def kv_setnx(self, key: str, value: str, ttl_seconds: int) -> bool:
        async with self._lock:
            item = self._kv.get(key)
            if item is not None:
                _current, expires_at = item
                if not self._expired(expires_at):
                    return False
            self._kv[key] = (value, time.time() + max(1, ttl_seconds))
            return True

    async def kv_delete(self, key: str) -> None:
        async with self._lock:
            self._kv.pop(key, None)

    async def hash_get(self, key: str, field: str) -> str | None:
        async with self._lock:
            return self._hashes.get(key, {}).get(field)

    async def hash_set(self, key: str, field: str, value: str) -> None:
        async with self._lock:
            self._hashes[key][field] = value

    async def hash_getall(self, key: str) -> dict[str, str]:
        async with self._lock:
            return dict(self._hashes.get(key, {}))

    async def hash_delete(self, key: str, field: str) -> None:
        async with self._lock:
            self._hashes.get(key, {}).pop(field, None)

    async def list_push(self, key: str, value: str, maxlen: int) -> None:
        async with self._lock:
            bucket = self._lists[key]
            bucket.appendleft(value)
            while len(bucket) > maxlen:
                bucket.pop()

    async def list_range(self, key: str, start: int = 0, end: int = -1) -> list[str]:
        async with self._lock:
            items = list(self._lists.get(key, ()))
            if end == -1:
                return items[start:]
            return items[start : end + 1]

    async def incr(self, key: str, amount: int = 1) -> int:
        async with self._lock:
            self._counters[key] += amount
            return self._counters[key]

    async def get_json(self, key: str) -> Any | None:
        raw = await self.kv_get(key)
        if raw is None:
            return None
        return json.loads(raw)

    async def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        await self.kv_set(key, json.dumps(value, separators=(",", ":")), ttl_seconds)

    def peek_bucket_tokens(self, key: str) -> float | None:
        state = self._buckets.get(key)
        if state is None:
            return None
        return state.tokens_micro / 1_000_000

    def debug_capacity_micro(self, capacity: float) -> int:
        return to_micro(capacity)
