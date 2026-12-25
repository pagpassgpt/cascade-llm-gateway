"""Redis-backed store using atomic Lua scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from redis.asyncio import Redis

from cascade.ratelimit.bucket import MICRO, BucketResult, BucketState, to_micro
from cascade.store.base import BudgetReserveResult, BudgetSnapshot

_LUA_DIR = Path(__file__).resolve().parent / "lua"


def _read_lua(name: str) -> str:
    return (_LUA_DIR / name).read_text(encoding="utf-8")


def _as_bytes(value: bytes | str) -> bytes:
    return value if isinstance(value, bytes) else value.encode("utf-8")


def _as_str(value: bytes | str) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else value


class RedisStore:
    def __init__(self, url: str) -> None:
        self._redis: Redis = Redis.from_url(url, decode_responses=False)
        self._token_bucket = self._redis.register_script(_read_lua("token_bucket.lua"))
        self._token_refund = self._redis.register_script(_read_lua("token_bucket_refund.lua"))
        self._budget_reserve = self._redis.register_script(_read_lua("budget_reserve.lua"))
        self._budget_reconcile = self._redis.register_script(_read_lua("budget_reconcile.lua"))

    async def ping(self) -> bool:
        return bool(await self._redis.ping())

    async def close(self) -> None:
        close = getattr(self._redis, "aclose", None)
        if close is not None:
            await close()
        else:
            await self._redis.close()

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
        capacity_micro = to_micro(capacity)
        requested_micro = to_micro(requested)
        refill_micro = to_micro(refill_per_sec)
        raw = await self._token_bucket(
            keys=[f"tb:{key}"],
            args=[capacity_micro, refill_micro, now_ms, requested_micro, ttl_ms],
        )
        allowed = int(raw[0]) == 1
        remaining = int(raw[1])
        retry_after = int(raw[2])
        cap = int(raw[3])
        return BucketResult(
            allowed=allowed,
            remaining_micro=remaining,
            retry_after_ms=retry_after,
            capacity_micro=cap,
            state=BucketState(tokens_micro=remaining, ts_ms=now_ms),
        )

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
        raw = await self._token_refund(
            keys=[f"tb:{key}"],
            args=[to_micro(capacity), to_micro(amount), now_ms, ttl_ms, to_micro(refill_per_sec)],
        )
        return int(raw[0]) / MICRO

    async def budget_reserve(self, key: str, amount_micro: int, hard_limit_micro: int) -> BudgetReserveResult:
        raw = await self._budget_reserve(
            keys=[f"bd:{key}"],
            args=[amount_micro, hard_limit_micro],
        )
        allowed = int(raw[0]) == 1
        snap = BudgetSnapshot(int(raw[1]), int(raw[2]), int(raw[3]))
        return BudgetReserveResult(allowed, snap)

    async def budget_reconcile(self, key: str, reserved_micro: int, actual_micro: int) -> BudgetSnapshot:
        raw = await self._budget_reconcile(
            keys=[f"bd:{key}"],
            args=[reserved_micro, actual_micro],
        )
        limit_raw = await self._redis.hget(f"bd:{key}", "limit")
        limit = int(limit_raw) if limit_raw is not None else 0
        return BudgetSnapshot(int(raw[0]), int(raw[1]), limit)

    async def budget_get(self, key: str, hard_limit_micro: int = 0) -> BudgetSnapshot:
        data = await self._redis.hgetall(f"bd:{key}")
        decoded = {_as_str(k): _as_str(v) for k, v in data.items()} if data else {}
        spent = int(float(decoded.get("spent", "0")))
        reserved = int(float(decoded.get("reserved", "0")))
        limit = hard_limit_micro or int(float(decoded.get("limit", "0")))
        return BudgetSnapshot(spent, reserved, limit)

    async def budget_reset(self, key: str) -> None:
        await self._redis.delete(f"bd:{key}")

    async def cache_get(self, key: str) -> bytes | None:
        value = await self._redis.get(f"cache:{key}")
        if value is None:
            return None
        return _as_bytes(value)

    async def cache_set(self, key: str, value: bytes, ttl_seconds: int) -> None:
        await self._redis.set(f"cache:{key}", value, ex=max(1, ttl_seconds))

    async def cache_delete(self, key: str) -> None:
        await self._redis.delete(f"cache:{key}")

    async def kv_get(self, key: str) -> str | None:
        value = await self._redis.get(f"kv:{key}")
        if value is None:
            return None
        return _as_str(value)

    async def kv_set(self, key: str, value: str, ttl_seconds: int | None = None) -> None:
        if ttl_seconds is None:
            await self._redis.set(f"kv:{key}", value)
        else:
            await self._redis.set(f"kv:{key}", value, ex=ttl_seconds)

    async def kv_setnx(self, key: str, value: str, ttl_seconds: int) -> bool:
        stored = await self._redis.set(f"kv:{key}", value, ex=max(1, ttl_seconds), nx=True)
        return bool(stored)

    async def kv_delete(self, key: str) -> None:
        await self._redis.delete(f"kv:{key}")

    async def hash_get(self, key: str, field: str) -> str | None:
        value = await self._redis.hget(f"h:{key}", field)
        if value is None:
            return None
        return _as_str(value)

    async def hash_set(self, key: str, field: str, value: str) -> None:
        await self._redis.hset(f"h:{key}", field, value)

    async def hash_getall(self, key: str) -> dict[str, str]:
        data = await self._redis.hgetall(f"h:{key}")
        out: dict[str, str] = {}
        for field, value in data.items():
            f = _as_str(field)
            v = _as_str(value)
            out[f] = v
        return out

    async def hash_delete(self, key: str, field: str) -> None:
        await self._redis.hdel(f"h:{key}", field)

    async def list_push(self, key: str, value: str, maxlen: int) -> None:
        pipe = self._redis.pipeline()
        pipe.lpush(f"l:{key}", value)
        pipe.ltrim(f"l:{key}", 0, max(0, maxlen - 1))
        await pipe.execute()

    async def list_range(self, key: str, start: int = 0, end: int = -1) -> list[str]:
        values = await self._redis.lrange(f"l:{key}", start, end)
        out: list[str] = []
        for value in values:
            out.append(_as_str(value))
        return out

    async def incr(self, key: str, amount: int = 1) -> int:
        return int(await self._redis.incrby(f"c:{key}", amount))

    async def get_json(self, key: str) -> Any | None:
        raw = await self.kv_get(key)
        if raw is None:
            return None
        return json.loads(raw)

    async def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        await self.kv_set(key, json.dumps(value, separators=(",", ":")), ttl_seconds)


# Silence unused import if type checkers look at MICRO usage via bucket helpers.
_ = MICRO
