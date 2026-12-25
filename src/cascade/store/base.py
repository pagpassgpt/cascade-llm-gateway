"""Storage protocol used by rate limits, budgets, cache, and control plane."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from cascade.ratelimit.bucket import BucketResult


@dataclass(frozen=True)
class BudgetSnapshot:
    spent_micro: int
    reserved_micro: int
    limit_micro: int

    @property
    def available_micro(self) -> int:
        return max(0, self.limit_micro - self.spent_micro - self.reserved_micro)


@dataclass(frozen=True)
class BudgetReserveResult:
    allowed: bool
    snapshot: BudgetSnapshot


class Store(Protocol):
    async def ping(self) -> bool: ...

    async def close(self) -> None: ...

    async def token_bucket_take(
        self,
        key: str,
        *,
        capacity: float,
        refill_per_sec: float,
        now_ms: int,
        requested: float,
        ttl_ms: int = 120_000,
    ) -> BucketResult: ...

    async def token_bucket_refund(
        self,
        key: str,
        *,
        capacity: float,
        amount: float,
        now_ms: int,
        refill_per_sec: float,
        ttl_ms: int = 120_000,
    ) -> float: ...

    async def budget_reserve(self, key: str, amount_micro: int, hard_limit_micro: int) -> BudgetReserveResult: ...

    async def budget_reconcile(self, key: str, reserved_micro: int, actual_micro: int) -> BudgetSnapshot: ...

    async def budget_get(self, key: str, hard_limit_micro: int = 0) -> BudgetSnapshot: ...

    async def budget_reset(self, key: str) -> None: ...

    async def cache_get(self, key: str) -> bytes | None: ...

    async def cache_set(self, key: str, value: bytes, ttl_seconds: int) -> None: ...

    async def cache_delete(self, key: str) -> None: ...

    async def kv_get(self, key: str) -> str | None: ...

    async def kv_set(self, key: str, value: str, ttl_seconds: int | None = None) -> None: ...

    async def kv_setnx(self, key: str, value: str, ttl_seconds: int) -> bool: ...

    async def kv_delete(self, key: str) -> None: ...

    async def hash_get(self, key: str, field: str) -> str | None: ...

    async def hash_set(self, key: str, field: str, value: str) -> None: ...

    async def hash_getall(self, key: str) -> dict[str, str]: ...

    async def hash_delete(self, key: str, field: str) -> None: ...

    async def list_push(self, key: str, value: str, maxlen: int) -> None: ...

    async def list_range(self, key: str, start: int = 0, end: int = -1) -> list[str]: ...

    async def incr(self, key: str, amount: int = 1) -> int: ...

    async def get_json(self, key: str) -> Any | None: ...

    async def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> None: ...
