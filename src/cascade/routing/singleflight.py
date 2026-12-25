"""Coalesce identical in-flight deterministic requests, locally and across replicas."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from cascade.store.base import Store

T = TypeVar("T")


class Singleflight:
    def __init__(self) -> None:
        self._inflight: dict[str, asyncio.Future[object]] = {}
        self._lock = asyncio.Lock()
        self.leaders = 0
        self.coalesced = 0

    async def do(self, key: str | None, factory: Callable[[], Awaitable[T]]) -> tuple[T, bool]:
        """Return (result, coalesced). Waiters receive a deep copy of the leader result."""
        if key is None:
            return await factory(), False

        async with self._lock:
            existing = self._inflight.get(key)
            if existing is not None:
                self.coalesced += 1
                waiter = True
                future = existing
            else:
                future = asyncio.get_running_loop().create_future()
                self._inflight[key] = future
                self.leaders += 1
                waiter = False

        if waiter:
            result = await future
            return copy.deepcopy(result), True  # type: ignore[return-value]

        # Yield once so concurrent callers can attach before the leader starts work.
        await asyncio.sleep(0)
        try:
            result = await factory()
        except Exception as exc:
            if not future.done():
                future.set_exception(exc)
                # Mark the exception retrieved so a leader-only failure is not logged as lost.
                future.exception()
            raise
        else:
            if not future.done():
                future.set_result(result)
            return result, False
        finally:
            async with self._lock:
                current = self._inflight.get(key)
                if current is future:
                    self._inflight.pop(key, None)

    def stats(self) -> dict[str, int]:
        return {
            "leaders": self.leaders,
            "coalesced": self.coalesced,
            "inflight": len(self._inflight),
        }


class DistributedSingleflight:
    """Process-local coalescing plus a store lock so replicas share one upstream call."""

    def __init__(self, store: Store, *, ttl_seconds: int = 30, poll_seconds: float = 0.01) -> None:
        self.store = store
        self.local = Singleflight()
        self.ttl_seconds = ttl_seconds
        self.poll_seconds = poll_seconds
        self.remote_coalesced = 0

    async def do(
        self,
        key: str | None,
        factory: Callable[[], Awaitable[dict[str, Any]]],
    ) -> tuple[dict[str, Any], bool]:
        if key is None:
            return await factory(), False

        async def leader() -> dict[str, Any]:
            return await self._distributed(key, factory)

        remote_before = self.remote_coalesced
        result, coalesced = await self.local.do(key, leader)
        return result, coalesced or self.remote_coalesced > remote_before

    def _mark_remote_coalesced(self) -> None:
        self.remote_coalesced += 1
        self.local.coalesced += 1

    async def _load_result(self, result_key: str) -> dict[str, Any] | None:
        cached = await self.store.kv_get(result_key)
        if cached is None:
            return None
        loaded = json.loads(cached)
        return loaded if isinstance(loaded, dict) else None

    async def _run_leader(
        self,
        lock_key: str,
        result_key: str,
        factory: Callable[[], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        try:
            existing = await self._load_result(result_key)
            if existing is not None:
                self._mark_remote_coalesced()
                return existing
            result = await factory()
            await self.store.kv_set(result_key, json.dumps(result, separators=(",", ":")), self.ttl_seconds)
            return result
        finally:
            await self.store.kv_delete(lock_key)

    async def _distributed(self, key: str, factory: Callable[[], Awaitable[dict[str, Any]]]) -> dict[str, Any]:
        result_key = f"sf:res:{key}"
        lock_key = f"sf:lock:{key}"
        won = await self.store.kv_setnx(lock_key, "1", self.ttl_seconds)
        if won:
            return await self._run_leader(lock_key, result_key, factory)
        deadline = asyncio.get_running_loop().time() + self.ttl_seconds
        while asyncio.get_running_loop().time() < deadline:
            loaded = await self._load_result(result_key)
            if loaded is not None:
                self._mark_remote_coalesced()
                return loaded
            lock_alive = await self.store.kv_get(lock_key)
            if lock_alive is None:
                # Re-read after the lock disappears. The leader writes the result
                # before deleting the lock, so a stale miss must not recompute.
                loaded = await self._load_result(result_key)
                if loaded is not None:
                    self._mark_remote_coalesced()
                    return loaded
                won = await self.store.kv_setnx(lock_key, "1", self.ttl_seconds)
                if won:
                    return await self._run_leader(lock_key, result_key, factory)
            await asyncio.sleep(self.poll_seconds)
        # Leader disappeared and no waiter could take the lock; compute locally.
        return await factory()

    def stats(self) -> dict[str, int]:
        snapshot = self.local.stats()
        snapshot["remote_coalesced"] = self.remote_coalesced
        return snapshot
