"""Adaptive circuit breaker: Closed -> Open -> Half-Open."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

from cascade.clock import Clock, SystemClock
from cascade.settings import CircuitBreakerConfig


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitSnapshot:
    key: str
    state: CircuitState
    failures: int
    successes: int
    requests: int
    failure_rate: float
    opened_at: float | None
    half_open_probes: int
    half_open_successes: int


@dataclass
class _WindowEvent:
    ts: float
    success: bool


@dataclass
class CircuitBreaker:
    key: str
    config: CircuitBreakerConfig
    clock: Clock
    state: CircuitState = CircuitState.CLOSED
    opened_at: float | None = None
    half_open_probes: int = 0
    half_open_successes: int = 0
    events: deque[_WindowEvent] = field(default_factory=deque)

    def _prune(self, now: float) -> None:
        cutoff = now - self.config.window_seconds
        while self.events and self.events[0].ts < cutoff:
            self.events.popleft()

    def _counts(self, now: float) -> tuple[int, int, int]:
        self._prune(now)
        successes = sum(1 for event in self.events if event.success)
        failures = sum(1 for event in self.events if not event.success)
        return successes, failures, successes + failures

    def snapshot(self) -> CircuitSnapshot:
        now = self.clock.monotonic()
        successes, failures, total = self._counts(now)
        rate = (failures / total) if total else 0.0
        return CircuitSnapshot(
            key=self.key,
            state=self.state,
            failures=failures,
            successes=successes,
            requests=total,
            failure_rate=rate,
            opened_at=self.opened_at,
            half_open_probes=self.half_open_probes,
            half_open_successes=self.half_open_successes,
        )

    def allow(self) -> bool:
        now = self.clock.monotonic()
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            if self.opened_at is None:
                self.opened_at = now
            if now - self.opened_at >= self.config.recovery_timeout_seconds:
                self.state = CircuitState.HALF_OPEN
                self.half_open_probes = 0
                self.half_open_successes = 0
            else:
                return False
        if self.state == CircuitState.HALF_OPEN:
            if self.half_open_probes >= self.config.half_open_max_probes:
                return False
            self.half_open_probes += 1
            return True
        return True

    def record_success(self) -> None:
        now = self.clock.monotonic()
        if self.state == CircuitState.HALF_OPEN:
            self.half_open_successes += 1
            if self.half_open_successes >= self.config.half_open_successes:
                self._close()
            return
        self.events.append(_WindowEvent(now, True))
        self._prune(now)

    def record_failure(self) -> None:
        now = self.clock.monotonic()
        if self.state == CircuitState.HALF_OPEN:
            self._open(now)
            return
        self.events.append(_WindowEvent(now, False))
        successes, failures, total = self._counts(now)
        del successes
        if total >= self.config.min_requests:
            rate = failures / total
            if rate >= self.config.failure_threshold:
                self._open(now)

    def reset(self) -> None:
        self._close()
        self.events.clear()

    def _open(self, now: float) -> None:
        self.state = CircuitState.OPEN
        self.opened_at = now
        self.half_open_probes = 0
        self.half_open_successes = 0

    def _close(self) -> None:
        self.state = CircuitState.CLOSED
        self.opened_at = None
        self.half_open_probes = 0
        self.half_open_successes = 0


class CircuitRegistry:
    def __init__(self, config: CircuitBreakerConfig, clock: Clock | None = None) -> None:
        self.config = config
        self.clock = clock or SystemClock()
        self._breakers: dict[str, CircuitBreaker] = {}
        self._lock = asyncio.Lock()

    def _get(self, key: str) -> CircuitBreaker:
        breaker = self._breakers.get(key)
        if breaker is None:
            breaker = CircuitBreaker(key=key, config=self.config, clock=self.clock)
            self._breakers[key] = breaker
        return breaker

    async def allow(self, key: str) -> bool:
        async with self._lock:
            return self._get(key).allow()

    async def record_success(self, key: str) -> None:
        async with self._lock:
            self._get(key).record_success()

    async def record_failure(self, key: str) -> None:
        async with self._lock:
            self._get(key).record_failure()

    async def reset(self, key: str) -> None:
        async with self._lock:
            self._get(key).reset()

    async def reset_all(self) -> None:
        async with self._lock:
            for breaker in self._breakers.values():
                breaker.reset()

    async def snapshots(self) -> list[CircuitSnapshot]:
        async with self._lock:
            return [breaker.snapshot() for breaker in self._breakers.values()]

    async def snapshot(self, key: str) -> CircuitSnapshot:
        async with self._lock:
            return self._get(key).snapshot()

    def state_code(self, state: CircuitState) -> int:
        return {CircuitState.CLOSED: 0, CircuitState.HALF_OPEN: 1, CircuitState.OPEN: 2}[state]
