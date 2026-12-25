"""Circuit breaker state machine tests."""

from __future__ import annotations

from cascade.clock import FrozenClock
from cascade.resilience.circuit_breaker import CircuitBreaker, CircuitRegistry, CircuitState
from cascade.settings import CircuitBreakerConfig


def _breaker(clock: FrozenClock) -> CircuitBreaker:
    config = CircuitBreakerConfig(
        failure_threshold=0.5,
        min_requests=4,
        window_seconds=10,
        recovery_timeout_seconds=2,
        half_open_max_probes=2,
        half_open_successes=2,
    )
    return CircuitBreaker(key="p:m", config=config, clock=clock)


def test_opens_after_failure_threshold() -> None:
    clock = FrozenClock()
    breaker = _breaker(clock)
    for _ in range(2):
        breaker.record_success()
    for _ in range(2):
        breaker.record_failure()
    assert breaker.state == CircuitState.OPEN
    assert breaker.allow() is False


def test_half_open_then_close() -> None:
    clock = FrozenClock()
    breaker = _breaker(clock)
    for _ in range(4):
        breaker.record_failure()
    assert breaker.state == CircuitState.OPEN
    clock.advance(2.1)
    assert breaker.allow() is True
    assert breaker.state == CircuitState.HALF_OPEN
    breaker.record_success()
    assert breaker.allow() is True
    breaker.record_success()
    assert breaker.state == CircuitState.CLOSED


def test_half_open_failure_reopens() -> None:
    clock = FrozenClock()
    breaker = _breaker(clock)
    for _ in range(4):
        breaker.record_failure()
    clock.advance(2.1)
    assert breaker.allow() is True
    breaker.record_failure()
    assert breaker.state == CircuitState.OPEN


def test_reset_closes_circuit() -> None:
    clock = FrozenClock()
    breaker = _breaker(clock)
    for _ in range(4):
        breaker.record_failure()
    breaker.reset()
    assert breaker.state == CircuitState.CLOSED
    assert breaker.allow() is True


async def test_registry_isolation() -> None:
    clock = FrozenClock()
    registry = CircuitRegistry(
        CircuitBreakerConfig(min_requests=2, failure_threshold=0.5, recovery_timeout_seconds=1),
        clock,
    )
    await registry.record_failure("a")
    await registry.record_failure("a")
    assert (await registry.snapshot("a")).state == CircuitState.OPEN
    assert await registry.allow("b") is True
    await registry.reset("a")
    assert (await registry.snapshot("a")).state == CircuitState.CLOSED
