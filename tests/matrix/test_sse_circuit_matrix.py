"""SSE fuzz-style matrix and circuit-breaker sequence matrix."""

from __future__ import annotations

import pytest

from cascade.clock import FrozenClock
from cascade.resilience.circuit_breaker import CircuitBreaker, CircuitState
from cascade.settings import CircuitBreakerConfig
from cascade.streaming.sse import SSEDecoder, encode_sse, iter_sse_events

PAYLOADS = [f'{{"i":{i},"t":"tok{i}"}}' for i in range(80)]
SPLIT_POINTS = [1, 2, 3, 5, 8, 13]


@pytest.mark.parametrize("payload", PAYLOADS)
@pytest.mark.parametrize("split", SPLIT_POINTS)
def test_sse_split_invariance(payload: str, split: int) -> None:
    encoded = encode_sse(payload)
    decoder = SSEDecoder()
    events = []
    idx = min(split, max(1, len(encoded) - 1))
    events.extend(decoder.feed(encoded[:idx]))
    events.extend(decoder.feed(encoded[idx:]))
    events.extend(decoder.flush())
    assert events
    assert events[0].data == payload
    roundtrip = list(iter_sse_events(encoded))
    assert roundtrip[0].data == payload


SEQUENCES = []
for mask in range(256):
    seq = tuple(bool(mask & (1 << bit)) for bit in range(8))
    SEQUENCES.append(seq)


@pytest.mark.parametrize("sequence", SEQUENCES)
@pytest.mark.parametrize("threshold", [0.5, 0.75])
def test_circuit_sequence_invariants(sequence: tuple[bool, ...], threshold: float) -> None:
    clock = FrozenClock()
    breaker = CircuitBreaker(
        key="x",
        config=CircuitBreakerConfig(
            failure_threshold=threshold,
            min_requests=4,
            window_seconds=60,
            recovery_timeout_seconds=5,
            half_open_max_probes=2,
            half_open_successes=2,
        ),
        clock=clock,
    )
    for success in sequence:
        if breaker.state == CircuitState.OPEN:
            assert breaker.allow() is False
            clock.advance(5.1)
        allowed = breaker.allow()
        if not allowed:
            continue
        if success:
            breaker.record_success()
        else:
            breaker.record_failure()
        snap = breaker.snapshot()
        assert snap.state in {CircuitState.CLOSED, CircuitState.OPEN, CircuitState.HALF_OPEN}
        assert 0.0 <= snap.failure_rate <= 1.0
        assert snap.requests == snap.failures + snap.successes
