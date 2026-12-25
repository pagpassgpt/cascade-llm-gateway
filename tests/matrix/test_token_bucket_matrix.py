"""Large parametrized matrix for token-bucket invariants."""

from __future__ import annotations

import pytest

from cascade.ratelimit.bucket import BucketState, take_tokens, to_micro

CAPACITIES = list(range(1, 26))
REFILLS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0]
PATTERNS = [
    (0, 1),
    (10, 1),
    (50, 1),
    (100, 2),
    (250, 1),
    (500, 3),
    (1000, 1),
    (0, 0),
]


def _cases() -> list[tuple[int, float, int, int]]:
    cases: list[tuple[int, float, int, int]] = []
    for capacity in CAPACITIES:
        for refill in REFILLS:
            for elapsed, requested in PATTERNS:
                cases.append((capacity, refill, elapsed, requested))
    return cases


CASES = _cases()


@pytest.mark.parametrize(("capacity", "refill", "elapsed", "requested"), CASES)
def test_token_bucket_invariants(capacity: int, refill: float, elapsed: int, requested: int) -> None:
    state: BucketState | None = None
    now = 0
    for step in range(6):
        now += elapsed
        want = float(min(requested, capacity) if requested else 0)
        result = take_tokens(
            state,
            capacity=float(capacity),
            refill_per_sec=refill,
            now_ms=now,
            requested=want if want else 0.0,
        )
        assert 0 <= result.remaining_micro <= result.capacity_micro
        if result.allowed and want:
            assert result.remaining_micro <= to_micro(capacity) - to_micro(want) + to_micro(capacity)
        if not result.allowed:
            assert result.retry_after_ms >= 0
        state = result.state
        # Burst: immediately after a full bucket, at most `capacity` unit takes succeed
        # when refill is zero. Checked separately below.
        del step


@pytest.mark.parametrize("capacity", CAPACITIES)
@pytest.mark.parametrize("extra", [0, 1, 2, 5, 10])
def test_burst_never_exceeds_capacity(capacity: int, extra: int) -> None:
    state: BucketState | None = None
    allowed = 0
    for _ in range(capacity + extra):
        result = take_tokens(
            state,
            capacity=float(capacity),
            refill_per_sec=0.0,
            now_ms=0,
            requested=1.0,
        )
        if result.allowed:
            allowed += 1
        state = result.state
        assert result.remaining_micro <= result.capacity_micro
    assert allowed == capacity


@pytest.mark.parametrize("capacity", [1, 2, 5, 10, 20])
@pytest.mark.parametrize("refill", [1.0, 5.0, 10.0, 60.0])
@pytest.mark.parametrize("wait_ms", [0, 10, 50, 100, 250, 500, 1000, 2000])
def test_refill_restores_tokens(capacity: int, refill: float, wait_ms: int) -> None:
    state: BucketState | None = None
    # Drain the bucket.
    for _ in range(capacity):
        result = take_tokens(state, capacity=float(capacity), refill_per_sec=refill, now_ms=0, requested=1.0)
        state = result.state
    drained = take_tokens(state, capacity=float(capacity), refill_per_sec=refill, now_ms=0, requested=1.0)
    assert not drained.allowed
    restored = take_tokens(
        drained.state,
        capacity=float(capacity),
        refill_per_sec=refill,
        now_ms=wait_ms,
        requested=1.0,
    )
    expected_tokens = min(capacity, (wait_ms * refill) / 1000.0)
    if expected_tokens >= 1.0:
        assert restored.allowed
    assert restored.remaining_micro <= restored.capacity_micro
