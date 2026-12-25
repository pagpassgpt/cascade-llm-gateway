"""Token bucket unit tests."""

from __future__ import annotations

import pytest

from cascade.ratelimit.bucket import MICRO, BucketState, take_tokens, to_micro


def test_fresh_bucket_allows_within_capacity() -> None:
    result = take_tokens(None, capacity=10, refill_per_sec=1, now_ms=0, requested=1)
    assert result.allowed
    assert result.remaining == pytest.approx(9.0)


def test_rejects_when_empty() -> None:
    state = BucketState(tokens_micro=0, ts_ms=0)
    result = take_tokens(state, capacity=5, refill_per_sec=1, now_ms=0, requested=1)
    assert not result.allowed
    assert result.retry_after_ms > 0


def test_refill_never_exceeds_capacity() -> None:
    state = BucketState(tokens_micro=to_micro(2), ts_ms=0)
    result = take_tokens(state, capacity=5, refill_per_sec=100, now_ms=10_000, requested=0)
    assert result.remaining_micro <= result.capacity_micro
    assert result.remaining == pytest.approx(5.0)


def test_zero_refill_retry_is_minute() -> None:
    state = BucketState(tokens_micro=0, ts_ms=0)
    result = take_tokens(state, capacity=1, refill_per_sec=0, now_ms=0, requested=1)
    assert not result.allowed
    assert result.retry_after_ms == 60_000


def test_clock_skew_does_not_remove_tokens() -> None:
    state = BucketState(tokens_micro=to_micro(3), ts_ms=5_000)
    result = take_tokens(state, capacity=10, refill_per_sec=10, now_ms=1_000, requested=1)
    assert result.allowed
    assert result.remaining == pytest.approx(2.0)


def test_micro_rounding() -> None:
    assert to_micro(1.5) == 1_500_000
    assert MICRO == 1_000_000
