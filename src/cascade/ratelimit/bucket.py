"""Token-bucket algorithm shared by the memory store and documented for Lua."""

from __future__ import annotations

from dataclasses import dataclass

MICRO = 1_000_000


@dataclass(frozen=True)
class BucketState:
    tokens_micro: int
    ts_ms: int


@dataclass(frozen=True)
class BucketResult:
    allowed: bool
    remaining_micro: int
    retry_after_ms: int
    capacity_micro: int
    state: BucketState

    @property
    def remaining(self) -> float:
        return self.remaining_micro / MICRO

    @property
    def capacity(self) -> float:
        return self.capacity_micro / MICRO


def to_micro(value: float) -> int:
    return round(value * MICRO)


def take_tokens(
    state: BucketState | None,
    *,
    capacity: float,
    refill_per_sec: float,
    now_ms: int,
    requested: float,
) -> BucketResult:
    """Apply one token-bucket take. Pure and deterministic."""
    capacity_micro = max(0, to_micro(capacity))
    requested_micro = max(0, to_micro(requested))
    refill_per_sec_micro = max(0, to_micro(refill_per_sec))

    if state is None:
        tokens = capacity_micro
        ts_ms = now_ms
    else:
        tokens = state.tokens_micro
        ts_ms = state.ts_ms

    elapsed = now_ms - ts_ms
    if elapsed < 0:
        elapsed = 0
    added = (elapsed * refill_per_sec_micro) // 1000
    tokens = min(capacity_micro, tokens + added)

    allowed = False
    retry_after_ms = 0
    if tokens >= requested_micro:
        tokens -= requested_micro
        allowed = True
    else:
        deficit = requested_micro - tokens
        if refill_per_sec_micro <= 0:
            retry_after_ms = 60_000
        else:
            retry_after_ms = (deficit * 1000 + refill_per_sec_micro - 1) // refill_per_sec_micro

    new_state = BucketState(tokens_micro=tokens, ts_ms=now_ms)
    return BucketResult(
        allowed=allowed,
        remaining_micro=tokens,
        retry_after_ms=retry_after_ms,
        capacity_micro=capacity_micro,
        state=new_state,
    )


def refund_tokens(
    state: BucketState | None,
    *,
    capacity: float,
    refill_per_sec: float,
    now_ms: int,
    amount: float,
) -> BucketState:
    """Refill a bucket, then credit tokens without exceeding capacity."""
    refilled = take_tokens(
        state,
        capacity=capacity,
        refill_per_sec=refill_per_sec,
        now_ms=now_ms,
        requested=0.0,
    )
    tokens = min(refilled.capacity_micro, max(0, refilled.remaining_micro + to_micro(amount)))
    return BucketState(tokens_micro=tokens, ts_ms=now_ms)
